// 【注】================================================================================================================
// 【注】本文件：PEAR 部署版解码 megakernel 的主文件（Blackwell sm_100/sm_103，NVFP4/FP8 量化的 Qwen3.5/3.8-27B）。
// 【注】什么是 megakernel：普通推理一个解码步要发几百个小 kernel（每层 norm、GEMV、注意力……），每次 launch 和
// 【注】kernel 之间的空隙都要花时间。megakernel 把整步计算塞进**一个** kernel：每个 SM 只放一个 CTA（线程块），
// 【注】这个 CTA 常驻到整步结束（persistent kernel，常驻 kernel），自己按顺序取"指令"执行。
// 【注】指令流 / 调度表：host 侧 schedule.py 事先把整步拆成很多条 Instr（32 字节，定义在 common/csrc/step.cuh），
// 【注】每条 = "某个操作(op) 在某个 SM 上要做的那一片工作"，并按 SM 分好列表；kernel 里每个 CTA 只读自己 SM 的那段。
// 【注】不同 SM 之间的先后依赖用全局内存里的计数器（counters）表达：生产者做完 +1，消费者轮询到目标值才开工。
// 【注】一次 launch = target 模型的一个 verify 步（T<=8 个 token 一起算）+ 投机采样（spec sampler）+（可选）draft 模型
// 【注】DFlash 的下一轮提议（draft 的指令接在本步指令之后，代码在 ../draft/csrc/dk_roles.cuh）。
// 【注】================================================================================================================
// The decode megakernel: one persistent kernel per decode step (one CTA per SM) that walks an on-device schedule of
// instructions (schedule.py), one per (operation, SM).
// 【注】头文件：chrono/thread 只给 host 侧（等待/计时）用；cuda.h/cudaTypedefs.h 提供 CUtensorMap（TMA 描述符）类型；
// 【注】torch 头文件用于把 host 入口函数作为 PyTorch 扩展导出。
#include <chrono>
#include <cstdint>
#include <thread>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
// 【注】common.cuh：mbarrier、TMA/bulk 拷贝、tcgen05 指令、计数器、数值转换等底层设备函数；step.cuh：Instr 与 step record；
// 【注】gdn.cuh / gdn_t.cuh：Gated DeltaNet（线性注意力）核心；attention.cuh：全注意力层；logprobs/spec_sample：采样相关。
#include "common.cuh"
#include "../../common/csrc/step.cuh"
#include "../../common/csrc/gdn.cuh"
#include "gdn_t.cuh"
#include "attention.cuh"
#include "../../common/csrc/logprobs.cuh"
#include "../../common/csrc/spec_sample.cuh"
// 【注】下面三个宏在 include dk_roles.cuh 之前定义，dk_roles.cuh 依赖它们：
// 【注】DK_OP_BASE：draft 指令的 op 编号从 32 开始，避免与本文件 Op 枚举（最大 OP_PREV=17）冲突；
// 【注】DK_RING_STAGES / DK_RING_STRIDE：draft 复用本 kernel 的权重环形缓冲（6 级，每级 18432 字节 = STAGE_BYTES），
// 【注】后面有 static_assert 检查两边一致。
// the draft's proposal as instructions of this launch, after the verify step's on every CTA (draft/csrc: the draft's
// roles, dk_roles.cuh): its op codes from DK_OP_BASE, this kernel's ring (checked below)
#define DK_OP_BASE 32
#define DK_RING_STAGES 6
#define DK_RING_STRIDE 18432
#include "../draft/csrc/dk_roles.cuh"

// 【注】mk = megakernel 的命名空间，本文件、common.cuh 等都在其中。
namespace mk {

// 【注】---- CTA 的线程组织 ----
// 【注】每个 CTA 16 个 warp = 512 线程。warp specialization（warp 分工）：不同 warp 担任不同"角色"并行流水，
// 【注】而不是所有线程做同一件事。warpgroup = 4 个连续 warp（128 线程），是 setmaxnreg 和 TMEM 访问的粒度。
constexpr int NW = 16;  // warps per CTA
constexpr int NTHREADS = NW * 32;
// 【注】角色分配（与下一行常量对应）：
// 【注】- warpgroup 0（warp 0..3）：epilogue（尾处理），从 TMEM 读累加结果、归约写回全局内存；warp w 只能访问 TMEM 的
// 【注】  第 (w%4) 个 32-lane 象限（硬件限制），所以 epilogue 必须正好占一个对齐的 warpgroup。
// 【注】- warpgroup 1：warp 4 = producer（用 TMA 从显存搬权重到共享内存环），warp 5 = MMA 发射者（发 tcgen05.mma）；
// 【注】  warp 6、7 各用一个 lane 做"释放计数"等杂活。
// 【注】- warpgroup 2-3（warp 8..15，256 线程）：prologue（前处理），负责 RMSNorm、把激活量化成 B 操作数、GDN/注意力核心、采样器。
// 【注】setmaxnreg：Blackwell/Hopper 的 PTX 指令，允许 warpgroup 在运行时增减每线程寄存器上限。producer/MMA 角色几乎不需要
// 【注】寄存器，就把寄存器让给计算重的 prologue 线程。
// warpgroups: 0 epilogue (warps 0..3, TMEM lane quadrant = warp % 4), 1 producer + MMA (4, 5; 6, 7: one lane each
// for release counts), 2-3 prologue (8..15); setmaxnreg moves the registers of warpgroups 0-1 to the prologue warps
// (their ops: norms, cores, sampler); no warpgroup is left idle
// 【注】各角色的起始 warp 号：epilogue 从 0、producer 4、MMA 5、prologue 从 8。
constexpr int W_EPI0 = 0, W_PROD = 4, W_MMA = 5, W_PRO0 = 8;
constexpr int NPRO = (NW - W_PRO0) * 32;  // prologue threads
// 【注】寄存器预算：launch 时每线程 REG_LAUNCH=128 个；运行后 warpgroup 1 降到 REG_LO=56，epilogue 设为 REG_EPI=120，
// 【注】prologue 升到 REG_HI=168。static_assert 保证"调整后总数 <= launch 时总数"（setmaxnreg 只能在池子里挪，不能凭空多出来）。
// 【注】英文注释说：epilogue 低于 120 会让它的指令循环、FIN 轮询缓冲等溢出到 local memory（它的 NT 个累加列要用 96 个）。
// the epilogue warpgroup takes the budget's remainder in a setmaxnreg region of its own: below REG_EPI its instruction
// loop, FIN's poll buffer and the consumers' epilogue code spill to local memory (its NT accumulator columns need 96)
constexpr int REG_LAUNCH = 128, REG_LO = 56, REG_EPI = 120, REG_HI = 168;
static_assert(4 * 32 * REG_LO + 4 * 32 * REG_EPI + NPRO * REG_HI <= NTHREADS * REG_LAUNCH, "register budget");
// 【注】draft 阶段（本步 verify 做完后在同一个 launch 里跑 draft 模型）用另一套寄存器划分 DREG_*：prologue warp 先用
// 【注】setmaxnreg.dec 还回寄存器（168→160），epilogue 再 setmaxnreg.inc 拿到 DREG_EPI（.inc 会等池子里有足够寄存器）。
// 【注】warpgroup 1 保持 REG_LO 不变：英文注释指出在那里做 .inc 会挂死（其空闲 warp 一开始就会走到它）。
// the draft's phase after the step (DREG_*): the prologue warps give registers back (setmaxnreg.dec), then the
// epilogue's finishers take DREG_EPI from the pool (setmaxnreg.inc waits for it); warpgroup 1 keeps REG_LO (an .inc
// there hangs the launch: its idle warps reach it at the start); the step keeps a split of its own
constexpr int DREG_EPI = 120, DREG_HI = 160;
static_assert(4 * 32 * REG_LO + 4 * 32 * DREG_EPI + NPRO * DREG_HI <= NTHREADS * REG_LAUNCH, "the draft's budget");
// 【注】检查 prologue 让出的寄存器 >= epilogue 增加的寄存器，否则 .inc 永远等不到。
static_assert(DREG_HI <= REG_HI && DREG_EPI >= REG_EPI && NPRO * (REG_HI - DREG_HI) >= 4 * 32 * (DREG_EPI - REG_EPI),
              "the transition: the prologue warps' release covers the epilogue's increase");
// 【注】setmaxnreg 以 warpgroup 为单位、TMEM 以 32-lane 象限为单位，所以各角色边界必须对齐到 4 个 warp。
static_assert(W_EPI0 == 0 && W_PROD == 4 && W_PRO0 == 8 && W_PRO0 % 4 == 0, "warpgroups (setmaxnreg), TMEM lane quadrants");
// 【注】GDN 核心把 q、k 的通道映射到 256 个 prologue 线程上（见 gdn_t.cuh），因此 prologue 线程必须 >= 256。
static_assert(NPRO >= 256, "the GDN core maps q, k channels to 256 prologue threads");
// 【注】NT = 8：B 操作数的行数，也就是 MMA 的 N 维。这里把"权重 × 激活"做成 D[128 权重行 × 8 token] = A[权重] × B[激活]，
// 【注】即权重当 A（M=128），一步里的 T<=8 个 token 当 B（N=8）。token 不足 8 个时多余行不用（SR_NTOK 给出实际 T）。
constexpr int NT = 8;  // B rows (the MMA's N): the step's tokens at most; T <= NT of them per launch (SR_NTOK)
static_assert(NT == 8 && ATT_NT == NT, "B rows: the MMAs' N = 8 (IDESC_*), 8 accumulator columns a segment (tc_ld_x8)");
// 【注】---- Instr::aux 位域（GEMV 指令）----
// 【注】schedule.py 里的 mark_* 函数给每条指令打标记，写在 Instr::aux 的不同 bit 上；这里是同一套编号的设备端定义，
// 【注】两边必须一致。下面逐个说明：
// 【注】AUX_WARM（bit1）：prologue 在等依赖之前先把 prologue 代码空跑一遍（mark_warm），schedule.py 注明用途是预热指令缓存。
// 【注】AUX_NOGATE（bit2）：不加 producer gate（mark_gate），即 producer 可以不等前一个 GEMV 结束就开始流式加载权重。
// 【注】AUX_PARK_*（bits 8..15）：本指令可"停放"到 TMEM 里的权重 stage 数（见下文 park）。
// 【注】AUX_PACE_*（bits 16..19）：节流上限，0 表示用默认 PACE。
// Instr::aux of a GEMV instruction, its low bits (schedule.py AUX_*; its bits 20.. below)
constexpr uint32_t AUX_WARM = 2;          // bit 1: its prologue's warm-up dry run (mark_warm)
constexpr uint32_t AUX_NOGATE = 4u;       // bit 2: no producer gate (mark_gate)
constexpr uint32_t AUX_PARK_SHIFT = 8;    // bits 8..15: its TMEM park slots (mark_park)
constexpr uint32_t AUX_PARK_MASK = 0xffu;  // (its 8 bits)
constexpr uint32_t AUX_PACE_SHIFT = 16;   // bits 16..19: its pacing limit (mark_park; 0: PACE)
constexpr uint32_t AUX_PACE_MASK = 0xfu;   // (its 4 bits)
// 【注】AUX_SPLIT（bit20）：一对相邻 CTA（2c、2c+1，组成一个 cluster）合作构建 RMSNorm 后的 B 操作数：每个 CTA 算一半 token 行，
// 【注】同时写进两个 CTA 的 B 缓冲（跨 CTA 用 st.async 写对方共享内存）。cluster = Blackwell/Hopper 上可互访共享内存的一组 CTA。
// Instr::aux bit 20 of a GEMV instruction (schedule.py mark_split): its CTA pair (CTAs 2c, 2c + 1: a cluster) builds
// the RMSNorm B operands of the op's two instructions together, each CTA half of the token rows into both B buffers
constexpr uint32_t AUX_SPLIT = 1u << 20;
// 【注】AUX_PERM（bit21）：权重 stage 的加载顺序被重排，先加载将要"停放"(park) 到 TMEM 的那些 stage。这样 B 就绪时，环里已有的
// 【注】是靠前的 stage，先发射它们能立刻释放环槽，权重流不断；停放的 stage 随后发射（MMA 本身仍按 stage 顺序累加）。
// Instr::aux bit 21 (schedule.py mark_perm): the instruction's stages are loaded in a permuted order, the stages to be
// parked first (perm_stage), so that at B-ready its first stages are in the ring and are issued first: their slots free
// at once and the stream goes on while the parked stages are issued (the MMAs still run in stage order)
constexpr uint32_t AUX_PERM = 1u << 21;
// 【注】AUX_EPI_RELAXED（bit22）：epilogue 的完成计数用 relaxed（不带 release 栅栏），因为它的输出是带 tag 的字，消费者
// 【注】自己轮询校验；省掉 release fence，也不需要在下一个 GEMV 之前加 producer gate。
// Instr::aux bit 22 of a GEMV instruction (schedule.py mark_epi_relaxed): its epilogue's count is relaxed (its outputs
// are tagged words the consumer polls; its prologue's count still releases the residual slices): no release fence
// behind the next op's loads in flight, and no producer gate before the next GEMV's stream
constexpr uint32_t AUX_EPI_RELAXED = 1u << 22;
// 【注】AUX_DEP_EARLY（bits 24..31）：已校验(validated) op 的 RMSNorm 消费者，可以在计数还差 (该值 × T) 时就提前结束等待，
// 【注】让第一行的加载与生产者最后几部分重叠；之后每个值都会被校验，仍是哨兵值的会重新轮询（所以结果仍然正确）。
// Instr::aux bits 24..31 of an RMSNorm consumer of a validated op (schedule.py mark_dep_early): its dependency wait
// ends this many counts per token row (T) short of the target, so that the first row's loads leave while the producer's
// last parts finish (every value validated: those still at the sentinel re-polled)
constexpr uint32_t AUX_DEP_EARLY_SHIFT = 24;
// 【注】AUX_ZNEXT（bit23）：OP_GDNT 指令的空闲 warp 2-7 顺便把下一条指令（out_proj GEMV）在下一 parity 累加器/输出副本里的切片清零
// 【注】（zero_next_acc），那条 GEMV 就跳过清零，把冷代码移出关键路径。
// Instr::aux bit 23 (schedule.py mark_znext): an OP_GDNT instruction's idle warps 2-7 zero its next instruction's slice
// of the op's next-parity accumulator / output copy (zero_next_acc) in the core's output phase, and that GEMV
// (out_proj) skips it (cold code on the path from the last core item's release to out_proj's B)
constexpr uint32_t AUX_ZNEXT = 1u << 23;
// 【注】AUX_TWIN（bit3）：PRO_COPY_B 类型的 GEMV（如 in_proj_z），它的 B 由同一 SM 上前一条指令（twin，in_proj_qkv）的 prologue 顺带写好，
// 【注】并由那个 prologue 替它完成 xfull、节流计数、prologue 计数和 zero_next_acc；prologue warp 直接跳过它，好让接下来的 GDN 核心更早开始。
// Instr::aux bit 3 (schedule.py mark_twin) of a PRO_COPY_B GEMV whose B the previous instruction's prologue on the SM
// writes (its twin), which also arms its xfull, pacing count, prologue count and zero_next_acc once both are complete;
// the prologue warps skip it (in_proj_z: so that the GDN core, next on them, starts sooner)
constexpr uint32_t AUX_TWIN = 1u << 3;
// 【注】AUX_FASTACT（bit6）：GDN 核心之后的 out_proj GEMV 走一条专门的快速路径 fast_act（描述符、B 槽、stage_val、B 完成、计数）。
// Instr::aux bit 6 (schedule.py mark_fastact) of an out_proj GEMV instruction after the GDN core on its SM (validated,
// AUX_ZNEXT, no dependency): its prologue warps' path of its own (fast_act: the descriptor, the B slot, stage_val, B
// complete, the counts), out of line
constexpr uint32_t AUX_FASTACT = 1u << 6;
// 【注】AUX_FAPRE（bit4）：GDN 核心空闲 warp 顺便把 out_proj 的描述符拷进 prologue 的共享副本，fast_act 就不用再拷、也不用再 barrier。
// Instr::aux bit 4 (schedule.py mark_fastact, FAPRE) on an OP_GDNT instruction and its AUX_FASTACT out_proj: the
// core's idle warps also copy out_proj's descriptor into the prologue's shared copy (with AUX_ZNEXT's block, before the
// release's barrier); fast_act skips its copy and its barrier
constexpr uint32_t AUX_FAPRE = 1u << 4;
// 【注】---- 权重环形缓冲（ring）----
// 【注】NSTAGE=6：共享内存里 6 个 stage 槽组成环。每个 stage = 一块 128 行 × 128 字节的权重（16 KB）+ NVFP4 的缩放因子。
// 【注】producer 往环里填，MMA 从环里取，用 mbarrier（full/empty）同步；这是经典的多级流水（multi-stage pipeline）。
constexpr int NSTAGE = 6;  // ring stages of 16 KB of weights + the NVFP4 scale atoms; even (see below)
// 【注】必须是偶数：注意力核心的两个 warp group 交替使用 stage；偶数环保证某个槽总被同一组复用，
// 【注】否则一组可能比另一组领先整整一圈，而 parity 等待分辨不出"领先一圈"。
// the attention core's two warp groups take alternate ring stages: with an even ring a slot is always reused by the
// same group, so neither group can wait on a slot a full phase ahead of the other's (a parity wait cannot tell)
static_assert(NSTAGE % 2 == 0, "attention: even ring");
// 【注】PACE：在本指令的 prologue 把输入暂存好之前，最多允许 3 个 stage 在途。否则 SM 的 TMA 单元里排满权重加载，
// 【注】会拖慢 prologue 自己发出的暂存拷贝（同一个 TMA 队列）。
// until an instruction's prologue has staged its inputs, at most PACE ring stages in flight (Instr::aux bits 16..19
// override it): a burst of ring loads queued in the SM's TMA unit would delay the staging copy
constexpr uint32_t PACE = 3;
// 【注】DONE_RELAXED：Instr::done 字段的最高位。validated op 的指令用它标记"完成计数用 relaxed 方式"；
// 【注】直接塞在计数器编号里，是因为 epilogue 角色寄存器太紧，没地方再放一个 flag。
// Instr::done of a validated op's instructions (the validated hand-off, OpDesc::val): the counter index | DONE_RELAXED
// (the flag rides in the index: the epilogue role has no register to carry the op's flag)
constexpr uint16_t DONE_RELAXED = 0x8000;
// 【注】一个 stage 的字节布局：A_BYTES = 128 行 × 128 字节的权重（SW128 = 128 字节 swizzle 布局，TMA 写入、MMA 读取都按这个
// 【注】排列以避免 bank 冲突）；SFA_BYTES = 本 stage 4 个 MMA k-step 的权重缩放因子（每步 512 字节）。
constexpr int A_BYTES = 128 * 128;         // one stage of A: 128 rows x 128 bytes (SW128)
constexpr int SFA_BYTES = 4 * 512;         // weight-scale atoms of the stage's 4 MMA k-steps
constexpr int STAGE_BYTES = A_BYTES + SFA_BYTES;  // multiple of 1024 (an attention KV stage: 16 KB)
// 【注】---- B 操作数（激活）的共享内存布局 ----
// 【注】一条指令覆盖若干 128 字节宽的 K 块（chunk）。chunk kc 放在槽 (kc - kc0) mod spm（见 chunk_slot）。每个 chunk = NT 行 × 128 字节，
// 【注】按"不 swizzle 的 K-major core matrix"排列：[16 字节组][行][16 字节]，LBO = 128 字节（相邻 16 字节组之间的距离）。
// B operand: the instruction's K chunks, chunk kc of the op at local slot (kc - kc0) mod spm (chunk_slot), each NT rows
// x 128 bytes as no-swizzle K-major core matrices [16-byte group][row][16 bytes] (LBO 128 B)
constexpr int CHUNK_B = NT * 128;
// 【注】B_CHUNKS=35：一条指令最多 35 个 K chunk（schedule.py 同名常量），决定 B 缓冲大小 XB_BYTES = 35 × 1024 字节。
constexpr int B_CHUNKS = 35;  // an instruction's K chunks at most (schedule.py B_CHUNKS)
constexpr int XB_BYTES = B_CHUNKS * CHUNK_B;
// 【注】NVFP4 的 B 缩放因子：NVFP4 = 4 bit 浮点(e2m1) + 每 16 个值一个 e4m3 缩放因子（块缩放，block scaling）+ 一个全局 fp32 缩放。
// 【注】每个 K chunk 有两半，每半 [NT 行][16 字节]；行 n 的第 h 半里，+0 和 +8 处分别是 k-step 2h、2h+1 的 4 个块缩放（见 sfb_pos）。
// 【注】tcgen05.cp 一次拷 32 行（超过 NT 的行没有 MMA 读），落到该 stage SFB 列的 0、2 / 4、6 列，B 行 n 在每个象限的 lane n。
// the B operand's NVFP4 block scales: per K chunk two halves of [NT rows][16 bytes], row n's 16 bytes of half h holding
// k-steps 2h, 2h + 1's 4 block scales at + 0 / + 8 (sfb_pos); a tcgen05.cp of a half's 32 rows (past NT: read by no
// MMA) lands them at columns 0, 2 / 4, 6 of the stage's SFB columns, B row n at lane n of every quadrant
constexpr int SFB_HALF = NT * 16, SFB_CHUNK = 2 * SFB_HALF;
// 【注】SFB_CHUNKS=20：NVFP4 指令最多 20 个 K chunk；SFB_BYTES 额外加了 (512 - SFB_HALF)，因为最后一次 tcgen05.cp 一次读 512 字节，会越过末尾。
constexpr int SFB_CHUNKS = 20;  // an NVFP4 instruction's K chunks at most
constexpr int SFB_BYTES = SFB_CHUNKS * SFB_CHUNK + 512 - SFB_HALF;  // + the last copy's reach
// 【注】STG_BYTES：40 KB 的 prologue/核心暂存区，放批量拷贝进来的输入、GDN 核心的状态行、采样器数据等。
// 【注】K_NORM=5120：隐藏维度，RMSNorm prologue 专门按这个长度写。
constexpr int STG_BYTES = 40960;  // prologue / core scratch: bulk-copied inputs, the GDN core's state rows, the sampler
constexpr uint32_t K_NORM = 5120;  // the hidden size: the length the RMSNorm prologues are written for
// 【注】in_proj_qkv 的 prologue 顺带算 in_proj_ba：它的权重行放在暂存区里 fp32 残差行（5120×4 字节）之后。
// 【注】BA_OUT=96：48 个 value head 的 b，再接 48 个 a（GDN 的门控参数）。
// in_proj_qkv's prologue: its in_proj_ba rows past the fp32 residual row (pro_norm_rows BA)
constexpr int BA_OFF = K_NORM * 4;
constexpr uint32_t BA_OUT = 96;  // in_proj_ba's outputs: b of the 48 value heads, then a
static_assert(BA_OFF + 2 * K_NORM * 2 <= STG_BYTES, "in_proj_ba's rows in the staging buffer");
// 【注】一个 B 缓冲槽：先是 chunk 数据，NVFP4 的缩放放在 SFB_OFF（20 个 chunk 之后）；FP8/BF16 没有缩放，可能占满整个槽。
// 【注】槽大小取两种需求的最大值。
// a B buffer slot: the operand's chunks, an NVFP4 operand's scales at SFB_OFF, past the SFB_CHUNKS chunks it has at
// most (an FP8 / BF16 operand, which may fill the slot, has none)
constexpr int SFB_OFF = SFB_CHUNKS * CHUNK_B;
constexpr int B_SLOT_BYTES = XB_BYTES > SFB_OFF + SFB_BYTES ? XB_BYTES : SFB_OFF + SFB_BYTES;
// 【注】spec 采样器的暂存：先放 SsArgs（对齐到 16 字节），再放 SsSmem；它借用两个 B 槽的空间。
// 【注】热身空跑(dry run)的版本放在暂存区里（前 ~10KB）。两个 static_assert 检查空间够用。
// the spec sampler's scratch: its SsArgs, then the group's SsSmem (16-byte aligned); a dry run's in the staging buffer
// (its first ~10 KB: one vector of SsSmem::x)
constexpr int SS_ARGS_BYTES = (int)((sizeof(SsArgs) + 15) / 16 * 16);
static_assert(SS_ARGS_BYTES + sizeof(SsSmem<NPRO>) <= 2 * B_SLOT_BYTES, "the spec sampler's scratch");
static_assert(SS_ARGS_BYTES + offsetof(SsSmem<NPRO>, x) + LP_VEC_BYTES <= STG_BYTES, "a dry run's scratch");
// 【注】动态共享内存总量 = 6 个环 stage + 2 个 B 槽（双缓冲：一条指令用一个，下一条准备另一个）+ 暂存区。
constexpr int SMEM_BYTES = NSTAGE * STAGE_BYTES + 2 * B_SLOT_BYTES + STG_BYTES;
// 【注】---- TMEM（Tensor Memory）列分配 ----
// 【注】TMEM 是 Blackwell 新增的每 SM 256KB 专用存储：128 个 lane（行）× 512 列 × 32 bit，tcgen05.mma 的累加器 D 必须放在 TMEM。
// 【注】英文注释：累加器之后的所有列只被 MMA 发射线程的 tcgen05.cp 写，tcgen05 指令按发射顺序执行，所以后一条指令的拷贝/停放
// 【注】一定在前一条指令读这些列的 MMA 之后，不需要额外同步。
// TMEM (every column past the accumulators is written by the MMA issuer's tcgen05.cp only, so a later instruction's
// copies and parked stages execute after an earlier one's MMAs that read the same columns: no other ordering needed)
// 【注】T_COLS=512 列；累加器用 0..15 列（2 个缓冲 × NT=8 列，对应 128 权重行 × 8 token 的 fp32 结果）。
constexpr uint32_t T_COLS = 512;           // TMEM: accumulators in columns 0..15
// 【注】NVFP4 缩放槽：从第 32 列开始，2 个槽轮流用（stage k 用槽 k%2），每槽 32 列：SFA（4 k-step × 4 列）在 +0，SFB（4 × 2 列）在 +16。
// NVFP4 scale slots (stage k of an instruction: slot k % N_SC): SFA (4 k-steps x 4 columns) at +0, SFB (4 x 2) at +16
constexpr uint32_t T_SC = 32, SC_COLS = 32, N_SC = 2;
// 【注】park（停放）：把权重 stage 直接从共享内存拷到 TMEM 里存着，从而尽早释放环槽，MMA 再从 TMEM 读 A（_ts 版本的 MMA）。
// 【注】TMEM 每列每 lane 32 bit，一个 stage 的 A 每行 128 字节 = 32 列。FP8：每槽 32 列，从第 32 列起，最多 15 个；
// 【注】NVFP4：每槽 48 列（A 32 列 + 它的 SFA 16 列），从第 96 列起，最多 8 个。
// park slots: FP8 32 columns (A) from column 32 (up to 15); NVFP4 48 (A, then its SFA) from column 96 (up to 8)
constexpr uint32_t T_PARK_F8 = 32, PARK_F8_COLS = 32, T_PARK_NV = T_SC + N_SC * SC_COLS, PARK_NV_COLS = 48;
// 【注】NVFP4 额外还有第 9 个槽：A 放在第 8 个槽之后剩下的 32 列，它的权重缩放放到累加器和缩放槽之间空着的 16 列里（列 16..31）。
// (NVFP4: one more slot in the columns no slot covers: its A at the 32 columns past the 8th slot, its weight
// scales at the 16 between the accumulators and the scale slots)
constexpr uint32_t MAX_PARK_F8 = (T_COLS - T_PARK_F8) / PARK_F8_COLS,
                   MAX_PARK_NV = (T_COLS - T_PARK_NV) / PARK_NV_COLS + 1u;
constexpr uint32_t PARK_NV9 = (T_COLS - T_PARK_NV) / PARK_NV_COLS;  // the extra slot's index
static_assert(T_PARK_NV + PARK_NV9 * PARK_NV_COLS + 32 <= T_COLS && 2 * NT + 16 <= T_SC, "the extra NVFP4 park slot");
// 【注】PARK9_SF_BACK：第 9 槽的缩放列相对"常规位置（A 后 +32）"往回偏移的量；这样 MMA warp 不必另存一个 TMEM 基址。
// (its weight scales' columns as the regular place - PARK9_SF_BACK: no TMEM base held for it in the MMA warp's role)
constexpr uint32_t PARK9_SF_BACK = T_PARK_NV + PARK_NV9 * PARK_NV_COLS + 32 - 2 * NT;
// 【注】sfb_pos：返回 B 缩放在共享内存中的字节位置。c = chunk 槽号；b = 块号（每块 16 个值，块 b 属于 k-step b/4、块内序号 b%4）；n = token 行。
// the B scales' place of row n's NVFP4 block b (16 values: k-step b / 4, block b % 4) of the chunk at slot c
// 【注】位运算拆解：(b>>3)&1 选第几半（k-step 0-1 还是 2-3）；n*16 是行偏移；(b>>2)&1 选半内的 +0/+8（k-step 奇偶）；b&3 是块在 k-step 内的序号。
__device__ __forceinline__ uint32_t sfb_pos(uint32_t c, uint32_t b, uint32_t n) {
  return c * SFB_CHUNK + ((b >> 3) & 1) * SFB_HALF + n * 16 + ((b >> 2) & 1) * 8 + (b & 3);
}
// 【注】tcgen05.mma 的"指令描述符"（idesc，32 位）：编码数据类型和形状。按 PTX 文档的位域：bits 4-5 累加类型(1=f32)，
// 【注】bits 7-9 / 10-12 A/B 类型，bits 17-22 = N>>3（1 → N=8），bits 24-28 = M>>4（8 → M=128）。
// 【注】三种权重格式各一个：NVFP4(e2m1，ue4m3 块缩放)、FP8(e4m3)、BF16。
constexpr uint32_t IDESC_NVF4 = (1u << 7) | (1u << 10) | (1u << 17) | (8u << 24);  // e2m1 x e2m1, ue4m3 SF, N=8, M=128
constexpr uint32_t IDESC_F8 = (1u << 4) | (1u << 17) | (8u << 24);                 // e4m3 x e4m3 -> f32, N=8, M=128
constexpr uint32_t IDESC_BF16 = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 17) | (8u << 24);  // bf16 x bf16 -> f32
// 【注】named barrier（bar.sync id, n）：只同步指定数量线程的硬件屏障，用于让某一组 warp 之间同步而不惊动其它角色。
// 【注】BAR_PRO 给 prologue warp、BAR_EPI 给 epilogue warp、BAR_GDNT 给 GDN 核心里算系数的 warp。
constexpr int BAR_PRO = 1, BAR_EPI = 2;  // named barriers
constexpr int BAR_GDNT = 5;               // OP_GDNT: the coefficient warps (6-7 of the prologue warps)
// 【注】ACC_CNT 格式：每个输出一个 64 位字 = (各部分定点值之和) × 2^8 + 已累加的部分数。fx = round(alpha × part × 2^28) 是定点化的部分和。
// 【注】用整数原子加，所以结果与加的顺序无关（确定性），低 8 位计数让"最后一个加完的人"知道自己是最后一个。
// ACC_CNT: 64-bit word per output = (sum of fx) * 2^CNT_BITS + parts added, fx = round(alpha * part * 2^28)
constexpr int CNT_BITS = 8;
constexpr float CNT_SCALE = 268435456.0f, CNT_INV = 1.0f / 268435456.0f;

// 【注】共享 B（shared B）的暂存：两轮重新轮询之间退避 64 ns。
// 【注】BARB=4：pro_ba_pub 中一起发出加载的 bf16(x_n) 行数。
constexpr uint32_t SHARED_B_REPOLL_NS = 64;  // the shared B's staging: the backoff between two re-poll rounds (ns)
constexpr int BARB = 4;  // pro_ba_pub: the rows of bf16(x_n) whose loads are issued together
// 【注】"共享 B"：RMSNorm 消费者不自己算 B，而是由生产者 op 的 finisher（每个输出 tile 最后完成的那个 epilogue）直接构建好。
// 【注】RESID_COPY_PT=96：负责发起残差行拷贝的 prologue 线程号（warp 11、SMSP 3）；不用 pt 0 是因为它和 producer warp 共享 SMSP 0，
// 【注】而 producer 会拖住它（SMSP = SM 的四个调度分区之一，warp 号 %4 决定它在哪个分区）。
// shared B: the RMSNorm consumers take B from their producer's finishers (PRO_ACT on GT_GNORM's validated format)
// the prologue thread issuing the RMSNorm rows' residual copies (one per row): warp 11, SMSP 3 (pt 0 shares SMSP 0
// with the producer warp, which holds the rows back)
constexpr int RESID_COPY_PT = 96;

// 【注】---- Op：指令的操作类型（Instr::op）----
// 【注】OP_GEMV：量化权重 × 激活的矩阵向量乘（几乎所有线性层）；OP_GDN / OP_GDN_QK：Gated DeltaNet 相关编号（本文件里没有对它们的分支，推测为保留/旧路径的编号）；
// 【注】OP_ATTN / OP_ATTN_COMBINE：全注意力的分片计算与合并；OP_EMBED：取词嵌入；OP_ZERO：清零若干内存段。
enum Op : uint16_t {
  OP_GEMV = 0, OP_GDN = 1, OP_GDN_QK = 2, OP_ATTN = 3, OP_ATTN_COMBINE = 4, OP_EMBED = 5, OP_ZERO = 9,
  // 【注】OP_GDNT：T 个 token 一起的 Gated DeltaNet 核心（replaySSM，gdn_t.cuh）；OP_GDNT_PRE：把它的 replay 拆成单独指令（split 模式）。
  // 【注】OP_SS_A/B/C：投机采样器的三个阶段；OP_BOOK：把本步输入写进 vLLM V2 runner 的缓冲（SM 0 上第一条）；
  // 【注】OP_PREV：把上一次 launch 的输出写进 host 环、完成它 post_update 的剩余部分（最后一个 SM 上）。
  OP_GDNT = 10,  // the Gated DeltaNet core of a T-token block under replaySSM (gdn_t.cuh)
  OP_GDNT_PRE = 11,  // its replay as an instruction of its own (the split mode: gdn_t.cuh gdn_t_replay_any)
  OP_SS_A = 12, OP_SS_B = 13, OP_SS_C = 14,  // the spec sampler's phases (spec_sample.cuh SsDesc)
  OP_BOOK = 16,  // the step's inputs into the V2 runner's buffers (step.cuh BookDesc), first on SM 0
  OP_PREV = 17,  // the previous launched step's outputs into the host ring, its post_update's rest (PrevDesc), last SM
};
// 【注】Epi：GEMV 尾处理的方式。EPI_RED：加到 op 的输出累加器；EPI_LOGITS：整 M tile 写 bf16 logits；
// 【注】EPI_SILU：门控 MLP 的 gate/up 结果直接做 silu(g)*u 并量化成下一个 op（down_proj）的 NVFP4 B 操作数。
// 【注】Kind：权重量化格式。
// GEMV epilogue: added into the op's output / bf16 logits (whole M tiles) / the consumer's NVFP4 operand (EPI_SILU)
enum Epi : uint32_t { EPI_RED = 0, EPI_LOGITS = 1, EPI_SILU = 2 };
enum Kind : uint32_t { KIND_NVFP4 = 0, KIND_FP8 = 1, KIND_BF16 = 2 };
// 【注】Pro：GEMV 的 prologue 类型，即"激活从哪来、怎么变成 B 操作数"。编码随 op 的 kind：NVFP4 = vLLM 的 NVFP4 量化 bf16(v)；
// 【注】FP8 = e4m3(clamp(v / s_in))；BF16 = bf16(v)。PRO_NORM_* 表示 v = RMSNorm(x)。每个激活都按 NT 行存，行 t 在 +t*rows。
// Prologues: where the activation comes from; its B-operand encoding follows the op's kind (NVFP4: vLLM's NVFP4
// quantization of bf16(v); FP8: e4m3(clamp(v / s_in)) of the fp32 v; BF16: bf16(v)). PRO_NORM_*: v = RMSNorm(x).
// Every activation has NT rows (the step's T tokens, then unused rows): row t of a [rows] vector at + t * rows.
enum Pro : uint32_t {
  PRO_NORM_IN = 0,     // x = in0 (bf16, the embedding rows)
  PRO_NORM_RESID = 1,  // x = bf16(producing op's output) + res_in (fp32, or bf16 if res_bf16); slices of x stored to
                       // x_out (fp32) and r_out (bf16) when set
  PRO_GDN_NORM = 2,    // v = bf16(gated RMSNorm per 128-value head of a GDN core's output with gate z: in_proj_z's
                       // tagged words at res_in (gate_ll), or the qkvz accumulator's z sums (src))
  PRO_ACT = 3,         // the B operand as its producer published it at in0, in the B layout by absolute chunk
                       // (EPI_SILU: NVFP4 codes [K / 256][CHUNK_B], then scales [K / 256][SFB_CHUNK]; OP_ATTN_COMBINE:
                       // FP8 codes [K / 128][CHUNK_B]): this instruction's chunks bulk-copied into its B buffer
  PRO_COPY_B = 4,      // the B operand written by the previous GEMV instruction's prologue on this SM (OpDesc::twin),
                       // for an op on the same input right behind it (in_proj_z behind in_proj_qkv): no dependency,
                       // no inputs
};
// 【注】AccFmt：输出累加格式。ACC_F32：直接 fp32 原子加；ACC_CNT：上面说的计数定点字（与顺序无关），
// 【注】完成计数的那一部分负责把 bf16(精确和) 写到 p[0] 供消费者读。
// ACC_CNT (order-independent, compact): every part adds (fx << CNT_BITS) + 1 to the output's counted word with an
// atomic that returns the old word; the part whose add completes the count (the tile's part count, table p[1])
// stores bf16(exact sum) into the op's bf16 output p[0], which consumers read
enum AccFmt : uint32_t { ACC_F32 = 0, ACC_CNT = 1 };

// 【注】---- OpDesc：每个 op 的描述符（256 字节）----
// 【注】host 侧 schedule.py 用 struct 格式 DESC 打包，字段顺序和大小必须与这里完全一致（下面有 static_assert 检查偏移）。
// 【注】一条 Instr 通过 desc 字段索引到它所属 op 的 OpDesc，从中拿权重地址、TMA 描述符、输入输出地址等。
struct OpDesc {  // 256 bytes (schedule.py DESC)
  // 【注】w：权重矩阵（vLLM 的布局，[行, K 字节]）。OP_EMBED / OP_ZERO 复用这个字段放别的东西（嵌入表 / 各段地址）。
  uint64_t w;       // weights [rows, K bytes] (vLLM layout); OP_EMBED: the table; OP_ZERO: the segments' addresses
  // 【注】tmap：指向设备内存中的 CUtensorMap（mk_make_tmap 生成），TMA 用它加载 A；paired 时 box 是 64 行。
  uint64_t tmap;    // CUtensorMap over w: uint8, box 128 B x 128 rows (paired: 64 rows), SWIZZLE_128B
  uint64_t sf;      // NVFP4 weight scales in vLLM's swizzled layout ([rows/128][K/64][32][4][4] bytes)
  uint64_t in0;     // PRO_NORM_IN: the bf16 input [NT][K]; PRO_GDN_NORM: the core's tagged words; PRO_ACT: the
                    // published operand; OP_EMBED: the output rows; OP_ZERO: the segments' strides (4-byte units)
  uint64_t res_in;  // PRO_NORM_RESID: the residual [NT][K]; PRO_GDN_NORM (gate_ll): in_proj_z's words; OP_ZERO: segment
                    // sizes
  uint64_t nw;      // norm weight (bf16), (1 + w) applied
  uint64_t x_out;   // PRO_NORM_RESID: fp32 x = output + residual [NT][K] (each instruction stores a slice of each
                    // row); EPI_LOGITS: the logits [NT][n_out]
  uint64_t r_out;   // PRO_NORM_RESID: bf16(x), the next residual [NT][K] (slices)
  // 【注】acc：本 op 输出的累加器（两份，按 epoch 奇偶交替，第二份在 acc + acc_bytes）。
  uint64_t acc;     // this op's output accumulator, copy 0 (copy 1 at acc + acc_bytes), [NT][mtiles * 128]: ACC_F32 raw
                    // sums, ACC_CNT counted words
  uint64_t rec;     // the step record (OP_EMBED, OP_ZERO)
  // 【注】p[4]：按格式复用的 4 个指针，含义见右侧英文注释（ACC_CNT / EPI_SILU / Q_LL 各不相同）。
  uint64_t p[4];    // ACC_CNT: bf16 output [NT][mtiles * 128], parts per M tile, parity stride, tagged words (ll_out);
                    // EPI_SILU: the published operand, the split tiles' partial sums [mtiles][NT][128] fp32, flags
                    // [mtiles] u32; ACC_F32 with Q_LL: p[3] the parts' tagged words [2][NT][mtiles * 128]
  // 【注】alpha：epilogue 乘到累加和上的输出缩放（推测为权重与输入的全局缩放合并后的系数）；gs：输入量化缩放；eps：RMSNorm 的 eps。
  float alpha, gs, eps, act_gs;  // gs: NVFP4 input global scale (multiplier); FP8 input scale s_in (divisor); act_gs:
                                 // EPI_SILU, the consumer's NVFP4 input global scale
  // 【注】K：输入维度；n_out：输出行数；kind / pro / epi / acc_fmt：上面几个枚举；src：生产者 op 的描述符下标；
  // 【注】n_inst：本 op 拆成的指令数；paired：gate/up 合并；mtiles：M tile 数；acc_bytes：一份累加器的字节数。
  uint32_t K, n_out, kind, pro, src, acc_fmt, n_inst, paired, mtiles, acc_bytes;
  uint32_t res_bf16;
  uint32_t epi;      // Epi; EPI_LOGITS: bf16(alpha * sum) into x_out[row] (instructions of whole M tiles)
  // 【注】val：validated 交接，消费者校验 bf16 输出里的哨兵，而不是 acquire 计数器。
  uint32_t val;      // the validated hand-off: the consumers validate the bf16 outputs instead of acquiring them
  uint32_t xn;       // in_proj_qkv: 1 + the GDN core's desc whose b / a of this SM's item its prologue computes (sm.ba)
  uint32_t ll;       // PRO_GDN_NORM: the core's output polled as tagged words at in0
  uint32_t gate_ll;  // PRO_GDN_NORM: the gate z polled as tagged words at res_in (no copy, no wait)
  uint32_t qstash;   // (unused)
  // 【注】twin：prologue 同时编码下一条指令（PRO_COPY_B）的 B。
  uint32_t twin;     // the prologue also encodes the next instruction's B (its PRO_COPY_B op, same K and kind)
  uint32_t act_stride;  // PRO_ACT: the operand validated, 2 copies this many bytes apart (copy epoch & 1; its producer
                        // writes no 0xFF byte and resets the other copy to 0xFF: GT_GNORM), no dependency (0: one copy,
                        // after the dependency)
  // 【注】fin：FIN 模式（见下文 epilogue_fin）；fslots/fparts：FIN 的部分和槽和部分起始表。
  uint32_t fin;      // ACC_CNT (shared B, schedule.py FIN): 1 + the op's index among the step's FIN ops (0: atomics)
  uint64_t fslots;   // FIN: the later parts' words [mtiles][FIN_MAXP][FIN_W][128] x 16 bytes (shared by the FIN ops)
  uint64_t fparts;   // FIN: per M tile its parts' first stages within the tile [mtiles][FIN_MAXP] u8 (0xFF: none)
  // 【注】shared_b_*：共享 B 模式的参数（消费者描述符、B 的 parity 跨度、B 地址、bf16(x_n) 地址、SharedBExt 地址）。
  uint32_t shared_b_cons;    // (shared B) 1 + the norm consumer's desc index: this op's finishers build its B (0: none)
  uint32_t shared_b_stride;  // (shared B) the B copies' parity stride (bytes)
  uint64_t shared_b;         // (shared B) the consumer's B by parity: codes [chunks][CHUNK_B], then an NVFP4 operand's
                             // scales [K / 256][SFB_CHUNK]; 16-byte words validated (FP8: no 0xFF byte; NVFP4: no 0x8
                             // nibble, no 0xFF scale byte), the next parity's copy reset by the finishers
  uint64_t shared_xn;        // (shared B) bf16(x_n) [2][NT][K] (in_proj_ba's input on in_qkv's layers; 0: none),
                             // sentinel 0xFFFF
  uint64_t shared_b_ext;     // (shared B) the finishers' SharedBExt
};
// 【注】布局校验：大小 256 字节，FIN / shared-B 字段的偏移与 schedule.py 一致。
static_assert(sizeof(OpDesc) == 256, "OpDesc layout");
static_assert(offsetof(OpDesc, fin) == 204 && offsetof(OpDesc, fslots) == 208 && offsetof(OpDesc, shared_b_cons) == 224 &&
                  offsetof(OpDesc, shared_b_stride) == 228 && offsetof(OpDesc, shared_b) == 232 &&
                  offsetof(OpDesc, shared_xn) == 240 && offsetof(OpDesc, shared_b_ext) == 248,
              "OpDesc's FIN / shared-B fields (schedule.py DESC)");
// 【注】SharedBExt：共享 B 模式下 finisher 的扩展参数（128 字节，schedule.py SHARED_B_EXT），由 OpDesc::shared_b_ext 指向。
// 【注】里面是：每个 M tile 每 token 的平方和（用于 RMSNorm）、残差 x、norm 权重、消费者的 B 地址、量化参数等。
// 【注】多数数组带 [2] 维：按 launch 的 epoch 奇偶交替使用两份（双缓冲），"哨兵"值（全 1 等）表示还没写好。
// (shared B) a FIN op's finisher outputs and its norm consumer's parameters (schedule.py link_shared_b), 128 bytes
struct SharedBExt {
  uint64_t ssq;       // [2][mtiles][NT] fp32: each M tile's sum of squares of x per token row (sentinel ~0u)
  uint64_t xs;        // [2][NT][K] x for the next finisher's residual: fp32, or bf16(x) (x_bf16); sentinel all ones
  uint64_t rin;       // [2][NT][K] the residual: the previous finisher's xs (validated); 0: res_in
  uint64_t res_in;    // the residual rows [NT][K] when rin is 0 (layer 0's embedding rows, plain)
  uint64_t nw;        // the norm's weight (bf16 [K]; 1 + w applied)
  uint64_t aux;       // (aux layers) bf16(x) [NT][K] for the draft, plain (0: none)
  uint64_t b;         // the consumer's B (OpDesc::shared_b: the finishers read their copy here, not the descriptor's)
  uint64_t xn;        // bf16(x_n) (OpDesc::shared_xn)
  float gs, eps;      // the consumer's input scale (FP8: s_in, a divisor; NVFP4: its global scale) and the norm's eps
  uint32_t kind;      // the consumer's KIND_FP8 / KIND_NVFP4
  uint32_t res_bf16;  // the residual (rin / res_in) is bf16
  uint32_t x_bf16;    // xs holds bf16(x)
  uint32_t aux_ctr;   // (aux) the counter the finishers' aux rows release (+1 each)
  uint32_t b_stride;  // OpDesc::shared_b_stride
  uint32_t mtiles;    // the producer's M tiles
  uint32_t outs;      // the finishers also store the producer's bf16 outputs (the consumers read them)
  uint32_t erstd;     // the rstd in the consumer's epilogue: B = quant((x * (1 + w)) * c_t), no exchange wait
  uint64_t ssq_prev;  // (erstd) the previous boundary's slots (c_t's rstd), same layout; 0: the first boundary
  uint64_t cs;        // (erstd) c_t published [2][NT] fp32 (tile 0's finisher; sentinel ~0u), the consumer's
                      // f_t = rstd_t / c_t
  uint64_t baw;       // (xn) the consumer layer's in_proj_ba rows [96][K] bf16: the finishers store their tile's b / a
                      // partial dot products [2][mtiles][96][NT] fp32 (sentinel ~0u) at xn instead of bf16(x_n)
};
// 【注】偏移校验，保证与 schedule.py 的 SHARED_B_EXT 打包格式一致。
static_assert(offsetof(SharedBExt, erstd) == 100 && offsetof(SharedBExt, ssq_prev) == 104 &&
                  offsetof(SharedBExt, cs) == 112,
              "SharedBExt's erstd fields (schedule.py SHARED_B_EXT)");
static_assert(sizeof(SharedBExt) == 128 && offsetof(SharedBExt, baw) == 120,
              "SharedBExt layout (schedule.py SHARED_B_EXT)");
// 【注】in_proj_ba 的权重行在两种 GDN 描述符（GdnDesc / GdnTDesc）里位于同一偏移，prologue 可以不区分类型直接读。
static_assert(offsetof(GdnDesc, ba_w) == offsetof(GdnTDesc, ba), "in_proj_ba's rows at one place in both GDN cores' descs");

// 【注】MKArgs：kernel 的参数（按值传入）。
// 【注】instrs：所有 SM 的指令拼接成的数组；sm_off：每个 SM 的指令在 instrs 里的起止偏移；descs：OpDesc 数组；
// 【注】counters：跨 SM 依赖计数器；ctr_count：每个计数器在一次 launch 内应增加的次数（计数器从不清零，跨 launch 单调递增，等待目标 = (epoch+1) × ctr_count）；epoch：[0] 本次 launch 的 epoch，[1] 已读到它的 CTA 数；
// 【注】rec：step record（本步 token 数 T 等）；draft / sm_draft：同一 launch 中 draft 模型的参数和每个 CTA 的第一条 draft 指令；
// 【注】draft_sampler / draft_aux：draft 开始前要等的两个计数器（采样器最后阶段=新 token 出来；最后一个 aux 层残差=draft 的输入）。
struct MKArgs {
  const Instr* instrs;
  const uint32_t* sm_off;
  const OpDesc* descs;
  uint32_t* counters;
  const uint32_t* ctr_count;
  uint32_t* epoch;  // [0] epoch, [1] CTAs that have read it (all launches)
  uint64_t* trace;  // (unused: null)
  const int32_t* rec;  // the step record (its token count T)
  uint64_t* strace; // (unused: null)
  uint32_t rec_param;  // 1: the record's header is the launch's RecParam; 0: its words at rec
  const dk::DkArgs* draft;   // the draft's arguments (its instruction lists are these; null: no draft in this launch)
  const uint32_t* sm_draft;  // [nsm]: each CTA's first draft instruction (null: none in the lists)
  uint32_t draft_sampler, draft_aux;  // the step's counters the draft waits for: the spec sampler's last phase (its
                                      // tokens), the last aux layer's residual (the draft's inputs)
};

// 【注】Smem：共享内存各区域的指针（每个 CTA 一份，在 kernel 开头算好）。
// 【注】stages：权重环；xb/sfb：B 操作数及其 NVFP4 缩放（2 个槽）；stg：暂存区；
// 【注】full/empty：环 stage 的 mbarrier（满=TMA 已写好，空=MMA 已读完）；dfull/dempty：两个 TMEM 累加缓冲的"MMA 完成 / epilogue 读完"；
// 【注】xfull/xempty：B 槽的"prologue 写好 / MMA 用完"；stg_full / stg2_full：暂存区的批量拷贝到达；
// 【注】pfull/pfree：AUX_SPLIT 时跨 CTA 写 B 的到达/空闲；red：prologue 归约暂存；xchg：epilogue 交换区；ba：GDN 的 b/a；tmem：TMEM 基址。
// 【注】mbarrier：共享内存中的 64 位硬件屏障对象，有 phase（相位）概念，可以统计"到达次数"和"异步拷贝到达的字节数"(expect_tx)，
// 【注】等待方用 parity（相位奇偶）等待某一相完成。TMA/tcgen05 等异步操作都通过它通知完成。
struct Smem {
  uint8_t* stages;
  uint8_t* xb;   // slot s's B operand at xb + s * B_SLOT_BYTES
  uint8_t* sfb;  // its NVFP4 scales at sfb + s * B_SLOT_BYTES
  uint8_t* stg;  // [STG_BYTES]
  uint64_t* full;
  uint64_t* empty;
  uint64_t* dfull;
  uint64_t* dempty;
  uint64_t* xfull;
  uint64_t* xempty;
  uint64_t* stg_full;
  uint64_t* stg2_full;  // in_proj_qkv's in_proj_ba rows (BA) in the staging buffer at BA_OFF
  uint64_t* pfull;      // [2] AUX_SPLIT: B slot s's token rows from the other CTA (its st.async bytes, this CTA's
                        // expect)
  uint64_t* pfree;      // [2] AUX_SPLIT: the other CTA's B slot s free for this CTA's rows (its relaxed arrival)
  float* red;   // [RED_FLOATS] prologue reductions
  float* xchg;  // [2][64][NT] epilogue exchange (EPI_SILU; shared B: each warp's 1 KB, its residual rows, then its B
                // words), then (shared B) SHARED_B_SM_BYTES at shared_b_sm(sm): no member of its own, as a 64-bit
                // field would be held by every role
  float* ba;    // [2][NT] the GDN core's b / a of this SM's item (in_proj_qkv's prologue, OpDesc::xn), in stg
  uint32_t tmem;
};
// 【注】RED_FLOATS：prologue 归约区大小 = [warp][2*NT]（b/a 部分和）+ [2][warp]（norm）。
constexpr int RED_FLOATS = (NPRO / 32) * 2 * NT + 2 * (NPRO / 32);  // [warp][2 NT] (b / a sums), [2][warp] (norms)

// 【注】---- 小工具函数：权重/操作数的地址计算 ----
// 【注】stages_per_mtile：一行权重占多少个 128 字节 stage（K 方向的 chunk 数）。NVFP4 每值 0.5 字节，FP8 1 字节，BF16 2 字节。
// weight bytes per row / 128-byte stages
__device__ __forceinline__ uint32_t stages_per_mtile(const OpDesc& d) {
  return (d.kind == KIND_NVFP4 ? d.K / 2 : d.kind == KIND_FP8 ? d.K : 2 * d.K) / 128;
}
// 【注】tile_row0：M tile mt 的第一行权重。paired（gate 与 up 合并）时，一个 M tile = 64 行 gate（h=0）+ 同一批输出的 64 行 up（h=1，
// 【注】up 在权重里从第 n_out 行开始）；否则就是普通的 mt*128。
// first weight row of M tile mt's half h. paired: an M tile is 64 gate rows (h = 0) and the 64 up rows (h = 1) of the
// same outputs
__device__ __forceinline__ uint32_t tile_row0(const OpDesc& d, uint32_t mt, int h) {
  return d.paired ? (h ? d.n_out : 0u) + mt * 64 : mt * 128;
}
// 【注】sf_atoms：M tile mt、K chunk kc 的权重缩放因子地址。vLLM 的 swizzle 布局 [rows/128][K/64][32][4][4]：
// 【注】每 128 行、每 64 个 K 值一个 512 字节原子；一个 128 字节 chunk = 256 个 NVFP4 值 = 4 个原子（2KB）。
// the weight-scale atoms of M tile mt's K chunk kc (4 k-steps, 2 KB): vLLM's swizzled layout
// ([rows/128][K/64][32][4][4] bytes), or for paired ops its copy in the paired tiles' order (paired tiles as rows)
__device__ __forceinline__ const uint8_t* sf_atoms(const OpDesc& d, uint32_t mt, uint32_t kc) {
  return reinterpret_cast<const uint8_t*>(d.sf) + ((size_t)mt * (d.K / 64) + kc * 4) * 512;
}
// 【注】acc_copy：累加器有两份，按 epoch 奇偶选择（本次 launch 用一份，同时下一次要用的另一份可以被提前清零）。
// the accumulator copy used by the launch with this epoch
__device__ __forceinline__ uint8_t* acc_copy(const OpDesc& d, uint32_t epoch) {
  return reinterpret_cast<uint8_t*>(d.acc + (epoch & 1) * d.acc_bytes);
}
// 【注】cnt_out：ACC_CNT 的 bf16 输出，同样按 epoch 奇偶在两份之间切换（p[2] 为两份之间的字节距离）。
// ACC_CNT: the op's bf16 output used by the launch with this epoch (val: two copies, p[2] bytes apart)
__device__ __forceinline__ uint8_t* cnt_out(const OpDesc& d, uint32_t epoch) {
  return reinterpret_cast<uint8_t*>(d.p[0] + (epoch & 1) * d.p[2]);
}
// 【注】ChunkRange：一条 GEMV 指令覆盖 stage 范围 [r0, r1)，即若干个 (M tile, K chunk)；这里描述它在 K 方向上的 chunk：
// 【注】spm=每 M tile 的 chunk 数，nck=本指令用到的 chunk 数，kc0=起始 chunk，n1=绕回(到 spm)前的 chunk 数。
// The instruction's K chunks kc0, kc0 + 1, ... (mod spm): nck of them, the first n1 before the wrap
struct ChunkRange {
  uint32_t spm, nck, kc0, n1;
};
__device__ __forceinline__ ChunkRange chunk_range(const Instr& in, const OpDesc& d) {
  const uint32_t spm = stages_per_mtile(d), nck = min(in.r1 - in.r0, spm), kc0 = in.r0 % spm;
  return ChunkRange{spm, nck, kc0, min(nck, spm - kc0)};
}
// 【注】chunk_slot：chunk kc 在本指令 B 缓冲里的位置（以 kc0 为 0 循环编号）；返回值 >= nck 说明不是本指令的 chunk。
// chunk kc's slot in the instruction's B buffer (>= nck: not one of its chunks)
__device__ __forceinline__ uint32_t chunk_slot(uint32_t kc, uint32_t kc0, uint32_t spm) {
  return kc >= kc0 ? kc - kc0 : kc + spm - kc0;
}
// 【注】park_max：本指令能停放到 TMEM 的 stage 数，受 aux 位、格式上限（NVFP4 9 个 / FP8 15 个）、自身 stage 数限制；BF16 不停放。
// the instruction's TMEM park slots (Instr::aux bits 8..15, schedule.py mark_park), at most its stages
__device__ __forceinline__ uint32_t park_max(const Instr& in, const OpDesc& d) {
  const uint32_t pslots = (in.aux >> AUX_PARK_SHIFT) & AUX_PARK_MASK;
  return d.kind != KIND_BF16 ? min(min(pslots, d.kind == KIND_NVFP4 ? MAX_PARK_NV : MAX_PARK_F8), in.r1 - in.r0) : 0u;
}
// 【注】AUX_PERM 的重排：停放块 = 从第 L 个 stage 开始的 P 个 stage。环位置 0..P-1 加载 stage L..L+P-1（先停放），
// 【注】位置 P..P+L-1 加载 stage 0..L-1，其余按原顺序。P=0 表示不重排（此时停放的就是最前面几个 stage）。
// AUX_PERM: the parked block, P stages from stage L (ring positions 0..P-1 of the instruction load stages L..L+P-1,
// positions P..P+L-1 stages 0..L-1, the rest in order); P = 0: no permutation (the parked stages are the first ones)
struct PermPL {
  uint32_t P, L;
};
// 【注】L 取 min(NSTAGE, 剩余 stage 数)：先装满一环的普通 stage。
__device__ __forceinline__ PermPL perm_pl(const Instr& in, const OpDesc& d) {
  const uint32_t nst = in.r1 - in.r0, pmax = park_max(in, d);
  if (!(in.aux & AUX_PERM) || pmax == 0 || pmax >= nst) return PermPL{0u, 0u};
  return PermPL{pmax, min((uint32_t)NSTAGE, nst - pmax)};
}
// 【注】perm_stage：环位置 q → 指令内相对 stage 号（上面描述的映射）。
// the instruction's stage (relative) at its ring position q
__device__ __forceinline__ uint32_t perm_stage(uint32_t q, const PermPL& pl) {
  return q < pl.P ? pl.L + q : q < pl.P + pl.L ? q - pl.P : q;
}

// 【注】================================ producer 角色（warp 4）================================
// 【注】TMA（Tensor Memory Accelerator）：Hopper/Blackwell 的硬件拷贝单元，一个线程给出"张量描述符(CUtensorMap) + 坐标"，
// 【注】硬件就把一整块 2D 数据从显存搬进共享内存（可带 swizzle），完成时把字节数报给 mbarrier。省线程、省寄存器。
// ------------------------------------------------------------------------------------------------ producer
// 【注】produce_gemv：一个 lane 发 TMA，把本指令的每个权重 stage 依次装进环。stg_count/stg_target：prologue 是否已暂存好输入，
// 【注】没好之前最多 pace 个 stage 在途；prod_n：写回已发出的环位置数，MMA warp 据此知道哪些 stage 可以停放。
// Warp W_PROD, warp-uniform, one elected lane issues. cc: ring stage position (slot, phase). Until this instruction's
// prologue has staged its inputs (stg_count >= stg_target), at most `pace` stages in flight.
__device__ __forceinline__ void produce_gemv(const Instr& in, const OpDesc& d, const Smem& sm, RingPos& cc,
                                             const volatile uint32_t& stg_count, uint32_t stg_target,
                                             volatile uint32_t* prod_n) {
  // 【注】bytes：每个 stage 期望到达的字节数（A 16KB，NVFP4 再加 2KB 缩放），用于 expect_tx。
  const uint32_t spm = stages_per_mtile(d);
  const bool nvf4 = d.kind == KIND_NVFP4;
  const uint32_t bytes = A_BYTES + (nvf4 ? SFA_BYTES : 0);
  // 【注】节流上限：aux 里给了就用 aux 的，否则用默认 PACE=3。
  const uint32_t pace =
      ((in.aux >> AUX_PACE_SHIFT) & AUX_PACE_MASK) ? (in.aux >> AUX_PACE_SHIFT) & AUX_PACE_MASK : PACE;
  const void* tmap = reinterpret_cast<const void*>(d.tmap);
  const PermPL pl = perm_pl(in, d);
  // 【注】遍历本指令的每个环位置 q：perm_stage 映射成实际 stage，再拆成 M tile（mt）和 K chunk（kc）。
  for (uint32_t q = 0; q < in.r1 - in.r0; q++) {
    const uint32_t st = in.r0 + perm_stage(q, pl), mt = st / spm, kc = st - mt * spm;
    // 【注】环里已有 >= NSTAGE 次使用时，先等这个槽的 empty 屏障（MMA 用完）。等待 parity 取 phase^1：等"上一轮"的释放。
    if (cc.n >= NSTAGE) mbar_wait(&sm.empty[cc.slot], cc.phase ^ 1);
    // 【注】节流：prologue 还没暂存完输入时，若在途 stage 已达 pace，就等第 (n - pace) 个 stage 的 full 完成（即它已落地），
    // 【注】或者 prologue 完成，二者任一满足就继续。mbar_test 是非阻塞查询，所以写成忙等循环。
    if (cc.n >= pace && stg_count < stg_target) {
      const uint32_t c = cc.n - pace;
      while (stg_count < stg_target && !mbar_test(&sm.full[c % NSTAGE], (c / NSTAGE) & 1)) {
      }
    }
    // 【注】elect_one：warp 中选一个 lane 执行（elect.sync），TMA 只需一个线程发出。
    if (elect_one()) {
      // 【注】mbar_expect_tx：在 full 屏障上登记"将有 bytes 字节到达"，TMA 拷完自动扣减，字节到齐 + 到达数满足时该相完成。
      uint64_t* bar = &sm.full[cc.slot];
      mbar_expect_tx(bar, bytes);
      // 【注】目标地址 = 环槽起点；L2 策略 evict_first：权重只读一次，提示 L2 优先淘汰，别挤掉激活等常用数据。
      uint8_t* dst = sm.stages + cc.slot * STAGE_BYTES;
      const uint64_t pol = l2_evict_first();
      // 【注】paired：两次 TMA，各 64 行，gate 半放在前 8KB，up 半放在后 8KB；坐标 (x = kc*128 字节, y = 行号)。
      if (d.paired) {
        tma_load_2d_pol(dst, tmap, kc * 128, tile_row0(d, mt, 0), bar, pol);
        tma_load_2d_pol(dst + A_BYTES / 2, tmap, kc * 128, tile_row0(d, mt, 1), bar, pol);
      } else {
        tma_load_2d_pol(dst, tmap, kc * 128, tile_row0(d, mt, 0), bar, pol);
      }
      // 【注】NVFP4 还要用普通 bulk 拷贝（cp.async.bulk，一维）把这个 chunk 的 2KB 权重缩放原子搬到 A 之后，同一个 full 屏障计字节。
      if (nvf4) bulk_g2s_pol(dst + A_BYTES, sf_atoms(d, mt, kc), SFA_BYTES, bar, pol);
    }
    // 【注】__syncwarp 让整个 warp 重新汇合；所有 lane 都推进 cc（环位置），保持 warp 内一致。
    __syncwarp();
    cc.next(NSTAGE);
    *prod_n = cc.n;  // ring positions issued (the MMA warp parks only issued stages)
  }
}

// 【注】================================ MMA 发射者（warp 5）================================
// 【注】tcgen05.mma：Blackwell 第五代 Tensor Core 指令。由单个线程发射，异步执行；A、B 通过"共享内存矩阵描述符"给出（A 也可以在 TMEM），
// 【注】累加器 D 在 TMEM。完成通过 tcgen05.commit 绑定到 mbarrier 通知。M=128 时 D 占 TMEM 的 128 个 lane。
// ------------------------------------------------------------------------------------------------ MMA issuer
// 【注】mma_gemv2：一个 lane 一次性发完整条指令（M tile 段循环 + stage 循环 + 等待 + 全部 tcgen05 操作），其它 lane 只推进 cc/seg。
// 【注】seg：M tile 段的位置，对应 2 个 TMEM 累加缓冲轮流用。np/t_park/pk0：已停放的 stage 数、停放区 TMEM 列、第一个停放 stage；
// 【注】bbar/bph：B 操作数就绪的屏障及其相位（在第一条 MMA 前才等，以便尽量早把 TMA 发出去）。
// Warp W_MMA: one elected lane issues the whole instruction in one run (the segment and stage loops, their waits, every
// tcgen05 op); the other lanes advance cc (ring stages) and seg (M-tile segments: the two accumulator buffers) past it.
// xb / sfb: its B operand and NVFP4 scales; np, t_park, pk0: its parked stages; bbar: B's barrier (phase bph)
template <int KIND>
__device__ __forceinline__ void mma_gemv2(const Instr& in, const OpDesc& d, const Smem& sm, const uint8_t* xb, const uint8_t* sfb,
                                          RingPos& cc, RingPos& seg, uint32_t np = 0, uint32_t t_park = 0, uint32_t pk0 = 0,
                                          uint64_t* bbar = nullptr, uint32_t bph = 0) {
  const uint32_t spm = stages_per_mtile(d), kc0 = in.r0 % spm, nst = in.r1 - in.r0;
  // 【注】PCOLS：每个停放槽的 TMEM 列数（NVFP4 48，FP8 32）。
  constexpr uint32_t PCOLS = KIND == KIND_NVFP4 ? PARK_NV_COLS : PARK_F8_COLS;
  if (elect_one()) {
    // 【注】共享内存矩阵描述符（64 位）：低 32 位 bits 0-13 = 起始地址>>4，bits 16-29 = LBO>>4；高 32 位 bits 0-13 = SBO>>4（即 bits 32-45），
    // 【注】bit 14（=bit 46）= 版本 1，bits 29-31（=bits 61-63）= swizzle 模式（2 = 128B swizzle）。
    // the descriptors carried from stage to stage (B chunk slot, park column, ring slot, scale slot), not rebuilt from
    // the stage index: they stay in uniform registers (no per-stage R2UR; the catch-up after B-ready is the issuer's
    // instructions, not the tensor pipe's)
    // 【注】A 描述符：环起点地址，SBO=1024 字节（8 行 × 128 字节的 swizzle 原子），128B swizzle。
    const uint32_t a_lo0 = (smem_u32(sm.stages) >> 4) & 0x3FFF, a_hi = (1024 >> 4) | (1u << 14) | (2u << 29);
    // 【注】B 描述符：B 缓冲起点，LBO=128 字节（K 方向相邻 16 字节组的距离 = NT 行 × 16 字节），SBO=1024，无 swizzle。
    const uint32_t b_lo0 = ((smem_u32(xb) >> 4) & 0x3FFF) | ((128u >> 4) << 16), b_hi = (1024 >> 4) | (1u << 14);
    // 【注】缩放因子描述符（同 sf_desc：SBO=128 字节）：sb_lo0 为 B 缩放起点；sa_lo0 为环中第一个 stage 的 SFA 起点。
    const uint32_t s_hi = (128 >> 4) | (1u << 14), sb_lo0 = (smem_u32(sfb) >> 4) & 0x3FFF;
    const uint32_t sa_lo0 = (smem_u32(sm.stages + A_BYTES) >> 4) & 0x3FFF;
    // 【注】B_KSTEP：每个 MMA k-step 覆盖 32 字节 K = 2 个 16 字节组，每组 NT=8 行 × 16 字节 = 128 字节，共 256 字节，以 16 字节为单位 = 16；
    // 【注】SB16：一个 stage 的字节数 / 16，用于在描述符地址字段里按环槽前进。
    constexpr uint32_t B_KSTEP = 256 >> 4, SB16 = STAGE_BYTES >> 4;
    // 【注】在局部副本上推进，最后统一更新；停放的 stage 已经占了前 np 个环位置，先跳过它们。
    RingPos r = cc, sg = seg;
    r.advance(np, NSTAGE);  // (the parked stages' ring positions)
    uint32_t l = 0;         // the stage's chunk slot in B (chunk_slot of its K chunk: stage 0 is chunk kc0)
    uint32_t sc = 0;        // the stage's NVFP4 scale slot ((instruction stage) & 1)
    uint32_t kc = kc0;      // the segment's first K chunk
    // 【注】外层循环：按 M tile 段走。一段 = 同一个 M tile 内连续的 n 个 stage（K 方向），累加到同一个 TMEM 缓冲。
    for (uint32_t k = 0; k < nst;) {  // k: the segment's first stage's index in the instruction
      const uint32_t n = min(nst - k, spm - kc);  // stages of this M-tile segment
      // 【注】这个累加缓冲之前被用过（>= 2 次）时，先等 epilogue 读完（dempty）。
      if (sg.n >= 2) mbar_wait(&sm.dempty[sg.slot], sg.phase ^ 1);
      // 【注】tcgen05.fence::after_thread_sync：在线程同步（如 mbarrier 等待）之后，保证后续 tcgen05 操作排在同步之后。
      tc_fence_after();
      // 【注】本段累加器在 TMEM 的列：基址 + 缓冲号 × NT（每个缓冲 8 列）。
      const uint32_t t_d = sm.tmem + sg.slot * NT;
      for (uint32_t i = 0; i < n;) {  // segment stage i = the instruction's stage k + i
        // 【注】已停放的 stage：A 在 TMEM，无需等环；第一次用到 B 时才等 B 就绪。
        if (KIND != KIND_BF16 && k + i >= pk0 && k + i < pk0 + np) {
          // parked stages pk0..pk0 + np - 1 (no waits): the instruction's first np ring positions, already released
          // (pk0 = 0, or AUX_PERM's L: perm_stage), in TMEM at t_park + p * PCOLS (A, then an NVFP4 stage's weight
          // scales); B's wait right before the first MMA
          if (bbar) {
            mbar_wait(bbar, bph);
            bbar = nullptr;
            tc_fence_after();
          }
          // 【注】m：本段内连续的停放 stage 数；ta：该停放槽 A 的 TMEM 列。
          const uint32_t m = min(n - i, pk0 + np - k - i);
          uint32_t p = k + i - pk0, ta = t_park + p * PCOLS;
          for (uint32_t j = 0; j < m; j++) {
            // 【注】b_lo：本 stage 对应的 B chunk 的描述符低位（每 chunk 1024 字节 = 64 个 16 字节单位）。
            const uint32_t b_lo = b_lo0 + l * (CHUNK_B >> 4);
            uint32_t ss = 0, sfa = 0;
            // 【注】NVFP4：先用 tcgen05.cp 把本 chunk 的 B 缩放拷到缩放槽 +16/+20 列；A 的缩放已随停放一起在 TMEM 里（ta+32，第 9 槽要回退）。
            if (KIND == KIND_NVFP4) {
              ss = sm.tmem + T_SC + sc * SC_COLS;
              const uint32_t sb = sb_lo0 + l * (SFB_CHUNK >> 4);
              // the B scales: k-steps 0, 1 at columns 16, 18, k-steps 2, 3 at columns 20, 22
              tc_cp_32x128b_x4(ss + 16, ((uint64_t)s_hi << 32) | sb);
              tc_cp_32x128b_x4(ss + 20, ((uint64_t)s_hi << 32) | (sb + (SFB_HALF >> 4)));
              sfa = ta + 32 - (p == PARK_NV9 ? PARK9_SF_BACK : 0u);  // (the extra slot's weight scales: park_nv_sf)
            }
// 【注】每个 stage（128 字节 K）分 4 个 k-step 发 MMA。A 来自 TMEM（_ts 版本），每 k-step 8 列；acc=0 表示第一条覆盖写、其余累加。
#pragma unroll
            for (uint32_t q = 0; q < 4; q++) {
              const uint64_t bd = ((uint64_t)b_hi << 32) | (b_lo + B_KSTEP * q);
              const uint32_t acc = (i + j > 0 || q > 0) ? 1u : 0u;
              if (KIND == KIND_NVFP4) tc_mma_nvf4_ts(t_d, ta + 8 * q, bd, IDESC_NVF4, acc, sfa + 4 * q, ss + 16 + 2 * q);
              else tc_mma_f8_ts(t_d, ta + 8 * q, bd, IDESC_F8, acc);
            }
            // 【注】推进：停放槽号、TMEM 列、B chunk 槽（到 spm 绕回）、缩放槽（0/1 交替）。
            p++;
            ta += PCOLS;
            if (++l == spm) l = 0;
            sc ^= 1u;
          }
          i += m;
          continue;
        }
        // 【注】环里的 stage：先阻塞等下一个 stage 到达，然后对后续已到达的 stage 用非阻塞测试一路发下去（减少等待次数）；
        // 【注】如果停放块在本段后面开始，就只发到停放块之前（lim）。
        // ring stages, up to the parked block if it starts later in the segment: a wait for the next one, then it and
        // every following one that has landed already (a non-blocking test per stage)
        const uint32_t lim = (KIND != KIND_BF16 && np && k + i < pk0) ? min(n, pk0 - k) : n;
        // 【注】等 full 屏障：这个环槽的 TMA 数据（和缩放）已全部到达。
        mbar_wait(&sm.full[r.slot], r.phase);
        // 【注】第一次真正要用 B 之前等 B 就绪（prologue 写完 B 并 arrive xfull）。
        if (bbar) {
          mbar_wait(bbar, bph);
          bbar = nullptr;
        }
        do {
          tc_fence_after();
          // 【注】a_lo：当前环槽 A 的地址；b_lo：当前 chunk 的 B 地址。
          const uint32_t a_lo = a_lo0 + r.slot * SB16, b_lo = b_lo0 + l * (CHUNK_B >> 4);
          uint32_t ss = 0;
          // 【注】NVFP4：MMA 之前用 tcgen05.cp 把环槽里的权重缩放原子（4 个 k-step）和 B 缩放拷进 TMEM 缩放槽；
          // 【注】tcgen05 指令按发射顺序执行，所以缩放槽两个轮换即可，不需要屏障。
          // NVFP4: the stage's scales into its scale slot right before its MMAs (tcgen05.cp of the ring slot's
          // weight-scale atoms and the chunk's B scales), executed in order with the MMAs: the slots need no barrier
          if (KIND == KIND_NVFP4) {
            ss = sm.tmem + T_SC + sc * SC_COLS;
            const uint32_t sb = sb_lo0 + l * (SFB_CHUNK >> 4), sa = sa_lo0 + r.slot * SB16;
            tc_cp_32x128b_x4(ss + 16, ((uint64_t)s_hi << 32) | sb);
            tc_cp_32x128b_x4(ss + 20, ((uint64_t)s_hi << 32) | (sb + (SFB_HALF >> 4)));
#pragma unroll
            for (uint32_t q = 0; q < 4; q++) tc_cp_32x128b_x4(ss + 4 * q, ((uint64_t)s_hi << 32) | (sa + 32 * q));
          }
// 【注】4 个 k-step 的 MMA：A 描述符每步前进 32 字节（swizzle 内地址 +2 个 16 字节单位），B 每步前进 256 字节。
#pragma unroll
          for (uint32_t q = 0; q < 4; q++) {
            const uint64_t ad = ((uint64_t)a_hi << 32) | (a_lo + 2 * q);
            const uint64_t bd = ((uint64_t)b_hi << 32) | (b_lo + B_KSTEP * q);
            const uint32_t acc = (i > 0 || q > 0) ? 1u : 0u;
            if (KIND == KIND_NVFP4) tc_mma_nvf4(t_d, ad, bd, IDESC_NVF4, acc, ss + 4 * q, ss + 16 + 2 * q);
            else if (KIND == KIND_FP8) tc_mma_f8(t_d, ad, bd, IDESC_F8, acc);
            else tc_mma_bf16(t_d, ad, bd, IDESC_BF16, acc);
          }
          // 【注】tcgen05.commit：当前面发出的所有 MMA 完成后，在 empty[槽] 上 arrive，通知 producer 这个环槽可以复用。
          tc_commit(&sm.empty[r.slot]);
          r.next(NSTAGE);
          if (++l == spm) l = 0;
          sc ^= 1u;
          i++;
        // 【注】继续发下一个 stage 的条件：没到 lim 且它的数据已经到了（非阻塞测试）。
        } while (i < lim && mbar_test(&sm.full[r.slot], r.phase));
      }
      // 【注】一段结束：commit 到 dfull[缓冲]，MMA 全部完成时通知 epilogue 来读累加结果；切换到另一个累加缓冲。
      tc_commit(&sm.dfull[sg.slot]);
      sg.next(2);
      k += n;
      kc = 0;
    }
  }
  // 【注】其余 lane 不发指令，只按相同规则推进 cc（nst 个环位置）和 seg（本指令跨越的 M tile 段数 nseg），与发射 lane 保持一致。
  __syncwarp();
  // every lane: the instruction's ring positions (np parked + nst - np in the ring) and its M-tile segments
  const uint32_t n0 = min(nst, spm - kc0);
  const uint32_t nseg = nst == 0 ? 0u : 1u + (nst - n0 + spm - 1) / spm;
  cc.advance(nst, NSTAGE);
  seg.advance(nseg, 2);
}

// 【注】================================ epilogue 角色（warp 0..3）================================
// 【注】epilogue 从 TMEM 读出累加结果（每线程 = 一行权重 = 一个输出通道，8 列 = 8 个 token），做缩放、激活、归约后写到全局内存。
// ------------------------------------------------------------------------------------------------ epilogue
// 【注】silu_quant_tile：EPI_SILU 的一个 paired M tile（行 0..63 gate，64..127 up）：act = bf16(silu(bf16(alpha·g)) × bf16(alpha·u))，
// 【注】再按 vLLM 的 NVFP4 方式量化（用消费者的全局缩放），直接写成下一个 op（down_proj）B 布局的 codes 和 e4m3 缩放（PRO_ACT 读）。
// EPI_SILU, a paired gate||up M tile's sums v (rows 0..63 gate, 64..127 up): act = bf16(silu(bf16(alpha g)) *
// bf16(alpha u)) in vLLM's NVFP4 quantization (the consumer's global scale; 16 outputs per 16 lanes, an even lane
// converts two), the codes and e4m3 scales in the consumer's B layout (PRO_ACT); xchg: 64 x NT floats
__device__ __forceinline__ void silu_quant_tile(const OpDesc& d, uint32_t mt, int ept, int lane, const float (&v)[NT],
                                                float* xchg, uint32_t T) {
  // both halves quantize: the gate half (ept < 64) the even token rows, the up half the odd ones; xchg[o][t] carries
  // the up value of an even row and the gate value of an odd row. A half's rows are computed side by side (their
  // shuffle chains interleave; the rows by static register indices)
  // 【注】NH=4：每个线程处理 8 个 token 行中的 4 行。gate 线程（ept<64）负责偶数行，up 线程负责奇数行。
  constexpr int NH = NT / 2;
  static_assert(NT % 2 == 0, "token rows in pairs");
  // 【注】ept：epilogue 线程号 0..127 = TMEM lane = 本 M tile 内的权重行；>=64 是 up 半。o = 本 tile 内的输出序号 0..63。
  const bool is_up = ept >= 64;
  const int o = ept & 63;  // the output (the consumer's K index within the tile)
// 【注】交换：每个线程把"对方负责的那些行"的值写进 xchg[o][t]（gate 线程写奇数行的 gate 值，up 线程写偶数行的 up 值），
// 【注】同步后各自读回对方的值，这样每个线程都拿齐 g 和 u。
#pragma unroll
  for (int k = 0; k < NH; k++) xchg[o * NT + 2 * k + (is_up ? 0 : 1)] = is_up ? v[2 * k] : v[2 * k + 1];
  named_sync(BAR_EPI, 128);
  // 【注】act：消费者（down_proj）的 B 操作数缓冲（p[0]，PRO_ACT 按绝对 chunk 读取）。
  const float gs = d.act_gs, alpha = d.alpha;
  uint8_t* act = reinterpret_cast<uint8_t*>(d.p[0]);
  // 【注】oo：全局 K 下标（每个 paired tile 产出 64 个输出）。一个 NVFP4 chunk = 256 个值 = 128 字节：c = chunk 号，b = chunk 内字节号（2 值/字节）。
  // 【注】codes 地址按 B 布局 [16 字节组][行][16 字节]：组号 b/16、组内 b%16，行 t 再加 t*16。
  const uint32_t oo = mt * 64 + o;  // chunk c, byte b of its codes
  const uint32_t c = oo / 256, b = (oo % 256) / 2;
  uint8_t* codes = act + c * CHUNK_B + (b / 16) * 128 + (b % 16);
  // 【注】缩放区在所有 codes（n_out/256 个 chunk）之后，位置由 sfb_pos 给出（行 0；行 t 再加 t*16）。
  uint8_t* scales = act + (d.n_out / 256) * CHUNK_B + sfb_pos(c, (oo % 256) / 16, 0);
  float x[NH], amax[NH];
#pragma unroll
  // 【注】算 x = bf16(silu(bf16(alpha·g)) · bf16(alpha·u))，每一步都 round 到 bf16，复现 vLLM 非融合实现的逐步舍入（bit 级一致）。
  for (int k = 0; k < NH; k++) {  // row t = 2 k + is_up
    const float own_sum = is_up ? v[2 * k + 1] : v[2 * k], other_sum = xchg[o * NT + 2 * k + (is_up ? 1 : 0)];
    const float g = bf16_round(alpha * (is_up ? other_sum : own_sum)),
                u = bf16_round(alpha * (is_up ? own_sum : other_sum));
    x[k] = bf16_round(silu_f32(g) * u);
    amax[k] = fabsf(x[k]);
  }
// 【注】NVFP4 块 = 16 个连续输出 = warp 中 16 个连续 lane；xor 1..8 的蝶形 shuffle 求这 16 个 lane 的 |x| 最大值。
#pragma unroll
  for (int s = 1; s < 16; s <<= 1)
#pragma unroll
    for (int k = 0; k < NH; k++) amax[k] = fmaxf(amax[k], __shfl_xor_sync(0xffffffffu, amax[k], s));
#pragma unroll
  // 【注】vLLM 的 NVFP4 量化：块缩放 sf = e4m3(gs · amax / 6)（6 是 e2m1 能表示的最大值），每个值乘 osc = 1/(sf/gs) 后转 e2m1。
  for (int k = 0; k < NH; k++) {
    const int t = 2 * k + (is_up ? 1 : 0);
    const __nv_fp8_e4m3 sf(gs * (amax[k] * rcp_approx_ftz(6.0f)));
    const float sfq = float(sf);
    const float osc = sfq != 0.f ? rcp_approx_ftz(sfq * rcp_approx_ftz(gs)) : 0.f;
    // 【注】偶数 lane 把自己和邻居（xor 1）的两个值打包成 1 字节（两个 4bit），按 (lane>>1)&3 移到 32 位字的对应字节；
    // 【注】再经 xor 2、xor 4 两次 OR 合并，8 个 lane 一组凑齐 8 个值 = 4 字节。
    const float xn = __shfl_xor_sync(0xffffffffu, x[k], 1);
    uint32_t w = (lane & 1) ? 0u : f32x2_to_e2m1x2(x[k] * osc, xn * osc) << (8 * ((lane >> 1) & 3));
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    // 【注】只写有效 token 行：每 8 个 lane 由 lane%8==0 写 4 字节 codes，每 16 个 lane 由 lane%16==0 写 1 字节缩放。
    if (t < (int)T) {
      if ((lane & 7) == 0) *reinterpret_cast<uint32_t*>(codes + t * 16) = w;
      if ((lane & 15) == 0) scales[t * 16] = *reinterpret_cast<const uint8_t*>(&sf);
    }
  }
}

// 【注】rms_rsqrt5120：与 PyTorch 的 rsqrtf(s/5120 + eps) 逐 bit 相同（对 eps=1e-6、1e-5 的所有 s），但更短：
// 【注】除法用三条 FMA（乘 1/5120 的近似倒数 0x394ccccd 再做一次误差修正）替代 div.rn，然后 rsqrt.approx.ftz。
// 【注】只在 s 为非规格化数时可能不同（舍入仍一致）；s=+inf 单独处理。
// rsqrtf(s / 5120.f + eps) bit for bit (every s, at eps 1e-6 and 1e-5) as a short chain: div.rn's fast path as three
// FMAs with its reciprocal 0x394ccccd (no FCHK / slow path: it differs only for denormal s, rounding the same, and s =
// +inf, selected), then rsqrt.approx.ftz unscaled (argument >= eps: schedule.py asserts it)
__device__ __forceinline__ float rms_rsqrt5120(float s, float eps) {
  // 【注】r1 ≈ 1/5120；q0 = s·r1；e = s - q0·5120（余数）；q = q0 + r1·e（一次牛顿修正，得到正确舍入的商）。
  const float r1 = __uint_as_float(0x394ccccdu);
  const float q0 = __fmaf_rn(r1, s, 0.f), e = __fmaf_rn(q0, -5120.f, s), q = __fmaf_rn(r1, e, q0);
  float y;
  // 【注】PTX 内联汇编：rsqrt.approx.ftz.f32 = 硬件近似倒数平方根（flush-to-zero）。
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(q + eps));
  return s == __uint_as_float(0x7f800000u) ? 0.f : y;
}
// 【注】---- FIN 与共享 B（shared B）----
// 【注】FIN（finisher）：一个输出 M tile 的 K 方向可能被切给好几条指令（"部分"，part，分布在不同 SM 上，即 split-K）。
// 【注】FIN 模式下不用原子加：后面的部分把 fp32 部分和写到 fslots，tile 的第一部分（finisher）等齐后按固定顺序求和（确定性），
// 【注】然后产出 bf16 输出，或在共享 B 模式下直接为下一个 RMSNorm 消费者构建 B 操作数。
// 【注】FIN_MAXP：每 tile 最多 8 个部分；FIN_W：每部分每行 3 个 16 字节字，每字 = 3 行的和 + 1 个 tag（3×3=9 >= NT 行）。
constexpr uint32_t FIN_MAXP = 8;  // (FIN) parts per M tile (schedule.py)
constexpr uint32_t FIN_W = 3;     // (FIN) 16-byte words per part and row: {3 rows' sums, tag} (rows 3k .. 3k + 2)
// 【注】AUX_SHARED_B（bit4，与 AUX_FAPRE 同一个 bit，但用在不同 op 上）：FIN op 的指令上，表示它的 finisher 要构建 norm 消费者的 B。
// 【注】放在指令字里是因为 epilogue 反正持有指令；描述符里的 shared_b_cons 没有寄存器可放。
// Instr::aux bit 4 (schedule.py AUX_SHARED_B) on a FIN op's instructions: its finishers build the norm consumer's B
// (the flag in the instruction word, which the epilogue holds anyway, not the descriptor's shared_b_cons: no register
// for it)
constexpr uint32_t AUX_SHARED_B = 1u << 4;
// 【注】共享 B 在 epilogue 交换区之后的共享内存布局：[4][128] 每个 epilogue warp 的 SharedBExt 副本，[4][NT] 平方和，
// 【注】[4][32] bf16 norm 权重，aux 计数，再加 [4][NT] 的 c_t。下面几个常量是各子区的偏移。
// (shared B) past the epilogue exchange: [4][128] each epilogue warp's SharedBExt copy, [4][NT] fp32 the tile's sums of
// squares per warp, [4][32] bf16 each warp's channels of the norm weight, the aux count
constexpr int SHARED_B_SM_BYTES = 4 * 128 + 4 * NT * 4 + 4 * 64 + 16 + 4 * NT * 4;
constexpr int SHARED_B_CT_OFF = 4 * 128 + 4 * NT * 4 + 4 * 64 + 16;  // (erstd) each warp's c_t of the NT rows
constexpr int SHARED_B_SSQ_OFF = 512;  // (shared B) the tile's sums of squares [4][NT], past the SharedBExt copies
constexpr int SHARED_B_NW_OFF = 640;   // (shared B) each warp's channels of the norm weight [4][32]
// 【注】aux 层（其残差要喂给 draft 模型的层）的 finisher 每写完一组 draft 行就在共享内存计数 +1（epilogue 用 st.release.cta），
// 【注】再由 warp 6 lane 1 统一 release 到全局的 draft 计数器（SharedBExt::aux_ctr）。
// 【注】不让 epilogue 自己做 gpu 范围的 release，是因为那会排在本 SM 正在进行的 TMA 加载后面，拖慢 epilogue。
// (shared B) the aux finishers' rows written (+1 each, st.release.cta by the epilogue): warp 6 lane 1 releases them to
// the draft's counter (SharedBExt::aux_ctr), off the epilogue warps (a gpu-scope release waits behind the SM's TMA
// loads)
constexpr int SHARED_B_DRAFT_ROWS_OFF = 4 * 128 + 4 * NT * 4 + 4 * 64;
// 【注】AUX_DRAFT_ROWS（bit5）：aux 层 down_proj 的 finisher 指令（它要产出给 draft 的残差行）。
// Instr::aux bit 5 (schedule.py AUX_DRAFT_ROWS): a finisher instruction of an aux layer's down (its residual rows for
// the draft)
constexpr uint32_t AUX_DRAFT_ROWS = 1u << 5;
// 【注】shared_b_sm：共享 B 区的起点 = xchg 之后（跳过 [2][64][NT] 个 float 的 EPI_SILU 交换区）。
// 【注】FIN_PC：finisher 同时在途读取 4 个后续部分的字。
__device__ __forceinline__ uint8_t* shared_b_sm(const Smem& sm) { return reinterpret_cast<uint8_t*>(sm.xchg + 2 * 64 * NT); }
constexpr int FIN_PC = 4;  // (FIN) the later parts' words a first part has in flight at once (this many parts' NT rows)
// 【注】st.relaxed.gpu：16 字节的 relaxed 全局存储（不带顺序保证，但保证 16 字节原子可见，消费者靠 tag 判断是否写完）。
__device__ __forceinline__ void st_relaxed_v4(uint32_t* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// 【注】rs_sum8：每个 lane 有 8 行（token）的值，对整个 warp 求和，结束时 lane l 持有第 l>>2 行的和。
// 【注】技巧：先按 xor 16/8/4 把"一半的行"交换给对方（每步要处理的行数减半），只用 9 次 shuffle，而 8 次独立蝶形归约要 40 次。
// 【注】注意求和顺序是固定的，所以结果确定。
// (shared B) 8 values per lane reduced over the warp, lane l ending with the sum for row l >> 2 (one order, in 9
// shuffles where 8 butterflies take 40): halves exchanged at xor 16 (rows 4 b4 + i), 8 (rows 4 b4 + 2 b3 + j), 4 (row 4
// b4 + 2 b3 + b2), each lane's own value first, then a butterfly over xor 2, 1
__device__ __forceinline__ float rs_sum8(const float (&v)[NT], int lane) {
  static_assert(NT == 8, "rs_sum8");
  const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
  float u[4], w[2];
#pragma unroll
  // 【注】第一步：bit4 决定保留前 4 行还是后 4 行，把另一半发给 xor 16 的 lane 并加上对方发来的；之后每个 lane 只需处理 4 行。
  for (int i = 0; i < 4; i++) {
    const float keep = b4 ? v[i + 4] : v[i], send = b4 ? v[i] : v[i + 4];
    u[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  // 【注】第二步：同理按 bit3 在 xor 8 上再折半到 2 行。
  for (int j = 0; j < 2; j++) {
    const float keep = b3 ? u[j + 2] : u[j], send = b3 ? u[j] : u[j + 2];
    w[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  float z;
  // 【注】第三步：按 bit2 在 xor 4 上折半到 1 行；此时 lane 持有第 4·b4 + 2·b3 + b2 行的部分和。
  {
    const float keep = b2 ? w[1] : w[0], send = b2 ? w[0] : w[1];
    z = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  // 【注】最后在 xor 2、1 上普通蝶形归约，4 个 lane 一组得到同一行的总和。
  z += __shfl_xor_sync(0xffffffffu, z, 2);
  z += __shfl_xor_sync(0xffffffffu, z, 1);
  return z;
}
// (shared B) the maximum of 8 values per lane over each 16-lane half (an NVFP4 block), lane l ending with the maximum
// for row (l >> 1) & 7: halves exchanged at xor 8 (rows 4 b3 + i), 4, 2, then xor 1
// 【注】rs_max8：同样的技巧求每 16-lane 半 warp（一个 NVFP4 块）上 8 行的最大值，lane l 得到第 (l>>1)&7 行的最大值。
__device__ __forceinline__ float rs_max8(const float (&v)[NT], int lane) {
  const bool b3 = lane & 8, b2 = lane & 4, b1 = lane & 2;
  float u[4], w[2];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float keep = b3 ? v[i + 4] : v[i], send = b3 ? v[i] : v[i + 4];
    u[i] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float keep = b2 ? u[j + 2] : u[j], send = b2 ? u[j] : u[j + 2];
    w[j] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 4));
  }
  float z;
  {
    const float keep = b1 ? w[1] : w[0], send = b1 ? w[0] : w[1];
    z = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 2));
  }
  return fmaxf(z, __shfl_xor_sync(0xffffffffu, z, 1));
}
// 【注】shared_b_centre（erstd 模式）：c_t = 2^(floor(log2 rstd_prev_t) - 1)。用"上一个边界"（上一次 RMSNorm）的 rstd 取 2 的幂（只保留
// 【注】符号+指数位：& 0xff800000），再乘 0.5 给残差增长留余量；第一个边界直接用 0.5。tile 0 的 finisher 把 c_t 发布到 cs，并把
// 【注】下一 parity 的副本复位为哨兵。目的：finisher 先用 c_t 近似缩放、量化出 B，真正的 rstd 留给消费者的 epilogue 去乘 f_t = rstd_t / c_t。
// (shared B) c_t = 2^(floor(log2 rstd_prev_t) - 1): the previous boundary's rstd of row t (its 40 slots in the
// exchange's order) as a power of 2 (bits & 0xff800000) times the headroom 0.5 for the residual's growth (0.5 at the
// first boundary), into ct; tile 0's finisher publishes it (cs) and resets the next parity's copy
__device__ __forceinline__ void shared_b_centre(const SharedBExt& e, uint32_t mt, int q, uint32_t ct, int lane, uint32_t epoch,
                                                uint32_t T) {
  float c = 0.5f;
  if (e.ssq_prev) {
    // 【注】读上一边界各 M tile 的平方和槽（每 lane 读 tile lane 和 lane+32 两个）；~0u 是"未写"的哨兵，没写齐就整 warp 重读。
    // 【注】英文注释说这些值一个 op 之前就写完了，重读只是为了规则正确而不是真要等。
    const uint32_t* const sp = reinterpret_cast<const uint32_t*>(e.ssq_prev) + (size_t)(epoch & 1u) * e.mtiles * NT;
    const uint32_t ta = (uint32_t)lane, tb = (uint32_t)lane + 32;
    const bool ha = ta < e.mtiles, hb = tb < e.mtiles, h4 = T > 4;  // (rows 4-7's words are written only at T > 4)
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
    bool is_missing;
    do {  // (complete an op ago: the re-poll is for the rule, not the time)
      if (ha) {
        a0 = ld_relaxed_v4(sp + ta * NT);
        if (h4) a1 = ld_relaxed_v4(sp + ta * NT + 4);
      }
      if (hb) {
        b0 = ld_relaxed_v4(sp + tb * NT);
        if (h4) b1 = ld_relaxed_v4(sp + tb * NT + 4);
      }
      is_missing = (ha && (a0.w == ~0u || (h4 && a1.w == ~0u))) || (hb && (b0.w == ~0u || (h4 && b1.w == ~0u)));
    } while (__any_sync(0xffffffffu, is_missing));
    const uint32_t av[NT] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t bv[NT] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    float rs[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float v = ha ? __uint_as_float(av[t]) : 0.f;
      if (hb) v = v + __uint_as_float(bv[t]);
      rs[t] = v;
    }
    // 【注】所有 tile 的平方和相加后算 rstd；& 0xff800000 截成 2 的幂，再 ×0.5。
    const float r = rms_rsqrt5120(rs_sum8(rs, lane), e.eps);  // (row lane >> 2's)
    c = __uint_as_float(__float_as_uint(r) & 0xff800000u) * 0.5f;
  }
  // 【注】每 4 个 lane 中的第一个写出该行的 c_t 到共享内存 ct。
  if (!(lane & 3)) sts_f32(ct + (lane >> 2) * 4, c);
  // 【注】tile 0 的 warp 0 负责全局发布：写本 parity 的 cs，并把另一 parity 复位为哨兵 ~0u，供下一次 launch 使用。
  if (mt == 0 && q == 0 && !(lane & 3)) {
    uint32_t* const cs = reinterpret_cast<uint32_t*>(e.cs);
    st_relaxed_b32(cs + (epoch & 1u) * NT + (lane >> 2), __float_as_uint(c));
    cs[((epoch & 1u) ^ 1u) * NT + (lane >> 2)] = ~0u;
  }
  __syncwarp();
}
// 【注】shared_b_reset：把 finisher 各输出的"下一 parity"副本复位成哨兵（本 tile、本 warp 的 32 个通道、全部 NT 行）。
// 【注】在指令开始时做，不在关键路径上。上一次 launch 读的是这一份，本次 launch 读的是另一份，所以可以安全复位。
// 【注】哨兵约定：FP8 codes 用 0xFF 字节，NVFP4 codes 用 0x8 半字节（-0），缩放用 0xFF，fp32 用全 1，bf16 用 0xFFFF；
// 【注】生产者保证不会写出这些值（遇到就改写成别的等价值），消费者看到哨兵就知道"还没写到"。这就是"validated hand-off"：
// 【注】不用计数器+acquire，消费者直接读数据并校验。
// (shared B) the next parity's copies of a finisher's outputs back to their sentinels (its tile mt, this warp's 32
// channels, all NT rows): at its instruction's start, off the tile's path (the previous launch read them; this one
// reads the other parity)
__device__ __forceinline__ void shared_b_reset(const SharedBExt& e, uint32_t mt, int q, int lane, uint32_t epoch) {
  constexpr uint32_t K = K_NORM;
  const uint32_t c = mt * 128 + q * 32 + lane, npar = (epoch & 1u) ^ 1u;
  uint8_t* const bn = reinterpret_cast<uint8_t*>(e.b) + (size_t)npar * e.b_stride;
  // 【注】FP8 消费者：本 tile 的 128 个 K 值 = 一个 FP8 chunk；本 warp 32 个通道 = 2 个 16 字节组，NT 行 → 16 个 lane 各写 16 字节。
  if (e.kind == KIND_FP8) {
    if (lane < 2 * NT)
      *reinterpret_cast<uint4*>(bn + (size_t)mt * CHUNK_B + (2 * q + lane / NT) * 128 + (lane % NT) * 16) =
          make_uint4(~0u, ~0u, ~0u, ~0u);
  } else {
    // 【注】NVFP4：一个 chunk = 256 值 = 2 个 M tile，kc = mt/2，h = 哪一半；本 warp 32 个通道 = 16 字节组 4h+q。
    // 【注】codes 写 0x88..（哨兵半字节 0x8），缩放写 0xFF。
    const uint32_t kc = mt >> 1, h = mt & 1u;
    if (lane < NT)
      *reinterpret_cast<uint4*>(bn + (size_t)kc * CHUNK_B + (4 * h + q) * 128 + lane * 16) =
          make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    if (lane < 2 * NT) {  // (lane: the block 8 h + 2 q + lane / NT's scale of row lane % NT)
      const uint32_t blk = h * 8 + 2 * q + lane / NT;
      bn[(size_t)(K / 256) * CHUNK_B + sfb_pos(kc, blk, lane % NT)] = 0xffu;
    }
  }
  // 【注】xs：给下一个 finisher 当残差用的 x（bf16 或 fp32），复位成哨兵。
  if (e.xs) {
    if (e.x_bf16) {
      uint16_t* const xr = reinterpret_cast<uint16_t*>(e.xs) + (size_t)npar * NT * K + c;
#pragma unroll
      for (int t = 0; t < NT; t++) xr[t * K] = 0xffffu;
    } else {
      uint32_t* const xr = reinterpret_cast<uint32_t*>(e.xs) + (size_t)npar * NT * K + c;
#pragma unroll
      for (int t = 0; t < NT; t++) xr[t * K] = ~0u;
    }
  }
  // 【注】xn + baw：本 tile 的 [96][NT] b/a 部分点积（fp32），共 192 个 16 字节字，由 4 个 warp 的 128 个线程分两轮复位。
  if (e.xn && e.baw) {  // the tile's [96][NT] b / a partials, 192 16-byte words over the 4 warps
    uint4* const pr = reinterpret_cast<uint4*>(reinterpret_cast<uint32_t*>(e.xn) + ((size_t)npar * e.mtiles + mt) * BA_OUT * NT);
    const uint32_t ept = (uint32_t)q * 32 + lane;
    pr[ept] = make_uint4(~0u, ~0u, ~0u, ~0u);
    if (ept < BA_OUT * NT / 4 - 128) pr[128 + ept] = make_uint4(~0u, ~0u, ~0u, ~0u);
  // 【注】仅 xn：bf16(x_n)（in_proj_ba 的输入）复位成 0xFFFF。
  } else if (e.xn) {
    uint16_t* const xr = reinterpret_cast<uint16_t*>(e.xn) + (size_t)npar * NT * K + c;
#pragma unroll
    for (int t = 0; t < NT; t++) xr[t * K] = 0xffffu;
  }
  // 【注】本 tile 的平方和槽（NT 个 fp32 = 2 个 16 字节字）复位。
  if (q == 0 && lane < 2)
    *reinterpret_cast<uint4*>(reinterpret_cast<uint32_t*>(e.ssq) + ((size_t)npar * e.mtiles + mt) * NT + lane * 4) =
        make_uint4(~0u, ~0u, ~0u, ~0u);
}
// 【注】xs_repoll（罕见路径）：已校验副本中仍是哨兵的残差值，从 L2 逐行重新轮询，覆盖本 lane 暂存的值。
// 【注】__noinline__ 放到函数外，避免冷代码占用尾处理的指令流；名字排序的说明是关于 ptxas 按 mangled name 排布内部函数（影响代码布局）。
// (shared B, rare) the residual values of the validated copies still at the sentinel: re-polled from L2 row by row and
// written over this lane's staged values (out of line: not in the tail's instruction stream; its name sorts after
// ss_phase's: ptxas lays the internal functions out by mangled name)
__device__ __noinline__ void xs_repoll(uint32_t wsm, const uint8_t* src, uint32_t rstride, uint32_t T, bool rb16, int lane) {
  for (uint32_t t = 0; t < T; t++) {
    const uint8_t* const p = src + (size_t)t * rstride;
    // 【注】bf16 残差：按 4 字节对齐读包含它的 32 位字，再取高/低 16 位；等到不是 0xFFFF 为止。
    if (rb16) {
      const uint32_t* const pw = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)3);
      uint32_t h;
      do {
        const uint32_t w = ld_relaxed(pw);
        h = (reinterpret_cast<uintptr_t>(p) & 2) ? (w >> 16) : (w & 0xffffu);
      } while (h == 0xffffu);
      asm volatile("st.shared.u16 [%0], %1;" ::"r"(wsm + t * 128 + lane * 2), "h"((uint16_t)h) : "memory");
    } else {
      uint32_t w;
      do w = ld_relaxed(reinterpret_cast<const uint32_t*>(p));
      while (w == ~0u);
      sts_u32(wsm + t * 128 + lane * 4, w);
    }
  }
}
// 【注】shared_b_ba_part：in_proj_ba 的部分点积。P[o][t] = Σ_{本 tile 128 个通道 c} W[o][c] · bf16(v_t[c])，o<96（48 头的 b，再 48 头的 a）。
// 【注】用 warp 级 mma.sync m16n8k16（Ampere 起就有的同步 Tensor Core 指令，不是 tcgen05）：A = W 的行（指令开始时已预取到 L2），
// 【注】B = bf16(v)。结果写到 xn [par][mt][96][NT]；~0u 是哨兵，所以算出 ~0u 时改写成 0x7fffffff。
// in_proj_ba's partial dot products of a finisher's tile, after its ssq slot: P[o][t] = sum over the tile's
// 128 channels c of W[o][c] bf16(v_t[c]) (o < 96: b of the 48 heads, then a), by mma.sync m16n8k16 (A: W's rows,
// prefetched into L2 at the instruction's start; B: bf16(v)), into xn [par][mt][96][NT] (~0u never written: 0x7fffffff)
__device__ __forceinline__ void shared_b_ba_part(const SharedBExt& e, uint32_t xchg, uint32_t mt, int q, int lane, uint32_t par,
                                                 uint32_t T, const float (&v)[NT]) {
  constexpr uint32_t K = K_NORM;
  // 【注】先把 4 个 warp 各自 32 个通道的 bf16(v) 放进交换区（每 warp 1KB：[t][32] × 2 字节），T 之外的行填 0。
  // bf16(v) of the 4 warps' channels into their 1 KB of the exchange buffer ([t][32] each: the B words are read before
  // the ssq barrier)
#pragma unroll
  for (int t = 0; t < NT; t++)
    sts_u16(xchg + q * 1024 + t * 64 + lane * 2, t < (int)T ? __bfloat16_as_ushort(__float2bfloat16(v[t])) : 0u);
  named_sync(BAR_EPI, 128);
  // 【注】warp q 负责输出的 M tile q 和 q+4（每 tile 16 行，共 96/16=6 个 tile，所以只有 warp 0、1 有第二个 tile）。
  // 【注】mma.sync 的 fragment 布局：g = lane/4 是行组，j = lane%4 持有通道 8j..8j+7。
  // warp q: the M tiles q, q + 4 over all 128 channels; per 32-channel group kq thread j = lane % 4 holds channels 8 j
  // .. 8 j + 7 (the MMAs' k slots {2j, 2j+1, 2j+8, 2j+9}: channels 8j .. 8j+3, then 8j+4 .. 8j+7, for A and B), every
  // load in flight at once
  const int g = lane >> 2, j = lane & 3;
  uint4 bf[4];
#pragma unroll
  // 【注】读 B fragment：4 个 32 通道组 kq，每个是 token 行 g 的 8 个 bf16（16 字节）。
  for (int kq = 0; kq < 4; kq++) bf[kq] = lds_u4(xchg + kq * 1024 + g * 64 + j * 16);
  float* const pr = reinterpret_cast<float*>(e.xn) + ((size_t)par * e.mtiles + mt) * BA_OUT * NT;
  auto fix = [](float x) { return __float_as_uint(x) == ~0u ? __uint_as_float(0x7fffffffu) : x; };
  const bool has_second_tile = q + 4 < (int)(BA_OUT / 16);  // (warps 0, 1: a second M tile)
  // 【注】A fragment：W 的第 16m+g 行和第 16m+g+8 行，用 __ldg（只读缓存）读，所有加载先发出再统一用。
  uint4 a0[2][4], a1[2][4];  // W's rows 16 m + g, 16 m + g + 8 of the warp's M tiles, the 4 channel groups
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int m = q + 4 * u;
    const uint4* const w0 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(e.baw) +
                                                           (size_t)(16 * m + g) * K + mt * 128 + 8 * j);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      a0[u][kq] = u == 0 || has_second_tile ? __ldg(w0 + 4 * kq) : make_uint4(0u, 0u, 0u, 0u);
      a1[u][kq] = u == 0 || has_second_tile ? __ldg(w0 + K + 4 * kq) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
// 【注】每个 kq 两条 mma.sync（各 k=16）：.x/.y 是通道 8j..8j+3，.z/.w 是 8j+4..8j+7。
#pragma unroll
  for (int u = 0; u < 2; u++) {
    if (u == 1 && !has_second_tile) break;
    const int m = q + 4 * u;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                   : "r"(a0[u][kq].x), "r"(a1[u][kq].x), "r"(a0[u][kq].y), "r"(a1[u][kq].y), "r"(bf[kq].x), "r"(bf[kq].y));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                   : "r"(a0[u][kq].z), "r"(a1[u][kq].z), "r"(a0[u][kq].w), "r"(a1[u][kq].w), "r"(bf[kq].z), "r"(bf[kq].w));
    }
    // 【注】写回：行 16m+g 和 16m+g+8，列 2j、2j+1（mma 的 C fragment 布局）。
    *reinterpret_cast<float2*>(pr + (16 * m + g) * NT + 2 * j) = make_float2(fix(d[0]), fix(d[1]));
    *reinterpret_cast<float2*>(pr + (16 * m + g + 8) * NT + 2 * j) = make_float2(fix(d[2]), fix(d[3]));
  }
}
// 【注】shared_b_tail_kind（erstd 模式的 finisher 尾处理）：rstd 留给消费者 epilogue。x = bf16(o) + 残差，v = (x·(1+w))·c_t，
// 【注】按消费者 prologue 的方式量化成 B。先写 B 字和 bf16(v)（消费者关键路径），再写 x 的副本、aux 行和平方和槽
// 【注】（消费者在第一个累加器之后才读平方和）。
// (shared B, SharedBExt::erstd) the finisher's tail, the rstd left to the consumer's epilogue: x = bf16(o) + residual,
// v = (x * (1 + w)) * c_t, quantized as the consumer's prologue does; the B words and bf16(v) first (the consumer's
// path), then x's copies, the aux rows and the tile's ssq slot (read after the consumer's first accumulator)
template <int KIND>
__device__ __forceinline__ void shared_b_tail_kind(const Smem& sm, uint32_t mt, int q, int lane, uint32_t epoch, uint32_t T,
                                                   const uint32_t (&ob)[NT]) {
  const SharedBExt& e = *reinterpret_cast<const SharedBExt*>(shared_b_sm(sm) + q * 128);
  constexpr uint32_t K = K_NORM;
  // 【注】c：本线程负责的通道（隐藏维下标）；wsm：本 warp 在交换区的 1KB（先放 T 行残差，之后复用为 B 字）。
  const uint32_t c = mt * 128 + q * 32 + lane;  // this thread's channel
  const uint32_t par = epoch & 1u;
  const uint32_t wsm = smem_u32(sm.xchg) + q * 1024;  // the warp's buffer: [T][128 B] residual rows, then B words
  // (the consumer's variants at run time: the residual's type, x's copy (2 bf16(x), 1 fp32 x, 0 none), bf16(v))
  const bool RB16 = e.res_bf16 != 0, XN = e.xn != 0;
  const int XS = e.xs ? (e.x_bf16 ? 2 : 1) : 0;
  // 【注】等本 lane 发出的残差 cp.async 拷贝完成（cp.async = Ampere 起的异步全局→共享内存拷贝，不占寄存器）。
  cp_async_wait_all();  // (this lane's residual copies)
  __syncwarp();
  uint32_t rb[NT];
  // 【注】read_res：从交换区读本通道 T 行残差；bf16 的左移 16 位变成 fp32 位模式。
  auto read_res = [&]() {
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (RB16) {
        uint32_t h;
        asm volatile("ld.shared.u16 %0, [%1];" : "=r"(h) : "r"(wsm + t * 128 + lane * 2));
        rb[t] = h << 16;
      } else {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rb[t]) : "r"(wsm + t * 128 + lane * 4));
      }
    }
  };
  read_res();
  // 【注】rin 是已校验副本：发现哨兵值（概率很低，__builtin_expect 标成冷路径）就走 xs_repoll 重新轮询再读一次。
  if (e.rin) {  // (validated copies: the values still at the sentinel re-polled, out of line)
    bool has_stale = false;
#pragma unroll
    for (int t = 0; t < NT; t++) has_stale |= t < (int)T && (RB16 ? (rb[t] >> 16) == 0xffffu : rb[t] == ~0u);
    if (__builtin_expect(has_stale, 0)) {
      const uint32_t bpv = RB16 ? 2u : 4u;
      xs_repoll(wsm, reinterpret_cast<const uint8_t*>(e.rin) + ((size_t)par * NT * K + c) * bpv, K * bpv, T, RB16, lane);
      read_res();
    }
  }
  // 【注】x = bf16(o)（ob 是 bf16 位，左移 16 位转 fp32）+ 残差，__fadd_rn 指定就近舍入，避免编译器融合成 FMA 改变结果。
  float x[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) x[t] = t < (int)T ? __fadd_rn(__uint_as_float(ob[t] << 16), __uint_as_float(rb[t])) : 0.f;
  __syncwarp();  // (the residual rows read before the B words take the buffer)
  float v[NT];
  {
    // 【注】读本通道的 norm 权重（与残差一起拷进来的），w1 = 1 + w（Qwen3.5 的 RMSNorm 用 (1+w) 形式）。v = (x·w1)·c_t。
    const uint32_t ct = smem_u32(shared_b_sm(sm)) + SHARED_B_CT_OFF + q * NT * 4;
    uint32_t w1b;  // (this channel's norm weight, bf16, copied with the residual rows)
    asm volatile("ld.shared.u16 %0, [%1];"
                 : "=r"(w1b)
                 : "r"(smem_u32(shared_b_sm(sm)) + SHARED_B_NW_OFF + q * 64 + lane * 2));
    const float w1 = __uint_as_float(w1b << 16) + 1.0f;
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float ctt;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(ctt) : "r"(ct + t * 4));
      v[t] = __fmul_rn(__fmul_rn(x[t], w1), ctt);
    }
  }
  // 【注】bp：消费者 B 缓冲中本 parity 的副本。
  uint8_t* const bp = reinterpret_cast<uint8_t*>(e.b) + (size_t)par * e.b_stride;
  // 【注】FP8 消费者：code = e4m3(v / s_in)；0xFF 是哨兵，改写成 0x7F（e4m3 里两者都是 NaN，只差符号位）。
  // 【注】先写到交换区按 B 布局 [组][行][16 字节] 排好，再由 2T 个 lane 各写 16 字节到全局。
  if (KIND == KIND_FP8) {
    const float inv_s = div_full(1.0f, e.gs);
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < (int)T) {
        const uint32_t cb = f32x2_to_e4m3x2(__fmul_rn(v[t], inv_s), 0.f) & 0xffu;
        sts_u8(wsm + (lane >> 4) * 128 + t * 16 + (lane & 15), cb == 0xffu ? 0x7fu : cb);
      }
    }
    __syncwarp();
    if (lane < 2 * (int)T) {
      const uint32_t g = (uint32_t)lane / T, t = (uint32_t)lane % T;
      *reinterpret_cast<uint4*>(bp + (size_t)mt * CHUNK_B + (2 * q + g) * 128 + t * 16) = lds_u4(wsm + g * 128 + t * 16);
    }
  // 【注】NVFP4 消费者：vb = bf16(v)，块 = 16 个通道（半个 warp）；rs_max8 求块内每行最大值，lane 的行 tr = (lane>>1)&7。
  } else {
    const float gs = e.gs, rgs = rcp_approx_ftz(gs), r6 = rcp_approx_ftz(6.0f);
    const uint32_t kc = mt >> 1, h = mt & 1u, blk = h * 8 + 2 * q + (lane >> 4);
    float vb[NT], ab[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      vb[t] = bf16_round(v[t]);
      ab[t] = fabsf(vb[t]);
    }
    const int tr = (lane >> 1) & 7;
    const float am = rs_max8(ab, lane);
    // 【注】块缩放 qs = e4m3(gs·amax/6)；偶数 lane 写缩放字节（0xFF 改写为 0x7F，避开哨兵）。
    const __nv_fp8_e4m3 qs(gs * (am * r6));
    const float sfq = float(qs);
    const float om = sfq != 0.f ? rcp_approx_ftz(sfq * rgs) : 0.f;
    if (!(lane & 1) && tr < (int)T) {
      const uint32_t sv = *reinterpret_cast<const uint8_t*>(&qs);
      bp[(size_t)(K / 256) * CHUNK_B + sfb_pos(kc, blk, tr)] = (uint8_t)(sv == 0xffu ? 0x7fu : sv);
    }
// 【注】每行：从持有该行缩放的 lane 取 om（shfl），量化后两两打包成 1 字节。
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < (int)T) {
        const float vo = __fmul_rn(vb[t], __shfl_sync(0xffffffffu, om, (lane & 16) | (2 * t)));
        const float vn = __shfl_xor_sync(0xffffffffu, vo, 1);
        if (!(lane & 1)) {
          uint32_t cb = f32x2_to_e2m1x2(vo, vn) & 0xffu;
          // 【注】把 -0（半字节 0x8）改写成 +0：0x8 半字节是哨兵。位运算对每个半字节检测"低 3 位为 0 且符号位为 1"，然后清掉符号位。
          cb ^= cb & ~((cb & 0x77u) + 0x77u) & 0x88u;  // (-0 as +0: the nibble 0x8 is the sentinel)
          sts_u8(wsm + t * 16 + (lane >> 1), cb);
        }
      }
    }
    __syncwarp();
    // 【注】T 个 lane 各写一行的 16 字节 codes 到 B（chunk kc、组 4h+q）。
    if (lane < (int)T)
      *reinterpret_cast<uint4*>(bp + (size_t)kc * CHUNK_B + (4 * h + q) * 128 + lane * 16) = lds_u4(wsm + lane * 16);
  }
  // 【注】有 xn 且无 baw：写 bf16(v) 作为 in_proj_ba 的输入（in_qkv 所在的层），其 rstd/c_t 由消费者处理；0xFFFF 改写为 0x7FFF。
  if (XN && !e.baw) {  // bf16(v): in_proj_ba's input (in_qkv's layers), its rstd / c_t in the consumer
    uint16_t* const xn = reinterpret_cast<uint16_t*>(e.xn) + (size_t)par * NT * K + c;
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < (int)T) {
        const uint16_t hv = __bfloat16_as_ushort(__float2bfloat16(v[t]));
        xn[t * K] = hv == 0xffffu ? (uint16_t)0x7fffu : hv;
      }
    }
  }
  // 【注】x 的副本：给下一个 finisher 当残差（validated），以及 aux 层给 draft 的行（不加哨兵替换，普通存储）。
  // x for the next finisher's residual (validated copies) and the aux layers' draft rows
  if (XS == 2) {
    uint16_t* const xs = reinterpret_cast<uint16_t*>(e.xs) + (size_t)par * NT * K + c;
    uint16_t* const ax = e.aux ? reinterpret_cast<uint16_t*>(e.aux) + c : nullptr;
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < (int)T) {
        const uint16_t hv = __bfloat16_as_ushort(__float2bfloat16(x[t]));
        if (ax) ax[t * K] = hv;
        xs[t * K] = hv == 0xffffu ? (uint16_t)0x7fffu : hv;
      }
    }
  } else if (XS == 1) {
    uint32_t* const xs = reinterpret_cast<uint32_t*>(e.xs) + (size_t)par * NT * K + c;
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < (int)T) {
        const uint32_t b = __float_as_uint(x[t]);
        xs[t * K] = b == ~0u ? 0x7fffffffu : b;
      }
    }
  }
  // 【注】本 tile 的平方和：每 warp 用 rs_sum8 归约，写进共享内存 [warp][NT]，同步后由 warp 0 的 2 个 lane 按固定顺序把 4 个 warp 相加。
  // the tile's sums of squares (rs_sum8 per warp, the 4 warps in order) into its slot
  float s[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) s[t] = __fmul_rn(x[t], x[t]);
  const float sw = rs_sum8(s, lane);
  const uint32_t red = smem_u32(shared_b_sm(sm)) + SHARED_B_SSQ_OFF;
  if (!(lane & 3)) sts_f32(red + (q * NT + (lane >> 2)) * 4, sw);
  named_sync(BAR_EPI, 128);
  // 【注】aux 行计数 +1（st.release.cta），之后由 warp 6 发布到全局（见上面 SHARED_B_DRAFT_ROWS_OFF 的说明）。
  if (XS == 2 && e.aux && q == 0 && lane == 0) {  // (the 4 warps' aux rows, before the barrier: warp 6's release)
    const uint32_t ca = smem_u32(shared_b_sm(sm)) + SHARED_B_DRAFT_ROWS_OFF;
    uint32_t n;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n) : "r"(ca) : "memory");
    asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(ca), "r"(n + 1) : "memory");
  }
  // 【注】lane 0 写行 0-3，lane 1 写行 4-7（T<=4 时第二个字不写）。值为 ~0u（哨兵）时改为 0x7fffffff。
  if (q == 0 && lane < 2) {  // (lane 0: rows 0-3, lane 1: rows 4-7)
    const float4 r0 = lds_f4(red + (0 * NT + 4 * lane) * 4), r1 = lds_f4(red + (1 * NT + 4 * lane) * 4);
    const float4 r2 = lds_f4(red + (2 * NT + 4 * lane) * 4), r3 = lds_f4(red + (3 * NT + 4 * lane) * 4);
    auto tile = [](float a, float b, float c2, float d2) {
      const uint32_t u = __float_as_uint(((a + b) + c2) + d2);
      return u == ~0u ? 0x7fffffffu : u;
    };
    const uint4 w = make_uint4(tile(r0.x, r1.x, r2.x, r3.x), tile(r0.y, r1.y, r2.y, r3.y), tile(r0.z, r1.z, r2.z, r3.z),
                               tile(r0.w, r1.w, r2.w, r3.w));
    if (lane == 0 || T > 4) st_relaxed_v4(reinterpret_cast<uint32_t*>(e.ssq) + ((size_t)par * e.mtiles + mt) * NT + 4 * lane, w);
  }
  // 【注】有 baw 时再算 in_proj_ba 的部分点积。
  if (XN && e.baw) shared_b_ba_part(e, smem_u32(sm.xchg), mt, q, lane, par, T, v);  // (the b / a partials)
}
// 【注】shared_b_tail：按消费者 kind 分派到两个模板实例。英文注释列出了 4 种消费者组合（schedule.py link_shared_b）：
// 【注】gate_up（NVFP4）、in_qkv（FP8）、qkv（FP8）、LM head（NVFP4）。
// (shared B) the finisher's tail instance for its consumer (schedule.py link_shared_b): gate_up (NVFP4, bf16 residual,
// fp32 x), in_qkv (FP8, fp32 residual, bf16(x) + bf16(x_n)), qkv (FP8, fp32 residual, bf16(x)), the LM head (NVFP4,
// fp32 residual)
__device__ __forceinline__ void shared_b_tail(const Smem& sm, uint32_t mt, int q, int lane, uint32_t epoch, uint32_t T,
                                              const uint32_t (&ob)[NT]) {
  const SharedBExt& e = *reinterpret_cast<const SharedBExt*>(shared_b_sm(sm) + q * 128);
  // (two instances; an FP8 consumer's bf16(v) and an NVFP4 one's residual type at run time, small paths)
  if (e.kind == KIND_FP8) shared_b_tail_kind<KIND_FP8>(sm, mt, q, lane, epoch, T, ob);
  else shared_b_tail_kind<KIND_NVFP4>(sm, mt, q, lane, epoch, T, ob);
}
// 【注】epilogue_fin：FIN 模式的 epilogue。后续部分把 fp32 部分和（已乘 alpha）写到 fslots；第一部分（其指令的最后一段）
// 【注】等齐后按固定顺序相加，得到确定的结果（与原子加的 bit 不同），然后输出 bf16（outs 或非共享 B 时）或构建消费者的 B（共享 B）。
// FIN (shared B, ACC_CNT ops without the atomics): a tile's later parts store their partial sums (fp32, alpha applied);
// its first part, the last segment of its instruction, sums them after its own in one order (deterministic, other bits
// than the atomics'), then the tile's outputs: bf16 (SharedBExt::outs, or no shared B), the consumer's B (shared B)
__device__ __forceinline__ void epilogue_fin(const Instr& in, const OpDesc& d, const Smem& sm, RingPos& seg, int warp,
                                             int lane, uint32_t epoch, uint32_t T) {
  const uint32_t spm = stages_per_mtile(d);
  // 【注】q：本 warp 的 TMEM lane 象限；row：tile 内行号；rs：输出行跨度；tag32：本 launch 的 parity + op 编号，写进每个字的 tag，
  // 【注】用来区分"本次写的"和"旧的"。
  const int q = warp & 3;
  const int row = q * 32 + lane;
  const uint32_t rs = d.mtiles * 128;
  const uint32_t tag32 = ((epoch & 1u) << 8) | (d.fin - 1u);
  const float alpha = d.alpha;
  // 【注】共享 B：每个 warp 用 cp.async 拷一份 SharedBExt（128 字节 = 8 × 16）。如果本指令的最后一段正好是某 tile 的第一部分（finisher），
  // 【注】就提前（在 MMA 运行期间）复位下一 parity 的输出、拷残差行和 norm 权重到交换区。
  // (shared B) each warp's copy of the finishers' parameters; if the instruction's last segment is its tile's first
  // part (a finisher): the next parity's copies reset, and this warp's 32 channels of the T residual rows (into the
  // exchange buffer) and of the norm weight copied by cp.async (no registers held) while the instruction's MMAs run
  const bool builds_b = (in.aux & AUX_SHARED_B) != 0;
  bool stores_outputs = !builds_b;
  if (builds_b) {
    if (lane < 8) cp_async_16(shared_b_sm(sm) + q * 128 + lane * 16, reinterpret_cast<const uint8_t*>(d.shared_b_ext) + lane * 16);
    cp_async_wait_all();
    __syncwarp();
    const SharedBExt& e = *reinterpret_cast<const SharedBExt*>(shared_b_sm(sm) + q * 128);
    stores_outputs = e.outs != 0;
    // 【注】ml：本指令最后一段的 M tile；ml*spm >= r0 表示该段从 tile 起点开始，即本指令是这个 tile 的第一部分。
    const uint32_t ml = (in.r1 - 1) / spm;
    if (ml * spm >= in.r0) {
      if (e.erstd) shared_b_centre(e, ml, q, smem_u32(shared_b_sm(sm)) + SHARED_B_CT_OFF + q * NT * 4, lane, epoch, T);
      // 【注】cp.async.bulk.prefetch.L2：把 in_proj_ba 本 tile 对应的 256 字节权重预取到 L2，后面 shared_b_ba_part 用。
      if (e.xn && e.baw && q * 32 + lane < (int)BA_OUT)  // the tile's 256 bytes of in_proj_ba's row (b / a partials)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 256;"
                     ::"l"(reinterpret_cast<const uint8_t*>(e.baw) + ((size_t)(q * 32 + lane) * K_NORM + ml * 128) * 2) : "memory");
      shared_b_reset(e, ml, q, lane, epoch);
      // 【注】残差的拷贝：每行 32 通道 × bpv 字节 = 64 或 128 字节，按 16 字节一次 cp.async 分给各 lane。
      const uint32_t bpv = e.res_bf16 ? 2u : 4u, cpr = 2u * bpv;  // bytes per value, 16-byte copies per row
      const uint8_t* const rsrc = e.rin ? reinterpret_cast<const uint8_t*>(e.rin) + (size_t)(epoch & 1u) * NT * K_NORM * bpv
                                        : reinterpret_cast<const uint8_t*>(e.res_in);
      uint8_t* const rdst = reinterpret_cast<uint8_t*>(sm.xchg) + q * 1024;
      for (uint32_t k = lane; k < T * cpr; k += 32) {
        const uint32_t t = k / cpr, j = k - t * cpr;
        cp_async_16(rdst + t * 128 + j * 16, rsrc + ((size_t)t * K_NORM + ml * 128 + q * 32) * bpv + j * 16);
      }
      if (lane < 4)
        cp_async_16(shared_b_sm(sm) + SHARED_B_NW_OFF + q * 64 + lane * 16,
                    reinterpret_cast<const uint8_t*>(e.nw) + (ml * 128 + q * 32) * 2 + lane * 16);
    }
  }
  // 【注】按 M tile 段遍历本指令：mt、段终点、本线程的输出下标 idx、段在 tile 内的偏移 off、本 tile 的部分数 npt。
  // 【注】ws：本 tile、本行在 fslots 中的字基址。
  uint32_t st = in.r0;
  while (st < in.r1) {
    const uint32_t mt = st / spm, seg_end = min(in.r1, (mt + 1) * spm);
    const uint32_t idx = mt * 128 + row, off = st - mt * spm;
    const uint32_t npt = reinterpret_cast<const uint8_t*>(d.p[1])[mt];
    uint32_t* const ws = reinterpret_cast<uint32_t*>(d.fslots) + ((size_t)mt * FIN_MAXP * FIN_W * 128 + row) * 4;
    // 【注】后续部分要知道自己是 tile 的第几部分：fparts 表记录每部分的起始 stage，在等累加器之前查好（不在关键路径上）。
    // a later part: its index among the tile's parts (the table's loads before the accumulator wait, not after it)
    uint32_t p = 1;
    if (off != 0) {
      const uint8_t* const fp = reinterpret_cast<const uint8_t*>(d.fparts) + mt * FIN_MAXP;
      while (p + 1 < npt && fp[p + 1] <= off) p++;
    }
    // 【注】等 MMA 把这段的累加器写完（dfull），然后用 tcgen05.ld 读出本线程这一行的 8 列（8 个 token）。
    mbar_wait(&sm.dfull[seg.slot], seg.phase);
    tc_fence_after();
    float y[NT];
    tc_ld_x8(sm.tmem + seg.slot * NT, y);
    // 【注】tcgen05.fence::before_thread_sync + __syncwarp 后，lane 0 arrive dempty：告诉 MMA warp 这个累加缓冲可复用。
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.dempty[seg.slot]);
    // 【注】超出矩阵的行（TMA 越界填 0）不处理。
    if (idx < d.n_out) {  // (rows past the matrix: TMA zero fill)
#pragma unroll
      for (int t = 0; t < NT; t++) y[t] = __fmul_rn(y[t], alpha);
      // 【注】后续部分：把 8 行的和写成 3 个 16 字节字 {3 行的值, tag}，位置 [mt][part][k][row]；每次 launch 都写全部行，所以不会残留旧字。
      // a later part's words {rows 3k .. 3k + 2, tag} at [mt][part][k][row] (tag: the launch's parity and the op; every
      // row each launch, so no word of an earlier launch of this parity is left)
      if (off != 0) {  // a later part: its words
#pragma unroll
        for (int k = 0; k < (int)FIN_W; k++)
          st_relaxed_v4(ws + ((p * FIN_W + k) * 128) * 4,
                        make_uint4(__float_as_uint(y[3 * k]), __float_as_uint(y[3 * k + 1]),
                                   3 * k + 2 < NT ? __float_as_uint(y[(3 * k + 2) % NT]) : 0u, tag32));
      // 【注】第一部分（finisher）：从最后一个部分往前读，每批 FIN_PC 个部分在途，读到 tag 不对（还没写）就分轮重读，再按固定顺序累加。
      } else {  // the first part: its later parts' words, the last parts first (the tile's last part ends early)
        // FIN_PC parts' words in flight at once, summed after its own in one order (its own, then the parts from the
        // last)
#pragma unroll 1
        // 【注】从最后一个部分往前，每批 FIN_PC 个部分：先把它们的 FIN_W 个字全部发出加载（不存在的部分用"已带 tag"的零字填充）。
        for (int p0 = (int)npt - 1; p0 >= 1; p0 -= FIN_PC) {
          uint4 w[FIN_PC][FIN_W];
#pragma unroll
          for (int j = 0; j < FIN_PC; j++)
#pragma unroll
            for (int k = 0; k < (int)FIN_W; k++)
              w[j][k] = p0 - j >= 1 ? ld_relaxed_v4(ws + (((p0 - j) * FIN_W + k) * 128) * 4) : make_uint4(0, 0, 0, tag32);
          // 【注】检查是否所有字都带有本 launch 的 tag32（即对方已写好）。
          bool all_tagged = true;
#pragma unroll
          for (int j = 0; j < FIN_PC; j++)
#pragma unroll
            for (int k = 0; k < (int)FIN_W; k++) all_tagged &= w[j][k].w == tag32;
#pragma unroll 1
          // 【注】没写好的字分轮重新加载，直到全部带 tag。
          while (!all_tagged) {  // the words not yet stored re-loaded, in rounds
            all_tagged = true;
#pragma unroll
            for (int j = 0; j < FIN_PC; j++)
#pragma unroll
              for (int k = 0; k < (int)FIN_W; k++)
                if (w[j][k].w != tag32) {
                  w[j][k] = ld_relaxed_v4(ws + (((p0 - j) * FIN_W + k) * 128) * 4);
                  all_tagged = false;
                }
          }
// 【注】按固定顺序（自己的、再从最后一个部分往前）累加，保证每次 launch 结果 bit 级相同。
#pragma unroll
          for (int j = 0; j < FIN_PC; j++)
#pragma unroll
            for (int k = 0; k < (int)FIN_W; k++) {
              if (p0 - j >= 1) {
                y[3 * k] += __uint_as_float(w[j][k].x);
                y[3 * k + 1] += __uint_as_float(w[j][k].y);
                if (3 * k + 2 < NT) y[(3 * k + 2) % NT] += __uint_as_float(w[j][k].z);
              }
            }
        }
        // 【注】y 转 bf16；需要的话写输出和带 tag 的字（低 16 位 bf16，高 16 位 epoch+1，作为 validated 输出的 tag）。
        uint32_t ob[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) ob[t] = __bfloat16_as_ushort(__float2bfloat16(y[t]));
        if (stores_outputs) {
          __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(cnt_out(d, epoch));
          uint32_t* const tag_words = reinterpret_cast<uint32_t*>(d.p[3]);
#pragma unroll
          for (int t = 0; t < NT; t++) {
            if (t < (int)T) {
              out[t * rs + idx] = __ushort_as_bfloat16((unsigned short)ob[t]);
              if (tag_words) st_relaxed_b32(tag_words + t * rs + idx, ob[t] | ((epoch + 1) << 16));
            }
          }
        }
        // 【注】构建 B 的 finisher：这是本指令最后一段，推进 seg 后进入尾处理，直接返回。
        if (builds_b) {  // (the last segment of its instruction: the loop's state dead through the tail)
          seg.next(2);
          shared_b_tail(sm, mt, q, lane, epoch, T, ob);
          return;
        }
      }
    }
    st = seg_end;
    seg.next(2);
  }
}
// 【注】shared_b_factors（消费者侧，erstd 模式）：每 token 的因子 f_t = rstd_t / c_t。rstd_t 由本边界各 tile 的平方和槽求得，c_t 是生产者发布的缩放。
// 【注】lane t<NT 把 f_t 写到共享内存 fsm+4t。由一个 warp 执行。
// 【注】shared_b_erstd：只读该 flag（__ldg），可以提前加载、不在关键路径上。
// (shared B) a consumer's per-token factor f_t = rstd_t / c_t: rstd_t from its boundary's 40 ssq slots in the
// finishers' exchange order (lane l: tiles l, l + 32, then rs_sum8, rms_rsqrt5120), c_t the producer's published scale;
// lane t < NT stores f_t at fsm + 4 t (the caller has seen SharedBExt::erstd set). One warp, its own loads
__device__ __forceinline__ bool shared_b_erstd(uint64_t shared_b_ext) {  // (read-only: loaded early, off the path)
  return __ldg(reinterpret_cast<const uint32_t*>(shared_b_ext + offsetof(SharedBExt, erstd))) != 0u;
}
__device__ __forceinline__ void shared_b_factors(uint64_t shared_b_ext, int lane, uint32_t epoch, uint32_t T, uint32_t fsm) {
  constexpr uint32_t FACTORS_POLL_NS = 64;  // the backoff between two polls of the slots still at their sentinel
  const SharedBExt& e = *reinterpret_cast<const SharedBExt*>(shared_b_ext);
  const uint32_t par = epoch & 1u;
  const uint32_t* const sp = reinterpret_cast<const uint32_t*>(e.ssq) + (size_t)par * e.mtiles * NT;
  const uint32_t* const cp = reinterpret_cast<const uint32_t*>(e.cs) + par * NT;
  const uint32_t ta = (uint32_t)lane, tb = (uint32_t)lane + 32;
  const bool ha = ta < e.mtiles, hb = tb < e.mtiles, h4 = T > 4;
  uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
  uint32_t c = 0u;
  // 【注】轮询直到所有槽和 c_t 都不是哨兵；没齐就 __nanosleep 64ns 退避后重读。
  for (;;) {  // (complete by now: re-polled only if a word is still at its sentinel)
    if (ha) {
      a0 = ld_relaxed_v4(sp + ta * NT);
      if (h4) a1 = ld_relaxed_v4(sp + ta * NT + 4);
    }
    if (hb) {
      b0 = ld_relaxed_v4(sp + tb * NT);
      if (h4) b1 = ld_relaxed_v4(sp + tb * NT + 4);
    }
    if (lane < (int)T) c = ld_relaxed(cp + lane);
    const bool is_missing = (ha && (a0.w == ~0u || (h4 && a1.w == ~0u))) ||
                            (hb && (b0.w == ~0u || (h4 && b1.w == ~0u))) || (lane < (int)T && c == ~0u);
    if (!__any_sync(0xffffffffu, is_missing)) break;
    __nanosleep(FACTORS_POLL_NS);
  }
  const uint32_t av[NT] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const uint32_t bv[NT] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float rs[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float v = ha ? __uint_as_float(av[t]) : 0.f;
    if (hb) v = v + __uint_as_float(bv[t]);
    rs[t] = v;
  }
  // 【注】lane t 从 lane 4t 取第 t 行的 rstd（rs_sum8 结束后 lane l 持有第 l>>2 行）；c_t 是 2 的幂，所以除法精确。
  const float rstd_lane = rms_rsqrt5120(rs_sum8(rs, lane), e.eps);  // (row lane >> 2's rstd)
  const float rt = __shfl_sync(0xffffffffu, rstd_lane, 4 * (lane & (NT - 1)));  // (lane t: row t's)
  if (lane < NT) sts_f32(fsm + lane * 4, __fdiv_rn(rt, __uint_as_float(c)));  // (c_t a power of 2: exact)
  __syncwarp();
}
// 【注】共享 B 的"交接 tag"：在共享内存里按指令号 ii&7 放 8 个槽；tag = (epoch 低 8 位 << 24) | (ii+1)，旧指令或旧 launch 的值不会匹配。
// 【注】两种交接：prologue 的 B 就绪（pt 0 写），以及 epilogue warp 0 的因子算完（pro_ba_pub 等它）。
// (shared B) the factors' hand-offs in shared memory past the epilogue warps' factors, by instruction (ii & 7, tagged
// shared_b_tag: an earlier instruction's or launch's entry never matches): the prologue's B ready (pt 0; every slot the
// factors read is written before the B words), then epilogue warp 0's factors done (pro_ba_pub)
__device__ __forceinline__ uint32_t shared_b_tag(uint32_t ii, uint32_t epoch) {
  return ((epoch & 0xffu) << 24) | ((ii + 1u) & 0xffffffu);
}
constexpr uint32_t SHARED_B_TAG_MASK = 7u;         // each hand-off's 8 slots, by instruction: ii & SHARED_B_TAG_MASK
constexpr uint32_t SHARED_B_FACTORS_TAG_OFF = 32;  // the factors' slots, past the B-ready ones
constexpr int SHARED_B_TAG_WORDS = 16;             // both hand-offs' slots
__device__ __forceinline__ uint32_t shared_b_ready_slot(const Smem& sm, uint32_t ii) {
  return smem_u32(shared_b_sm(sm)) + SHARED_B_SM_BYTES + 4 * NT * 4 + (ii & SHARED_B_TAG_MASK) * 4;
}
__device__ __forceinline__ uint32_t shared_b_factors_slot(const Smem& sm, uint32_t ii) {
  return shared_b_ready_slot(sm, ii) + SHARED_B_FACTORS_TAG_OFF;
}
// 【注】shared_b_wait_tag：ld.acquire.cta 轮询共享内存里的 tag，直到等于期望值（32ns 退避）。acquire 保证之后读到对方 release 之前写的数据。
__device__ __forceinline__ void shared_b_wait_tag(uint32_t addr, uint32_t tag) {
  constexpr uint32_t TAG_POLL_NS = 32;  // the backoff between two polls of the tag
  uint32_t v;
  for (;;) {
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    if (v == tag) break;
    __nanosleep(TAG_POLL_NS);
  }
}
// 【注】shared_b_set_tag：st.release.cta 写 tag，保证之前的共享内存写入对等待方可见。
__device__ __forceinline__ void shared_b_set_tag(uint32_t addr, uint32_t tag) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(addr), "r"(tag) : "memory");
}
// 【注】epilogue_gemv：warp 0..3 执行，warp 的 TMEM lane 象限 q = warp%4。每个 M tile 段：累加器第 32q+lane 行（列 t = token t）
// 【注】加到 op 的输出，只处理 t<T 的行。
// Warps 0..3, TMEM lane quadrant q = warp % 4: per M-tile segment, accumulator row 32q + lane (column t: token row t)
// added into the op's output, rows t < T only
__device__ void epilogue_gemv(const Instr& in, const OpDesc& d, const Smem& sm, RingPos& seg, int warp, int lane,
                              uint32_t epoch, uint32_t T, uint32_t ii) {
  if (d.fin) {  // (FIN: a loop of its own, its registers not added to the other formats')
    epilogue_fin(in, d, sm, seg, warp, lane, epoch, T);
    return;
  }
  // 【注】普通（非 FIN）路径。ept：epilogue 线程号；row：tile 内行（= TMEM lane）；rs：一个输出向量每 token 的行跨度；acc：本 epoch 的累加器副本。
  const uint32_t spm = stages_per_mtile(d);
  const int q = warp & 3, ept = (warp - W_EPI0) * 32 + lane;
  const int row = q * 32 + lane;
  const uint32_t rs = d.mtiles * 128;  // an output vector's row stride (per token)
  uint8_t* acc = acc_copy(d, epoch);
  // 【注】共享 B 消费者（erstd 模式）：在 MMA 运行时就等 prologue 的"B 就绪"tag，然后算好每 token 因子 f_t 放到共享内存，
  // 【注】而不是等第一个累加器出来后才算。twin（in_proj_z，同一个 norm 边界）沿用 in_proj_qkv 算好的因子，不重复计算。
  // (shared B) a shared-B consumer's (or its twin's: d.shared_b_ext) per-token factors in this warp's 8 floats past
  // SHARED_B_SM_BYTES, computed once the prologue has B ready (its tag) while the MMAs run, not on the tail after the
  // first accumulator; the twin (in_proj_z, the same boundary) keeps in_proj_qkv's
  const uint32_t pfs = smem_u32(shared_b_sm(sm)) + SHARED_B_SM_BYTES + q * NT * 4;
  const bool has_factors = d.shared_b_ext && shared_b_erstd(d.shared_b_ext);
  if (__builtin_expect(has_factors, 0) && !(in.aux & AUX_TWIN)) {
    // 【注】等 prologue 发布 B 就绪 → 算因子 → warp 0 lane 0 发布"因子算完"tag（pro_ba_pub 要用它来算 in_proj_qkv 的 b/a）。
    const uint32_t tag = shared_b_tag(ii, epoch);
    shared_b_wait_tag(shared_b_ready_slot(sm, ii), tag);
    shared_b_factors(d.shared_b_ext, lane, epoch, T, pfs);
    if (q == 0 && lane == 0) shared_b_set_tag(shared_b_factors_slot(sm, ii), tag);  // (pro_ba_pub: in_proj_qkv's b / a)
  }
  // 【注】按 M tile 段遍历本指令覆盖的 stage。
  uint32_t st = in.r0;
  while (st < in.r1) {
    const uint32_t mt = st / spm, seg_end = min(in.r1, (mt + 1) * spm);
    const bool is_silu = d.epi == EPI_SILU;
    // 【注】EPI_SILU 时一个 tile 可能被两条指令（两个 SM）分掉：后半段（suffix，后一个 SM 的第一段）先把部分和写到 parts 并 release 该 tile 的 flag；
    // 【注】前半段（prefix，前一个 SM 的最后一段）acquire 后把对方的和加到自己的上（0 + a + b，一次 fp32 加法），再完成量化。
    // EPI_SILU (silu_quant_tile), a tile split between two instructions: the suffix part (the later SM's first segment,
    // early) stores its partial sums and releases the tile's flag; the prefix part (the earlier SM's last segment)
    // acquires them, adds them to its own (one fp32 addition: 0 + a + b) and finalizes the tile
    const bool prefix = is_silu && st == mt * spm && seg_end < (mt + 1) * spm, suffix = is_silu && st > mt * spm;
    float* parts = reinterpret_cast<float*>(d.p[1]) + (size_t)mt * NT * 128 + row;  // EPI_SILU split tiles
    float part[NT];  // a prefix part: the suffix part's sums (acquired before its own accumulator is complete)
#pragma unroll
    for (int t = 0; t < NT; t++) part[t] = 0.f;
    // 【注】prefix：线程 0 等 flag 计数到 epoch+1（flag 跨 launch 单调递增），named barrier 通知其它 epilogue 线程，
    // 【注】再用 __ldcg（绕过 L1、只走 L2 的加载，确保看到别的 SM 写的值）读对方的部分和。
    if (prefix) {
      if (ept == 0) wait_counter(reinterpret_cast<const uint32_t*>(d.p[2]) + mt, epoch + 1);
      named_sync(BAR_EPI, 128);
#pragma unroll
      for (int t = 0; t < NT; t++)
        if (t < (int)T) part[t] = __ldcg(parts + t * 128);
    }
    // 【注】等本段累加器完成 → tcgen05.ld 读出 8 列 → 归还累加缓冲（dempty）。
    mbar_wait(&sm.dfull[seg.slot], seg.phase);
    tc_fence_after();
    float v[NT];
    tc_ld_x8(sm.tmem + seg.slot * NT, v);
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.dempty[seg.slot]);
    // 【注】erstd：乘上 f_t = rstd_t / c_t，补上生产者没乘的 RMSNorm 缩放。
    if (__builtin_expect(has_factors, 0)) {
#pragma unroll
      for (int t = 0; t < NT; t++) {
        float fv;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(fv) : "r"(pfs + t * 4));
        v[t] = __fmul_rn(v[t], fv);
      }
    }
    const uint32_t idx = mt * 128 + row;
    if (is_silu) {
      // 【注】suffix：__stcg 写部分和（缓存在 L2），epilogue 内同步后线程 0 用 red.release 给 flag +1（release 保证前面的写对 acquire 方可见）。
      if (suffix) {
#pragma unroll
        for (int t = 0; t < NT; t++)
          if (t < (int)T) __stcg(parts + t * 128, v[t]);
        named_sync(BAR_EPI, 128);
        if (ept == 0) red_release_add(reinterpret_cast<uint32_t*>(d.p[2]) + mt, 1);
      // 【注】prefix 或不分割的 tile：加上对方部分和，做 silu+量化。交换区按累加缓冲号分两块，避免与上一段冲突。
      } else {
#pragma unroll
        for (int t = 0; t < NT; t++) v[t] += part[t];
        silu_quant_tile(d, mt, ept, lane, v, sm.xchg + seg.slot * 64 * NT, T);
      }
    } else if (idx >= d.n_out) {  // rows past the matrix (TMA zero fill)
    // 【注】EPI_LOGITS：直接写 bf16(alpha·sum) 作为 logits（与 vLLM 线性层返回 bf16 的行为一致）。
    } else if (d.epi == EPI_LOGITS) {  // bf16 as vLLM's linear returns them
#pragma unroll
      for (int t = 0; t < NT; t++)
        if (t < (int)T) reinterpret_cast<__nv_bfloat16*>(d.x_out)[(size_t)t * d.n_out + idx] = __float2bfloat16(d.alpha * v[t]);
    // 【注】Q_LL（in_proj_qkv，每 tile 最多 2 部分）：不做原子加，而是把每部分的和写成带 tag 的 64 位字 {fp32 值, token}，
    // 【注】放在 p[3] 中该部分的那一份（[2][NT][rs]）；token = (epoch+1)<<1 | (是否为两部分 tile 的第 0 部分)。消费者轮询并校验 tag。
    } else if (d.acc_fmt == ACC_F32 && d.p[3]) {
      // Q_LL (in_proj_qkv, <= 2 parts per M tile): the part's sums as tagged words {fp32, token} in the part's rows of
      // p[3] [2][NT][rs] instead of red.adds; token = (epoch + 1) << 1 | (part 0 of a two-part tile)
      const bool is_first_part = st == mt * spm;
      const uint32_t hi = ((epoch + 1) << 1) | ((is_first_part && seg_end < (mt + 1) * spm) ? 1u : 0u);
      uint64_t* w = reinterpret_cast<uint64_t*>(d.p[3]) + (is_first_part ? 0u : NT * rs) + idx;
#pragma unroll
      for (int t = 0; t < NT; t++)
        if (t < (int)T) st_relaxed_b64(w + t * rs, ((uint64_t)hi << 32) | __float_as_uint(v[t]));
    // 【注】普通 ACC_F32：red.add 原子加到 fp32 累加器（顺序不确定，但这里只在允许的地方用）。
    } else if (d.acc_fmt == ACC_F32) {
#pragma unroll
      for (int t = 0; t < NT; t++)
        if (t < (int)T) red_add_f32_global(reinterpret_cast<float*>(acc) + t * rs + idx, v[t]);
    // 【注】ACC_CNT：确定性的计数原子加。先把 T 行的原子加全部发出去，最后才使用返回值，这样只有一次原子往返延迟而不是 T 次。
    } else {
      // every row's add issued before any result is used (one atomic round trip, not T: explicitly global atomics, the
      // desc's fields read before them)
      const uint32_t npt = reinterpret_cast<const uint8_t*>(d.p[1])[mt];
      const float alpha = d.alpha;
      __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(cnt_out(d, epoch));
      uint32_t* const tag_words = reinterpret_cast<uint32_t*>(d.p[3]);
      // (the atomics first, their results used only after the last one: an add of a result right behind its atomic
      // waits for it, T round trips)
      unsigned long long tot[NT], inc[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        // 【注】fx = round(v·alpha·2^28)，加量 inc = fx·2^8 + 1（高位累加定点和，低 8 位计数 +1）。atom_add 返回旧值。
        const long long fx = __float2ll_rn(v[t] * alpha * CNT_SCALE);
        inc[t] = (unsigned long long)fx * (1ull << CNT_BITS) + 1ull;
        tot[t] = 0ull;
        atom_add_u64_global(reinterpret_cast<unsigned long long*>(acc) + t * rs + idx, inc[t], t < (int)T, tot[t]);
      }
#pragma unroll
      // 【注】新值 = 旧值 + 自己的加量；低 8 位计数等于该 tile 的部分数 npt，说明自己是最后一个加的 → 负责输出。
      for (int t = 0; t < NT; t++) tot[t] = t < (int)T ? tot[t] + inc[t] : 0ull;
#pragma unroll
      for (int t = 0; t < NT; t++) {
        if (t < (int)T && (uint32_t)(tot[t] & ((1u << CNT_BITS) - 1)) == npt) {
          // 【注】定点和右移 8 位转回 float、乘 2^-28 得到精确和，写 bf16 输出；需要的话再写带 tag 的字 {bf16, epoch+1}（in_proj_z 的 Z_LL 消费者轮询它）。
          const __nv_bfloat16 o = __float2bfloat16(__ll2float_rn((long long)tot[t] >> CNT_BITS) * CNT_INV);
          out[t * rs + idx] = o;
          if (tag_words)  // also as a tagged word {bf16, launch token} for a consumer that polls it (in_proj_z: Z_LL)
            st_relaxed_b32(tag_words + t * rs + idx, (uint32_t)__bfloat16_as_ushort(o) | ((epoch + 1) << 16));
        }
      }
    }
    st = seg_end;
    seg.next(2);
  }
}

// 【注】================================ prologue 角色（warp 8..15）================================
// 【注】prologue 负责为 GEMV 准备 B 操作数（激活）：读上一个 op 的输出、加残差、做 RMSNorm、量化成 NVFP4/FP8/BF16 并按 B 布局写入共享内存；
// 【注】另外也执行非 GEMV 的指令（GDN 核心、注意力、采样器等）。pt = prologue 线程号 0..255。
// 【注】unpack16_bf16：把 16 个 bf16（两个 uint4）展开成 float。
// ------------------------------------------------------------------------------------------------ prologue
__device__ __forceinline__ void unpack16_bf16(uint4 a, uint4 b, float (&v)[16]) {
  const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    v[2 * i] = bf16lo(u[i]);
    v[2 * i + 1] = bf16hi(u[i]);
  }
}
// 【注】SrcAcc：消费者读生产者输出的方式——ACC_F32 读累加器副本，ACC_CNT 读 bf16 输出；token 行之间相隔 rs 个值。
// the producing op's output as a consumer reads it: the ACC_F32 accumulator copy or the ACC_CNT bf16 output, its token
// rows rs values apart
struct SrcAcc {
  const uint8_t* acc;
  float alpha;
  uint32_t rs;
};
__device__ __forceinline__ SrcAcc src_acc(const OpDesc& s, uint32_t epoch) {
  return SrcAcc{s.acc_fmt == ACC_CNT ? cnt_out(s, epoch) : acc_copy(s, epoch), s.alpha, s.mtiles * 128};
}

// 【注】prologue 归约区布局：RED_NORM 起是两块交替使用的 norm 归约区（[2][warp]），RED_BA 起是 b/a 部分和 [NT][2][warp]。
// the prologue reductions' smem: the norms' two alternating areas, then the b / a sums [NT][2][warps]
constexpr int RED_NORM = 0, RED_BA = 2 * (NPRO / 32);
static_assert(RED_BA + NT * 2 * (NPRO / 32) <= RED_FLOATS, "prologue reductions");

// 【注】b_addr：B 缓冲中 chunk 槽 l、token 行 t、chunk 内字节 b 的地址（[16 字节组][行][16 字节] 布局）。
// the B address of byte b of token row t in the chunk at slot l
__device__ __forceinline__ uint8_t* b_addr(uint8_t* xb, uint32_t l, uint32_t b, uint32_t t) {
  return xb + l * CHUNK_B + (b / 16) * 128 + t * 16 + (b % 16);
}
// 【注】b_place：第 vi 个值在哪个 chunk、chunk 内第几字节。每 128 字节 chunk 的值数：NVFP4 256、FP8 128、BF16 64。
// value vi's chunk (the kind's values per 128-byte chunk) and byte offset in it
template <int KIND>
__device__ __forceinline__ void b_place(uint32_t vi, uint32_t& kc, uint32_t& b) {
  constexpr uint32_t VPC = KIND == KIND_NVFP4 ? 256 : KIND == KIND_FP8 ? 128 : 64;
  kc = vi / VPC;
  b = KIND == KIND_NVFP4 ? (vi % VPC) / 2 : KIND == KIND_FP8 ? vi % VPC : (vi % VPC) * 2;
}

// 【注】has_ff4：x 的 4 个字节中是否有 0xFF。经典的"字中找零字节"技巧作用在 ~x 上：(y - 0x01..) & ~y & 0x80.. 非零当且仅当 y 有 0 字节。
__device__ __forceinline__ bool has_ff4(uint32_t x) {  // a byte 0xFF in x
  const uint32_t y = ~x;
  return ((y - 0x01010101u) & ~y & 0x80808080u) != 0u;
}
// 【注】repoll_val：已校验(validated)的 FP8 操作数（PRO_ACT + act_stride）在 bulk 拷进来后，可能有些 16 字节字仍是哨兵（含 0xFF 字节，
// 【注】因为拷贝时生产者还没写完）；这些字从 L2 重新轮询直到写好。字 j 的布局：chunk 槽 j/(8·NT)、组 (j/NT)%8、行 j%NT。
// 【注】因为 NPRO 是 NT 的倍数，每个线程处理的字都属于同一行，所以只要判断一次 pt%NT < T，避免每个字都用运行时 T 做除法。
// A validated operand's re-poll (PRO_ACT with act_stride, FP8 codes): the rows < T's 16-byte words still holding a 0xFF
// byte re-polled from L2; word j is row j % NT of group (j / NT) % 8 of chunk slot j / (8 NT), so a thread's words are
// of one row (NPRO % NT == 0): no division by the runtime T per word
__device__ __forceinline__ void repoll_val(uint8_t* xb, const uint8_t* act, const ChunkRange& cr, int pt, uint32_t T) {
  static_assert(NPRO % NT == 0 && CHUNK_B == 8 * NT * 16, "one row per thread, 8 groups of NT rows a chunk");
  if ((uint32_t)pt % NT < T) {
#pragma unroll 1
    for (uint32_t j = pt; j < cr.nck * (8 * NT); j += NPRO) {
      uint4 v = *reinterpret_cast<const uint4*>(xb + j * 16);
      if (has_ff4(v.x) || has_ff4(v.y) || has_ff4(v.z) || has_ff4(v.w)) {
        const uint32_t l = j / (8 * NT);
        // 【注】全局地址：槽 l 映射回绝对 chunk（l < n1 时是 kc0+l，否则绕回 l-n1），+ chunk 内偏移。ld_relaxed_v4 读 16 字节。
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(act + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * CHUNK_B +
                                                               (j % (8 * NT)) * 16);
        do {
          v = ld_relaxed_v4(gp);
        } while (has_ff4(v.x) || has_ff4(v.y) || has_ff4(v.z) || has_ff4(v.w));
        *reinterpret_cast<uint4*>(xb + j * 16) = v;
      }
    }
  }
}
// 【注】has_8nib：x 的 8 个半字节中是否有 0x8（e2m1 的 -0）。生产者把 -0 写成 +0，所以 0x8 只会是哨兵。
// 【注】位运算：(x & 0x7..) + 0x7.. 在低 3 位非零时会进位到第 4 位；取反后与 x 和 0x8.. 相与，留下"低 3 位为 0 且最高位为 1"的半字节。
// the shared B's validated NVFP4 operand: a code nibble 0x8 (-0, which the producer writes as +0) in x
__device__ __forceinline__ bool has_8nib(uint32_t x) {
  return (x & ~((x & 0x77777777u) + 0x77777777u) & 0x88888888u) != 0u;
}
// 【注】repoll_val_nv：NVFP4 版本，先校验 codes（0x8 半字节），再校验块缩放字（每行 16 字节里第 0-3、8-11 字节是缩放，只检查 .x 和 .z）。
// repoll_val for the shared B's NVFP4 operand: the codes' 16-byte words (as FP8's: one row per thread) still holding a
// 0x8 nibble, then the block scales' words of rows < T (two halves of [NT rows][16 bytes] per chunk; bytes 0-3 and 8-11
// of a row's 16 are its blocks' scales, sfb_pos) still holding a 0xFF byte, re-polled from L2 until written
__device__ __forceinline__ void repoll_val_nv(uint8_t* xb, uint8_t* sfb, const uint8_t* act, const uint8_t* sc,
                                              const ChunkRange& cr, int pt, uint32_t T) {
  static_assert(NPRO % NT == 0 && CHUNK_B == 8 * NT * 16 && SFB_CHUNK == 2 * NT * 16, "one row per thread");
  if ((uint32_t)pt % NT < T) {
#pragma unroll 1
    // 【注】codes 字：发现 0x8 半字节就从 L2 重读直到写好。
    for (uint32_t j = pt; j < cr.nck * (8 * NT); j += NPRO) {
      uint4 v = *reinterpret_cast<const uint4*>(xb + j * 16);
      if (has_8nib(v.x) || has_8nib(v.y) || has_8nib(v.z) || has_8nib(v.w)) {
        const uint32_t l = j / (8 * NT);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(act + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * CHUNK_B +
                                                               (j % (8 * NT)) * 16);
        do {
          v = ld_relaxed_v4(gp);
        } while (has_8nib(v.x) || has_8nib(v.y) || has_8nib(v.z) || has_8nib(v.w));
        *reinterpret_cast<uint4*>(xb + j * 16) = v;
      }
    }
// 【注】缩放字：每 chunk 2·NT 个字，检查 .x/.z（含缩放的字节）是否还有 0xFF。
#pragma unroll 1
    for (uint32_t j = pt; j < cr.nck * (2 * NT); j += NPRO) {
      uint4 v = *reinterpret_cast<const uint4*>(sfb + j * 16);
      if (has_ff4(v.x) || has_ff4(v.z)) {
        const uint32_t l = j / (2 * NT);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(sc + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * SFB_CHUNK +
                                                               (j % (2 * NT)) * 16);
        do {
          v = ld_relaxed_v4(gp);
        } while (has_ff4(v.x) || has_ff4(v.z));
        *reinterpret_cast<uint4*>(sfb + j * 16) = v;
      }
    }
  }
}
// 【注】stage_inputs（PRO_ACT）：依赖满足后，由 pt 0 一个线程发 bulk 拷贝，把本指令需要的 chunk（从 kc0 开始，绕回部分单独一次）拷进 B 缓冲；
// 【注】所有 prologue 线程等 stg_full。act_stride 非 0 时是"校验模式"：不等依赖，直接拷 epoch&1 那一份，之后每个线程重轮询未写好的字。
// The PRO_ACT operand's chunks bulk-copied into the B buffer (slot order: kc0.. then the wrap), issued by one thread
// once the dependency is met; every prologue thread then waits on stg_full (act_stride: copy epoch & 1 without a
// dependency, then each thread re-polls its words not written yet)
__device__ __forceinline__ void stage_inputs(const Instr& in, const OpDesc& d, const Smem& sm, int pt, uint32_t& phase,
                                             uint8_t* xb, uint8_t* sfb, uint32_t epoch, uint32_t T) {
  const uint8_t* act = reinterpret_cast<const uint8_t*>(d.in0) + (epoch & 1) * d.act_stride;
  const ChunkRange cr = chunk_range(in, d);
  if (pt == 0) {
    // 【注】fence.proxy.async.global：普通加载（generic proxy）acquire 到的数据要被异步拷贝（async proxy，TMA/bulk 走的通道）读到，需要这个代理栅栏。
    asm volatile("fence.proxy.async.global;" ::: "memory");  // the acquired data, for the async-proxy reads
    const bool nv = d.kind == KIND_NVFP4;
    // 【注】expect_tx 登记总字节数（codes + NVFP4 缩放），然后发 2~4 次 bulk 拷贝（cp.async.bulk 一维批量拷贝，完成时向 mbarrier 报字节）。
    mbar_expect_tx(sm.stg_full, cr.nck * (nv ? CHUNK_B + SFB_CHUNK : CHUNK_B));
    bulk_g2s(xb, act + cr.kc0 * CHUNK_B, cr.n1 * CHUNK_B, sm.stg_full);
    if (cr.nck > cr.n1) bulk_g2s(xb + cr.n1 * CHUNK_B, act, (cr.nck - cr.n1) * CHUNK_B, sm.stg_full);
    if (nv) {  // (the published scales in the B scales' layout, sfb_pos)
      const uint8_t* sc = act + (d.K / 256) * CHUNK_B;
      bulk_g2s(sfb, sc + cr.kc0 * SFB_CHUNK, cr.n1 * SFB_CHUNK, sm.stg_full);
      if (cr.nck > cr.n1) bulk_g2s(sfb + cr.n1 * SFB_CHUNK, sc, (cr.nck - cr.n1) * SFB_CHUNK, sm.stg_full);
    }
  }
  // 【注】所有 prologue 线程等暂存完成；phase 翻转，下次等下一相。
  mbar_wait(sm.stg_full, phase);
  phase ^= 1;
  if (d.act_stride) {  // validated (GT_GNORM's format; shared B: FP8 or NVFP4)
    if (d.kind == KIND_NVFP4) repoll_val_nv(xb, sfb, act, act + (d.K / 256) * CHUNK_B, cr, pt, T);
    else
    repoll_val(xb, act, cr, pt, T);
  }
}

// 【注】共享 B 消费者的 B：从生产者 finisher 发布的副本暂存进 B 缓冲。这里用 prologue 线程自己的加载而不是 bulk 拷贝，
// 【注】因为 bulk 拷贝会排在本 SM TMA 单元里的权重流后面。每个 16 字节字都校验（哨兵就重轮询），只处理 T 行内的，
// 【注】每线程最多 SHARED_B_LOADS=12 个加载同时在途。
// shared B: an RMSNorm consumer's B (PRO_ACT with OpDesc::nw) staged from its producer's published copy by the prologue
// threads' own loads (a bulk copy queues in the SM's TMA unit behind the weight stream), 16-byte words validated
// (re-polled at the sentinel); rows < T only (one row per thread), up to SHARED_B_LOADS words in flight
constexpr int SHARED_B_LOADS = 12;
template <bool NV>
__device__ __forceinline__ bool shared_b_stale(const uint4& v) {
  return NV ? (has_8nib(v.x) || has_8nib(v.y) || has_8nib(v.z) || has_8nib(v.w))
            : (has_ff4(v.x) || has_ff4(v.y) || has_ff4(v.z) || has_ff4(v.w));
}
template <bool NV>
__device__ __forceinline__ void shared_b_words(uint8_t* dst, const uint8_t* src, const ChunkRange& cr, int pt,
                                               bool is_dry) {
  // 【注】WPC：每 chunk 的 16 字节字数 = 8 组 × NT 行；每轮每线程发 12 个加载（跨度 NPRO）。
  constexpr uint32_t WPC = 8 * NT, CB = CHUNK_B;  // words per chunk, chunk bytes
  const uint32_t nw = cr.nck * WPC;
#pragma unroll 1
  for (uint32_t j0 = pt; j0 < nw; j0 += SHARED_B_LOADS * NPRO) {
    uint4 v[SHARED_B_LOADS];
#pragma unroll
    for (int k = 0; k < SHARED_B_LOADS; k++) {
      const uint32_t j = j0 + k * NPRO, l = j / WPC;
      v[k] = make_uint4(0u, 0u, 0u, 0u);
      if (j < nw)
        v[k] = ld_relaxed_v4(reinterpret_cast<const uint32_t*>(src + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * CB + (j % WPC) * 16));
    }
    // 【注】仍是哨兵的字用位掩码 sm_ 记下，分轮一起重读（轮间退避 64ns），全部有效后再统一写进共享内存。
    // 【注】is_dry：热身空跑，不检查哨兵（数据无意义，只为预热指令缓存）。
    // the words still at the sentinel, re-loaded together in rounds (polled while the finishers write:
    // backoff between the rounds), then every word stored
    uint32_t sm_ = 0u;  // (bit k: word k stale)
    if (!is_dry) {
#pragma unroll
      for (int k = 0; k < SHARED_B_LOADS; k++)
        if (j0 + k * NPRO < nw && shared_b_stale<NV>(v[k])) sm_ |= 1u << k;
    }
#pragma unroll 1
    // 【注】有过期字时进入重读循环（__builtin_expect 标成冷路径）：退避 → 重读过期字 → 更新掩码。
    while (__builtin_expect(sm_ != 0u, 0)) {
      __nanosleep(SHARED_B_REPOLL_NS);
#pragma unroll
      for (int k = 0; k < SHARED_B_LOADS; k++) {
        const uint32_t j = j0 + k * NPRO, l = j / WPC;
        if (sm_ & (1u << k))
          v[k] = ld_relaxed_v4(reinterpret_cast<const uint32_t*>(src + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * CB + (j % WPC) * 16));
      }
#pragma unroll
      for (int k = 0; k < SHARED_B_LOADS; k++)
        if ((sm_ & (1u << k)) && !shared_b_stale<NV>(v[k])) sm_ &= ~(1u << k);
    }
#pragma unroll
    // 【注】全部有效后写进共享内存的 B 缓冲。
    for (int k = 0; k < SHARED_B_LOADS; k++) {
      const uint32_t j = j0 + k * NPRO;
      if (j < nw) *reinterpret_cast<uint4*>(dst + j * 16) = v[k];
    }
  }
}
// 【注】shared_b_words_nv：NVFP4 版本，codes 字（每线程最多 KC=5 个：20 chunk × 64 字 / 256 线程）和缩放字（KS=1~2 个）一起加载、
// 【注】一起重轮询、最后一起写入，减少往返。
// an NVFP4 operand's codes and block scales staged as one batch: a thread's code words (j = pt + k NPRO,
// k < 5: <= 20 chunks of 8 NT words) and scale words (k < 2: 2 NT a chunk) loaded together, the stale ones re-polled in
// rounds, then stored (shared_b_words<true>'s code words, then the scales' words)
__device__ __forceinline__ void shared_b_words_nv(uint8_t* xb, uint8_t* sfb, const uint8_t* act, const uint8_t* sc,
                                                  const ChunkRange& cr, int pt, bool is_dry) {
  constexpr uint32_t WC = 8 * NT, WS = 2 * NT;
  constexpr int KC = (SFB_CHUNKS * WC + NPRO - 1) / NPRO, KS = (SFB_CHUNKS * WS + NPRO - 1) / NPRO;
  const uint32_t nwc = cr.nck * WC, nws = cr.nck * WS;
  auto gcode = [&](uint32_t j) {
    const uint32_t l = j / WC;
    return reinterpret_cast<const uint32_t*>(act + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * CHUNK_B + (j % WC) * 16);
  };
  auto gscale = [&](uint32_t j) {
    const uint32_t l = j / WS;
    return reinterpret_cast<const uint32_t*>(sc + (l < cr.n1 ? cr.kc0 + l : l - cr.n1) * SFB_CHUNK + (j % WS) * 16);
  };
  // 【注】先发出所有 codes 字和缩放字的加载。
  uint4 vc[KC], vs[KS];
#pragma unroll
  for (int k = 0; k < KC; k++) {
    const uint32_t j = pt + k * NPRO;
    vc[k] = make_uint4(0u, 0u, 0u, 0u);
    if (j < nwc) vc[k] = ld_relaxed_v4(gcode(j));
  }
#pragma unroll
  for (int k = 0; k < KS; k++) {
    const uint32_t j = pt + k * NPRO;
    vs[k] = make_uint4(0u, 0u, 0u, 0u);
    if (j < nws) vs[k] = ld_relaxed_v4(gscale(j));
  }
  // 【注】sst：缩放字的哨兵判断（只看含缩放的 .x / .z 两个 32 位字）。
  auto sst = [](const uint4& w) { return has_ff4(w.x) || has_ff4(w.z); };
  uint32_t mc = 0u, ms = 0u;  // (bit k: word k stale)
  if (!is_dry) {
#pragma unroll
    for (int k = 0; k < KC; k++)
      if (pt + k * NPRO < nwc && shared_b_stale<true>(vc[k])) mc |= 1u << k;
#pragma unroll
    for (int k = 0; k < KS; k++)
      if (pt + k * NPRO < nws && sst(vs[k])) ms |= 1u << k;
  }
// 【注】重读循环：两类字一起处理，直到两个掩码都为 0。
#pragma unroll 1
  while (__builtin_expect((mc | ms) != 0u, 0)) {
    __nanosleep(SHARED_B_REPOLL_NS);
#pragma unroll
    for (int k = 0; k < KC; k++)
      if (mc & (1u << k)) vc[k] = ld_relaxed_v4(gcode(pt + k * NPRO));
#pragma unroll
    for (int k = 0; k < KS; k++)
      if (ms & (1u << k)) vs[k] = ld_relaxed_v4(gscale(pt + k * NPRO));
#pragma unroll
    for (int k = 0; k < KC; k++)
      if ((mc & (1u << k)) && !shared_b_stale<true>(vc[k])) mc &= ~(1u << k);
#pragma unroll
    for (int k = 0; k < KS; k++)
      if ((ms & (1u << k)) && !sst(vs[k])) ms &= ~(1u << k);
  }
// 【注】写回 B 缓冲：codes 到 xb，缩放到 sfb。
#pragma unroll
  for (int k = 0; k < KC; k++)
    if (pt + k * NPRO < nwc) *reinterpret_cast<uint4*>(xb + (pt + k * NPRO) * 16) = vc[k];
#pragma unroll
  for (int k = 0; k < KS; k++)
    if (pt + k * NPRO < nws) *reinterpret_cast<uint4*>(sfb + (pt + k * NPRO) * 16) = vs[k];
}
// 【注】stage_pub（共享 B 消费者暂存 B 的入口）：不内联，只保留一份代码，热身空跑时就能把它带进指令缓存。
// 【注】is_dry：空跑只处理一行、不重轮询（此时依赖还没满足，数据是旧的，但 B 槽空闲，写了也没关系）。
// (not inlined: one copy of its code, outside mk_main's, which the dry run brings into the instruction cache; its name
// sorts after ss_phase's: ptxas lays the internal functions out by mangled name)
// (is_dry: the dry run's, one row, nothing re-polled: the copy is stale before the dependency, the B slot free then)
__device__ __noinline__ void stage_pub(const uint8_t* act, uint32_t nv, uint32_t K, uint32_t nck, uint32_t kc0, uint32_t n1,
                                       uint8_t* xb, uint8_t* sfb, int pt, uint32_t T, bool is_dry) {
  static_assert(NPRO % NT == 0, "one row per thread");
  // 【注】NPRO 是 NT 的倍数 → 每个线程固定处理一行（pt%NT），超出 T 的线程直接返回。
  if ((uint32_t)pt % NT >= T) return;
  const ChunkRange cr{0u, nck, kc0, n1};
  if (nv) {
    if (sfb) {
      shared_b_words_nv(xb, sfb, act, act + (K / 256) * CHUNK_B, cr, pt, is_dry);
    } else {
      shared_b_words<true>(xb, act, cr, pt, is_dry);
    }
  } else {
    shared_b_words<false>(xb, act, cr, pt, is_dry);
  }
}
// 【注】按指令和描述符的重载：源地址 = in0 + (epoch&1)·act_stride（按 launch 奇偶选两份副本之一）。
__device__ __forceinline__ void stage_pub(const Instr& in, const OpDesc& d, int pt, uint8_t* xb, uint8_t* sfb,
                                          uint32_t epoch, uint32_t T, bool is_dry = false) {
  const ChunkRange cr = chunk_range(in, d);
  stage_pub(reinterpret_cast<const uint8_t*>(d.in0) + (epoch & 1) * d.act_stride, d.kind == KIND_NVFP4, d.K, cr.nck,
            cr.kc0, cr.n1, xb, sfb, pt, T, is_dry);
}
// 【注】stage_val（AUX_FASTACT 路径）：已校验的 FP8 PRO_ACT 操作数（无缩放、无依赖），等同于 stage_inputs 的拷贝 + 重轮询，但不需要 NVFP4 分支。
// AUX_FASTACT: a validated FP8 PRO_ACT operand (no scales, no dependency): stage_inputs' copy and re-poll
__device__ __forceinline__ void stage_val(const Instr& in, const OpDesc& d, const Smem& sm, int pt, uint32_t& phase,
                                          uint8_t* xb, uint32_t epoch, uint32_t T) {
  const uint8_t* act = reinterpret_cast<const uint8_t*>(d.in0) + (epoch & 1) * d.act_stride;
  const ChunkRange cr = chunk_range(in, d);
  if (pt == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    mbar_expect_tx(sm.stg_full, cr.nck * CHUNK_B);
    bulk_g2s(xb, act + cr.kc0 * CHUNK_B, cr.n1 * CHUNK_B, sm.stg_full);
    if (cr.nck > cr.n1) bulk_g2s(xb + cr.n1 * CHUNK_B, act, (cr.nck - cr.n1) * CHUNK_B, sm.stg_full);
  }
  mbar_wait(sm.stg_full, phase);
  phase ^= 1;
  repoll_val(xb, act, cr, pt, T);
}

// 【注】---- RMSNorm prologue（K = 5120）----
// 【注】每个 token 行：每线程处理若干组"4 个连续值"（组号 q = pt + i·NPRO），bf16 舍入按两两一对（一条 cvt 指令）；
// 【注】当前行在编码时，下一行的加载已经在途（软件流水）。
// 【注】NG5 = 5120/4/256 = 5：每线程 5 组，共 20 个值。
// ---- the RMSNorm prologues (K = K_NORM): per token row, groups of 4 consecutive values per thread
// (q = pt + i * NPRO), bf16 rounding of pairs (one cvt); a row's loads are in flight while the previous row is encoded
constexpr int NG5 = K_NORM / 4 / NPRO;  // groups per thread
// 【注】bf16r2：把两个 float 一起舍入到 bf16 精度（结果仍以 float 表示）。
__device__ __forceinline__ void bf16r2(float& a, float& b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
  a = __uint_as_float(u << 16);
  b = __uint_as_float(u & 0xffff0000u);
}
// 【注】enc4：把 token 行 t 的第 vi..vi+3 个值编码进本指令 B 的对应 chunk（twin 的也一起写：cr2/xb2，仅 FP8）。
// values vi..vi+3 of token row t into the B rows of the instruction's chunks (cr; the twin's too: cr2, xb2, FP8)
template <int KIND>
__device__ __forceinline__ void enc4(float gs, float inv_s, uint32_t vi, uint32_t t, float (&v)[4], const ChunkRange& cr,
                                     uint8_t* xb, uint8_t* sfb, const ChunkRange& cr2, uint8_t* xb2) {
  uint32_t kc, b;
  b_place<KIND>(vi, kc, b);
  const uint32_t l = chunk_slot(kc, cr.kc0, cr.spm);
  // 【注】NVFP4：一个 16 值块 = 4 个 lane（每 lane 4 值），xor 1、2 两次 shuffle 求块最大值；缩放与编码同 vLLM（先 bf16 舍入）。
  if (KIND == KIND_NVFP4) {  // the 4 lanes of a 16-value block together (vLLM's quantization of bf16(v))
    bf16r2(v[0], v[1]);
    bf16r2(v[2], v[3]);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __nv_fp8_e4m3 q(gs * (amax * rcp_approx_ftz(6.0f)));
    const float sfq = float(q);
    const float osc = sfq != 0.f ? rcp_approx_ftz(sfq * rcp_approx_ftz(gs)) : 0.f;
    const uint32_t c = f32x2_to_e2m1x2(v[0] * osc, v[1] * osc) | (f32x2_to_e2m1x2(v[2] * osc, v[3] * osc) << 8);
    // 【注】codes 写 2 字节（4 个 e2m1 值）；块的第一个 lane（vi%16==0）写缩放字节。chunk 不属于本指令（l>=nck）就不写。
    if (l < cr.nck) {
      *reinterpret_cast<uint16_t*>(b_addr(xb, l, b, t)) = (uint16_t)c;
      if ((vi & 15) == 0) sfb[sfb_pos(l, (vi % 256) / 16, t)] = *reinterpret_cast<const uint8_t*>(&q);
    }
  // 【注】FP8：v / s_in 后截断到 ±448（e4m3 最大有限值），转 e4m3，4 个值打包成一个 32 位字。
  } else if (KIND == KIND_FP8) {
    const float q0 = fminf(fmaxf(v[0] * inv_s, -448.f), 448.f), q1 = fminf(fmaxf(v[1] * inv_s, -448.f), 448.f);
    const float q2 = fminf(fmaxf(v[2] * inv_s, -448.f), 448.f), q3 = fminf(fmaxf(v[3] * inv_s, -448.f), 448.f);
    const uint32_t w = f32x2_to_e4m3x2(q0, q1) | (f32x2_to_e4m3x2(q2, q3) << 16);
    if (l < cr.nck) *reinterpret_cast<uint32_t*>(b_addr(xb, l, b, t)) = w;
    if (xb2) {
      const uint32_t l2 = chunk_slot(kc, cr2.kc0, cr2.spm);
      if (l2 < cr2.nck) *reinterpret_cast<uint32_t*>(b_addr(xb2, l2, b, t)) = w;
    }
  // 【注】BF16：直接转 bf16，4 个值 = 8 字节。
  } else {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
    if (l < cr.nck)
      *reinterpret_cast<uint2*>(b_addr(xb, l, b, t)) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
}
// 【注】enc_codes：与 enc4 相同的运算但不写存储，只返回 codes（cw）和缩放（cs），让一行内的多组成为互相独立的指令链。
// the codes of 4 values (and an NVFP4 block's e4m3 scale, the 4 lanes of a block together): enc4's arithmetic without
// its stores (rgs = rcp_approx_ftz(gs)), so that a row's groups are independent chains
template <int KIND>
__device__ __forceinline__ void enc_codes(float gs, float rgs, float inv_s, float (&v)[4], uint32_t& cw, uint32_t& cs) {
  if (KIND == KIND_NVFP4) {
    bf16r2(v[0], v[1]);
    bf16r2(v[2], v[3]);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __nv_fp8_e4m3 q(gs * (amax * rcp_approx_ftz(6.0f)));
    const float sfq = float(q);
    const float osc = sfq != 0.f ? rcp_approx_ftz(sfq * rgs) : 0.f;
    cw = f32x2_to_e2m1x2(v[0] * osc, v[1] * osc) | (f32x2_to_e2m1x2(v[2] * osc, v[3] * osc) << 8);
    cs = *reinterpret_cast<const uint8_t*>(&q);
  // 【注】FP8：cvt.rn.satfinite 本身就饱和到 ±448，与先 clamp 结果相同（非 NaN 时），所以省掉 clamp。
  } else {  // (cvt.rn.satfinite saturates to +-448 as clamping first would, for every non-NaN value)
    mul2(v[0], v[1], inv_s, inv_s), mul2(v[2], v[3], inv_s, inv_s);
    cw = f32x2_to_e4m3x2(v[0], v[1]) | (f32x2_to_e4m3x2(v[2], v[3]) << 16);
    cs = 0u;
  }
}
// 【注】enc_codes_rows：把 NG5 组的 enc_codes 按"步骤"交错执行（先所有组的 bf16 舍入，再所有组的 abs/max，再 shuffle……），
// 【注】每一步的 NG5 条指令互相独立，shuffle、转换、倒数的延迟可以重叠，而不是一组接一组串行。
// enc_codes over a row's NG5 groups, step by step across the groups (each step's NG5 instructions independent: the
// shuffles', the conversions' and the reciprocals' latencies overlap instead of one group's chain after another's)
template <int KIND>
__device__ __forceinline__ void enc_codes_rows(float gs, float rgs, float inv_s, float (&v)[NG5][4], uint32_t (&cw)[NG5],
                                               uint32_t (&cs)[NG5]) {
  if (KIND == KIND_NVFP4) {
    float am[NG5];
#pragma unroll
    // 【注】步骤 1：所有组的 bf16 舍入。
    for (int i = 0; i < NG5; i++) {
      bf16r2(v[i][0], v[i][1]);
      bf16r2(v[i][2], v[i][3]);
    }
#pragma unroll
    // 【注】步骤 2-4：所有组的 |x| 最大值，以及块内（4 个 lane）的两次 shuffle 归约。
    for (int i = 0; i < NG5; i++) am[i] = fmaxf(fmaxf(fabsf(v[i][0]), fabsf(v[i][1])), fmaxf(fabsf(v[i][2]), fabsf(v[i][3])));
#pragma unroll
    for (int i = 0; i < NG5; i++) am[i] = fmaxf(am[i], __shfl_xor_sync(0xffffffffu, am[i], 1));
#pragma unroll
    for (int i = 0; i < NG5; i++) am[i] = fmaxf(am[i], __shfl_xor_sync(0xffffffffu, am[i], 2));
    const float r6 = rcp_approx_ftz(6.0f);
    float osc[NG5];
#pragma unroll
    // 【注】步骤 5：所有组的 e4m3 块缩放及其 float 值。
    for (int i = 0; i < NG5; i++) {
      const __nv_fp8_e4m3 q(gs * (am[i] * r6));
      cs[i] = *reinterpret_cast<const uint8_t*>(&q);
      am[i] = float(q);
    }
#pragma unroll
    // 【注】步骤 6：所有组的反缩放倍数 osc。
    for (int i = 0; i < NG5; i++) osc[i] = am[i] != 0.f ? rcp_approx_ftz(am[i] * rgs) : 0.f;
#pragma unroll
    // 【注】步骤 7：所有组乘 osc 并转 e2m1，4 个值 = 16 位 codes。
    for (int i = 0; i < NG5; i++) {
      mul2(v[i][0], v[i][1], osc[i], osc[i]), mul2(v[i][2], v[i][3], osc[i], osc[i]);
      cw[i] = f32x2_to_e2m1x2(v[i][0], v[i][1]) | (f32x2_to_e2m1x2(v[i][2], v[i][3]) << 8);
    }
  } else {
#pragma unroll
    for (int i = 0; i < NG5; i++) enc_codes<KIND>(gs, rgs, inv_s, v[i], cw[i], cs[i]);
  }
}
// 【注】b_off：一组值在 B 中存储地址里"与行无关"的部分（行 t 再加 t*16）；chunk 不属于本指令返回 -1。
// 【注】sc=true 时返回 NVFP4 块缩放字节的位置（只有块的第一个 lane 有效，其余 -1）。
// the row-invariant part of a group's B store address (values vi..vi+3 of every token row: + t * 16), -1 if its chunk
// is not one of the instruction's (cr); an NVFP4 block's scale byte (sc: the block's first lane only, else -1)
template <int KIND>
__device__ __forceinline__ int32_t b_off(uint32_t vi, const ChunkRange& cr, bool sc = false) {
  uint32_t kc, b;
  b_place<KIND>(vi, kc, b);
  const uint32_t l = chunk_slot(kc, cr.kc0, cr.spm);
  if (l >= cr.nck || (sc && (vi & 15) != 0)) return -1;
  return (int32_t)(sc ? sfb_pos(l, (vi % 256) / 16, 0) : l * CHUNK_B + (b / 16) * 128 + (b % 16));
}
// 【注】sent_bits：检测 32 位字的两个 16 位半中是否有 bf16 哨兵 0xFFFF（等价于 ~w 中有 0 半字）。结果的第 15/31 位分别对应低/高半，调用者用 0x80008000 掩码。
// the bf16 sentinel 0xFFFF in a word: bit 15 / 31 of the result set iff its low / high half holds it, as the zero
// halves of ~w ((x - 0x00010001) & ~x & 0x80008000 for x = ~w: exact for 16-bit halves); the caller masks with
// 0x80008000
__device__ __forceinline__ uint32_t sent_bits(uint32_t w) { return (~w - 0x00010001u) & w; }
// 【注】PeerB（AUX_SPLIT）：cluster 中另一个 CTA 的 B 槽地址（shared::cluster 地址空间；xb=0 表示不分割）、它那条指令的 chunk 范围、
// 【注】以及本 CTA 的 st.async 写入要向其报字节数的对方 mbarrier（对方的 pfull）。
// AUX_SPLIT: the other CTA's B slot (shared::cluster addresses; xb 0: no split), its instruction's chunks, and its
// mbarrier that this CTA's asynchronous stores complete bytes on (Smem::pfull)
struct PeerB {
  uint32_t xb, bar;
  ChunkRange cr;
};
// 【注】pro_norm_rows：RMSNorm prologue 的核心。
// 【注】RESID：x = bf16(生产者 op 的已校验 ACC_CNT 输出) + 残差（fp32，BF16IN 时为 bf16）；否则 x = bf16 输入行（嵌入）。
// 【注】对每个 token 行 t<T：加载其值（提前一行加载）、求平方和、算 RMSNorm、编码成 B 行（xb2：顺便写 twin 的 chunk）；
// 【注】并把本指令负责的那一片 x（fp32）和 bf16(x) 写到 x_out / r_out（下一层的残差）。
// 【注】模板参数在编译期去掉不需要的分支：KIND 格式、RESID、BF16IN、BA（顺带算 in_proj_ba）、SPLIT（CTA 对合作）。
// RESID: x = bf16(the producing op's validated ACC_CNT output) + the residual (fp32, or bf16 when BF16IN); else x = the
// bf16 input rows. Per token row t < T: its values (loaded a row ahead), the sum of squares, the B rows (xb2: also the
// twin's chunks); this instruction's slice of x (fp32) and of bf16(x) to x_out / r_out
template <int KIND, bool RESID, bool BF16IN, bool BA, bool SPLIT>
__device__ __forceinline__ void pro_norm_rows(const Instr& in, const OpDesc& d, const Smem& sm, int pt,
                                              const uint2 (&wv)[NG5], const SrcAcc& src, uint8_t* xb, uint8_t* sfb,
                                              const ChunkRange& cr2, uint8_t* xb2, const uint2* bw, uint32_t T,
                                              uint32_t& stg_phase, bool is_dry, const PeerB& pb, uint32_t t0_,
                                              uint32_t t1_) {
  // 【注】NQ = 1280：一行的 4 值组数；RES_BYTES：一行残差的字节数。
  constexpr uint32_t K = K_NORM, NQ = K / 4, RES_BYTES = K * (BF16IN ? 2 : 4);
  // 【注】ROWS_RESIDENT：CTA 对模式下 bf16 残差的所有行在依赖等待之前就一次性拷进暂存区（只需等一次），不必逐行拷贝。
  // the CTA pair's bf16 residual rows (gate_up: at most RES_ROWS of them) all in the staging buffer, copied before the
  // dependency wait (resident_rows): one wait, no copy per row
  constexpr bool ROWS_RESIDENT = RESID && BF16IN && SPLIT;
  // 【注】空 asm 让编译器把 pt 当作"不透明"值，防止 ptxas 在每行重新读线程号（S2R）并重建整条计算链（节省指令和寄存器）。
  // 【注】下文多处 asm volatile("" : "+r"(x)) 都是同样的目的：把某个值钉在寄存器里，阻止编译器重算。
  asm volatile("" : "+r"(pt));  // (opaque: else ptxas rebuilds it, S2R SR_TID.X and its chain, at every row's uses)
  const float gs = d.gs, eps = d.eps;
  const ChunkRange cr = chunk_range(in, d);
  // (the LM head's x_out is its logits (EPI_LOGITS): no x slice stored there)
  // 【注】LM head 的 x_out 是 logits（EPI_LOGITS），不写 x 切片；空跑不写任何输出。
  const uint64_t xo_p = RESID && !is_dry && d.epi != EPI_LOGITS ? d.x_out : 0, ro_p = RESID && !is_dry ? d.r_out : 0;
  const float inv_s = KIND == KIND_FP8 ? div_full(1.0f, gs) : 0.f;
  // 【注】本指令负责的 x 切片：组 [s0, s1)（SPLIT 时是 CTA 对的两个 tile 合起来）。行范围：SPLIT 时 [t0_, t1_)；空跑只做一行（但走完整段代码以预热）。
  // this instruction's slice (SPLIT: the pair's, their tiles are 2c, 2c + 1); its rows (SPLIT: [t0_, t1_), the dry run
  // row t0_; otherwise every row, a dry run row 0, with no SPLIT code in the instance)
  const uint32_t tl = SPLIT ? in.tile & ~1u : in.tile, tn = SPLIT ? 2u : 1u;
  const uint32_t s0 = NQ * tl / d.n_inst, s1 = NQ * (tl + tn) / d.n_inst;
  const uint32_t t0 = SPLIT ? t0_ : 0u;
  const uint32_t te = SPLIT ? (is_dry ? t0_ + 1 : t1_) : (is_dry ? 1u : T);  // (a dry run: one row, the whole code)
  // 【注】AUX_SPLIT + NVFP4：本 CTA 算的那些行的 B 要整行以 16 字节 st.async 写进对方 CTA 的 B（FP8 则每组写一个 32 位字）。
  // 【注】每个线程每行负责一个字：chunk pt/10 的第 pt%10 个字（前 8 个是 codes 组，后 2 个是缩放的两半）。
  // AUX_SPLIT, NVFP4 (every chunk in both CTAs' B: schedule.py mark_split): this CTA's rows of B go into the other
  // CTA's B as 16-byte st.async words, not per group (FP8: a word per group); a thread copies one word per row: of
  // chunk pt / PEER_ROW_WORDS, its PEER_CODE_WORDS code groups, then its 2 scale halves (nck <= SFB_CHUNKS)
  constexpr int PEER_CODE_WORDS = 8;  // a chunk's 16-byte code words per token row (then its scale words)
  constexpr int PEER_ROW_WORDS = 10;  // a chunk's 16-byte words per token row
  static_assert(SFB_CHUNKS * PEER_ROW_WORDS <= NPRO, "the copy: a word per thread and row");
  static_assert(!ROWS_RESIDENT || (NT + 1) / 2 * RES_BYTES <= STG_BYTES,
                "the CTA pair's rows' residuals in the staging buffer");
  // 【注】ov：当前行生产者输出（RESID）或 bf16 输入的值，每组 4 个 bf16 = uint2。
  uint2 ov[NG5];  // the row's producing-op values (RESID) or its bf16 input
  // 【注】vb：本线程在第 0 行的第一个值的地址；vs：行跨度（字节）。不透明化，防止每行重建 64 位地址。
  // (this thread's first value of row 0 and the row stride, opaque: else ptxas rebuilds the 64-bit row address in every
  // row for each load)
  const uint8_t* vb = (RESID ? src.acc : reinterpret_cast<const uint8_t*>(d.in0)) + (uint32_t)pt * 8u;
  uint32_t vs = RESID ? src.rs * 2 : K * 2;
  asm volatile("" : "+l"(vb), "+r"(vs));
  auto row_in = [&](uint32_t t) { return reinterpret_cast<const uint2*>(vb + (size_t)t * vs); };
  // 【注】load(t)：读第 t 行本线程的 5 组。RESID 用 relaxed 加载（之后要校验哨兵）；否则用 __ldcg（L2，绕过 L1）。
  auto load = [&](uint32_t t) {
    const uint2* gp = row_in(t);
#pragma unroll
    for (int i = 0; i < NG5; i++) ov[i] = RESID ? ld_relaxed_v2(gp + i * NPRO) : __ldcg(gp + i * NPRO);
  };
  // 【注】与行无关的预计算：norm 权重 +1（fp32），以及每组在 B、twin 的 B、NVFP4 缩放、对方 CTA 的 B 中的存储偏移。
  // row-invariant: the norm's weights + 1 (fp32), the groups' store offsets (b_off: B, the twin's B, the NVFP4 scales,
  // the other CTA's B)
  float w1[NG5][4];
  int32_t bo[NG5], bo2[NG5], so[NG5], bop[NG5];
#pragma unroll
  for (int i = 0; i < NG5; i++) {
    w1[i][0] = bf16lo(wv[i].x) + 1.0f, w1[i][1] = bf16hi(wv[i].x) + 1.0f;
    w1[i][2] = bf16lo(wv[i].y) + 1.0f, w1[i][3] = bf16hi(wv[i].y) + 1.0f;
    const uint32_t vi = (pt + i * NPRO) * 4;
    bo[i] = b_off<KIND>(vi, cr);
    bo2[i] = KIND == KIND_FP8 && xb2 ? b_off<KIND>(vi, cr2) : -1;
    so[i] = KIND == KIND_NVFP4 ? b_off<KIND>(vi, cr, true) : -1;
    bop[i] = SPLIT && KIND == KIND_FP8 && pb.xb ? b_off<KIND>(vi, pb.cr) : -1;
    // (opaque: else ptxas rebuilds them in every row from pt and the chunk range)
    asm volatile("" : "+r"(bo[i]));
    if (KIND == KIND_FP8 && !SPLIT) asm volatile("" : "+r"(bo2[i]));
    if (KIND == KIND_NVFP4) asm volatile("" : "+r"(so[i]));
    if (SPLIT && KIND == KIND_FP8) asm volatile("" : "+r"(bop[i]));
  }
  // 【注】共享内存地址一次算好并钉在寄存器里（否则编译器会每次都从 SR_CgaCtaId 重建 shared::cluster 地址）。
  // 【注】rss：本线程在暂存区的残差位置；bws：in_proj_ba 权重；reds：归约区。
  // the shared addresses, once (opaque: kept in registers, not rebuilt per access from S2R SR_CgaCtaId): the B buffers,
  // this thread's residual values in the staging buffer, its in_proj_ba weights (BA), the reductions
  uint32_t xbs = smem_u32(xb), sfbs = smem_u32(sfb), xb2s = xb2 ? smem_u32(xb2) : 0u;
  uint32_t rss = smem_u32(sm.stg) + (uint32_t)pt * (BF16IN ? 8u : 16u), bws = BA ? smem_u32(bw) + (uint32_t)pt * 8u : 0u;
  uint32_t reds = smem_u32(sm.red);
  asm volatile("" : "+r"(xbs), "+r"(sfbs), "+r"(xb2s), "+r"(rss), "+r"(bws), "+r"(reds));
  // 【注】RESID：本指令负责的 x 切片按行暂存（stash）在本 B 槽 operand 之后的空间（rst：[行][组] float4，schedule.py check_prologue 保证放得下），
  // 【注】所有行算完后再统一写到 x_out / r_out（每线程一组），不在行循环里写全局。rso：某组在一行暂存中的位置（-1：不在切片中）。
  // RESID: the instruction's slice of x (quads [s0, s1) of the CTA's rows) is stashed per row in this B slot past the
  // operand (rst: [row][quad] float4; schedule.py check_prologue: it fits) and stored to x_out / r_out after the rows
  // (one quad per thread), not by the row loop: rso, a group's place in a row's stash (-1: not in the slice)
  const uint32_t ns = s1 - s0;
  uint32_t rst = xbs + (KIND == KIND_NVFP4 ? (uint32_t)(SFB_OFF + SFB_BYTES) : cr.nck * CHUNK_B);
  int32_t rso[NG5];
#pragma unroll
  for (int i = 0; i < NG5; i++) {
    const uint32_t q = pt + i * NPRO;
    rso[i] = RESID && q >= s0 && q < s1 ? (int32_t)((q - s0) * 16) : -1;
    if (RESID) asm volatile("" : "+r"(rso[i]));
  }
  asm volatile("" : "+r"(rst));
  // 【注】SPLIT + NVFP4：某行的字要等下一行的归约 barrier 保证了本行的存储都完成后再发给对方（最后一行在循环后发）。
  // 【注】每个线程每行的 {本地源地址, 对方地址} 存在暂存之后的小表（cpt）里，而不是占着寄存器跨行（会导致溢出）。
  // AUX_SPLIT, NVFP4: a row's words go to the other CTA once the next row's reduction barrier has ordered its stores
  // (the last row's after the rows): this thread's word of every row at {src, the peer's} (0: none), kept per thread in
  // a table past the stash (cpt; no registers held across the rows: they would spill the region)
  const uint32_t cpt = rst + ns * (te - t0) * 16 + (uint32_t)pt * 8;
  if constexpr (SPLIT && KIND == KIND_NVFP4) {
    uint32_t cpo = 0u, cpp = 0u;
    if (pb.xb != 0u && (uint32_t)pt < cr.nck * PEER_ROW_WORDS) {
      const uint32_t l = (uint32_t)pt / PEER_ROW_WORDS, k = (uint32_t)pt % PEER_ROW_WORDS;
      const uint32_t kc = cr.kc0 + l < cr.spm ? cr.kc0 + l : cr.kc0 + l - cr.spm, lp = chunk_slot(kc, pb.cr.kc0, pb.cr.spm);
      const uint32_t o = k < PEER_CODE_WORDS ? k * 128 : SFB_OFF + (k - PEER_CODE_WORDS) * SFB_HALF,
                     ls = k < PEER_CODE_WORDS ? CHUNK_B : SFB_CHUNK;
      cpo = xbs + l * ls + o, cpp = pb.xb + lp * ls + o;
    }
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(cpt), "r"(cpo), "r"(cpp) : "memory");
  }
  // 【注】预加载第一行（软件流水的起点）。
  if (!SPLIT || t0 < te) load(t0);
// 【注】行循环（#pragma unroll 1：不展开，控制代码大小与寄存器）。
#pragma unroll 1
  for (uint32_t t = t0; t < te; t++) {
    // 【注】RESID：等这一行的残差拷贝到达暂存区（ROWS_RESIDENT 时只在第一行等一次）。
    if (RESID && !is_dry) {
      if (!ROWS_RESIDENT || t == t0) {
        mbar_wait(sm.stg_full, stg_phase);  // row t's residual (ROWS_RESIDENT: every row's)
        stg_phase ^= 1;
      }
      // 【注】校验生产者输出：bf16 哨兵 0xFFFF 是最大的 16 位值，所以先对所有半字取最大值，只要最大值里没有 0xFFFF 就全都有效（快速判断）。
      // 【注】有哨兵时（罕见）整 warp 进入重读循环，只重读仍是哨兵的组。
      // values still at the sentinel re-loaded, in rounds (every stale one re-issued each round; rare: out of line)
      // (the sentinel 0xFFFF is the largest 16-bit value: a half of the words' per-half max holds it iff a value does)
      uint32_t mx = max_u16x2(ov[0].x, ov[0].y);
#pragma unroll
      for (int i = 1; i < NG5; i++) mx = max_u16x2(max_u16x2(mx, ov[i].x), ov[i].y);
      uint32_t stale_bits = sent_bits(mx);
      if (__builtin_expect(__any_sync(0xffffffffu, (stale_bits & 0x80008000u) != 0), 0)) {
        const uint2* gp = row_in(t);
#pragma unroll 1
        do {
#pragma unroll
          for (int i = 0; i < NG5; i++)
            if (((sent_bits(ov[i].x) | sent_bits(ov[i].y)) & 0x80008000u) != 0) ov[i] = ld_relaxed_v2(gp + i * NPRO);
          stale_bits = 0;
#pragma unroll
          for (int i = 0; i < NG5; i++) stale_bits |= sent_bits(ov[i].x) | sent_bits(ov[i].y);
        } while (__any_sync(0xffffffffu, (stale_bits & 0x80008000u) != 0));
      }
    }
    // 【注】x = 生产者输出(bf16) + 残差：bf16lo_add 等用一条 FHADD.BF16 指令完成"bf16 转 float 再加"，精确转换 + 一次舍入。
    float x[NG5][4];
#pragma unroll
    for (int i = 0; i < NG5; i++) {
      if (RESID && BF16IN) {  // (the value's bf16 half + the residual: FHADD.BF16)
        const uint2 r = lds_u2(rss + (ROWS_RESIDENT ? (t - t0) * RES_BYTES : 0u) + i * NPRO * 8);
        x[i][0] = bf16lo_add(ov[i].x, bf16lo(r.x)), x[i][1] = bf16hi_add(ov[i].x, bf16hi(r.x));
        x[i][2] = bf16lo_add(ov[i].y, bf16lo(r.y)), x[i][3] = bf16hi_add(ov[i].y, bf16hi(r.y));
      } else if (RESID) {
        const float4 r = lds_f4(rss + i * NPRO * 16);
        x[i][0] = bf16lo_add(ov[i].x, r.x), x[i][1] = bf16hi_add(ov[i].x, r.y);
        x[i][2] = bf16lo_add(ov[i].y, r.z), x[i][3] = bf16hi_add(ov[i].y, r.w);
      } else {
        x[i][0] = bf16lo(ov[i].x), x[i][1] = bf16hi(ov[i].x), x[i][2] = bf16lo(ov[i].y), x[i][3] = bf16hi(ov[i].y);
      }
    }
    // 【注】fence.proxy.async：保证本行对暂存区的普通读取在下一行的 bulk 拷贝（异步代理）写入之前完成。
    if (RESID && !ROWS_RESIDENT) fence_async_smem();  // (the staging buffer's reads before the next row's copy into it)
    // 【注】发出下一行的加载，与本行的归约和编码重叠。
    if (t + 1 < te) load(t + 1);  // the next row's values in flight during this row's reduction and encode
    // 【注】把本指令切片内的 x 存进 stash（空跑也执行，用来预热这段代码）。
    if (RESID) {  // (a dry run's too: the code it warms; the slot is this instruction's)
      const uint32_t ra = rst + (t - t0) * ns * 16;
#pragma unroll
      for (int i = 0; i < NG5; i++)
        if (rso[i] >= 0) sts_f4(ra + rso[i], make_float4(x[i][0], x[i][1], x[i][2], x[i][3]));
    }
    // 【注】平方和：4 个独立累加器按组顺序 FMA（FFMA2 双发），最后按固定顺序合并。
    float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NG5; i++) {  // (s4[k] = fma(x, x, s4[k]) per k, in group order: FFMA2 pairs)
      fma2(s4[0], s4[1], x[i][0], x[i][1], x[i][0], x[i][1]);
      fma2(s4[2], s4[3], x[i][2], x[i][3], x[i][2], x[i][3]);
    }
    float ss[1] = {(s4[0] + s4[1]) + (s4[2] + s4[3])};
    // 【注】跨 warp 归约：每 warp 的和写到共享内存（按行奇偶用两块交替区域，避免与上一行的读冲突），
    // 【注】BAR_PRO 同步所有 prologue 线程后，每个线程按固定顺序把 8 个 warp 的和加起来（结果确定且所有线程一致）。
    {  // the warps' sums at the shared address, in order (alternate areas by row parity)
      const uint32_t ra = reds + (RED_NORM + (t & 1) * (NPRO / 32)) * 4;
      const float w = warp_sum(ss[0]);
      if ((pt & 31) == 0) sts_f32(ra + (pt >> 5) * 4, w);
      named_sync(BAR_PRO, NPRO);  // (every thread's staging reads before it)
      const float4 a0 = lds_f4(ra), a1 = lds_f4(ra + 16);
      static_assert(NPRO / 32 == 8, "the 8 warps' sums");
      ss[0] = ((((((0.f + a0.x) + a0.y) + a0.z) + a0.w) + a1.x) + a1.y + a1.z) + a1.w;
    }
    // 【注】SPLIT + NVFP4：上一行的 B 字已被上面的 barrier 排序完成，现在用 st.async 发给对方 CTA（字节报到对方的 pfull 屏障）。
    // 【注】st.async：Blackwell/Hopper 的跨 CTA 异步存储，写入 cluster 内另一 CTA 的共享内存，并在对方 mbarrier 上完成相应字节数。
    if (SPLIT && KIND == KIND_NVFP4 && t > t0) {  // (row t - 1's stores: before the barrier above)
      const uint2 c = lds_u2(rst + ns * (te - t0) * 16 + (uint32_t)pt * 8);
      const uint32_t ro = (t - 1) * 16;
      if (c.y) st_async_v4(c.y + ro, lds_u4(c.x + ro), pb.bar);
    }
    // 【注】下一行的残差由 RESID_COPY_PT 号线程发 bulk 拷贝进暂存区，与本行编码重叠（第 t0 行的在依赖等待之前就发了）。
    // the next row's residual into the staging buffer while this row is encoded (row t0's: before the dependency wait)
    if (RESID && !ROWS_RESIDENT && !is_dry && pt == RESID_COPY_PT && t + 1 < te) {
      mbar_expect_tx(sm.stg_full, RES_BYTES);
      bulk_g2s(sm.stg, reinterpret_cast<const uint8_t*>(d.res_in) + (size_t)(t + 1) * RES_BYTES, RES_BYTES, sm.stg_full);
    }
    static_assert(K == 5120, "rms_rsqrt5120");
    // 【注】rstd = rsqrt(平方和/5120 + eps)，与 PyTorch 逐 bit 一致。
    const float rs = rms_rsqrt5120(ss[0], eps);
    float sb = 0.f, sa = 0.f;
    // 【注】先把一行所有组的 codes 算进寄存器（独立链，中间没有存储和分支），再统一写存储；BF16 和第 0 层的 in_proj_ba 直接用 enc4。
    // the row's groups: first every group's codes in registers (independent chains: no stores, no branches between
    // them), then their stores (BF16, layer 0's in_proj_ba: enc4 at once)
    const float rgs = KIND == KIND_NVFP4 ? rcp_approx_ftz(gs) : 0.f;
    uint32_t cw[NG5], cs[NG5];
    float v[NG5][4];
#pragma unroll
    for (int i = 0; i < NG5; i++) {
      const uint32_t q = pt + i * NPRO;
#pragma unroll
      // 【注】v = (x·rstd)·(1+w)，两两一对用 FMUL2；乘法顺序与参考实现一致。
      for (int k = 0; k < 4; k += 2) {  // (x * rs) * (1 + w): FMUL2 pairs
        v[i][k] = x[i][k], v[i][k + 1] = x[i][k + 1];
        mul2(v[i][k], v[i][k + 1], rs, rs);
        mul2(v[i][k], v[i][k + 1], w1[i][k], w1[i][k + 1]);
      }
      // 【注】BA（in_proj_qkv 的 prologue 顺带）：用 bf16(v) 和本 SM 负责的那个 GDN 头的 in_proj_ba 两行（b 行、a 行，在暂存区残差之后，
      // 【注】指令开始时 bulk 拷入）做点积，行结束后归约到 sm.ba（b[NT]、a[NT]）。这样不需要单独的 in_proj_ba GEMV。
      // BA (in_proj_qkv): the dot products of bf16(v) with the two in_proj_ba rows of this SM's GDN item (bw: b's row,
      // then a's, in the staging buffer past the fp32 residual row, bulk-copied when the instruction starts), reduced
      // after the rows into sm.ba (b [NT], a [NT])
      if (BA) {  // in_proj_ba's input is bf16(v) (before the encode: NVFP4's rounds v in place)
        const uint2 wb = lds_u2(bws + i * NPRO * 8), wa = lds_u2(bws + NQ * 8 + i * NPRO * 8);
        // 【注】bf16 打包后用 FHFMA.BF16（一条指令完成 bf16×bf16+fp32），无需拆包。
        // (bf16(v) packed as rounded, then each product of two bf16 halves into its chain: FHFMA.BF16, no unpacking)
        const __nv_bfloat162 h01 = __floats2bfloat162_rn(v[i][0], v[i][1]), h23 = __floats2bfloat162_rn(v[i][2], v[i][3]);
        const uint32_t p01 = *reinterpret_cast<const uint32_t*>(&h01), p23 = *reinterpret_cast<const uint32_t*>(&h23);
        sb = bf16lo_fma(wb.x, p01, sb), sb = bf16hi_fma(wb.x, p01, sb), sb = bf16lo_fma(wb.y, p23, sb), sb = bf16hi_fma(wb.y, p23, sb);
        sa = bf16lo_fma(wa.x, p01, sa), sa = bf16hi_fma(wa.x, p01, sa), sa = bf16lo_fma(wa.y, p23, sa), sa = bf16hi_fma(wa.y, p23, sa);
      }
      if (KIND == KIND_BF16) enc4<KIND>(gs, inv_s, q * 4, t, v[i], cr, xb, sfb, cr2, xb2);
    }
    // 【注】非 BF16：交错编码所有组，然后在预先算好的偏移处写入（每行 +16 字节）。
    if (KIND != KIND_BF16) enc_codes_rows<KIND>(gs, rgs, inv_s, v, cw, cs);
    if (KIND != KIND_BF16)
#pragma unroll
      for (int i = 0; i < NG5; i++) {  // (at the offsets computed once: + 16 bytes per token row)
        if (KIND == KIND_NVFP4) {
          if (bo[i] >= 0) sts_u16(xbs + bo[i] + t * 16, cw[i]);
          if (so[i] >= 0) sts_u8(sfbs + so[i] + t * 16, cs[i]);
        } else {
          if (bo[i] >= 0) sts_u32(xbs + bo[i] + t * 16, cw[i]);
          if (bo2[i] >= 0) sts_u32(xb2s + bo2[i] + t * 16, cw[i]);
          // 【注】FP8 + SPLIT：同时用 st.async 把这个 32 位字写进对方 CTA 的 B。
          if (SPLIT && bop[i] >= 0) st_async_b32(pb.xb + bop[i] + t * 16, cw[i], pb.bar);
        }
      }
    // 【注】BA：本行每 warp 的 b、a 部分和写进归约区，所有行结束后再跨 warp 按序相加。
    if (BA) {  // the row's warp sums, summed over the warps in order after the last row
      warp_sum2(sb, sa);
      if ((pt & 31) == 0) {
        sts_f32(reds + (RED_BA + (t * 2) * (NPRO / 32) + (pt >> 5)) * 4, sb);
        sts_f32(reds + (RED_BA + (t * 2 + 1) * (NPRO / 32) + (pt >> 5)) * 4, sa);
      }
    }
  }
  // 【注】所有行结束后只做一次 barrier，供对方拷贝、stash 写出、BA 归约共用。
  bool rows_synced = false;  // (one barrier after the rows for the copy, the stash, BA's sums)
  // 【注】SPLIT + NVFP4：最后一行的 B 字在这里发给对方 CTA（前面各行已在循环里发）。
  if constexpr (SPLIT && KIND == KIND_NVFP4) {
    if (pb.xb && te > t0) {
      named_sync(BAR_PRO, NPRO);  // (every warp's stores of the rows)
      rows_synced = true;
      uint32_t w = pt;
      asm volatile("" : "+r"(w));  // (the copy's addresses computed here: above the rows, they would spill the region)
      if (w < cr.nck * PEER_ROW_WORDS) {  // (the last row only: the loop above copies the others)
        const uint32_t l = w / PEER_ROW_WORDS, k = w % PEER_ROW_WORDS;
        const uint32_t kc = cr.kc0 + l < cr.spm ? cr.kc0 + l : cr.kc0 + l - cr.spm, lp = chunk_slot(kc, pb.cr.kc0, pb.cr.spm);
        const uint32_t o = k < PEER_CODE_WORDS ? k * 128 : SFB_OFF + (k - PEER_CODE_WORDS) * SFB_HALF,
                       ls = k < PEER_CODE_WORDS ? CHUNK_B : SFB_CHUNK;
#pragma unroll 1
        for (uint32_t r = te - 1; r < te; r++)
          st_async_v4(pb.xb + lp * ls + o + r * 16, *reinterpret_cast<const uint4*>(xb + l * ls + o + r * 16), pb.bar);
      }
    }
  }
  // 【注】把 stash 中的 x 切片写到全局：x_out（fp32，下一 op 的残差）和 r_out（bf16）。
  const bool has_stash = RESID && (xo_p | ro_p) != 0;  // (not a dry run)
  if ((BA || has_stash) && !rows_synced) named_sync(BAR_PRO, NPRO);
  if (has_stash) {  // the stashed slice: quad s0 + j % ns of row t0 + j / ns per thread, as the rows stored it before
    const uint32_t n = ns * (te - t0);
#pragma unroll 1
    for (uint32_t j = pt; j < n; j += NPRO) {
      const uint32_t r = j / ns, q = s0 + (j - r * ns);
      const float4 x4 = lds_f4(rst + j * 16);
      if (xo_p) reinterpret_cast<float4*>(xo_p + (size_t)(t0 + r) * K * 4)[q] = x4;
      if (ro_p) {
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(x4.x, x4.y), h1 = __floats2bfloat162_rn(x4.z, x4.w);
        reinterpret_cast<uint2*>(ro_p + (size_t)(t0 + r) * K * 2)[q] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  }
  // 【注】BA：前 2T 个线程各负责一个 (行, b 或 a)，按 warp 顺序相加，bf16 舍入后写 sm.ba（与 in_proj_ba 输出 bf16 一致）。
  // 【注】空跑不做：sm.ba 位于暂存区 a 行内，而空跑不等那次 bulk 拷贝。
  if (BA) {
    // (b / a of row pt / 2): bf16, as in_proj_ba's output; not by a dry run: sm.ba lies inside a's row in the
    // staging buffer, whose bulk copy the dry run does not wait for
    if (!is_dry && pt < (int)(2 * te)) {  // (BA: t0 = 0)
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < NPRO / 32; w++) s += sm.red[RED_BA + pt * (NPRO / 32) + w];
      sm.ba[(pt & 1) * NT + pt / 2] = bf16_round(s);
    }
  }
}

// 【注】pro_ba_part：in_proj_qkv 的 b/a（本 SM 负责的头 hv）由生产者 finisher 的部分点积求和得到（shared_xn 的 bit0 标记此模式；
// 【注】[2][40 个 tile][96][NT] fp32，哨兵 ~0u）。pt<160 的线程每人读一个 16 字节字（某 tile 的 b 或 a 的 4 行），重轮询后放进 scr [2][NT][40]；
// 【注】之后由 pro_ba_pub 的 2T 个输出线程按 tile 顺序相加 40 个部分。
// in_proj_qkv's b / a of this SM's item (head hv) from the producer's partials (shared_xn's bit 0; [2][40][96][NT]
// fp32, sentinel ~0u): threads pt < 160 one 16-byte word each (4 token rows of b or a of a tile, re-polled) into scr
// [2][NT][40] (in_proj_ba's region, free with the partials); pro_ba_pub's 2 T output threads sum the 40 tiles in order
__device__ __forceinline__ void pro_ba_part(uint64_t xn_base, float* scr, float* ba, int pt, uint32_t hv, uint32_t T,
                                            uint32_t epoch, bool is_dry, uint32_t factors_slot, uint32_t ftag,
                                            uint32_t fac) {
  // 【注】uses_factors：erstd 模式下要乘 epilogue 算好的 f_t。MT = 40：5120/128 个 M tile。
  constexpr uint32_t BA_PART_POLL_NS = 64;  // the backoff between two polls of a partial still at its sentinel
  const bool uses_factors = !is_dry && ftag != 0u;
  constexpr uint32_t MT = K_NORM / 128;
  // 【注】线程分工：sel = 0 是 b、1 是 a；mt = 第几个 tile；half = 行 0-3 还是行 4-7（T<=4 时后半不用读）。共 4×40=160 个线程参与。
  const uint32_t sel = (uint32_t)pt / (2 * MT), r = (uint32_t)pt % (2 * MT), mt = r >> 1, half = r & 1u;
  if (pt < (int)(4 * MT) && (half == 0 || T > 4)) {
    // 【注】部分和地址：[parity][mt][96 个输出][NT]，b 在输出 hv，a 在输出 GDN_HV + hv（48 + hv）。
    const uint32_t* const p = reinterpret_cast<const uint32_t*>(xn_base) +
                              (((size_t)(epoch & 1) * MT + mt) * BA_OUT + (sel ? GDN_HV + hv : hv)) * NT + 4 * half;
    uint4 w = ld_relaxed_v4(p);
    if (!is_dry) {
      // 【注】只检查 T 以内的行（T 之外从不写，会永远是哨兵）；有哨兵就退避 64ns 后重读。
      const uint32_t nt = min(4u, T - 4 * half);  // (rows past T: never written)
#pragma unroll 1
      for (;;) {
        const bool is_stale =
            (w.x == ~0u) || (nt > 1 && w.y == ~0u) || (nt > 2 && w.z == ~0u) || (nt > 3 && w.w == ~0u);
        if (!is_stale) break;
        __nanosleep(BA_PART_POLL_NS);
        w = ld_relaxed_v4(p);
      }
      // 【注】放进 scr 的 [sel][行][tile] 布局，方便后面按 tile 顺序求和。
      float* const o = scr + (sel * NT + 4 * half) * MT + mt;
      o[0] = __uint_as_float(w.x), o[MT] = __uint_as_float(w.y), o[2 * MT] = __uint_as_float(w.z), o[3 * MT] = __uint_as_float(w.w);
    }
  }
  named_sync(BAR_PRO, NPRO);
  // 【注】前 2T 个线程各求一个 (行, b/a)：按 tile 顺序累加 40 个部分；erstd 时等 epilogue 发布因子后乘 f_t；最后 bf16 舍入。
  if (!is_dry && pt < (int)(2 * T)) {  // (b / a of row pt / 2): bf16, as in_proj_ba's output
    const float* const i = scr + ((pt & 1) * NT + pt / 2) * MT;
    float s = 0.f;
#pragma unroll 8
    for (uint32_t k = 0; k < MT; k++) s += i[k];
    if (uses_factors) {
      shared_b_wait_tag(factors_slot, ftag);
      float fv;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(fv) : "r"(fac + (uint32_t)(pt / 2) * 4));
      s = __fmul_rn(s, fv);
    }
    ba[(pt & 1) * NT + pt / 2] = bf16_round(s);
  }
  // 【注】再同步一次：保证 sm.ba 写完后 GDN 核心（下一条在这些 warp 上执行的指令）才读。
  if (!is_dry) named_sync(BAR_PRO, NPRO);  // (sm.ba complete before the GDN core reads it: pro_ba_pub's ordering)
}
// 【注】pro_ba_pub 的 T 参数里顺带编码 value head：低 8 位是 T，bit 8 起是 head。
constexpr uint32_t BA_T_HEAD_SHIFT = 8;     // pro_ba_pub's T argument: the item's value head from this bit
constexpr uint32_t BA_T_ROWS_MASK = 0xffu;  // pro_ba_pub's T argument: the token rows T
// pro_ba_pub's T argument with the b / a partials: T, the item's value head in bits 8..
// 【注】ba_t：head = min(tile, GDN_ITEMS-1) / 3（从公式看，每个 value head 对应 3 个 GDN item）。
__device__ __forceinline__ uint32_t ba_t(const Instr& in, uint32_t T) {
  return T | (min(in.tile, (uint32_t)GDN_ITEMS - 1) / 3 << BA_T_HEAD_SHIFT);
}
// 【注】pro_ba_pub：共享 B 模式下 in_proj_qkv 作为 PRO_ACT 消费者（OpDesc::xn），自己没有 RMSNorm 的 v，
// 【注】就从生产者 finisher 发布的 bf16(x_n)（[2][NT][K]，哨兵 0xFFFF）重新读 v，按 pro_norm_rows 中 BA 的方式算 b/a：
// 【注】每线程 5 组 4 值，FHFMA.BF16 点积，warp 内求和，再按 warp 顺序相加，bf16 后写 sm.ba。
// shared B, in_proj_qkv as a PRO_ACT consumer (OpDesc::xn): b / a of this SM's GDN item from the published bf16(x_n)
// ([2][NT][K], sentinel 0xFFFF; xn_base: copy 0) as pro_norm_rows' BA: per thread its 5 quads q = pt + 256 i
// (FHFMA.BF16 with in_proj_ba's rows at bw), the warps' sums, the 8 warps in order into sm.ba (b [NT], a [NT]) as bf16
constexpr uint32_t SHARED_XN_STRIDE = NT * K_NORM * 2;  // bf16(x_n)'s launch-parity stride
// the producer's bf16(x_n) buffer (OpDesc::shared_xn; 0: none)
__device__ __forceinline__ uint64_t shared_xn_of(const OpDesc& prod) { return prod.shared_xn; }
// 【注】is_dry：空跑只做一行、不重轮询、不写 sm.ba（sm.ba 与暂存区中 in_proj_ba 的 a 行重叠，那时 a 行还在拷贝中）。
// 【注】factors_slot/ftag/fac：erstd 因子的交接（ftag=0 表示没有）。
// (is_dry: the dry run's, one row, nothing re-polled, sm.ba not written: it overlays in_proj_ba's a row, landing then)
// (factors_slot, ftag: the shared B's factors, epilogue warp 0's at fac once factors_slot holds ftag; ftag 0: none)
__device__ __noinline__ void pro_ba_pub(uint64_t xn_base, float* red, float* ba, int pt, const uint2* bw, uint32_t T,
                                     uint32_t epoch, bool is_dry, uint32_t factors_slot, uint32_t ftag, uint32_t fac) {
  // 【注】地址 bit0 = 1 表示生产者 finisher 存的是 b/a 部分点积（baw 模式），走 pro_ba_part。
  if (xn_base & 1u) {  // (the producer's finishers stored the b / a partials; T's bits 8.. the head)
    pro_ba_part(xn_base & ~(uint64_t)1, reinterpret_cast<float*>(const_cast<uint2*>(bw)), ba, pt, T >> BA_T_HEAD_SHIFT,
                T & BA_T_ROWS_MASK, epoch, is_dry, factors_slot, ftag, fac);
    return;
  }
  T &= BA_T_ROWS_MASK;
  const bool uses_factors = !is_dry && ftag != 0u;
  constexpr uint32_t K = K_NORM, NQ = K / 4;
  constexpr uint32_t XN_POLL_NS = 64;  // the backoff between two re-poll rounds of the rows still at the sentinel
  constexpr int RB = BARB;  // rows whose loads are in flight together
  // 【注】xn：本 parity 的 bf16(x_n) 中本线程第一个值的地址。
  const uint8_t* xn = reinterpret_cast<const uint8_t*>(xn_base) + (epoch & 1) * SHARED_XN_STRIDE + (uint32_t)pt * 8u;
  const uint32_t bws = smem_u32(bw) + (uint32_t)pt * 8u, reds = smem_u32(red);
// 【注】每次 RB=4 行的加载一起发出（隐藏延迟），然后逐行校验哨兵、算点积。
#pragma unroll 1
  for (uint32_t t0 = 0; t0 < T; t0 += RB) {
    uint2 ov[RB][NG5];
#pragma unroll
    for (int r = 0; r < RB; r++)
#pragma unroll
      for (int i = 0; i < NG5; i++) {
        ov[r][i] = make_uint2(0u, 0u);
        if (t0 + r < T) ov[r][i] = ld_relaxed_v2(xn + (size_t)(t0 + r) * K * 2 + i * NPRO * 8);
      }
#pragma unroll
    for (int r = 0; r < RB; r++) {
      const uint32_t t = t0 + r;
      if (t >= T) break;
      // 【注】发现 0xFFFF 哨兵（罕见）就整 warp 一起重读，轮间退避 64ns。
      uint32_t stale_bits = 0;
#pragma unroll
      for (int i = 0; i < NG5; i++) stale_bits |= sent_bits(ov[r][i].x) | sent_bits(ov[r][i].y);
      if (!is_dry && __builtin_expect(__any_sync(0xffffffffu, (stale_bits & 0x80008000u) != 0), 0)) {
#pragma unroll 1
        do {
#pragma unroll
          for (int i = 0; i < NG5; i++)
            if (((sent_bits(ov[r][i].x) | sent_bits(ov[r][i].y)) & 0x80008000u) != 0)
              ov[r][i] = ld_relaxed_v2(xn + (size_t)t * K * 2 + i * NPRO * 8);
          __nanosleep(XN_POLL_NS);
          stale_bits = 0;
#pragma unroll
          for (int i = 0; i < NG5; i++) stale_bits |= sent_bits(ov[r][i].x) | sent_bits(ov[r][i].y);
        } while (__any_sync(0xffffffffu, (stale_bits & 0x80008000u) != 0));
      }
      // 【注】点积：本线程 5 组 × 4 个值，与 in_proj_ba 的 b 行、a 行相乘累加（bf16 乘、fp32 累加）。
      float sb = 0.f, sa = 0.f;
#pragma unroll
      for (int i = 0; i < NG5; i++) {
        const uint2 wb = lds_u2(bws + i * NPRO * 8), wa = lds_u2(bws + NQ * 8 + i * NPRO * 8);
        const uint32_t p01 = ov[r][i].x, p23 = ov[r][i].y;
        sb = bf16lo_fma(wb.x, p01, sb), sb = bf16hi_fma(wb.x, p01, sb), sb = bf16lo_fma(wb.y, p23, sb), sb = bf16hi_fma(wb.y, p23, sb);
        sa = bf16lo_fma(wa.x, p01, sa), sa = bf16hi_fma(wa.x, p01, sa), sa = bf16lo_fma(wa.y, p23, sa), sa = bf16hi_fma(wa.y, p23, sa);
      }
      // 【注】warp 内求和，lane 0 写进归约区 [行][b/a][warp]。
      warp_sum2(sb, sa);
      if ((pt & 31) == 0) {
        sts_f32(reds + (RED_BA + (t * 2) * (NPRO / 32) + (pt >> 5)) * 4, sb);
        sts_f32(reds + (RED_BA + (t * 2 + 1) * (NPRO / 32) + (pt >> 5)) * 4, sa);
      }
    }
  }
  named_sync(BAR_PRO, NPRO);
  // 【注】前 2T 个线程按 warp 顺序求和，乘因子（erstd），bf16 舍入写 sm.ba。
  if (!is_dry && pt < (int)(2 * T)) {  // (b / a of row pt / 2): bf16, as in_proj_ba's output
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NPRO / 32; w++) s += red[RED_BA + pt * (NPRO / 32) + w];
    // 【注】共享 B 发布的是 bf16(x·(1+w)·c_t)，所以 b/a 要在 bf16 舍入前乘 f_t = rstd_t / c_t 才等于真正的 RMSNorm 结果。
    // (shared B: bf16(x * (1 + w) * c_t) published) b / a times f_t = rstd_t / c_t before their bf16 rounding: the
    // epilogue's factors (computed from B ready, while these rows load)
    if (uses_factors) {
      shared_b_wait_tag(factors_slot, ftag);
      float fv;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(fv) : "r"(fac + (uint32_t)(pt / 2) * 4));
      s = __fmul_rn(s, fv);
    }
    ba[(pt & 1) * NT + pt / 2] = bf16_round(s);
  }
  // 【注】所有 prologue 线程离开前确保 sm.ba 完整：GDN 核心紧接着在这些 warp 上运行（gdn_t.cuh GT_BA_SMEM：warp 1 读它），它自己前面没有 barrier。
  // sm.ba complete before any prologue thread leaves: the GDN core, next on these warps, reads it (gdn_t.cuh
  // GT_BA_SMEM: warp 1) with no barrier of its own before; its writers (pt < 2 T) may wait for the epilogue's factors
  if (!is_dry) named_sync(BAR_PRO, NPRO);
}

// 【注】prologue()：GEMV 指令的 B 操作数构建分派。根据 d.pro 选择：PRO_GDN_NORM（GDN 输出的门控 RMSNorm）、PRO_NORM_RESID、PRO_NORM_IN。
// 【注】wv（RMSNorm 权重，或 PRO_GDN_NORM 用 wv[0..3]）在依赖等待之前就加载好；bw 是 BA 用的 in_proj_ba 行。
// 【注】PRO_ACT 已在别处暂存；PRO_COPY_B 由前一条指令的 prologue（twin）写好，这里都不处理。
// The instruction's activation as the MMA's B operand (xb, plus NVFP4 scales in sfb), T token rows. wv (the RMSNorm's
// weights, or PRO_GDN_NORM's in wv[0..3]) are loaded before the dependency wait; bw: BA's in_proj_ba rows.
// PRO_ACT: staged already; PRO_COPY_B: written by the previous instruction's prologue (its twin).
__device__ __forceinline__ void prologue(const Instr& in, const OpDesc& d, const Smem& sm, int pt, const uint2 (&wv)[NG5],
                                         const SrcAcc& src, uint8_t* xb, uint8_t* sfb, const ChunkRange& cr2,
                                         uint8_t* xb2, const uint2* bw, uint32_t T, uint32_t& stg_phase,
                                         bool is_dry, uint32_t ll_token, const PeerB& pb, uint32_t t0, uint32_t t1) {
  // 【注】PRO_GDN_NORM：FLA（flash-linear-attention 库）的门控 RMSNorm，每 128 值一个头：y = (x·rstd)·w·(z·sigmoid(z))，再量化成 FP8 B。
  if (d.pro == PRO_GDN_NORM) {  // FLA's gated RMSNorm per head of 128: y = (x * rstd) * w * (z * sigmoid(z)), bf16
    // 【注】工作划分：块 b = 16 个值，token 行 = b/(nck·8)，头 = (b/8)%nck，头内第 b%8 块（一个头 = 8 个连续 lane）。
    // 【注】GDN 核心的输出（带 tag 的字）和门 z（in_proj_z 的带 tag 字，或 qkvz 累加器中的 z 和）一起加载，tag 不对的分轮重读（空跑不重读）。
    // block b = 16 values: token row b / (nck * 8), head (b / 8) % nck, its block b % 8 (a head: 8 consecutive lanes;
    // wv[0..3]: block pt % 8's norm weights); the core output's tagged words and the gate (in_proj_z's words, or the
    // qkvz sums: final once the core has its inputs) loaded at once, stale ones re-polled in rounds (not when dry)
    const ChunkRange cr = chunk_range(in, d);
    const float inv_s = div_full(1.0f, d.gs);
    // 【注】tok16：in_proj_z 字的 tag（高 16 位）应等于的值；nb：要处理的块总数。
    const uint32_t tok16 = ll_token & 0xffffu, per_row = cr.nck * 8, nb = (is_dry ? 1u : T) * per_row;
    float w[16];
    unpack16_bf16(make_uint4(wv[0].x, wv[0].y, wv[1].x, wv[1].y), make_uint4(wv[2].x, wv[2].y, wv[3].x, wv[3].y), w);
#pragma unroll 1
    // 【注】每轮 NPRO 个块，每线程一个。
    for (uint32_t b0 = 0; b0 < nb; b0 += NPRO) {
      const uint32_t b = b0 + pt;
      const bool in_range = b < nb;
      const uint32_t t = in_range ? b / per_row : 0u, j = (b / 8) % cr.nck, k = b % 8;
      // 【注】hk：块所在的头（chunk 号即头号，因为一个 FP8 chunk = 128 值 = 一个头）。
      const uint32_t hk = cr.kc0 + j < cr.spm ? cr.kc0 + j : cr.kc0 + j - cr.spm;  // the head
      float x[16], z[16], ss = 0.f;  // (defined on every path: a register defined under a condition only stays live
#pragma unroll                        // around the prologue's whole instruction loop)
      for (int i = 0; i < 16; i++) x[i] = z[i] = 0.f;
      if (in_range) {
        // 【注】GDN 核心输出：每个值是 64 位带 tag 的字（低 32 位存 2 个 bf16，高 32 位是 ll_token），一个块 16 值 = 8 个字。
        const uint64_t* lp = reinterpret_cast<const uint64_t*>(d.in0) + (size_t)t * (GDN_HV * GDN_V / 2) + hk * 64 + k * 8;
        uint64_t wd[8];
#pragma unroll
        for (int i = 0; i < 8; i++) wd[i] = ld_relaxed_b64(lp + i);
        // 【注】gate_ll：z 来自 in_proj_z 的带 tag 32 位字（低 16 位 bf16，高 16 位 tag），轮询直到 tag 全部等于 tok16。
        if (d.gate_ll) {
          const uint32_t* zp = reinterpret_cast<const uint32_t*>(d.res_in) + (size_t)t * (GDN_HV * GDN_V) + hk * 128 + k * 16;
          uint4 zv[4];
#pragma unroll
          for (int i = 0; i < 4; i++) zv[i] = ld_relaxed_v4(zp + 4 * i);
          if (!is_dry) {
#pragma unroll 1
            // 【注】轮询 z 的 tag。
            for (;;) {
              bool all_tagged = true;
#pragma unroll
              for (int i = 0; i < 4; i++)
                if ((zv[i].x >> 16) != tok16 || (zv[i].y >> 16) != tok16 || (zv[i].z >> 16) != tok16 ||
                    (zv[i].w >> 16) != tok16) {
                  all_tagged = false;
                  zv[i] = ld_relaxed_v4(zp + 4 * i);
                }
              if (all_tagged) break;
            }
          }
#pragma unroll
          for (int i = 0; i < 4; i++) {
            z[4 * i] = bf16lo(zv[i].x), z[4 * i + 1] = bf16lo(zv[i].y);
            z[4 * i + 2] = bf16lo(zv[i].z), z[4 * i + 3] = bf16lo(zv[i].w);
          }
        // 【注】否则 z 来自 qkvz 累加器中 GDN_CONV_DIM 之后的 z 部分（fp32），乘 alpha 再 bf16 舍入；__ldcg 走 L2。
        } else {
          const float4* zp = reinterpret_cast<const float4*>(
              reinterpret_cast<const float*>(src.acc) + (size_t)t * src.rs + GDN_CONV_DIM + hk * 128 + k * 16);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float4 zz = __ldcg(zp + i);
            z[4 * i] = bf16_round(src.alpha * zz.x), z[4 * i + 1] = bf16_round(src.alpha * zz.y);
            z[4 * i + 2] = bf16_round(src.alpha * zz.z), z[4 * i + 3] = bf16_round(src.alpha * zz.w);
          }
        }
        // 【注】等 GDN 核心输出的 tag 全部等于 ll_token（本 launch 写的），然后解包 16 个 bf16。
        if (!is_dry) {
#pragma unroll 1
          for (;;) {
            bool all_tagged = true;
#pragma unroll
            for (int i = 0; i < 8; i++)
              if ((uint32_t)(wd[i] >> 32) != ll_token) {
                all_tagged = false;
                wd[i] = ld_relaxed_b64(lp + i);
              }
            if (all_tagged) break;
          }
        }
#pragma unroll
        // 【注】解包 GDN 输出的 16 个 bf16，并累加平方和（一个线程 16 个值）。
        for (int i = 0; i < 8; i++) {
          x[2 * i] = bf16lo((uint32_t)wd[i]);
          x[2 * i + 1] = bf16hi((uint32_t)wd[i]);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) ss = fmaf(x[i], x[i], ss);
      }
// 【注】8 个 lane 的平方和（一个头 128 值）用 xor 1/2/4 蝶形归约。
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (in_range) {
        // 【注】rsqrt_tri 等 *_tri 函数复现 Triton 的数学函数 lowering（逐 bit 对齐 FLA 的 Triton kernel）。
        const float rstd = rsqrt_tri(ss / 128.0f + d.eps);
        uint32_t c[4];
#pragma unroll
        // 【注】每 4 个值量化成 FP8（截断 ±448）打包成 32 位，16 个值 = 16 字节写进 B（chunk j、组 k、行 t）。
        for (int i = 0; i < 4; i++) {
          float q[4];
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const float zz = z[4 * i + e];
            const float v = bf16_round(((x[4 * i + e] * rstd) * w[4 * i + e]) * (zz * sigmoid_triton(zz)));
            q[e] = fminf(fmaxf(v * inv_s, -448.f), 448.f);
          }
          c[i] = f32x2_to_e4m3x2(q[0], q[1]) | (f32x2_to_e4m3x2(q[2], q[3]) << 16);
        }
        *reinterpret_cast<uint4*>(b_addr(xb, j, k * 16, t)) = make_uint4(c[0], c[1], c[2], c[3]);
      }
    }
  // 【注】PRO_NORM_RESID：按 kind × 残差类型 × 是否 AUX_SPLIT 选择 pro_norm_rows 的模板实例。
  // 【注】d.xn 非 0（FP8，in_proj_qkv）时用 BA 实例，顺带算 in_proj_ba。
  } else if (d.pro == PRO_NORM_RESID) {
    if (d.kind == KIND_NVFP4) {
      // (AUX_SPLIT: the CTA pair's instance; the other has no SPLIT code)
      if (d.res_bf16) {
        if (in.aux & AUX_SPLIT)
          pro_norm_rows<KIND_NVFP4, true, true, false, true>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T,
                                                             stg_phase, is_dry, pb, t0, t1);
        else
          pro_norm_rows<KIND_NVFP4, true, true, false, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T,
                                                              stg_phase, is_dry, pb, t0, t1);
      } else {
        if (in.aux & AUX_SPLIT)
          pro_norm_rows<KIND_NVFP4, true, false, false, true>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T,
                                                              stg_phase, is_dry, pb, t0, t1);
        else
          pro_norm_rows<KIND_NVFP4, true, false, false, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T,
                                                               stg_phase, is_dry, pb, t0, t1);
      }
    } else if (d.xn) {
      pro_norm_rows<KIND_FP8, true, false, true, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T, stg_phase,
                                                        is_dry, pb, t0, t1);
    } else {
      if (in.aux & AUX_SPLIT)
        pro_norm_rows<KIND_FP8, true, false, false, true>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T, stg_phase,
                                                          is_dry, pb, t0, t1);
      else
        pro_norm_rows<KIND_FP8, true, false, false, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T, stg_phase,
                                                           is_dry, pb, t0, t1);
    }
  // 【注】PRO_NORM_IN（第 0 层：输入是嵌入行，无残差）：FP8 或 BF16。
  } else if (d.pro == PRO_NORM_IN) {
    if (d.kind == KIND_FP8)
      pro_norm_rows<KIND_FP8, false, true, false, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T, stg_phase,
                                                         is_dry, pb, t0, t1);
    else
      pro_norm_rows<KIND_BF16, false, true, false, false>(in, d, sm, pt, wv, src, xb, sfb, cr2, xb2, bw, T, stg_phase,
                                                          is_dry, pb, t0, t1);
  }
}


// 【注】zero_next_acc：把本指令负责的那一片"下一 parity"的累加器副本清零（下一次 launch 用它累加）。按 tile/n_inst 均分。
// zero this instruction's slice of the op's next-parity accumulator copy
template <int NTH = NPRO>  // (pt: 0 .. NTH - 1)
__device__ __forceinline__ void zero_next_acc(const Instr& in, const OpDesc& d, int pt, uint32_t epoch) {
  const uint32_t n16 = d.acc_bytes / 16;
  uint4* p = reinterpret_cast<uint4*>(acc_copy(d, epoch + 1));
  // 【注】用 32 位乘除：一个 op 的 16 字节字数 × 指令数不会超过 2^32；64 位除以运行时除数会走慢速子程序，而这段代码在 o_proj、out_proj 的关键路径上。
  // (32-bit products and divisions: an op's 16-byte words times its instruction count stay below 2^32; a 64-bit
  // division by a runtime divisor is a slow-path routine, on the path of the GEMVs that start right after a non-GEMV
  // instruction: o_proj, out_proj)
  const uint32_t i0 = n16 * in.tile / d.n_inst, i1 = n16 * (in.tile + 1) / d.n_inst;
  for (uint32_t i = i0 + pt; i < i1; i += NTH) p[i] = make_uint4(0, 0, 0, 0);
  // 【注】val（validated）op：把下一次 launch 的 bf16 输出副本复位成哨兵 0xFFFF（本次 launch 没人读它）。
  if (d.val) {  // the next launch's output copy back to the sentinel (read by no one in this launch)
    const uint32_t m16 = NT * d.mtiles * 128 * 2 / 16;  // [NT][mtiles * 128] bf16
    uint4* o = reinterpret_cast<uint4*>(cnt_out(d, epoch + 1));
    const uint32_t j0 = m16 * in.tile / d.n_inst, j1 = m16 * (in.tile + 1) / d.n_inst;
    for (uint32_t j = j0 + pt; j < j1; j += NTH) o[j] = make_uint4(~0u, ~0u, ~0u, ~0u);
  }
}


// 【注】ss_phase：投机采样器的第 ph 个阶段（0..2 = A..C），在 prologue warp 上处理一个 item。
// 【注】参数 SsArgs 放在共享内存（不占寄存器跨阶段），之后是 SsSmem 工作区；a0 时先做 A0 阶段。
// 【注】__noinline__：代码放在 mk_main 之外；英文注释说内联会挪动 GDN 核心的代码位置，而 GDN 核心的速度对代码布局敏感。
// The spec sampler's phase ph (0 .. 2: A .. C) of an item on the prologue warps, its scratch at base: the phases'
// arguments (in smem: no registers held across them), SsSmem; phase A0 first with a0. Not inlined: its code lies
// outside mk_main's (inlined, it would move the GDN core's code, whose speed depends on its placement)
__device__ __noinline__ void ss_phase(const SsDesc& sd, uint32_t T, uint8_t* base, int pt, uint32_t ph, uint32_t item,
                                      bool a0, bool is_dry) {
  SsArgs& sa = *reinterpret_cast<SsArgs*>(base);
  SsSmem<NPRO>& ssh = *reinterpret_cast<SsSmem<NPRO>*>(base + SS_ARGS_BYTES);
  // 【注】pt 0 填好参数，同步后所有线程开始。LpGrp：线程组描述（线程号 + 使用的 named barrier）。
  if (pt == 0) sa = ss_args(sd, (int)T);
  named_sync(BAR_PRO, NPRO);
  const LpGrp<NPRO> gp{pt, BAR_PRO};
  if (a0) {
    ss_phase_a0(gp, ssh, sa, (int)item);
    named_sync(BAR_PRO, NPRO);
  }
  if (ph == 0) ss_phase_a(gp, ssh, sa, (int)item, is_dry);
  else if (ph == 1) ss_phase_b(gp, ssh, sa, (int)item, (int)sd.slices, is_dry);
  else ss_phase_c(gp, ssh, sa, (int)sd.slices, is_dry);
  named_sync(BAR_PRO, NPRO);  // (the group's smem free for the next phase)
}

// 【注】================================ draft 阶段 ================================
// 【注】本步 verify + 采样结束后，同一个 launch 继续执行 draft 模型（DFlash）的指令，提议下一步的候选 token。
// 【注】draft 的角色代码在 ../draft/csrc/dk_roles.cuh（命名空间 dk），这里只做衔接：寄存器重分配、共享内存复用、环与 TMEM 状态交接。
// 【注】BAR_DRAFT=15：draft 阶段的 named barrier，参与者是除 warp 6、7（空闲）以外的 448 个线程。
// ------------------------------------------------------------------------------------------------ the draft's phase
constexpr int BAR_DRAFT = 15;                         // (the role warps: 6 and 7 idle)
constexpr int DRAFT_SYNC_THREADS = NTHREADS - 2 * 32;
// 【注】draft 的共享内存布局复用 B 缓冲和暂存区：先是 dk::BBUF_BYTES 的 B 缓冲，然后 DraftShared，然后 DkArgs（都 16 字节对齐）。
constexpr uint32_t DRAFT_SH_OFF = (dk::BBUF_BYTES + 15) / 16 * 16;
constexpr uint32_t DRAFT_ARGS_OFF = (DRAFT_SH_OFF + (uint32_t)sizeof(dk::DraftShared) + 15) / 16 * 16;
// 【注】一组编译期检查：draft 的寄存器需求不超过本 kernel 的划分；共享内存放得下；权重环级数和 stage 大小一致（同一个环）；
// 【注】TMEM 列、epilogue 线程数、worker 线程数一致；指令和描述符大小相同（共用一张指令表和描述符表），draft 的 op 编号不冲突；named barrier 编号不冲突。
static_assert(DREG_EPI >= dk::REG_EPI && DREG_HI >= dk::REG_HI && REG_LO >= dk::REG_LO, "the draft's registers");
static_assert(DRAFT_ARGS_OFF + sizeof(dk::DkArgs) <= 2 * B_SLOT_BYTES + STG_BYTES && B_SLOT_BYTES % 1024 == 0,
              "the draft's shared memory over the B buffers and the staging buffer");
static_assert(dk::NSTAGE == NSTAGE && dk::STAGE_STRIDE == STAGE_BYTES && dk::STAGE_BYTES <= STAGE_BYTES, "one ring");
static_assert(dk::T_COLS <= T_COLS && dk::NEPI == 4 * 32 && dk::NWT == NPRO, "TMEM, the epilogue and the workers");
static_assert(sizeof(dk::Instr) == sizeof(Instr) && sizeof(dk::GemvDesc) == sizeof(OpDesc) && DK_OP_BASE > OP_PREV,
              "one instruction list and descriptor table");
static_assert(BAR_DRAFT > BAR_GDNT && dk::BAR_EPI == BAR_EPI, "named barriers");

// 【注】mbarrier 数组布局：前 3·NSTAGE 个给环（full[6]、empty[6]，第三组 NSTAGE 个在本文件中没有找到使用处（推测为保留）），其后按 MBAR_* 偏移：
// 【注】dfull[2]、dempty[2]、xfull[2]、xempty[2]、stg_full、stg2_full、pfull[2]、pfree[2]，共 MBAR_TAIL=14 个。
// the mbarriers past the ring's: bars[3 * NSTAGE + MBAR_*], dfull[2] the first
constexpr int MBAR_DEMPTY = 2;     // dempty[2]
constexpr int MBAR_XFULL = 4;      // xfull[2]
constexpr int MBAR_XEMPTY = 6;     // xempty[2]
constexpr int MBAR_STG_FULL = 8;   // stg_full
constexpr int MBAR_STG2_FULL = 9;  // stg2_full
constexpr int MBAR_PFULL = 10;     // pfull[2]
constexpr int MBAR_PFREE = 12;     // pfree[2]
constexpr int MBAR_TAIL = 14;      // all of them
// 【注】DraftCtx：draft 角色眼中的本 CTA 共享内存（dk::Smem）和参数指针（draft_setup 之后参数已拷进共享内存）。
// the draft's view of this CTA's shared memory and its arguments (in shared memory once draft_setup has run)
struct DraftCtx {
  dk::Smem sm;
  const dk::DkArgs* a;
};
// 【注】draft_ctx：直接从共享数组重建 draft 的视图，而不是从 verify 角色的 Smem 变量派生，这样 verify 循环中的变量不必一直活到 draft 阶段（省寄存器）。
// (from the shared arrays themselves, not from the roles' Smem: nothing kept live across the verify's loops)
__device__ __forceinline__ DraftCtx draft_ctx(uint8_t* smem_raw, uint64_t* bars, const uint32_t& tmem_slot,
                                              volatile uint32_t* epi_count) {
  DraftCtx c;
  // 【注】draft 的 B 缓冲与 verify 的 B 缓冲在同一位置（环之后）；DraftShared::bind 填好它里面的屏障指针等。
  uint8_t* xb = smem_raw + NSTAGE * STAGE_BYTES;
  reinterpret_cast<dk::DraftShared*>(xb + DRAFT_SH_OFF)->bind(c.sm);
  c.sm.stages = smem_raw;
  c.sm.bbuf = xb;
  // 【注】环的 full/empty 和累加器的 dfull/dempty 与 verify 共用同一组 mbarrier，所以相位状态要通过 DraftHandoff 接续。
  c.sm.full = bars;
  c.sm.empty = bars + NSTAGE;
  c.sm.dfull = bars + 3 * NSTAGE;
  c.sm.dempty = bars + 3 * NSTAGE + MBAR_DEMPTY;
  c.sm.epi_rel = epi_count;
  // 【注】TMEM 基址用 volatile 读，防止编译器把它提前到 verify 阶段并一直占用寄存器。
  c.sm.tmem = *reinterpret_cast<const volatile uint32_t*>(&tmem_slot);
  c.a = reinterpret_cast<const dk::DkArgs*>(xb + DRAFT_ARGS_OFF);
  return c;
}
// 【注】draft_sync：draft 阶段所有参与角色 warp 的 named barrier（448 线程，warp 6、7 不参与）。
// the role warps' barrier (every warp of them, convergent)
__device__ __forceinline__ void draft_sync() { named_sync(BAR_DRAFT, DRAFT_SYNC_THREADS); }
// 【注】draft_setup：一个 warp 在两次 barrier 之间执行。把 DkArgs 拷进共享内存、初始化 DraftShared 的 mbarrier、
// 【注】读取 draft 自己的 epoch 并计数（kernel 结束时据此推进）、等待 draft 依赖的两个本步计数器。
// the draft's shared state (one warp, between the two barriers): DraftShared's barriers, the arguments, the draft's
// epoch (read once per CTA, counted for its advance at the kernel's end), the step's counters the draft reads
__device__ __forceinline__ void draft_setup(const MKArgs& a, uint8_t* smem_raw, int lane, const volatile uint32_t* host_epoch,
                                            volatile uint32_t* d_epoch, volatile uint32_t* epi_count) {
  uint8_t* xb = smem_raw + NSTAGE * STAGE_BYTES;
  const uint64_t* src = reinterpret_cast<const uint64_t*>(a.draft);
  uint64_t* dst = reinterpret_cast<uint64_t*>(xb + DRAFT_ARGS_OFF);
  // 【注】DkArgs 按 8 字节分给 32 个 lane 拷贝；__ldg 走只读缓存。
  for (uint32_t i = lane; i < sizeof(dk::DkArgs) / 8; i += 32) dst[i] = __ldg(src + i);
  reinterpret_cast<dk::DraftShared*>(xb + DRAFT_SH_OFF)->init(lane, 32);
  // 【注】fence.mbarrier_init.release.cluster：保证 mbarrier 的初始化对 cluster 内其它线程（以及异步单元）可见后再使用。
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  // 【注】epoch 读取和两个等待分到不同 lane 上，各自的往返延迟可以重叠；setup 之后的 barrier 保证所有角色都排在每个 lane 的 acquire 之后。
  // the epoch and the two waits on lanes of their own: their round trips overlap (the barrier after the setup orders
  // every role after each lane's acquire)
  const uint32_t epoch = *host_epoch;
  // 【注】lane 0：epi_count 清零（draft 的指令从 0 重新编号）；acquire 读 draft 的 epoch，并给"已读 CTA 数"原子 +1（与主 epoch 的推进方式相同）。
  if (lane == 0) {
    *epi_count = 0;  // (the gate word counts the draft's instructions from its first: dk_roles.cuh's numbering)
    uint32_t* de = a.draft->epoch;
    *d_epoch = ld_acquire(de);
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(de + 1) : "memory");
  // 【注】lane 1：等最后一个 aux 层的残差（draft 的输入隐藏状态）全部写完。
  } else if (lane == 1) {
    wait_counter(a.counters + a.draft_aux, (epoch + 1) * a.ctr_count[a.draft_aux]);
  // 【注】lane 2：等投机采样器最后一个阶段完成（得到本步接受的 token）。
  } else if (lane == 2) {
    wait_counter(a.counters + a.draft_sampler, (epoch + 1) * a.ctr_count[a.draft_sampler]);
  // 【注】lane 3：性能分析用的时间戳（tstamp 非空时才记录）。
  } else if (lane == 3 && a.draft->tstamp) {  // (profiling: the draft's frame, its start; the SM clock over the draft)
    const dk::Trace frame{nullptr, 0, a.draft->tstamp + (((size_t)blockIdx.x * dk::NROLE + dk::R_SF) * (dk::MAX_INSTR + 1) + dk::MAX_INSTR) * dk::NSUB};
    frame.stamp(1), frame.put(4, clock64());
  }
  __syncwarp();
}
// 【注】DraftHandoff：verify→draft 交接时各角色的状态通过共享内存传递（不让 verify 循环的寄存器活到 draft 代码里）：
// 【注】环位置 cc 和累加器段位置 seg（取 MMA warp 的，在 verify 指令结束时所有角色的值相同）、draft epoch、本 launch 的 epoch。
// the roles' state at the transition, through shared memory (nothing of the verify's loops is kept live into the
// draft's, whose registers then follow its own code): the ring and accumulator positions (the MMA warp's, equal in
// every role at the end of the verify's instructions), the epoch
struct DraftHandoff {
  uint32_t cc[3], seg[3], epoch, host_epoch;  // (epoch: the draft's; host_epoch: this launch's)
};
__device__ __forceinline__ void handoff_put(volatile uint32_t* w, const RingPos& p) { w[0] = p.n, w[1] = p.slot, w[2] = p.phase; }
__device__ __forceinline__ dk::RingPos handoff_get(const volatile uint32_t* w) {
  dk::RingPos q;
  q.n = w[0], q.slot = w[1], q.phase = w[2];
  return q;
}

// 【注】================================ kernel 主体 mk_main ================================
// 【注】__cluster_dims__(2,1,1)：每 2 个 CTA 组成一个 cluster（AUX_SPLIT 的 CTA 对）；GB300 的 152 个 SM = 76 个 cluster，每个 SM 一个 CTA。
// 【注】__launch_bounds__(512, 1)：每 SM 最多 1 个 CTA，编译器按 128 寄存器/线程分配（65536/512）。
// 【注】__grid_constant__：参数直接从常量参数空间读，不复制。RecParam：step record 的头部作为 launch 参数传入（省掉一次 H2D 拷贝）。
// ------------------------------------------------------------------------------------------------ kernel
// a cluster of 2 CTAs (the CTA pair of AUX_SPLIT; 76 clusters of 2 on GB300's 152 SMs: every SM)
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, 1) mk_main(const __grid_constant__ MKArgs a_param,
                                                                             const __grid_constant__ RecParam rp) {
  // 【注】参数拷进共享内存：整个 kernel 到处引用，局部副本会被放进 local memory（延迟接近 L2）。前 sizeof/8 个线程每人拷 8 字节。
  // the launch arguments in smem: referenced throughout (a local copy would live in local memory, ~L2 latency)
  __shared__ MKArgs a_sh;
  if (threadIdx.x < sizeof(MKArgs) / 8)
    reinterpret_cast<uint64_t*>(&a_sh)[threadIdx.x] = reinterpret_cast<const uint64_t*>(&a_param)[threadIdx.x];
  // 【注】step record 头部拷进 rec_sh（step.cuh）：来自 launch 参数（rec_param=1）或设备内存。之后所有读 record 头部的地方都读这份。
  // the record's header: every read of it (step.cuh rec_i32, gdn_t.cuh gt_word) is from this copy
  if (threadIdx.x < SR_BT) rec_sh[threadIdx.x] = a_param.rec_param ? rp.w[threadIdx.x] : __ldg(a_param.rec + threadIdx.x);
  __syncthreads();
  const MKArgs& a = a_sh;
  static_assert(65536 / NTHREADS >= REG_LAUNCH, "launch registers");
  // 【注】NO_CTR = 0xffff：Instr::dep/done 或 OpDesc::src 表示"无计数器"。
  constexpr uint16_t NO_CTR = 0xffff;  // Instr::dep / done, OpDesc::src: none (schedule.py NO_CTR)
  // 【注】动态共享内存：环 + 2 个 B 槽 + 暂存区（1024 字节对齐，满足 128B swizzle 和 TMA 的对齐要求）。下面是若干静态共享变量：
  // 【注】bars：所有 mbarrier；pdesc_sh：prologue warp 当前 GEMV 的描述符副本；red：prologue 归约区；epi_x：epilogue 交换区 + 共享 B 区 + 因子 + tag 槽；
  // 【注】tmem_slot：tcgen05.alloc 写回的 TMEM 基址；epi_count：已释放写入的 epilogue 指令数（producer gate 用）；
  // 【注】stg_count：prologue 已暂存输入的 GEMV 指令数（节流用）；pro_cnt：prologue 已完成、等 warp 7 代发 release 计数的 GEMV 数；
  // 【注】prod_n：producer 已发出的环位置数（停放用）；irange_sh：本 CTA 的 verify 指令区间 [0]、[1]，T [2]，列表末尾 [3]；dho：draft 交接状态。
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ uint64_t bars[3 * NSTAGE + MBAR_TAIL];
  __shared__ __align__(16) OpDesc pdesc_sh;  // the prologue warps' current GEMV descriptor
  __shared__ __align__(16) float red[RED_FLOATS];
  __shared__ __align__(16) float epi_x[2 * 64 * NT + SHARED_B_SM_BYTES / 4 + 4 * NT + SHARED_B_TAG_WORDS];
  __shared__ uint32_t tmem_slot;
  __shared__ volatile uint32_t epi_count;  // instructions whose epilogue has released its writes (the producer's gate)
  __shared__ volatile uint32_t stg_count;  // GEMV instructions whose prologue has staged its inputs (pacing)
  __shared__ uint32_t pro_cnt;  // GEMV prologues done whose releasing count warp 7 issues (release / acquire.cta)
  __shared__ volatile uint32_t prod_n;     // ring positions the producer has issued (TMEM parking)
  __shared__ uint32_t irange_sh[4];  // this CTA's verify instructions [0, 1), the step's token rows T, its list's end
  __shared__ DraftHandoff dho;      // the roles' state at the draft's start
  // 【注】填 Smem：动态共享内存依次是环（6 × 18KB）、B 槽 0/1（NVFP4 缩放在槽内 SFB_OFF 处）、暂存区。
  Smem sm;
  sm.stages = smem_raw;
  sm.xb = smem_raw + NSTAGE * STAGE_BYTES;  // (draft_ctx: the same place)
  sm.sfb = sm.xb + SFB_OFF;
  sm.stg = sm.xb + 2 * B_SLOT_BYTES;
  sm.full = bars;
  sm.empty = bars + NSTAGE;
  sm.dfull = bars + 3 * NSTAGE;
  sm.dempty = bars + 3 * NSTAGE + MBAR_DEMPTY;
  sm.xfull = bars + 3 * NSTAGE + MBAR_XFULL;
  sm.xempty = bars + 3 * NSTAGE + MBAR_XEMPTY;
  sm.stg_full = bars + 3 * NSTAGE + MBAR_STG_FULL;
  sm.stg2_full = bars + 3 * NSTAGE + MBAR_STG2_FULL;
  sm.pfull = bars + 3 * NSTAGE + MBAR_PFULL;
  sm.pfree = bars + 3 * NSTAGE + MBAR_PFREE;
  sm.red = red;
  sm.xchg = epi_x;
  // 【注】sm.ba 位于暂存区的 GT_BA_OFF 处（gdn_t.cuh 中 GT_BA_SMEM 模式读取 b/a 的地方）。
  sm.ba = reinterpret_cast<float*>(sm.stg + GT_BA_OFF);  // (gdn_t.cuh GT_BA_SMEM's sums)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // 【注】epoch：launch 序号（acquire 读）。每个 CTA 读完后给 epoch[1] +1；CTA 0 在结束时等所有 CTA 都读过后再推进 epoch。
  // 【注】下一次 launch 在同一 stream 上排在本次之后，所以不需要其它 kernel 结束同步。
  // 【注】很多缓冲按 epoch 奇偶双份使用，计数器的目标值也是 (epoch+1) × 每次 launch 的计数。
  // the launch's epoch; CTA 0 advances it at its end, once every CTA has read it (the next launch is stream-ordered
  // after this one, so no other end-of-kernel synchronization is needed)
  const uint32_t epoch = ld_acquire(a.epoch);
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(a.epoch + 1) : "memory");
  // 【注】线程 0 初始化所有 mbarrier（第二个参数是"每相需要的到达次数"）：
  // 【注】full/empty 各 1（producer 的 expect_tx / MMA 的 commit）；dfull 1（MMA commit）、dempty 4（4 个 epilogue warp 各 arrive 一次）；
  // 【注】xfull 1（prologue）、xempty 1（MMA commit）；pfull 1（本 CTA 的 expect，字节由对方 st.async 完成）、pfree 1（对方 arrive）。
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSTAGE; s++) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], 1);
    }
    for (int b = 0; b < 2; b++) {
      mbar_init(&sm.dfull[b], 1);
      mbar_init(&sm.dempty[b], 4);
      mbar_init(&sm.xfull[b], 1);
      mbar_init(&sm.xempty[b], 1);  // the MMA issuer's commit
      mbar_init(&sm.pfull[b], 1);   // this CTA's expect (the other CTA's bytes complete it)
      mbar_init(&sm.pfree[b], 1);   // the other CTA's arrival
    }
    mbar_init(sm.stg_full, 1);
    mbar_init(sm.stg2_full, 1);
    // 【注】attn_init：注意力模块的共享状态初始化（attention.cuh）；各种计数清零。
    attn_init();
    epi_count = 0;
    stg_count = 0;
    pro_cnt = 0;
    *reinterpret_cast<uint32_t*>(shared_b_sm(sm) + SHARED_B_DRAFT_ROWS_OFF) = 0;
    prod_n = 0;
    // 【注】本 CTA 的指令区间：verify 指令 [sm_off[b], sm_draft[b])，draft 指令 [sm_draft[b], sm_off[b+1])（draft 指令排在最后）。
    irange_sh[0] = a.sm_off[blockIdx.x];
    irange_sh[1] = a.sm_draft ? a.sm_draft[blockIdx.x] : a.sm_off[blockIdx.x + 1];  // (the draft's instructions last)
    irange_sh[3] = a.sm_off[blockIdx.x + 1];
    dho.host_epoch = epoch;
    // 【注】T = clamp(record 的 SR_NTOK, 1, NT)。
    irange_sh[2] = (uint32_t)min(max(rec_i32(a.rec, SR_NTOK), 1), NT);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // 【注】TMEM 分配：tcgen05.alloc 由一个 warp 执行，分配 512 列，把基址写到共享内存 tmem_slot；
  // 【注】relinquish_alloc_permit 表示本 CTA 不再分配（允许其它 CTA 分配，这里每 SM 只有一个 CTA）。
  if (warp == W_MMA) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(&tmem_slot)), "n"(T_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  // 【注】tcgen05 fence + __syncthreads：让所有线程看到 tmem_slot 和 mbarrier 初始化。
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  // 【注】cluster_sync：确保 cluster 中对方 CTA 的 mbarrier 也初始化好了，才能向它们 arrive / st.async。
  cluster_sync();  // (the other CTA's mbarriers initialized before any arrival on them)
  sm.tmem = tmem_slot;
// 【注】下面几个宏：在每个角色内部才从共享内存读取指令区间和 T。如果在分角色之前算好，这些值会跨越角色分支一直活着，
// 【注】在只有 56 个寄存器的 warpgroup 1 角色里导致溢出。MK_DRAFT_RANGE 读 draft 的指令区间和 draft epoch。
// the instruction range from smem, inside each role (computed before the role split, the values would be live across
// it and spill in the REG_LO roles)
#define MK_ROLE_RANGE                                                          \
  const uint32_t i0 = *reinterpret_cast<const volatile uint32_t*>(&irange_sh[0]); \
  const uint32_t i1 = *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1])
#define MK_ROWS const uint32_t T = *reinterpret_cast<const volatile uint32_t*>(&irange_sh[2])
// the draft's loop variables from shared memory (its first instruction, the list's end, the draft's epoch)
#define MK_DRAFT_RANGE                                                                         \
  const uint32_t d1 = *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1]);              \
  const uint32_t d_end = *reinterpret_cast<const volatile uint32_t*>(&irange_sh[3]);           \
  const uint32_t d_epoch = *reinterpret_cast<const volatile uint32_t*>(&dho.epoch)
  // 【注】cc / seg / xg：环 stage 位置、累加器段位置、B 缓冲（GEMV 指令）位置。每个角色按同样规则各自推进一份，不需要互相通信就保持一致。
  // ring positions, replayed identically by each role: stages, NVFP4 stages, segments, GEMV instructions (B buffers)
  RingPos cc, seg, xg;
  // 【注】每个 warpgroup 的 setmaxnreg 必须"支配"（dominate）其角色代码，ptxas 才能按该寄存器数为那一段代码分配寄存器。
  // (each warpgroup's setmaxnreg dominates its roles' code: ptxas allocates a region by the setmaxnreg dominating it)
  // 【注】---- warpgroup 1：TMA / MMA / TMEM 杂务角色 ----
  // 【注】setmaxnreg.dec：把本 warpgroup 每线程寄存器降到 56，让出的寄存器给 prologue。
  if (warp >= W_PROD && warp < W_PRO0) {  // warpgroup 1: the TMA / MMA / TMEM roles
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_LO));
  // 【注】---- producer（warp 4）：按指令顺序为 GEMV 和注意力发 TMA 加载 ----
  if (warp == W_PROD) {
    MK_ROLE_RANGE;
    // 【注】last_gemv：本 SM 上一个 GEMV 指令的编号（相对 i0，+1）；last_gemv_relaxed：它的完成计数是 relaxed，不需要 gate。
    constexpr uint32_t GATE_POLL_NS = 64;     // the backoff between two polls of the epilogue's count (the gate)
    constexpr uint32_t ATT_REL_POLL_NS = 32;  // the backoff between two polls of att_rel
    uint32_t last_gemv = 0;  // 1 + this SM's last GEMV instruction (relative to i0); 0: none yet
    bool last_gemv_relaxed = false;  // its count is relaxed (validated op, or no waiter): nothing to gate
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      if (in.op == OP_GEMV) {
        const OpDesc d = a.descs[in.desc];
        // 【注】producer gate：下一个 op 的权重要等本 CTA 上一个 GEMV 的 epilogue 释放结果之后才开始流。原因：release 的 fence 要等本 SM 上所有在途 TMA 加载结束，
        // 【注】若先发一堆新加载，release 会被拖慢；而依赖它的 op 反正也要等这个 release。AUX_NOGATE 可关掉这个等待。
        // the next op's weights only once this CTA's last GEMV has released its results (across other instructions
        // too): the release's fence waits for every TMA load in flight on this SM, and the dependent op waits for it
        // anyway (Instr::aux bit 2: no wait, schedule.py mark_gate)
        if (last_gemv && !last_gemv_relaxed && !(in.aux & AUX_NOGATE))
          while (epi_count < last_gemv) __nanosleep(GATE_POLL_NS);
        last_gemv = ii - i0 + 1;
        last_gemv_relaxed = (in.done & DONE_RELAXED) != 0 || (in.aux & AUX_EPI_RELAXED) != 0;
        produce_gemv(in, d, sm, cc, stg_count, ii - i0 + 1, &prod_n);
      // 【注】注意力：同样等 qkv 投影在本 SM 上释放结果后再加载 KV（attention.cuh 的 produce_attn 负责具体加载）。
      } else if (in.op == OP_ATTN) {
        // the attention's loads too only once the qkv projection on this SM has released its sums (its fence waits for
        // the loads in flight, and the attention's dependency is every SM's release)
        if (last_gemv && !last_gemv_relaxed)
          while (epi_count < last_gemv) __nanosleep(GATE_POLL_NS);
        produce_attn<NSTAGE>(in, reinterpret_cast<const AttnDesc&>(a.descs[in.desc]), sm.stages, STAGE_BYTES, sm.full,
                             sm.empty, sm.xb, sm.stg, cc);
        // 【注】每个注意力 item 的 release fence 完成（att_rel 追上 att_cnt）后再发下一批加载，否则 fence 要等它们。
        // the next loads once the item's release fence is done (att_rel): it would wait behind them
        while (att_rel < att_cnt[0]) __nanosleep(ATT_REL_POLL_NS);
      }
    }
  // 【注】---- MMA 发射者（warp 5）----
  } else if (warp == W_MMA) {
    MK_ROLE_RANGE;
    // 【注】循环终点每次从共享内存重读，少占一个寄存器。
    (void)i1;  // (the loop's end re-read from shared memory: one register fewer held across this REG_LO region)
    constexpr uint32_t PARK_POLL_NS = 32;  // the backoff between two polls of the next stage to park
    for (uint32_t ii = i0; ii < *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1]); ii++) {
      const Instr in = a.instrs[ii];
      // 【注】注意力的 MMA 由 attention.cuh 的 attn_mma 发射；TMEM 基址不透明化，避免编译器把 16 个 query 列地址提到循环外占 16 个寄存器。
      if (in.op == OP_ATTN) {
        // (the TMEM base opaque here: its 16 query-column addresses would be hoisted out of the instruction loop, 16
        // registers of this REG_LO role for the whole kernel)
        uint32_t tm = sm.tmem;
        asm volatile("" : "+r"(tm));
        attn_mma<NSTAGE>(in, reinterpret_cast<const AttnDesc&>(a.descs[in.desc]), sm.stages, STAGE_BYTES, sm.full, sm.empty,
                         sm.xb, cc, tm);
        continue;
      }
      if (in.op != OP_GEMV) continue;
      const OpDesc d = a.descs[in.desc];
      // 【注】TMEM 停放（FP8 / NVFP4）：B 还没准备好时，MMA 没法发，但环会被填满、producer 停下。于是把已经落地的 stage（A，以及 NVFP4 的权重缩放）
      // 【注】用 tcgen05.cp 拷进 TMEM，并释放其环槽，producer 就能继续流后面的权重；这些 stage 的 MMA 之后从 TMEM 读 A。
      // 【注】AUX_PERM 的指令不论 B 是否就绪都要停放其停放块（P 个 stage）。
      // TMEM parking (FP8, NVFP4; Instr::aux bits 8..15: the park slots, schedule.py mark_park): while B is not ready,
      // the landed stages (A, an NVFP4 stage's weight scales) are copied into TMEM and their ring slots released, so
      // the producer streams on; their MMAs read TMEM. AUX_PERM: its parked block (perm_pl's P stages), B ready or not
      const bool nv = d.kind == KIND_NVFP4;
      const uint32_t pmax = park_max(in, d);
      const bool is_perm = perm_pl(in, d).P != 0;  // (then P = pmax)
      const uint32_t t_park = sm.tmem + (nv ? T_PARK_NV : T_PARK_F8), pcols = nv ? PARK_NV_COLS : PARK_F8_COLS;
      // 【注】np：已停放的 stage 数。AUX_PERM 时由 mma_gemv2 在第一条 MMA 前等 B；否则在这里等。
      uint32_t np = 0;
      // an AUX_PERM instruction parks its block here, its B wait is mma_gemv2's
      const bool mma_waits_b = is_perm;
      if (pmax) {
        // 【注】循环条件：AUX_PERM 还没停够，或（非 PERM）B 还没就绪（xfull 非阻塞测试）。
        while ((is_perm && np < pmax) || (!mma_waits_b && !mbar_test(&sm.xfull[xg.slot], xg.phase))) {
          // 【注】q：下一个要停放的环位置。条件：未达上限、producer 已发出它（prod_n > q）、且它的数据已到达（full 测试通过）。
          const uint32_t q = cc.n + np;  // the next stage to park (issued: its slot's previous use is consumed)
          if (np < pmax && prod_n > q && mbar_test(&sm.full[q % NSTAGE], (q / NSTAGE) & 1)) {
            tc_fence_after();
            if (elect_one()) {
              // 【注】用 A 描述符（128B swizzle）指向该环槽，tcgen05.cp 128x256b 一次拷 128 行 × 32 字节 → 8 列；4 次覆盖 128 字节 → 32 列。
              const uint32_t a_lo = ((smem_u32(sm.stages) >> 4) & 0x3FFF) + (q % NSTAGE) * (STAGE_BYTES >> 4);
              const uint32_t a_hi = (1024 >> 4) | (1u << 14) | (2u << 29), tp = t_park + np * pcols;
#pragma unroll
              for (uint32_t j = 0; j < 4; j++) tc_cp_128x256b(tp + 8 * j, ((uint64_t)a_hi << 32) | (a_lo + 2 * j));
              // 【注】NVFP4：再把 4 个 512 字节的权重缩放原子拷到 A 之后的 16 列（第 9 槽有回退偏移）。
              if (nv) {
                const uint8_t* at = sm.stages + (q % NSTAGE) * STAGE_BYTES + A_BYTES;
#pragma unroll
                for (uint32_t j = 0; j < 4; j++)
                  tc_cp_32x128b_x4(tp + 32 - (np == PARK_NV9 ? PARK9_SF_BACK : 0u) + 4 * j, sf_desc(at + 512 * j));
              }
              // 【注】commit 到 empty：拷贝完成后释放这个环槽给 producer。
              tc_commit(&sm.empty[q % NSTAGE]);
            }
            __syncwarp();
            np++;
          } else {
            __nanosleep(PARK_POLL_NS);
          }
        }
      // 【注】不停放：直接阻塞等 B 就绪。
      } else {
        mbar_wait(&sm.xfull[xg.slot], xg.phase);
      }
      tc_fence_after();
      // 【注】本指令使用的 B 槽（xg.slot）及其 NVFP4 缩放。
      const uint8_t* xb = sm.xb + xg.slot * B_SLOT_BYTES;
      const uint8_t* sfb = sm.sfb + xg.slot * B_SLOT_BYTES;
      const uint32_t pk0 = is_perm ? perm_pl(in, d).L : 0u;  // the parked block's first stage
      uint64_t* bbar = mma_waits_b ? &sm.xfull[xg.slot] : nullptr;
      // 【注】按格式调用模板化的 mma_gemv2 发射整条指令；BF16 不停放。
      if (d.kind == KIND_NVFP4) mma_gemv2<KIND_NVFP4>(in, d, sm, xb, sfb, cc, seg, np, t_park, pk0, bbar, xg.phase);
      else if (d.kind == KIND_FP8) mma_gemv2<KIND_FP8>(in, d, sm, xb, sfb, cc, seg, np, t_park, pk0, bbar, xg.phase);
      else mma_gemv2<KIND_BF16>(in, d, sm, xb, sfb, cc, seg);
      // 【注】commit 到 xempty：本指令所有 MMA 完成后，B 缓冲可以被 prologue 重新写。
      if (elect_one()) tc_commit(&sm.xempty[xg.slot]);  // B buffer free once this instruction's MMAs complete
      __syncwarp();
      xg.next(2);
    }
    // 【注】有 draft 时，把 verify 结束时的环/段位置写进交接区。
    if (a_param.draft && lane == 0) handoff_put(dho.cc, cc), handoff_put(dho.seg, seg);
  }
  // 【注】---- warp 6 lane 1（共享 B）：把 aux 层 finisher 写好的 draft 行发布到 draft 的计数器 ----
  // 【注】按指令顺序，每遇到一条 AUX_DRAFT_ROWS 指令，就等共享内存中的计数达到 n（epilogue 的 st.release.cta），然后对全局计数器 red.release +1。
  // 【注】这样 gpu 范围的 release（会等本 SM 的 TMA 加载）由这个空闲 lane 承担，不拖慢 epilogue。
  else if (warp == W_MMA + 1 && lane == 1) {  // (shared B) the aux finishers' rows released to the draft's counter
    MK_ROLE_RANGE;
    constexpr uint32_t DRAFT_ROWS_POLL_NS = 256;  // the backoff between two polls of the finishers' rows
    uint32_t n = 0;
    const uint32_t ca = smem_u32(shared_b_sm(sm)) + SHARED_B_DRAFT_ROWS_OFF;
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      if (in.op != OP_GEMV || !(in.aux & AUX_DRAFT_ROWS)) continue;
      n++;
      uint32_t c;
      do {
        asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(c) : "r"(ca) : "memory");
        if (c < n) __nanosleep(DRAFT_ROWS_POLL_NS);
      } while (c < n);
      const SharedBExt* const e = reinterpret_cast<const SharedBExt*>(a.descs[in.desc].shared_b_ext);
      red_release_add(a.counters + e->aux_ctr, 1);
    }
  }
  // 【注】---- warp 7 lane 0：按指令顺序代发 GEMV prologue 的 release 计数（见 pro_cnt）----
  else if (warp == W_MMA + 2 && lane == 0) {  // a GEMV prologue's releasing count, in instruction order (see pro_cnt)
    MK_ROLE_RANGE;
    constexpr uint32_t PRO_CNT_POLL_NS = 64;  // the backoff between two polls of the prologues' count
    // 【注】为什么要代发：prologue 完成后需要对全局计数器做 gpu 范围的 release，而 release 会等本 SM 所有在途 TMA 加载，
    // 【注】若由 prologue 线程自己做会拖住它们开始下一条指令。所以 prologue 只在共享内存里 pro_cnt +1（cta 范围），由这个空闲 lane 按顺序代为 release。
    uint32_t n = 0;
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      if (in.op != OP_GEMV || in.done == NO_CTR || (in.done & DONE_RELAXED)) continue;
      n++;
      uint32_t c;
      // 【注】等 prologue 完成第 n 个（需要释放的）GEMV（acquire.cta 读 pro_cnt），然后 red.release 全局计数器 +1。
      do {
        asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(c) : "r"(smem_u32(&pro_cnt)) : "memory");
        if (c < n) __nanosleep(PRO_CNT_POLL_NS);
      } while (c < n);
      red_release_add(a.counters + in.done, 1);
    }
  }
  // 【注】draft 阶段的判断用 a_param（常量参数）而不是共享副本：共享副本的地址会一直活过 verify 循环，在分支处溢出。
  // (the draft's phase checked on the parameter: the shared copy's address would be live through the step's loops,
  // spilled at their split)
  // 【注】warpgroup 1 在 draft 阶段：warp 6、7 空闲；本 warpgroup 保持 REG_LO（不做 setmaxnreg.inc，前面说过会挂死）。
  if (a_param.draft) {  // the draft's phase (warps 6, 7 idle in it; the warpgroup keeps its registers)
    // 【注】重新读 %tid.x：warp 号不会被保留到这里（省寄存器）。
    uint32_t tid;  // (re-read here: the warp index is not carried through the step's loops at their split)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    // 【注】producer（warp 4）：负责 draft 的初始化（两次 draft_sync 之间执行 draft_setup），然后接着 verify 的环位置，用 dk::ProdRole 执行 draft 的每条指令。
    if (tid / 32 == W_PROD) {
      draft_sync();
      draft_setup(a, smem_raw, tid % 32, &dho.host_epoch, &dho.epoch, &epi_count);
      draft_sync();
      const DraftCtx dc = draft_ctx(smem_raw, bars, tmem_slot, &epi_count);
      MK_DRAFT_RANGE;
      const int d_lane = threadIdx.x & 31;
      dk::RingPos dcc = handoff_get(dho.cc);
      dk::ProdRole role;
      for (uint32_t ii = d1; ii < d_end; ii++) {
        const dk::Instr in = dc.a->instrs[ii];  // (in registers, as the draft's roles take it: not reloaded per use)
        role.instr(in, ii, d1, *dc.a, dc.sm, dcc, d_lane);
      }
    // 【注】MMA（warp 5）：参与两次 barrier（等 setup 完成），然后接续环位置和累加器段位置，用 dk::MmaRole 执行 draft 指令。
    } else if (tid / 32 == W_MMA) {
      draft_sync();
      draft_sync();
      const DraftCtx dc = draft_ctx(smem_raw, bars, tmem_slot, &epi_count);
      MK_DRAFT_RANGE;
      const int d_lane = threadIdx.x & 31;
      dk::RingPos dcc = handoff_get(dho.cc), dseg = handoff_get(dho.seg);
      dk::MmaRole role;
      for (uint32_t ii = d1; ii < d_end; ii++) {
        const dk::Instr in = dc.a->instrs[ii];
        role.instr(in, ii, d1, *dc.a, dc.sm, dcc, dseg, d_lane);
      }
    }
  }
  // 【注】---- warpgroup 0：epilogue（warp 0..3）----
  // 【注】setmaxnreg.dec 到 REG_EPI=120（launch 时是 128）。
  } else if (warp < W_PROD) {  // warpgroup 0: the epilogue
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_EPI));
    const int ept = threadIdx.x - W_EPI0 * 32;
    MK_ROLE_RANGE;
    // 【注】本指令的 done/op/aux 存在共享内存里（aux 计数的 16 字节中，计数之后），epilogue 结束后再读回来做计数。
    // 【注】若放在寄存器里，会跨越整个 epilogue 一直占用，而共享 B 路径寄存器很紧，会溢出。
    // the instruction's done, op and aux words kept in shared memory for the count after the epilogue (in registers
    // they would be held across the epilogue, whose shared-B paths need the registers, and spill)
    constexpr uint32_t EPI_WORDS_OFF = 8;  // (their place in the aux count's 16 bytes, past the count)
    const uint32_t cst = smem_u32(shared_b_sm(sm)) + SHARED_B_DRAFT_ROWS_OFF + EPI_WORDS_OFF;
    // 【注】按指令顺序遍历本 CTA 的 verify 指令；只有 GEMV 需要 epilogue（注意力等由 prologue warp 处理），但所有指令都要推进 epi_count。
    for (uint32_t ii = i0; ii < *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1]); ii++) {
      const Instr in = a.instrs[ii];
      if (ept == 0) {
        sts_u32(cst, (uint32_t)in.done | ((uint32_t)in.op << 16));
        sts_u32(cst + 4, in.aux);
      }
      if (in.op == OP_GEMV) {
        const OpDesc d = a.descs[in.desc];
        // 【注】MK_ROWS：从共享内存读 T。
        MK_ROWS;
        epilogue_gemv(in, d, sm, seg, warp, lane, epoch, T, ii);
      }
      // 【注】4 个 epilogue warp 同步：本指令的所有写入都已发出。
      named_sync(BAR_EPI, 128);
      if (ept == 0) {
        uint32_t w0, w1;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w0) : "r"(cst) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w1) : "r"(cst + 4) : "memory");
        const uint32_t i_done = w0 & 0xffffu, i_op = w0 >> 16, i_aux = w1;
        // 【注】完成计数：validated op（DONE_RELAXED）或 AUX_EPI_RELAXED 时，计数只是提示，用 relaxed 加；
        // 【注】否则用 red.release（前面的 bar.sync 让 4 个 warp 的写都排在它之前），并加 __threadfence_block（OP_SS_A 要读 logits）。
        // (a validated op: the count is a hint; AUX_EPI_RELAXED: nothing of the epilogue's to release)
        if (i_done != NO_CTR && ((i_done & DONE_RELAXED) || (i_op == OP_GEMV && (i_aux & AUX_EPI_RELAXED)))) {
          red_relaxed_add(a.counters + (i_done & ~DONE_RELAXED), 1);
        } else {
          if (i_done != NO_CTR) red_release_add(a.counters + i_done, 1);  // releases the warps' adds (bar.sync before)
          __threadfence_block();  // the epilogue warps' stores before the count (OP_SS_A reads the logits)
        }
        // 【注】epi_count：已完成 epilogue 的指令数，producer 的 gate 轮询它。
        epi_count = ii - i0 + 1;
      }
    }
    // 【注】draft 阶段的 epilogue：等 prologue warp 先 setmaxnreg.dec 还回寄存器后，这里 setmaxnreg.inc 到 DREG_EPI（.inc 会阻塞直到池中寄存器够用）。
    if (a_param.draft) {  // the draft's phase: the finishers' registers, once the prologue warps have released theirs
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(DREG_EPI));
      draft_sync();
      draft_sync();
      const DraftCtx dc = draft_ctx(smem_raw, bars, tmem_slot, &epi_count);
      MK_DRAFT_RANGE;
      const int d_lane = threadIdx.x & 31;
      const int d_ept = threadIdx.x - W_EPI0 * 32;
      // 【注】接续累加器段位置；dk::EpiRole 执行 draft 的 epilogue；dk::BaseRole 提前处理"两条指令之后"的那条指令的卷积 tap
      // 【注】（推测：draft 中两阶段 GEMV 的卷积部分，其 TMEM 区域早已无人读，可以提前做，不在 kernel 投影的尾部关键路径上）。
      dk::RingPos dseg = handoff_get(dho.seg);
      dk::EpiRole role;
      // the conv taps of the two-phase GEMV two instructions on (its TMEM region's previous reader long done) while
      // this instruction's accumulator is due: off the kernel projection's tail, which the conv phase waits for
      dk::BaseRole base;
      role.begin(*dc.a, dc.sm, d_ept, d_epoch);  // (the step's tokens: waited for by the setup)
      for (uint32_t ii = d1; ii < d_end; ii++) {
        // 【注】第一次迭代先为 d1+1 那条指令做 base.instr；之后每次为 ii+2 做，保持提前两条。
        if (ii == d1 && d1 + 1 < d_end) {
          const dk::Instr nx = dc.a->instrs[d1 + 1];
          base.instr(nx, *dc.a, dc.sm, d_lane);
        }
        if (ii + 2 < d_end) {
          const dk::Instr nx = dc.a->instrs[ii + 2];
          base.instr(nx, *dc.a, dc.sm, d_lane);
        }
        const dk::Instr in = dc.a->instrs[ii];
        role.instr(in, ii, d1, *dc.a, dc.sm, dseg, d_ept, d_epoch);
      }
    }
  // 【注】---- warpgroup 2-3：prologue（warp 8..15）----
  // 【注】setmaxnreg.inc 到 REG_HI=168，拿走其它 warpgroup 让出的寄存器。pt = prologue 线程号 0..255。
  } else {  // warpgroups 2-3: the prologue warps, the registers of the others
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_HI));
    const int pt = threadIdx.x - W_PRO0 * 32;
    MK_ROLE_RANGE;
    // 【注】stg_phase / stg2_phase：暂存区两个 mbarrier 的当前相位；pph：AUX_SPLIT 时两个 B 槽 pfull/pfree 的相位位。
    uint32_t stg_phase = 0, stg2_phase = 0;
    uint32_t pph = 0;  // AUX_SPLIT: bit s, the parity of B slot s's current pfull / pfree phase
    uint32_t pro_n = 0;  // (pt 0) GEMV prologues whose releasing count warp 7 issues
    // 【注】release(in)：prologue warp 执行的 op（注意力、GDN、采样器等）完成时的计数。英文注释：这类 op 的计数器对同一条指令计两次（这里一次，epilogue 一次）。
    // 【注】先 BAR_PRO 同步所有 prologue 线程，再由 pt 0 做 relaxed 或 release 的原子加。
    // a prologue-warp op's completion: its counter counts the instruction twice (here and in the epilogue warps)
    auto release = [&](const Instr& in) {
      named_sync(BAR_PRO, NPRO);
      if (pt == 0 && in.done != NO_CTR) {  // (DONE_RELAXED: no instruction waits on the counter, schedule.py)
        if (in.done & DONE_RELAXED) red_relaxed_add(a.counters + (in.done & ~DONE_RELAXED), 1);
        else red_release_add(a.counters + in.done, 1);
      }
    };
    // 【注】dep_target：依赖计数器要达到的目标值 (epoch+1)·ctr_count[dep]；无依赖返回 0。
    // 【注】英文注释记录了一个 ptxas 的 bug（13.0-13.4，sm_103a）：对"与 nullptr 比较选出来的指针"做判断时，可能在另一侧的置零还没落地就读了寄存器，
    // 【注】所以等待逻辑只按 dep/aux 字段分支，不按指针是否为空分支。
    // the waits branch on the instruction's dep / aux, never on a pointer selected against nullptr: ptxas (13.0-13.4,
    // sm_103a) can test such a select's register before the CS2R zero of its untaken side has landed (the dry combine
    // copies would read it as non-null and wait on address 0)
    auto dep_target = [&](const Instr& in) -> uint32_t {
      return in.dep != NO_CTR ? (epoch + 1) * a.ctr_count[in.dep] : 0u;
    };
    // 【注】prologue 的指令循环：按 op 类型分派。
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      // 【注】OP_ATTN：全注意力的一个 split（attention.cuh 的 attn_split），读 qkv 投影的累加器（src op 的本 epoch 副本）。
      // 【注】zero_target：aux 非 0 时表示还要等某个清零计数器（新分配 KV 块的清零完成）。
      if (in.op == OP_ATTN) {
        const AttnDesc& g = reinterpret_cast<const AttnDesc&>(a.descs[in.desc]);
        const OpDesc& sd = a.descs[g.src];
        const uint32_t zero_target = in.aux ? (epoch + 1) * a.ctr_count[in.aux - 1] : 0u;  // aux: zeroing counter + 1
        // 【注】注意力期间 B 缓冲不存放操作数（qkv 投影的 MMA 已完成，o_proj 的 prologue 还没开始），所以注意力可以借用 B 缓冲和其后的暂存区放 query 行等。
        // 【注】static_assert 检查空间和 1024 字节对齐（SW128）。
        // (the B buffers hold no operand during the item: the qkv projection's MMAs are done, o_proj's prologue comes
        // later; the staging buffer follows them, sm.stg = sm.xb + 2 * B_SLOT_BYTES: the query rows' slots and the
        // extension stages below the rope rows)
        static_assert(ATT_ROWS * ATT_QSLOT <= 2 * B_SLOT_BYTES + ATT_RT_OFF && ATT_XS * ATT_SLOT <= 2 * B_SLOT_BYTES + ATT_RT_OFF &&
                      (NSTAGE * STAGE_BYTES) % 1024 == 0 && (2 * B_SLOT_BYTES) % 1024 == 0,
                      "the query rows' slots, the extension stages (SW128-aligned)");
        static_assert(ATT_XM_OFF + ATT_XM_FLOATS * 4 <= STG_BYTES && ATT_MAX_SPLITS * ATT_PO_BLOCK <= STG_BYTES,
                      "attention scratch");
        attn_split<NSTAGE, NPRO>(in, g, reinterpret_cast<const float*>(acc_copy(sd, epoch)), sd.alpha, a.counters,
                                 dep_target(in), zero_target, sm.stages, STAGE_BYTES, sm.full, sm.empty, sm.stg, sm.xb, pt, cc,
                                 sm.tmem);
        release(in);
        // 【注】att_rel = att_cnt[3]：告诉 producer 本 item 的 release 已完成，可以发下一批加载（producer 的 gate）。
        if (pt == 0) att_rel = att_cnt[3];  // (the producer's gate)
        continue;
      }
      // 【注】OP_ATTN_COMBINE：合并各 split 的注意力部分结果（attention.cuh）。
      if (in.op == OP_ATTN_COMBINE) {
        const AttnDesc& g = reinterpret_cast<const AttnDesc&>(a.descs[in.desc]);
        const OpDesc& sd = a.descs[g.src];
        MK_ROWS;
        attn_combine<NPRO>(in, g, reinterpret_cast<const float*>(acc_copy(sd, epoch)), sd.alpha, a.counters, dep_target(in),
                           sm.stg, sm.xb, pt, (int)T);
        release(in);
        continue;
      }
      // 【注】OP_ZERO：把新分配的 KV 块清零（对应 vLLM 的 KVBlockZeroer）。工作按 (块, 段) 均分给该 op 的各条指令。
      // 【注】段：d.w 是各段基址，d.in0 是每段的块跨度（4 字节单位），d.res_in 是每段要清零的大小（4 字节单位）；块号来自 record 的 SR_ZERO_IDS。
      if (in.op == OP_ZERO) {  // newly allocated KV blocks (vLLM's KVBlockZeroer): this SM's share of (block, segment)
        const OpDesc d = a.descs[in.desc];
        const int32_t* rec = reinterpret_cast<const int32_t*>(d.rec);
        const uint32_t nz = (uint32_t)rec_i32(rec, SR_NZERO), nseg = d.n_out;
        const uint64_t* seg_addr = reinterpret_cast<const uint64_t*>(d.w);
        const int64_t* seg_stride = reinterpret_cast<const int64_t*>(d.in0);  // 4-byte units
        const int64_t* seg_page = reinterpret_cast<const int64_t*>(d.res_in);
        for (uint32_t j = in.tile; j < nz * nseg; j += d.n_inst) {
          const uint32_t b = (uint32_t)rec_i32(rec, SR_ZERO_IDS + j / nseg), sg = j % nseg;
          uint4* p = reinterpret_cast<uint4*>(seg_addr[sg] + (uint64_t)b * seg_stride[sg] * 4);
          const uint32_t n16 = (uint32_t)(seg_page[sg] / 4);
          for (uint32_t i = pt; i < n16; i += NPRO) p[i] = make_uint4(0, 0, 0, 0);
        }
        release(in);
        continue;
      }
      // 【注】OP_EMBED：从嵌入表拷 T 个 token 的行（bf16，K 个值）到 in0 [NT][K]；token id 来自 record（rec_token）。每线程每次 16 字节。
      if (in.op == OP_EMBED) {  // the input tokens' rows of the embedding table (w, K values) into in0 [NT][K] (bf16)
        const OpDesc d = a.descs[in.desc];
        MK_ROWS;
#pragma unroll 1
        for (uint32_t t = 0; t < T; t++) {
          const int32_t tok = rec_token(reinterpret_cast<const int32_t*>(d.rec), t);
          const uint4* row = reinterpret_cast<const uint4*>(d.w + (size_t)tok * d.K * 2);
          uint4* out = reinterpret_cast<uint4*>(d.in0 + (size_t)t * d.K * 2);
          for (uint32_t i = pt; i < d.K / 8; i += NPRO) out[i] = __ldg(row + i);
        }
        release(in);
        continue;
      }
      // 【注】OP_GDNT_PRE：split 模式下 GDN 核心的 replay 部分作为独立指令（gdn_t.cuh），没有输出、不计数。
      if (in.op == OP_GDNT_PRE) {  // gdn_t.cuh: the split mode's replay (no outputs, no counter)
        gdn_t_replay_any(in.tile, reinterpret_cast<const GdnTDesc&>(a.descs[in.desc]), sm.stg, sm.stg_full, stg_phase, pt,
                         BAR_PRO);
        continue;
      }
      // 【注】OP_GDNT：T 个 token 的 Gated DeltaNet 核心（gdn_t.cuh 的 gdn_t_core_any），之后 release，再写状态、record 和边界。
      // 【注】CORE_IDLE_PT0 = 64：核心输出阶段从 pt 64 起（warp 2-7）是空闲线程，可以顺带做别的事。
      if (in.op == OP_GDNT) {  // gdn_t.cuh: the T-token core; the release; the state, record and boundary stores
        const GdnTDesc& g = reinterpret_cast<const GdnTDesc&>(a.descs[in.desc]);
        constexpr int CORE_IDLE_PT0 = 64;  // the first of the core's threads idle in its output phase (warps 2-7)
        // 【注】acc_dep：输入来自累加器（GT_IN_ACC）或 b/a 来自 op（GT_BA_OP，第一层），需要等依赖计数器。
        // GT_IN_ACC / GT_BA_OP (the first layer): the dependency's counter, then the out_proj's gate copy (in.r0)
        const bool acc_dep = g.in_mode == GT_IN_ACC || g.ba_mode == GT_BA_OP;
        // 【注】done_index：去掉 DONE_RELAXED 位的计数器号；gdn_t_finish 第一步要等它（mark_dead 在第 1 层起的核心上设置了 relaxed）。
        // the op's own counter (gdn_t_finish's first-step wait): the index without DONE_RELAXED, which mark_dead sets
        // on the cores of layers 1.. (no instruction's dependency; the reads the wait orders, the window loads of every
        // item, are consumed before the item's count, so a relaxed count serves it)
        const uint32_t done_index = in.done & ~DONE_RELAXED;
        // 【注】GtDep 打包等待参数：依赖计数器和目标、in.r0（out_proj 的 gate 副本）、stg2_full、自己的完成计数器及其目标。
        const GtDep dep{acc_dep && in.dep != NO_CTR ? a.counters + in.dep : nullptr, dep_target(in), in.r0,
                        sm.stg2_full, in.done != NO_CTR ? a.counters + done_index : nullptr,
                        in.done != NO_CTR ? (epoch + 1) * a.ctr_count[done_index] : 0u, nullptr};
        GtCarry cy;
        gdn_t_core_any(in.tile, g, sm.stg, sm.stg_full, stg_phase, epoch, pt, BAR_PRO, BAR_GDNT, dep, cy);
        // 【注】Q_LL：in_proj_qkv 的带 tag 字是不经计数器直接读的；这里由第一个空闲线程 acquire 一次它的计数器（此时早已完成），
        // 【注】让本 op 的 release 能把 in_proj_qkv prologue 的写（残差切片）也排在之后所有读者之前。放在空闲线程上做，避免 release 后再多两次 L2 往返。
        // Q_LL: in_proj_qkv's words are read without its counter, acquired here (complete by now) so that this release
        // orders its prologue's writes (the residual slices) before every later reader; by the first idle thread in the
        // output phase, before the release's barrier (thread 0 after it: two L2 round trips before out_proj's B)
        if (!acc_dep && in.dep != NO_CTR && pt == CORE_IDLE_PT0)
          wait_counter(a.counters + in.dep, (epoch + 1) * a.ctr_count[in.dep]);
        // 【注】AUX_ZNEXT：空闲 warp 2-7 为下一条指令（out_proj）清零下一 parity 的累加器；AUX_FAPRE 时还把 out_proj 的描述符拷进 pdesc_sh。
        if ((in.aux & AUX_ZNEXT) && pt >= CORE_IDLE_PT0) {  // (AUX_ZNEXT) out_proj's zero_next_acc by warps 2-7
          const Instr nx = a.instrs[ii + 1];
          if ((in.aux & AUX_FAPRE) && pt < CORE_IDLE_PT0 + (int)(sizeof(OpDesc) / 16))
            reinterpret_cast<uint4*>(&pdesc_sh)[pt - CORE_IDLE_PT0] =
                reinterpret_cast<const uint4*>(a.descs + nx.desc)[pt - CORE_IDLE_PT0];
          zero_next_acc<NPRO - CORE_IDLE_PT0>(nx, a.descs[nx.desc], pt - CORE_IDLE_PT0, epoch);
        }
        // 【注】release 之后再执行 gdn_t_finish（写回状态等），让下游尽早开始。
        release(in);
        gdn_t_finish(in.tile, g, sm.stg, pt, BAR_PRO, dep, cy);
        continue;
      }
      // 【注】OP_PREV：把上一次 launch 的输出写进 host 环、完成其 post_update 的剩余部分（spec_sample.cuh prev_outputs）；record 的 BK_PREV 非 0 才做。
      if (in.op == OP_PREV) {  // the previous launched step's outputs and the rest of its post_update (spec_sample.cuh)
        const PrevDesc& pd = reinterpret_cast<const PrevDesc&>(a.descs[in.desc]);
        if (rec_i32(reinterpret_cast<const int32_t*>(pd.rec), SR_BK + BK_PREV)) prev_outputs(pd, pt, NPRO, BAR_PRO);
        release(in);
        continue;
      }
      // 【注】OP_BOOK：把本步输入写进 vLLM V2 runner 的缓冲（step.cuh book_inputs），在嵌入（本 SM 的下一条指令）读输入 id 之前完成；
      // 【注】__threadfence 让其它 SM 上之后的读者（以及 draft）看得到。
      if (in.op == OP_BOOK) {  // before the embedding (this SM's next instruction) reads the input ids
        const BookDesc& bd = reinterpret_cast<const BookDesc&>(a.descs[in.desc]);
        if (rec_i32(reinterpret_cast<const int32_t*>(bd.rec), SR_BK + BK_ON)) {
          MK_ROWS;
          book_inputs(bd, T, pt, NPRO, BAR_PRO);
          __threadfence();  // (the inputs for the launch's later readers on other SMs, and the draft's after it)
        }
        release(in);
        continue;
      }
      // 【注】投机采样器的各阶段（在 LM head 之后），放在分派的最后，以免改变其它 op 代码的位置。
      // 【注】SS_TOP_P 字为 0 时表示走 vLLM 自己的采样器，这里不做（ss_enabled=false）。
      // (the spec sampler's phases last: the other ops' code keeps its place)
      if (in.op >= OP_SS_A && in.op <= OP_SS_C) {  // the spec sampler's phases after the LM head
        const SsDesc& sd = reinterpret_cast<const SsDesc&>(a.descs[in.desc]);
        const bool ss_enabled =
            rec_i32(reinterpret_cast<const int32_t*>(sd.rec), SR_SS + SS_TOP_P) != 0;  // (0: vLLM's)
        // 【注】在 OP_SS_A 时，先把本 SM 后续的各采样阶段在暂存区里"空跑"一遍（LM head 正在流权重，空闲时间预热指令缓存），否则每步只跑一次的冷代码会在尾部现取。
        // 【注】空跑和实跑共用一个调用点；实跑的暂存用 B 缓冲（本 SM 最后一个 GEMV 即 LM head 完成后空闲）。
        // at OP_SS_A, the SM's phases first as dry runs in the staging buffer while the LM head streams (their code
        // runs once per step, else fetched cold on the step's tail); one call site for the dry and the real runs (the
        // real ones' scratch: the B buffers, free once the SM's last GEMV, the LM head, has completed)
        // 【注】nss：本 SM 从当前指令开始连续的采样阶段指令的末尾。
        uint32_t nss = ii;
        while (ss_enabled && in.op == OP_SS_A && nss < i1 && a.instrs[nss].op >= OP_SS_A && a.instrs[nss].op <= OP_SS_C)
          nss++;
#pragma unroll 1
        // 【注】k 从 ii 到 nss：k < nss 时是空跑（用第 k 条指令的参数），k == nss 时是实跑（用当前指令 in）。
        // 【注】dmask：全 1 表示空跑，0 表示实跑；用掩码而非条件选择，规避前述 ptxas 谓词选择的问题。
        for (uint32_t k = min(ii, nss); k <= nss; k++) {
          const uint32_t dmask = lp_lt((int)k, (int)nss);  // (masks, not selects: ptxas' predicated select hazard)
          const bool is_dry = dmask != 0u;
          const Instr x = a.instrs[ii + ((k - ii) & dmask)];  // (the real run: in)
          const uint32_t xop = x.op, item = x.r0;
          // 【注】实跑才等依赖：pt 0 等计数器，然后 barrier 通知其它线程。
          if (!is_dry && in.dep != NO_CTR) {
            if (pt == 0) wait_counter(a.counters + in.dep, dep_target(in));
            named_sync(BAR_PRO, NPRO);
          }
          if (!ss_enabled) continue;
          MK_ROWS;
          // 【注】暂存地址：空跑用 sm.stg（xb + 2·B_SLOT_BYTES），实跑用 sm.xb（B 缓冲）。
          // (first: the draft rows' stats, their inputs the launch's; the scratch of a dry run: sm.stg)
          ss_phase(sd, T, sm.xb + ((uint32_t)(2 * B_SLOT_BYTES) & dmask), pt, xop - OP_SS_A, item,
                   xop == OP_SS_A && k == min(ii, nss), is_dry);
        }
        release(in);
        continue;
      }
      // 【注】---- prologue 的 OP_GEMV 路径 ----
      // OP_GEMV
      // 【注】AUX_TWIN：B 已由上一条指令的 prologue 写好，这里只推进 B 槽位置和环位置，直接跳过。
      if (in.aux & AUX_TWIN) {  // staged by the previous instruction's prologue (AUX_TWIN)
        xg.next(2);
        cc.advance(in.r1 - in.r0, NSTAGE);
        continue;
      }
      // 【注】AUX_FASTACT：跳到函数末尾的快速路径 fast_act（out-of-line，减少主路径代码）。
      if (__builtin_expect((in.aux & AUX_FASTACT) != 0, 0)) goto fast_act;
      // 【注】通用路径：描述符先拷进共享内存 pdesc_sh（16 个线程各拷 16 字节），字段在用到时才读，避免整个描述符占用寄存器。
      {  // (the generic path in a block of its own, so that fast_act's path can follow it out of line)
      // the op's descriptor from a shared-memory copy (its fields read where used: a register copy would keep them live
      // across the whole prologue, at the region's register limit)
      if (pt < (int)(sizeof(OpDesc) / 16))
        reinterpret_cast<uint4*>(&pdesc_sh)[pt] = reinterpret_cast<const uint4*>(a.descs + in.desc)[pt];
      named_sync(BAR_PRO, NPRO);
      const OpDesc& d = pdesc_sh;
      MK_ROWS;
      // 【注】等这个 B 槽的上一次使用结束（xempty：MMA 读完）。
      if (xg.n >= 2) mbar_wait(&sm.xempty[xg.slot], xg.phase ^ 1);
      // 【注】AUX_SPLIT：本 CTA 负责 token 行 [t0, t1)（rank 0 负责前一半），另一半由对方 CTA 写进本 B 槽。
      // 【注】本槽上一次使用已结束后，pt 0 在 pfull 上登记"对方会写来多少字节"，并 arrive 对方的 pfree，告诉对方可以写了
      // 【注】（relaxed 即可：xempty 完成时 MMA 读已结束，没有需要 release 的东西）。
      // AUX_SPLIT: this CTA's token rows [t0, t1) (the first half: rank 0), the other CTA's into this B slot. Its
      // slot's previous use complete, the bytes the other CTA brings are expected on pfull and the other CTA is told it
      // may write them (relaxed: the MMAs' reads are complete when xempty completes, nothing to release)
      const bool is_split = (in.aux & AUX_SPLIT) != 0;
      const uint32_t rk = is_split ? cluster_rank() : 0u;
      const uint32_t t0 = is_split && rk ? (T + 1) / 2 : 0u, t1 = is_split && !rk ? (T + 1) / 2 : T;
      if (is_split && pt == 0) {  // (bytes per chunk and row: pro_norm_rows' NVFP4 copy, FP8's codes)
        const ChunkRange cr = chunk_range(in, d);
        // 【注】每 chunk 每行跨 CTA 写的字节数：NVFP4 = 128 字节 codes + 32 字节缩放 = 160；FP8 = 128。
        constexpr uint32_t PEER_ROW_BYTES_NV = 160u;  // an NVFP4 chunk's bytes per token row (codes, scales)
        constexpr uint32_t PEER_ROW_BYTES_F8 = 128u;  // an FP8 chunk's bytes per token row
        const uint32_t row_b = d.kind == KIND_NVFP4 ? PEER_ROW_BYTES_NV : PEER_ROW_BYTES_F8;
        mbar_expect_tx(&sm.pfull[xg.slot], (T - (t1 - t0)) * cr.nck * row_b);
        // 【注】peer_addr：把本 CTA 共享内存地址映射到 cluster 中对方 CTA 的同一地址（mapa），然后远程 arrive。
        mbar_arrive_peer(peer_addr(smem_u32(&sm.pfree[xg.slot]), rk ^ 1));
      }
      // 【注】清零下一 parity 的累加器切片（AUX_ZNEXT 时已由 GDN 核心的空闲 warp 做了）。
      if (!(in.aux & AUX_ZNEXT)) zero_next_acc(in, d, pt, epoch);  // (AUX_ZNEXT: zeroed by the core's idle warps)
      // 【注】在依赖满足之前就能加载的东西：norm 权重、in_proj_ba 的行（BA）、生产者输出的位置。这些与等待重叠。
      // what can be loaded before the dependency is met: the norm weights, in_proj_ba's rows (BA), the producing op's
      // output location
      const bool has_stages = in.r0 < in.r1;
      const bool is_norm = has_stages && (d.pro == PRO_NORM_IN || d.pro == PRO_NORM_RESID);
      SrcAcc src{nullptr, 0.f, 0u};
      // 【注】src：生产者 op 的输出位置（PRO_NORM_IN 没有生产者）。
      if (has_stages && d.pro != PRO_NORM_IN && d.src != NO_CTR) src = src_acc(a.descs[d.src], epoch);
      uint2 wv[NG5];
      const uint2* bw = nullptr;  // BA (OpDesc::xn): in_proj_ba's b row of this SM's GDN head (a's: GDN_HV rows on)
      // 【注】norm 权重的加载用空 asm "钉住"在这里（依赖等待之前）。否则只读加载可能被编译器下沉到第一次使用处，
      // 【注】那时权重流正占着带宽，一次 L2 往返就落在关键路径上。
      // (the loads are pinned here, before the dependency wait: read-only loads may otherwise be sunk to their first
      // use, an L2 round trip under the weight stream inside the critical path)
      if (is_norm) {
#pragma unroll
        for (int i = 0; i < NG5; i++) {
          wv[i] = __ldg(reinterpret_cast<const uint2*>(d.nw) + pt + i * NPRO);
          asm volatile("" ::"r"(wv[i].x), "r"(wv[i].y));
        }
      }
      // 【注】BA：把本 SM 负责的 GDN 头的 in_proj_ba 的 b 行、a 行（各 5120 个 bf16）bulk 拷进暂存区 BA_OFF 处（stg2_full 屏障）。
      // 【注】共享 B 模式下 in_proj_qkv 是 PRO_ACT 消费者，用 pro_ba_pub 从发布的 bf16(x_n) 算 b/a。
      // in_proj_ba's b and a rows of this SM's GDN item's head, into the staging buffer (shared B: in_proj_qkv as a
      // PRO_ACT consumer computes b / a from the published bf16(x_n), pro_ba_pub)
      // (shared B: bf16(x_n), or 0)
      const uint64_t shared_xn = has_stages && d.pro == PRO_ACT && d.xn ? shared_xn_of(a.descs[d.src]) : 0;
      const bool bacp = (is_norm || shared_xn) && d.xn;
      if (bacp) {
        const GdnDesc& g = reinterpret_cast<const GdnDesc&>(a.descs[d.xn - 1]);
        // 【注】hv：本 SM 的 GDN item 对应的 value head（tile/3）。
        const uint32_t hv = min(in.tile, (uint32_t)GDN_ITEMS - 1) / 3;
        bw = reinterpret_cast<const uint2*>(sm.stg + BA_OFF);
        // 【注】部分点积模式（地址 bit0=1）：不需要拷权重行，但仍要让 stg2_full 走完一个相位（pt 0 手动 arrive），保持相位计数一致。
        if (shared_xn & 1u) {
          if (pt == 0) mbar_arrive(sm.stg2_full);  // (b / a partials: no rows; the barrier's phase as with the copy)
        } else if (pt == 0) {
          const uint8_t* rw = reinterpret_cast<const uint8_t*>(g.ba_w);
          mbar_expect_tx(sm.stg2_full, 2 * K_NORM * 2);
          bulk_g2s(sm.stg + BA_OFF, rw + (size_t)hv * K_NORM * 2, K_NORM * 2, sm.stg2_full);
          bulk_g2s(sm.stg + BA_OFF + K_NORM * 2, rw + (size_t)(GDN_HV + hv) * K_NORM * 2, K_NORM * 2, sm.stg2_full);
        }
      }
      // 【注】PRO_GDN_NORM：norm 权重只有 128 个（每头共享），线程取第 pt%8 块的 16 个 bf16 放进 wv[0..3]。
      if (has_stages && d.pro == PRO_GDN_NORM) {  // its norm weights in wv[0..3]: block pt % 8's 16
        const uint4* wp = reinterpret_cast<const uint4*>(d.nw) + (pt & 7) * 2;
        const uint4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
        wv[0] = make_uint2(w0.x, w0.y), wv[1] = make_uint2(w0.z, w0.w);
        wv[2] = make_uint2(w1.x, w1.y), wv[3] = make_uint2(w1.z, w1.w);
      }
      // 【注】twin（OpDesc::twin）：本 prologue 顺带把下一条 GEMV（in_proj_z，同一输入、同 K、同格式）的 B chunk 写进另一个 B 槽。
      // 【注】只在实跑时写，而且要等那个槽上一次使用的 MMA 完成；空跑不写（否则空跑要等本 SM 前一个权重流结束，热身就失去意义）。
      // the twin (OpDesc::twin): the next GEMV instruction's B (in_proj_z's chunks of the same codes) into the other
      // buffer, by the real run once that buffer's previous use's MMAs have completed (the dry run writes none of it:
      // its wait would hold the warm-up back until this SM's previous stream ends)
      const bool has_twin = has_stages && d.twin;
      uint8_t* xb2 = nullptr;
      ChunkRange cr2{1u, 0u, 0u, 0u};
      if (has_twin) {
        const Instr nx = a.instrs[ii + 1];
        cr2 = chunk_range(nx, a.descs[nx.desc]);
        xb2 = sm.xb + (xg.slot ^ 1) * B_SLOT_BYTES;
      }
      // 【注】空 asm：把 src 的加载钉在这里。
      asm volatile("" ::"l"(src.acc), "f"(src.alpha));
      // 【注】PRO_NORM_RESID：第 t0 行的残差在依赖等待之前就 bulk 拷进暂存区（它是两个 op 之前写的，其计数器本 CTA 已经 acquire 过）；之后各行由 prologue 自己拷。
      // 【注】CTA 对 + bf16 残差时一次拷完本 CTA 的所有行（ROWS_RESIDENT）。
      const bool is_resid = has_stages && d.pro == PRO_NORM_RESID;  // a validated producing op (its values polled)
      if (is_resid && pt == 0 && t0 < t1) {
        // token row t0's residual into the staging buffer before the dependency wait (written two ops earlier, released
        // by a counter this CTA has already acquired); the prologue copies the later rows' itself
        const uint32_t rb = d.K * (d.res_bf16 ? 2 : 4);
        const uint32_t nrb = is_split && d.res_bf16 ? t1 - t0 : 1u;  // (pro_norm_rows ROWS_RESIDENT: the CTA's rows)
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_expect_tx(sm.stg_full, nrb * rb);
        bulk_g2s(sm.stg, reinterpret_cast<const uint8_t*>(d.res_in) + (size_t)t0 * rb, nrb * rb, sm.stg_full);
      }
      // 【注】本指令的 B 槽和 NVFP4 缩放位置。
      uint8_t* xb = sm.xb + xg.slot * B_SLOT_BYTES;
      uint8_t* sfb = sm.sfb + xg.slot * B_SLOT_BYTES;
      // 【注】热身（AUX_WARM，prologue warp 领先一整个 op 时）：用同一段代码跑两遍 prologue。第一遍是空跑（rep=0）：在依赖等待之前、用旧输入、
      // 【注】只算一行、不写全局、B 会被覆盖，目的是把代码带进指令缓存（权重流会把代码从缓存甚至 L2 里挤出去）；第二遍是实跑。
      // warm-up (Instr::aux bit 1: the prologue warps a whole op ahead): the prologue twice from the same code, first
      // dry on stale inputs before the dependency wait (one token row, no global store, its B overwritten), bringing
      // its code into the instruction cache (the weight stream evicts it between uses, even from L2), then the real run
#pragma unroll 1
      for (int rep = (has_stages && (in.aux & AUX_WARM)) ? 0 : 1; rep < 2; rep++) {
        const bool is_dry = rep == 0;
        // 【注】实跑：先等 twin 的 B 槽空闲（其上一次使用的 xempty，相位按 xg.n-1 推算）。
        if (!is_dry) {
          if (has_twin && xg.n >= 1) mbar_wait(&sm.xempty[xg.slot ^ 1], ((xg.n - 1) >> 1) & 1);
          // 【注】等依赖（pt 0 等，然后 barrier 广播）：
          // 【注】- PRO_NORM_RESID：relaxed 等待，并可按 AUX_DEP_EARLY 提前（目标值减去 early·T），之后由逐值哨兵校验保证正确；
          // 【注】- 共享 B 的 PRO_ACT（有 nw）：不等，B 的每个字都会校验；
          // 【注】- 其它：acquire 等到目标值。
          // 【注】AUX_SPLIT 还要等对方 CTA 的 B 槽空闲（pfree）。
          if (in.dep != NO_CTR) {
            if (pt == 0) {
              if (is_resid)
                wait_counter_relaxed(a.counters + in.dep, (epoch + 1) * a.ctr_count[in.dep] - (in.aux >> AUX_DEP_EARLY_SHIFT) * T);
              else if (d.pro == PRO_ACT && d.nw) {  // (shared B: no wait, its B validated)
              }
              else wait_counter(a.counters + in.dep, (epoch + 1) * a.ctr_count[in.dep]);
              if (is_split) mbar_wait(&sm.pfree[xg.slot], (pph >> xg.slot) & 1);  // the other CTA's slot free
            }
            named_sync(BAR_PRO, NPRO);
          }
          // 【注】BA 行的拷贝早就到了，这里等一下 stg2_full 并翻转相位。
          if (bacp) {  // (landed long before)
            mbar_wait(sm.stg2_full, stg2_phase);
            stg2_phase ^= 1;
          }
          // 【注】共享 B：没有 bulk 拷贝需要保护，先更新 stg_count 放开 producer 的节流，再从生产者发布的副本暂存 B（stage_pub）；
          // 【注】有 twin 时把同一份 B 中 in_proj_z 需要的 chunk 写进 twin 的槽。
          if (has_stages && d.pro == PRO_ACT && d.nw) {  // shared B: no bulk copy to protect, the pacing released first
            if (pt == 0) stg_count = ii - i0 + 1;
            stage_pub(in, d, pt, xb, sfb, epoch, T);  // (b / a after this instruction's B-ready: pro_ba_pub below)
            if (has_twin) {  // the twin's (in_proj_z's) chunks of the same B, into its slot (its xempty waited above)
              Instr nx = a.instrs[ii + 1];
              stage_pub(nx, d, pt, xb2, nullptr, epoch, T);
            }
          // 【注】普通 PRO_ACT：bulk 拷贝 + 校验（stage_inputs）。
          } else if (has_stages && d.pro == PRO_ACT) {
            stage_inputs(in, d, sm, pt, stg_phase, xb, sfb, epoch, T);
          }
          // 【注】stg_count：通知 producer 本指令的输入已暂存，节流解除。
          if (pt == 0) stg_count = ii - i0 + 1;
        }
        // 【注】空跑的共享 B 路径：把 stage_pub / pro_ba_pub 的代码（各只有一份）预热进指令缓存。
        else if (has_stages && d.pro == PRO_ACT && d.nw) {  // the dry run: the shared-B code (one copy) into the icache
          stage_pub(in, d, pt, xb, sfb, epoch, 1u, true);
          if (shared_xn) pro_ba_pub(shared_xn, sm.red, sm.ba, pt, bw, ba_t(in, 1u), epoch, true, 0u, 0u, 0u);
        }
        // 【注】构建 B：AUX_SPLIT 的实跑填好对方 CTA 的信息（对方指令的 chunk 范围 pr0/pr1、对方 B 槽和 pfull 的 cluster 地址）；空跑只写本 CTA 自己的第 t0 行。
        if (has_stages) {
          PeerB pb{0u, 0u, ChunkRange{1u, 0u, 0u, 0u}};
          if (is_split && !is_dry) {  // (the dry run stores into this CTA's B rows only, row t0: its own)
            Instr ip = in;
            ip.r0 = in.pr0, ip.r1 = in.pr1;
            pb.cr = chunk_range(ip, d);
            pb.xb = peer_addr(smem_u32(xb), rk ^ 1);
            pb.bar = peer_addr(smem_u32(&sm.pfull[xg.slot]), rk ^ 1);
          }
          // 【注】调用 prologue()；ll_token = epoch+1 是 GDN 输出等带 tag 字的期望 tag。
          prologue(in, d, sm, pt, wv, src, xb, sfb, is_dry ? ChunkRange{1u, 0u, 0u, 0u} : cr2, xb2, bw, T, stg_phase,
                   is_dry, epoch + 1, pb, t0, t1);
        }
      }
      // 【注】fence.proxy.async.shared::cta：让普通存储写进共享内存的 B 对异步代理（tcgen05.mma 读 B 走 async proxy）可见；再 barrier 保证所有线程都写完。
      fence_async_smem();
      named_sync(BAR_PRO, NPRO);  // B operand and activation scales complete
      // 【注】pt 0：AUX_SPLIT 时先等对方 CTA 的字节全部到达 pfull（cluster 范围等待），再 fence；然后 arrive xfull 通知 MMA warp：B 就绪。
      if (pt == 0) {
        if (is_split) {  // the other CTA's rows (its st.async bytes), then visible to the MMAs' async proxy
          mbar_wait_cluster(&sm.pfull[xg.slot], (pph >> xg.slot) & 1);
          fence_async_smem();
        }
        mbar_arrive(&sm.xfull[xg.slot]);
        // 【注】共享 B 消费者：发布"B 就绪"tag，epilogue 据此开始计算因子 f_t。
        // (B ready: the epilogue's f_t)
        if (d.pro == PRO_ACT && d.nw && d.shared_b_ext) shared_b_set_tag(shared_b_ready_slot(sm, ii), shared_b_tag(ii, epoch));
        // 【注】op 的计数器也统计 prologue（它们写了 x/残差切片等全局数据，需要 release）。validated op 没有这类写 → relaxed。
        // 【注】否则在共享内存 pro_cnt 上做 cta 范围 release，由 warp 7 lane 0 按顺序代发 gpu 范围的 release（因果链保证 prologue 的写在其之前）。
        // the op's counter also counts the prologues: releases their global stores (x / residual slices; validated
        // ops have none: relaxed). The release by warp 7, after this CTA-scope release of the prologue's
        // completion (the prologue threads' stores, ordered before it by the barrier above, are in its causal past)
        if (in.done != NO_CTR) {
          if (in.done & DONE_RELAXED) red_relaxed_add(a.counters + (in.done & ~DONE_RELAXED), 1);
          else {
            pro_n++;
            asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(smem_u32(&pro_cnt)), "r"(pro_n) : "memory");
          }
        }
      }
      // 【注】共享 B + in_proj_qkv：B 就绪之后才为 GDN 核心算 b/a（pro_ba_pub），不挡 MMA。
      // (shared B: for the GDN core only, after B-ready)
      if (shared_xn) {
        // (ftag: epilogue warp 0's factors)
        const uint32_t ftag = d.shared_b_ext && shared_b_erstd(d.shared_b_ext) ? shared_b_tag(ii, epoch) : 0u;
        pro_ba_pub(shared_xn, sm.red, sm.ba, pt, bw, ba_t(in, T), epoch, false, shared_b_factors_slot(sm, ii), ftag, smem_u32(shared_b_sm(sm)) + SHARED_B_SM_BYTES);
      }
      // 【注】twin 收尾：twin 的 B 已随本 B 一起完成（上面的 barrier），替它做 prologue 该做的事：清零下一 parity 累加器、arrive 它的 xfull、
      // 【注】更新 stg_count、做它的完成计数（warp 7 的遍历会把 twin 当作下一条 GEMV 计入）。
      if (has_twin) {  // AUX_TWIN: the twin's B is complete with this one (the barrier above): its prologue's work here
        const Instr nx = a.instrs[ii + 1];
        if (nx.aux & AUX_TWIN) {
          zero_next_acc(nx, a.descs[nx.desc], pt, epoch);
          if (pt == 0) {
            mbar_arrive(&sm.xfull[xg.slot ^ 1]);
            stg_count = ii + 1 - i0 + 1;
            if (nx.done != NO_CTR) {  // (warp 7's walk counts the twin as its next GEMV instruction)
              if (nx.done & DONE_RELAXED) red_relaxed_add(a.counters + (nx.done & ~DONE_RELAXED), 1);
              else {
                pro_n++;
                asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(smem_u32(&pro_cnt)), "r"(pro_n) : "memory");
              }
            }
          }
        }
      }
      // 【注】AUX_SPLIT 的 pfull/pfree 相位翻转；推进 B 槽位置和环位置（注意力 op 也用同一个环，要保持一致）。
      if (is_split) pph ^= 1u << xg.slot;
      xg.next(2);
      cc.advance(in.r1 - in.r0, NSTAGE);  // the ring position, for the attention ops' stages
      }
      continue;
    // 【注】---- fast_act：AUX_FASTACT 的 out_proj 专用路径 ----
    // 【注】out_proj 紧跟 GDN 核心（validated、AUX_ZNEXT、无依赖）。通用路径在描述符和 B 之间要跨过其它 prologue 的代码块，
    // 【注】每次都是关键路径上的冷指令取指；这里用一条短的专用路径。
    fast_act:
      // AUX_FASTACT: out_proj after the GDN core (validated, AUX_ZNEXT, no dependency) by a path of its own: the
      // generic one branches over the other prologues' blocks between the descriptor and B, each a cold instruction
      // fetch on the step's critical path
      {
        // 【注】AUX_FAPRE 时描述符已由 GDN 核心的空闲 warp 拷好，省掉拷贝和 barrier。
        if (!(in.aux & AUX_FAPRE)) {  // (AUX_FAPRE: copied by the core's idle warps, before its release's barrier)
          if (pt < (int)(sizeof(OpDesc) / 16))
            reinterpret_cast<uint4*>(&pdesc_sh)[pt] = reinterpret_cast<const uint4*>(a.descs + in.desc)[pt];
          named_sync(BAR_PRO, NPRO);
        }
        const OpDesc& d = pdesc_sh;
        MK_ROWS;
        // 【注】等 B 槽空闲 → stage_val（bulk 拷贝 + 校验 FP8 操作数）→ 放开节流 → fence + barrier → arrive xfull → 完成计数。
        if (xg.n >= 2) mbar_wait(&sm.xempty[xg.slot], xg.phase ^ 1);
        stage_val(in, d, sm, pt, stg_phase, sm.xb + xg.slot * B_SLOT_BYTES, epoch, T);
        if (pt == 0) stg_count = ii - i0 + 1;
        fence_async_smem();
        named_sync(BAR_PRO, NPRO);  // B operand complete
        if (pt == 0) {
          mbar_arrive(&sm.xfull[xg.slot]);
          if (in.done != NO_CTR) {
            if (in.done & DONE_RELAXED) red_relaxed_add(a.counters + (in.done & ~DONE_RELAXED), 1);
            else {
              pro_n++;
              asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(smem_u32(&pro_cnt)), "r"(pro_n) : "memory");
            }
          }
        }
        xg.next(2);
        cc.advance(in.r1 - in.r0, NSTAGE);
      }
    }
    // 【注】prologue 的 draft 阶段：先 setmaxnreg.dec 到 DREG_HI=160，把多余寄存器还给池子（epilogue 的 .inc 在等它），然后参加两次 draft_sync，
    // 【注】接续环位置，用 dk::WrkRole（worker 角色）执行 draft 指令。
    if (a_param.draft) {  // the draft's phase: the workers' registers, the rest back to the pool (before any wait)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(DREG_HI));
      draft_sync();
      draft_sync();
      const DraftCtx dc = draft_ctx(smem_raw, bars, tmem_slot, &epi_count);
      MK_DRAFT_RANGE;
      const int d_pt = threadIdx.x - W_PRO0 * 32;
      dk::RingPos dcc = handoff_get(dho.cc);
      dk::WrkRole role;
      for (uint32_t ii = d1; ii < d_end; ii++) {
        const dk::Instr in = dc.a->instrs[ii];
        role.instr(in, ii, d1, d_end, *dc.a, dc.sm, dcc, d_pt, d_epoch);
      }
    }
  }
  // 【注】---- kernel 收尾 ----
  // 【注】所有线程汇合（tcgen05 fence 保证之前的 TMEM 操作已排序）。
  tc_fence_before();
  __syncthreads();
  // 【注】性能分析：记录 draft 结束时间戳（可选）。
  if (threadIdx.x == 0 && a.draft && a.draft->tstamp) {  // (profiling: the draft's frame, its end)
    const dk::Trace frame{nullptr, 0, a.draft->tstamp + (((size_t)blockIdx.x * dk::NROLE + dk::R_SF) * (dk::MAX_INSTR + 1) + dk::MAX_INSTR) * dk::NSUB};
    frame.stamp(3), frame.put(5, clock64());
  }
  // 【注】cluster_sync：对方 CTA 可能还在往本 CTA 的共享内存写（st.async），所以两个 CTA 都结束后才能退出。
  cluster_sync();  // (no CTA exits while the other one may still store into its shared memory)
  // 【注】CTA 0 线程 0：等所有 CTA 都读过本次 epoch（epoch[1] 计到 (epoch+1)·gridDim），然后把 epoch +1，供下一次 launch 使用。
  // 【注】ctr_before 用有符号差比较，容忍 32 位回绕。
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    while (ctr_before(ld_relaxed(a.epoch + 1), (epoch + 1) * gridDim.x)) {
    }
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(a.epoch), "r"(epoch + 1) : "memory");
    // 【注】draft 的 epoch 同样推进（与 draft 单独 launch 时的规则一致）。
    if (a.draft) {  // the draft's epoch, as its standalone launch advances it
      uint32_t* de = a.draft->epoch;
      const uint32_t e = *reinterpret_cast<const volatile uint32_t*>(&dho.epoch);
      while (ctr_before(ld_relaxed(de + 1), (e + 1) * gridDim.x)) {
      }
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(de), "r"(e + 1) : "memory");
    }
  }
  // 【注】MMA warp 释放 TMEM（tcgen05.dealloc，必须由分配的 warp 释放，且在 kernel 结束前）。
  if (warp == W_MMA) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(sm.tmem), "n"(T_COLS));
  }
// 【注】取消定义本函数内的局部宏。
#undef MK_ROLE_RANGE
#undef MK_ROWS
#undef MK_DRAFT_RANGE
}

}  // namespace mk

// 【注】================================ host 侧 ================================
// 【注】mk_run：注册为 torch.ops.pear_deploy_blackwell_nvfp4.run，由 nvfp4/step.py 每步调用一次（一次 launch = 一个 verify 步 + 可选 draft）。
// 【注】instrs/sm_off/descs/counters/ctr_count/epoch 都是 schedule.py 在初始化时构建好的设备张量；rec 是 step record；
// 【注】rec_hdr 是 CPU 上的 record 头（作为 launch 参数传入）；draft/sm_draft 是设备地址（0 表示本次无 draft）。
// ------------------------------------------------------------------------------------------------ host
// One verify step: the schedule's launch over nsm CTAs.
void mk_run(torch::Tensor instrs, torch::Tensor sm_off, torch::Tensor descs, torch::Tensor counters, torch::Tensor ctr_count,
            torch::Tensor epoch, int64_t nsm, torch::Tensor rec, int64_t trace, int64_t strace,
            std::optional<torch::Tensor> rec_hdr, int64_t draft, int64_t sm_draft, int64_t draft_sampler, int64_t draft_aux) {
  const at::cuda::CUDAGuard guard(instrs.device());
  // 【注】第一次调用时设置动态共享内存上限（超过 48KB 必须显式设置）。
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(mk::mk_main, cudaFuncAttributeMaxDynamicSharedMemorySize, mk::SMEM_BYTES);
    attr_set = true;
  }
  // 【注】把各张量的设备指针填进 MKArgs（按值作为 kernel 参数传递）。
  mk::MKArgs a;
  a.instrs = reinterpret_cast<const mk::Instr*>(instrs.data_ptr());
  a.sm_off = reinterpret_cast<const uint32_t*>(sm_off.data_ptr());
  a.descs = reinterpret_cast<const mk::OpDesc*>(descs.data_ptr());
  a.counters = reinterpret_cast<uint32_t*>(counters.data_ptr());
  a.ctr_count = reinterpret_cast<const uint32_t*>(ctr_count.data_ptr());
  a.epoch = reinterpret_cast<uint32_t*>(epoch.data_ptr());
  a.trace = reinterpret_cast<uint64_t*>(trace);
  a.rec = reinterpret_cast<const int32_t*>(rec.data_ptr());
  a.strace = reinterpret_cast<uint64_t*>(strace);
  // 【注】record 头：从 CPU int32 张量 memcpy 进 RecParam，随 launch 参数一起传，省掉一次 H2D 拷贝。
  // the record's header as a launch argument (a CPU int32 tensor of SR_BT words), else read from rec
  mk::RecParam rp{};
  a.rec_param = rec_hdr.has_value() ? 1u : 0u;
  if (rec_hdr.has_value()) {
    TORCH_CHECK(rec_hdr->device().is_cpu() && rec_hdr->scalar_type() == torch::kInt32 && rec_hdr->is_contiguous() &&
                    rec_hdr->numel() >= mk::SR_BT,
                "mk_main: the record header, a CPU int32 tensor of SR_BT words");
    memcpy(rp.w, rec_hdr->data_ptr<int32_t>(), sizeof(rp.w));
  }
  a.draft = reinterpret_cast<const dk::DkArgs*>(draft);  // (device addresses; 0: no draft)
  a.sm_draft = reinterpret_cast<const uint32_t*>(sm_draft);
  a.draft_sampler = (uint32_t)draft_sampler;
  a.draft_aux = (uint32_t)draft_aux;
  // 【注】grid 必须是偶数（cluster 大小 2）。启动 nsm 个 CTA（每 SM 一个）、512 线程、SMEM_BYTES 动态共享内存，在当前 PyTorch stream 上。
  TORCH_CHECK(nsm % 2 == 0, "mk_main: clusters of 2 CTAs");
  TORCH_CHECK(!draft || sm_draft, "mk_main: the draft's first instructions");
  mk::mk_main<<<(int)nsm, mk::NTHREADS, mk::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(a, rp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 【注】mk_make_tmap：为行主序字节矩阵 w[rows][row_bytes] 构造 TMA 描述符（CUtensorMap，128 字节）：元素 uint8，box = 128 字节 × box_rows 行，
// 【注】128B swizzle。返回 CPU 上的 uint8[128] 张量，由 schedule.py 拷进 OpDesc::tmap 指向的设备内存。
// TMA descriptor over a row-major byte matrix w[rows][row_bytes] for the MMA's A tiles: uint8 elements, box 128 bytes
// x box_rows rows, 128-byte swizzle; returned as a CPU uint8 tensor [128] to be copied into device memory.
torch::Tensor mk_make_tmap(torch::Tensor w, int64_t rows, int64_t row_bytes, int64_t box_rows) {
  // 【注】通过 cudaGetDriverEntryPoint 动态取驱动 API cuTensorMapEncodeTiled（不需要链接 libcuda）。
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&enc), cudaEnableDefault, &q) ==
                        cudaSuccess &&
                    q == cudaDriverEntryPointSuccess,
                "cuTensorMapEncodeTiled unavailable");
  }
  TORCH_CHECK(row_bytes % 128 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "shape/alignment");
  auto out = torch::zeros({128}, torch::kUInt8);
  CUtensorMap m;
  // 【注】gdim / gstride：全局张量的维度（最内维 = 行字节数）和行跨度；box：一次 TMA 搬的块大小；L2 提升 256B；越界不填 NaN（填 0）。
  cuuint64_t gdim[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t gstride[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, (cuuint32_t)box_rows};
  cuuint32_t estride[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w.data_ptr(), gdim, gstride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  memcpy(out.data_ptr<uint8_t>(), &m, 128);
  return out;
}

// 【注】mk_wait_flag（host 侧）：轮询 pinned host 内存中 flags[slot]，直到等于 seq（OP_PREV 写完 host 环的某个槽后会写这个 flag）。
// 【注】用 acquire 读，保证之后读到的槽数据是设备写入的；每 256 次轮询看一次时钟，超时返回 false，期间 yield 让出 CPU。
// 【注】runner.py 用它等待上一步的输出（异步调度）。
// (host) Waits until flags[slot] (pinned host memory, a host ring slot's flag OP_PREV writes once the slot is written)
// equals seq, by acquire loads (the slot's data read after it is the device's); false after timeout_us
bool mk_wait_flag(torch::Tensor flags, int64_t slot, int64_t seq, int64_t timeout_us) {
  TORCH_CHECK(flags.is_pinned() && flags.scalar_type() == torch::kInt32 && slot >= 0 && slot < flags.numel(), "flags");
  const int32_t* p = flags.data_ptr<int32_t>() + slot;
  const int32_t want = (int32_t)seq;
  const auto t0 = std::chrono::steady_clock::now();
  constexpr uint32_t CLOCK_POLLS_MASK = 255u;  // the clock read once per 256 polls
  for (uint32_t i = 0;; i++) {
    if (__atomic_load_n(p, __ATOMIC_ACQUIRE) == want) return true;
    if ((i & CLOCK_POLLS_MASK) == CLOCK_POLLS_MASK) {
      if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(timeout_us)) return false;
      std::this_thread::yield();
    }
  }
}

// 【注】注册 PyTorch 自定义算子：run、make_tmap、topk_logprobs（实现在 common/csrc/logprobs.cuh）、wait_flag。
// 【注】Tensor(a!) 表示该参数会被原地修改。CUDA 实现：run、topk_logprobs；CompositeExplicitAutograd（与设备无关的 host 函数）：make_tmap、wait_flag。
// 【注】nvfp4/extension.py 负责编译加载这个扩展。
TORCH_LIBRARY(pear_deploy_blackwell_nvfp4, m) {
  m.def("run(Tensor instrs, Tensor sm_off, Tensor descs, Tensor(a!) counters, Tensor ctr_count, Tensor(b!) epoch, int nsm, "
        "Tensor rec, int trace=0, int strace=0, Tensor? rec_hdr=None, int draft=0, int sm_draft=0, int draft_sampler=0, "
        "int draft_aux=0) -> ()");
  m.def("make_tmap(Tensor w, int rows, int row_bytes, int box_rows) -> Tensor");
  m.def("topk_logprobs(Tensor logits, Tensor sampled, Tensor(a!) part, Tensor(b!) row_done, int chunks, Tensor(c!) ids, "
        "Tensor(d!) logprobs, Tensor(e!) ranks) -> ()");
  m.def("wait_flag(Tensor flags, int slot, int seq, int timeout_us) -> bool");
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_nvfp4, CUDA, m) {
  m.impl("run", &mk_run);
  m.impl("topk_logprobs", &mk_topk_logprobs);
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_nvfp4, CompositeExplicitAutograd, m) {
  m.impl("make_tmap", &mk_make_tmap);
  m.impl("wait_flag", &mk_wait_flag);
}
