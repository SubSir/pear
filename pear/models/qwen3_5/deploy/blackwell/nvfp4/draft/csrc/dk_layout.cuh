// 【注】本文件是 draft megakernel 的"契约"：模型尺寸常量、每个 warp 的角色分工、shared memory / TMEM 布局、
// 【注】指令（Instr）与描述符（GemvDesc）的二进制格式，以及每次 launch 的参数（DkArgs）。
// 【注】host 侧 schedule.py 用 struct.pack 按完全相同的字节布局打包这些结构，两边必须一致（dk_kernel.cu 的 dk_sizes() 供 Python 校验）。
// The draft-proposal megakernel's shapes, warp roles, shared-memory layout, instruction and descriptor formats, and the
// per-launch arguments (schedule.py packs the same layouts).
#pragma once
#include "dk_common.cuh"

namespace dk {

// 【注】DFlash 2 draft 头（配 Qwen3.8-27B target）的形状常量。schedule.py / proposal.py 会核对加载的模型是否与这些常量一致。
// ---- the DFlash 2 head of Qwen3.8-27B (schedule.py checks the loaded model against these) ----
// 【注】hidden 维度 5120（与 target 相同，因为 draft 直接复用 target 的 embedding 表）。
constexpr int HID = 5120;                          // hidden size
constexpr int INTER = 17408;                       // MLP intermediate size
// 【注】注意力：32 个 query 头、8 个 KV 头（GQA，每 4 个 q 头共享一组 KV）、每头 128 维。
constexpr int NQH = 32, NKVH = 8, HDIM = 128;      // query heads, KV heads, head dim
constexpr int GQA = NQH / NKVH;                    // query heads per KV head
// 【注】qkv_proj 输出行数：q 部分 32×128=4096 行，k、v 各 8×128=1024 行。
constexpr int QROWS = NQH * HDIM;                  // q rows of qkv_proj (4096)
constexpr int KVROWS = NKVH * HDIM;                // k (or v) rows of qkv_proj (1024)
// 【注】QB = 8：draft 一次前向处理的"query 块"——第 0 个位置是 anchor（上一步 target 最后接受/采样的 token，代码里叫 bonus），
// 【注】后 7 个位置填 mask token。DFlash 并行地在这 8 个位置上做一次前向，位置 1..7 的输出用来预测 7 个 draft token。
constexpr int QB = 8;                              // the query block: the anchor and the mask tokens
// 【注】每次提议最多 7 个 draft（实际个数 Tables.nstep 由引擎的 num_speculative_tokens 决定，≤ 7）。
constexpr int NSTEP = QB - 1;                      // drafts per proposal at most (Tables.nstep: the engine's)
// 【注】一步最多提交 8 个上下文 token：即 target verify 那一步处理的 token（被接受的那部分会写进 draft 的 KV cache）。
constexpr int NCTX = 8;                            // context tokens a step commits at most (the verify step's tokens)
// 【注】fc 读取 target 的 5 个层的 hidden state（aux hidden），拼成 5×5120 维的输入，经 fc 投影成 draft 的上下文行。
constexpr int NAUX = 5;                            // target layers the fc reads
// 【注】DFlash 2 的"分组动态卷积"：每 16 个通道共用一个卷积系数，共 320 组。
// 【注】卷积只沿 query 块内的 token 方向做 2 个 tap（当前 token 和前一个 token）。
constexpr int CONV_GSIZE = 16;                     // channels per grouped-conv coefficient
constexpr int CONV_GROUPS = HID / CONV_GSIZE;      // 320
// 【注】kernel projection（a_kp / m_kp 权重，[1280, 5120]）每个 token 输出的系数个数：2 个 side × 2 个 tap × 320 组 = 1280。
// 【注】side 0 作用在层输入（归一化后、投影前），side 1 作用在投影输出（加残差前）。
constexpr int KPROJ = 4 * CONV_GROUPS;             // kernel projection outputs per token (2 sides x 2 taps x groups)
// 【注】系数张量布局 coef[parity][行 r = side*640 + tap*320 + group][token]，存 fp32 和（E_COEF 的 finisher 写入本次 launch 的奇偶半区），
// 【注】卷积读取时再舍入成 bf16。parity（奇偶）= epoch & 1：相邻两次 launch 用不同半区，下一次可以提前清零另一半。
// the kernel projections' outputs: coef[parity][row r = side * 640 + tap * 320 + group][token], the fp32 sums (E_COEF's
// finisher stores them into the launch's parity in the GEMV's row order), rounded to bf16 where the convs read them
// 【注】每个奇偶半区的 float 个数 = 1280 行 × 8 token。
constexpr int COEF_HALF = KPROJ * QB;  // floats per parity
// 【注】E_QKV 的每个 M tile 有 2 个累加槽（每槽最多放两个 split-K 部分，详见 schedule.py）。
constexpr uint32_t QKV_SLOTS = 2;      // E_QKV: a tile's slots (its parts: at most two per slot; schedule.py)
// 【注】系数行号：(side*2 + tap)*320 + g，与上面的布局公式一致。
__host__ __device__ constexpr uint32_t coef_row(uint32_t side, uint32_t tap, uint32_t g) {
  return (side * 2 + tap) * CONV_GROUPS + g;
}
// 【注】selector：每个 mask 位置取 LM head logits 的 top-16 作为候选；selector 的 codebook / 投影秩 RANK = 256。
constexpr int TOPK = 16, RANK = 256;               // candidates per position, selector rank
// 【注】NeoX 风格 RoPE：第 d 维和第 d+64 维配对旋转。
constexpr int ROPE_HALF = HDIM / 2;                // neox rotation pairs (d, d + 64)
// 【注】RMSNorm 的 epsilon。
constexpr float NORM_EPS = 1e-6f;

// 【注】GEMV 的分块：M = 128 行权重 × N 个 token（8 或 16）。K 方向每 128 字节一个"chunk"，每个 chunk 是 ring 的一个 stage。
// 【注】这里"GEMV"指 N 很小的矩阵乘：draft 只有 8（或 16）个 token，权重读取是瓶颈，所以整个设计围绕"把权重流式读一遍"。
// ---- the GEMV: M = 128 weight rows x N tokens, 128-byte K chunks per ring stage ----
constexpr int TILE_M = 128;
// 【注】每个 stage 的 K 字节数（权重 128 字节 = 128B swizzle 的一行宽度）。
constexpr int CHUNK = 128;                         // K bytes per stage
// 【注】NVFP4 一个字节装 2 个值，所以每个 chunk 覆盖 256 个 K 值。
constexpr int CHUNK_K = 2 * CHUNK;                 // NVFP4: K values per chunk
// 【注】NVFP4 每 16 个值一个 e4m3 缩放因子。
constexpr int FP4_BLK = 16;                        // NVFP4: values per e4m3 scale
// 【注】每行每个 chunk 的缩放因子字节数 = 256/16 = 16。
constexpr int SF_CHUNK = CHUNK_K / FP4_BLK;        // NVFP4: a row's scales per chunk (bytes)
// 【注】B（激活）缩放因子在 shared 中的布局：MMA warp 用 tcgen05.cp（一次 32 行 × 16 字节）把它们拷进 TMEM。
// 【注】分成两个平面：平面 0 放 k-step 0、1，平面 1 放 k-step 2、3（每个 chunk 有 4 个 k-step，每步 32 字节 = 64 个值 = 4 个缩放块）；
// 【注】每行 16 字节，k-step j 的 4 个缩放放在 (j&1)*8 处（MMA 读 B 缩放时取偶数列，见英文注释）；平面末尾留出一次拷贝可触及的余量。
// NVFP4 B scales as the MMA warp copies them into TMEM (tcgen05.cp, 32 rows x 16 bytes): two planes (k-steps 0, 1 and
// 2, 3) of [chunk position][n rows][SFB_ROW], k-step j's 4 block scales at (j & 1) * 8 of its row (the MMA reads B
// scales at even columns); a plane ends with a copy's reach
// 【注】B 缩放平面中每行占 16 字节。
constexpr int SFB_ROW = 16;
// 【注】平面末尾的余量：一次 tcgen05.cp 读 32 行 × 16 字节 = 512 字节。
constexpr int SFB_SLACK = 32 * SFB_ROW;
// 【注】一个平面的字节数 = chunk 数 × n 行 × 16 + 余量。
__host__ __device__ constexpr uint32_t sfb_plane(uint32_t nch, uint32_t n) { return nch * n * SFB_ROW + SFB_SLACK; }
// 【注】chunk 内第 b 个缩放块（0..15）在平面中的位置：b>>3 选平面（块 0-7 属 k-step 0、1，块 8-15 属 k-step 2、3），
// 【注】(b>>2)&1 选同一平面里的两个 k-step 之一（偏移 0 或 8），b&3 是 k-step 内的第几个块。
// the place of a chunk row's block b (0..15) in the planes (plane stride `plane`)
__host__ __device__ constexpr uint32_t sfb_pos(uint32_t b, uint32_t plane) { return (b >> 3) * plane + ((b >> 2) & 1) * 8 + (b & 3); }
// 【注】B 操作数最多 16 行：qkv 投影同时处理 8 个 query 行 + 8 个上下文（已提交 token）行。其他 op 只有 8 行。
constexpr int NB = 16;                             // B rows at most (qkv: 8 query + 8 context tokens)
// 【注】每条 tcgen05.mma 消耗 K 方向 32 字节（NVFP4 下 64 个值）；一个 chunk 需要 4 条 MMA。
constexpr int KSTEP_BYTES = 32;                    // K bytes per MMA instruction
constexpr int KSTEPS = CHUNK / KSTEP_BYTES;        // MMAs per stage

// 【注】warp 角色（warp specialization 概念）：一个 CTA 的 20 个 warp 分成几组，各干一件事（搬权重、发 MMA、做 epilogue、构造操作数…），
// 【注】每个角色独立地按顺序遍历本 CTA 的同一份指令列表，只处理与自己相关的部分，彼此之间用 mbarrier 同步。
// 【注】这样搬数据、算矩阵乘、做后处理可以流水并行。
// ---- warp roles (each walks the CTA's instruction list on its own; synchronized by mbarriers) ----
// 【注】每个 CTA 20 个 warp = 640 线程；每个 SM 只放一个 CTA（persistent，常驻整个 launch）。
constexpr int NW = 20, NTHREADS = NW * 32;
// 【注】一个 warpgroup = 4 个 warp。tcgen05.ld/st 规定 warp (id%4)=q 只能访问 TMEM 的 lane 象限 q，所以需要 TMEM 的角色以 4 个 warp 为一组。
constexpr int WG_WARPS = 4;  // warps per warpgroup, one per TMEM lane quadrant (the base taps', the epilogue's)
// 【注】warp 0-3（warpgroup 0）：把卷积的 base tap（静态卷积核，side 0）预先写进 TMEM（BaseRole）。
// 【注】（角色编号 R_SF 的诊断槽在 dk_kernel.cu 中被借来记录 CTA 级的入口/汇合/出口时间。）
constexpr int W_SF0 = 0;    // 0..3: the convs' base taps into TMEM (lane quadrants 0..3)
// 【注】warp 4-7（warpgroup 1）：epilogue——从 TMEM 读累加结果 → split-K 跨 SM 归约 → 执行该 op 的 finisher（EpiRole）。
constexpr int W_EPI0 = 4;   // 4..7: epilogue (TMEM -> split-K reduction -> the op's finisher)
// 【注】warp 8：生产者，用 TMA 把权重 tile 搬进 stage ring（只等空槽，从不等跨 SM 依赖）。
constexpr int W_PROD = 8;   // weight tiles by TMA into the ring (never waits on dependencies)
// 【注】warp 9：MMA 发射者（tcgen05.mma）。warp 10、11 闲置（只是为了凑满 warpgroup 2）。
constexpr int W_MMA = 9;    // tcgen05.mma issuer (10, 11 idle)
// 【注】warp 12-19（warpgroup 3、4，共 8 个 warp）：worker——构造 GEMV 的 B 操作数（激活量化成 NVFP4）、attention、top-k/selector、walk 等。
constexpr int W_WRK0 = 12;  // 12..19: B operands, attention, top-k, selector, walk
// 【注】worker warp 数 NWRK = 8，线程数 NWT = 256。
constexpr int NWRK = NW - W_WRK0, NWT = NWRK * 32;
// 【注】epilogue 线程数 = 128（一个 warpgroup，每线程对应 TMEM 一行 = 一个权重输出行）。
constexpr int NEPI = 128;
// 【注】setmaxnreg 概念：Hopper/Blackwell 允许 warpgroup 在运行时增减自己的寄存器配额（.inc / .dec）。
// 【注】launch 时每线程 96 个；之后闲角色降到 32/56，epilogue 升到 120，worker 升到 136——寄存器从闲人挪给重活。
// setmaxnreg per warpgroup: REG_IDLE for 0 (base taps), REG_LO for 2 (producer, MMA), REG_EPI for 1 (epilogue),
// REG_HI for 3-4 (workers)
constexpr int REG_LAUNCH = 96, REG_IDLE = 32, REG_LO = 56, REG_EPI = 120, REG_HI = 136;
// 【注】每个 SM 共 65536 个 32 位寄存器。
constexpr int SM_REGS = 65536;  // 32-bit registers per SM
// 【注】编译期检查：launch 时的寄存器总数放得下。
static_assert(NTHREADS * REG_LAUNCH <= SM_REGS, "launch registers");
// 【注】把本 warpgroup 的寄存器数调到 N：比 launch 值大就 inc，小就 dec，相等不动（if constexpr 在编译期选分支）。
// a warpgroup's register count from the launch's (setmaxnreg: inc above it, dec below)
template <int N>
__device__ __forceinline__ void set_max_regs() {
  if constexpr (N > REG_LAUNCH) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
  else if constexpr (N < REG_LAUNCH) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
}
// 【注】编译期检查：重新分配后的总量不超过 launch 时的总量（4 个 warpgroup 的 128 线程 ×(32+56+120) + 256 worker 线程 ×136，恰好等于 640×96）。
static_assert(WG_WARPS * 32 * (REG_IDLE + REG_LO + REG_EPI) + NWT * REG_HI <= NTHREADS * REG_LAUNCH, "register budget");
// 【注】具名屏障编号：0 留给 __syncthreads，2 = epilogue 的 128 线程，3 = worker 的 256 线程。
constexpr int BAR_EPI = 2, BAR_WRK = 3;  // named barriers (0: __syncthreads)
// 【注】角色编号，用于 progress/tstamp 诊断数组的下标（每个 SM 每个角色一个进度字）。
enum Role : int { R_PROD = 0, R_MMA = 1, R_SF = 2, R_EPI = 3, R_WRK = 4, NROLE = 5 };
// 【注】时间戳数组覆盖每个 SM 前 63 条指令（第 64 格留给 CTA 级的入口/出口时间）。
constexpr int MAX_INSTR = 63;  // instructions per SM the timestamps cover
// 【注】每条指令每个角色 8 个时间戳：起点 + 指令内部的若干检查点（性能剖析用，tstamp 为空则关闭）。
constexpr int NSUB = 8;        // timestamps per instruction and role: its start, then points within it

// 【注】shared memory 布局：[NSTAGE 个 stage 的权重 ring][B 缓冲][对齐余量]。
// ---- shared memory ----
// 【注】fused 时 target 的 megakernel.cu 在 include 之前定义 DK_RING_STAGES=6、DK_RING_STRIDE=18432，
// 【注】让 draft 直接使用 target 的 ring（同一块 shared memory、同一组 full/empty 屏障）；独立运行时用 8 个 stage。
#ifdef DK_RING_STAGES  // (a host kernel's ring: its stage count, DK_RING_STRIDE its slots' stride)
constexpr int NSTAGE = DK_RING_STAGES;
#else
constexpr int NSTAGE = 8;
#endif
// 【注】每个 stage：128 行 × 128 字节 = 16 KB 的权重（SW128 布局）。
constexpr int A_BYTES = TILE_M * CHUNK;              // 16 KB of weights per stage (SW128)
// 【注】NVFP4 权重的缩放因子原子块，紧跟在权重后面：128 行 × 16 字节 = 2 KB。
constexpr int SFA_BYTES = TILE_M * SF_CHUNK;         // NVFP4: the stage's weight-scale atoms, after its weights
constexpr int STAGE_BYTES = A_BYTES + SFA_BYTES;
// 【注】stage 槽的步长：fused 时由 host 给定（必须容得下 draft 的 stage），否则等于 stage 大小。
#ifdef DK_RING_STRIDE
constexpr int STAGE_STRIDE = DK_RING_STRIDE;  // (a ring slot: the draft's stage fits it)
#else
constexpr int STAGE_STRIDE = STAGE_BYTES;
#endif
// 【注】步长须是 1024 的倍数：SW128 tile 要求 1024 字节对齐。
static_assert(STAGE_STRIDE >= STAGE_BYTES && STAGE_STRIDE % 1024 == 0, "a stage in a ring slot (SW128 alignment)");
static_assert(STAGE_BYTES % 1024 == 0, "SW128 stages");
// 【注】B 缓冲：本 SM 负责的那段 K（"band"）的 B 操作数，每个 op 构造一次：每个 chunk 一块编码 tile [n 行][128 字节]（SW128）
// 【注】加各行的缩放；GEMV 之间这块空间又被 worker 当作 attention / selector 的草稿区复用。
// the B buffer: a GEMV's B operand for the SM's K band, built once per op: per chunk a tile of codes [n rows][128 B]
// (SW128) and the rows' scales [n rows][SF_CHUNK]; between GEMVs the workers' scratch (attention, selector)
// 【注】B 缓冲大小 66 KB。
constexpr int BBUF_BYTES = 67584;
// 【注】最多 64 个 B chunk tile，每个对应一个 mbarrier（bbar），也对应 BSlots 位掩码的一位。
constexpr int BBUF_CHUNKS = 64;  // B chunk tiles (BSlots' bits)
// 【注】生产者在"闸门字"epi_rel 上轮询时的休眠间隔（纳秒）。
constexpr uint32_t PACE_NS = 64;                         // the producer's poll interval on the gate word (epi_rel)
// 【注】动态 shared memory 基址按 1024 对齐。
constexpr uint32_t SMEM_ALIGN = 1024;  // the dynamic shared memory's base (SW128 tiles)
// 【注】总动态 shared memory = ring + B 缓冲 + 对齐余量（因为运行时要把基址向上对齐到 1024）。
constexpr int SMEM_BYTES = NSTAGE * STAGE_STRIDE + BBUF_BYTES + SMEM_ALIGN;  // (+ SMEM_ALIGN: the base's alignment)
// 【注】epilogue 的交换缓冲：128 行 × 16 列 float（E_LOGITS 也借用它放 top-16 列表）。
constexpr int XCHG_FLOATS = TILE_M * NB;             // the epilogue's exchange buffer

// 【注】TMEM 布局（512 列）：先是 2 个累加缓冲（双缓冲：MMA 写一个时 epilogue 读另一个），每个 16 列；
// 【注】然后是 2 个 NVFP4 缩放槽（第 k 个 stage 用槽 k%2，MMA warp 在发该 stage 的 MMA 之前用 tcgen05.cp 写入，与 MMA 按序执行）。
// 【注】TMEM 概念：Blackwell 每个 SM 独有的 Tensor Memory（128 lane × 512 列 × 32 位），tcgen05.mma 的累加器和块缩放因子都放在这里，
// 【注】需要用 tcgen05.alloc 分配、tcgen05.ld/st 读写；warp (id%4)=q 只能访问 lane 32q..32q+31。
// ---- TMEM: two accumulator buffers, then two NVFP4 scale slots (stage k's in slot k % 2: written by the MMA warp's
// copies right before the stage's MMAs, executed in order with them) ----
// 【注】本 kernel 分配全部 512 列 TMEM。
constexpr uint32_t T_COLS = 512;
// 【注】每个累加缓冲 16 列（≥ NB：每列一个 token）。
constexpr uint32_t T_ACC = 16;                       // columns per accumulator buffer (>= NB)
// 【注】累加缓冲个数 = 2。
constexpr int N_ACC = 2;  // accumulator buffers (the MMA fills one while the epilogue reads the other)
// 【注】缩放槽从第 32 列开始，每槽 32 列：SFA（4 个 k-step × 4 列）在 +0，SFB（4 × 2 列）在 +16。
constexpr uint32_t T_SC = 32, SC_COLS = 32, N_SC = 2;  // a slot: SFA (4 k-steps x 4 columns) at +0, SFB (4 x 2) at +16
// 【注】SFB 在缩放槽内的列偏移。
constexpr uint32_t SC_SFB = 16;
static_assert(T_SC + N_SC * SC_COLS <= T_COLS, "TMEM columns");
// 【注】qkv 的上下文行缓存：上下文行 = hidden_norm(fc 输出) 量化后的 NVFP4，每一层都一样，
// 【注】所以第 0 层第一阶段算一次并缓存在 TMEM，后面各层直接拷贝。按 worker warp 所在的 lane 象限（每象限两个 warp）
// 【注】和"每 CPS 个 chunk 一步"组织，每个 lane 存它那一块的 3 个字（2 个编码字 + 1 个缩放，第 4 个字填 0）。
// qkv's context rows (hidden_norm of the fc output, quantized: the same in every layer) cached by layer 0's first
// phase: per worker warp's lane quadrant (two warps each) and step of CPS chunks, a lane's code words and scale
// 【注】T_CTX = 96：上下文缓存起始列；最多 6 步；每步 4 列。
constexpr uint32_t T_CTX = T_SC + N_SC * SC_COLS, CTX_STEPS = 6, CTX_WORDS = 4;
// 【注】两阶段 B 操作数的卷积 base tap（side 0）：warpgroup 0 在卷积阶段之前把它们写进 TMEM。共 N_BASE 个区域，
// 【注】每步每 lane 16 个字（它那 16 个通道的 tap 0 和 tap 1，bf16 各 8 字）。
// the two-phase operands' base conv taps (side 0), loaded by warpgroup 0 ahead of the conv phase: N_BASE regions,
// per step of CPS chunks a lane's 16 words (taps 0, 1 of its block's channels)
// 【注】T_BASE = 96 + 2×6×4 = 144；每区域 6 步 × 16 列 = 96 列。
constexpr uint32_t T_BASE = T_CTX + 2 * CTX_STEPS * CTX_WORDS, BASE_WORDS = 16, BASE_REGION = CTX_STEPS * BASE_WORDS;
// 【注】2 个 base tap 区域：本 SM 上相邻的两个两阶段 GEMV 交替使用（双缓冲）。
constexpr int N_BASE = 2;  // base-tap regions (the SM's two-phase GEMVs alternate)
// 【注】编译期检查 TMEM 列数够用。
static_assert(T_BASE + N_BASE * BASE_REGION <= T_COLS, "TMEM columns");

// 【注】tcgen05 的"指令描述符"（32 位）：告诉 MMA 数据类型和形状。按 PTX ISA 的位域：bit 4-5 = D 类型（1 = fp32），
// 【注】bit 7-9 / 10-12 = A / B 类型，bit 17-22 = N>>3，bit 24-28 = M>>4（8 → M = 128）。
// 【注】bf16 版本：D = fp32，A/B 类型 = 1 即 bf16。NVFP4（块缩放 mxf4nvf4）版本的位域含义有所不同：
// 【注】A/B 类型 = 1 表示 e2m1、bit 4-5 不置位（推测：块缩放 MMA 中该位段另作他用）。
// instruction descriptors (kind::f16 bf16 x bf16 -> f32, kind::mxf4nvf4 e2m1 x e2m1 with ue4m3 scales): M = 128
__host__ __device__ constexpr uint32_t idesc_bf16(uint32_t n) { return (1u << 4) | (1u << 7) | (1u << 10) | ((n >> 3) << 17) | (8u << 24); }
__host__ __device__ constexpr uint32_t idesc_nvf4(uint32_t n) { return (1u << 7) | (1u << 10) | ((n >> 3) << 17) | (8u << 24); }

// 【注】指令与描述符。
// ---- instructions and descriptors ----
// 【注】op code 偏移：独立运行时 draft 的 op 从 0 开始编号；fused 时 megakernel.cu 定义 DK_OP_BASE=32，
// 【注】使 draft 的 op code 落在 target 自己的 op code 之后（megakernel.cu 有 static_assert(DK_OP_BASE > OP_PREV)），
// 【注】两套指令可以放进同一张指令列表而不冲突。
#ifndef DK_OP_BASE  // (the draft's op codes in a host kernel's instruction lists: a range of their own)
#define DK_OP_BASE 0
#endif
// 【注】draft 的 5 种 op：
// 【注】PREP：准备 query 块的 token id 和 embedding 行的 1/rms，并清零下次 launch 的平方和半区；
// 【注】GEMV：一次投影（权重 × 8/16 个 token），最核心、数量最多；
// 【注】ATTN：draft 的滑动窗口注意力（一个 item = 一个 KV 头的一段 key）；
// 【注】SELECT：合并候选、selector 打分、Gumbel-max walk，输出 draft token；
// 【注】QUANT：把最终 norm 后的隐藏状态量化成 LM head 的 NVFP4 B 操作数镜像。
enum Op : uint16_t {
  OP_PREP = DK_OP_BASE + 0, OP_GEMV = DK_OP_BASE + 1, OP_ATTN = DK_OP_BASE + 2, OP_SELECT = DK_OP_BASE + 3,
  OP_QUANT = DK_OP_BASE + 4,
};
// 【注】权重/激活的数值类型：bf16 或 NVFP4。
enum Kind : uint32_t { KIND_BF16 = 0, KIND_NVFP4 = 1 };
// 【注】GEMV 的 B 操作数（激活，N 个 token × K）从哪里来。worker warp 每个 op 为本 SM 的 K 段构造一次，统一量化成 NVFP4。
// where a GEMV's B operand comes from (the worker warps build the SM's band of it once per op, in NVFP4)
enum BSrc : uint32_t {
  // 【注】fc 的输入：target 的 aux hidden states（本步已提交 token，最多 8 行），直接拷贝。
  B_AUX = 0,        // fc: the target's aux hidden states of the step's tokens
  // 【注】RMSNorm(x)：x 是 fp32 残差流 [8][K]；第 0 层是 query 块的 embedding 行。用于 kernel projection（a_kp/m_kp）。
  B_NORM = 1,       // RMSNorm(x) (x fp32 [8][K], or the embedding rows for layer 0)
  // 【注】side-0 分组卷积作用于 RMSNorm(x)：gate_up 的输入。
  B_NORM_CONV = 2,  // the grouped conv (side 0) of RMSNorm(x)
  // 【注】qkv 的输入：行 0-7 = B_NORM_CONV（query 块），行 8-15 = hidden_norm(fc 输出)（已提交 token 的上下文行，产生要写入 KV cache 的 K/V）。
  B_QKV = 3,        // rows 0..7 B_NORM_CONV, rows 8..15 hidden_norm(fc output) of the committed tokens
  // 【注】直接拷贝一个 bf16 [8][K] 激活：attention 输出（给 o_proj）或 MLP 的 silu(gate)*up（给 down）。
  B_COPY = 4,       // a bf16 [8][K] activation as is (attention output, the MLP's silu * up)
  // 【注】7 个 mask 位置的 final norm：给 selector 的 hidden projection（sel_proj）。
  B_FINAL = 5,      // the final norm of the 7 mask positions (the selector's hidden projection)
  // 【注】同样是 7 个 mask 位置的 final norm，但给 LM head：直接整块拷贝 OP_QUANT 事先量化好的镜像（e[1]）。
  B_FP4 = 6,        // the final norm of the 7 mask positions (the LM head): OP_QUANT's image (e[1]) copied whole
};
// 【注】finisher：一个 tile 的最后一个 split-K 部分负责把总和做"收尾"处理。各种收尾方式：
// what the finisher of a tile (the last of its split-K parts) does with the tile's sums
enum Epi : uint32_t {
  // 【注】E_BF16：输出 bf16 [b 的行][n_out]。（sel_proj 用）
  E_BF16 = 0,    // bf16 out [rows of b][n_out]
  // 【注】E_FC：fc 输出（bf16）及其每 token 的平方和（给后面的 hidden_norm）。
  E_FC = 1,      // the fc output (bf16) and its sums of squares
  // 【注】E_QKV：各部分的和直接累加进本次 launch 奇偶半区的 [槽][tile][列][128 行]（fp32，每槽两个部分），没有 finisher；
  // 【注】由 attention item 把各槽相加、做 q/k norm、RoPE 并存储。
  E_QKV = 2,     // the parts' sums added into the launch's parity [slot][tile][column][128 rows] (fp32, two parts per
                 // slot), no finisher: the attention items sum the slots, norm, rope and store them
  // 【注】E_RESID：对投影输出做 side-1 卷积再加残差（fp32），并累加其平方和（供下一个 RMSNorm）。o_proj 和 down 用。
  E_RESID = 3,   // the side-1 conv of the output plus the residual (fp32) and its sums of squares
  // 【注】E_SILU：成对 tile（前 64 行 gate、后 64 行 up）的 silu(gate)*up（bf16）。gate_up 用。
  E_SILU = 4,    // silu(gate) * up of a paired tile (bf16)
  // 【注】E_LOGITS：LM head 的 bf16 logits 并入本 SM 每个位置的 running top-16。
  E_LOGITS = 5,  // bf16 logits into the SM's running top-16 per position
  // 【注】E_COEF：kernel projection 的和写入其输出行（fp32，本次 launch 的奇偶半区）。
  E_COEF = 6,    // the kernel projection's sums into its output rows (fp32, the launch's parity)
};

// 【注】"band op" 的 Instr::slot 标志位（大 op 按 K 分成若干 band，各 band 在一部分 SM 上做 stream-K），与 schedule.py 的 BAND_SLOT 一致。
constexpr uint32_t BAND_SLOT = 1u << 15;  // Instr::slot of a band op (schedule.py BAND_SLOT)

// 【注】一条指令 32 字节，由 schedule.py 打包（INSTR 格式）。每个 CTA 的指令列表是 instrs[sm_off[cta] .. sm_off[cta+1])，所有角色都遍历同一份。
struct alignas(16) Instr {  // 32 bytes (schedule.py INSTR)
  // 【注】op = 操作码；desc = 描述符表下标（a.descs[desc]，GemvDesc / AttnDesc / SelectDesc 都是 256 字节，共用一张表）。
  uint16_t op, desc;
  // 【注】dep = 开始前要等待的依赖计数器下标；done = 完成后要 +1 的计数器下标；0xffff 表示没有。
  uint16_t dep, done;  // the counter this instruction waits on / counts (0xffff: none)
  // 【注】GEMV：本指令负责的 stage 范围 [r0, r1)，stage 编号 = M tile × kbw + K chunk 偏移（chunk 变化最快）；其他 op：item 范围。
  uint32_t r0, r1;     // GEMV: stage range [r0, r1) of the band's (M tile, K chunk), chunk fastest; others: items
  // 【注】GEMV：本 band 的 K chunk 范围 [kb0, kb0 + kbw)。
  uint16_t kb0, kbw;   // GEMV: the band's K chunks [kb0, kb0 + kbw)
  // 【注】本指令在其 op 内的序号（例如 E_LOGITS 用它定位本 SM 的 top-16 列表写到哪里）。
  uint16_t tile;       // this instruction's index within its op
  // 【注】GEMV：B 操作数的第二个依赖（计数器下标 + 1，0 表示无）。例如 qkv 还依赖 fc 的输出。
  uint16_t aux;        // GEMV: a second dependency of the B operand (counter + 1, 0: none)
  // 【注】F_* 标志位。
  uint32_t flags;      // F_*
  // 【注】F_XN 的写方：写完归一化行后要 +1 的计数器下标 + 1。
  uint16_t xn;         // F_XN writers: the counter + 1 their workers count on once the normed rows are written
  // 【注】GEMV：其各部分在 tile 中的累加槽；band op 则是 BAND_SLOT | band 数 << 8 | 本 band 号，真正的槽号去 tile 表里查。
  uint16_t slot;       // GEMV: its parts' accumulator slot in their tiles (schedule.py: a tile's two consecutive
                       // parts' one; a band op: BAND_SLOT | band count << 8 | its band, the slot in the tile table)
};
// 【注】编译期确认 Instr 正好 32 字节，与 Python 端一致。
static_assert(sizeof(Instr) == 32, "Instr layout");
// 【注】F_NOGATE：权重无需等待本 SM 上一个 GEMV 的 release 就开始流式加载（不走"生产者闸门"）。目前只有 lm_head 用。
// GEMV: its weights stream without waiting for the release of the SM's previous GEMV (the producer gate)
constexpr uint32_t F_NOGATE = 1;
// 【注】F_XN：kernel projection 的 SM 顺带把它算出的归一化行（bf16）写到 b[3]，并 release 计数器 xn-1；
// 【注】后续的两阶段 GEMV 在第一阶段等该计数器完成后从 b[0] 拷贝这些行到自己的暂存区——避免重复计算 RMSNorm。
// GEMV: a kernel projection's SM that writes its chunks' normed rows (bf16, b[3]) and releases counter xn - 1, or a
// two-phase GEMV whose first phase copies them (b[0]) into its staging once that counter completes
constexpr uint32_t F_XN = 2;

// 【注】一个 stage 对应的 (M tile, K chunk)。
// a GEMV stage's M tile and K chunk
struct StageAt {
  uint32_t mt, kc;
};
// 【注】stage st → M tile = st / kbw，K chunk = kb0 + st % kbw。
__device__ __forceinline__ StageAt stage_at(const Instr& in, uint32_t st) { return {st / in.kbw, in.kb0 + st % in.kbw}; }
// 【注】stage 的 B tile 在 B 缓冲中的槽号：范围内不同 chunk 按首次使用顺序编号（槽 i = stage r0+i 的 chunk）。
// a stage's B tile in the SM's B buffer: the range's distinct chunks in first-use order (slot i: chunk of stage r0 + i)
__device__ __forceinline__ uint32_t b_slot(const Instr& in, uint32_t st) { return (st - in.r0) % in.kbw; }

// 【注】所有角色处理一条指令的 stage 时使用的统一顺序：先 r0 处的不完整 tile，再以 r1 结尾的不完整 tile，最后是中间完整的 tile。
// 【注】这样最后一段一定是完整 tile（如果有的话），足够长，epilogue 可以在它执行期间完成前面短段的跨 SM 归约；B 槽仍按槽序首次使用。
// The order every role processes an instruction's stages in: the partial tile at r0, the partial tile ending at r1,
// then the whole tiles between. Its last segment is then a whole tile (if it has one), long enough for the epilogue
// to finish the shorter segments' reductions meanwhile; the B slots are still first used in slot order.
struct StageOrder {
  // 【注】三段：[r0, a1)、[b0, r1)、[a1, b0)。
  uint32_t r0, a1, b0, r1;  // positions: [r0, a1), then [b0, r1), then [a1, b0)
  // 【注】a1 = r0 所在 tile 的结尾（或 r1，取小）；b0 = r1 所在 tile 的开头（至少为 a1）。
  __device__ __forceinline__ explicit StageOrder(const Instr& in)
      : r0(in.r0), a1(min(in.r1, (in.r0 / in.kbw + 1) * in.kbw)), b0(0), r1(in.r1) {
    b0 = max(a1, in.r1 / in.kbw * in.kbw);
  }
  __device__ __forceinline__ uint32_t len() const { return r1 - r0; }
  // the stage at position k
  // 【注】第 k 个位置对应的 stage：依次落在三段里。
  __device__ __forceinline__ uint32_t at(uint32_t k) const {
    const uint32_t na = a1 - r0, nb = r1 - b0;
    return k < na ? r0 + k : (k < na + nb ? b0 + (k - na) : a1 + (k - na - nb));
  }
  // 【注】从位置 k 开始、同一 M tile 内（且不跨段）连续的 stage 数——即一个"segment"，对应一个累加缓冲的一次使用。
  // the stages of position k's segment (one M tile, within its run)
  __device__ __forceinline__ uint32_t seg(uint32_t k, uint32_t kbw) const {
    const uint32_t na = a1 - r0, nb = r1 - b0, st = at(k);
    const uint32_t run_end = k < na ? a1 : (k < na + nb ? r1 : b0);
    return min(run_end - st, kbw - st % kbw);
  }
};
// 【注】"无计数器"的哨兵值。
constexpr uint16_t NO_CTR = 0xffff;

// 【注】GEMV 描述符，256 字节（schedule.py GEMV 格式）。
struct GemvDesc {  // 256 bytes (schedule.py GEMV)
  // 【注】权重的 CUtensorMap 地址（TMA 用），box 128 字节 × 128 行（成对 tile 时 64 行），SW128。
  uint64_t tmap;        // CUtensorMap over the weights [rows][row bytes], box 128 B x 128 (paired: 64) rows, SW128
  // 【注】NVFP4 权重缩放因子（vLLM 的 swizzle 布局）。
  uint64_t sf;          // NVFP4: weight scales in vLLM's swizzled layout ([rows/128][K/64][32][4][4] bytes)
  // 【注】fp32 split-K 累加区 [mtiles][槽][128][n]，每次 launch 之间保持为 0（最后一个部分读完后清零）。
  uint64_t acc;         // fp32 split-K accumulator [mtiles][acc_slots<n>()][128][n] (zero between launches)
  // 【注】每个 tile 已到达的部分数（uint32），同样在 launch 之间保持为 0。
  uint64_t tile_ctr;    // uint32 [mtiles]: parts arrived (zero between launches)
  // 【注】每个 tile 的 split-K 部分数 | 使用的槽数 << 8；后面接 band op 的槽表。
  uint64_t tile_parts;  // uint16 [mtiles]: split-K parts of each tile | its accumulator's slots in use << 8; then a
                        // band op's slot table uint8 [mtiles][bands][2] (by a part's band, whether it starts mid-tile)
  // 【注】B 源的张量指针（按 BT_* 下标），以及 finisher 的张量指针（按 ET_* 或各 finisher 约定）。
  uint64_t b[8];        // the B source's tensors (by bsrc)
  uint64_t e[8];        // the finisher's tensors (by epi)
  // 【注】K = 输入维度；rows = 输出行数；mtiles/kchunks = M、K 方向块数；kind；n = B 行数（8/16）；paired = gate/up 成对；bsrc/epi；layer = 层号。
  uint32_t K, rows, mtiles, kchunks, kind, n, paired, bsrc, epi, layer;
  // 【注】E_BF16：输出的行数（token 数）。
  uint32_t n_out;       // E_BF16: rows of the output (tokens)
  // 【注】E_RESID：残差来源：0 = embedding 行（第 0 层），1 = fp32 缓冲舍入成 bf16，2 = fp32 缓冲本身。
  uint32_t resid;       // E_RESID: the residual is 0 the embedding rows, 1 bf16(fp32 buffer), 2 the fp32 buffer
  // 【注】NVFP4：GEMM 的 alpha = 1 / (权重全局缩放 × gs)，乘到累加和上还原真实值。
  float alpha;          // NVFP4: the GEMM's alpha (1 / (the weights' global scale * gs))
  // 【注】NVFP4：输入（激活）的全局缩放（乘子）。
  float gs;             // NVFP4: the input's global scale (multiplier)
  // 【注】B_NORM*：第 0 层时 x 用 query 块的 embedding 行，而不是 b[0]。
  uint32_t xemb;        // B_NORM*: x is the query block's embedding rows (layer 0) instead of b[0]
  // 【注】E_RESID：Inductor 是否把 c0*o 融合进卷积的加法（MLP 侧是，attention 侧先舍入），用于逐位复刻。
  uint32_t conv_fma;    // E_RESID: Inductor fuses c0 * o into the conv's add (the MLP's), else rounds it (attention's)
  // 【注】本 op 的 B tile 在 B 缓冲中的字节偏移和第一个 B 槽屏障号：若本 op 的 B 是在前一个 op 运行期间准备的，就避开前一个 op 的 tile。
  uint32_t b_off;       // the op's B tiles' offset in the B buffer (bytes) and their first B slot barrier: an op whose
  uint32_t b_slot0;     // B is prepared during the previous op keeps clear of that op's tiles
  // 【注】B 缩放因子在 B 缓冲中的偏移（两个平面）。
  uint32_t sfb_off;     // the B scales' offset in the B buffer (its two planes, sfb_plane)
  // 【注】两阶段操作数的暂存区（bf16 [chunk 位置][8 行][256]）：存放归一化后的行，等卷积系数到了再做卷积。
  uint32_t stg_off;     // a two-phase operand's staging (bf16 [chunk position][QB rows][CHUNK_K]): its normed rows
  // 【注】B 缩放的平面步长。
  uint32_t sfb_plane;   // the B scales' plane stride
  // 【注】一阶段构造的输入暂存：低 20 位是偏移，高 12 位是每批 chunk 数。
  uint32_t ist;         // the B build's input staging: offset (bits 0..19), chunks per batch (20..31)
};
// 【注】编译期确认 GemvDesc 正好 256 字节。
static_assert(sizeof(GemvDesc) == 256, "GemvDesc layout");
// 【注】GemvDesc.b[] / e[] 中各张量的下标约定（不同 B 源、不同 finisher 复用同一下标，含义随 bsrc/epi 变化）。
// the GemvDesc tensors the draft's roles read: b[] by the B source, e[] by the finisher (or the op)
// 【注】x：输入行（fp32 [8][K]）；或 B_COPY 的 bf16 激活；或 F_XN 的归一化行。
constexpr int BT_X = 0;        // x: the input rows (fp32 [QB][K]), B_COPY's bf16 activation, F_XN's normed rows
// 【注】x 的平方和（定点，[2 个奇偶][8]）。
constexpr int BT_SSQ = 1;      // x's sums of squares (fixed point, [2][QB])
// 【注】RMSNorm 的权重。
constexpr int BT_NORM_W = 2;   // the RMSNorm's weight
// 【注】B_NORM 带 F_XN 时：归一化行的输出位置（bf16 [8][HID]）。
constexpr int BT_XN_OUT = 3;   // B_NORM with F_XN: its normed rows out (bf16 [QB][HID])
// 【注】两阶段操作数：卷积系数（kernel projection 的和）。与 BT_XN_OUT 同为 3，但用于不同的 op。
constexpr int BT_COEF = 3;     // a two-phase operand's conv coefficients (the kernel projection's sums)
// 【注】两阶段操作数：静态 base 卷积核（bf16 [2][HID]，side 0 的两个 tap）。
constexpr int BT_BASE = 4;     // a two-phase operand's base conv kernel (bf16 [2][HID])
// 【注】B_QKV：fc 输出（已提交 token 的上下文行）。
constexpr int BT_CTX = 5;      // B_QKV: the fc output (the committed tokens' context rows)
// 【注】B_QKV：hidden_norm 的权重。
constexpr int BT_CTX_W = 6;    // B_QKV: hidden_norm's weight
// 【注】B_QKV：fc 输出的平方和。
constexpr int BT_CTX_SSQ = 7;  // B_QKV: the fc output's sums of squares
// 【注】E_LOGITS：各 SM 排好序的 top-16 列表输出位置。
constexpr int ET_PARTS = 0;    // E_LOGITS: the SMs' sorted top-16 lists
// 【注】LM head 的 B 操作数镜像：OP_QUANT 的输出，也是 B_FP4 的来源。
constexpr int ET_IMAGE = 1;    // the LM head's B operand image: OP_QUANT's output, B_FP4's source

// 【注】每次 launch 的参数：vLLM 本步的设备张量（指针）和提议的输出。host 每步把它打包成 int64 数组传入。
// ---- the per-launch arguments: vLLM's device tensors of the step and the proposal's outputs ----
struct StepArgs {
  // 【注】target 的 5 层 aux hidden，各为 [n_ctx][HID]（行步长 aux_stride）；n_ctx = 本步 target 处理的 token 数。
  const __nv_bfloat16* aux[NAUX];  // [n_ctx][HID] each (row stride aux_stride)
  uint32_t aux_stride, n_ctx;
  // 【注】本步 target token 的位置 [n_ctx]。
  const int64_t* positions;        // [n_ctx]: the step's target tokens' positions
  // 【注】被拒绝的 token 数（verify 后）：有效上下文 = n_ctx - num_rejected。
  const int32_t* num_rejected;     // [1]
  // 【注】本步采样的 token 数。
  const int32_t* num_sampled;      // [1]
  // 【注】本请求的状态槽下标。
  const int64_t* idx_mapping;      // [1]: the request's state slot
  // 【注】每个请求最后采样的 token。
  const int64_t* last_sampled;     // [max_reqs][1]
  // 【注】（prefill 场景）下一个 prefill token：num_sampled 为 0 时用它作 anchor（见 dk_finish.cuh 的 step_state）。
  const int32_t* next_prefill;     // [max_reqs][1]
  // 【注】采样种子与温度（selector 的 Gumbel-max walk 用）。
  const int64_t* seeds;            // [max_reqs]
  const float* temperature;        // [max_reqs]
  // 【注】draft KV cache 的 block table（本请求那一行）。
  const int32_t* block_table;      // the draft's KV cache group row [blocks]
  // 【注】输出：draft token [nstep]。
  int64_t* draft_tokens;           // out [nstep]
  // 【注】输入/输出：稀疏 draft logits [max_reqs][nstep][vocab]：除了缓存的候选位置，其余都是 -inf。
  float* draft_logits;             // in / out [max_reqs][nstep][vocab]: -inf but the cached candidates
  // 【注】输入/输出：缓存的候选 id，下一次提议用来清掉上一次写过的 logits 位置。
  int64_t* cached_cand;            // in / out [max_reqs][nstep][TOPK]
  // 【注】输出：selector 实际走到的那一行分数（每步 16 个）。
  float* sel_scores;               // out [max_reqs][nstep][TOPK]: the realized selector rows
  // 【注】anchor 从哪里取：bonus_row=0 时取 last_sampled[req]（vLLM 的请求状态）；bonus_row=1 时 last_sampled 是本步采样结果行，
  // 【注】anchor 取其第 num_sampled-1 项（fused 在 target megakernel 里、由 host kernel 自带 sampler 时用）。
  uint32_t bonus_row, pad;         // the anchor: last_sampled[req] (vLLM's request state), or 1: last_sampled is the
                                   // step's sampled row and the anchor its entry num_sampled - 1 (a host's sampler)
};

// 【注】模型常量表：kernel 直接寻址的常量张量。
struct Tables {  // the model's constant tensors the kernel addresses directly
  // 【注】embedding 表 [vocab][HID]（target 的）。
  const __nv_bfloat16* embed;      // [vocab][HID] (the target's)
  // 【注】RoPE 的 cos|sin 表 [max_pos][128]（bf16）。
  const __nv_bfloat16* cos_sin;    // [max_pos][HDIM]: cos | sin (bf16)
  // 【注】selector 的 predecessor codebook [vocab][256]：前一个 token 的向量。
  const __nv_bfloat16* pred_cb;    // [vocab][RANK]
  // 【注】selector 的 successor codebook [vocab][256]：候选 token 的向量。
  const __nv_bfloat16* succ_cb;    // [vocab][RANK]
  // 【注】词表大小、mask token id、最大长度、KV block 大小、滑动窗口左侧长度、FlashInfer top-k 的分块大小（用于复刻其平局次序）。
  uint32_t vocab, mask_token, max_model_len, kv_block, window_left, topk_chunk;
  uint32_t max_reqs;
  // 【注】每次提议的 draft 数：query 块实际是 nstep+1 个 token（其余行作 padding）。
  uint32_t nstep;      // drafts per proposal (the engine's num_speculative_tokens): the block is nstep + 1 tokens
};

// 【注】一次 launch 的全部参数（dk_main 把它拷进 shared memory 供所有角色使用）。
struct DkArgs {
  // 【注】所有 CTA 的指令拼接成的数组。
  const Instr* instrs;
  // 【注】[nsm + 1]：第 i 个 CTA 的指令范围是 [sm_off[i], sm_off[i+1])。
  const uint32_t* sm_off;     // [nsm + 1]: each CTA's instruction range
  // 【注】256 字节描述符表。
  const GemvDesc* descs;      // 256-byte descriptors (GemvDesc or another op's)
  // 【注】跨 CTA 依赖计数器数组。
  uint32_t* counters;
  // 【注】每个计数器每次 launch 应收到的到达次数；目标值 = (epoch+1) × 该值。
  const uint32_t* ctr_count;  // arrivals that complete each counter per launch
  // 【注】epoch[0] = 当前 launch 序号；epoch[1] = 已读取 epoch 的 CTA 数（累计，用于最后推进 epoch）。
  uint32_t* epoch;            // [0] epoch, [1] CTAs that have read it
  // 【注】需要清零的平方和缓冲的"下一个奇偶半区"。
  long long* ssq_zero;        // the sums-of-squares buffers' next-parity halves to zero: [n][2][QB] (fixed point)
  uint32_t n_ssq;
  // 【注】诊断：每个 SM 每个角色当前在执行的指令（+1），卡死时可以看到停在哪。
  uint32_t* progress;         // [nsm][NROLE]: each role's current instruction (+1), for hang diagnosis
  // 【注】剖析：每个指令内部的 globaltimer 时间戳（为空则关闭）。
  uint64_t* tstamp;           // [nsm][NROLE][MAX_INSTR + 1][NSUB] globaltimer within each instruction (null: off)
  StepArgs step;
  Tables tab;
};

}  // namespace dk
