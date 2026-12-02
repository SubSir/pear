// 【注】本文件定义 megakernel 每个解码步共用的三样东西：
// 【注】1) Instr：一条"指令"。host 端 schedule.py 把一个解码步拆成很多小任务，按 SM 排成指令表；
// 【注】常驻 kernel（mk_main，每个 SM 一个 CTA）在循环里逐条取指令执行，相当于在 GPU 上跑一个小解释器。
// 【注】2) step record（步记录）：host 每次 launch 前填好的一块 int32 数组，告诉 kernel 这一步的输入 token、位置、
// 【注】paged KV cache 的 block table、Gated DeltaNet 状态槽等。kernel 只读它，不改它。
// 【注】3) OP_BOOK：在 GPU 上直接写 vLLM V2 model runner 的输入缓冲（book_inputs），省掉 host 端准备输入。
// The decode step's instruction, its record (the device buffer the host fills before each launch: the input tokens,
// positions, paged KV cache blocks and Gated DeltaNet state slots), and OP_BOOK, which writes the V2 runner's inputs.
#pragma once
// (after the checkpoint format's csrc/common.cuh, which every includer includes first)

// 【注】mk：整个 megakernel 的命名空间（nvfp4 与 bf16 两个版本都 include 本文件）。
namespace mk {

// 【注】Instr：一条 32 字节的指令，字段与 schedule.py 的 INSTR = struct.Struct("<4H6I") 一一对应。
// 【注】alignas(16)：保证可用两次 16 字节向量 load 读入一条指令。
struct alignas(16) Instr {  // 32 bytes (schedule.py INSTR)
  // 【注】op：操作码（megakernel.cu 的 OP_GEMV / OP_ATTN / OP_ATTN_COMBINE / OP_BOOK ...）。
  // 【注】desc：描述符下标，指向 a.descs[] 里一个 256 字节的 OpDesc（或 AttnDesc / BookDesc 等同大小的变体），
  // 【注】里面放这类操作的权重指针、形状、scale 等"静态"参数。
  uint16_t op, desc;
  // 【注】dep / done：全局"依赖计数器"数组的下标。跨 SM 的数据依赖靠计数器表达，而不是靠 kernel 边界：
  // 【注】执行前等计数器 dep 达到目标值（common.cuh wait_counter），执行完给计数器 done 加 1（red_release_add）。
  // 【注】值为 INSTR_NO_CTR 表示不等待 / 不计数。
  uint16_t dep, done;  // the counters this instruction waits on / counts (INSTR_NO_CTR: none)
  // 【注】r0, r1：工作范围。GEMV 指令处理 [r0, r1) 这一段 (M tile, 128 字节 K 分块) 二维空间里的 stage；
  // 【注】其它操作把 r0 当作自己的 item 号（例如注意力：r0 = kv 头 * n_splits + split）。
  uint32_t r0, r1;     // GEMV: stage range [r0, r1) of the op's (M tile, 128-byte K chunk) space; other ops: their item
  // 【注】tile：本指令在该操作全部 n_inst 条指令里的序号。
  uint32_t tile;       // this instruction's index among the op's n_inst
  // 【注】aux：按操作解释的辅助位。GEMV：预热 / TMEM 停放槽 / 节流等（megakernel.cu AUX_*）；
  // 【注】注意力：KV block 清零计数器下标 + 1（0 表示无）；采样器：其 rank。
  uint32_t aux;        // per op: GEMV warm-up / park slots / pacing; attention: its zeroing counter; sampler: its ranks
  // 【注】pr0, pr1：GEMV 开了 AUX_SPLIT 时，同一 cluster 里另一个 CTA（CTA pair）那条指令的 stage 范围。
  uint32_t pr0, pr1;   // GEMV with AUX_SPLIT: the stage range of the other CTA's instruction of the op (its CTA pair)
};
// 【注】编译期检查：结构体必须正好 32 字节，否则与 host 打包格式不一致。
static_assert(sizeof(Instr) == 32, "Instr layout");
// 【注】"没有计数器"的哨兵值，与 schedule.py 的 NO_CTR 相同。
constexpr uint16_t INSTR_NO_CTR = 0xffff;  // Instr::dep / done: no counter

// 【注】StepRecWord：步记录里各字段的 int32 下标（字偏移）。host 端 step.py 用同样的常量写入。
// 【注】uint64 字段占两个相邻 int32（低位在前），必须从偶数下标开始以便 8 字节对齐读取。
// the record's int32 words
enum StepRecWord : int {
  // 【注】SR_FLAGS：标志位（REC_FLAG_*）。置位时输入 token / 位置不在记录里，而在 SR_TOK_PTR / SR_POS_PTR 指向的显存里。
  SR_FLAGS = 0,      // REC_FLAG_*: the input tokens at SR_TOK_PTR instead of SR_TOK, the position at SR_POS_PTR
  // 【注】SR_TOK：只有 1 行 token 且 token 由 host 写入时的那个 token id。
  SR_TOK = 1,
  // 【注】SR_TOK_PTR：显存里 int32 token 数组的地址（TOKEN_ON_DEVICE 时使用，每行一个 token）。
  SR_TOK_PTR = 2,    // [2, 3] uint64
  // 【注】SR_POS：新 token 的位置（= 它之前已有的 token 数）。异步调度时它只是上界，真值见 SR_POS_PTR。
  SR_POS = 4,        // the new token's position (tokens before it)
  // 【注】SR_MPOS：M-RoPE（多模态旋转位置编码）t / h / w 三段各自的位置；attention.cuh 用 (SR_MPOS[sec] - SR_POS) 作为差值。
  SR_MPOS = 5,       // [5, 6, 7] M-RoPE positions of the (t, h, w) sections
  // 【注】SR_SEQ_LEN：本步要关注的 token 总数（含新 token）。（在本仓库的 .cu/.cuh/.py 中未搜到读取它的地方，推测为保留字段）
  SR_SEQ_LEN = 8,    // tokens attended to, the new one included
  // 【注】SR_NMB：block table 的条目数（manager block 数）。（同样未搜到读取处，推测为保留字段）
  SR_NMB = 9,        // attention block-table entries (manager blocks)
  // 【注】SR_RNG：采样器这一步的随机计数器（step.py 写入步数），与 SR_SEED 一起生成可复现的随机数。
  SR_RNG = 10,       // [10, 11] uint64: the sampler's counter for this step
  // 【注】SR_SEED：采样随机种子。
  SR_SEED = 12,      // [12, 13] uint64
  // 【注】SR_NZERO：本步新分配、需要先清零的 KV block 个数（对应 vLLM 的 KVBlockZeroer），由 OP_ZERO 使用。
  SR_NZERO = 14,     // newly allocated blocks to zero in the attention layers' caches (vLLM's KVBlockZeroer)
  // 【注】SR_NTOK：本步的 token 行数 T（1..NT，NT = 8）。投机解码 verify 时 T = 1 个真实 token + 若干 draft token。
  // 【注】第 t 行的 token 为 SR_TOK（T = 1）或 SR_TOK_PTR[t]，位置为 SR_POS + t。
  SR_NTOK = 15,      // the step's token rows T (1..NT): tokens SR_TOK (T = 1) or SR_TOK_PTR[0..T), positions SR_POS + t
  // 【注】SR_MAMBA：Gated DeltaNet 第 g 组的状态槽号（读旧状态的槽、写新状态的槽）。（未在 csrc 中搜到按此名读取，推测保留）
  SR_MAMBA = 16,     // [16 + 2g, 17 + 2g]: Gated DeltaNet group g's state slots: read (prior block), write (current)
  // 【注】SR_ZERO_IDS：要清零的 block id，最多 8 个（下标 24..31）。
  SR_ZERO_IDS = 24,  // [24, 32): their block ids
  // 【注】SR_GDNT：OP_GDNT（Gated DeltaNet 线性注意力）这一步专用的参数字，格式见 gdn_t.cuh 的 GdnStepWord。
  SR_GDNT = 32,      // [32, 80): OP_GDNT's step words (gdn_t.cuh GdnStepWord: GS_BT + 2 GS_MAX_GROUPS)
  // 【注】SR_POS_PTR：显存里一个 int32 的地址，即 V2 runner 的 num_computed_tokens[row]。
  // 【注】异步调度时 host 在发射本步时还不知道上一步 verify 接受了几个 token，所以真实起始位置只能在 GPU 上读。
  SR_POS_PTR = 80,   // [80, 81] uint64 (REC_FLAG_POS_ON_DEVICE): the step's first position, an int32 on the device:
                     // the V2 runner's num_computed_tokens[row] (asynchronous scheduling: SR_POS is an upper bound)
  // 【注】SR_ATT_BT：每个注意力 KV cache 组 g 的 block table 行在显存中的地址（int32 kernel block id 数组）。
  // 【注】下标 82..95 共 7 组（step.py: MAX_ATT_GROUPS = (SR_SS - SR_ATT_BT) // 2）。
  SR_ATT_BT = 82,    // [82 + 2g, 83 + 2g] uint64: attention KV cache group g's block-table row on the device (int32
                     // kernel-block ids: the V2 runner's block_tables[g].gpu[row])
  // 【注】SR_SS：投机采样器（spec_sample.cuh）这一步的参数字。
  SR_SS = 96,        // [96, 108): the spec sampler's step words (spec_sample.cuh SsStepWord)
  // 【注】SR_BK：OP_BOOK / OP_PREV 用的 4 个字（见下面 BookWord）。
  SR_BK = 108,       // [108, 112): the step's inputs written by the launch (BookWord)
  // 【注】SR_BT：从这里开始是 host 拷贝过来的 block table（manager block id），只在单组的合成测试步里使用。
  // 【注】SR_BT 之前的部分叫"记录头"（header），它会作为 launch 参数传入（见下面 RecParam）。
  SR_BT = 112,       // the attention layers' block table (manager block ids, host-copied: the one-group synthetic step)
};
// 【注】BookWord：SR_BK 起的 4 个字。
// 【注】BK_REQ：该请求在 V2 请求状态表里的行号；BK_ON：OP_BOOK 是否要写本步输入；
// 【注】BK_PREV：上一次 launch 的步还剩哪些收尾工作（按位打包，见下）；BK_SEQ：OP_PREV 写到 host 环形缓冲槽的标志值。
// SR_BK words: the request's row of V2's request states, whether OP_BOOK writes the step's inputs, what is left to
// apply of the prior launched step (BK_PREV), and the flag value OP_PREV stores to that step's host ring slot (BK_SEQ)
enum BookWord : int { BK_REQ = 0, BK_ON = 1, BK_PREV = 2, BK_SEQ = 3 };
// 【注】BK_PREV 的位布局：
// 【注】bit 0 PREV_OUT：要把上一步输出拷到 host 环形缓冲；bit 1 PREV_POST：要补做 V2 的 post_update；
// 【注】bit 2-3 环形槽号；bit 4-7 上一步的行数 T；bit 8-31 请求行号。下面的常量就是这些位的掩码和移位量。
// BK_PREV's fields: bit 0 PREV_OUT (its outputs into the host ring), bit 1 PREV_POST (V2's post_update), bits 2-3 its
// ring slot, bits 4-7 its rows T, bits 8-31 its request's row
constexpr uint32_t PREV_OUT = 1u, PREV_POST = 2u;
constexpr uint32_t PREV_SLOT_SHIFT = 2, PREV_SLOT_MASK = 3u, PREV_T_SHIFT = 4, PREV_T_MASK = 15u, PREV_REQ_SHIFT = 8;
// 【注】SR_FLAGS 的两个位：1 = 输入 token 在显存（TOKEN_ON_DEVICE），2 = 起始位置在显存（POS_ON_DEVICE）。
constexpr int REC_FLAG_TOKEN_ON_DEVICE = 1, REC_FLAG_POS_ON_DEVICE = 2;  // SR_FLAGS bits

// 【注】为什么要把记录头当 launch 参数：kernel 参数随 launch 命令一起送到 GPU，
// 【注】省掉一次 host→device 拷贝（拷贝引擎在上一个 kernel 和本次 launch 之间多一跳延迟）。
// The record's header (words < SR_BT) is a launch argument, copied by mk_main into each CTA's rec_sh before any read:
// no host-to-device copy (a copy-engine hop between the prior kernel and the launch) precedes the step. The words from
// SR_BT on (the block table) stay in the device record.
// 【注】RecParam：记录头（SR_BT 个 int32 = 448 字节），作为 __grid_constant__ 参数传给 mk_main。
struct RecParam {
  int32_t w[SR_BT];
};
// 【注】rec_sh：每个 CTA 的共享内存里一份记录头副本。mk_main 开头由前 SR_BT 个线程填好（来自 RecParam 或显存记录），
// 【注】之后所有对记录头的读取都走这里，比读全局内存快得多。
__shared__ __align__(16) int32_t rec_sh[SR_BT];

// a record word: the header's from rec_sh, the rest from the device record (rec_sh by a volatile load, read where used:
// a non-volatile one is hoisted out of the prologue warps' instruction loop into long-lived registers, and that or an
// asm load makes the 56-register roles spill)
// 【注】rec_i32：读记录的第 w 个 int32。
__device__ __forceinline__ int32_t rec_i32(const int32_t* rec, int w) {
  // 【注】记录头：从 rec_sh 做 volatile 读。volatile 防止编译器把读取提到循环外长期占寄存器（会导致寄存器紧张的角色溢出）。
  if (w < SR_BT) return *reinterpret_cast<const volatile int32_t*>(rec_sh + w);
  // 【注】其余部分（block table）：从显存 rec + w 读。
  int32_t v;
  // 【注】ld.global.nc：经只读（non-coherent，纹理/L1）路径的全局读；记录在 kernel 运行期间不被改写，所以可以这样读。
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(rec + w));
  return v;
}
// 【注】rec_u64：读记录头里一个 uint64（地址类字段），w 必须是偶数，保证 rec_sh + w 8 字节对齐。
// a uint64 word of the header (w even: 8-byte aligned in rec_sh)
__device__ __forceinline__ uint64_t rec_u64(int w) {
  return *reinterpret_cast<const volatile uint64_t*>(rec_sh + w);
}
// 【注】rec_pos：本步第一个 token 的位置。POS_ON_DEVICE 时解引用 SR_POS_PTR 指向的设备 int32（volatile：每次都真读），
// 【注】否则用 host 写的 SR_POS。
// the step's first position: the device's (POS_ON_DEVICE) or the host's
__device__ __forceinline__ int32_t rec_pos(const int32_t* rec) {
  if (rec_i32(rec, SR_FLAGS) & REC_FLAG_POS_ON_DEVICE)
    return *reinterpret_cast<const volatile int32_t*>(rec_u64(SR_POS_PTR));
  return rec_i32(rec, SR_POS);
}
// 【注】rec_att_bt：KV cache 组 g 的 block table 行（设备指针，元素为 kernel block id）。
// attention KV cache group g's block-table row (kernel-block ids) on the device
__device__ __forceinline__ const int32_t* rec_att_bt(const int32_t* rec, int g) {
  return reinterpret_cast<const int32_t*>(rec_u64(SR_ATT_BT + 2 * g));
}
// 【注】rec_token：第 t 行的输入 token。TOKEN_ON_DEVICE 时从 SR_TOK_PTR 指向的设备数组读第 t 个，否则用 SR_TOK。
// 【注】（设备数组即 vLLM 的 input_ids；异步调度时它由上一步采样结果回填，teacher forcing 的调用方也可能改写它）
// the input token of row t: written by the host (one row), or a device tensor's (vLLM's input ids: async scheduling's
// fed-back tokens, which a teacher-forcing caller may have overwritten)
__device__ __forceinline__ int32_t rec_token(const int32_t* rec, uint32_t t) {
  if (rec_i32(rec, SR_FLAGS) & REC_FLAG_TOKEN_ON_DEVICE) {
    const int32_t* p = reinterpret_cast<const int32_t*>(rec_u64(SR_TOK_PTR));
    return *reinterpret_cast<const volatile int32_t*>(p + t);
  }
  return rec_i32(rec, SR_TOK);
}

// 【注】BookDesc：OP_BOOK 的描述符，与 OpDesc 一样 256 字节（schedule.py BOOK）。
// 【注】里面全是 V2 model runner 各个张量的设备地址：本步输入从哪来、写到哪去。
// OP_BOOK's descriptor (an OpDesc's 256 bytes, schedule.py BOOK): the V2 runner's tensors the step's inputs come from
// and go to
struct BookDesc {
  // 【注】rec：步记录的设备地址。
  uint64_t rec;
  // 【注】本步的输入缓冲：input_ids(int32)、positions(int64)、seq_lens(int32)、is_padding(bool)。
  uint64_t input_ids, positions, seq_lens, is_padding;  // the input buffers: int32, int64, int32, bool
  // 【注】请求状态：last_sampled[R]（每个请求最后采样出的 token）、draft_tokens[R][draft_stride]（draft 提议的 token）、
  // 【注】num_computed[R]（已计算的 token 数）。R = 请求行数。
  uint64_t last_sampled, draft_tokens, num_computed;    // request states: int64 [R], int64 [R][draft_stride], int32 [R]
  // 【注】block table：bt_src[g] 是 runner 自己的表基址，bt_dst[g] 是本步输入用的表基址，bt_stride[g] 是行跨度，
  // 【注】num_blocks[g][req] 是该请求在组 g 的 block 数。
  uint64_t bt_src, bt_dst, bt_stride, num_blocks;       // per KV cache group g: the tables' bases (uint64 [G]: the
                                                        // runner's, the inputs'), row strides (int64 [G]), blocks per
                                                        // request (int32 [G][num_blocks_stride])
  // 【注】投机采样器的环形缓冲（RING 个槽）：sampled[RING][nt] 采样结果，num_sampled[RING] 采出个数，num_rejected[RING] 被拒数。
  uint64_t sampled, num_sampled, num_rejected;          // the spec sampler's ring: int64 [RING][nt], int32 [RING]
  // 【注】draft_stride：draft_tokens 的行跨度；groups：KV cache 组数；num_blocks_stride：num_blocks 的行跨度；nt：环形槽每槽行数。
  uint32_t draft_stride, groups, num_blocks_stride, nt;
  // 【注】pad：补齐到 256 字节。
  uint32_t pad[30];
};
static_assert(sizeof(BookDesc) == 256, "BookDesc layout");

// 【注】book_inputs：由 SM 0 的 prologue warp（nth 个线程，pt 为线程号）在本步最开始执行，代替 V2 的 prepare_inputs 与
// 【注】gather_block_tables，为一个已过 prompt 阶段的请求写本步输入：
// 【注】input_ids = [上一步最后采样的 token, draft token 1..T-1]，positions = nc + t，seq_len = nc + T，
// 【注】不做 padding，block table 行拷到输入表第 0 行。__noinline__ 让这段代码不内联进 mk_main（减小主循环代码体积）。
// OP_BOOK (the prologue warps of SM 0, nth threads, first; T: the step's rows): what V2's prepare_inputs and
// gather_block_tables write for one request past its prompt (ids: its last sampled token, then its drafts; positions,
// seq_len, no padding, its block-table rows into row 0 of the inputs'); not inlined, so its code stays out of mk_main
__device__ __noinline__ void book_inputs(const BookDesc& d, uint32_t T, int pt, int nth, int bar) {
  // 【注】从记录取请求行号 req 与上一步的收尾位 w。
  const int32_t* rec = reinterpret_cast<const int32_t*>(d.rec);
  const int req = rec_i32(rec, SR_BK + BK_REQ);
  const uint32_t w = (uint32_t)rec_i32(rec, SR_BK + BK_PREV);
  // 【注】PREV_POST 情况：上一次 launch 的 post_update 还没在 host 上做（异步调度），这里补上：
  // 【注】从其环形槽读出"最后采样的 token"和"被拒绝数"，算出新的已计算 token 数；
  // 【注】写回请求状态必须等所有线程都读完旧值之后（下面的 named_sync）。
  // PREV_POST: the prior launched step's post_update, not applied yet: its last sampled token and computed tokens
  // (its rows less the rejected) from its ring slot, written into the states once every thread has read them (bar)
  // 【注】解出 BK_PREV 的字段：r = 环形槽号，Tp = 上一步行数。
  const bool post_pending = (w & PREV_POST) != 0u;
  const int64_t r = (w >> PREV_SLOT_SHIFT) & PREV_SLOT_MASK, Tp = (w >> PREV_T_SHIFT) & PREV_T_MASK;
  // 【注】先把所有 load 都发出去（互不依赖，可并行在途），再做计算，减少串行的访存往返。
  // (every load first, in parallel: the slot's count and its rows' tokens beside the states)
  // 【注】nc：该请求已计算 token 数（旧值）。
  int32_t nc = reinterpret_cast<const int32_t*>(d.num_computed)[req];
  // 【注】ns：上一步采样出的 token 个数（推测：被接受的 draft 数 + 1 个修正/bonus token）；rej：被拒绝的 draft 数。
  const int32_t ns = post_pending ? reinterpret_cast<const int32_t*>(d.num_sampled)[r] : 0;
  const int32_t rej = post_pending ? reinterpret_cast<const int32_t*>(d.num_rejected)[r] : 0;
  // 【注】每个线程 pt（pt < Tp）读环形槽第 pt 个采样 token；线程 0 另外读 last_sampled（没有待补 post_update 时用它）。
  const int64_t ring_token = post_pending && pt < Tp ? reinterpret_cast<const int64_t*>(d.sampled)[r * d.nt + pt] : 0;
  const int64_t last_token = pt == 0 ? reinterpret_cast<const int64_t*>(d.last_sampled)[req] : 0;
  // 【注】上一步的 Tp 行里有 rej 行被拒，所以已计算数增加 Tp - rej。
  nc += post_pending ? (int32_t)Tp - rej : 0;
  // 【注】last_row：持有"最后一个采样 token"的线程号（第 ns-1 行）。
  const int last_row = ns > 0 ? ns - 1 : 0;  // (the thread holding the last sampled token)
  // 【注】input_ids[0] = 上一步最后采样的 token（来自环形槽或 last_sampled）。
  if (pt == last_row) reinterpret_cast<int32_t*>(d.input_ids)[0] = (int32_t)(ns > 0 ? ring_token : last_token);
  // 【注】线程 0 写 seq_len = nc + T；其它线程 pt（1 <= pt < T）写 input_ids[pt] = 第 pt-1 个 draft token。
  if (pt == 0) {
    reinterpret_cast<int32_t*>(d.seq_lens)[0] = nc + (int32_t)T;
  } else if (pt < (int)T) {
    const int64_t* drafts = reinterpret_cast<const int64_t*>(d.draft_tokens) + (int64_t)req * d.draft_stride;
    reinterpret_cast<int32_t*>(d.input_ids)[pt] = (int32_t)drafts[pt - 1];
  }
  // 【注】每行写 position = nc + pt，is_padding = false。
  if (pt < (int)T) {
    reinterpret_cast<int64_t*>(d.positions)[pt] = (int64_t)nc + pt;
    reinterpret_cast<bool*>(d.is_padding)[pt] = false;
  }
  // 【注】把每个 KV cache 组的 block table 行从 runner 的表（src）拷到输入表（dst）的第 0 行，nth 个线程按跨步分摊。
  const uint64_t* src = reinterpret_cast<const uint64_t*>(d.bt_src);
  const uint64_t* dst = reinterpret_cast<const uint64_t*>(d.bt_dst);
  const int64_t* stride = reinterpret_cast<const int64_t*>(d.bt_stride);
  const int32_t* nb = reinterpret_cast<const int32_t*>(d.num_blocks);
  // 【注】#pragma unroll 1：不展开循环（组数是运行时值，展开只增加代码体积）。
#pragma unroll 1
  for (uint32_t g = 0; g < d.groups; g++) {
    const int n = nb[(size_t)g * d.num_blocks_stride + req];
    const int32_t* row = reinterpret_cast<const int32_t*>(src[g]) + (int64_t)req * stride[g];
    int32_t* out = reinterpret_cast<int32_t*>(dst[g]);
#pragma unroll 1
    for (int j = pt; j < n; j += nth) out[j] = row[j];
  }
  // 【注】写回请求状态：先 named_sync（所有线程读完 nc / last_sampled），再由对应线程写 last_sampled 与 num_computed。
  // 【注】post_pending 来自记录，对所有线程相同，所以每个线程都会走到这个 barrier，不会死锁。
  if (post_pending) {  // (post_pending is the record's: every thread reaches the barrier)
    named_sync(bar, nth);
    if (pt == last_row && ns > 0) reinterpret_cast<int64_t*>(d.last_sampled)[req] = ring_token;
    if (pt == 0) reinterpret_cast<int32_t*>(d.num_computed)[req] = nc;
  }
}

}  // namespace mk
