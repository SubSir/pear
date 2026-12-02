// 【注】本文件实现 Qwen3.5/3.8 全注意力层的"注意力核心"（qkv 投影之后、o_proj 之前的部分），作为两种 megakernel 指令：
// 【注】OP_ATTN：split-KV（FlashDecoding 式）注意力。每个 item = (一个 kv 头, KV 序列的一段 split)，在一个 SM 上用 tcgen05
// 【注】Tensor Core 算 S = QK^T、online softmax、O += PV，输出未归一化的部分结果 o 以及每行的 m（最大值）和 l（指数和）。
// 【注】OP_ATTN_COMBINE：把同一行在所有 split 上的部分结果合并成最终注意力输出，乘上门控 sigmoid(gate)，量化成 o_proj 的 FP8 输入。
// 【注】解码时每步只有 T <= 8 个 query token，query 维度太小喂不满 GPU，所以改为沿 KV 序列切分并行，最后再合并（split-K / FlashDecoding）。
// 【注】一个 item 内分工（megakernel.cu 的 warp 角色）：W_PROD（warp 4）发 TMA 把 KV 页搬进共享内存环形缓冲；W_MMA（warp 5）发 MMA；
// 【注】8 个 prologue warp（warp 8..15，NPRO = 256 线程）写新 token 的 k/v、准备 Q、做 softmax、写出部分结果。
// Full-attention core of a step of T <= ATT_NT tokens (Qwen3.5: 24 query heads, 4 KV heads of 256) on vLLM's paged
// bf16 KV cache, as megakernel instructions: OP_ATTN, a split-KV flash attention on the tensor cores, and
// OP_ATTN_COMBINE, the splits' merge into the o_proj's FP8 operand.
#pragma once
#include "common.cuh"
#include "../../common/csrc/step.cuh"

// 【注】mk：megakernel 的命名空间。
namespace mk {

// 【注】模型形状：24 个 query 头、4 个 kv 头、头维度 256。GQA（分组查询注意力）：每 ATT_G = 6 个 query 头共享一个 kv 头。
constexpr int ATT_HQ = 24, ATT_HKV = 4, ATT_D = 256, ATT_G = ATT_HQ / ATT_HKV;
// 【注】ATT_NT：每步 token 数上限（投机解码 verify：1 个真实 token + 最多 7 个 draft token）。
constexpr int ATT_NT = 8;                              // tokens per step at most
// 【注】ATT_ROWS：一个 kv 头对应的 query 行数上限 = 6 头 x 8 token = 48。这些行作为 MMA 的 M 维（M = 128，只用前 48 行的位置）。
constexpr int ATT_ROWS = ATT_G * ATT_NT;               // query rows per kv head at most
// 【注】qkv 投影每个 token 的输出布局：先是 24 个 query 头各自的 [q 256 | gate 256]（Qwen3.5 的门控注意力），
// 【注】然后 4 个 kv 头的 k（偏移 ATT_KOFF = 12288），再 4 个 kv 头的 v（偏移 ATT_VOFF = 13312），总计 ATT_QKV = 14336 个值。
constexpr int ATT_KOFF = ATT_HQ * 2 * ATT_D;           // 12288: k in the qkv projection (q|gate per head before it)
constexpr int ATT_VOFF = ATT_KOFF + ATT_HKV * ATT_D;   // 13312
constexpr int ATT_QKV = ATT_VOFF + ATT_HKV * ATT_D;    // 14336: the projection's outputs per token
// 【注】ATT_OUT：注意力输出每 token 6144 维（24 头 x 256），即 o_proj 的输入维度 K。
constexpr int ATT_OUT = ATT_HQ * ATT_D;                // 6144: the attention's output per token (the o_proj's K)
// 【注】页（page）：本文件处理 KV 的粒度是 64 个 token 一页。一页的 k|v 共 64 x 1024 字节 = 64 KB，分 4 个 16 KB 的 stage 装入共享内存。
// 【注】vLLM 的 KV cache 物理块（kernel block）为 64 或 32 token，所以一页是 1 个或 2 个 kernel block。
constexpr int ATT_PAGE = 64;                           // tokens per page (4 ring stages): 1 or 2 kernel blocks
// 【注】ATT_SLOTS：一页占 4 个 stage：stage 0/1 = k 的前/后 128 维，stage 2/3 = v 的前/后 128 维。
constexpr uint32_t ATT_SLOTS = 4;                      // ring stages per page
// 【注】扩展 stage：除了和 GEMV 共用的 NST 个环形 stage，注意力还借用 B 缓冲区（GEMV 的 B 操作数区，注意力期间空闲）
// 【注】再开 ATT_XS = 5 个 16 KB stage，加深流水。item 的第 k 个 stage：k % (NST + ATT_XS) < NST 时用环形 stage，否则用扩展 stage。
// 【注】扩展槽若完全位于 query 行槽下方，只需等之前指令的 MMA 结束（AB_XB）；否则它与 query 行槽重叠，须等 Q 已搬进 TMEM（AB_Q）。
// extension stages: ATT_XS more 16 KB stages, slot e at xb + e * ATT_SLOT (the B buffers' region, the last reaching
// into the staging buffer); one below the query rows' slots streams once the earlier MMAs are done (AB_XB), any other
// once Q is in TMEM (AB_Q). An item's stage k is the ring's when k % (NST + ATT_XS) < NST, else an extension stage's
constexpr uint32_t ATT_XS = 5;
// 【注】ATT_SLOT：每个 stage 16 KB = 两个 TMA box。
constexpr uint32_t ATT_SLOT = 16384;                   // bytes per page stage: two boxes
// 【注】ATT_BOX：一个 TMA box = 64 个 key x 128 字节（即 64 个 bf16 维度），按 128 字节 swizzle 排布。
constexpr uint32_t ATT_BOX = 8192;                     // one TMA box: 64 keys x 128 bytes
// 【注】ATT_PO_BLOCK：部分输出 o 的一个块 = [8 token][64 维] bf16 = 1 KB。
constexpr uint32_t ATT_PO_BLOCK = ATT_NT * 64 * 2;    // a partial block: [NT tokens][64 dims] bf16 (1 KB)
// 【注】TMEM 列分配（共 512 列，每列 128 lane x 32 位）：O 累加器占列 0..255（256 维 fp32）；
// 【注】S（分数）双缓冲占列 256..383（每页 64 个 key x fp32 = 64 列，两份）；Q 占列 384..511（256 个 bf16 维度，2 个一列 = 128 列）。
constexpr uint32_t ATT_T_O = 0, ATT_T_S = 256, ATT_T_Q = 384;  // TMEM columns
// 【注】惰性重缩放（FlashAttention-4 的技巧）：online softmax 本应在每次行最大值变大时把 O 和 l 乘 2^(m_old - m_new)；
// 【注】这里只有当最大值增长超过 8（以 2 为底，即 256 倍）时才真正重缩放，否则继续用旧最大值，省掉大部分 TMEM 读写。
// 【注】最终 O / l 仍正确，因为 O 和 l 始终相对同一个参考最大值。
constexpr float ATT_RESCALE = 8.0f;                    // O is rescaled once a row's max grows by more (base 2)
// 【注】ATT_MAX_SPLITS：每个 kv 头最多 40 个 split（schedule.py：n_splits = SM 数 / 4，每个 SM 一个 item）。
constexpr int ATT_MAX_SPLITS = 40;                     // splits per kv head at most (schedule.py; the combine's blocks)
// 【注】ATT_BAR_PRO：prologue warp 的命名屏障号 1（与 megakernel.cu 的 BAR_PRO 一致）。
constexpr int ATT_BAR_PRO = 1;                         // the prologue warps' named barrier (megakernel.cu BAR_PRO)
// 【注】query 行的暂存：每行 256 个 fp32（1 KB）由 cp.async 拷进共享内存的槽（每槽 ATT_QSLOT 字节），再原地做 norm/RoPE 变成 bf16。
// 【注】槽区紧贴在 rope 行（stg + ATT_RT_OFF）下方：T <= 4 时在 staging 缓冲内，T = 8 时向下伸进 B 缓冲区。
// the query rows' fp32 sums, copied by cp.async (one round trip) into slots of ATT_QSLOT bytes, normed in place; the
// slots end at the rope rows (stg + ATT_RT_OFF): in the staging buffer at T <= 4, into the B buffers' region at T = 8
// 【注】ATT_QSLOT = 1040：比 1 KB 多 16 字节，让相邻行错开 bank，TMEM 拷入时按行读不冲突。
constexpr uint32_t ATT_QSLOT = 1024 + 16;              // (padded: conflict-free row reads by the TMEM copy)

// 【注】item 在 staging 缓冲 stg 中的暂存区偏移：rope 行 [8][64] fp32（2 KB）、q/k norm 权重（1 KB）、softmax 交换区。
// the item's smem scratch (stg offsets): rope rows [NT][64] fp32, the norm weights, the softmax exchange
constexpr uint32_t ATT_RT_OFF = 27648, ATT_NW_OFF = 29696, ATT_XM_OFF = 30720;
// 【注】softmax 交换区布局（float）：每页的半页最大值 [页奇偶 2][lane 四分区 4][半页 2][32 lane]，
// 【注】随后 ATT_XM_L 处是每行 l 的半页部分 [四分区 4][32 lane]。
// the softmax exchange at ATT_XM_OFF (floats): the page maxima [2 page parities][4 quadrants][2 halves][32 lanes], then
// the rows' l halves [4 quadrants][32 lanes] at ATT_XM_L
constexpr uint32_t ATT_XM_L = 2 * 4 * 2 * 32, ATT_XM_FLOATS = ATT_XM_L + 4 * 32;
// 【注】query 行槽的排布：第 r 行放在槽 (r % 4) * stride + r / 4。这样 r % 4 相同（落在同一 TMEM lane 四分区）的行连续存放。
// 【注】attn_q_stride：每个四分区的槽数 = ceil(6T / 4)；attn_q_bytes：全部槽占用的字节数。
// the query rows' slots per lane quadrant (row r at slot (r % 4) * stride + r / 4), their bytes below stg + ATT_RT_OFF
__device__ __forceinline__ uint32_t attn_q_stride(int T) { return ((uint32_t)(ATT_G * T) + 3) / 4; }
__device__ __forceinline__ uint32_t attn_q_bytes(int T) { return 4 * attn_q_stride(T) * ATT_QSLOT; }
// 【注】tcgen05 kind::f16 的 32 位指令描述符（idesc），bf16 x bf16 → fp32，M = 128。位域：bit 4-5 D 格式（1 = f32），
// 【注】bit 7-9 A 格式（1 = bf16），bit 10-12 B 格式（1 = bf16），bit 16 B 是否 MN-major，bit 17-22 = N/8，bit 24-28 = M/16。
// 【注】ATT_ID_QK：S = Q K^T，N = 64（一页 64 个 key），B = K 为 K-major（每个 key 的 256 维连续存放）。
// 【注】ATT_ID_PV：O += P V，N = 128（一次 128 维），B = V 为 MN-major（V 按 [key][维度] 存，维度方向即 N 方向连续）。
// kind::f16 instruction descriptors (bf16 x bf16 -> f32, M = 128): S = Q K^T (N 64, K-major keys), O += P V (N 128, V
// MN-major)
constexpr uint32_t ATT_ID_QK = (1u << 4) | (1u << 7) | (1u << 10) | ((64u >> 3) << 17) | ((128u >> 4) << 24);
constexpr uint32_t ATT_ID_PV = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((128u >> 3) << 17) | ((128u >> 4) << 24);

// 【注】AttnDesc：OP_ATTN / OP_ATTN_COMBINE 共用的 256 字节描述符（schedule.py ATTN 打包）。
struct AttnDesc {  // an OpDesc's 256 bytes for OP_ATTN / OP_ATTN_COMBINE (schedule.py ATTN)
  // 【注】kv：该层的 paged KV cache（bf16），形状 [kernel block][kv 头][64 token][k 256 | v 256]，每个 (token, 头) 一行 1024 字节。
  // 【注】paged KV cache：vLLM 把 KV cache 切成固定大小的物理块，每个请求用 block table 记录"第 i 个逻辑块 → 哪个物理块"，
  // 【注】所以一个序列的 KV 在显存里不连续，读取前要先查表。
  uint64_t kv;          // the layer's bf16 KV cache [kernel blocks][kv heads][64 tokens][k 256 | v 256]
  // 【注】tmap：TMA tensor map，把 kv 看成 [kernel block 数 x 4 x 64 行][1024 字节] 的二维数组，box = 128 字节 x 64 行，SW128 swizzle。
  uint64_t tmap;        // TMA map over kv as [kernel blocks * kv heads * 64 rows][1024 bytes], box 128 B x 64, SW128
  // 【注】q_norm / k_norm 的权重（GemmaRMSNorm 风格，实际乘 1 + w）。
  uint64_t qn_w, kn_w;  // q_norm / k_norm weights (bf16 [256], applied as 1 + w)
  // 【注】cos_sin：RoPE 表，bf16 [位置][64]：前 32 个是 cos，后 32 个是 sin（旋转维度 64，32 个频率）。
  uint64_t cos_sin;     // bf16 [positions][64]: cos 0..31, sin 32..63
  // 【注】po：各 split 的部分输出 o（bf16），按块 [query 头][维度四分之一][split] 排，每块 ATT_PO_BLOCK 字节。
  uint64_t po;          // the splits' partial o (bf16): blocks [query head][quarter][split] of ATT_PO_BLOCK bytes
  // 【注】act：o_proj 的 FP8 输入 [NT][ATT_OUT]（实际为 o_proj B 操作数的分块布局，见 attn_combine 末尾）。
  uint64_t act;         // the o_proj's FP8 operand [NT][ATT_OUT]
  // 【注】rec：步记录的设备地址（step.cuh）。
  uint64_t rec;         // the step record
  // 【注】scale_log2 = softmax 缩放系数 x log2(e)（用 2 为底的指数代替 e 为底）；eps：q/k norm 的 eps；
  // 【注】s_in：o_proj 的 FP8 输入静态 scale（量化时除以它）；f3：未使用（schedule.py 传 0.0）。
  float scale_log2, eps, s_in, f3;  // softmax scale * log2(e); q/k norm eps; the o_proj's input scale
  // 【注】src：qkv 投影那条 GEMV 的 desc 下标（从它取累加器地址与 alpha）。
  uint32_t src;         // the qkv projection's desc
  // 【注】n_splits：每个 kv 头的 split 数。
  uint32_t n_splits;    // splits per kv head
  // 【注】kb_per_mb：每个 block table 条目（vLLM 的 manager block）包含几个 kernel block。
  uint32_t kb_per_mb;   // kernel blocks per block-table entry
  // 【注】M-RoPE 交错分段：旋转下标 i 满足 i % 3 == 1 且 i < 3*sec1 的用 h 段位置，i % 3 == 2 且 i < 3*sec2 的用 w 段位置，其余用 t 段。
  uint32_t sec1, sec2;  // M-RoPE interleaving: section h at i % 3 == 1, i < 3 * sec1; w at i % 3 == 2, i < 3 * sec2
  // 【注】group：本层所属的注意力 KV cache 组，用于从记录里取 block table 行（rec_att_bt）。
  uint32_t group;       // the layer's attention KV cache group: its block-table row in the record (rec_att_bt)
  // 【注】trace：未使用（为 null）。
  uint64_t trace;       // (unused: null)
  // 【注】ml：各 split 的 m、l（fp32），形状 [query 头][split][NT][2]。
  uint64_t ml;          // the splits' m, l (fp32) [query head][split][NT][2]
  // 【注】kb_shift：log2(每个 kernel block 的 token 数)：6（64 token）或 5（32 token，一页两个 block）。
  uint32_t kb_shift;    // log2 of the cache's kernel block tokens: 6 (64-token blocks) or 5 (32: two per page)
  // 【注】pad：补齐到 256 字节。
  uint32_t pad[33];
};
static_assert(sizeof(AttnDesc) == 256, "AttnDesc layout");

// 【注】每个 CTA 的注意力状态放在共享内存的命名空间级变量里：地址是编译期常量（立即数），不需要寄存器长期保存指针。
// 【注】AttBar：att_bar 数组中各 mbarrier 的下标及含义（谁 arrive、谁等待）。
// The CTA's attention state in smem (namespace scope: addresses are immediates, no register is live across the roles'
// instruction loops): the mbarriers, the producer's gate and each role's counters
enum AttBar : int {
  // 【注】AB_Q：Q 已写入 TMEM。8 个 prologue warp 各 arrive 一次；MMA warp 与 producer 等待。
  AB_Q = 0,    // Q in TMEM (the 8 prologue warps)
  // 【注】AB_S[2]：第 b 个 S 缓冲已算完（MMA warp 的 tcgen05.commit）。softmax warp 等待。
  AB_S = 1,    // [2] S_b complete (MMA commit)
  // 【注】AB_P[2]：第 b 个缓冲的 P（softmax 概率）已写进 TMEM（8 个 prologue warp arrive）。MMA warp 等待后发 PV。
  AB_P = 3,    // [2] P_b in TMEM (the 8 prologue warps)
  // 【注】AB_PV[2]：第 b 页的 P V 已算完（commit）。softmax 重缩放 O 前要等上一页的 PV 完成。
  AB_PV = 5,   // [2] P_b V complete (MMA commit)
  // 【注】AB_O：本 item 的所有 MMA 完成（commit），prologue 等它后读出 O。
  AB_O = 7,    // every MMA of the item complete (MMA commit)
  // 【注】AB_OT：O 已被读出、TMEM 可以交给后续指令（prologue 的 0 号线程 arrive，MMA warp 等待）。
  AB_OT = 8,   // O read: TMEM free (the prologue's thread 0, after its barrier)
  // 【注】AB_C：combine 的 bulk 拷贝（部分输出块）已到达。
  AB_C = 9,    // the combine's bulk copy of its partial blocks
  // 【注】AB_QS：未使用（query 行改为 cp.async 拷入，见 attn_split）。
  AB_QS = 10,  // (unused: the query rows come by cp.async, attn_split)
  // 【注】AB_XF[ATT_XS]：扩展 stage 已装满（TMA 完成）。
  AB_XF = 11,                    // [ATT_XS] an extension stage landed (TMA)
  // 【注】AB_XE[ATT_XS]：扩展 stage 已被消费（MMA commit），可以再装。
  AB_XE = AB_XF + (int)ATT_XS,   // [ATT_XS] an extension stage consumed (MMA commit)
  // 【注】AB_XB：B 缓冲区空闲（MMA warp 在本 item 开始时发的一个 commit，跟踪它之前所有指令的 MMA）。
  AB_XB = AB_XE + (int)ATT_XS,   // the B buffers' region free (a commit behind the earlier instructions' MMAs)
  AB_N = AB_XB + 1,
};
// 【注】att_bar：上述 mbarrier。
__shared__ uint64_t att_bar[AB_N];
// 【注】att_kvw：本 SM 上已"把本步新 token 的 k、v 写进 cache"的注意力指令数（prologue 写，producer 读；volatile 共享变量）。
__shared__ volatile uint32_t att_kvw;  // attention instructions whose prologue has written the step's k, v (this SM)
// 【注】att_rel：本 SM 上已被 prologue 发布（计数器的 release 已做完）的注意力指令数。
// 【注】producer 等它追上后才发下一条指令的加载：release 会等本 SM 在途的加载，若先发加载，release 就要排在它们后面。
// attention instructions released by the prologue (its counter's release fence done): the producer issues the next
// instruction's loads only then, so that the fence does not wait behind them
__shared__ volatile uint32_t att_rel;
// 【注】att_cnt：各角色自己的计数（每个角色按相同指令序列各数一遍，从而独立算出每个 mbarrier 当前的阶段奇偶，无需互相通信）。
// per role: att_cnt's words
// 【注】producer 已处理的注意力指令数。
constexpr int AC_PROD_INSTRS = 0;   // the producer's attention instructions
// 【注】MMA warp 已处理的页数（决定 S/P 双缓冲的奇偶 b）。
constexpr int AC_MMA_PAGES = 1;     // the MMA warp's pages
// 【注】MMA warp 已处理的、有页的 item 数（决定 AB_Q / AB_O / AB_OT 等每 item 一次的屏障的奇偶）。
constexpr int AC_MMA_ITEMS = 2;     // its items with pages
// 【注】prologue 已处理的注意力指令数 / 页数 / 有页 item 数 / combine 拷贝次数。
constexpr int AC_PRO_INSTRS = 3;    // the prologue's attention instructions
constexpr int AC_PRO_PAGES = 4;     // its pages
constexpr int AC_PRO_ITEMS = 5;     // its items with pages
constexpr int AC_PRO_COMBINES = 6;  // its combine copies
// 【注】各角色已用的扩展 stage 数（producer / MMA / prologue 各一份）。
constexpr int AC_PROD_XS = 7;       // extension stages so far: the producer's
constexpr int AC_MMA_XS = 8;        // the MMA warp's
constexpr int AC_PRO_XS = 9;        // the prologue's
// 【注】producer 已处理的有页 item 数。
constexpr int AC_PROD_ITEMS = 10;   // the producer's items with pages
constexpr int ATT_CNT_WORDS = 12;
__shared__ uint32_t att_cnt[ATT_CNT_WORDS];
// 【注】attn_init：由一个线程在 CTA 开头（mk_main 里，mbarrier 初始化 fence 之前）初始化上述屏障与计数。
__device__ __forceinline__ void attn_init() {  // (one thread, before the CTA's barrier-init fence)
  // 【注】AB_Q 与 AB_P 每阶段需要 8 次 arrive（8 个 prologue warp 各一次），其余屏障 1 次（一个 commit 或一个线程）。
  constexpr int PRO_WARPS = 8;  // AB_Q's and AB_P's arrivals: the prologue warps'
  mbar_init(&att_bar[AB_Q], PRO_WARPS);
  for (int b = 0; b < 2; b++) {
    mbar_init(&att_bar[AB_S + b], 1);
    mbar_init(&att_bar[AB_P + b], PRO_WARPS);
    mbar_init(&att_bar[AB_PV + b], 1);
  }
  mbar_init(&att_bar[AB_O], 1);
  mbar_init(&att_bar[AB_OT], 1);
  mbar_init(&att_bar[AB_C], 1);
  mbar_init(&att_bar[AB_QS], 1);
  mbar_init(&att_bar[AB_XB], 1);
  for (int e = 0; e < (int)ATT_XS; e++) {
    mbar_init(&att_bar[AB_XF + e], 1);
    mbar_init(&att_bar[AB_XE + e], 1);
  }
  att_kvw = 0;
  att_rel = 0;
  for (int i = 0; i < ATT_CNT_WORDS; i++) att_cnt[i] = 0;
}

// 【注】AttnStep：本步的 token 情况。T = 行数，P = 第一个新 token 的位置（异步调度时取设备上的值，见 step.cuh rec_pos），
// 【注】L = P + T = 要关注的总长度。
// the step's tokens: T, the first token's position P (the device's under asynchronous scheduling: step.cuh rec_pos),
// the attended length L = P + T
struct AttnStep {
  int32_t T, L, P;
};
// 【注】attn_step：从记录读出 T（夹到 [1, 8]）、P，算 L。
__device__ __forceinline__ AttnStep attn_step(const int32_t* rec) {
  AttnStep a;
  a.T = min(max(rec_i32(rec, SR_NTOK), 1), ATT_NT);
  a.P = rec_pos(rec);
  a.L = a.P + a.T;
  return a;
}
// 【注】attn_range：split s 负责的页区间 [pg0, pg1)。总页数 np = ceil(L / 64)，按 s 均匀切分；页数少于 split 数时有的 split 为空。
// the item's pages [pg0, pg1)
__device__ __forceinline__ void attn_range(const AttnDesc& g, const int32_t* rec, uint32_t s, uint32_t& pg0, uint32_t& pg1) {
  const uint32_t L = (uint32_t)attn_step(rec).L;
  // 【注】用 32 位算：np * n_splits 不会溢出，且避免调用 64 位除法子程序。
  const uint32_t np = (L + ATT_PAGE - 1) / ATT_PAGE;  // (32-bit: np * n_splits < 2^32; no 64-bit division routine)
  pg0 = np * s / g.n_splits;
  pg1 = np * (s + 1) / g.n_splits;
}
// 【注】（说明）desc 字段与 block table 在等依赖之前就读进寄存器：等完依赖后每次全局读都是关键路径上的 L2 往返；
// 【注】而且屏障的 memory clobber 会让编译器在每次使用时重新加载 desc 字段。
// The desc's fields and the block table are read into registers before the item's dependency wait: after it every
// global load is an L2 round trip on the critical path, and the barriers' memory clobbers make the compiler reload a
// desc field at each use.

// 【注】attn_kb_row：逻辑 kernel block kb、kv 头 h 的第一行，在把 cache 视为 [行][1024 字节] 时的行号。
// 【注】两种查表方式：POS_ON_DEVICE（V2 runner）时直接用组 grp 的设备 block table（元素已是 kernel block id）；
// 【注】否则用 host 拷来的表（元素是 manager block id），manager block mb 内第 sub 个 kernel block = table[mb] * kbm + sub。
// the first row of logical kernel block kb (1 << kbs tokens), kv head h, in the cache viewed as [rows][1024 bytes]: its
// physical block from group grp's device row (the V2 runner's, kernel-block ids) or the host-copied table (kbm kernel
// blocks per entry)
__device__ __forceinline__ uint32_t attn_kb_row(uint32_t kbm, uint32_t grp, const int32_t* rec, uint32_t kb, uint32_t h,
                                                uint32_t kbs) {
  uint32_t pkb;
  // 【注】设备 block table：__ldg 走只读缓存读第 kb 项。
  if (rec_i32(rec, SR_FLAGS) & REC_FLAG_POS_ON_DEVICE) {
    pkb = (uint32_t)__ldg(rec_att_bt(rec, (int)grp) + kb);
  } else {
    // 【注】host 表：kb 拆成 manager block 下标 mb 与块内序号 sub。
    const uint32_t mb = kb / kbm, sub = kb % kbm;
    pkb = (uint32_t)rec_i32(rec, SR_BT + mb) * kbm + sub;
  }
  // 【注】cache 布局 [kernel block][4 个 kv 头][block 内 token]：(物理块 * 4 + h) 是 (块, 头) 编号，左移 kbs 乘以每块 token 数即首行。
  return (pkb * ATT_HKV + h) << kbs;
}
// 【注】attn_po：(query 头 qh, 维度四分之一 qd, split s) 的部分输出块地址：块按 [qh][qd][s] 排列，每块 1 KB。
// the partial block of (query head qh, quarter qd of its dims, split s), and the m, l of (query head, split, token)
__device__ __forceinline__ uint8_t* attn_po(uint8_t* po, uint32_t ns, uint32_t qh, uint32_t qd, uint32_t s) {
  return po + ((size_t)(qh * 4 + qd) * ns + s) * ATT_PO_BLOCK;
}
// 【注】attn_ml：(query 头, split, token) 的 (m, l) 两个 float 的地址。
__device__ __forceinline__ float* attn_ml(float* ml, uint32_t ns, uint32_t qh, uint32_t s, uint32_t t) {
  return ml + ((size_t)(qh * ns + s) * ATT_NT + t) * 2;
}
// 【注】attn_ring_at：从环位置 cc 往后第 k 个位置的槽号与阶段奇偶（每绕环一圈奇偶翻转一次）。
// slot and phase of the ring position k past cc
__device__ __forceinline__ void attn_ring_at(const RingPos& cc, uint32_t k, uint32_t nst, uint32_t& slot, uint32_t& phase) {
  const uint32_t p = cc.slot + k;
  slot = p % nst;
  phase = cc.phase ^ ((p / nst) & 1);
}
// 【注】attn_ring_count：一个 item 的 S 个 stage 中有多少个落在环形 stage 上（其余在扩展 stage）。
// 【注】每 NS = NST + ATT_XS 个 stage 一轮，前 NST 个用环，后 ATT_XS 个用扩展。
// the item's stages of the ring and of the extension, of its S stages
template <int NST>
__device__ __forceinline__ uint32_t attn_ring_count(uint32_t S) {
  constexpr uint32_t NS = NST + ATT_XS;
  return (S / NS) * NST + min(S % NS, (uint32_t)NST);
}
// 【注】AttStage：item 第 k 个 stage 的信息：共享内存地址 p、full / empty 两个 mbarrier、要等的阶段奇偶，
// 【注】以及该槽此前是否用过（reuse：用过的话 producer 要先等它的 empty）。
// stage k of an item whose first ring position is cc and first extension stage x0 (counted per role): its smem, its
// full / empty barriers, the phase to wait on, and whether its slot has a previous use (the producer's empty wait)
struct AttStage {
  uint8_t* p;
  uint64_t* full;
  uint64_t* empty;
  uint32_t phase;
  bool reuse;
};
// 【注】attn_stage：计算 item 第 k 个 stage 的 AttStage。cc 是 item 的第一个环位置，x0 是本角色此前已用的扩展 stage 数。
template <int NST>
__device__ __forceinline__ AttStage attn_stage(const RingPos& cc, uint32_t x0, uint32_t k, uint8_t* stages, uint32_t stage_bytes,
                                               uint64_t* full, uint64_t* empty, uint8_t* xb) {
  constexpr uint32_t NS = NST + ATT_XS;
  // 【注】c = 第几轮，r = 轮内序号。
  const uint32_t c = k / NS, r = k % NS;
  AttStage a;
  // 【注】环形 stage：它是 item 的第 i 个环位置；用 attn_ring_at 算槽与奇偶。
  if (r < (uint32_t)NST) {
    const uint32_t i = c * NST + r;
    uint32_t slot;
    attn_ring_at(cc, i, NST, slot, a.phase);
    a.p = stages + slot * stage_bytes;
    a.full = &full[slot];
    a.empty = &empty[slot];
    // 【注】cc.n + i 是 kernel 开始以来该环位置的全局序号；>= NST 说明这个槽之前用过。
    a.reuse = cc.n + i >= (uint32_t)NST;
  } else {
    // 【注】扩展 stage：全局第 x 个扩展使用，槽 e = x % ATT_XS，奇偶 = 第几次绕回 (x / ATT_XS) 的奇偶。
    const uint32_t x = x0 + c * ATT_XS + (r - NST), e = x % ATT_XS;
    a.phase = (x / ATT_XS) & 1;
    a.p = xb + e * ATT_SLOT;
    a.full = &att_bar[AB_XF + e];
    a.empty = &att_bar[AB_XE + e];
    a.reuse = x >= ATT_XS;
  }
  return a;
}

// 【注】tcgen05 辅助函数（本文件专用部分）。
// ---- tcgen05 helpers ----
// 【注】attn_desc：128 字节 swizzle（SW128）共享内存矩阵的描述符。
// 【注】SW128 swizzle：每 8 行 x 128 字节为一个 1024 字节的原子块，第 r 行的第 c 个 16 字节块实际存放在第 (c ^ (r % 8)) 个位置。
// 【注】这样 Tensor Core / 线程按列读时分散到不同 bank，避免 bank 冲突；TMA 写入与 MMA 读取都按此规则，两边一致即可。
// 【注】K-major（如 S = QK^T 里的 K）：SBO = 1024（相邻 8 行组的距离），LBO 不使用；
// 【注】MN-major（如 PV 里的 V）：LBO = 沿 MN 方向下一个 64 元素块的距离，SBO = 1024（沿 K 方向 8 行）。
// a 128-byte-swizzled smem matrix: K-major (SBO 1024 = 8 rows of 128 bytes; lbo unused) or MN-major (lbo = the next
// 64-element chunk along MN; SBO 1024 = 8 rows along K)
__device__ __forceinline__ uint64_t attn_desc(uint32_t addr, uint32_t lbo) {
  constexpr uint32_t SBO_FIELD = 1024u >> 4;    // bits 32-45: the stride byte offset in 16-byte units
  constexpr uint32_t VERSION_FIELD = 1u << 14;  // bits 46-48: the descriptor version, 1
  constexpr uint32_t SW128_FIELD = 2u << 29;    // bits 61-63: the 128-byte swizzle
  constexpr uint32_t ADDR_MASK = 0x3FFFu;       // bits 0-13: the start address in 16-byte units
  constexpr uint32_t LBO_SHIFT = 16;            // bits 16-29: the leading byte offset in 16-byte units
  // 【注】高 32 位：SBO、版本号 1、swizzle 模式 2（128B）；低 32 位：起始地址/16 与 LBO/16。
  return ((uint64_t)(SBO_FIELD | VERSION_FIELD | SW128_FIELD) << 32) |
         (((addr >> 4) & ADDR_MASK) | ((lbo >> 4) << LBO_SHIFT));
}
// 【注】tc_mma_bf16_ts：bf16 MMA，A 来自 TMEM（a_tmem），B 来自共享内存描述符，D 在 TMEM；acc 为 0 时覆盖、非 0 时累加。
// 【注】本文件里 A 是 Q（算 S）或 P（算 O），两者都放在 TMEM。
__device__ __forceinline__ void tc_mma_bf16_ts(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}\n" ::"r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(acc)
      : "memory");
}
// 【注】tc_ld_x32：每线程从自己的 TMEM lane 读连续 32 列（32 个 32 位值）进寄存器；用前需 tc_wait_ld。
// 32 consecutive columns of this thread's TMEM lane (the warp's quadrant; wait with tc_wait_ld)
__device__ __forceinline__ void tc_ld_x32(uint32_t taddr, uint32_t (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,"
      "%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
        "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
        "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
        "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr)
      : "memory");
}
// 【注】tc_wait_ld：等本线程的 tcgen05.ld 完成。
__device__ __forceinline__ void tc_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
// 【注】tc_st_x32 / tc_st_x16：每线程把 32 / 16 个 32 位值写到自己 TMEM lane 的连续列；之后要 tc_wait_st 才算写完。
__device__ __forceinline__ void tc_st_x32(uint32_t taddr, const uint32_t (&r)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,"
      "%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(taddr),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]),
      "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]),
      "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]),
      "r"(r[31])
      : "memory");
}
__device__ __forceinline__ void tc_st_x16(uint32_t taddr, const uint32_t (&r)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(taddr),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]),
      "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
      : "memory");
}
// 【注】tc_wait_st：等本线程的 tcgen05.st 完成。
__device__ __forceinline__ void tc_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
// 【注】pack_bf16x2：两个 float 就近舍入成 bf16，打包进一个 32 位字（lo 在低 16 位）。
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
// 【注】exp2_approx：近似 2^x（ex2.approx.ftz）。softmax 用 2 为底：e^(s*scale) = 2^(s*scale*log2 e)，scale_log2 已含 log2 e。
__device__ __forceinline__ float exp2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// 【注】qk_rope_stage：在等 qkv 投影完成之前，先把与投影结果无关的输入放进共享内存：
// 【注】每个 token t 的 32 个旋转下标的 cos/sin（各自按 M-RoPE 段取位置，转成 float），rt[t][cos 32 | sin 32]；
// 【注】以及 q_norm、k_norm 权重 nw（bf16 [2][256]）。NPRO_T 个线程分摊，pt 为线程号。
// The inputs of qk_norm_rope that do not depend on the step's projections, staged in smem before the dependency wait:
// per token t the bf16 cos / sin of the 32 rotary indices at their sections' positions (token 0's + t) as floats,
// rt[t][c 32 | s 32], and the q_norm, k_norm weights nw (bf16 [2][256]).
template <int NPRO_T>
__device__ __forceinline__ void qk_rope_stage(const AttnDesc& g, const int32_t* rec, int T, int pt, float* rt, uint4* nw) {
  const __nv_bfloat16* cs = reinterpret_cast<const __nv_bfloat16*>(g.cos_sin);
  // 【注】p0：本步起始位置（设备值）；host_p0：host 写的 SR_POS。M-RoPE 的段位置 = p0 + (SR_MPOS[段] - host_p0) + t，
  // 【注】即把 host 算出的段位置差加到设备位置上（纯文本时三段相同，差为 0）。
  const int32_t p0 = rec_pos(rec), host_p0 = rec_i32(rec, SR_POS);  // (M-RoPE's host delta on the device position)
  // 【注】i 遍历 T x 32 个 (token, 旋转下标) 对：t = i / 32，k = i % 32。
  for (int i = pt; i < T * 32; i += NPRO_T) {
    const int t = i >> 5, k = i & 31;
    // 【注】按下标 k 判断它属于 t / h / w 哪一段（交错分配）。
    const int sec = (k % 3 == 1 && k < 3 * (int)g.sec1) ? 1 : (k % 3 == 2 && k < 3 * (int)g.sec2) ? 2 : 0;
    const size_t pos = (size_t)(p0 + (rec_i32(rec, SR_MPOS + sec) - host_p0) + t);
    rt[t * 64 + k] = __bfloat162float(cs[pos * 64 + k]);
    rt[t * 64 + 32 + k] = __bfloat162float(cs[pos * 64 + 32 + k]);
  }
  // 【注】线程 0..31 读 q_norm 权重、32..63 读 k_norm 权重，每线程 16 字节（8 个 bf16）。
  if (pt < 64) nw[pt] = __ldg(reinterpret_cast<const uint4*>(pt < 32 ? g.qn_w : g.kn_w) + (pt & 31));
}
// 【注】qk_norm_rope：对一个 256 维的头做 q_norm 或 k_norm（wsel = 0 / 1，GemmaRMSNorm），再对前 64 维做 M-RoPE，
// 【注】严格按参考实现（Inductor 编译）的运算顺序：y = (x * rsqrt(mean(x^2) + eps)) * (1 + w)，fp32 不中间舍入；
// 【注】旋转用 rotate-half 形式和 bf16 的 cos/sin；输出 bf16。由一个 warp 执行，lane l 持有第 8l..8l+7 维。
// q_norm / k_norm (wsel 0 / 1, GemmaRMSNorm) of one 256-value head and the interleaved M-RoPE of its first 64 dims, as
// the compiled baseline (inductor) computes them: x bf16, y = (x * rsqrt(sum x^2 / 256 + eps)) * (1 + w) in fp32 (not
// rounded), rotate-half with the token's bf16 cos / sin rt[64], bf16 out. One warp, lane l holds dims 8l..8l+7.
__device__ __forceinline__ void qk_norm_rope(const float (&x)[8], const float* rt, const uint4* nw, int wsel, float eps,
                                             int lane, uint32_t (&out)[4]) {
  constexpr float NORM_N = 256.0f;  // the values the norm's mean is over: the head's
  // 【注】每 lane 先算自己 8 个值的平方和，再 warp 内求和得整个头的平方和。
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
  ss = warp_sum(ss);
  // 【注】rs = 1 / sqrt(平方和/256 + eps)（用 Triton 同款近似 rsqrt）。
  const float rs = rsqrt_tri(ss / NORM_N + eps);
  // 【注】取本 lane 对应的 8 个 norm 权重（wsel 选 q 或 k 的那组）。
  const uint4 wv = nw[wsel * 32 + lane];
  const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
  // 【注】y = x * rs * (1 + w)；bf16lo / bf16hi 取打包字的低 / 高 bf16。
  float y[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i] = (x[2 * i] * rs) * (bf16lo(wu[i]) + 1.0f);
    y[2 * i + 1] = (x[2 * i + 1] * rs) * (bf16hi(wu[i]) + 1.0f);
  }
  // 【注】rotate-half：第 d 维（d < 32）与第 d+32 维配对。lane 0..3 持有 0..31 维，lane 4..7 持有 32..63 维，
  // 【注】所以和 lane ^ 4 交换即可拿到配对值。
  float p[8];
#pragma unroll
  for (int i = 0; i < 8; i++) p[i] = __shfl_xor_sync(0xffffffffu, y[i], 4);  // dims d + 32 / d - 32 for lanes 0..7
  // 【注】只有 lane 0..7（前 64 维）旋转：前半 y*cos - 配对*sin，后半 y*cos + 配对*sin；idx 是旋转下标 0..31。
  if (lane < 8) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint32_t idx = (lane & 3) * 8 + i;  // rotary index 0..31
      const float c = rt[idx], s = rt[32 + idx];
      y[i] = lane < 4 ? y[i] * c - p[i] * s : y[i] * c + p[i] * s;
    }
  }
  // 【注】8 个结果打包成 4 个 bf16x2 字。
#pragma unroll
  for (int i = 0; i < 4; i++) out[i] = pack_bf16x2(y[2 * i], y[2 * i + 1]);
}

// 【注】producer（W_PROD，warp 4）：把 item 的每一页按 4 个 stage 用 TMA 装进环形缓冲 / 扩展 stage。
// 【注】含本步新 token 的那页，要等 prologue 把新 token 的 k、v 写进 cache 之后（att_kvw 达到本指令序号）才能装。
// ---- producer (W_PROD): the item's pages into the ring, 4 stages each; the page holding the step's tokens once
// the item's prologue has written their k, v into the cache (att_kvw reaches this attention instruction's number) ----
template <int NST>
__device__ __forceinline__ void produce_attn(const Instr& in, const AttnDesc& g, uint8_t* stages, uint32_t stage_bytes,
                                             uint64_t* full, uint64_t* empty, uint8_t* xb, uint8_t* stg, RingPos& cc) {
  // 【注】seq：本条是本 SM 的第几条注意力指令；x0：此前已用的扩展 stage 数；ni：此前有页的 item 数。
  const uint32_t seq = att_cnt[AC_PROD_INSTRS] + 1, x0 = att_cnt[AC_PROD_XS], ni = att_cnt[AC_PROD_ITEMS];
  // 【注】xq：完全位于 query 行槽下方的扩展槽个数（槽 0..xq-1）。xbs = B 缓冲区字节数；query 行槽起点（相对 xb）为
  // 【注】xbs + ATT_RT_OFF - attn_q_bytes(T)，取它与 xbs 的较小者再除以槽大小，就是不与 query 槽重叠的扩展槽数。
  // the extension slots wholly in the B buffers' region below the query rows' slots: 0 .. xq - 1
  const uint32_t xbs = (uint32_t)(stg - xb);
  const uint32_t xq = min(xbs + ATT_RT_OFF - attn_q_bytes(attn_step(reinterpret_cast<const int32_t*>(g.rec)).T), xbs) / ATT_SLOT;
  __syncwarp();
  // 【注】lane 0 记下本条的序号（megakernel.cu 之后用 att_cnt[0] 与 att_rel 比较，等本条被发布）。
  if ((threadIdx.x & 31) == 0) att_cnt[AC_PROD_INSTRS] = seq;
  const int32_t* rec = reinterpret_cast<const int32_t*>(g.rec);
  // 【注】item 号 r0 = kv 头 * n_splits + split：h 为 kv 头，r0 % n_splits 为 split。
  const uint32_t h = in.r0 / g.n_splits;
  uint32_t pg0, pg1;
  attn_range(g, rec, in.r0 % g.n_splits, pg0, pg1);
  const int32_t P = attn_step(rec).P;
  const void* tmap = reinterpret_cast<const void*>(g.tmap);
  // 【注】每页的第一行：64 token 的 kernel block 时一页就是一个 block；32 token 的 block（kb2）时一页由两个 block 组成，行号 ra、rb。
  // the page's first rows: of its kernel block, or (32-token blocks, kb2) of its two
  constexpr uint32_t PAGE_SHIFT = 6;  // log2(ATT_PAGE): a kernel block of the page's tokens (kb_shift)
  constexpr int STAGE_X = 256;       // a stage's bytes of a key's 1024 (its two boxes)
  constexpr int BOX_X = 128;         // a box's
  // 【注】kb2：kernel block 比页小（32 token）。
  const uint32_t kbm = g.kb_per_mb, grp = g.group, kbs = g.kb_shift;
  const bool kb2 = kbs < PAGE_SHIFT;
  // 【注】预取：先算好第一页的行号，循环里再提前算下一页的，让 block table 的读取与本页的等待重叠。
  uint32_t ra_next = 0u, rb_next = 0u;
  if (pg0 < pg1) {
    ra_next = attn_kb_row(kbm, grp, rec, kb2 ? 2 * pg0 : pg0, h, kbs);
    if (kb2) rb_next = attn_kb_row(kbm, grp, rec, 2 * pg0 + 1, h, kbs);
  }
  for (uint32_t pg = pg0; pg < pg1; pg++) {
    const int ra = (int)ra_next, rb = (int)rb_next;
    if (pg + 1 < pg1) {  // (their loads in flight during this page's waits)
      ra_next = attn_kb_row(kbm, grp, rec, kb2 ? 2 * pg + 2 : pg + 1, h, kbs);
      if (kb2) rb_next = attn_kb_row(kbm, grp, rec, 2 * pg + 3, h, kbs);
    }
    // 【注】本页包含位置 >= P 的 token（即本步新 token）时，自旋等 prologue 写完新 k、v（att_kvw 是 volatile 共享变量）。
    if ((int32_t)((pg + 1) * ATT_PAGE) > P)
      while (att_kvw < seq) {
      }
    // 【注】一页 4 个 stage（part 0..3：k 前半、k 后半、v 前半、v 后半）。
#pragma unroll 1
    for (uint32_t part = 0; part < ATT_SLOTS; part++) {
      const uint32_t k = ATT_SLOTS * (pg - pg0) + part;
      const AttStage a = attn_stage<NST>(cc, x0, k, stages, stage_bytes, full, empty, xb);
      // 【注】k - NST < ATT_XS（无符号比较）只在 NST <= k < NST + ATT_XS 时成立，即本 item 第一次使用各扩展槽：
      // 【注】槽在 query 槽下方就等 AB_XB（之前指令的 MMA 已完成），否则等 AB_Q（Q 已搬进 TMEM，query 槽可覆盖）。奇偶 = ni & 1。
      // an extension slot's first stage in the item: once its bytes are free (below the query rows' slots: the MMAs of
      // the instructions before the item complete; else Q in TMEM)
      if (k - NST < ATT_XS) mbar_wait(&att_bar[(x0 + k - NST) % ATT_XS < xq ? AB_XB : AB_Q], ni & 1);
      // 【注】槽用过：等它上一次使用被消费（empty 屏障上一阶段，奇偶 phase ^ 1）。
      if (a.reuse) mbar_wait(a.empty, a.phase ^ 1);
      // 【注】选一个 lane：声明 full 屏障要等 16 KB，再发 TMA（L2 evict_first 策略）。
      if (elect_one()) {
        mbar_expect_tx(a.full, ATT_SLOT);
        const uint64_t pol = l2_evict_first();
        // 【注】64 token 的 block：两个 box，x 偏移 part*256 和 part*256 + 128 字节，y = 行号 ra。
        if (!kb2) {
          tma_load_2d_pol(a.p, tmap, (int)(part * STAGE_X), ra, a.full, pol);
          tma_load_2d_pol(a.p + ATT_BOX, tmap, (int)(part * STAGE_X + BOX_X), ra, a.full, pol);
        } else {  // (boxes of 32 rows: keys 0..31 from the first kernel block, 32..63 from the second)
          // 【注】32 token 的 block：tensor map 的 box 只有 32 行，所以每个 128 字节宽的半 stage 分两次装：key 0..31 来自 ra、32..63 来自 rb，
          // 【注】后者放在 +4 KB（仍是 1024 字节的整数倍，SW128 的 swizzle 相位不变）。
          tma_load_2d_pol(a.p, tmap, (int)(part * STAGE_X), ra, a.full, pol);
          tma_load_2d_pol(a.p + ATT_BOX / 2, tmap, (int)(part * STAGE_X), rb, a.full, pol);
          tma_load_2d_pol(a.p + ATT_BOX, tmap, (int)(part * STAGE_X + BOX_X), ra, a.full, pol);
          tma_load_2d_pol(a.p + ATT_BOX + ATT_BOX / 2, tmap, (int)(part * STAGE_X + BOX_X), rb, a.full, pol);
        }
      }
      __syncwarp();
    }
  }
  // 【注】item 结束：环位置前进本 item 用掉的环 stage 数，lane 0 更新扩展 stage 数与有页 item 数。
  const uint32_t S = ATT_SLOTS * (pg1 - pg0), nr = attn_ring_count<NST>(S);
  cc.advance(nr, NST);
  if ((threadIdx.x & 31) == 0) att_cnt[AC_PROD_XS] = x0 + (S - nr), att_cnt[AC_PROD_ITEMS] = ni + (S > 0 ? 1u : 0u);
  __syncwarp();
}

// 【注】MMA warp（W_MMA，warp 5）对一个 OP_ATTN item 的工作：对第 j 页（S/P 缓冲按本 SM 全部注意力页序号的奇偶交替），
// 【注】K stage 到齐后发 S = Q K^T（完成后 commit 释放 K stage），softmax warp 写好 P 后发 O += P V（释放 V stage）。
// 【注】软件流水：先发第 j 页的 QK，再发第 j-1 页的 PV，使 softmax 处理 j-1 页时 Tensor Core 同时在算第 j 页的 S。
// ---- the MMA warp's part of an OP_ATTN item: per page j (ring positions cc + 4j ..; the S / P buffer of the page's
// parity in the SM's sequence of attention pages) S = Q K^T once its K stages land (their commit frees them), and once
// the softmax warps have written P, O += P V (freeing the V stages) ----
template <int NST>
__device__ void attn_mma(const Instr& in, const AttnDesc& g, uint8_t* stages, uint32_t stage_bytes, uint64_t* full,
                         uint64_t* empty, uint8_t* xb, RingPos& cc, uint32_t tmem) {
  uint32_t pg0, pg1;
  attn_range(g, reinterpret_cast<const int32_t*>(g.rec), in.r0 % g.n_splits, pg0, pg1);
  // 【注】本 item 的页数 n；无页则什么都不做（prologue 会写空结果）。
  const uint32_t n = pg1 - pg0;
  if (n == 0) return;
  // 【注】LBO_KMAJOR：K-major 时 LBO 字段不被读取，随便填一个值。
  constexpr uint32_t LBO_KMAJOR = 16;  // (K-major keys: the leading byte offset is not read)
  // 【注】KG_BYTES：16 个 key 的 V = 16 行 x 128 字节 = 2 个 swizzle 原子块（各 8 行）。
  constexpr uint32_t KG_BYTES = 2048;  // 16 keys of V: 2 swizzle atoms of 8 rows x 128 bytes
  // 【注】np：此前的页数（S/P 缓冲奇偶基准）；ni：此前有页 item 数；x0：此前扩展 stage 数。
  const uint32_t np = att_cnt[AC_MMA_PAGES], ni = att_cnt[AC_MMA_ITEMS], x0 = att_cnt[AC_MMA_XS];
  // 【注】先发一个 commit 到 AB_XB：它会在本线程此前发出的所有 MMA（之前的 GEMV 指令）完成时到达，表示 B 缓冲区可以被扩展 stage 覆盖。
  if (elect_one()) tc_commit(&att_bar[AB_XB]);  // the B buffers' region, once the earlier MMAs complete
  __syncwarp();
  // 【注】等 Q 写入 TMEM；之后的 tcgen05 操作要排在这次等待之后（tc_fence_after）。
  mbar_wait(&att_bar[AB_Q], ni & 1);  // Q in TMEM (every earlier user of TMEM is done)
  tc_fence_after();
  // 【注】j 从 0 到 n（多一轮用来发最后一页的 PV）。
#pragma unroll 1
  for (uint32_t j = 0; j <= n; j++) {
    if (j < n) {
      // 【注】第 j 页的 K：stage 4j（k 前 128 维）与 4j+1（k 后 128 维），等它们的 full 屏障。
      const AttStage k0 = attn_stage<NST>(cc, x0, ATT_SLOTS * j, stages, stage_bytes, full, empty, xb);
      const AttStage k1 = attn_stage<NST>(cc, x0, ATT_SLOTS * j + 1, stages, stage_bytes, full, empty, xb);
      mbar_wait(k0.full, k0.phase);
      mbar_wait(k1.full, k1.phase);
      tc_fence_after();
      // 【注】b：S/P 缓冲号 = 全局页序号的奇偶。
      const uint32_t b = (np + j) & 1;
      if (elect_one()) {
        // 【注】d：S 缓冲 b 在 TMEM 中的列（256 + 64b）。
        const uint32_t a0 = smem_u32(k0.p), a1 = smem_u32(k1.p), d = tmem + ATT_T_S + 64 * b;
        // 【注】16 次 K = 16 的 MMA 覆盖 256 维：kk < 8 用 stage k0，否则 k1；stage 内 (kk>>2)&1 选两个 box 之一（每 box 64 维），
        // 【注】(kk&3)*32 是 box 内的字节偏移（16 个 bf16 = 32 字节）。A = Q 在 TMEM 的第 384 + 8kk 列（16 个 bf16 = 8 列）。
        // 【注】第一次 acc = 0 覆盖旧值，之后累加。
#pragma unroll
        for (uint32_t kk = 0; kk < 16; kk++) {  // dims 16 kk..: box kk / 4 (2 per stage), 32 bytes per k-step
          const uint32_t a = (kk < 8 ? a0 : a1) + ((kk >> 2) & 1) * ATT_BOX + (kk & 3) * 32;
          tc_mma_bf16_ts(d, tmem + ATT_T_Q + 8 * kk, attn_desc(a, LBO_KMAJOR), ATT_ID_QK, kk > 0 ? 1u : 0u);
        }
        // 【注】commit：S 完成时通知 AB_S[b]，同时释放 K 的两个 stage（empty）。
        tc_commit(&att_bar[AB_S + b]);
        tc_commit(k0.empty);
        tc_commit(k1.empty);
      }
      __syncwarp();
    }
    // 【注】第 j-1 页的 PV：等 softmax 写好 P（AB_P[b]，奇偶 = 该缓冲第几次使用的奇偶），以及 V 的两个 stage（4jj+2, 4jj+3）。
    if (j >= 1) {
      const uint32_t jj = j - 1, b = (np + jj) & 1;
      const AttStage k2 = attn_stage<NST>(cc, x0, ATT_SLOTS * jj + 2, stages, stage_bytes, full, empty, xb);
      const AttStage k3 = attn_stage<NST>(cc, x0, ATT_SLOTS * jj + 3, stages, stage_bytes, full, empty, xb);
      mbar_wait(&att_bar[AB_P + b], ((np + jj) >> 1) & 1);
      mbar_wait(k2.full, k2.phase);
      mbar_wait(k3.full, k3.phase);
      tc_fence_after();
      if (elect_one()) {
        // 【注】v0 / v1：V 的前 / 后 128 维所在 stage；pa：P 所在的 TMEM 列（即 S 缓冲 b）。
        const uint32_t v0 = smem_u32(k2.p), v1 = smem_u32(k3.p), pa = tmem + ATT_T_S + 64 * b;
        // 【注】每 16 个 key 一组（kg = 0..3）：两次 MMA 分别累加 O 的前 128 维（列 0..127，B = v0）与后 128 维（列 128..255，B = v1）。
#pragma unroll
        for (uint32_t kg = 0; kg < 4; kg++) {  // keys 16 kg..: 2 swizzle atoms of 8 keys each
          // 【注】只有 item 第一页的第一组用 acc = 0 初始化 O，其余累加。
          const uint32_t acc = (jj > 0 || kg > 0) ? 1u : 0u;  // (P: bf16 pairs in front of each softmax half's S)
          // 【注】P 的位置：softmax 每半页（32 个 key）把 bf16 的 P 打包写在该半页 S 列的前 16 列，所以 key 16kg.. 位于 pa + 32*(kg/2) + 8*(kg%2)。
          const uint32_t pk = pa + 32 * (kg >> 1) + 8 * (kg & 1);
          // 【注】B 描述符：MN-major，起始地址 = v0 + kg*2 KB（第 16kg 个 key 行），LBO = ATT_BOX（下一个 64 维在另一个 box）。
          tc_mma_bf16_ts(tmem + ATT_T_O, pk, attn_desc(v0 + kg * KG_BYTES, ATT_BOX), ATT_ID_PV, acc);
          tc_mma_bf16_ts(tmem + ATT_T_O + 128, pk, attn_desc(v1 + kg * KG_BYTES, ATT_BOX), ATT_ID_PV, acc);
        }
        // 【注】PV 完成时通知 AB_PV[b]，并释放 V 的两个 stage。
        tc_commit(&att_bar[AB_PV + b]);
        tc_commit(k2.empty);
        tc_commit(k3.empty);
      }
      __syncwarp();
    }
  }
  // 【注】全部 MMA 发完后 commit AB_O：它们全部完成时 prologue 才能读 O。
  if (elect_one()) tc_commit(&att_bar[AB_O]);
  __syncwarp();
  // 【注】等 prologue 读完 O（AB_OT），之后 TMEM 交给后续指令使用。
  mbar_wait(&att_bar[AB_OT], ni & 1);  // the softmax warps have read O: TMEM is the next instructions'
  tc_fence_after();
  // 【注】item 结束：环位置前进，lane 0 更新本角色的页数、item 数与扩展 stage 数。
  const uint32_t nr = attn_ring_count<NST>(ATT_SLOTS * n);
  cc.advance(nr, NST);
  if ((threadIdx.x & 31) == 0)
    att_cnt[AC_MMA_PAGES] = np + n, att_cnt[AC_MMA_ITEMS] = ni + 1, att_cnt[AC_MMA_XS] = x0 + ATT_SLOTS * n - nr;
  __syncwarp();
}

// 【注】attn_mask：半页 32 个分数的因果掩码：第 c 个 key（位置 tok0 + c）在 c <= vis 时对该行可见，否则置为 -inf。
// 【注】用同一套无分支的 softmax 处理所有页；位于 L 之后的陈旧 key（复用页里的旧数据）也会被这里屏蔽，在使用前就变成 -inf。
// the causal mask of a half page's 32 scores (key tok0 + c visible to the row while c <= vis): the others -inf, so that
// one select-free softmax serves every page (stale rows past L: masked too, before any use)
__device__ __forceinline__ void attn_mask(uint32_t (&sv)[32], int32_t vis) {
  constexpr uint32_t NEG_INF_BITS = 0xff800000u;  // -inf as fp32 bits
#pragma unroll
  for (int c = 0; c < 32; c++)
    if (c > vis) sv[c] = NEG_INF_BITS;
}

// 【注】OP_ATTN 中 prologue warp 的部分（kv 头 h, split s）。8 个 warp 负责：写新 token 的 k/v 进 cache、准备 Q、softmax、写出部分结果。
// 【注】stg：>= 33 KB 的共享暂存区（rope 行、norm 权重、softmax 交换区在 ATT_*_OFF，query 行槽在其下方）；
// 【注】xb：B 缓冲区（扩展 stage 用），紧接着就是 stg；cc：item 的第一个环位置，返回时已前进到 item 之后。
// 【注】qkv_acc / qkv_alpha：qkv 投影的 fp32 累加器及其反量化系数；counters / dep_target：依赖计数器及目标；zero_target：KV 块清零计数器目标。
// ---- OP_ATTN: the prologue warps' part of an item (kv head h, split s) ----
// stg: >= 33 KB of smem scratch (rope rows, norm weights, softmax exchange at ATT_*_OFF; the query rows' slots below);
// xb: the B buffers' region, followed by stg (the extension stages); cc: the item's first ring position, then past it
template <int NST, int NPRO_T>
__device__ void attn_split(const Instr& in, const AttnDesc& g, const float* qkv_acc, float qkv_alpha, const uint32_t* counters,
                           uint32_t dep_target, uint32_t zero_target, uint8_t* stages, uint32_t stage_bytes, uint64_t* full,
                           uint64_t* empty, uint8_t* stg, uint8_t* xb, int pt, RingPos& cc, uint32_t tmem) {
  // 【注】本角色的各项计数：本条序号 seq、此前页数 np、此前有页 item 数 ni、此前扩展 stage 数 x0。
  const uint32_t seq = att_cnt[AC_PRO_INSTRS] + 1, np = att_cnt[AC_PRO_PAGES], ni = att_cnt[AC_PRO_ITEMS],
                 x0 = att_cnt[AC_PRO_XS];
  const int32_t* rec = reinterpret_cast<const int32_t*>(g.rec);
  const uint32_t ns = g.n_splits;
  const uint32_t h = in.r0 / ns, s = in.r0 % ns;
  uint32_t pg0, pg1;
  attn_range(g, rec, s, pg0, pg1);
  const uint32_t n = pg1 - pg0;
  const AttnStep st = attn_step(rec);
  // 【注】T：本步 token 数；R = 6T：本 kv 头对应的 query 行数。
  const int T = st.T, R = ATT_G * T;
  // 【注】wp：本线程所在 prologue warp 号（0..7）；lane：warp 内序号；NW = 8 个 warp。
  const int wp = pt >> 5, lane = pt & 31;
  constexpr int NW = NPRO_T / 32;
  // 【注】KV_ROW_ELEMS：cache 一行 512 个 bf16（k 256 | v 256）。
  constexpr int KV_ROW_ELEMS = 512;      // a cache row's bf16 values: k 256 | v 256
  // 【注】QUAD_ROWS：每个 TMEM lane 四分区最多放 12 行（48 / 4）。
  constexpr int QUAD_ROWS = 12;          // query rows per TMEM lane quadrant at most (ATT_ROWS / 4)
  // 【注】BAR_PAIR：softmax warp 对 (q, q+4) 专用的命名屏障号 = 3 + q，每对 64 个线程。
  constexpr int BAR_PAIR = 3;            // the softmax warp pair (q, q + 4)'s named barrier: BAR_PAIR + q
  constexpr int PAIR_THREADS = 64;       // its threads
  // 【注】等依赖之前就算好：本 item 用到的 desc 字段，以及本 warp 负责的 (token, k 或 v) 对在 cache 中的行号
  // 【注】（相当于 vLLM 的 reshape_and_cache：把新 token 的 k/v 写进 paged cache）。
  // the desc's fields this item uses after the dependency, and the cache rows of the step's (token t, k or v) pairs
  // wp, wp + NW that lie in this item's pages (reshape_and_cache)
  const float eps = g.eps;
  const uint32_t kbs = g.kb_shift;
  __nv_bfloat16* const kvc = reinterpret_cast<__nv_bfloat16*>(g.kv);
  uint8_t* const pob = reinterpret_cast<uint8_t*>(g.po);
  float* const mlb = reinterpret_cast<float*>(g.ml);
  // 【注】每个 warp 负责两个对 pr = wp 与 wp + 8：token = pr / 2，pr 为奇数是 v、偶数是 k（共 2T 个对，T <= 8 时 <= 16 个）。
  // 【注】只有该 token 的位置落在本 item 的页区间内时才由本 item 写（每个新 token 只被一个 split 写一次）。
  bool in_pages[2];
  uint32_t kvrow[2];
#pragma unroll
  for (int m = 0; m < 2; m++) {
    const int pr = wp + m * NW;
    const int32_t p = st.P + (pr >> 1);
    in_pages[m] = pr < 2 * T && p >= (int32_t)(pg0 * ATT_PAGE) && p < (int32_t)(pg1 * ATT_PAGE);
    // 【注】cache 行号 = 所在 kernel block 的首行 + 块内偏移（p 的低 kbs 位）。
    kvrow[m] = in_pages[m] ? attn_kb_row(g.kb_per_mb, g.group, rec, (uint32_t)p >> kbs, h, kbs) +
                                 ((uint32_t)p & ((1u << kbs) - 1u))
                           : 0u;
  }
  // 【注】query 行槽：第 r 行在槽 (r % 4) * qst + r / 4；先 cp.async 拷入 fp32 原值（1 KB），再原地 norm 成 bf16（写在槽的前 512 字节）。
  // the query rows' slots: row r at slot (r % 4) * qst + r / 4 (a lane quadrant's rows consecutive), its fp32 sums
  // (1 KB) bulk-copied in, then normed in place to bf16 (the slot's first 512 bytes); below the rope rows
  // 【注】rt：rope 的 cos/sin 行；nw：norm 权重。在等依赖前就准备好。
  float* rt = reinterpret_cast<float*>(stg + ATT_RT_OFF);  // [NT][64]
  uint4* nw = reinterpret_cast<uint4*>(stg + ATT_NW_OFF);  // bf16 [2][256]
  qk_rope_stage<NPRO_T>(g, rec, T, pt, rt, nw);
  const uint32_t qst = attn_q_stride(T);
  uint8_t* const qsl = stg + ATT_RT_OFF - attn_q_bytes(T);
  // 【注】softmax 的分工：warp w 负责 lane 四分区 q = w % 4 的行（线程 i 对应第 4i + q 行，即 TMEM lane 32q + i），
  // 【注】以及一页 key 的第 hk = w / 4 半（key 32hk..32hk+31；它的 P 写在 S 列 32hk..32hk+15，正好在它读的 S 列前部）。
  // 【注】同一四分区的两个 warp (q, q+4) 每页通过共享内存交换各自半页的最大值（命名屏障 BAR_PAIR + q）。
  // the softmax, by every prologue warp: warp w holds the rows of lane quadrant q = w % 4 (thread i: row 4 i + q, TMEM
  // lane 32 q + i) and half k = w / 4 of a page's keys (32 k ..; their P in S columns 32 k .. 32 k + 15, in front of
  // the S columns it reads); the pair (q, q + 4) exchanges its halves' maxima per page in smem (barrier BAR_PAIR + q)
  const int q = wp & 3, hk = wp >> 2;
  const int r = 4 * lane + q;
  // 【注】has_row：该线程对应真实的 query 行（lane < 12 且 r < R）。
  const bool has_row = lane < QUAD_ROWS && r < R;
  // 【注】tl：本 warp 四分区在 TMEM 中的基址（lane 号放在地址高 16 位）。
  const uint32_t tl = tmem + ((uint32_t)(32 * q) << 16);
  float* xm = reinterpret_cast<float*>(stg + ATT_XM_OFF);  // [2 page parities][4 quadrants][2 halves][32 lanes]
  // 【注】lim：该行可见的最大 key 位置。第 r 行属于 token r / 6，位置 P + r/6，因果注意力只能看到 <= 它的 key。
  const int32_t lim = st.P + (has_row ? r / ATT_G : 0);  // keys visible to the row: <= lim
  const float sc = g.scale_log2;
  // 【注】m_run：该行当前的参考最大值（以 2 为底的已缩放分数）；l_run：本半页 key 的指数和（两半最后相加）。
  float m_run = -INFINITY, l_run = 0.f;  // (l_run: this half's keys)
  // 【注】同一段代码跑两遍（rep = 0, 1）：第一遍是"空跑"（dry run），在等 qkv 投影的时候执行，只算一个陈旧行的 norm 和第 0 页的
  // 【注】softmax，不做依赖等待、全局/槽/TMEM 写入、mbarrier 等待与 O 重缩放；目的是把这段代码提前装进指令缓存，第二遍真跑时不缺指令。
  // 【注】无页的 item 直接从 rep = 1 开始。
  // the start's code run twice from one instance: first dry, before the dependency wait while the qkv projection
  // streams (one stale row's norm, page 0's softmax on stale S; no global, slot or TMEM store, barrier or O rescale),
  // so that the real pass runs from the instruction cache
#pragma unroll 1
  for (int rep = n > 0 ? 0 : 1; rep < 2; rep++) {
    const bool is_dry_run = rep == 0;
    if (!is_dry_run) {
      // 【注】真跑：线程 0 等 qkv 投影的计数器（所有 SM 的部分和都已加完），然后 prologue 全体同步。
      if (in.dep != INSTR_NO_CTR && pt == 0) wait_counter(counters + in.dep, dep_target);
      named_sync(ATT_BAR_PRO, NPRO_T);
      if (n > 0) {
        // 【注】query 行的 fp32 部分和拷进槽：warp w 拷第 w, w+8, ... 行（正是之后由它 norm 的行）。用 cp.async 走 LSU，
        // 【注】不排在 TMA 单元里排队的 KV 加载后面；lane l 拷该行的第 l 个 32 字节（8 个 float），一次往返。
        // the query rows' fp32 sums (1 KB each) into their slots, by the warps that norm them (warp w: rows w, w + 8,
        // ..), through the LSU (cp.async: not queued behind the KV stages' bulk loads in the SM's TMA unit); lane l
        // copies the 32 bytes of each row it reads (one round trip)
#pragma unroll 1
        for (int rq = wp; rq < R; rq += NW) {
          uint8_t* slot = qsl + ((rq & 3) * qst + (rq >> 2)) * ATT_QSLOT + lane * 32;
          // 【注】源地址：token rq/6 的 qkv 输出里，query 头 h*6 + rq%6 的 q 部分（每头 [q|gate] 共 512 个值），lane 的 8 个值。
          const float* src = qkv_acc + (size_t)(rq / ATT_G) * ATT_QKV + (h * ATT_G + rq % ATT_G) * 2 * ATT_D + lane * 8;
          cp_async_16(slot, src);
          cp_async_16(slot + 16, src + 4);
        }
        // 【注】本步的新 k、v 写进 cache：先把两个对的数据都 load 进来（并行在途），再写 cache 行。
        // the step's k, v in this item's pages: loads first, then the cache rows
        float4 xa[2][2];
        const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int m = 0; m < 2; m++) {
          const int pr = wp + m * NW, t = pr >> 1, is_v = pr & 1;
          const float4* src = reinterpret_cast<const float4*>(qkv_acc + (size_t)(in_pages[m] ? t : 0) * ATT_QKV +
                                                              (is_v ? ATT_VOFF : ATT_KOFF) + h * ATT_D);
          // 【注】__ldcg：只经 L2 读（绕过 L1），因为累加器是别的 SM 写的。不在本 item 页内的对读 0（不使用）。
          xa[m][0] = in_pages[m] ? __ldcg(src + lane * 2) : z4;
          xa[m][1] = in_pages[m] ? __ldcg(src + lane * 2 + 1) : z4;
        }
#pragma unroll
        for (int m = 0; m < 2; m++) {
          if (!in_pages[m]) continue;
          const int pr = wp + m * NW, t = pr >> 1;
          const bool is_v = pr & 1;
          const float av[8] = {xa[m][0].x, xa[m][0].y, xa[m][0].z, xa[m][0].w, xa[m][1].x, xa[m][1].y, xa[m][1].z, xa[m][1].w};
          float x[8];
          // 【注】把投影累加值乘 alpha 再舍入成 bf16，复刻参考实现中 qkv 投影输出为 bf16 的那一步。
#pragma unroll
          for (int i = 0; i < 8; i++) x[i] = bf16_round(qkv_alpha * av[i]);
          uint32_t o[4];
          // 【注】v 直接打包成 bf16；k 先做 k_norm 和 RoPE（wsel = 1）。
          if (is_v) {
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = pack_bf16x2(x[2 * i], x[2 * i + 1]);
          } else {
            qk_norm_rope(x, rt + t * 64, nw, 1, eps, lane, o);
          }
          // 【注】aux != 0：本步有新分配的 KV block 需要先清零（OP_ZERO，在别的 SM 上执行），这一行可能就在被清零的块里，
          // 【注】所以写之前等清零计数器，否则清零可能覆盖刚写的 k/v。
          if (in.aux) {  // aux: the block zeroing's counter + 1 (0: none): the row may lie in a block it zeroes
            if (lane == 0) wait_counter(counters + in.aux - 1, zero_target);
            __syncwarp();
          }
          // 【注】lane 写该行的 16 字节（第 8l..8l+7 维）；v 写在行的后半（偏移 256 个 bf16）。
          reinterpret_cast<uint4*>(kvc + (size_t)kvrow[m] * KV_ROW_ELEMS + (is_v ? ATT_D : 0))[lane] =
              make_uint4(o[0], o[1], o[2], o[3]);
        }
        // 【注】fence.proxy.async.global：让上面普通写（generic proxy）的 cache 行对之后 producer 的 TMA 读（async proxy）可见。
        asm volatile("fence.proxy.async.global;" ::: "memory");  // the cache rows, for the producer's TMA loads
        // 【注】等本线程的 cp.async（query 行）完成。
        cp_async_wait_all();  // (this lane's own bytes)
      }
    }
    if (n > 0) {
      // 【注】query 行：转 bf16、q_norm、M-RoPE（warp w 处理第 w, w+8, ... 行），结果写回槽的前 512 字节。
      // 【注】同一 warp 的读都在写之前：norm 里的 warp shuffle 要求所有 lane 都已读完。空跑时只处理第 w 行（陈旧数据）且不写。
      // the query rows: bf16, q_norm, M-RoPE (warp w: rows w, w + 8, ...), over their slot's first 512 bytes (the
      // warp's loads precede its stores: the norm's shuffles order them); dry: row w only (stale), no store
#pragma unroll 1
      for (int rq = wp; rq < (is_dry_run ? wp + 1 : R); rq += NW) {
        uint8_t* slot = qsl + ((rq & 3) * qst + (rq >> 2)) * ATT_QSLOT;
        // 【注】lane 读本行自己的 8 个 float（32 字节）。
        const float4 a0 = reinterpret_cast<const float4*>(slot)[lane * 2], a1 = reinterpret_cast<const float4*>(slot)[lane * 2 + 1];
        const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; i++) x[i] = bf16_round(qkv_alpha * av[i]);
        uint32_t o[4];
        // 【注】token = rq / 6，用它的 rope 行；wsel = 0 用 q_norm 权重。
        qk_norm_rope(x, rt + (rq / ATT_G) * 64, nw, 0, eps, lane, o);
        __syncwarp();
        if (!is_dry_run) reinterpret_cast<uint4*>(slot)[lane] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    if (!is_dry_run) {
      // 【注】prologue 全体同步后，线程 0 置 att_kvw = seq：新 k/v 已写入且已 fence，producer 可以装含新 token 的页了。
      named_sync(ATT_BAR_PRO, NPRO_T);
      if (pt == 0) att_kvw = seq;  // the producer may load the page holding the step's tokens
      // 【注】无页的 item（split 为空）：写一个空的部分结果（m = -inf, l = 0），合并时权重为 0。线程 pt 负责第 pt 行。
      if (n == 0) {  // no pages: an empty partial (m = -inf)
        if (pt < R) *reinterpret_cast<float2*>(attn_ml(mlb, ns, h * ATT_G + pt % ATT_G, s, pt / ATT_G)) = make_float2(-INFINITY, 0.f);
        named_sync(ATT_BAR_PRO, NPRO_T);
        if (pt == 0) att_cnt[AC_PRO_INSTRS] = seq;
        return;
      }
      // 【注】Q 写进 TMEM：每个 warp 写自己四分区的行、自己那一半的 128 维（64 列），每次 tcgen05.st 写 32 维（16 列）。
      // Q into TMEM: this warp's 128 dims (64 columns), 32 dims per store
#pragma unroll 1
      for (int ch = 0; ch < 4; ch++) {
        uint32_t v[16];
        // 【注】q4：四分区 q 的第 lane 行（行号 4*lane + q）的槽，偏移到维度 128hk + 32ch 处（bf16 两字节一维）。
        // 【注】min(lane, 11)：lane >= 12 时地址仍落在槽区内（读到的值随后被丢弃）。
        const uint4* q4 = reinterpret_cast<const uint4*>(qsl + (q * qst + min(lane, QUAD_ROWS - 1)) * ATT_QSLOT +
                                                         (128 * hk + ch * 32) * 2);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          // 【注】不是真实行的 lane 写 0（避免 TMEM 里的垃圾值成为 NaN 混入）。
          const uint4 u = has_row ? q4[i] : make_uint4(0, 0, 0, 0);
          v[4 * i] = u.x, v[4 * i + 1] = u.y, v[4 * i + 2] = u.z, v[4 * i + 3] = u.w;
        }
        // 【注】写到 TMEM 列 384 + 64hk + 16ch（tl 已含本四分区的 lane 基址）。
        tc_st_x16(tl + ATT_T_Q + 64 * hk + 16 * ch, v);
      }
      // 【注】等 tcgen05.st 完成，fence 后 warp 同步，再由 lane 0 对 AB_Q arrive（8 个 warp 都到达后 MMA warp 开始算 S）。
      tc_wait_st();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(&att_bar[AB_Q]);
    }
    // 【注】逐页 softmax（空跑只跑一页）。gp：全局页序号，b：S/P 缓冲号。
#pragma unroll 1
    for (uint32_t j = 0; j < (is_dry_run ? 1u : n); j++) {
      const uint32_t gp = np + j, b = gp & 1;
      // 【注】等第 b 个 S 缓冲算完（奇偶 = 该缓冲第几次使用的奇偶）。
      if (!is_dry_run) mbar_wait(&att_bar[AB_S + b], (gp >> 1) & 1);
      tc_fence_after();
      // 【注】tok0：本半页第一个 key 的位置。all_visible：整半页都在本步新 token 之前，对所有行可见，不用掩码。
      const int32_t tok0 = (int32_t)((pg0 + j) * ATT_PAGE) + 32 * hk;  // this half's first key
      const bool all_visible = tok0 + 32 <= st.P;  // keys before the step's tokens: visible to every row
      // 【注】ts：本线程这一半 S 在 TMEM 中的列地址。
      const uint32_t ts = tl + ATT_T_S + 64 * b + 32 * hk;
      // 【注】第一遍：求本半页最大值（先掩码），再与搭档 warp 的另一半交换，得到整页最大值。
      // pass 1: the half's max (S in base 2, the causal mask: key <= lim), the pair's max from the partner's half
      float mx = -INFINITY;
      {
        uint32_t sv[32];
        tc_ld_x32(ts, sv);
        tc_wait_ld();
        float mx4[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (!all_visible) attn_mask(sv, lim - tok0);
        // 【注】先对原始分数求最大值，最后乘一次缩放 sc（sc > 0 且舍入单调，所以等于缩放后分数的最大值）；分 4 路求 max 增加指令并行度。
        // the raw scores' max, scaled once (sc > 0: the same value as the scaled scores' max)
#pragma unroll
        for (int c = 0; c < 32; c++) mx4[c & 3] = fmaxf(mx4[c & 3], __uint_as_float(sv[c]));
        if (has_row) mx = __fmul_rn(fmaxf(fmaxf(mx4[0], mx4[1]), fmaxf(mx4[2], mx4[3])), sc);
      }
      // 【注】写自己半页的最大值到交换区 [b][q][hk][lane]，搭档对同步，再读对方的那一半。两个 warp 得到同一个整页最大值。
      xm[((b * 4 + q) * 2 + hk) * 32 + lane] = mx;
      named_sync(BAR_PAIR + q, PAIR_THREADS);
      mx = fmaxf(mx, xm[((b * 4 + q) * 2 + (hk ^ 1)) * 32 + lane]);  // (the same in both warps of the pair)
      // 【注】惰性重缩放：只有新最大值比当前参考值大 8 以上才更新 m_run（第一次出现有限最大值时直接设定，此时 O 还没有内容，不用缩放 O）。
      // 【注】al = 2^(m_old - m_new) 是旧 O、l 的缩放因子。
      // the row's max: kept until a key exceeds it by more than ATT_RESCALE (then O and l are rescaled); the first
      // finite max sets it (O's row holds no term yet)
      const float m_new = fmaxf(m_run, mx);
      const bool raises_max = m_new > m_run + ATT_RESCALE && !is_dry_run;
      const bool rescales_o = raises_max && m_run != -INFINITY;
      const float al = rescales_o ? exp2_approx(m_run - m_new) : 1.f;
      if (raises_max) {
        l_run *= al;
        m_run = m_new;
      }
      // 【注】需要缩放 O 时（warp 内任一行需要）：先等上一页的 PV 完成（O 是 MMA 异步累加的），再把本 warp 负责的 128 维 O 读出、乘 al、写回。
      // O's rows *= al (this warp's half of the dims), once the last P V completed
      if (__any_sync(0xffffffffu, rescales_o)) {
        if (j > 0) mbar_wait(&att_bar[AB_PV + ((gp - 1) & 1)], ((gp - 1) >> 1) & 1);
        tc_fence_after();
#pragma unroll 1
        for (int ch = 0; ch < 4; ch++) {
          uint32_t v[32];
          tc_ld_x32(tl + ATT_T_O + 128 * hk + 32 * ch, v);
          tc_wait_ld();
#pragma unroll
          for (int i = 0; i < 32; i++) v[i] = __float_as_uint(__uint_as_float(v[i]) * al);
          tc_st_x32(tl + ATT_T_O + 128 * hk + 32 * ch, v);
        }
        tc_wait_st();
      }
      // 【注】第二遍：重新读 S、掩码，算 P = 2^(s*sc - m)，打包成 bf16 写回本半页 S 列的前 16 列；指数和用 fp32 累加到 l_run。
      // pass 2: P = 2^(s - m) of the half's keys (bf16, over its S columns), the half's sum in fp32
      {
        const bool has_max = m_run != -INFINITY;
        float sum4[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t sv[32], pk[16];
        tc_ld_x32(ts, sv);
        tc_wait_ld();
        if (!all_visible) attn_mask(sv, lim - tok0);
        // 【注】还没有有限最大值的行：mz = +inf，使 2^(x - inf) = 0；被掩码的 key：2^(-inf) = 0。
        // (a row with no finite max yet: 2^(x - inf) = 0; a masked key: 2^(-inf) = 0)
        const float mz = has_max ? m_run : INFINITY;
#pragma unroll
        for (int c2 = 0; c2 < 16; c2++) {
          const float p0 = exp2_approx(__fmul_rn(__uint_as_float(sv[2 * c2]), sc) - mz);
          const float p1 = exp2_approx(__fmul_rn(__uint_as_float(sv[2 * c2 + 1]), sc) - mz);
          // 【注】分 4 路累加和，提高指令并行度。
          sum4[c2 & 3] += p0 + p1;
          pk[c2] = pack_bf16x2(p0, p1);
        }
        // 【注】空跑不写 TMEM、不改 l_run。
        if (!is_dry_run) {
          tc_st_x16(ts, pk);
          l_run += (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
          tc_wait_st();
        }
      }
      if (is_dry_run) continue;
      // 【注】序列的最后一页：位于 L 之后的 V 行是复用页里的旧数据，可能是 NaN；P 虽为 0，但 0 x NaN = NaN 会污染 O，
      // 【注】所以在共享内存里把这些 V 行清零。所有 prologue 线程分摊这些 16 字节块。
      if ((int32_t)((pg0 + j) * ATT_PAGE) + ATT_PAGE > st.L) {
        // the sequence's last page: its rows past L (stale bytes of a reused page could be NaN, and P V multiplies them
        // by 0) cleared in the V stages; this warp's share of their 16-byte chunks
        const AttStage k2 = attn_stage<NST>(cc, x0, ATT_SLOTS * j + 2, stages, stage_bytes, full, empty, xb);
        const AttStage k3 = attn_stage<NST>(cc, x0, ATT_SLOTS * j + 3, stages, stage_bytes, full, empty, xb);
        // 【注】清零前要等 V 的 stage 已装入。r0：本页中有效行数。
        mbar_wait(k2.full, k2.phase);
        mbar_wait(k3.full, k3.phase);
        const int r0 = st.L - (int32_t)((pg0 + j) * ATT_PAGE);
        for (int i = pt; i < (ATT_PAGE - r0) * 32; i += NPRO_T) {
          // 【注】每行 V 有 32 个 16 字节块：c / 16 选 stage（k2 = 前 128 维，k3 = 后 128 维），(c / 8) % 2 选 box，c % 8 是 box 内的块；
          // 【注】SW128 swizzle 下该块实际位于 ((c & 7) ^ (行 & 7)) * 16。
          const int rr = r0 + i / 32, c = i % 32;  // chunk c: stage c / 16, box (c / 8) % 2, 16-byte chunk c % 8
          uint8_t* bx = ((c >> 4) ? k3.p : k2.p) + ((c >> 3) & 1) * ATT_BOX;
          *reinterpret_cast<uint4*>(bx + rr * 128 + (((c & 7) ^ (rr & 7)) << 4)) = make_uint4(0, 0, 0, 0);
        }
        // 【注】清零是普通共享内存写，MMA 通过 async proxy 读，所以要 fence.proxy.async。
        fence_async_smem();
      }
      // 【注】fence 后 warp 同步，lane 0 对 AB_P[b] arrive：8 个 warp 都到达后 MMA warp 发这一页的 PV。
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(&att_bar[AB_P + b]);
    }
  }
  // 【注】写每行的 m、l（fp32，o 在下面写）：l 是两个半页 warp 的和。hk = 1 的 warp 把自己的 l 写到 ATT_XM_L 起的专用槽，
  // 【注】同步后由 hk = 0 的 warp 相加并写全局。用专用槽是因为各 warp 对只在自己内部同步，而 xm[q*32 + lane]（q > 0 时）
  // 【注】可能是别的 warp 对正在读写的偶数页最大值槽。
  {
    // the row's m, l (fp32; o below): l of the pair's halves, added in key order, exchanged in slots of their own past
    // the maxima's (ATT_XM_L): the pairs synchronize only among themselves, and xm[q * 32 + lane] is, for q > 0, the
    // even-page maximum slot of another pair's warp, which that pair may still be writing or reading
    if (hk) xm[ATT_XM_L + q * 32 + lane] = l_run;
    named_sync(BAR_PAIR + q, PAIR_THREADS);
    if (!hk && has_row)
      *reinterpret_cast<float2*>(attn_ml(mlb, ns, h * ATT_G + r % ATT_G, s, r / ATT_G)) =
          make_float2(m_run, l_run + xm[ATT_XM_L + q * 32 + lane]);
  }
  // 【注】本 split 的部分输出 o（未归一化，相对本行的 m_run），转 bf16，按 combine 需要的布局写出：
  // 【注】块 (query 头, 维度四分之一, split) = [8 token][64 维]，1 KB；token t 的第 p 个 16 字节片放在 (p ^ t) % 8 处
  // 【注】（XOR 交错使 combine 读取时至多 2 路 bank 冲突）。这些是普通全局写，由调用方随后的 release 发布。
  // the split's partial o (unnormalized, relative to the row's m) in bf16, laid out for the combine: block (query head,
  // quarter of the dims, split) = [ATT_NT tokens][64 dims], 1 KB; 16-byte piece p of token t at (p ^ t) % 8 (the
  // combine's reads: at most 2-way bank conflicts); global stores, which the caller's release covers
  {
    // 【注】等本 item 所有 MMA 完成（O 是最终值）。
    mbar_wait(&att_bar[AB_O], ni & 1);
    tc_fence_after();
    // 【注】warp w 从 TMEM 读自己四分区的行，写维度四分之一 qd = 2*(w/4) 与 2*(w/4)+1（每个 64 维）。jr：组内 query 头号，tr：token 号。
    // warp w: its lane quadrant's rows (warps w, w + 4 share it) from TMEM, the quarters 2 (w / 4) and 2 (w / 4) + 1
    const int q = wp & 3, rr = 4 * lane + q, jr = rr % ATT_G, tr = rr / ATT_G;
    const bool has_o_row = lane < QUAD_ROWS && rr < R;
    const uint32_t tq = tmem + ((uint32_t)(32 * q) << 16) + ATT_T_O;
    // 【注】每个四分之一的两个 32 维半边一起读（64 列）。
#pragma unroll 1
    for (int k2 = 0; k2 < 2; k2++) {  // quarter qd = 2 (wp / 4) + k2: its two 32-dim halves loaded together
      const int qd = 2 * (wp >> 2) + k2;
      uint32_t v[2][32];
      tc_ld_x32(tq + 64 * qd, v[0]);
      tc_ld_x32(tq + 64 * qd + 32, v[1]);
      tc_wait_ld();
      if (has_o_row) {
        // 【注】blk：目标块里 token tr 的那 128 字节。
        uint8_t* blk = attn_po(pob, ns, h * ATT_G + jr, qd, s) + tr * 128;
        // 【注】第 p 个 16 字节片 = 第 8p..8p+7 维，打包成 4 个 bf16x2 后按 XOR 交错位置写出。
#pragma unroll
        for (int p = 0; p < 8; p++) {  // 16-byte piece p: dims 8 p ..
          const uint32_t* w = &v[p >> 2][8 * (p & 3)];
          *reinterpret_cast<uint4*>(blk + ((p ^ tr) & 7) * 16) =
              make_uint4(pack_bf16x2(__uint_as_float(w[0]), __uint_as_float(w[1])),
                         pack_bf16x2(__uint_as_float(w[2]), __uint_as_float(w[3])),
                         pack_bf16x2(__uint_as_float(w[4]), __uint_as_float(w[5])),
                         pack_bf16x2(__uint_as_float(w[6]), __uint_as_float(w[7])));
        }
      }
    }
    // 【注】所有 prologue warp 读完 TMEM 后，线程 0 对 AB_OT arrive，MMA warp 才能让后续指令使用 TMEM。
    tc_fence_before();
    named_sync(ATT_BAR_PRO, NPRO_T);
    if (pt == 0) mbar_arrive(&att_bar[AB_OT]);  // TMEM read by every prologue warp (before the barrier)
  }
  // 【注】item 结束：环位置前进；同步后线程 0 更新本角色计数。之后调用方（megakernel.cu）给计数器做 release 加法。
  const uint32_t nr = attn_ring_count<NST>(ATT_SLOTS * n);
  cc.advance(nr, NST);
  named_sync(ATT_BAR_PRO, NPRO_T);  // the caller releases the counter
  if (pt == 0) {
    att_cnt[AC_PRO_INSTRS] = seq, att_cnt[AC_PRO_PAGES] = np + n, att_cnt[AC_PRO_ITEMS] = ni + 1,
        att_cnt[AC_PRO_XS] = x0 + ATT_SLOTS * n - nr;
  }
}

// 【注】OP_ATTN_COMBINE：item = (query 头, 64 维的四分之一)，处理所有 token。
// 【注】它的各 split 部分输出块（每 split 1 KB，连续存放）用一次 bulk 拷贝装进 stg，同时并行读各 split 的 m、l
// 【注】（lane i 读 split i 与 i + 32；权重经共享内存广播）。线程分工：warp 号 = token t，lane 负责该四分之一中的第 2lane、2lane+1 维。
// 【注】合并公式（FlashDecoding）：M = max_s m_s，w_s = 2^(m_s - M)，L = sum_s w_s l_s，o = sum_s w_s o_s / L。
// ---- OP_ATTN_COMBINE: item (query head, 64-dim quarter), every token. Its partial blocks (one per split, 1 KB,
// contiguous) by one bulk copy into stg, the splits' m, l loaded meanwhile (lane i: splits i, i + 32; the weights
// through smem); thread: token t = warp, dims 2 lane, 2 lane + 1 of the quarter; the merge in split order ----
// 【注】编译期检查：每 lane 两个寄存器装 m、l，所以 split 数 <= 64；按 4 个一组读权重，所以是 4 的倍数。
static_assert(ATT_MAX_SPLITS <= 64 && ATT_MAX_SPLITS % 4 == 0, "the splits' m, l in two registers per lane; groups of 4");
template <int NPRO_T>
__device__ void attn_combine(const Instr& in, const AttnDesc& g, const float* qkv_acc, float qkv_alpha, const uint32_t* counters,
                             uint32_t dep_target, uint8_t* stg, uint8_t* xb, int pt, int T) {
  // 【注】item 号 r0：qh = r0 / 4 为 query 头，qd = r0 % 4 为四分之一；dim 是本线程在头内的第一个维度。
  const uint32_t qh = in.r0 >> 2, qd = in.r0 & 3;
  const int t = pt >> 5, lane = pt & 31;
  const uint32_t dim = qd * 64 + 2 * lane, ns = g.n_splits;
  // 【注】has_token：本 warp 对应的 token 存在（t < T）。
  const bool has_token = t < T;
  // 【注】等依赖前先读 desc 字段（理由同 attn_kb_row 上方的说明）。
  // the desc's fields, before the dependency wait (attn_kb_row's comment)
  uint8_t* const po = attn_po(reinterpret_cast<uint8_t*>(g.po), ns, qh, qd, 0);
  float* const mlb = reinterpret_cast<float*>(g.ml);
  // 【注】inv_s：o_proj FP8 输入 scale 的倒数（量化 = 乘 inv_s）。
  const float inv_s = div_full(1.0f, g.s_in);
  // 【注】E4M3_MAX：FP8 e4m3 的最大绝对值 448，量化前截断到 [-448, 448]。
  constexpr float E4M3_MAX = 448.f;  // the FP8 operand's largest magnitude
  uint8_t* const act = reinterpret_cast<uint8_t*>(g.act);
  // 【注】空跑（aux 的 AUX_DRY 位，schedule.py add_attn）：schedule 在本 SM 的 split 之前放一份 combine 的副本，
  // 【注】在 prologue 等 qkv 投影期间执行：不等依赖、不拷贝、不读写全局、不写权重（共享内存读到什么算什么），
  // 【注】只为把真正的 combine 代码预热进指令缓存（权重流会把它挤出去）。
  // is_dry_run (Instr::aux's AUX_DRY, schedule.py add_attn): a copy of the item before the split on this SM, while the
  // prologue warps wait for the qkv projection: no dependency, copy, global load or store, no weights stored (its smem
  // loads read whatever is there), so that the real item runs from the instruction cache (the weight stream evicts it)
  constexpr uint32_t AUX_DRY = 1;
  const bool is_dry_run = in.aux & AUX_DRY;
  // 【注】门控值与 split 无关（它来自 qkv 投影，本 SM 上的 split 已经等过它），所以在等依赖之前读：
  // 【注】gate 位于 query 头 qh 的 [q 256 | gate 256] 的后半，乘 alpha 并舍入成 bf16。
  // the gate, independent of the splits (its producer is the qkv projection, which this SM's split already waited for):
  // loaded before the wait
  float g0 = 0.f, g1 = 0.f;
  if (has_token && !is_dry_run) {
    const float2 gg = __ldcg(reinterpret_cast<const float2*>(qkv_acc + (size_t)t * ATT_QKV + qh * 2 * ATT_D + ATT_D + dim));
    g0 = bf16_round(qkv_alpha * gg.x);
    g1 = bf16_round(qkv_alpha * gg.y);
  }
  // 【注】cn：本 SM 此前 combine 拷贝次数，用作 AB_C 的阶段奇偶。
  const uint32_t cn = att_cnt[AC_PRO_COMBINES];  // this SM's combine copies so far (the copy barrier's phase)
  // 【注】有依赖（非空跑）时：线程 0 等所有 split item 完成，做 proxy fence（下面的 bulk 拷贝走 async proxy，要看到别的 SM 普通写入的块），
  // 【注】声明 AB_C 要等 ns KB，发 bulk 拷贝；然后 prologue 全体同步，使其余线程随后读的 m、l 也排在这次依赖等待之后。
  if (in.dep != INSTR_NO_CTR) {  // (a dry copy has none)
    if (pt == 0) {
      wait_counter(counters + in.dep, dep_target);
      asm volatile("fence.proxy.async.global;" ::: "memory");  // the acquired blocks, for the bulk copy
      mbar_expect_tx(&att_bar[AB_C], ns * ATT_PO_BLOCK);
      bulk_g2s(stg, po, ns * ATT_PO_BLOCK, &att_bar[AB_C]);
    }
    named_sync(ATT_BAR_PRO, NPRO_T);
  }
  float Ls = 0.f, O0 = 0.f, O1 = 0.f;
  // 【注】每个 lane 读本 warp 的 token 在 split lane 与 lane + 32 上的 (m, l)，warp 内求出最大值 M，
  // 【注】权重 w = 2^(m - M)（空 split 为 0），L = sum w*l；随后合并：对各 split 做独立的 FMA（权重经共享内存广播）。
  if (has_token) {
    // lane i: the m, l of splits i, i + 32 for this warp's token; the token's max M over the splits, the weights
    // w = 2^(m - M) (0 for an empty split) and L = sum of w l, in parallel over the lanes; then the merge, independent
    // FMAs over the splits (the weights broadcast by shuffles)
    float ma = -INFINITY, la = 0.f, mb = -INFINITY, lb = 0.f;
    if ((uint32_t)lane < ns && !is_dry_run) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(attn_ml(mlb, ns, qh, lane, t)));
      ma = v.x, la = v.y;
    }
    if ((uint32_t)lane + 32 < ns && !is_dry_run) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(attn_ml(mlb, ns, qh, lane + 32, t)));
      mb = v.x, lb = v.y;
    }
    // 【注】M：warp 内蝶形求最大值，所有 lane 得到同一个 M。
    float M = fmaxf(ma, mb);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    // 【注】空 split 的 m = -inf：若 M 也是 -inf，exp2(-inf - (-inf)) = NaN；所以用掩码（m != -inf 时全 1）与结果按位与，直接得到 0。
    // (an empty split's weight 0, not exp2(-inf - M), NaN when M is -inf too: masks, not selects)
    const float wa = __uint_as_float(__float_as_uint(exp2_approx(ma - M)) & ne_mask(ma, -INFINITY));
    const float wb = __uint_as_float(__float_as_uint(exp2_approx(mb - M)) & ne_mask(mb, -INFINITY));
    // 【注】Ls：该 token 的总指数和 L。
    Ls = warp_sum(wa * la + wb * lb);
    // 【注】权重写进共享内存（B 缓冲区：从 split 到 o_proj 的 prologue 之间那里没有操作数；空跑也不碰它），
    // 【注】token t 的 split p 权重在 ws[p]，ns 之后为 0（那些 lane 的 m 是 -inf）；之后用 16 字节广播读一次读 4 个。
    // the warp's weights in smem (the B buffers' region: no operand there between the split and o_proj's prologue; the
    // dry copy before the split leaves it alone), split p at ws[p], 0 past ns (those lanes' m is -inf): read four per
    // broadcast load
    float* const ws = reinterpret_cast<float*>(xb) + t * ATT_MAX_SPLITS;
    if (!is_dry_run) {
      ws[lane] = wa;
      if (lane < ATT_MAX_SPLITS - 32) ws[32 + lane] = wb;
    }
    __syncwarp();
    // 【注】等部分输出块拷贝到达（空跑不等）。
    if (!is_dry_run) mbar_wait(&att_bar[AB_C], cn & 1);
    // 【注】本线程在 split p 中的 bf16 对：块 p 内 token t 的那 128 字节，第 lane/4 个 16 字节片（XOR 交错位置 (片 ^ t) % 8），片内第 lane%4 个字。
    // this thread's bf16 pair of split p: block p, token t, 16-byte piece lane / 4 (at (piece ^ t) % 8), word lane % 4
    const uint8_t* src = stg + t * 128 + (((lane >> 2) ^ t) & 7) * 16 + (lane & 3) * 4;
    // 【注】偶数、奇数 split 分别用 O 与 P 两组累加器：两条独立的 FMA 链，提高指令并行度。
    float P0 = 0.f, P1 = 0.f;  // (two accumulators per value: even / odd splits)
    // groups of 4 splits up to ns rounded up, each group's loads first (the blocks past ns: within stg, not used)
    // 【注】4 个 split 一组（ns 向上取整到 4 的倍数），每组先把 4 个值都读出来再算；超出 ns 的块在 stg 内但不使用（权重为 0）。
#pragma unroll 1
    for (uint32_t p0 = 0; p0 < ns; p0 += 4) {
      const float4 w4 = *reinterpret_cast<const float4*>(ws + p0);
      const float w[4] = {w4.x, w4.y, w4.z, w4.w};
      uint32_t ow[4];
#pragma unroll
      for (int k = 0; k < 4; k++) ow[k] = *reinterpret_cast<const uint32_t*>(src + (p0 + k) * ATT_PO_BLOCK);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        // 【注】权重为 0 的 split（空 split）跳过：它的块没被写过，可能是旧数据或 NaN。
        if (w[k] == 0.f) continue;  // (an empty split's blocks are not written)
        if (k & 1) {
          P0 = fmaf(w[k], bf16lo(ow[k]), P0);
          P1 = fmaf(w[k], bf16hi(ow[k]), P1);
        } else {
          O0 = fmaf(w[k], bf16lo(ow[k]), O0);
          O1 = fmaf(w[k], bf16hi(ow[k]), O1);
        }
      }
    }
    O0 += P0;
    O1 += P1;
  } else if (!is_dry_run) {
    // 【注】没有 token 的 warp 也要等 AB_C 这一阶段完成，保持各线程对屏障阶段的认识一致。
    mbar_wait(&att_bar[AB_C], cn & 1);  // (every thread: the barrier's phase)
  }
  // 【注】线程 0 递增本 SM 的 combine 拷贝计数（下一次用相反的奇偶）。
  if (pt == 0 && !is_dry_run) att_cnt[AC_PRO_COMBINES] = cn + 1;
  // 【注】写 o_proj 的输入：o / L 先舍入成 bf16（参考实现中注意力输出是 bf16），乘门控 sigmoid(gate)，再乘 inv_s 并截断到 ±448，
  // 【注】两个维度一起转成 FP8 e4m3 写一个 16 位。布局是 o_proj B 操作数的"按绝对分块"布局（megakernel.cu PRO_ACT）：
  // 【注】第 D 维、第 t 行位于第 D/128 个分块（每块 NT*128 字节，内部为 [16 字节组][NT 行][16 字节]）。
  if (has_token && !is_dry_run) {
    // the o_proj's operand, 2 dims per 16-bit store, in its B layout by absolute chunk (megakernel.cu PRO_ACT): value
    // D of row t at chunk D / 128 ([16-byte group][NT rows][16 bytes])
    const float v0 = fminf(fmaxf(bf16_round(O0 / Ls) * sigmoid_triton(g0) * inv_s, -E4M3_MAX), E4M3_MAX);
    const float v1 = fminf(fmaxf(bf16_round(O1 / Ls) * sigmoid_triton(g1) * inv_s, -E4M3_MAX), E4M3_MAX);
    // 【注】D：在 6144 维输出中的绝对维度；b：在其 128 维分块内的偏移。
    const uint32_t D = qh * ATT_D + dim, b = D % 128;
    *reinterpret_cast<uint16_t*>(act + (D / 128) * (ATT_NT * 128) + (b / 16) * (ATT_NT * 16) + t * 16 + b % 16) =
        (uint16_t)f32x2_to_e4m3x2(v0, v1);
  }
  // 【注】prologue 全体同步后返回，调用方再做计数器 release。
  named_sync(ATT_BAR_PRO, NPRO_T);
}

}  // namespace mk
