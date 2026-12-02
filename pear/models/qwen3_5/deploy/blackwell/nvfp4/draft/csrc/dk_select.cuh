// 【注】本文件实现 draft 提议的最后一段：从 LM head logits 到 7 个 draft token。整体流程：
// 【注】1) E_LOGITS（epilogue 中执行）：LM head 每个 tile（128 个词表行）算完后，把 logits 并入本 SM 每个 mask 位置的 running top-16；
// 【注】2) OP_SELECT（一个 CTA 的 worker warp 执行）：把所有 SM 的 top-16 列表合并成全局 top-16 候选（平局次序与 FlashInfer 的 radix top-k 一致）；
// 【注】3) selector 打分：score[s][p][c] = unary（候选自身 logit）+ 前驱 p 与候选 c 的低秩交互分；
// 【注】4) walk：沿 7 步做 Gumbel-max 采样（复刻 vLLM 的 _selector_walk_kernel），每步的分数行取决于上一步选中的候选；
// 【注】5) 输出 draft token，以及只在候选位置有值的稀疏 draft logits（verify 端的拒绝采样要用）。
// The candidates and the path: the LM head's tiles into each SM's running top-16 per mask position (E_LOGITS), the SMs'
// lists merged in FlashInfer's radix top-k order (value, CTA chunk, the index's place in the chunk's strided scan), the
// selector's edge scores, the walk (vLLM's _selector_walk_kernel: Gumbel-max), the sparse draft logits.
#pragma once
#include "dk_gemv.cuh"
#include "../../../common/csrc/dk_finish.cuh"

namespace dk {

// 【注】FlashInfer radix top-k 的 CTA 线程数：每个 CTA 处理词表的一个 chunk，1024 个线程以步长 1024 扫描。用于复刻它的平局次序。
constexpr int TOPK_THREADS = 1024;  // FlashInfer's radix top-k CTA: its thread-strided scan within a chunk
// 【注】空 key：0 是最小的 64 位无符号数，用作空位 / 填充 / 越界行的 key。
constexpr uint64_t KEY_NONE = 0;    // below every key

// 【注】OP_SELECT 的描述符，256 字节（schedule.py 的 SELECT 格式）。
struct SelectDesc {  // 256 bytes (schedule.py SELECT)
  // 【注】每个 SM 的已排序 top-16 key [nsm][7][16]（由 E_LOGITS 写出）。
  uint64_t part;       // uint64 [nsm][NSTEP][TOPK]: each SM's sorted top-16 keys per mask position
  // 【注】合并后的候选 token id [7][16]（顺序也就是 vLLM 的候选顺序）。
  uint64_t cand;       // int64 [NSTEP][TOPK]: the merged candidates (also vLLM's candidate order)
  // 【注】候选的 unary 分数（= 其 bf16 logit 值）。
  uint64_t unary;      // fp32 [NSTEP][TOPK]
  // 【注】selector 的 hidden projection（sel_proj GEMV 的输出）：每个 mask 位置一个 256 维 bf16 向量。
  uint64_t hsel;       // bf16 [NSTEP][RANK]: the selector's hidden projection of the mask positions
  // 【注】完整的 selector 分数 scores[s][p][c]：第 s 步、前驱为 p、候选为 c。
  uint64_t scores;     // fp32 [NSTEP][TOPK][TOPK]: scores[s][p][c]
  // 【注】要合并的列表数 = LM head 指令数（每个 SM 一条）。
  uint32_t n_part;     // lists to merge (the LM head's instructions)
  uint32_t pad[53];
};
static_assert(sizeof(SelectDesc) == 256, "SelectDesc layout");

// 【注】key 编码（64 位）：高 32 位 = 保序变换后的 bf16 logit，低 32 位 = ~（该 token id 在 FlashInfer 扫描中的平局名次）。
// 【注】于是按无符号整数比较 key：先比 logit；logit 相等时名次小（FlashInfer 先遇到）的 key 更大、优先入选。所有 key 互不相同。
// ---- keys: (order-preserving bf16 logit) << 32 | ~(FlashInfer's tie rank of the index) ----
constexpr uint32_t BF16_SIGN = 0x8000u;  // a bf16's sign bit
constexpr uint32_t BF16_MAG = 0x7fffu;   // its magnitude bits
constexpr uint32_t BF16_BITS = 0xffffu;  // all its bits
// 【注】bf16 → 可按无符号整数比较的 16 位码：负数整体按位取反（越负越小），非负数把符号位置 1（排在所有负数之上）。
__device__ __forceinline__ uint32_t bf16_order(uint32_t b) {
  return (b & BF16_SIGN) ? (~b & BF16_BITS) : (b | BF16_SIGN);
}
// 【注】上面变换的逆：从保序码还原 bf16，再左移 16 位得到 fp32 值。
__device__ __forceinline__ float order_value(uint32_t k) {
  const uint32_t b = (k & BF16_SIGN) ? (k & BF16_MAG) : (~k & BF16_BITS);
  return __uint_as_float(b << 16);
}
// 【注】token id 在 FlashInfer radix top-k 中的扫描名次：c = 所在 CTA chunk，l = chunk 内偏移；
// 【注】线程 l%1024 在第 l/1024 次迭代扫到它。名次 = (c×1024 + 线程号) × (每线程迭代数上界) + 迭代号，即按 (chunk, 线程, 迭代) 字典序。
__device__ __forceinline__ uint32_t tie_rank(uint32_t id, uint32_t chunk) {
  const uint32_t c = id / chunk, l = id % chunk;
  return (c * TOPK_THREADS + l % TOPK_THREADS) * (chunk / TOPK_THREADS + 1) + l / TOPK_THREADS;
}
// 【注】64 位无符号 max/min。
__device__ __forceinline__ uint64_t umax64(uint64_t a, uint64_t b) { return a > b ? a : b; }
__device__ __forceinline__ uint64_t umin64(uint64_t a, uint64_t b) { return a > b ? b : a; }
// 【注】64 位值的 xor shuffle：拆成高低两个 32 位分别 shuffle。
__device__ __forceinline__ uint64_t shfl64(uint64_t v, int o) {
  return ((uint64_t)__shfl_xor_sync(0xffffffffu, (uint32_t)(v >> 32), o) << 32) | __shfl_xor_sync(0xffffffffu, (uint32_t)v, o);
}
// 【注】warp 内 64 位最大值：先用 redux（__reduce_max_sync，一条硬件规约指令）求高 32 位的最大值，
// 【注】再只在高位等于它的 lane 中求低 32 位最大值。比 5 轮 64 位 shuffle 快，合并时每轮锦标赛都要等它。
// the warp's largest key by two redux maxima: the high words, then the low words of the lanes holding that high word
// (not five shuffle rounds of 64-bit keys, which every round of the tournament waits for)
__device__ __forceinline__ uint64_t warp_max64(uint64_t k) {
  const uint32_t hi_word = __reduce_max_sync(0xffffffffu, (uint32_t)(k >> 32));
  const uint32_t lo_word = __reduce_max_sync(0xffffffffu, (uint32_t)(k >> 32) == hi_word ? (uint32_t)k : 0u);
  return ((uint64_t)hi_word << 32) | lo_word;
}
// 【注】warp 内对 32 个 key（每 lane 一个）做降序 bitonic 排序：k 是当前有序子序列长度，j 是比较距离；
// 【注】(lane&j)==0 与 (lane&k)==0 同真同假的 lane 保留较大者，否则保留较小者，最终 lane 0 持最大 key。
// descending bitonic sort of one key per lane over the warp
__device__ __forceinline__ uint64_t warp_sort_desc(uint64_t c, int lane) {
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint64_t p = shfl64(c, j);
      c = (((lane & j) == 0) == ((lane & k) == 0)) ? umax64(c, p) : umin64(c, p);
    }
  }
  return c;
}
// 【注】合并两个各 16 个元素的降序列表：lane 0-15 为列表 a，lane 16-31 为列表 b；结果（两者合并的前 16）放在 lane 0-15。
// 【注】做法：lane i 取 b 的倒序元素（31-i），与自己的 a[i] 取 max——得到一个 bitonic 序列且恰好包含前 16 大；再做 4 轮 bitonic 合并排序。
// lanes 0..15 hold sorted (desc) list a, lanes 16..31 sorted list b: returns in lanes 0..15 the sorted top 16 of both
__device__ __forceinline__ uint64_t warp_merge16(uint64_t c, int lane) {
  const uint64_t rev = __shfl_sync(0xffffffffu, (uint32_t)(c >> 32), 31 - lane);
  const uint64_t rev_lo = __shfl_sync(0xffffffffu, (uint32_t)c, 31 - lane);
  const uint64_t other = (rev << 32) | rev_lo;  // lane i < 16: b[15 - i]
  uint64_t x = umax64(c, other);                // bitonic: the top 16 of a and b
#pragma unroll
  for (int j = 8; j > 0; j >>= 1) {
    const uint64_t p = shfl64(x, j);
    x = (lane & j) == 0 ? umax64(x, p) : umin64(x, p);
  }
  return x;
}

// 【注】E_LOGITS：LM head 的 tile 产出词表行 mt×128 + ept 的 logits = bf16(alpha × 和)，对每个 mask 位置并入本 SM 的 running top-16
// 【注】（run [7][16]，降序；key 唯一）。每个 (位置, warp)：若只有少数（≤ CAND_FEW）key 超过当前第 16 名，就逐个插入；
// 【注】否则先在 warp 内排序取前 16 再做一次 bitonic 合并；没有超过的就跳过。
// ---- E_LOGITS: the tile's logits bf16(alpha * sums) (vocab rows mt * 128 + ept) into the SM's running top-16 per mask
// position (`run` [NSTEP][TOPK], sorted desc; keys unique): per (position, warp) its few keys above the running 16th,
// or its sorted top 16 (more than CAND_FEW); then one insertion per key or a bitonic merge per list (none: skipped).
// 【注】一个 warp 超过阈值的 key 不超过 4 个时，逐个插入（比完整排序便宜）。
constexpr uint32_t CAND_FEW = 4;          // a warp's keys above the threshold inserted one by one
// 【注】ncand 中的标志位：该 warp 的列表是排好序的前 16（不足用 KEY_NONE 填充）。
constexpr uint32_t CAND_SORTED = 0x100;   // the warp's list is its sorted top 16 (padded with KEY_NONE)
// 【注】把 key k 插入 lane 0-15 持有的降序列表（若它排进前 16）：pos = 比 k 大的元素个数；
// 【注】lane < pos 保持不变，lane == pos 放 k，lane > pos 取前一个 lane 的元素（整体右移一格，最后一个被挤掉）。
// k into the sorted (descending) list of lanes 0..15 if it ranks among its 16 (keys unique; lanes 16.. undefined)
__device__ __forceinline__ uint64_t list_insert(uint64_t c, uint64_t k, int lane) {
  const int pos = __popc(__ballot_sync(0xffffffffu, lane < TOPK && c > k));  // entries above k
  const uint64_t prev_lane_key = ((uint64_t)__shfl_up_sync(0xffffffffu, (uint32_t)(c >> 32), 1) << 32) |
                                 __shfl_up_sync(0xffffffffu, (uint32_t)c, 1);
  return lane < pos ? c : (lane == pos ? k : prev_lane_key);
}
// 【注】ncand：[7][4] 每个 (位置, warp) 的候选数（排序列表时 | CAND_SORTED）。
// ncand: [NSTEP][WG_WARPS] the warps' candidate counts (| CAND_SORTED)
// 【注】v[t] = 本线程这一词表行对 B 行 t 的和（t = 0..6 对应 mask 位置 1..7，B_FINAL 的行映射）。
__device__ __forceinline__ void finish_logits(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[QB], const Smem& sm,
                                              uint64_t* run, uint64_t* cand, uint32_t* ncand, uint32_t chunk, uint32_t ns) {
  // 【注】w = epilogue 内的 warp（0..3），lane；本线程负责的词表 id = mt×128 + ept。
  const int w = ept >> 5, lane = ept & 31;
  const uint32_t id = mt * TILE_M + ept;
  // 【注】本 id 的平局名次取反作为 key 低位：在每个位置都相同，提前算好。
  const uint32_t rank = ~tie_rank(id, chunk);  // (the key's low word: the same at every position)
#pragma unroll 1
  // 【注】对本次提议的每个 draft 位置 t（ns = nstep ≤ 7）。
  for (int t = 0; t < (int)ns; t++) {  // (ns: the proposal's drafts)
    // 【注】用一串 select 取 v[t]，而不是 v[t] 下标访问——运行时下标会迫使 v 放到本地内存（慢），且影响每个 op 的 epilogue。
    float vt = v[0];  // v[t] by selects (an indexed read would put v in local memory for every op's epilogue)
#pragma unroll
    for (int j = 1; j < NSTEP; j++) vt = t == j ? v[j] : vt;
    // 【注】logit = bf16(alpha × 和)（NVFP4 GEMM 的 alpha 在这里才乘，见 epilogue_gemv）。
    const uint32_t b = __bfloat16_as_ushort(__float2bfloat16(d.alpha * vt));
    // 【注】超出词表的行（最后一个 tile 的 padding）用空 key。
    const uint64_t key = id < d.rows ? ((uint64_t)bf16_order(b) << 32) | rank : KEY_NONE;
    // 【注】是否超过当前 running 列表的第 16 名（列表降序，最后一个最小）。
    const bool is_above = key > run[t * TOPK + TOPK - 1];
    // 【注】ballot 得到整个 warp 中超过阈值的 lane 掩码及个数。
    // 【注】（__ballot_sync 返回 warp 中条件为真的 lane 位掩码，__popc 数其中 1 的个数。）
    const uint32_t above_mask = __ballot_sync(0xffffffffu, is_above), n = __popc(above_mask);
    // 【注】本 (位置, warp) 的候选槽（在交换缓冲里）。
    uint64_t* slot = cand + (t * WG_WARPS + w) * TOPK;
    // 【注】多于 4 个：warp 内排序，前 16 个 lane 写出排序后的前 16。
    if (n > CAND_FEW) {
      const uint64_t sorted_key = warp_sort_desc(is_above ? key : KEY_NONE, lane);
      if (lane < TOPK) slot[lane] = sorted_key;
    // 【注】不多于 4 个：超过阈值的 lane 按其在掩码中的序号（popc 掉比自己低的位）紧凑写入。
    } else if (is_above) {
      slot[__popc(above_mask & ((1u << lane) - 1u))] = key;
    }
    // 【注】lane 0 写候选数（排序列表标记为 CAND_SORTED | min(n,16)）。
    if (lane == 0) ncand[t * WG_WARPS + w] = n > CAND_FEW ? (CAND_SORTED | min(n, (uint32_t)TOPK)) : n;
  }
  // 【注】等 4 个 warp 都写完候选。
  named_sync(BAR_EPI, NEPI);
  // 【注】第二阶段：warp w 负责位置 w 和 w+4，把 4 个 warp 的候选并入该位置的 running 列表。
  // warp w updates positions w, w + WG_WARPS
  for (int t = w; t < (int)ns; t += WG_WARPS) {
    uint32_t nq[WG_WARPS];
#pragma unroll
    for (int q = 0; q < WG_WARPS; q++) nq[q] = ncand[t * WG_WARPS + q];
    // 【注】4 个 warp 都没有候选就跳过。
    if ((nq[0] | nq[1] | nq[2] | nq[3]) == 0) continue;
    // 【注】lane 0-15 载入当前 running 列表。
    uint64_t c = lane < TOPK ? run[t * TOPK + lane] : KEY_NONE;
#pragma unroll 1
    for (int q = 0; q < WG_WARPS; q++) {
      const uint64_t* lst = cand + (t * WG_WARPS + q) * TOPK;
      // 【注】用 select 而不是 nq[q]（同样是为了让 nq 留在寄存器）。
      const uint32_t n = q == 0 ? nq[0] : q == 1 ? nq[1] : q == 2 ? nq[2] : nq[3];  // (selects: nq stays in registers)
      // 【注】排序列表：lane 16-31 载入它，再 bitonic 合并。
      if (n & CAND_SORTED) {
        if (lane >= TOPK) c = lst[lane - TOPK];
        c = warp_merge16(c, lane);
      // 【注】少量候选：逐个插入。
      } else {
        for (uint32_t i = 0; i < n; i++) c = list_insert(c, lst[i], lane);
      }
    }
    // 【注】写回更新后的 running 列表。
    if (lane < TOPK) run[t * TOPK + lane] = c;
  }
  // 【注】本 tile 处理完毕，下一个 tile 才能再用交换缓冲。
  named_sync(BAR_EPI, NEPI);
}

// 【注】Philox4x32-10 伪随机数，复刻 Triton 的 tl.randint：结果 = philox(seed, offset 的低/高 32 位, 0, 0) 的第一个字。
// 【注】Philox 是计数器式 RNG：给定 (key=seed, counter=offset) 就确定输出，不需要状态，可在任何线程上独立复现 vLLM 的随机数。
// ---- Triton's Philox4x32-10 (tl.randint: the first word of philox(seed, offset_lo, offset_hi, 0, 0)) ----
__device__ __forceinline__ uint32_t philox_randint(uint64_t seed, uint64_t offset) {
  uint32_t c0 = (uint32_t)offset, c1 = (uint32_t)(offset >> 32), c2 = 0u, c3 = 0u;
  constexpr int PHILOX_ROUNDS = 10;            // Philox4x32-10
  constexpr uint32_t PHILOX_M0 = 0xD2511F53u;  // the rounds' multiplier of c0
  constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;  // and of c2
  constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;  // the key's increment per round: k0's
  constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;  // and k1's
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
#pragma unroll
  // 【注】每轮：两次 32×32→64 位乘法（取高/低半），与 key 异或打乱，然后 key 按固定常数（黄金分割等）递增。
  for (int r = 0; r < PHILOX_ROUNDS; r++) {
    const uint32_t hi_b = __umulhi(PHILOX_M1, c2), lo_b = PHILOX_M1 * c2;
    const uint32_t hi_a = __umulhi(PHILOX_M0, c0), lo_a = PHILOX_M0 * c0;
    c0 = hi_b ^ c1 ^ k0;
    c2 = hi_a ^ c3 ^ k1;
    c1 = lo_b;
    c3 = lo_a;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
  return c0;
}
// 【注】libdevice 的 log1pf，按 Triton 内联后的 PTX 逐指令复刻（ftz），只需处理 a ∈ (-1, 0]。
// 【注】目的是让 Gumbel 噪声与 vLLM 逐位一致，从而 temperature > 0 时 draft token 也与参考实现一致。
// libdevice's log1pf as Triton inlines it (ftz), on a in (-1, 0]
__device__ __forceinline__ float log1p_tri(float a) {
  // 【注】t = 1 + a（向零舍入），从 t 中提取指数 e（以 0.75 的位模式为界对齐），m = a 按 2^-e 缩放。
  const float t = __fadd_rz(a, 1.0f);
  const int e = (__float_as_int(t) - 0x3F400000) & 0xFF800000;  // add.s32 -1061158912; and -8388608
  const float m = __int_as_float(__float_as_int(a) - e);
  const float s4 = __int_as_float(0x40800000 - e);                // 1082130432 - e
  // 【注】r = 缩放后的 m - 1（围绕 0 的小量），之后做多项式逼近 log1p(r)，再加 e × ln2。
  const float r = __fadd_rn(__fmaf_rn(0.25f, s4, -1.0f), m);
  const float ie = __fmul_rn((float)e, 1.1920928955078125e-07f);  // 0f34000000
  // 【注】多项式系数以 IEEE 位模式给出（与 libdevice 一致）。
  float p = __fmaf_rn(__int_as_float(0xBD39BF78), r, __int_as_float(0x3DD80012));
  p = __fmaf_rn(p, r, __int_as_float(0xBE0778E0));
  p = __fmaf_rn(p, r, __int_as_float(0x3E146475));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2A68DD));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CAF9E));
  p = __fmaf_rn(p, r, __int_as_float(0xBE800042));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAAE6));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  // 【注】y = e × ln2（0x3F317218 ≈ 0.693147）+ 多项式结果。
  float y = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  // 【注】特殊值：a < -1 / 非有限时给出 NaN/±inf；a == 0 时返回 -0。（逐条复刻原 PTX 的分支）
  if (!((uint32_t)__float_as_int(a) < 0x7F800000u)) {  // a < 0 or not finite (setp.lt.u32 a, 0x7f800000)
    if (!(__float_as_int(a) < (int)0xBF800001)) y = __fmaf_rn(a, INFINITY, INFINITY);
    if (a == 0.f) y = -0.0f;
  }
  return y;
}
// 【注】libdevice 的 logf，同样按 Triton 内联后的 PTX 复刻，只处理 a > 0。
// libdevice's logf as Triton inlines it (ftz), on a > 0
__device__ __forceinline__ float log_tri(float a) {
  // 【注】非规格化数先乘 2^23 规格化，指数再减 23。
  const bool is_subnormal = a < 1.17549435e-38f;  // 0f00800000
  const float x = is_subnormal ? a * 8388608.0f : a;
  const float bias = is_subnormal ? -23.0f : 0.0f;
  // 【注】提取指数 e（以 2/3 的位模式为界对齐，使尾数落在 1 附近），m 为尾数部分。
  const int e = (__float_as_int(x) - 0x3F2AAAAB) & 0xFF800000;  // add.s32 -1059760811
  const float m = __int_as_float(__float_as_int(x) - e);
  const float ie = __fmaf_rn((float)e, 1.1920928955078125e-07f, bias);
  const float r = __fadd_rn(m, -1.0f);
  float p = __fmaf_rn(__int_as_float(0xBE055027), r, __int_as_float(0x3E1039F6));
  p = __fmaf_rn(p, r, __int_as_float(0xBDF8CDCC));
  p = __fmaf_rn(p, r, __int_as_float(0x3E0F2955));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2AD8B9));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CED0B));
  p = __fmaf_rn(p, r, __int_as_float(0xBE7FFF22));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAA78));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  // 【注】y = e × ln2 + 多项式；下一行处理 inf/NaN。
  float y = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  if (!((uint32_t)__float_as_int(x) < 0x7F800000u)) y = __fmaf_rn(x, INFINITY, INFINITY);
  return y;
}
// 【注】vLLM gumbel_noised_argmax 对候选 key（token id）在 (seed, 位置) 上的噪声：
// 【注】gseed = randint(seed, pos)，u = tl.rand(gseed, token id)，夹在 Triton rand 的最小值以上，噪声 = -log(-log1p(-u)) = -log(-log(1-u))。
// 【注】argmax(score/temp + 噪声) 等价于按 softmax(score/temp) 采样（Gumbel-max 技巧）。
// vLLM's gumbel_noised_argmax noise of candidate `key` at the step's (seed, position): u = tl.rand(tl.randint(seed,
// pos), key) clamped at Triton's smallest rand, -log(-log1p(-u))
__device__ __forceinline__ float gumbel_noise(uint64_t seed, int64_t pos, int64_t key) {
  const uint32_t gseed = philox_randint(seed, (uint64_t)pos);
  const uint32_t r = philox_randint((uint64_t)gseed, (uint64_t)key);
  // 【注】int32 → 非负：负数映射为 -x-1（Triton tl.rand 的做法），再乘 2^-31 得 [0,1) 的均匀数。
  int32_t x = (int32_t)r;
  x = x < 0 ? -x - 1 : x;
  constexpr float TL_RAND_SCALE = 4.6566127342e-10f;  // tl.rand: 2^-31 per step of the int32 draw
  constexpr float TL_RAND_MIN = 4.6566127342e-10f;    // vLLM's _TL_RAND_MIN (includes_zero=False)
  const float u = fmaxf(__fmul_rn((float)x, TL_RAND_SCALE), TL_RAND_MIN);
  return -log_tri(-log1p_tri(-u));
}


// 【注】OP_SELECT：一个 CTA 的 worker warp 完成——合并候选、selector 打分、walk、写输出。
// ---- OP_SELECT (one CTA, the worker warps): the merged candidates, the selector's scores, the walk, the outputs ----
// 【注】codebook 行在 shared 中的字节数：256 个 bf16 = 512 字节，再加 16 字节 padding，让 ldmatrix 读 8 行时无 bank 冲突。
constexpr int SEL_ROW = RANK * 2 + 16;  // a codebook row's bytes in shared memory, padded (conflict-free ldmatrix)
// 【注】所有步的候选数 = 7×16 = 112（前驱行也是这么多）。
constexpr int SEL_ROWS = NSTEP * TOPK;  // the candidates of every step (and as many predecessor rows)
// 【注】每行 512 字节 = 32 个 16 字节块。
constexpr int ROW_PIECES = RANK * 2 / 16;  // 16-byte copies per row

// 【注】selector 的 shared 草稿区（放在 B 缓冲里，偏移 SEL_SS_OFF）。
// the selector's shared-memory scratch (in the B buffer)
struct SelectSmem {
  // 【注】本次合并出的候选 id [7×16]。
  int64_t cand[SEL_ROWS];
  // 【注】上一次提议缓存的候选：它们的 draft logits 要先清成 -inf。
  int64_t old_cand[SEL_ROWS];   // the cached candidates of the previous proposal (their draft logits are cleared)
  // 【注】候选的 unary 分数。
  float unary[SEL_ROWS];
  // 【注】每个 (步, 候选) 的 Gumbel 噪声。
  float noise[SEL_ROWS];        // the walk's Gumbel noise of each (step, candidate)
  // 【注】selector 分数 [7][16 前驱][16 候选]。
  float scores[NSTEP * TOPK * TOPK];
  // 【注】pick[s][p]：在第 s 步、上一步选的是 p 时，本步选哪个候选。
  int32_t pick[SEL_ROWS];       // the pick of step s after the previous pick p: [s][p]
  // 【注】walk 最终路径：每步选中的候选下标。
  int32_t path[NSTEP];          // the walk's pick per step
  // 【注】codebook / 投影行 bulk copy 落地的 mbarrier。
  uint64_t rows_bar;            // the codebook / projection rows landed (bulk copies)
};

// 【注】合并时每个 lane 管 5 个列表头（32 lane × 5 = 最多 160 个 SM 的列表）。
constexpr int HEADS_PER_LANE = 5;  // the SMs' list heads a lane takes in the merge (32 lanes: up to 160 SMs)

// 【注】SelectSmem 放在 B 缓冲里 32 KB 处，位于 LM head 的 B 操作数镜像之上（镜像在 B 缓冲开头）。
// 【注】英文注释：fused 时 host 的 ring 更短（6 个 stage），下面在 ring 里放的列表和行会越过 ring 末尾伸进 B 缓冲的低端，但不会碰到 32 KB 以上的 SelectSmem。
// SelectSmem past the LM head's operand in the B buffer, which follows the ring: a host's shorter ring (6 stages)
// leaves the lists and the rows reaching into the B buffer below it
constexpr uint32_t SEL_SS_OFF = 32768;
// 【注】最多合并 160 个 SM 的列表（GPU 的 SM 数不能超过它，由上面的 HEADS_PER_LANE 决定）。
constexpr uint32_t SEL_MAX_PARTS = 160;  // the SMs' lists at most
// 【注】参数：scratch = B 缓冲（放 SelectSmem）；ring = stage ring（此时所有 MMA 已完成，ring 空闲），先放各 SM 的列表，再放 codebook 行。
// 【注】is_dry_run：LM head 权重还在流式加载时，先用同样的代码在陈旧输入上"试跑"一遍
// 【注】（select 每次 launch 只跑一次，否则指令缓存是冷的）；试跑不等待、不拷贝、不写全局内存，ring 只读不写。
// scratch: the B buffer (SelectSmem); ring: the stage ring (free: every MMA is done), the SMs' lists, then the codebook
// rows. is_dry_run: the same code on stale inputs while the LM head streams (it runs once per launch: cold
// otherwise), no waits, copies, barriers or global stores, the ring only read.
__device__ void select_op(const Instr& in, const SelectDesc& g_ref, const DkArgs& a, uint8_t* scratch, uint8_t* ring,
                          int pt, uint32_t epoch, const Trace& tr, bool is_dry_run) {
  // 【注】剖析时间戳编号。
  constexpr int TS_DEPS = 1;    // profiling (Trace::ts): the dependencies met
  constexpr int TS_MERGE = 2;   // the candidates merged
  constexpr int TS_SCORES = 3;  // the selector's scores
  constexpr int TS_OUTPUT = 4;  // the outputs stored
  constexpr int TS_LISTS = 5;   // the SMs' lists in shared memory
  constexpr int TS_WALK = 6;    // the walk
  // 【注】描述符拷到寄存器：若通过全局引用读字段，每次写内存后编译器都会重新读一次。
  const SelectDesc g = g_ref;  // (registers: read through the global reference, a field is re-read after every store)
  // 【注】w = worker warp 号（0..7），lane。
  const int w = pt >> 5, lane = pt & 31;
  SelectSmem& ss = *reinterpret_cast<SelectSmem*>(scratch + SEL_SS_OFF);
  // 【注】本步输入（请求槽、温度、种子、旧候选）在等待依赖之前就开始加载，依赖满足、LM head 的 MMA 离开 B 缓冲后再存入 shared。
  // the step's inputs loaded before the dependencies and stored after them, once the LM head's MMAs leave the B buffer
  const StepState st = step_state(a);
  // 【注】ns = draft 数，nr = 总候选数（ns×16）。
  const uint32_t ns = a.tab.nstep, nr = ns * TOPK;  // the proposal's drafts, their candidates
  const int64_t old_cand = pt < (int)nr ? __ldcg(a.step.cached_cand + (size_t)st.req * nr + pt) : 0;
  const float temp = __ldcg(a.step.temperature + st.req);
  const uint64_t seed = (uint64_t)__ldcg(a.step.seeds + st.req);
  // 【注】只有真跑才等待依赖：dep = lm_head 的计数器（所有 SM 的 top-16 列表已写出），aux = sel_proj 的计数器（hsel 已写出）。
  if (pt == 0 && !is_dry_run) {
    if (in.dep != NO_CTR) wait_counter(a.counters + in.dep, (epoch + 1) * a.ctr_count[in.dep]);
    if (in.aux) wait_counter(a.counters + in.aux - 1, (epoch + 1) * a.ctr_count[in.aux - 1]);
  }
  // 【注】所有 worker 在 thread 0 的 acquire 之后再读这些数据。
  named_sync(BAR_WRK, NWT);
  if (pt < (int)nr) ss.old_cand[pt] = old_cand;
  if (pt == 0 && !is_dry_run) tr.stamp(TS_DEPS);
  // 【注】把所有 SM 的排序列表一次性拷进 shared（ring），然后 warp t（t < ns）合并位置 t：
  // 【注】英文注释的论证：只有"最佳 key 最大的 16 个列表"可能贡献前 16，因为这 16 个列表头本身就已经超过其他任何列表的所有 key。
  // every SM's sorted lists into shared memory at once, then warp t < NSTEP merges position t's: only the 16 lists with
  // the largest best keys can hold the top 16 (16 keys exceed every key of any other list; keys are unique)
  const uint64_t* part = reinterpret_cast<const uint64_t*>(g.part);
  uint64_t* lists = reinterpret_cast<uint64_t*>(ring);
  // 【注】每次 cp.async 拷 16 字节 = 2 个 key。
  // 【注】cp.async 概念：每个线程发起的 16 字节"全局→shared"异步拷贝，commit_group 打包、wait_group<0> 等全部落地后才能读。
  constexpr int KEYS_PER_COPY = 2;  // 16-byte copies
  for (uint32_t i = pt * KEYS_PER_COPY; i < g.n_part * NSTEP * TOPK; i += NWT * KEYS_PER_COPY)
    if (!is_dry_run) cp_async16(lists + i, part + i);
  cp_async_commit();
  cp_async_wait<0>();
  named_sync(BAR_WRK, NWT);
  if (pt == 0 && !is_dry_run) tr.stamp(TS_LISTS);
  if (w < (int)ns) {
    // 【注】越界的列表头用"与掩码"变成 KEY_NONE（q ≥ n_part 时掩码为 0），而不是条件选择；读取地址始终在列表区内（q < 160）。
    // (KEY_NONE past the lists by a mask over a load inside the lists' area, q < SEL_MAX_PARTS: no select against zero)
    static_assert(KEY_NONE == 0 && 32 * HEADS_PER_LANE <= SEL_MAX_PARTS, "the masked heads");
    // 【注】第 q 个列表在位置 w 的表头（第 0 个元素）。
    auto list_head = [&](uint32_t q) { return lists[((size_t)q * NSTEP + w) * TOPK] & lt_mask64(q, g.n_part); };
    // 【注】锦标赛：lane l 持有列表 l, l+32, l+64… 的当前表头；每轮全 warp 最大的表头就是下一名候选，它所在列表前进一格。
    // the top 16 of the SMs' sorted lists by a tournament: lane l holds the current heads of lists l, l + 32, ..; each
    // round the warp's largest head (keys are unique) is the next candidate and its list moves on one key
    uint64_t h[HEADS_PER_LANE];
    uint32_t at[HEADS_PER_LANE];
#pragma unroll
    // 【注】初始化：每个 lane 载入它的 5 个表头。
    for (int i = 0; i < HEADS_PER_LANE; i++) h[i] = list_head(lane + 32 * i), at[i] = 0;
    uint64_t c = KEY_NONE;
#pragma unroll 1
    // 【注】共 16 轮，每轮选出一名。
    for (int r = 0; r < TOPK; r++) {
      // 【注】先在本 lane 的 5 个表头里找最大者 lm 及其编号 li。
      uint64_t lm = h[0];
      int li = 0;
#pragma unroll
      for (int i = 1; i < HEADS_PER_LANE; i++)
        if (h[i] > lm) lm = h[i], li = i;
      // 【注】全 warp 最大值 mx；第 r 名放到 lane r 的 c 中。
      const uint64_t mx = warp_max64(lm);
      if (lane == r) c = mx;
      // 【注】持有 mx 的那个 lane（key 唯一，只有一个）把对应列表前进一格（读下一个元素，列表读完则为空）。
      // 【注】用展开循环 + "i == li" 比较代替 h[li] 下标，使 h/at 留在寄存器。
      if (lm == mx && mx != KEY_NONE) {
#pragma unroll
        for (int i = 0; i < HEADS_PER_LANE; i++)
          if (i == li) {
            at[i]++;
            h[i] = at[i] < TOPK ? lists[((size_t)(lane + 32 * i) * NSTEP + w) * TOPK + at[i]] : KEY_NONE;
          }
      }
    }
    // 【注】lane 0-15 把第 lane 名的 key 还原成 token id 和 logit。
    if (lane < TOPK) {
      const uint32_t rank = ~(uint32_t)c;
      // 【注】从名次反推 token id：名次 = (chunk×1024 + local%1024) × minor + local/1024，其中 minor = chunk/1024 + 1。
      // the rank back to the index: rank = (chunk * 1024 + local % 1024) * minor + local / 1024
      const uint32_t chunk = a.tab.topk_chunk, minor = chunk / TOPK_THREADS + 1;
      const uint32_t scan_thread = rank / minor, scan_iter = rank % minor;
      const uint32_t id = (scan_thread / TOPK_THREADS) * chunk + scan_iter * TOPK_THREADS + scan_thread % TOPK_THREADS;
      // 【注】写入候选 id 和 unary（bf16 logit 的 fp32 值）。
      ss.cand[w * TOPK + lane] = id;
      ss.unary[w * TOPK + lane] = order_value((uint32_t)(c >> 32));
    }
  }
  named_sync(BAR_WRK, NWT);
  if (pt == 0 && !is_dry_run) tr.stamp(TS_MERGE);
  // 【注】需要的行：第 s 步的前驱 p（第 0 步是 anchor，否则是第 s-1 步的候选 p）的 predecessor codebook 行、第 s 步候选 c 的 successor codebook 行、
  // 【注】第 s 步的 hidden projection 行；同时计算 walk 的噪声（它不依赖路径）。
  // the rows: predecessor p of step s (the anchor for step 0, else candidate p of step s - 1), candidate c of step s,
  // the hidden projection of step s; the walk's noise meanwhile (it does not depend on the path)
  // 【注】列表已合并完，ring 可以覆盖：依次放前驱行、候选行、hsel 行（每组 112 / 112 / 7 行，每行 528 字节）。
  uint8_t* prow = ring;  // (the lists are merged: the ring is free again)
  uint8_t* srow = prow + SEL_ROWS * SEL_ROW;
  uint8_t* hrow = srow + SEL_ROWS * SEL_ROW;
  const __nv_bfloat16* hsel = reinterpret_cast<const __nv_bfloat16*>(g.hsel);
  // 【注】每行连续 512 字节，一行一条 bulk copy，比 16 字节的 cp.async 请求少得多。
  // 【注】bulk copy 概念：cp.async.bulk 由硬件 DMA 搬运一整段连续内存，完成时在 mbarrier 上扣减"期望字节数"；
  // 【注】等待方只需等该 mbarrier 的阶段完成，就知道所有行都到了。
  // one bulk copy per row (a row is contiguous): far fewer requests than 16-byte copies
  constexpr int ROW_BYTES = RANK * 2;
  // 【注】总行数 = 112 前驱 + 112 候选 + ns 个 hsel。
  const int n_rows = 2 * nr + ns;
  // 【注】真跑时：线程 0 初始化 rows_bar（1 次 arrive），fence 使初始化可见，再 arrive + expect_tx 全部字节数；之后各线程发出的 bulk copy 落地即扣减字节。
  if (pt == 0 && !is_dry_run) {
    mbar_init(&ss.rows_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&ss.rows_bar, n_rows * ROW_BYTES);
  }
  // 【注】屏障初始化和 expect_tx 完成后，其他线程才能发 bulk copy。
  named_sync(BAR_WRK, NWT);
  // 【注】proxy fence：合并阶段对 ring（generic 读）要在异步 bulk copy 覆盖它之前完成。
  fence_async_smem();  // (the merge's reads of the lists in the ring before the copies overwrite them)
  // 【注】每个线程发若干行的 bulk copy（试跑时循环起点为 n_rows，即不发任何拷贝）。
  for (int r = is_dry_run ? n_rows : pt; r < n_rows; r += NWT) {
    const void* src;
    uint8_t* dst;
    // 【注】前驱行：第 0 步（r < 16）用 anchor token，否则用上一步的第 (r-16)%16 个候选（ss.cand[r-16]）。
    if (r < (int)nr) {  // the predecessors of step r / TOPK
      const int64_t pid = r < TOPK ? st.bonus : ss.cand[r - TOPK];
      src = a.tab.pred_cb + (size_t)pid * RANK, dst = prow + r * SEL_ROW;
    // 【注】候选行：successor codebook。
    } else if (r < 2 * (int)nr) {  // the candidates
      src = a.tab.succ_cb + (size_t)ss.cand[r - nr] * RANK, dst = srow + (r - nr) * SEL_ROW;
    // 【注】hsel 行：本步 hidden projection。
    } else {  // the steps' hidden projections
      src = hsel + (size_t)(r - 2 * nr) * RANK, dst = hrow + (r - 2 * nr) * SEL_ROW;
    }
    bulk_g2s(dst, src, ROW_BYTES, &ss.rows_bar);
  }
  // 【注】线程 pt < nr 计算 (第 pt/16 步, 第 pt%16 个候选) 的噪声；位置 = last_pos + 1 + 步号（即该 draft token 的位置）。
  if (pt < (int)nr) ss.noise[pt] = gumbel_noise(seed, st.last_pos + 1 + pt / TOPK, ss.cand[pt]);
  // 【注】真跑时等所有行落地（rows_bar 第 0 阶段）。
  if (!is_dry_run) mbar_wait(&ss.rows_bar, 0);
  named_sync(BAR_WRK, NWT);
  // 【注】selector 图：先就地算 P = bf16(pred × hsel)（逐元素），再对每步算 bf16(P × succ^T)（fp32 累加，与 cuBLAS bmm 的舍入一致），
  // 【注】加上 fp32 的 unary logit；warp s 负责第 s 步的 16×16 分数。
  // the selector graph: P = bf16(pred * hsel) (in place), then per step bf16(P x succ^T) in fp32 (cuBLAS's bmm) plus
  // the unary logits in fp32; warp s the 16 x 16 scores of step s
  // 【注】每次处理一对 bf16（一个 u32）：r = 前驱行号，k2 = 行内第几对；hsel 行取 r/16（同一步共用）。
  for (int i = pt; i < (int)nr * RANK / 2; i += NWT) {
    const int r = i / (RANK / 2), k2 = i % (RANK / 2);
    uint32_t* pw = reinterpret_cast<uint32_t*>(prow + r * SEL_ROW) + k2;
    const uint32_t h = *(reinterpret_cast<const uint32_t*>(hrow + (r / TOPK) * SEL_ROW) + k2);
    const uint32_t pv = pack_bf16x2(__fmul_rn(bf16lo(*pw), bf16lo(h)), __fmul_rn(bf16hi(*pw), bf16hi(h)));
    // 【注】试跑时不写 ring（只读）。
    if (!is_dry_run) *pw = pv;
  }
  named_sync(BAR_WRK, NWT);
  // 【注】16×16×256 的小矩阵乘：用 2 条 m16n8k16 MMA（候选 0-7、8-15 两个 n tile），沿 K = 256 循环 16 次。
  if (w < (int)ns) {
    float d[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    // 【注】ldmatrix 的 B 行地址：lane 0-7 / 8-15 / 16-23 / 24-31 分别给出 4 个 8×8 矩阵的行地址——
    // 【注】key = 候选号（lane 16 以上取 8-15），(lane/8)%2 选 K 的前/后 8 个值；于是 b0,b1 为候选 0-7、b2,b3 为候选 8-15。
    const int key = (lane % 8) + (lane / 16) * 8;
#pragma unroll 4
    for (int ks = 0; ks < RANK / 16; ks++) {
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      // 【注】A 片段：前驱行 lane%16，K 偏移 (lane/16)×8。
      ldsm_x4(prow + (w * TOPK + (lane % 16)) * SEL_ROW + (ks * 16 + (lane / 16) * 8) * 2, a0, a1, a2, a3);
      ldsm_x4(srow + (w * TOPK + key) * SEL_ROW + (ks * 16 + ((lane / 8) % 2) * 8) * 2, b0, b1, b2, b3);
      mma16816(d[0], a0, a1, a2, a3, b0, b1);
      mma16816(d[1], a0, a1, a2, a3, b2, b3);
    }
// 【注】累加器片段布局（m16n8）：第 e 个值位于行 p = lane/4 (+8 若 e ≥ 2)、列 c = (lane%4)×2 + (e&1)。
// 【注】分数 = unary[c] + bf16(交互项)，fp32 加法。
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int p = lane / 4 + (e >= 2 ? 8 : 0), c = nt * 8 + (lane % 4) * 2 + (e & 1);
        ss.scores[(w * TOPK + p) * TOPK + c] = __fadd_rn(ss.unary[w * TOPK + c], bf16_round(d[nt][e]));
      }
  }
  named_sync(BAR_WRK, NWT);
  if (pt == 0 && !is_dry_run) tr.stamp(TS_SCORES);
  // 【注】walk：每步在"实际走到的那一行"（上一步选中的候选所在行，第 0 步是 anchor 的行）上做 Gumbel-max。
  // 【注】由于一行的 argmax 与路径无关，先并行算出所有 (步, 前驱) 行的 argmax（相等取最小下标），再由一个线程查表得到路径；
  // 【注】同时把 selector 分数、候选和 unary 写回全局。
  // the walk: Gumbel-max over the realized row of each step (the row of the previous pick, the anchor's for step 0); a
  // row's pick does not depend on the path, so every (step, previous pick) row's argmax at once (the lowest index of
  // equal maxima), then the path by lookups; the selector's scores, candidates and unary logits stored meanwhile
  if (pt < (int)nr) {
    // 【注】线程 pt 负责第 pt/16 步、前驱 pt%16 的那一行。
    const int st_i = pt / TOPK;
    const float* row = ss.scores + pt * TOPK;
    float bx = -INFINITY;
    int bi = 0;
    for (int c = 0; c < TOPK; c++) {
      // 【注】temperature ≠ 0：score / temp + 噪声（Gumbel-max 采样）；temperature = 0：直接 argmax（贪心）。严格大于保证取最小下标。
      const float x = temp != 0.0f ? __fadd_rn(div_full(row[c], temp), ss.noise[st_i * TOPK + c]) : row[c];
      if (x > bx) bx = x, bi = c;
    }
    ss.pick[pt] = bi;
  }
  // 【注】写 selector 分数（全部 7×16×16）、候选 id、unary 到 SelectDesc 指向的缓冲（试跑跳过）。
  for (int i = is_dry_run ? nr * TOPK : pt; i < (int)(nr * TOPK); i += NWT) {
    reinterpret_cast<float*>(g.scores)[i] = ss.scores[i];
    if (i < (int)nr) {
      reinterpret_cast<int64_t*>(g.cand)[i] = ss.cand[i];
      reinterpret_cast<float*>(g.unary)[i] = ss.unary[i];
    }
  }
  named_sync(BAR_WRK, NWT);
  // 【注】线程 0 顺序查表得到路径：第 0 步用前驱 0（anchor 行——第 0 步 16 行内容相同），之后每步用上一步的选择。
  if (pt == 0) {
    int prev_pick = 0;
    for (int st_i = 0; st_i < (int)ns; st_i++) ss.path[st_i] = prev_pick = ss.pick[st_i * TOPK + prev_pick];
  }
  named_sync(BAR_WRK, NWT);
  // 【注】试跑到此结束（不写任何输出）。
  if (is_dry_run) return;
  if (pt == 0) tr.stamp(TS_WALK);
  // 【注】输出：先把上一次的候选位置的 draft logits 清成 -inf（新旧候选可能重合，所以必须先清后写，中间有屏障），
  // 【注】再在新候选位置写实际行分数，更新缓存候选、selector 行，最后写 draft token。
  // the outputs: the previous candidates' draft logits cleared first (an id can be old and new), then the realized
  // rows at the new candidates, the cached candidates, the rows, the drafts
  const size_t vocab = a.tab.vocab;
  // 【注】本请求的 draft logits 块 [ns][vocab]。
  float* dl = a.step.draft_logits + (size_t)st.req * ns * vocab;
  if (pt < (int)nr) dl[(size_t)(pt / TOPK) * vocab + ss.old_cand[pt]] = -INFINITY;
  named_sync(BAR_WRK, NWT);
  if (pt < (int)nr) {
    // 【注】第 s 步实际走到的行（前驱 = 上一步的选择，第 0 步为 0），其中候选 pt%16 的分数。
    const int s = pt / TOPK, prev_pick = s == 0 ? 0 : ss.path[s - 1];
    const float row = ss.scores[(s * TOPK + prev_pick) * TOPK + pt % TOPK];
    // 【注】稀疏 logits：只有 16 个候选位置有值，其余保持 -inf。target verify 端据此做拒绝采样（推测：这些分数作为 draft 分布的 logits）。
    dl[(size_t)s * vocab + ss.cand[pt]] = row;
    a.step.cached_cand[(size_t)st.req * nr + pt] = ss.cand[pt];
    // 【注】selector 行写到 batch 第 0 行（与 draft token 一样，只服务一个请求）。
    a.step.sel_scores[pt] = row;  // (batch row 0, as the drafts)
  }
  // 【注】第 pt 步的 draft token = 该步候选中路径选中的那个。
  if (pt < (int)ns) a.step.draft_tokens[pt] = ss.cand[pt * TOPK + ss.path[pt]];
  if (pt == 0) tr.stamp(TS_OUTPUT);
}

}  // namespace dk
