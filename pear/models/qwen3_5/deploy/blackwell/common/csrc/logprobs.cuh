// 【注】文件总览：本文件实现"每行 logits 的 top-k log-prob"，用来替换 vLLM 的 compute_topk_scores（请求了 logprobs=32 时走的快路径）。
// 【注】输入是一步的 logits 矩阵 [B, V]（B 行，每行一个位置在整个词表 V 上的打分），对每一行输出：
// 【注】(1) 被采样 token 本身的 logprob；(2) logit 最大的 k=32 个 token 的 id 和 logprob；(3) 被采样 token 的 rank（有多少个 logit >= 它）。
// 【注】logprob 的定义就是 log_softmax：logprob(x) = x - max - log(sum(exp(x - max)))，全程 fp32。
// 【注】调用方：nvfp4/runner.py 的 TopKLogProbs（DecodeLaunch.install 把 vLLM 的 compute_topk_scores 换成它，不满足条件时退回 vLLM 原实现）。
// 【注】这个文件里的通用小工具（LpGrp、lp_key、lp_pick、lp_combine、warp 排序等）也被 spec_sample.cuh（kernel 内的投机采样）复用。
// The top-k log-probs of a step's logits rows in one launch, as vLLM's compute_topk_scores computes them on its fast
// path: the sampled token, then the k largest logits by (logit desc, index asc) as torch.topk breaks ties; logprob =
// x - max - log(sum exp(x - max)) in fp32; the sampled token's rank, the count of logits >= its own.
#pragma once
// (after the checkpoint format's csrc/common.cuh, which every includer includes first)

namespace mk {

// 【注】k 固定为 32：正好一个 warp 32 条 lane，每条 lane 持有一个"键"，于是 top-32 列表可以完全放在一个 warp 的寄存器里用 shuffle 排序/合并。
constexpr int LP_K = 32;  // the head: one key per lane of a warp
// 【注】独立 kernel（topk_logprobs_kernel）每个 CTA 的线程数。
constexpr int LP_THREADS = 512;  // a standalone kernel's CTA
// 【注】每次搬运/读取都以 16 字节为单位（uint4）：bf16 时一个向量 8 个 logit，fp32 时 4 个。
constexpr int LP_VEC_BYTES = 16;     // the chunk in smem as 16-byte vectors of logits
// 【注】一个 CTA 负责的"块"（chunk）最多 2048 个 16 字节向量 = 32KB 共享内存；bf16 时即最多 16384 个 logit。
constexpr int LP_CHUNK_VECS = 2048;  // a CTA's chunk at most
// 【注】一行最多切成 32 个 chunk（每个 chunk 一个 CTA）；32 也恰好是一个 warp 的 lane 数，合并时 lane c 负责 chunk c。
constexpr int LP_MAX_CHUNKS = 32;  // CTAs per row at most
// 【注】shuffle / ballot 的全 warp 掩码，以及 fp32 的符号位。
constexpr uint32_t FULL_MASK = 0xffffffffu;
constexpr uint32_t SIGN_BIT = 0x80000000u;

// 【注】LpGrp：把"做一次 chunk 归约的一组线程"抽象出来。独立 kernel 里是整个 CTA（用 0 号 barrier）；
// 【注】在 megakernel 里则是 prologue warps 这一组线程（用自己的命名 barrier，bar.sync id, nthreads），
// 【注】因为 megakernel 的一个 CTA 里同时有别的 warp 在干别的事，不能用 __syncthreads() 把所有线程都拦住。
// 【注】NTH 是组内线程数（编译期常量），下面的各种"每线程份额"都由它推出。
// A thread group running a chunk reduction: NTH threads, its thread index and named barrier (barrier 0 in a standalone
// kernel's CTA, their own in the megakernel's prologue warps and the spec sampler's phases); its shares follow from NTH
template <int NTH>
struct LpGrp {
  // 【注】THREADS/WARPS：组内线程数和 warp 数。
  static constexpr int THREADS = NTH, WARPS = NTH / 32;
  // 【注】THREAD_VECS：一个 chunk 最多 LP_CHUNK_VECS 个向量，平均分给 NTH 个线程后每个线程最多处理几个向量。
  static constexpr int THREAD_VECS = LP_CHUNK_VECS / NTH;            // a thread's vectors of a chunk at most
  // 【注】PARTS_PER_WARP：合并一行时，一行最多 32 个 chunk 的部分结果平均分给各 warp，每个 warp 先合并几个。
  static constexpr int PARTS_PER_WARP = LP_MAX_CHUNKS / WARPS;       // a row's partials a warp merges
  // 【注】CAND：候选缓冲区大小。下面 lp_chunk 的剪枝保证"只有 k 个线程可能持有 top-k 的键"，所以候选数最多是
  // 【注】k 个线程 × 每线程的向量数 × 每向量的 bf16 个数（fp32 每向量元素更少，所以按 bf16 算是上界）。
  // the keys at or above the threshold lie in the k threads whose maxima reach it: k threads' logits (bf16) at most
  static constexpr int CAND = LP_K * THREAD_VECS * (LP_VEC_BYTES / (int)sizeof(__nv_bfloat16));
  // 【注】编译期检查：NTH 是 32 的倍数，chunk 的向量数能被线程数整除，32 个 chunk 能被 warp 数整除。
  static_assert(NTH % 32 == 0 && LP_CHUNK_VECS % NTH == 0 && LP_MAX_CHUNKS % WARPS == 0, "the group's shares");
  // 【注】tid：组内线程号（0..NTH-1）；bar：这组线程用的命名 barrier 编号。
  int tid, bar;
  // 【注】组内同步：PTX 的 bar.sync bar, NTH，只等这一组 NTH 个线程，不影响 CTA 里其它 warp。
  __device__ __forceinline__ void sync() const { named_sync(bar, NTH); }
};

// 【注】LpPartial：一个 chunk（一个 CTA）归约后的结果，写到全局内存，等该行最后完成的 CTA 来合并。
// 【注】m/s 是 online softmax 的两个统计量：max 和 sum(exp(x - max))；两个块的 (m, s) 可以无损合并（见 lp_combine）。
// 【注】count：本 chunk 里 logit >= 被采样 token 的 logit 的个数，各 chunk 相加就是 rank。
// 【注】key[32]：本 chunk 的 top-32 键，降序。
struct LpPartial {  // one chunk's reduction
  float m, s;       // max, sum of exp(x - m)
  uint32_t count;   // logits >= the sampled token's
  unsigned long long key[LP_K];  // the chunk's top k, descending
};

// 【注】"键"（key）是本文件的核心技巧：把 (logit, index) 打包成一个 64 位无符号整数，使"按无符号整数比大小"恰好等于"先按 logit 降序、同值按 index 升序"。
// 【注】高 32 位是 logit 的"保序位"：IEEE float 的位模式对负数是反序的，所以负数把全部位取反，非负数把符号位置 1，
// 【注】这样得到的 uint32 随 float 值单调递增（-inf 最小，+inf 最大）。
// 【注】低 32 位放 ~index：index 越小 ~index 越大，于是同 logit 时 index 小的键更大、排在前面，与 torch.topk 的平局规则一致。
// 【注】另外整数 0 这个键不大于任何真实键（非 NaN 的 logit，哪怕是 -inf，保序位都不为 0），代码里用 0 表示"空/无效"。
// a logit and its index as one key ordered as the head is: (order-preserving bits of x) << 32 | (~index)
__device__ __forceinline__ unsigned long long lp_key(float x, uint32_t idx) {
  const uint32_t u = __float_as_uint(x);
  // 【注】(int32_t)u >> 31 是算术右移：负数得到全 1，非负得到 0；再 | SIGN_BIT。负数：u ^ 全1 = ~u；非负：u ^ 0x80000000 = 置符号位。
  const uint32_t o = u ^ ((uint32_t)((int32_t)u >> 31) | SIGN_BIT);  // (negative: ~u, else u | sign)
  return ((unsigned long long)o << 32) | (unsigned long long)(~idx);
}
// 【注】lp_value：从键还原 logit（lp_key 高 32 位的逆变换）。~o 的最高位为 1 说明原来是负数（保序位最高位为 0），于是全部取反还原。
__device__ __forceinline__ float lp_value(unsigned long long k) {
  const uint32_t o = (uint32_t)(k >> 32);
  return __uint_as_float(o ^ ((uint32_t)((int32_t)~o >> 31) | SIGN_BIT));
}
// 【注】lp_index：从键还原 token index（低 32 位取反）。lp_float：bf16/fp32 统一转成 float。
__device__ __forceinline__ uint32_t lp_index(unsigned long long k) { return ~(uint32_t)k; }
__device__ __forceinline__ float lp_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float lp_float(float v) { return v; }

// 【注】lp_elem：取一个 16 字节向量里的第 e 个 logit。e 是运行时变量，如果写成数组下标 q[e]，编译器会把向量放到 local memory（很慢），
// 【注】所以这里用按位条件选择 x/y/z/w 四个 32 位字，再取高/低 16 位（bf16 的情形），全部留在寄存器里。
// logit e of a 16-byte vector (e at run time: selects, no local memory)
template <typename T>
__device__ __forceinline__ float lp_elem(const uint4& q, int e);
template <>
// 【注】bf16 版：一个 32 位字装两个 bf16。e 的 bit2、bit1 选第几个字（e/2），bit0 选高半（奇数）还是低半（偶数）；bf16hi/bf16lo 把 16 位放到 float 高位得到 float。
__device__ __forceinline__ float lp_elem<__nv_bfloat16>(const uint4& q, int e) {
  const uint32_t w = (e & 4) ? ((e & 2) ? q.w : q.z) : ((e & 2) ? q.y : q.x);
  return (e & 1) ? bf16hi(w) : bf16lo(w);
}
template <>
// 【注】fp32 版：一个向量 4 个 float，e 的低两位直接选字。
__device__ __forceinline__ float lp_elem<float>(const uint4& q, int e) {
  return __uint_as_float((e & 2) ? ((e & 1) ? q.w : q.z) : ((e & 1) ? q.y : q.x));
}

// 【注】这几个比较函数用 PTX 的 set.* 指令直接产生"全 1 / 全 0"的 32 位掩码，之后用按位与/或代替 if/三目选择。
// 【注】注释说明了原因：ptxas 对"与常数 0 做 select"会生成先清零再谓词写的序列，读得比 0 落地还早（一个编译器层面的冒险），所以统一改用掩码运算。
// 【注】lp_ge(a, b)：a >= b 时返回 0xFFFFFFFF，否则 0（含 NaN 时为 0）。
// Comparisons as all-ones / zero masks (set.*), and exp of a difference with -inf - -inf (NaN) as exp(-inf) = 0: no
// selects against a zero (ptxas: a CS2R zero then a predicated write, read sooner than the zero lands)
__device__ __forceinline__ uint32_t lp_ge(float a, float b) {
  uint32_t r;
  asm("set.ge.u32.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
// 【注】lp_lt(a, b)：有符号整数 a < b 时全 1，否则 0。后面大量用它做"下标是否越界"的掩码。
__device__ __forceinline__ uint32_t lp_lt(int a, int b) {
  uint32_t r;
  asm("set.lt.u32.s32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// 【注】lp_wide：把 32 位掩码扩成 64 位掩码，用来对 64 位键做按位与。
__device__ __forceinline__ unsigned long long lp_wide(uint32_t mask) { return ((unsigned long long)mask << 32) | mask; }
// 【注】lp_pick(mask, a, b)：mask 全 1 取 a，全 0 取 b；纯位运算版的 mask ? a : b。
// a where the mask is set, else b (bitwise: no select against a constant)
__device__ __forceinline__ float lp_pick(uint32_t mask, float a, float b) {
  return __uint_as_float((__float_as_uint(a) & mask) | (__float_as_uint(b) & ~mask));
}
__device__ __forceinline__ uint32_t lp_pick(uint32_t mask, uint32_t a, uint32_t b) { return (a & mask) | (b & ~mask); }
// 【注】lp_exp_diff(a, b) = exp(a - b)。当 a = b = -inf 时 a - b 是 NaN，fmaxf(NaN, -inf) 返回 -inf（fmaxf 遇到 NaN 返回另一个操作数），于是 exp 得 0：
// 【注】一个全是 -inf 的块对和没有贡献，而不是把整个和污染成 NaN。exp_tri 是在 common.cuh 里定义的、与 Triton 的 tl.exp 逐位一致的 exp（x*log2e 后 ex2.approx）。
__device__ __forceinline__ float lp_exp_diff(float a, float b) { return exp_tri(fmaxf(a - b, -INFINITY)); }

// 【注】lp_combine：online softmax 的合并公式。两块各自有 (m, s)，其中 s = sum exp(x - m)。
// 【注】合并后的 max 为 mm = max(m, m2)，和要换到同一基准：s * exp(m - mm) + s2 * exp(m2 - mm)。
// 【注】因为这个运算满足交换律，下面用 xor 蝶形归约时两端算出的结果完全相同（确定性）。
// (max, sum of exp(x - max)) of two parts (exp as vLLM's log-softmax: tl.exp); a part with no finite logit adds nothing
__device__ __forceinline__ void lp_combine(float& m, float& s, float m2, float s2) {
  const float mm = fmaxf(m, m2);
  s = s * lp_exp_diff(m, mm) + s2 * lp_exp_diff(m2, mm);
  m = mm;
}

// 【注】warp_sort_desc：一个 warp 的 32 个键（每 lane 一个）用双调排序（bitonic sort）排成降序，lane 0 最大。
// 【注】双调排序是固定的比较-交换网络：每一步 lane 与 lane ^ stride 交换数据（__shfl_xor_sync），按规则保留较大或较小者。
// 【注】共 log2(32)*(log2(32)+1)/2 = 15 步。#pragma unroll 1 表示不展开循环，换取更小的代码体积（megakernel 对指令缓存很敏感）。
// a warp's 32 keys (one per lane) sorted descending by lane: the bitonic network over shuffles (rolled: small code)
__device__ __forceinline__ unsigned long long warp_sort_desc(unsigned long long v, int lane) {
#pragma unroll 1
  for (int size = 2; size <= 32; size <<= 1)
#pragma unroll 1
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      // 【注】o：配对 lane（lane ^ stride）上的键。
      const unsigned long long o = __shfl_xor_sync(FULL_MASK, v, stride);
      // 【注】keeps_larger：这一对里本 lane 是否保留较大值。由 lane 在当前 size 子序列里属于升序段还是降序段、以及它在这对里是前一个还是后一个共同决定；
      // 【注】这样的排列使最终结果整体降序。
      const bool keeps_larger = ((lane & size) == 0) == ((lane & stride) == 0);  // (of the pair)
      v = keeps_larger ? (v > o ? v : o) : (v < o ? v : o);
    }
  return v;
}
// 【注】warp_merge_desc：a、b 各是 32 个降序键（lane i 拿第 i 大），求两者并集的前 32 大，结果仍按 lane 降序。
// 【注】做法是双调合并：把 b 反转（lane i 拿 b 的第 31-i 个，变成升序），再与 a 逐位取 max——
// 【注】降序列与升序列逐位取 max 得到的 32 个值恰好是并集的前 32 大，且构成一个双调序列；之后只需 5 步半清洗（half-cleaner）就能排好序。
// two descending lists a, b (lane i: the i-th) into the top 32 of their union, descending
__device__ __forceinline__ unsigned long long warp_merge_desc(unsigned long long a, unsigned long long b, int lane) {
  const unsigned long long r = __shfl_sync(FULL_MASK, b, 31 - lane);  // b reversed: a | r is bitonic
  unsigned long long v = a > r ? a : r;                               // the top 32, as a bitonic sequence
  // 【注】双调合并的 5 步：stride = 16, 8, 4, 2, 1，每步前半保留较大、后半保留较小，最终降序。
#pragma unroll 1
  for (int stride = 16; stride > 0; stride >>= 1) {
    const unsigned long long o = __shfl_xor_sync(FULL_MASK, v, stride);
    v = ((lane & stride) == 0) ? (v > o ? v : o) : (v < o ? v : o);
  }
  return v;
}
// 【注】lp_tree_merge：各 warp 已在 sh[w] 放好自己的降序 top-32，两两树形合并：第一轮 warp 0 合并 warp 1、warp 2 合并 warp 3……
// 【注】下一轮 warp 0 合并 warp 2……直到 sh[0] 里是所有 warp 的并集 top-32。每轮后全组同步，所以所有线程都必须走到 barrier。
// the warps' descending lists sh[w] merged pairwise into sh[0], the top k of their union (all threads at the barriers)
template <int NTH>
__device__ __forceinline__ void lp_tree_merge(const LpGrp<NTH>& g, unsigned long long (*sh)[LP_K]) {
  const int warp = g.tid >> 5, lane = g.tid & 31;
#pragma unroll 1
  for (int d = 1; d < LpGrp<NTH>::WARPS; d <<= 1) {
    // 【注】(warp & (2d-1)) == 0：本轮负责合并的 warp（下标是 2d 的倍数），把 warp + d 的列表并进来。
    if ((warp & (2 * d - 1)) == 0) sh[warp][lane] = warp_merge_desc(sh[warp][lane], sh[warp + d][lane], lane);
    g.sync();
  }
}

// 【注】LpSmem：独立 kernel 一个 CTA（一个 chunk）用的共享内存。小字段放前面，大块的 chunk 数据 x 放最后。
// A group's shared memory for its chunk's reduction (topk_logprobs_kernel), the small fields before the chunk
template <int NTH>
struct LpSmem {
  static constexpr int W = LpGrp<NTH>::WARPS;
  // 【注】bar：TMA 批量拷贝用的 mbarrier（硬件计数屏障，等待"期望的字节数到齐"）。n：候选缓冲区里当前有几个键（原子计数）。
  // 【注】is_last_cta：本 CTA 是不是该行最后完成的那个（决定谁来做合并）。
  uint64_t bar;
  uint32_t n;
  uint32_t is_last_cta;
  // 【注】每个 warp 的 (max, sum exp)、count，以及每个 warp 的 top-32 键。
  float m[W], s[W];                             // per warp: max, sum of exp
  uint32_t c[W];                                // per warp: the logits >= the threshold
  unsigned long long key[W][LP_K];
  // 【注】cand：所有 >= 阈值的候选键（大小见 LpGrp::CAND）；x：本 chunk 的 logits，按 16 字节向量存。
  unsigned long long cand[LpGrp<NTH>::CAND];    // the keys >= the threshold
  uint4 x[LP_CHUNK_VECS];                       // the chunk, 16-byte vectors
};

// 【注】lp_chunk_issue（只由 0 号线程调用）：用 Blackwell/Hopper 的 TMA 批量拷贝（cp.async.bulk）把本 chunk 的向量 [v0, v1) 从全局内存异步搬到 sh.x。
// 【注】流程：初始化 mbarrier（期望 1 个到达者）→ fence 让异步代理看到初始化 → 声明期望传输的字节数 → 发起拷贝，拷贝完成时硬件自动在 mbarrier 上计数。
// 【注】其它线程之后用 mbar_wait 等待 phase 0 完成即可读 sh.x。每次 launch 只用一次，所以在这里现场初始化。
// thread 0: the chunk's bulk copy (row x's vectors [v0, v1)) into sh.x on sh.bar (initialized here: one use per launch)
template <typename T, int NTH>
__device__ __forceinline__ void lp_chunk_issue(const T* x, int v0, int v1, LpSmem<NTH>& sh) {
  mbar_init(&sh.bar, 1);
  // 【注】fence.mbarrier_init：保证 mbarrier 的初始化对随后的异步拷贝（async proxy）可见，否则 TMA 可能对着未初始化的屏障计数。
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const uint32_t bytes = (uint32_t)(v1 - v0) * LP_VEC_BYTES;
  mbar_expect_tx(&sh.bar, bytes);
  bulk_g2s(sh.x, reinterpret_cast<const uint4*>(x) + v0, bytes, &sh.bar);
  // 【注】候选计数清零（后续 lp_chunk 在 barrier 之后才 atomicAdd，所以这里写 0 是安全的）。
  sh.n = 0u;
}

// 【注】lp_chunk：一个 chunk 的完整归约。分三遍扫描共享内存里的 chunk：
// 【注】第 1 遍：每个线程求自己负责元素的 max（同值取第一个 index）；
// 【注】第 2 遍：每个线程求 sum(exp(x - 自己的 max)) 和 "logit >= xs（被采样 token 的 logit）" 的个数；
// 【注】然后求阈值 theta = 各线程 max 中第 k 大的那个（以键比较）。关键观察：恰好有 k 个线程的 max >= theta，
// 【注】所以 chunk 里 >= theta 的键至少有 k 个（top-k 全都 >= theta），而且这些键只可能出现在这 k 个线程的元素里（其它线程的 max 都 < theta）。
// 【注】第 3 遍：把 >= theta 的元素收集成候选，最后对候选求 top-k，结果放在 sh.key[0]。
// 【注】这样避免了对整个 chunk 做排序，只需排序很少的候选。
// The chunk [v0, v1) of a row of V logits (lp_chunk_issue's copy, then a barrier), every thread: each thread's max
// (first index at a tie), sum of exp (vLLM's tl.exp) and count of logits >= xs; the threshold, the k-th largest of the
// threads' maxima (only those k threads hold keys >= it); the top k of the candidates at or above it into sh.key[0]
template <typename T, int NTH>
__device__ void lp_chunk(const LpGrp<NTH>& g, int V, int v0, int v1, float xs, LpSmem<NTH>& sh) {
  // 【注】E：每个向量的 logit 数（bf16 为 8，fp32 为 4）。
  constexpr int E = LP_VEC_BYTES / sizeof(T), NT_ = LpGrp<NTH>::THREADS;  // logits per vector, the group's threads
  const int tid = g.tid, warp = tid >> 5, lane = tid & 31;
  // 【注】等 TMA 拷贝完成（mbarrier 的 phase 0 翻转）。
  mbar_wait(&sh.bar, 0);
  // 【注】第 1 遍：线程 tid 处理向量 v0+tid, v0+tid+NTH, ...（跨步分配，相邻线程读相邻向量，避免 bank 冲突）。mi = -1 表示还没见到任何元素。
  float m = -INFINITY;
  int mi = -1;
#pragma unroll 1
  for (int v = v0 + tid; v < v1; v += NT_) {
    const uint4 q = sh.x[v - v0];
#pragma unroll
    for (int e = 0; e < E; e++) {
      const float f = lp_elem<T>(q, e);
      // 【注】v*E+e < V：最后一个向量可能越过行尾（V 不一定是 E 的倍数），越界元素跳过。f > m 用严格大于，所以同值保留先见到的（更小的）index。
      if (v * E + e < V && (f > m || mi < 0)) m = f, mi = v * E + e;
    }
  }
  // 【注】本线程 max 的键；如果这个线程一个元素都没有（mi = -1），lp_lt(-1, mi) 为 0，键被清成 0（空键）。
  const unsigned long long kmax = lp_key(m, (uint32_t)mi) & lp_wide(lp_lt(-1, mi));  // (0: no logit)
  // 【注】第 2 遍：s 是相对本线程 max 的 exp 和；cnt 是 >= xs 的个数（rank 的部分和）。越界元素用 in_row_mask 清零而不是用 if。
  float s = 0.f;
  uint32_t cnt = 0u;
#pragma unroll 1
  for (int v = v0 + tid; v < v1; v += NT_) {
    const uint4 q = sh.x[v - v0];
#pragma unroll
    for (int e = 0; e < E; e++) {
      const float f = lp_elem<T>(q, e);
      const uint32_t in_row_mask = lp_lt(v * E + e, V);
      // 【注】把 exp 值按位与掩码：越界时得到 0.0f 的位模式。
      s += __uint_as_float(__float_as_uint(lp_exp_diff(f, m)) & in_row_mask);
      // 【注】lp_ge 返回全 1/0，& 1u 后就是 1/0。
      cnt += lp_ge(f, xs) & in_row_mask & 1u;
    }
  }
  // 【注】warp 内用 xor 蝶形归约合并 32 个线程的 (m, s) 和 cnt；固定的 shuffle 树保证结果与执行时序无关（确定性）。
  // the warp's stats (one shuffle tree: a deterministic order); the threshold: the k-th largest of the threads' maxima
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lp_combine(m, s, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, s, o));
    cnt += __shfl_xor_sync(FULL_MASK, cnt, o);
  }
  // 【注】每个 warp 的 lane 0 写出本 warp 的统计量；同时每个 warp 把 32 个线程的 max 键排序，存入 sh.key[warp]。
  if (lane == 0) sh.m[warp] = m, sh.s[warp] = s, sh.c[warp] = cnt;
  sh.key[warp][lane] = warp_sort_desc(kmax, lane);
  // 【注】组同步后把各 warp 的排序结果树形合并，sh.key[0] 就是"所有线程的 max 中最大的 32 个"，其第 32 个（下标 LP_K-1）就是阈值 theta。
  g.sync();
  lp_tree_merge(g, sh.key);
  const unsigned long long theta = sh.key[0][LP_K - 1];
  // 【注】theta 的 logit 值，用作快速的 float 预筛。若线程数不足 k（有线程没有元素），theta 可能是 0 键，lp_value(0) 得到 NaN，fmaxf 把它变成 -inf（即不过滤）。
  const float theta_x = fmaxf(lp_value(theta), -INFINITY);  // (0, fewer than k threads hold logits: NaN -> -inf)
  // 【注】第 3 遍：先用 float 比较 >= theta_x 给向量里的 E 个元素算出命中位图 hit（一位一个元素），再逐个处理命中的元素。
#pragma unroll 1
  for (int v = v0 + tid; v < v1; v += NT_) {
    const uint4 q = sh.x[v - v0];
    uint32_t hit = 0u;
#pragma unroll
    for (int e = 0; e < E; e++) hit |= lp_lt(v * E + e, V) & lp_ge(lp_elem<T>(q, e), theta_x) & (1u << e);
    // 【注】遍历 hit 中每个置 1 的位：__ffs 找最低位（1-based），hit &= hit - 1 清掉最低位。
#pragma unroll 1
    for (; hit != 0u; hit &= hit - 1u) {
      const int e = __ffs(hit) - 1;
      const unsigned long long k = lp_key(lp_elem<T>(q, e), (uint32_t)(v * E + e));
      // 【注】再用完整键比较一次（float 相等但 index 更大的会被这里排除），通过的写入候选缓冲区；atomicAdd 在共享内存上分配写入位置。
      if (k >= theta) sh.cand[atomicAdd(&sh.n, 1u)] = k;
    }
  }
  g.sync();
  // 【注】对候选求 top-k：warp w 依次处理第 w、w+W、w+2W…批（每批 32 个候选，一 lane 一个），先排序再与自己已有的 top-32 合并；
  // 【注】最后各 warp 的结果再树形合并到 sh.key[0]。候选写入顺序依赖原子操作的时序，但 top-k 结果只取决于候选集合，所以输出仍是确定的。
  // the candidates' top k: warp w merges batches w, w + the warps, ... of k keys, then the warps' heads in a tree
  const uint32_t n = sh.n;
  unsigned long long h = 0ull;
#pragma unroll 1
  for (uint32_t b = (uint32_t)warp * LP_K; b < n; b += NT_) {
    // 【注】超出 n 的 lane 读 n-1（防越界）并把键清成 0（空键）。
    const unsigned long long k = sh.cand[min(b + lane, n - 1u)] & lp_wide(lp_lt((int)(b + lane), (int)n));
    h = warp_merge_desc(h, warp_sort_desc(k, lane), lane);
  }
  sh.key[warp][lane] = h;
  g.sync();
  lp_tree_merge(g, sh.key);
}

// 【注】lp_cta_stats（由一个 warp 执行）：把 sh 里各 warp 的 (max, sum exp, count) 合并成整个组的。lane w 取 warp w 的值，lane >= W 的填"空"（-inf, 0, 0），
// 【注】再用固定 shuffle 树归约，每条 lane 都得到同一个结果。
// a warp: the CTA's (max, sum of exp) and count from the warps' in sh (lane w: warp w's; a deterministic shuffle tree)
template <int NTH>
__device__ __forceinline__ void lp_cta_stats(const LpSmem<NTH>& sh, int lane, float& m, float& s, uint32_t& c) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const uint32_t has_warp_mask = lp_lt(lane, W);
  const int w = min(lane, W - 1);
  m = __uint_as_float((__float_as_uint(sh.m[w]) & has_warp_mask) | (__float_as_uint(-INFINITY) & ~has_warp_mask));
  s = __uint_as_float(__float_as_uint(sh.s[w]) & has_warp_mask);
  c = sh.c[w] & has_warp_mask;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lp_combine(m, s, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, s, o));
    c += __shfl_xor_sync(FULL_MASK, c, o);
  }
}

// 【注】lp_merge_row：该行最后完成的 CTA 用它合并本行所有 chunk 的 LpPartial。
// 【注】每个 warp 负责 PW 个 chunk（warp, warp+W, ...），先把它们的 top-32 两两合并、(m, s) 和 count 累加；
// 【注】再把各 warp 的结果树形合并。最终 top-k 在 sh.key[0]，warp 0 得到整行的 M（max）、S（sum exp）、C（>= 被采样 logit 的总个数，即 rank）。
// 【注】所有部分结果先全部发出 load 再合并，合并顺序固定，所以结果确定。
// A row's partials (part[0 .. chunks)) merged by the CTA (every thread, one order): its top k into sh.key[0], warp 0
// its (max, sum of exp) and count (lp_cta_stats over the warps' merges)
template <int NTH>
__device__ __forceinline__ void lp_merge_row(const LpGrp<NTH>& g, const LpPartial* part, int chunks, LpSmem<NTH>& sh,
                                             float& M, float& S, uint32_t& C) {
  constexpr int PW = LpGrp<NTH>::PARTS_PER_WARP, W = LpGrp<NTH>::WARPS;
  const int warp = g.tid >> 5, lane = g.tid & 31;
  unsigned long long pk[PW];
  float qm[PW], qs[PW];
  uint32_t qc[PW];
#pragma unroll
  for (int q = 0; q < PW; q++) {
    const int c = warp + q * W;
    // 【注】c >= chunks 的槽是"死槽"：键清 0、max 置 -inf、sum 和 count 置 0，不影响合并结果。
    const uint32_t has_chunk_mask = lp_lt(c, chunks);  // (a dead slot: no keys, max -inf, sum and count 0)
    const LpPartial& pq = part[min(c, chunks - 1)];
    // 【注】__ldcg：绕过 L1、从 L2 读（cache global）。因为这些部分结果是别的 SM 刚写的，L1 不保证一致，必须走 L2。
    pk[q] = __ldcg(&pq.key[lane]) & lp_wide(has_chunk_mask);
    qm[q] = __uint_as_float((__float_as_uint(__ldcg(&pq.m)) & has_chunk_mask) |
                            (__float_as_uint(-INFINITY) & ~has_chunk_mask));
    qs[q] = __uint_as_float(__float_as_uint(__ldcg(&pq.s)) & has_chunk_mask);
    qc[q] = __ldcg(&pq.count) & has_chunk_mask;
  }
  unsigned long long h = pk[0];
  float m = qm[0], s = qs[0];
  uint32_t c = qc[0];
#pragma unroll
  for (int q = 1; q < PW; q++) {
    h = warp_merge_desc(h, pk[q], lane);
    lp_combine(m, s, qm[q], qs[q]);
    c += qc[q];
  }
  sh.key[warp][lane] = h;
  if (lane == 0) sh.m[warp] = m, sh.s[warp] = s, sh.c[warp] = c;
  g.sync();
  lp_tree_merge(g, sh.key);
  if (warp == 0) lp_cta_stats(sh, lane, M, S, C);
}

// 【注】lp_row_out（warp 0）：写出一行的结果。输出布局为 [1 + k]：第 0 个是被采样 token（id 为 sel，logprob 为 xs - M - log S），
// 【注】第 1..k 个是 top-k（lane i 写第 1+i 个），rank 写 C。lse = log(S)，logprob = (x - M) - lse。
// warp 0: a row's outputs from its merged head (sh.key[0]) and (M, S): the sampled token sel (logit xs, rank C) first
template <int NTH>
__device__ __forceinline__ void lp_row_out(const LpSmem<NTH>& sh, int lane, float M, float S, int64_t sel, float xs, int64_t C,
                                           int64_t* rid, float* rlp, int64_t* rank) {
  const unsigned long long h = sh.key[0][lane];
  const float lse = logf(S);
  rid[1 + lane] = (int64_t)lp_index(h);
  rlp[1 + lane] = (lp_value(h) - M) - lse;
  if (lane == 0) {
    rid[0] = sel;
    rlp[0] = (xs - M) - lse;
    *rank = C;
  }
}

// 【注】topk_logprobs_kernel：独立 kernel。网格大小 = 行数 B × 每行 chunk 数，一个 CTA 处理 (row, chunk)。
// 【注】每个 CTA 把自己 chunk 的归约结果写成 LpPartial，然后对该行的计数器 row_done[row] 做 atomicAdd；
// 【注】拿到"最后一个"的 CTA 负责合并整行并写输出，最后把计数器复位为 0，供下一次 launch 复用（不需要每次 launch 前清零）。
// 【注】这是 CUDA 里常见的"最后一个块做收尾"（threadfence reduction）模式。
// CTA (row, chunk) reduces its chunk into a partial; the row's last CTA to finish (a counter) merges the row's partials
// and writes the outputs (the counter back to 0 for the next launch)
template <typename T>
__global__ void __launch_bounds__(LP_THREADS) topk_logprobs_kernel(const T* logits, int64_t stride, const int64_t* sampled,
                                                                    int V, int chunks, LpPartial* part, uint32_t* row_done,
                                                                    int64_t* ids, float* logprobs, int64_t* ranks) {
  constexpr int E = LP_VEC_BYTES / sizeof(T);
  __shared__ LpSmem<LP_THREADS> sh;
  const LpGrp<LP_THREADS> g{(int)threadIdx.x, 0};
  // 【注】blockIdx.x 拆成 (row, chunk)。
  const int row = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const T* x = logits + (int64_t)row * stride;
  // 【注】nvec：一行的 16 字节向量数（向上取整）。v0/v1：本 chunk 负责的向量区间，用 64 位整数做乘除，把 nvec 尽量均分到 chunks 份。
  const int nvec = (V + E - 1) / E;
  const int v0 = (int)((int64_t)nvec * chunk / chunks), v1 = (int)((int64_t)nvec * (chunk + 1) / chunks);
  // 【注】0 号线程发起 TMA 拷贝；同时所有线程直接从全局内存读出被采样 token 的 logit xs（每个线程读同一个地址，走缓存广播）。
  if (threadIdx.x == 0) lp_chunk_issue(x, v0, v1, sh);
  const int64_t sel = sampled[row];
  const float xs = lp_float(x[sel]);
  // 【注】__syncthreads 保证 mbarrier 初始化、sh.n 清零对所有线程可见后才开始 lp_chunk。
  __syncthreads();
  lp_chunk<T>(g, V, v0, v1, xs, sh);
  // 【注】part[blockIdx.x]：本 CTA 的部分结果槽位（按 row*chunks + chunk 排）。
  LpPartial& p = part[blockIdx.x];
  if (warp == 0) {
    float pm, ps;
    uint32_t pc;
    lp_cta_stats(sh, lane, pm, ps, pc);
    p.key[lane] = sh.key[0][lane];
    if (lane == 0) p.m = pm, p.s = ps, p.count = pc;
    // 【注】__threadfence：保证部分结果对其它 SM 可见之后，再去递增计数器。否则最后一个 CTA 可能读到没写完的部分结果。
    __threadfence();  // the partial before the count
    __syncwarp();
    // 【注】atomicAdd 返回旧值；旧值等于 chunks-1 说明自己是最后一个完成的。
    if (lane == 0) sh.is_last_cta = atomicAdd(&row_done[row], 1u) == (uint32_t)chunks - 1;
  }
  __syncthreads();
  if (!sh.is_last_cta) return;
  // 【注】只有最后完成的 CTA 继续。再做一次 __threadfence（与上面配对），保证随后读到的是其它 CTA 已写好的部分结果。
  // the row's last CTA: every partial's loads first, merged in one order (deterministic)
  __threadfence();
  float M, S;
  uint32_t C;
  lp_merge_row(g, part + (int64_t)row * chunks, chunks, sh, M, S, C);
  if (warp != 0) return;
  lp_row_out(sh, lane, M, S, sel, xs, (int64_t)C, ids + (int64_t)row * (LP_K + 1), logprobs + (int64_t)row * (LP_K + 1),
             ranks + row);
  // 【注】计数器复位为 0：下次 launch 又从 0 开始计数。
  if (lane == 0) row_done[row] = 0u;
}

}  // namespace mk

// 【注】以下是 PyTorch 侧的 host 代码，编译仅设备端 cubin（定义了 PEAR_DEVICE_ONLY）时被排除。
#ifndef PEAR_DEVICE_ONLY  // the torch host code (left out of a device-only cubin)
// The op: logits [B, V] (bf16 or fp32, 16-byte aligned rows), the sampled token per row, the workspace (partials, row
// counters at zero) and the CTAs per row asked for (raised to what a chunk's smem holds); its outputs ids and logprobs
// [B, 1 + k], ranks [B]
// 【注】mk_topk_logprobs：注册为 torch.ops.pear_deploy_blackwell_nvfp4.topk_logprobs（见 nvfp4/csrc/megakernel.cu 末尾的 TORCH_LIBRARY）。
// 【注】part 是部分结果的工作区，row_done 是每行的计数器（要求初始为 0，kernel 结束时自己复位）。输出 ids/logprobs 形状 [B, 1+k]，ranks 形状 [B]。
inline void mk_topk_logprobs(torch::Tensor logits, torch::Tensor sampled, torch::Tensor part, torch::Tensor row_done, int64_t chunks,
                      torch::Tensor ids, torch::Tensor logprobs, torch::Tensor ranks) {
  // 【注】把当前 CUDA 设备切到 logits 所在的设备。
  const at::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1 && sampled.scalar_type() == torch::kInt64, "logits / sampled");
  // 【注】per_vec：一个 16 字节向量里的元素个数；要求每行起始地址 16 字节对齐，TMA 批量拷贝和 uint4 读取都依赖它。
  const int64_t per_vec = mk::LP_VEC_BYTES / logits.element_size();
  TORCH_CHECK(logits.stride(0) % per_vec == 0 && reinterpret_cast<uintptr_t>(logits.data_ptr()) % mk::LP_VEC_BYTES == 0,
              "logits rows 16-byte aligned");
  const int B = (int)logits.size(0), V = (int)logits.size(1);
  const int64_t nvec = (V + per_vec - 1) / per_vec;
  // 【注】chunks 的修正：至少要多到每个 chunk 不超过 LP_CHUNK_VECS 个向量（放得进共享内存），至多等于向量数（每个 chunk 至少一个向量）。
  chunks = std::min(std::max(chunks, (nvec + mk::LP_CHUNK_VECS - 1) / mk::LP_CHUNK_VECS), nvec);
  TORCH_CHECK(chunks <= mk::LP_MAX_CHUNKS && (int64_t)mk::LP_CHUNK_VECS * chunks >= nvec, "a row's chunks");
  // 【注】工作区必须能放下 B*chunks 个 LpPartial；计数器至少 B 个。
  TORCH_CHECK(part.numel() * part.element_size() >= (int64_t)sizeof(mk::LpPartial) * B * chunks, "workspace");
  TORCH_CHECK(row_done.numel() >= B, "row counters");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto* pp = reinterpret_cast<mk::LpPartial*>(part.data_ptr());
  auto* rd = reinterpret_cast<uint32_t*>(row_done.data_ptr());
  // 【注】按 dtype 实例化 bf16 或 fp32 版本的 kernel，在当前 stream 上发射 B*chunks 个 CTA，每个 512 线程。
  if (logits.scalar_type() == torch::kBFloat16)
    mk::topk_logprobs_kernel<__nv_bfloat16><<<B * (int)chunks, mk::LP_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), logits.stride(0), sampled.data_ptr<int64_t>(), V, (int)chunks,
        pp, rd, ids.data_ptr<int64_t>(), logprobs.data_ptr<float>(), ranks.data_ptr<int64_t>());
  else
    mk::topk_logprobs_kernel<float><<<B * (int)chunks, mk::LP_THREADS, 0, stream>>>(
        logits.data_ptr<float>(), logits.stride(0), sampled.data_ptr<int64_t>(), V, (int)chunks, pp, rd,
        ids.data_ptr<int64_t>(), logprobs.data_ptr<float>(), ranks.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif  // PEAR_DEVICE_ONLY
