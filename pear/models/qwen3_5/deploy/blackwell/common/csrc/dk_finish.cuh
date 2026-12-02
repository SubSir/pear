// 【注】本文件概览：GEMV tile 的 "finisher"。一个输出 tile（128 行权重 × n 个 token）的 K 被拆给多个 SM（split-K），每个 SM 的部分和叫一个 part；
// 【注】dk_gemv.cuh 的 reduce_part 让最后到达的 part 拿到完整和 v，然后调用这里的 finish_*，把结果做后处理并写回全局内存。
// 【注】执行者：epilogue warpgroup（warp 4..7，128 个线程），线程 ept 负责 tile 的第 ept 行，v[t] 是这一行对第 t 个 B 行（token）的和。
// 【注】数值上刻意复刻 vLLM 跑 draft 时的 kernel：Inductor 融合 kernel 中间量用 fp32、每个存出的张量只舍入一次 bf16；cuBLAS 的 bf16 GEMM 输出。
// 【注】本文件在 common/ 下，被 nvfp4 与 bf16 两种 draft 共用；它没有自己的 include，依赖包含者先 include 本格式的 dk_gemv.cuh（Smem、GemvDesc 等定义来自那里）。
// The finishers of the GEMV tiles: what the last split-K part of a tile does with its sums (thread ept = the tile's row
// ept, v[t] = the row's sum for B row t), with the arithmetic of the kernels vLLM runs for the draft (Inductor's fused
// kernels of the compiled draft: fp32 intermediates, one bf16 rounding per stored tensor; cuBLAS's bf16 GEMM outputs).
#pragma once
// (after the checkpoint format's draft/csrc/dk_gemv.cuh, which every includer includes first)

namespace dk {

// 【注】bf16x8：一个 uint4（16 字节）里的 8 个 bf16 → 8 个 fp32。bf16 就是 fp32 的高 16 位，所以低半字左移 16 位、高半字直接屏蔽低 16 位即可。
// 8 bf16 values as fp32
__device__ __forceinline__ void bf16x8(uint4 u, float* v) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; j++) v[2 * j] = bf16lo(w[j]), v[2 * j + 1] = bf16hi(w[j]);
}
// 【注】pack_bf16x8：8 个 fp32 → 就近舍入成 bf16 并打包进一个 uint4。
// 8 fp32 values as bf16 (rounded)
__device__ __forceinline__ uint4 pack_bf16x8(const float* v) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

// 【注】StepState：本步（一次 proposal）从 vLLM 的设备张量读来的标量。
// ---- the step's scalars, read from vLLM's device tensors ----
struct StepState {
  // 【注】n_ctx：本步 target 验证的 token 数（要写进 draft KV cache 的上下文 token 上限）；n_valid：其中被接受的个数 = n_ctx - num_rejected；req：请求的状态槽。
  uint32_t n_ctx, n_valid, req;
  int64_t last_pos;  // L: the last committed token's position; the query block sits at L + 1 .. L + QB
  int32_t bonus;     // the anchor token
};
// 【注】step_state：每个需要的角色各自调用一次（都是 __ldcg 读全局）。
__device__ __forceinline__ StepState step_state(const DkArgs& a) {
  StepState s;
  s.n_ctx = a.step.n_ctx;
  // 【注】被接受的 token 数。
  s.n_valid = s.n_ctx - (uint32_t)__ldcg(a.step.num_rejected);
  s.req = (uint32_t)__ldcg(a.step.idx_mapping);
  // 【注】最后一个被接受（已提交）token 的位置 L，query block 位于 L + 1 .. L + 8。
  s.last_pos = __ldcg(a.step.positions + s.n_valid - 1);
  // 【注】anchor（query block 的第 0 个 token）：有采样结果时取最新采样的 token（bonus_row 模式下取本步采样行的第 ns-1 项，否则按请求槽取 last_sampled），否则取 next_prefill（推测：对应 prefill 刚结束、还没有采样结果的情况）。
  const int32_t ns = __ldcg(a.step.num_sampled);
  s.bonus = ns > 0 ? (int32_t)__ldcg(a.step.last_sampled + (a.step.bonus_row ? (uint32_t)(ns - 1) : s.req))
                   : __ldcg(a.step.next_prefill + s.req);
  return s;
}
// 【注】query_id：第 0 个是 anchor，其余 7 个都是 mask token（DFlash 一次并行预测这 7 个位置）。
// 【注】query_pos：第 t 个 query token 的 RoPE 位置 L + 1 + t，并夹到 max_model_len - 1 以内（与 vLLM 的 prepare_dflash_inputs 一致）。
// query token t's id and its rotary position (clamped as prepare_dflash_inputs does)
__device__ __forceinline__ int32_t query_id(const DkArgs& a, const StepState& s, int t) { return t == 0 ? s.bonus : (int32_t)a.tab.mask_token; }
__device__ __forceinline__ int64_t query_pos(const DkArgs& a, const StepState& s, int t) {
  return min(s.last_pos + 1 + t, (int64_t)a.tab.max_model_len - 1);
}

// 【注】StepSmem：每次 launch 由 epilogue warp 在第一个 op 之前填一次的本步表格（fill_step）。
// the step's tables the finishers read, filled once per launch by the epilogue warps (fill_step) before their first op
struct alignas(16) StepSmem {  // (16: the rotary rows are written in 16-byte pieces)
  // 【注】st 被 load_fin 读（E_RESID 在 layer 0 要按 query token id 取 embedding 作残差）。
  StepState st;
  // 【注】ctx_pos / ctx_row / cs 在这里填写；我在 nvfp4、bf16、common 三处的源码中没有找到其它读者（attention 自己从全局内存读位置与 cos/sin）。
  int64_t ctx_pos[NCTX];  // the committed tokens' positions (0 past n_valid)
  int64_t ctx_row[NCTX];  // their draft-cache row of KV head 0 (+ kvh * kv_block for head kvh), -1: no write
  uint16_t cs[NB][HDIM];  // the rotary cos | sin rows (bf16) of the query block's positions, then the committed tokens'
};
// 【注】fill_step：epilogue warpgroup 的 128 个线程执行，三轮之间用 BAR_EPI 具名 barrier 同步。
__device__ void fill_step(const DkArgs& a, StepSmem& ss, int ept) {
  // 【注】第一轮：0 号线程读标量，广播到 shared memory。
  if (ept == 0) ss.st = step_state(a);
  named_sync(BAR_EPI, NEPI);
  const StepState s = ss.st;
  const uint32_t kvb = a.tab.kv_block;
  // 【注】第二轮：线程 0..7 各算一个已提交 token 的位置和它在 draft KV cache 中的行号。
  if (ept < NCTX) {
    int64_t pos = 0, row = -1;
    if ((uint32_t)ept < s.n_valid) {
      pos = __ldcg(a.step.positions + ept);
      // 【注】block_table：draft KV cache 的分页表，pos / kv_block 是第几页，查出物理块号 blk。
      const int32_t blk = __ldcg(a.step.block_table + pos / kvb);
      // 【注】cache 布局 [块][NKVH 个 KV 头][kv_block 个位置][k|v]：头 0 的行号 = blk * NKVH * kv_block + pos % kv_block；块号 0 是 vLLM 的空块，不写。
      if (blk != 0) row = (int64_t)blk * NKVH * kvb + pos % kvb;  // the null block takes no write
    }
    ss.ctx_pos[ept] = pos;
    ss.ctx_row[ept] = row;
  }
  named_sync(BAR_EPI, NEPI);
  // 【注】第三轮：16 行 cos|sin（每行 128 个 bf16 = 256 字节 = 16 个 16 字节小块），共 256 个小块由 128 个线程分两轮搬。
  constexpr int PIECES = HDIM * 2 / 16;  // 16-byte pieces of a row
  for (int i = ept; i < NB * PIECES; i += NEPI) {
    const int r = i / PIECES, piece = i % PIECES;
    // 【注】前 8 行是 query block 位置，后 8 行是已提交 token 的位置。
    const int64_t pos = r < QB ? query_pos(a, s, r) : ss.ctx_pos[r - QB];
    *reinterpret_cast<uint4*>(&ss.cs[r][piece * 8]) = __ldg(reinterpret_cast<const uint4*>(a.tab.cos_sin + (size_t)pos * HDIM) + piece);
  }
  named_sync(BAR_EPI, NEPI);
}

// 【注】warp_sum_t<T>：一个 warp 里每个 lane 有 T 个值（T 个 token），要求每个 token 在 32 个 lane 上的和。
// 【注】朴素做法是 T 次 warp 归约，共 5T 次 shuffle；这里用"转置蝶形"：每一步 lane l 与 l ^ o 配对，低 lane 保留前一半值、高 lane 保留后一半值，
// 【注】各自把不保留的那一半发给对方并加上对方发来的同一半。值的个数每步减半，共 T - 1 次 shuffle 后每个 lane 只剩一个 token 的部分和，
// 【注】再沿剩下的低位 lane 做普通蝶形归约（5 - log2 T 次）。结果：lane 返回第 lane / (32 / T) 个 token 的和。
// a warp's per-token sums of T values per lane over its 32 lanes by a transposing butterfly: each step pairs lanes l
// and l ^ o, each keeping half of its values plus the partner's same half (T - 1 shuffles), then the low lane bits;
// every lane returns token lane / (32 / T)'s sum (T separate warp sums take 5 T shuffles)
template <int T>
__device__ __forceinline__ float warp_sum_t(const float (&x)[T], int lane) {
  // 【注】T 必须是 2 的幂（1..32）。
  static_assert(T >= 1 && T <= 32 && (T & (T - 1)) == 0, "a power of two");
  float v[T];
#pragma unroll
  for (int i = 0; i < T; i++) v[i] = x[i];
  // 【注】o 从 16 开始：先按 lane 的最高位（bit 4）分半。
  int o = 16;
#pragma unroll
  for (int n = T; n > 1; n >>= 1, o >>= 1) {
    // 【注】本 lane 是这一对中的"高" lane 吗（lane 的第 o 位为 1）？
    const bool is_high_lane = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < n / 2; i++) {
      // 【注】高 lane 保留后半 v[i + n/2]、发出前半 v[i]；低 lane 相反。
      const float keep = is_high_lane ? v[i + n / 2] : v[i], send = is_high_lane ? v[i] : v[i + n / 2];
      // 【注】__shfl_xor_sync(mask, x, o)：从 lane ^ o 取 x；warp shuffle（第一次出现）是 warp 内 32 个 lane 之间直接交换寄存器、不经 shared memory。
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
    }
  }
  // 【注】剩余的低位：普通的 xor 蝶形，把同一 token 分散在多个 lane 上的部分和加起来。
#pragma unroll
  for (; o >= 1; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
  return v[0];
}
// 【注】tile_warp_sums：每个 epilogue warp 先在 warp 内把 32 行求和，结果写进 ered[warp][token]（每个 token 只由一个 lane 写）。
// the warps' per-token sums into the epilogue's reduction buffer [warp][NB] (one lane per token)
template <int T>
__device__ __forceinline__ void tile_warp_sums(const float (&x)[T], const Smem& sm, int ept) {
  // 【注】LPT：蝶形后每个 token 占用的 lane 数。
  constexpr int LPT = 32 / T;  // lanes per token after the butterfly
  const int w = ept >> 5, lane = ept & 31;
  const float s = warp_sum_t<T>(x, lane);
  // 【注】每组 LPT 个 lane 的第一个写出（同组 lane 的值相同）。
  if (lane % LPT == 0) sm.ered[w * NB + lane / LPT] = s;
}

// 【注】tile_sum_tok：一个 tile 128 行对每个 token 的和，用于 RMSNorm 需要的平方和。顺序固定（先 warp 内蝶形，再 (w0 + w1) + (w2 + w3)），所以是确定性的。
// per-token sums over the tile's 128 rows (fixed order); thread t < T returns token t's sum, the others 0
template <int T>
__device__ __forceinline__ float tile_sum_tok(const float (&x)[T], const Smem& sm, int ept, int t_out) {
  tile_warp_sums<T>(x, sm, ept);
  // 【注】等 4 个 warp 都写完 ered。
  named_sync(BAR_EPI, NEPI);
  float r = 0.f;
  // 【注】线程 t_out < T 取出 token t_out 的结果。
  if (t_out < T) r = (sm.ered[t_out] + sm.ered[NB + t_out]) + (sm.ered[2 * NB + t_out] + sm.ered[3 * NB + t_out]);
  // 【注】第二个 barrier：保证大家都读完 ered 后才能被下一次覆盖。
  named_sync(BAR_EPI, NEPI);
  return r;
}

// 【注】load_coefs：读第 g 组、side s 的卷积系数，8 个 token 各一个 32 位字：低 16 位 tap 0、高 16 位 tap 1（bf16）。
// 【注】系数是 kernel projection（E_COEF）写出的 fp32 和，读者在这里才舍入成 bf16（与 vLLM 中卷积读到的数值一致）。
// ---- the convs' coefficients of group g, side s, every token: c[t] = tap 0 (low) | tap 1 (high) as bf16 ----
// (the launch's half of the fp32 sums, rounded to bf16 as the convs read them)
__device__ __forceinline__ void load_coefs(const float* coef, uint32_t g, uint32_t side, uint32_t (&c)[QB]) {
  // 【注】系数表布局 [行 = coef_row(side, tap, 组)][8 个 token] fp32：一行 32 字节 = 两个 float4。
  const float4* p0 = reinterpret_cast<const float4*>(coef + coef_row(side, 0, g) * QB);  // tap 0's 8 tokens
  const float4* p1 = reinterpret_cast<const float4*>(coef + coef_row(side, 1, g) * QB);  // tap 1's
  // 【注】__ldcg：系数是本 launch 其它 SM 刚写的，只经 L2 读。
  const float4 a0 = __ldcg(p0), a1 = __ldcg(p0 + 1), b0 = __ldcg(p1), b1 = __ldcg(p1 + 1);
  const float t0[QB] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, t1[QB] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
  for (int t = 0; t < QB; t++) c[t] = pack_bf16x2(t0[t], t1[t]);
}

// 【注】E_COEF：kernel projection 的输出（卷积系数）。tile 第 r 行的 8 个 token 和原样（fp32）存进本 launch 奇偶（parity）的那一半。
// 【注】"parity"（第一次出现）：很多跨 launch 的缓冲开两份，按 epoch & 1 交替使用；这样本次写入不会和上一次 launch 还没读完/需要清零的数据冲突。
// ---- E_COEF: the tile's sums (row r's 8 tokens) into the launch's parity of the kernel projection's output (fp32,
// 32 contiguous bytes; a tile's rows contiguous): the readers round them to bf16 ----
__device__ __forceinline__ void finish_coef(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[QB],
                                            uint32_t epoch) {
  // 【注】r：tile 第 ept 行对应的全局输出行；超出 rows 的行不写（防御性：当前 KPROJ = 1280 正好是 10 个 tile）。
  const uint32_t r = mt * TILE_M + ept;
  if (r >= d.rows) return;
  float4* coef_dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(d.e[0]) + (epoch & 1) * COEF_HALF + r * QB);
  // 【注】__stcg：写到 L2（绕过 L1），读者在别的 SM 上。
  __stcg(coef_dst, make_float4(v[0], v[1], v[2], v[3])), __stcg(coef_dst + 1, make_float4(v[4], v[5], v[6], v[7]));
}

// 【注】E_BF16：输出就是和本身舍入成 bf16（cuBLAS bf16 GEMM 的输出），存为 [n_out 个 token][rows]，即 token 主序。例如选择器的 hidden 投影 sel_proj（proposal.py）就用它。
// ---- E_BF16: the sums as bf16 (cuBLAS's output), out [n_out][rows] ----
template <int N>
__device__ __forceinline__ void finish_bf16(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[N]) {
  const uint32_t r = mt * TILE_M + ept, rows = d.rows, n_out = d.n_out;
  if (r >= rows) return;
  __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(d.e[0]);
  // 【注】循环上界是编译期常量 N，保证 v 留在寄存器里；实际 token 数 n_out 用 if 判断。
#pragma unroll
  for (uint32_t t = 0; t < (uint32_t)N; t++)  // (a constant bound: v stays in registers)
    if (t < n_out) out[(size_t)t * rows + r] = __float2bfloat16(v[t]);
}

// 【注】E_FC：fc 层（把 target 的 5 层 hidden state 投影到 draft 隐藏维）的输出：bf16 [QB][HID]，外加每个 token 的平方和，供后面 hidden_norm 算 rms。
// 【注】注意：英文注释写 e[1] 为 fp32，但代码用 red_add_ssq 做 int64 定点累加（见下）。
// ---- E_FC: the fc output (bf16 [QB][HID]) and its per-token sums of squares (e[1]: fp32 [2 parity][QB]) ----
template <int N>
__device__ __forceinline__ void finish_fc(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[N], const Smem& sm,
                                          uint32_t epoch) {
  const uint32_t r = mt * TILE_M + ept;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(d.e[0]);
  float sq[QB];
#pragma unroll
  for (int t = 0; t < QB; t++) {
    // 【注】先舍入成 bf16（存出的张量），平方和也按舍入后的值算，和 vLLM 先存 bf16 再做 norm 一致。
    const float c = bf16_round(v[t]);
    // 【注】token 主序存储：第 t 个 token 的第 r 个通道。
    out[(size_t)t * HID + r] = __float2bfloat16(c);
    sq[t] = c * c;
  }
  // 【注】本 tile 128 行对每个 token 的平方和（线程 ept 拿到 token ept 的结果）。
  const float s = tile_sum_tok<QB>(sq, sm, ept, ept);
  // 【注】跨 tile（跨 SM）的平方和用 int64 定点数原子加（2^-16 精度）：整数加法满足结合律，所以不论各 SM 到达顺序，结果都逐位一致。存在本 launch 的 parity 半区。
  if (ept < QB) red_add_ssq(reinterpret_cast<long long*>(d.e[1]) + (epoch & 1) * QB + ept, s);
}

// 【注】E_QKV：qkv_proj 的 tile mt 就是一个头（128 行 = HDIM）：先 32 个 q 头，再 8 个 k 头，再 8 个 v 头。列 0..7 是 query block，列 8..15 是本步提交的上下文 token。
// 【注】这里不做"最后一个 part 收尾"：每个 part 直接把部分和原子加进自己的槽（一个槽最多两个 part，fp32 两数相加与顺序无关），
// 【注】attention 读的时候再把两个槽相加（attn_inputs），省掉一轮归约。tile 的第一个 part 负责把下一次 launch 要用的另一半 parity 清零。
// ---- E_QKV: tile mt = head mt of qkv_proj (q, k, v heads), columns 0..7 the query block, 8..15 the committed tokens:
// a part's sums added into its slot of e[0]'s launch parity (at most two parts a slot: one sum in either order), no
// reduction round; the tile's first part zeroes the next launch's. The attention items sum the slots (attn_inputs).
__device__ __forceinline__ void qkv_part(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[NB], uint32_t epoch,
                                         bool is_first_part, uint32_t slot) {
  // 【注】e[0] 布局 [2 parity][QKV_SLOTS 个槽][mtiles][NB 列][128 行]：同一列的 128 行连续，线程 ept 对应连续地址，warp 的原子加是合并访问的。
  // e[0]: fp32 [2][QKV_SLOTS][mtiles][NB][TILE_M] (a column's 128 rows contiguous: a warp's adds coalesced)
  // 【注】plane：一个槽的 float 数；half：一个 parity 的 float 数。
  const size_t plane = (size_t)d.mtiles * NB * TILE_M, half = QKV_SLOTS * plane;
  // 【注】rec：本 tile、本线程这一行在第 0 列的位置（列步长 TILE_M）。
  float* rec = reinterpret_cast<float*>(d.e[0]) + (size_t)mt * NB * TILE_M + ept;
  float* slot_sums = rec + (epoch & 1) * half + slot * plane;
  // 【注】逐列 red.global.add.f32（无返回值的原子加）。
#pragma unroll
  for (int t = 0; t < NB; t++) red_add_f32(slot_sums + t * TILE_M, v[t]);
  // 【注】is_first_part 由调用者传入：本 SM 的 stage 区间是否从这个 tile 的第一个 stage 开始。满足条件的 part 负责把下一 parity 清零；写 0 是幂等的，即使有多个 part 满足条件也无害。
  if (is_first_part) {
    float* next_sums = rec + ((epoch + 1) & 1) * half;
#pragma unroll
    for (uint32_t k = 0; k < QKV_SLOTS; k++)
#pragma unroll
      for (int t = 0; t < NB; t++) __stcg(next_sums + k * plane + t * TILE_M, 0.f);
  }
}

// 【注】FinIn：E_RESID 的 finisher 输入，在本 tile 的累加器就绪之前就先发出加载（load_fin），以隐藏全局内存延迟。
// 【注】刻意保存原始位、到用的时候才转换：如果加载后立刻转换，编译器会在那里等加载完成，延迟就藏不住了。
// a finisher's inputs, loaded before its tile's sums arrive (load_fin: once the op's dependencies are complete)
// the finisher's inputs as loaded (raw bits): converted where the finisher uses them, so the loads stay in flight
// until then (a conversion right after a load waits for it)
struct FinIn {
  // 【注】b：本行（输出通道）side 1 的 base 卷积核，低 16 位 tap 0、高 16 位 tap 1。
  uint32_t b;      // E_RESID: the row's side-1 base kernel (bf16: tap 0 low, tap 1 high)
  // 【注】c[t]：token t 在本通道所属组的 side 1 系数（同样打包）。
  uint32_t c[QB];  // E_RESID: the tokens' side-1 coefficients of the row's group (bf16: tap 0 low, tap 1 high)
  // 【注】r[t]：本通道 token t 的残差（fp32 位；resid = 0 时是 embedding 的 bf16 位）。
  uint32_t r[QB];  // E_RESID: the residual of the row (fp32; resid 0: the embedding's bf16)
  __device__ __forceinline__ float base0() const { return bf16lo(b); }
  __device__ __forceinline__ float base1() const { return bf16hi(b); }
  // 【注】resid 模式：0 = embedding 行（layer 0 的残差就是输入 embedding）；1 = fp32 缓冲先舍入成 bf16；2 = 直接用 fp32 缓冲。
  // the residual as the finisher adds it (resid: 0 the embedding rows, 1 bf16 of the fp32 buffer, 2 the fp32 buffer)
  __device__ __forceinline__ float resid(int t, uint32_t mode) const {
    return mode == 0 ? bf16lo(r[t]) : mode == 1 ? bf16_round(__uint_as_float(r[t])) : __uint_as_float(r[t]);
  }
};
// 【注】load_fin：只有 E_RESID 需要预取，其它 epilogue 返回一个基本为空的 FinIn。
__device__ __forceinline__ FinIn load_fin(const GemvDesc& d, uint32_t mt, int ept, const Smem& sm, const DkArgs& a,
                                          uint32_t epoch) {
  // 【注】E_RESID 的 e[] 用途：e[2] 残差，e[3] 系数，e[4] base 卷积核。
  constexpr int RESID_IN = 2;  // e[RESID_IN]: E_RESID's residual (finish_resid)
  constexpr int COEF_IN = 3;   // e[COEF_IN]: its coefficients
  constexpr int BASE_IN = 4;   // e[BASE_IN]: its base_kernel
  FinIn f;
  f.b = 0;
  if (d.epi == E_RESID) {
    // 【注】c：本线程负责的输出通道；g：它所在的卷积组（16 通道一组）。
    const uint32_t c = mt * TILE_M + ept, g = c / CONV_GSIZE;
    // 【注】本 launch parity 的系数半区。
    const float* coef = reinterpret_cast<const float*>(d.e[COEF_IN]) + (epoch & 1) * COEF_HALF;
    // 【注】base 布局 [side][tap][HID]：+ 2 * HID 跳到 side 1。
    const unsigned short* base = reinterpret_cast<const unsigned short*>(d.e[BASE_IN]) + 2 * HID;  // side 1
    const unsigned int* rf = reinterpret_cast<const unsigned int*>(d.e[RESID_IN]);
    // 【注】tap 0 在 base[c]，tap 1 在 base[HID + c]，拼成一个 32 位字。
    f.b = (uint32_t)__ldg(base + c) | ((uint32_t)__ldg(base + HID + c) << 16);
    load_coefs(coef, g, 1, f.c);
#pragma unroll
    for (int t = 0; t < QB; t++) {
      // 【注】layer 0：残差是 query token 的 embedding（按 sm.step->st 里的 anchor 推出 token id）。
      // 【注】其它层：fp32 残差流 [QB][HID]（本 launch 其它 SM 写的，__ldcg）。
      if (d.resid == 0)
        f.r[t] = __ldg(reinterpret_cast<const unsigned short*>(a.tab.embed) + (size_t)query_id(a, sm.step->st, t) * HID + c);
      else
        f.r[t] = __ldcg(rf + (size_t)t * HID + c);
    }
  }
  return f;
}

// 【注】E_RESID：o_proj / down_proj 的输出 + side 1 卷积 + 残差。
// 【注】o[t] = bf16(和)；x[t] = c0 * o[t] + c1 * o[t-1]（t ≥ 1 时）+ 残差，全部 fp32；c_tap = base[1][tap] + coef[t][1][tap][g]。
// 【注】x 存成新的 fp32 残差流 e[0] [QB][HID]，并累加每个 token 的平方和到 e[1]（下一层 RMSNorm 用）。
// ---- E_RESID: o = bf16(sums); x = c0 * o[t] + (c1 * o[t - 1]) * (t & 7 >= 1) + r in fp32, c_tap = base[1][tap] +
// coef[t][1][tap][g] (Inductor's), into e[0] (fp32 [QB][HID]), its per-token sums of squares into e[1] (fp32 [2][QB]);
// e[2] the residual (FinIn::resid), e[3] the coefficients (COEF_HALF a parity), e[4] base_kernel (bf16 [2][2][HID]).
__device__ __forceinline__ void finish_resid(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[QB], const Smem& sm,
                                             const FinIn& f, uint32_t epoch) {
  const uint32_t c = mt * TILE_M + ept;
  float* xo = reinterpret_cast<float*>(d.e[0]);
  float sq[QB], prev_o = 0.f;
  // 【注】按 token 顺序走，prev_o 保存上一个 token 的 o，实现 2 tap 的因果卷积。
#pragma unroll
  for (int t = 0; t < QB; t++) {
    // 【注】GEMM 输出先舍入成 bf16（vLLM 里线性层的输出是 bf16 张量）。
    const float o = bf16_round(v[t]);
    // 【注】两个 tap 的有效系数 = 静态 base + 动态 coef，fp32 加法。
    const float c0 = __fadd_rn(f.base0(), bf16lo(f.c[t])), c1 = __fadd_rn(f.base1(), bf16hi(f.c[t]));
    // 【注】c1 * o[t-1] 再乘掩码 (t % 8 ≥ 1 ? 1 : 0)，逐字复刻 Inductor 生成的表达式。
    const float tail = __fmul_rn(__fmul_rn(c1, prev_o), (t & (QB - 1)) >= 1 ? 1.0f : 0.0f);
    // 【注】conv_fma：Inductor 对 MLP 那一处把 c0 * o 融合进加法（一次 fma），对 attention 那一处则先舍入乘积再加；两种都要能复刻。
    const float y = d.conv_fma ? __fmaf_rn(c0, o, tail) : __fadd_rn(__fmul_rn(c0, o), tail);
    prev_o = o;
    // 【注】加上残差（不舍入，残差流是 fp32）。
    const float x = __fadd_rn(y, f.resid(t, d.resid));
    xo[(size_t)t * HID + c] = x;
    // 【注】平方和用 fp32 的 x（不舍入）。
    sq[t] = x * x;
  }
  // 【注】tile 内求和，再 int64 定点原子加跨 tile 累加。
  const float tot = tile_sum_tok<QB>(sq, sm, ept, ept);
  if (ept < QB) red_add_ssq(reinterpret_cast<long long*>(d.e[1]) + (epoch & 1) * QB + ept, tot);
}

// 【注】E_SILU：gate_up 的 tile 在 weights.py 里被重排成"前 64 行 gate、后 64 行 up（对应同一批 64 个输出）"，
// 【注】所以一个 tile 内就能算 a = bf16(silu(g) * u)，其中 g、u 都先舍入成 bf16（GEMM 输出），silu(g) = g / (1 + exp(-g))。
// ---- E_SILU: a paired tile's rows 0..63 are gate rows, 64..127 the up rows of the same outputs j = mt * 64 + r:
// a = bf16((g / (exp(-g) + 1)) * u) of g = bf16(gate sums), u = bf16(up sums) (Inductor's kernel), out e[0]
// (bf16 [QB][INTER]).
__device__ __forceinline__ void finish_silu(const GemvDesc& d, uint32_t mt, int ept, const float (&v)[QB], const Smem& sm) {
  // 【注】HALF：64，tile 的一半。
  constexpr int HALF = TILE_M / 2;
  // 【注】第一步：持有 up 行的线程（ept ≥ 64）把 bf16(u) 放进 shared memory 交换区 xchg[64][8]。
  if (ept >= HALF) {
#pragma unroll
    for (int t = 0; t < QB; t++) sm.xchg[(ept - HALF) * QB + t] = bf16_round(v[t]);
  }
  // 【注】等 up 写好。
  named_sync(BAR_EPI, NEPI);
  // 【注】第二步：持有 gate 行的线程（ept < 64）取出对应的 u，计算 silu(g) * u，舍入后写到 [QB][INTER] 的第 j 列。
  if (ept < HALF) {
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(d.e[0]);
    const uint32_t j = mt * HALF + ept;
#pragma unroll
    for (int t = 0; t < QB; t++) {
      const float gt = bf16_round(v[t]), u = sm.xchg[ept * QB + t];
      // 【注】silu_f32 用 libdevice 的 expf + div.full，和 Triton kernel 的 PTX 一致。
      out[(size_t)t * INTER + j] = __float2bfloat16(silu_f32(gt) * u);
    }
  }
  // 【注】再同步一次，保证 xchg 读完之后才会被下一个 tile 覆盖。
  named_sync(BAR_EPI, NEPI);
}

}  // namespace dk
