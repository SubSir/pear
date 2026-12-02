// 【注】本文件概览：GEMV 的 B 操作数（激活）由 worker warp（warp 12..19，共 8 个 warp = 256 线程）在 shared memory 的 B 缓冲里现场构造，并量化成 NVFP4。
// 【注】目标是和 vLLM 跑 draft 时的数值逐位一致：vLLM 对 bf16 激活先做 RMSNorm 等（torch.compile/Inductor 生成的融合 kernel），
// 【注】再做 NVFP4 输入量化，所以这里刻意复刻它们的运算顺序与舍入（例如两次独立乘法而不是 FMA、rcp.approx 求倒数）。
// 【注】分工：B 每个 chunk（256 个 K 值）是 n 行；worker warp w 负责第 w 行（token w）；一个 warp 的 32 个 lane 分成两个半 warp，
// 【注】每个半 warp 处理一个 chunk 的这一行：16 个 lane × 每 lane 16 个值（正好一个 NVFP4 scale 块）= 256 个值。所以每个"步"一个 warp 处理 2 个 chunk（CPS = 2）。
// 【注】本文件只有"怎么算一行一个块"的零件；循环与同步在 dk_roles.cuh（build_operand / prep_operand / finish_operand / op_quant）。
// The GEMV B operands in NVFP4, built by the worker warps into the SM's B buffer once per op: per 256-value K chunk a
// tile of e2m1 codes [n rows][128 B] (SW128) and the rows' e4m3 scales, by vLLM's NVFP4 input quantization of the bf16
// tensors of vLLM's compiled draft (Inductor's arithmetic); worker warp w builds row w of every chunk.
#pragma once
#include "dk_gemv.cuh"
#include "../../../common/csrc/dk_finish.cuh"

namespace dk {

// 【注】WorkerConst：worker 每个 op 都要用的小常量，放在 static shared memory（DraftShared::wc）。
// what the worker warps keep per op (static shared memory)
struct WorkerConst {
  // 【注】rstd[t]：B 第 t 行的 1 / rms（由 op_rstd 从上游 op 累加的平方和算出）；rows 8..15 是 qkv 的上下文行。
  float rstd[NB];      // per B row: the RMSNorm's 1 / rms of its x
  // 【注】rstd_emb：layer 0 的输入是 query block 的 embedding 行，其 1 / rms 在 OP_PREP 里算好。
  float rstd_emb[QB];  // the query block's embedding rows (layer 0's input norm), from OP_PREP
  // 【注】ids：query block 8 个 token 的 id（第 0 个是 anchor/bonus token，其余是 mask token），OP_PREP 写入。
  int32_t ids[QB];     // the query block's token ids
};

// 【注】BLK_K = 16：一个 lane 在一个 chunk 行里处理 16 个值 = 一个 NVFP4 scale 块。
constexpr int BLK_K = FP4_BLK;  // values per lane per chunk row: one scale block
// 【注】HALF = 16：一个 chunk 行由 16 个 lane（半个 warp）负责。
constexpr int HALF = 16;        // lanes per chunk row
// 【注】CPS = 2：worker warp 每步同时处理 2 个 chunk（lane >> 4 选择第几个）。
constexpr int CPS = 2;          // chunks per step of a worker warp (a half warp each)
static_assert(CHUNK_K == HALF * BLK_K, "a half warp per chunk row");
// 【注】STG_ROW：两阶段操作数暂存区里一行 bf16 的字节数（256 × 2 = 512）。
constexpr uint32_t STG_ROW = CHUNK_K * 2;  // bytes per staged bf16 row of a chunk
constexpr uint4 ZERO4 = {0u, 0u, 0u, 0u};


// 【注】e2m1 能表示的最大绝对值是 6：块的 amax 映射到 6。
constexpr float E2M1_MAX = 6.0f;  // e2m1's largest magnitude: a block's amax maps to it

// 【注】Fp4Q：一个 op 的 NVFP4 输入量化常量。vLLM 的做法：gs 是输入的全局 scale（乘数），
// 【注】块 scale s = e4m3(gs * amax / 6)，码值 = e2m1(v * rcp(s * rcp(gs)))，即 v * gs / s。
// 【注】反量化时 MMA 计算 码值 × s，epilogue 再乘 alpha = 1 / (权重全局 scale × gs)，两者合起来还原真实值。
// an op's NVFP4 input quantization (vLLM's: a block's e4m3 scale of gs * (amax * rcp(6)), the codes of
// v * rcp(scale * rcp(gs))), its constants in registers
struct Fp4Q {
  float gs, inv_gs, sixth;
  __device__ __forceinline__ explicit Fp4Q(float g)
      // 【注】inv_gs 与 1/6 都用 rcp.approx.ftz 求，和 vLLM 的 kernel 一样（而不是精确除法），保证逐位一致。
      : gs(g), inv_gs(rcp_approx_ftz(g)), sixth(rcp_approx_ftz(E2M1_MAX)) {}
};

// 【注】ChunkOut：B 缓冲中"第 i 个 chunk 位置"的写入器：codes 指向该 chunk 的码值 tile [n 行][128 B]（SW128 swizzle），sf 指向该 chunk 的 scale，plane 为两个 scale 平面的间距。
// chunk position i's tile of codes and its rows' scales (sfb_pos)
struct ChunkOut {
  uint8_t* codes;
  uint8_t* sf;
  uint32_t plane;
  // 【注】chunk 位置 i 的码值 tile 在 b_off + i * (n * 128)；scale 在 sfb_off + i * (n * SFB_ROW)。
  __device__ __forceinline__ ChunkOut(const GemvDesc& d, const Smem& sm, uint32_t i)
      : codes(sm.bbuf + d.b_off + i * (d.n * CHUNK)), sf(sm.bbuf + d.sfb_off + i * (d.n * SFB_ROW)), plane(d.sfb_plane) {}
  // 【注】store：把第 t 行第 b 块（16 个值 = 8 字节码值 + 1 字节 scale）写进 chunk。
  // 【注】SW128 swizzle（第一次出现）：tcgen05 的 128 字节 swizzle 布局以 8 行 × 128 字节 = 1024 字节为一个 atom，第 r 行的第 c 个 16 字节小块实际放在 (c ^ (r % 8)) 的位置，
  // 【注】目的是让按列访问时 8 行落在不同的 shared memory bank 上。sw128(t, c) 返回该小块的字节偏移（dk_common.cuh）。
  // row t's block b in NVFP4 (its 8 code bytes, its e4m3 scale) into the chunk
  __device__ __forceinline__ void store(uint32_t t, uint32_t b, const uint32_t (&q)[3]) const {
    // 【注】第 b 块的 8 字节在行内字节 8b 处：所在 16 字节小块 = b >> 1，小块内偏移 = (b & 1) * 8。
    sts64(codes + sw128(t, b >> 1) + (b & 1) * 8, q[0], q[1]);
    // 【注】scale 的位置由 sfb_pos 给出：k-step = b >> 2（每 4 块 = 64 值 = 一条 MMA），平面 = k-step >> 1，平面内偏移 (k-step & 1) * 8 + (b & 3)，见 dk_layout.cuh。
    sts8(sf + t * SFB_ROW + sfb_pos(b, plane), q[2]);
  }
  // 【注】put：先量化再写入。
  // row t's block b (this lane's 16 values), quantized
  __device__ __forceinline__ void put(uint32_t t, uint32_t b, const float (&v)[BLK_K], const Fp4Q& f) const {
    uint32_t q[3];
    quant16(v, f, q);
    store(t, b, q);
  }
  // 【注】quant16：16 个 fp32 → NVFP4。q[0] 存值 0..7 的码（每字节两个 4 位码，低半字节是前一个值），q[1] 存值 8..15，q[2] 低 8 位是 e4m3 scale 的位模式。
  // 16 values in NVFP4: q[0], q[1] the codes, q[2] the e4m3 scale
  __device__ __forceinline__ static void quant16(const float (&v)[BLK_K], const Fp4Q& f, uint32_t (&q)[3]) {
    float amax = 0.f;
    // 【注】块内最大绝对值。
#pragma unroll
    for (int e = 0; e < BLK_K; e++) amax = fmaxf(amax, fabsf(v[e]));
    // 【注】块 scale = e4m3(gs * amax / 6)；__nv_fp8_e4m3 的构造是就近舍入并饱和。
    const __nv_fp8_e4m3 s8(f.gs * (amax * f.sixth));
    // 【注】sfq：量化后的 scale 再转回 fp32（之后用的是"被舍入过的 scale"，与 vLLM 一致）。
    const float sfq = float(s8);
    // 【注】osc = 1 / (sfq / gs)；全零块的 scale 为 0，osc 置 0 以免除以 0 产生 inf/NaN。
    const float osc = sfq != 0.f ? rcp_approx_ftz(sfq * f.inv_gs) : 0.f;
    q[0] = q[1] = 0u;
    // 【注】每次转换两个值成一个字节（cvt.rn.satfinite.e2m1x2：就近偶数舍入、饱和到 ±6）。e 为偶数，e % 8 ∈ {0,2,4,6} → 左移 0/8/16/24 位，即放到 q[e/8] 的第 (e%8)/2 个字节。
#pragma unroll
    for (int e = 0; e < BLK_K; e += 2) q[e / 8] |= f32x2_to_e2m1x2(v[e] * osc, v[e + 1] * osc) << (4 * (e % 8));
    // 【注】取 e4m3 scale 的原始字节。
    q[2] = *reinterpret_cast<const uint8_t*>(&s8);
  }
};

// 【注】RowIn：一个 lane 处理 (chunk, 行) 的一个块所需的原始输入（未转换的位）：u 是 16 个输入值（fp32 时占满 u[0..3] 共 64 字节，bf16 时只用 u[0..1]），w 是 16 个 RMSNorm 权重（bf16）。
// the inputs of one (chunk, row)'s block for a lane: the values' sources (fp32 x in u[0..3], bf16 in u[0..1]) and the
// norm weight's (bf16 in w[0..1])
struct RowIn {
  uint4 u[4];
  uint4 w[2];
};

// 【注】norm16：16 个值的 RMSNorm：v = bf16((x * r) * w)。两次 __fmul_rn 显式禁止编译器合并成 FMA，只在最后舍入一次到 bf16，复刻 Inductor 的数值。
// the RMSNorm of 16 values: bf16((x * r) * w) per value (two products, one rounding), as fp32 (emb: x is the embedding
// row's bf16)
__device__ __forceinline__ void norm16(const RowIn& in, bool emb, float r, float (&v)[BLK_K]) {
  float xv[BLK_K], wv[BLK_K];
  // 【注】emb：layer 0 的输入是 embedding 行，本身就是 bf16。
  if (emb) {
    bf16x8(in.u[0], xv);
    bf16x8(in.u[1], xv + 8);
  } else {
    // 【注】否则 x 是 fp32 残差流：把 4 个 uint4 的位直接解释成 16 个 fp32。
#pragma unroll
    for (int q = 0; q < 4; q++) {
      xv[4 * q] = __uint_as_float(in.u[q].x), xv[4 * q + 1] = __uint_as_float(in.u[q].y);
      xv[4 * q + 2] = __uint_as_float(in.u[q].z), xv[4 * q + 3] = __uint_as_float(in.u[q].w);
    }
  }
  // 【注】权重 bf16 → fp32。
  bf16x8(in.w[0], wv);
  bf16x8(in.w[1], wv + 8);
#pragma unroll
  for (int e = 0; e < BLK_K; e++) v[e] = bf16_round(__fmul_rn(__fmul_rn(xv[e], r), wv[e]));
}
// 【注】row_rstd：取第 t 个 token 的 1 / rms（layer 0 用 embedding 的）。
// the 1 / rms of token t of an op's normed input (the embedding rows' for layer 0)
__device__ __forceinline__ float row_rstd(bool emb, const WorkerConst& wc, int t) { return emb ? wc.rstd_emb[t] : wc.rstd[t]; }

// 【注】load_x16：从全局内存读 token t 从 K 下标 k 起的 16 个输入值：layer 0 读 embedding 表的对应行（按 token id 查），否则读 fp32 残差流 b[BT_X]。
// x's 16 values of token t from K index k: the fp32 residual stream, or the query block's embedding row (layer 0)
__device__ __forceinline__ void load_x16(const GemvDesc& d, const DkArgs& a, const WorkerConst& wc, uint32_t t, uint32_t k,
                                         RowIn& in) {
  if (d.xemb) {
    // 【注】embedding 是只读常量表，用 __ldg（只读缓存）。
    const uint4* p = reinterpret_cast<const uint4*>(a.tab.embed + (size_t)wc.ids[t] * HID + k);
    in.u[0] = __ldg(p), in.u[1] = __ldg(p + 1);
  } else {
    // 【注】残差流是本次 launch 中由其它 SM 写出的，用 __ldcg（只经 L2，不信任可能过期的 L1）。
    const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(d.b[BT_X]) + (size_t)t * HID + k);
#pragma unroll
    for (int q = 0; q < 4; q++) in.u[q] = __ldcg(p + q);
  }
}

// 【注】row_token：B 的第 t 行对应哪个 token，-1 表示该行全零。
// 【注】B_FINAL（选择器的 hidden 投影）：行 0..6 对应 mask 位置 token 1..7（token 0 是 anchor，不需要预测），行 7 为零。
// 【注】B_AUX（fc）：只有本步真实提交的 n_ctx 个 token 有 target hidden state，其余行为零。
// the B source's token of B row t (B_FINAL: rows 0..6 are tokens 1..7), or -1 for a zero row
template <int SRC>
__device__ __forceinline__ int row_token(const DkArgs& a, int t) {
  if constexpr (SRC == B_FINAL) return t + 1 < QB ? t + 1 : -1;
  if constexpr (SRC == B_AUX) return (uint32_t)t < a.step.n_ctx ? t : -1;
  return t;
}

// 【注】单阶段操作数的输入暂存：每一批 chunk 用 cp.async 先把所有行的原始输入搬进 B 缓冲之后的暂存区（所有行的加载同时在途，代码也紧凑），
// 【注】再由半 warp 读回去计算。cp.async（第一次出现）= Ampere 起的异步 global→shared 拷贝，不经寄存器，用 commit_group / wait_group 分批等待。
// 【注】布局：(批内第 i 个 chunk, 行 t) 在 ist + (i * QB + t) * in_row，先是该行 256 个原值（bf16 512 字节或 fp32 1 KB），再是 norm 权重（512 字节，仅需归一化的行）。
// The one-phase operands' inputs staged per batch of chunks by cp.async (every row's loads in flight at once, the code
// compact): (chunk i of the batch, row t) at ist + (i * QB + t) * in_row: the row's 256 values as they are (bf16: 512
// bytes; fp32: 1 KB), then the norm weight's (512 bytes, normed rows). The 32 lanes copy, the half warps read back.
// 【注】IN_X：fp32 的 256 个值 = 1024 字节；IN_W：bf16 的 256 个权重 = 512 字节。
constexpr uint32_t IN_X = CHUNK_K * 4, IN_W = CHUNK_K * 2;
// 【注】in_row：每 (chunk, 行) 的暂存字节数：直接拷贝型（B_AUX / B_COPY）只有 512 字节的 bf16，归一化型是 IN_X + IN_W。
template <int SRC>
__host__ __device__ constexpr uint32_t in_row() { return SRC == B_AUX || SRC == B_COPY ? CHUNK_K * 2 : IN_X + IN_W; }
// 【注】GemvDesc::ist 打包了两项：低 20 位 = 暂存区在 B 缓冲中的偏移，高 12 位 = 每批多少个 chunk（由 schedule.py 按剩余空间算出）。
constexpr uint32_t IST_OFF_MASK = 0xFFFFFu;  // GemvDesc::ist: the staging's offset,
constexpr uint32_t IST_N_SHIFT = 20;         // then its chunks per batch
__device__ __forceinline__ uint32_t ist_off(const GemvDesc& d) { return d.ist & IST_OFF_MASK; }
__device__ __forceinline__ uint32_t ist_n(const GemvDesc& d) { return d.ist >> IST_N_SHIFT; }

// 【注】stage_row：整个 warp 把 chunk kc 的第 t 行的输入发成 cp.async。lane j 负责值 8j..8j+7（16 字节 bf16 或 32 字节 fp32），32 个 lane 正好 256 个值。
// row t of chunk kc into its staging row (lane j copies values 8 j .. 8 j + 7)
template <int SRC>
__device__ __forceinline__ void stage_row(const GemvDesc& d, const DkArgs& a, const WorkerConst& wc, uint32_t kc, int t, int lane,
                                          uint8_t* row) {
  // 【注】k：本 lane 的 8 个值在整行 K 里的起点。
  const uint32_t k = kc * CHUNK_K + 8 * lane;
  const int tok = row_token<SRC>(a, t);
  // 【注】fc 的输入是 NAUX = 5 个 target 层的 hidden state 拼接（K = 5 × HID）：k / HID 选第几层的张量，k % HID 是层内偏移；行步长 aux_stride。
  // 【注】无效行（tok < 0）不拷，暂存区留着旧字节，但 row_values 会把这行直接置零。
  if constexpr (SRC == B_AUX) {
    if (tok >= 0) cp_async16(row + 16 * lane, a.step.aux[k / HID] + (size_t)tok * a.step.aux_stride + k % HID);
  } else if constexpr (SRC == B_COPY) {
    // 【注】B_COPY：bf16 [8][K] 激活原样拷贝（attention 输出、MLP 的 silu*up）。
    cp_async16(row + 16 * lane, reinterpret_cast<const __nv_bfloat16*>(d.b[BT_X]) + (size_t)tok * d.K + k);
  } else {
    // 【注】归一化型：先拷 norm 权重（每行都需要，放在 IN_X 之后）。
    cp_async16(row + IN_X + 16 * lane, reinterpret_cast<const __nv_bfloat16*>(d.b[BT_NORM_W]) + k);
    if (tok >= 0) {
      if (d.xemb) {
        // 【注】layer 0：embedding 行（bf16，16 字节一 lane）。
        cp_async16(row + 16 * lane, a.tab.embed + (size_t)wc.ids[tok] * HID + k);
      } else {
        const float* x = reinterpret_cast<const float*>(d.b[BT_X]) + (size_t)tok * HID + k;
        // 【注】其余层：fp32 残差流，8 个值 = 32 字节，两次 16 字节 cp.async。
        cp_async16(row + 32 * lane, x);
        cp_async16(row + 32 * lane + 16, x + 4);
      }
    }
  }
}
// 【注】staged_row：从暂存行里取出第 b 块（半 warp 中 lane b 的 16 个值）的输入，用 32 位 shared 地址的 ld.shared.v4 读。
// block b's inputs from a staged row
template <int SRC>
__device__ __forceinline__ RowIn staged_row(const uint8_t* row, uint32_t b, bool emb) {
  RowIn in{{ZERO4, ZERO4, ZERO4, ZERO4}, {ZERO4, ZERO4}};
  // 【注】bf16 源一个块 32 字节，fp32 源一个块 64 字节。
  const uint8_t* x = row + (SRC == B_AUX || SRC == B_COPY || emb ? 32 : 64) * b;
  in.u[0] = lds128(x), in.u[1] = lds128(x + 16);
  if constexpr (!(SRC == B_AUX || SRC == B_COPY)) {
    // 【注】fp32 时再读后 32 字节。
    if (!emb) in.u[2] = lds128(x + 32), in.u[3] = lds128(x + 48);
    // 【注】norm 权重：在 IN_X 之后，每块 32 字节。
    const uint8_t* w = row + IN_X + 32 * b;
    in.w[0] = lds128(w), in.w[1] = lds128(w + 16);
  }
  return in;
}
// 【注】row_values：根据源类型把输入变成 16 个 fp32 值：无效行置零，直接拷贝型做 bf16 → fp32，归一化型做 RMSNorm。
// row t's block from its inputs (emb, r: the normed row's source and 1 / rms)
template <int SRC>
__device__ __forceinline__ void row_values(const DkArgs& a, const RowIn& in, int t, bool emb, float r, float (&v)[BLK_K]) {
  if (row_token<SRC>(a, t) < 0) {
#pragma unroll
    for (int e = 0; e < BLK_K; e++) v[e] = 0.f;
  } else if constexpr (SRC == B_AUX || SRC == B_COPY) {
    bf16x8(in.u[0], v);
    bf16x8(in.u[1], v + 8);
  } else {
    norm16(in, emb, r, v);
  }
}

// 【注】两阶段操作数（第一次出现）：B_NORM_CONV（gate_up 的输入）和 B_QKV（qkv 的输入）都是 conv(RMSNorm(x))，
// 【注】而这个分组卷积的系数来自紧挨在前面的 kernel projection GEMV（a_kp / m_kp，epilogue 为 E_COEF）。
// 【注】为了不空等：第一阶段在前一个 op 执行期间就做（RMSNorm(x) 写成 bf16 进暂存区；B_QKV 的 8..15 行上下文行直接量化进 tile），
// 【注】第二阶段等系数算完后再做卷积并量化（dk_roles.cuh prep_operand / finish_operand）。
// B_NORM_CONV / B_QKV in two phases, so most of the B build overlaps the previous op (the kernel projection that makes
// the conv's coefficients): the first writes rows 0..7 as bf16(norm(x)) into the op's staging and B_QKV's rows 8..15
// into the tiles; the second quantizes the conv over the staged rows once the coefficients exist.
__host__ __device__ constexpr bool is_two_phase(uint32_t bsrc) { return bsrc == B_NORM_CONV || bsrc == B_QKV; }

// 【注】load_prep：第一阶段一个 lane 的输入（直接从全局内存读，不走暂存区）：norm 权重 + x 的 16 个值。
// 【注】load_ctx：B_QKV 的上下文行 QB + t = 已提交 token t 的 fc 输出（bf16），以及 hidden_norm 的权重。
// the first phase's inputs of (chunk kc, row t) for block b: x's values and the norm weight's; B_QKV's context row
// QB + t (hidden_norm of the fc output of committed token t: u the fc output's bf16, w hidden_norm's)
__device__ __forceinline__ RowIn load_prep(const GemvDesc& d, const DkArgs& a, const WorkerConst& wc, uint32_t kc, int t, uint32_t b) {
  // 【注】k：本 lane 第 b 块在整行 K 中的起点。
  const uint32_t k = kc * CHUNK_K + BLK_K * b;
  RowIn in{{ZERO4, ZERO4, ZERO4, ZERO4}, {ZERO4, ZERO4}};
  const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(d.b[BT_NORM_W]) + k);
  in.w[0] = __ldg(w), in.w[1] = __ldg(w + 1);
  load_x16(d, a, wc, t, k, in);
  return in;
}
__device__ __forceinline__ RowIn load_ctx(const GemvDesc& d, const DkArgs& a, uint32_t kc, int t, uint32_t b) {
  const uint32_t k = kc * CHUNK_K + BLK_K * b;
  RowIn in{{ZERO4, ZERO4, ZERO4, ZERO4}, {ZERO4, ZERO4}};
  const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(d.b[BT_CTX_W]) + k);
  in.w[0] = __ldg(w), in.w[1] = __ldg(w + 1);
  // 【注】超出本步提交数 n_ctx 的行不读（u 保持 0）。
  if ((uint32_t)t < a.step.n_ctx) {
    const uint4* p =
        reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(d.b[BT_CTX]) + (size_t)t * HID + k);
    in.u[0] = __ldcg(p), in.u[1] = __ldcg(p + 1);
  }
  return in;
}
// 【注】ctx_values：vLLM 的 _C rms_norm（C++ kernel，非 Inductor）对上下文行的归一化：bf16((ctx * rstd) * w)，n_ctx 之后的行置零。
// vLLM's _C rms_norm of the context row: bf16((ctx * rstd) * w), zero past n_ctx
__device__ __forceinline__ void ctx_values(const RowIn& in, bool has_ctx, float r, float (&v)[BLK_K]) {
  float hv[BLK_K];
  bf16x8(in.u[0], v);
  bf16x8(in.u[1], v + 8);
  bf16x8(in.w[0], hv);
  bf16x8(in.w[1], hv + 8);
  // 【注】用位掩码清零而不是 has_ctx ? x : 0：lt_mask64(0, has_ctx) 在 has_ctx = 1 时为全 1，否则为 0；dk_common.cuh lt_mask64 的注释说明：ptxas 会把"与零 select"生成为先 CS2R 写零、再谓词写，而后续读取可能早于零值落地，所以改用掩码。
  const uint32_t ctx_mask = (uint32_t)lt_mask64(0u, (uint32_t)has_ctx);  // (zero by a mask: no select against zero)
#pragma unroll
  for (int e = 0; e < BLK_K; e++)
    v[e] = __uint_as_float(__float_as_uint(bf16_round(__fmul_rn(__fmul_rn(v[e], r), hv[e]))) & ctx_mask);
}

// 【注】卷积（DFlash 2 的分组卷积，第一次出现）：沿 query block 的 8 个 token 做 2 个 tap 的因果卷积，每 16 个通道一组（一组正好是一个 NVFP4 块）。
// 【注】第 t 个 token 的输出 y[t] = c0 * xn[t] + c1 * xn[t-1]，其中 c_tap = base[side][tap][通道]（静态权重）+ coef[t][side][tap][组]（由 kernel projection 按 token 动态算出）。
// 【注】side 0 用在 qkv / gate_up 的输入上（本文件），side 1 用在 o / down 输出加残差时（dk_finish.cuh finish_resid）。
// the conv's inputs of (chunk, row t) for block b (a conv group): token t's coefficients (tap 0 low, tap 1 high) from
// the staged records (each group's side-0 coef[g][0][tap][token] in bf16, 32 bytes: CONV_REC a chunk), the base
// kernel's taps (side 0: words 0..7 tap 0, 8..15 tap 1) from TMEM column tcol (warpgroup 0's copy)
static_assert(CONV_GSIZE == BLK_K, "a scale block is a conv group");
// 【注】CONV_REC：暂存区里一个 chunk 的系数记录字节数 = 16 组 × 2 tap × 8 token × 2 字节(bf16) = 512。每组 32 字节：前 16 字节 tap 0 的 8 个 token，后 16 字节 tap 1。
constexpr uint32_t CONV_REC = HALF * 2 * QB * 2;
// 【注】ConvIn：一个 lane 卷积所需输入：c = token t 的两个系数（低 16 位 tap 0，高 16 位 tap 1，bf16），base = 16 个 32 位字（本块 16 个通道的 tap 0、tap 1 base，bf16 两两打包）。
struct ConvIn {
  uint32_t c;
  uint32_t base[BASE_WORDS];
};
// 【注】load_conv：系数从 shared memory 暂存区读，base taps 从 TMEM 读（tcgen05.ld：每个 lane 读自己 lane 上连续 16 列）。
// 【注】worker warp 只能访问 TMEM 中自己 lane 象限（warp 号 % 4）的那 32 个 lane；warpgroup 0 的 4 个 warp 往 4 个象限各写了一份相同内容，所以任意 worker warp 都读得到。
__device__ __forceinline__ ConvIn load_conv(const uint8_t* coefs, uint32_t tcol, int t, uint32_t b) {
  // 【注】第 b 组的记录在本 chunk 记录中的偏移 b * 32。
  const uint8_t* rec = coefs + b * (2 * QB * 2);  // the group's record in its chunk's
  ConvIn in;
  // 【注】tap 0 的第 t 个 token 在 rec + 2t，tap 1 的在 rec + 16 + 2t。
  in.c = lds16(rec + 2 * t) | (lds16(rec + 2 * (QB + t)) << 16);
  tc_ld16_u32(tcol, in.base);
  return in;
}
// 【注】store_base：warpgroup 0（BaseRole）执行：把 chunk kc 第 b 块 16 个通道的两个 tap 的 base（side 0）从全局内存搬进本 lane 的 16 个 TMEM 列。
// 【注】base 布局 [side][tap][HID] bf16，所以 side 0 tap 1 在 base + HID。这样卷积阶段每步不用等一次 L2 往返。
// a lane's base taps of chunk kc's block b (both taps of its 16 channels) from the base kernel (bf16 [2][HID])
__device__ __forceinline__ void store_base(const __nv_bfloat16* base, uint32_t kc, uint32_t b, uint32_t tcol) {
  const uint32_t k = kc * CHUNK_K + BLK_K * b;
  const uint4* t0 = reinterpret_cast<const uint4*>(base + k);
  const uint4* t1 = reinterpret_cast<const uint4*>(base + HID + k);
  // 【注】tcgen05.st 发出后不在这里等待完成（调用者在循环末尾统一 tc_wait_st）。
  tc_st16_u32(tcol, __ldg(t0), __ldg(t0 + 1), __ldg(t1), __ldg(t1 + 1));
}
// 【注】conv_values：Inductor 对 side 0 卷积的写法：y = fma(c0, xn[t], (c1 * xn[t-1]) * (t & 7 >= 1))，系数在 fp32 中相加，最后舍入到 bf16。
// 【注】xn[t] 与 xn[t-1] 从暂存区（第一阶段写的 bf16 normed 行）读回；t = 0 时前一个值是零填充，所以掩码那一项本来就是 c1 * 0。
// Inductor's conv of the normed input (side 0): y = fma(c0, xn[t], (c1 * xn[t - 1]) * (t & 7 >= 1)),
// c_tap = base[0][tap] + coef[t][0][tap][g] in fp32, rounded to bf16; xn[t], xn[t - 1] read back from the staging (the
// block is the query block: row 0's previous value is the zero pad, so the mask's product is c1 * 0 already)
__device__ __forceinline__ void conv_values(const ConvIn& in, const uint8_t* stg, int t, uint32_t b, float (&v)[BLK_K]) {
  // 【注】卷积窗口就是 query block（8 个 token），所以 t & 7 只需判 t > 0。
  static_assert(QB == 8, "the conv's block is the query block");
  float b0[BLK_K], b1[BLK_K], n[BLK_K], p[BLK_K];
  const uint32_t* w = in.base;
  // 【注】16 个 base 字拆成 tap 0（b0）与 tap 1（b1）各 16 个通道的 fp32。
  bf16x8(make_uint4(w[0], w[1], w[2], w[3]), b0), bf16x8(make_uint4(w[4], w[5], w[6], w[7]), b0 + 8);
  bf16x8(make_uint4(w[8], w[9], w[10], w[11]), b1), bf16x8(make_uint4(w[12], w[13], w[14], w[15]), b1 + 8);
  // 【注】第 t 行在暂存区的位置：每行 STG_ROW 字节，第 b 块偏移 32b。
  const uint8_t* row = stg + t * STG_ROW + 32 * b;
  bf16x8(lds128(row), n), bf16x8(lds128(row + 16), n + 8);
  // 【注】前一个 token 是上一行（同一 chunk 的暂存区按 [行][256 值] 排列）。
  if (t > 0) {
    const uint8_t* prev_row = row - STG_ROW;
    bf16x8(lds128(prev_row), p), bf16x8(lds128(prev_row + 16), p + 8);
  } else {
#pragma unroll
    for (int e = 0; e < BLK_K; e++) p[e] = 0.f;
  }
  // 【注】系数：bf16 → fp32（低半为 tap 0，高半为 tap 1）。
  const float d0 = bf16lo(in.c), d1 = bf16hi(in.c);
  // 【注】c0 = base0 + d0、c1 = base1 + d1（__fadd_rn），再 fma(c0, n, c1 * p)，最后一次 bf16 舍入。显式 _rn 内建函数阻止编译器改写运算顺序。
#pragma unroll
  for (int e = 0; e < BLK_K; e++) v[e] = bf16_round(__fmaf_rn(__fadd_rn(b0[e], d0), n[e], __fmul_rn(__fadd_rn(b1[e], d1), p[e])));
}

// 【注】LM head 的 B 操作数（B_FP4）：最终 norm 后的 7 个 mask 位置（行 0..6 = token 1..7，行 7 为零），按 vLLM 方式量化成 NVFP4，
// 【注】并直接排成 B 缓冲里要求的样子：先是所有 chunk 的码值 tile [K/256][8 行][128 B]（SW128），再是两个 scale 平面。
// 【注】它由 OP_QUANT 分摊到所有 SM 各量化一部分写到全局内存的"image"，再由每个 SM 整份拷进自己的 B 缓冲（worker_gemv 的 default 分支）。
// The LM head's B operand: the final norm of the mask positions (rows 0..6 = tokens 1..7, row 7 zero) quantized as
// vLLM's NVFP4 input quantization, laid out as the B buffer holds it: the chunk tiles [K / 256][QB rows][128 B]
// (SW128), then their scales' planes (sfb_plane of K / 256 chunk positions).
// 【注】image 字节数 = 码值 8 行 × K/2 字节 + 两个 scale 平面。
__host__ __device__ constexpr uint32_t fp4_image_bytes(uint32_t K) { return QB * (K / 2) + 2 * sfb_plane(K / CHUNK_K, QB); }

// 【注】quant_block：OP_QUANT 中一个线程处理 image 的第 i 个 (行, 16 值块)。
// OP_QUANT's part: (row, 16-value block) i of the operand into the image at `img` (global memory: every SM quantizes a
// share once, then copies the whole image)
__device__ __forceinline__ void quant_block(const GemvDesc& d, const DkArgs& a, const WorkerConst& wc, uint32_t i, uint8_t* img) {
  // 【注】nblk：每行的块数 = K / 16。
  const uint32_t nblk = d.K / FP4_BLK;
  // 【注】i → 行 t、块 b、块的起始 K 下标 k0。
  const uint32_t t = i / nblk, b = i % nblk, k0 = b * FP4_BLK;
  uint32_t code[2] = {0u, 0u};
  uint8_t sfb = 0;
  // 【注】只有行 0..6 有效（对应 token 1..7）；行 7 保持全零码值和零 scale。
  if (t + 1 < (uint32_t)QB) {
    RowIn in{{ZERO4, ZERO4, ZERO4, ZERO4}, {ZERO4, ZERO4}};
    // 【注】最终 norm 的权重（BT_NORM_W）。
    const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(d.b[BT_NORM_W]) + k0);
    in.w[0] = __ldg(w), in.w[1] = __ldg(w + 1);
    // 【注】读 token t + 1 的 fp32 残差（最终层输出）。
    load_x16(d, a, wc, t + 1, k0, in);
    float v[BLK_K];
    // 【注】最终 RMSNorm，1 / rms 用 token t + 1 的。
    norm16(in, false, wc.rstd[t + 1], v);
    float amax = 0.f;
#pragma unroll
    for (int e = 0; e < BLK_K; e++) amax = fmaxf(amax, fabsf(v[e]));
    // 【注】与 quant16 相同的量化算术（这里内联写了一遍）：块 scale = e4m3(gs * amax / 6)，码值 = e2m1(v / (sfq / gs))。
    const float gs = d.gs;
    const __nv_fp8_e4m3 q(gs * (amax * rcp_approx_ftz(E2M1_MAX)));
    const float sfq = float(q);
    const float osc = sfq != 0.f ? rcp_approx_ftz(sfq * rcp_approx_ftz(gs)) : 0.f;
    // 【注】8 * ((j/2) % 4) 与 quant16 的 4 * (e % 8) 等价：第 j/2 对放进 code[j/8] 的第 (j/2)%4 个字节。
#pragma unroll
    for (int j = 0; j < FP4_BLK; j += 2) code[j / 8] |= f32x2_to_e2m1x2(v[j] * osc, v[j + 1] * osc) << (8 * ((j / 2) % 4));
    sfb = *reinterpret_cast<const uint8_t*>(&q);
  }
  // 【注】byte：本块 8 字节码值在该行打包码值中的起始字节（k0 / 2）；chunk：它落在第几个 128 字节 chunk。
  const uint32_t byte = k0 / 2, chunk = byte / CHUNK;  // the block's first byte in the row's packed codes, its chunk
  // 【注】本 chunk 的码值 tile：每 chunk 8 行 × 128 字节。
  uint8_t* tile = img + chunk * (QB * CHUNK);
  // 【注】在 SW128 tile 内：16 字节小块号 (byte % 128) >> 4 经 swizzle，块内偏移 byte & 15（0 或 8），一次写 8 字节。
  *reinterpret_cast<uint2*>(tile + sw128(t, (byte % CHUNK) >> 4) + (byte & 15)) = make_uint2(code[0], code[1]);
  // 【注】scale：image 中码值之后，[chunk][8 行][SFB_ROW]，再按 sfb_pos 放进对应平面与 k-step 位置（平面间距按 K/256 个 chunk、8 行计算）。
  img[QB * (d.K / 2) + chunk * (QB * SFB_ROW) + t * SFB_ROW + sfb_pos(b % SF_CHUNK, sfb_plane(d.K / CHUNK_K, QB))] = sfb;
}

}  // namespace dk
