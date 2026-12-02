// 【注】本文件概览：draft 的 attention（OP_ATTN），由 worker warpgroup（warp 12..19，8 个 warp，256 线程）执行，不用 tcgen05，而用老式的 warp 级 mma.sync。
// 【注】- 工作划分：一个"item" = (KV 头 h, key 分段 sp)。schedule 让 item 数 = NKVH × n_splits ≈ SM 数（proposal.py：n_splits = SM 数 / 8），每个 SM 一个 item。
// 【注】- GQA：一个 KV 头对应 GQA = 4 个 q 头，每个 q 头有 query block 的 8 个 token，所以一个 item 有 32 行 query（行号 = g * 8 + t）。
// 【注】- 每个 item 只处理全部 key 中的一段 [k0, k1)，算出未归一化的部分结果 (O, m, l)，写到全局内存；同一个头的所有 item 都写完后，再各自合并该头的一部分行，得到最终输出。
// 【注】- 数值：QKᵀ 用 bf16 mma.sync、fp32 累加；online softmax 用 exp2（分数预先乘 scale * log2(e)）；P 舍入成 bf16 再乘 V —— 与 FlashAttention 的算术一致。
// 【注】- 滑动窗口：每个 query 只看位置 ≥ 自己位置 - window_left 的 key；query block 内部不做因果遮挡（8 个 block token 互相都可见，代码只检查窗口下界）。
// The draft's attention as a worker-warp op (OP_ATTN): per (KV head, key split) item, the head's 32 query rows against
// the split's keys within each query's sliding window, by mma.sync bf16 -> fp32 with an online softmax in exp2 and P
// in bf16 for PV (FlashAttention's arithmetic); per item (O, m, l), merged by the head.
#pragma once
#include "dk_finish.cuh"

namespace dk {

// 【注】ATT_ROWS：每个 KV 头 32 行 query，行 r = g * QB + t（g = 组内第几个 q 头，t = block 内第几个 token）。
constexpr int ATT_ROWS = GQA * QB;               // 32 query rows per KV head: row = g * QB + t
// 【注】ATT_KC：一次处理 16 个 key（mma 的 n = 8，所以是两个 n-tile）。
constexpr int ATT_KC = 16;                       // keys per chunk (two mma n-tiles)
// 【注】ATT_KG：key 分两组：warp 的 kg = (w / 2) % 2，处理第 c 个 16-key chunk 中 c % 2 == kg 的那些。两组各自做 online softmax，最后合并。
constexpr int ATT_KG = 2;                        // key groups: warp w the chunks c % 2 == (w / 2) % 2
// 【注】ATT_DH：输出的 128 维分两半：warp 的 dh = w / 4，只负责输出维度 [64 dh, 64 dh + 64) 的 PV。
// 【注】综合起来 8 个 warp = 2（m-tile：query 行 0..15 / 16..31）× 2（key 组）× 2（维度半）。
constexpr int ATT_DH = 2;                        // dim halves: warp w the output dims of half w / 4
// 【注】ATT_MAXK：一个 item 最多 112 个 key（窗口 + block 分到各段后的上限，由 proposal.py 断言保证）。
constexpr int ATT_MAXK = 112;                    // keys per item at most (the window and the block over the splits)
constexpr int ATT_MAX_SPLITS = 32;               // items per KV head at most
// 【注】ATT_KROW：一个 key 在 shared memory 里占 512 字节：K 的 128 个 bf16（256 B），接着 V 的 128 个 bf16（256 B）。
constexpr int ATT_KROW = 2 * HDIM * 2;           // a key's K | V bytes in smem (16-byte pieces swizzled by the key)
// 【注】ATT_QROW：一个 query 行 256 字节。
constexpr int ATT_QROW = HDIM * 2;               // a query row's bytes in smem (swizzled likewise)
// 【注】ATT_PIECES：一个 key 行有 32 个 16 字节小块（前 16 个是 K，后 16 个是 V）。
constexpr int ATT_PIECES = ATT_KROW / 16;        // 16-byte pieces of a key's K | V
// 【注】shared memory 布局（借用 B 缓冲）：[0, ATT_Q_OFF) 放 key，之后放 32 行 query。总计 ATT_SMEM = 64 KB。
constexpr int ATT_Q_OFF = ATT_MAXK * ATT_KROW;   // the query rows after every key of the item
constexpr int ATT_SMEM = ATT_Q_OFF + ATT_ROWS * ATT_QROW;
// 【注】ATT_NT：每个 warp 的输出 n-tile 数 = 64 维 / 8 = 8。
constexpr int ATT_NT = HDIM / ATT_DH / 8;        // output n-tiles of a warp (its half of the dims)
// 【注】ATT_XW：key 组合并时每个 lane 交换的 float 数：8 个 n-tile × 4 个 O 值 + (m_lo, m_hi, l_lo, l_hi)。
constexpr int ATT_XW = ATT_NT * 4 + 4;           // a lane's exchange words in the key groups' combine: O, then m, l

// 【注】AttnDesc：attention op 的描述符，与 GemvDesc 同为 256 字节，共用一张描述符表（schedule.py add_attention 打包）。
struct AttnDesc {  // 256 bytes (schedule.py ATTN)
  // 【注】q / kvq：split 0 顺便输出 block 的 rope 后 q 与 k|v（我在 kernel 源码和 deploy 目录的 Python 中都没找到读者，推测供测试或调试）。
  uint64_t q, kvq;      // out (split 0 of each head): the query block's rope'd q [QB][NQH][HDIM] and its
                        // k | v rows [QB][NKVH][2 * HDIM] (bf16)
  // 【注】sums：qkv GEMV 的部分和（E_QKV，两个槽未相加、未舍入），attention 在 attn_inputs 里自己完成"加槽 + 舍入 + norm + rope"。
  uint64_t sums;        // the qkv op's sums (E_QKV: fp32 [2 parity][mtiles][NB][TILE_M])
  uint64_t cache;       // the layer's draft KV cache [block][NKVH][kv_block][k | v]
  // 【注】part_o / part_ml：每个 item 的部分结果：未归一化 O，以及每行的 (m, l)。m 存的是乘过 scale*log2(e) 的值。
  uint64_t part_o;      // fp32 [n_splits][NKVH][ATT_ROWS][HDIM]: unnormalized O of each item
  uint64_t part_ml;     // fp32 [n_splits][NKVH][ATT_ROWS][2]: row max (scaled log2 units), row sum
  uint64_t out;         // bf16 [QB][NQH][HDIM]: the attention output (the last split of a head merges the head's)
  // 【注】head_ctr：每个 KV 头一个计数器，item 写完部分结果后加 1；计数器不清零，目标值按 epoch 放大 ((epoch + 1) * n_splits)。
  uint64_t head_ctr;    // uint32 [NKVH]: the head's items stored (epoch-scaled)
  uint32_t n_splits, layer;
  // 【注】scale_log2 = HDIM^-0.5 * log2(e)：softmax 用 exp2 计算，exp(s * scale) = 2^(s * scale * log2 e)。
  float scale_log2;     // softmax scale * log2(e)
  uint32_t mtiles;      // the qkv op's M tiles (the sums' parity stride)
  uint64_t q_norm, k_norm;  // bf16 [HDIM]: q_norm's and k_norm's weights
  uint32_t pad[40];
};
static_assert(sizeof(AttnDesc) == 256, "AttnDesc layout");

// 【注】AttnSmem：每个 old key 在 draft KV cache 里的源地址（16 字节对齐），先算好再批量发 cp.async。
struct AttnSmem {  // the item's static shared state
  const uint8_t* rows[ATT_MAXK];  // each key's K | V source (16-byte aligned)
};

// 【注】ex2.approx.ftz：硬件 2^x 近似指令（SFU），ftz = 非规格化数清零。ex2(-inf) = +0。
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// 【注】AttnKeys：本步 attend 的 key 集合：先是 cache 里的上下文位置 [lo, L]（nc 个），再是 block 的 nstep + 1 个 token（key 下标 j = nc + t）。
// 【注】old_end：key 下标 < old_end 的是"本步之前就写进 cache 的"，可以直接从 cache 读；其余（本步刚提交的 token 和 block 本身）要从 qkv 的部分和现算。
// the attended keys of the step: [lo, L] from the cache, then the block's 8 (key index j); keys below old_end: written
// before this step (the rest: the step's committed tokens and the block, by the qkv op)
struct AttnKeys {
  int64_t lo, L;
  uint32_t nc, nk, old_end;
};
__device__ __forceinline__ AttnKeys attn_keys(const DkArgs& a, const StepState& s) {
  AttnKeys k;
  // 【注】窗口起点：最后一个已提交位置 L 往前 window_left 个（夹到 0）。
  k.L = s.last_pos;
  k.lo = max((int64_t)0, s.last_pos + 1 - (int64_t)a.tab.window_left);
  k.nc = (uint32_t)(k.L - k.lo + 1);
  // 【注】nk：总 key 数。超出 nstep + 1 的 block 行只是 GEMV 的 B 补齐用，不作为 key。
  k.nk = k.nc + a.tab.nstep + 1;  // (the block's tokens; the query rows past them pad the GEMVs' B)
  // 【注】本步第一个 target token 的位置；位置 ≥ 它的都是本步新提交的，cache 里还没有。
  const int64_t first_new_pos = __ldcg(a.step.positions);  // the step's first token: positions >= it are new
  // 【注】old_end = clamp(first_new_pos - lo, 0, nc)。
  k.old_end = (uint32_t)max((int64_t)0, min((int64_t)k.nc, first_new_pos - k.lo));
  return k;
}

// 【注】att_piece：第 j 行第 p 个 16 字节小块在 shared memory 中的字节偏移，小块号与 j % 8 异或（XOR swizzle）。
// 【注】原因：行长（256 或 512 字节）是 128 字节的倍数，不 swizzle 时连续 8 行的同一小块会落在同一组 bank 上；ldmatrix 恰好一次读 8 行的同一小块，异或后 8 行分散到 8 个不同位置，无 bank 冲突。
// 【注】异或只改低 3 位，所以小块仍留在原来的 128 字节组内。
// 16-byte piece p of row j (a key's K | V, or a query row) in shared memory: pieces XOR-swizzled by j % 8 within each
// 128 bytes (ldmatrix reads 8 consecutive rows' same piece: conflict-free)
__device__ __forceinline__ uint32_t att_piece(uint32_t j, uint32_t p, uint32_t row_bytes) {
  return j * row_bytes + ((p ^ (j & 7)) * 16);
}

// 【注】attn_inputs：从 qkv 的部分和构造本步需要的行：32 行 query、16 行 k、16 行 v（每组 16 行 = block 的 8 个 token + 本步提交的 8 个上下文 token）。
// 【注】query 行写入 qs；属于本 item key 范围 [k0, k1) 的 k/v 写入 kv；已提交 token 的 k/v 还要写进 draft KV cache（每个 token 只由包含它的那个 item 写一次）。
// The step's rows of KV head h from the qkv op's sums (the launch's parity): 32 query rows (q head GQA h + g, token t
// at row g QB + t), then 16 k and 16 v rows (the block's tokens, then the committed ones). The query rows into qs, this
// item's keys among the step's ([k0, k1)) into kv, the committed ones also into the draft KV cache.
// 【注】每个线程每半处理 16 维。
constexpr int ATT_IN_DIMS = HDIM / 2 / 4;  // dims per thread in each half
// 【注】(32 + 16 + 16) 行 × 4 线程 = 256 = worker 线程数。
static_assert((ATT_ROWS + 2 * NB) * 4 == NWT, "four threads per row");
static_assert(QKV_SLOTS == 2, "attn_inputs: two slots of the qkv sums");
__device__ void attn_inputs(const AttnDesc& g, const DkArgs& a, const StepState& s, const AttnKeys& ks, uint32_t h,
                            uint32_t sp, uint32_t k0, uint32_t k1, uint8_t* kv, uint8_t* qs, int pt, uint32_t epoch) {
  // four threads per row, each the 16 dims of a quarter of the first half and their rope partners
  // 【注】4 个线程一行：r = 行号，qd = 第几个线程，d0 = 它负责的起始维度。每个线程拿前半 [d0, d0+16) 以及后半中的 RoPE 搭档 [64+d0, 64+d0+16)（neox 风格 RoPE 把 d 与 d+64 配对旋转）。
  // 【注】同一行的 4 个线程是同一 warp 中相邻的 4 个 lane，可用 shuffle 归约。
  const int r = pt >> 2, qd = pt & 3, d0 = qd * ATT_IN_DIMS;
  constexpr int ROW_Q = 0;  // the row's kind: q
  constexpr int ROW_K = 1;  // k
  constexpr int ROW_V = 2;  // v
  // 【注】行 0..31 是 q，32..47 是 k，48..63 是 v。
  const int kind = r < ATT_ROWS ? ROW_Q : (r < ATT_ROWS + NB ? ROW_K : ROW_V);
  // 【注】t：q 行是 block 的第 t 个 token；k/v 行的 t ∈ 0..15，0..7 是 block、8..15 是上下文。
  const int t = kind == ROW_Q ? r % QB : (r - ATT_ROWS) % NB;
  // 【注】tile：qkv_proj 的哪个 M tile（= 哪个头）：q 头 GQA*h + g，k 头在 NQH + h，v 头在 NQH + NKVH + h。
  const uint32_t tile = kind == ROW_Q ? GQA * h + r / QB : (kind == ROW_K ? NQH + h : NQH + NKVH + h);
  // the row's key index among the item's (the committed token c = t - QB at its window position, the block's after the
  // window) and its position
  // 【注】上下文行：第 c = t - 8 个已提交 token。
  const bool is_ctx_row = kind != ROW_Q && t >= QB;
  const int c = t - QB;
  // 【注】has_token：上下文行只有前 n_valid 个（被接受的）有效；block 行只有前 nstep + 1 个有效。
  const bool has_token = kind == ROW_Q || (is_ctx_row ? (uint32_t)c < s.n_valid : t <= (int)a.tab.nstep);
  // 【注】位置：上下文行取它的真实位置（无效行用 L 作为一个合法的占位，只为读 cos/sin 不越界），block / query 行用 query_pos。
  const int64_t pos = is_ctx_row ? (has_token ? __ldcg(a.step.positions + c) : ks.L) : query_pos(a, s, t);
  // 【注】j：该行作为 key 的下标：上下文 token 在窗口里的位置 pos - lo，block token 排在窗口之后 nc + t。
  const uint32_t j = is_ctx_row ? (uint32_t)(pos - ks.lo) : ks.nc + (uint32_t)t;
  // (every row computed: the norm's shuffles take each warp)
  // 【注】是否是本 item 要的 key。注意所有行都会完整计算（RMSNorm 的 shuffle 需要整个 warp 参与）。
  const bool is_item_key = kind != ROW_Q && has_token && j >= k0 && j < k1;
  const size_t plane = (size_t)g.mtiles * NB * TILE_M;  // (a slot's: the qkv op's sums, qkv_part)
  // 【注】src：本行在 sums 中的位置：本 launch parity、第 0 个槽、tile、列 t；槽 1 在 + plane。
  const float* src = reinterpret_cast<const float*>(g.sums) + (epoch & 1) * QKV_SLOTS * plane +
                     ((size_t)tile * NB + (size_t)t) * TILE_M;
  // 【注】两个槽的和先相加再舍入成 bf16，等价于 GEMM 输出的 bf16。
  // the two slots' sums, rounded to bf16 as the GEMM's output
  float x[2][ATT_IN_DIMS];
#pragma unroll
  for (int half = 0; half < 2; half++) {
#pragma unroll
    for (int i = 0; i < ATT_IN_DIMS; i += 4) {
      // 【注】float4 读 4 个连续维度（同一列 128 行连续，所以维度是连续的）。
      const float4 f = __ldcg(reinterpret_cast<const float4*>(src + half * ROPE_HALF + d0 + i));
      const float4 f1 = __ldcg(reinterpret_cast<const float4*>(src + plane + half * ROPE_HALF + d0 + i));
      x[half][i] = bf16_round(f.x + f1.x), x[half][i + 1] = bf16_round(f.y + f1.y);
      x[half][i + 2] = bf16_round(f.z + f1.z), x[half][i + 3] = bf16_round(f.w + f1.w);
    }
  }
  // 【注】q / k：先做 head 维的 RMSNorm（q_norm / k_norm，Qwen3 风格），再做 neox RoPE，全部 fp32，最后只舍入一次。v 行跳过。
  // q / k: RMSNorm over the head dim (the squares per thread, then over the four) and neox rope in fp32, one rounding
  if (kind != ROW_V) {
    float ss = 0.f;
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int i = 0; i < ATT_IN_DIMS; i++) ss += x[half][i] * x[half][i];
    // 【注】平方和：先线程内 32 个值，再与同一行另外 3 个线程（lane ^ 1、lane ^ 2）shuffle 相加。
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    // 【注】rstd = rsqrt(mean + eps)，div.full 与 rsqrt.approx 与 Triton 的 PTX 一致。
    const float rstd = rsqrt_tri(div_full(ss, (float)HDIM) + NORM_EPS);
    const __nv_bfloat16* wn = reinterpret_cast<const __nv_bfloat16*>(kind == ROW_Q ? g.q_norm : g.k_norm);
    // 【注】cos|sin 表：每个位置一行 128 个 bf16，前 64 是 cos，后 64 是 sin。
    const __nv_bfloat16* cs = a.tab.cos_sin + (size_t)pos * HDIM;
    float wv[2][ATT_IN_DIMS], cv[ATT_IN_DIMS], sv[ATT_IN_DIMS];
    // 【注】一次读 8 个 bf16（16 字节）：norm 权重的两半、cos、sin。
#pragma unroll
    for (int i = 0; i < ATT_IN_DIMS; i += 8) {
      bf16x8(__ldg(reinterpret_cast<const uint4*>(wn + d0 + i)), &wv[0][i]);
      bf16x8(__ldg(reinterpret_cast<const uint4*>(wn + ROPE_HALF + d0 + i)), &wv[1][i]);
      bf16x8(__ldg(reinterpret_cast<const uint4*>(cs + d0 + i)), &cv[i]);
      bf16x8(__ldg(reinterpret_cast<const uint4*>(cs + ROPE_HALF + d0 + i)), &sv[i]);
    }
#pragma unroll
    for (int i = 0; i < ATT_IN_DIMS; i++) {
      // 【注】先 norm：x * rstd * w（两次独立乘法）。
      const float xn_lo = __fmul_rn(__fmul_rn(x[0][i], rstd), wv[0][i]),
                  xn_hi = __fmul_rn(__fmul_rn(x[1][i], rstd), wv[1][i]);
      // Inductor: fma(xn, cos, -(partner * sin)) for the first half, fma(xn, cos, partner * sin) for the second
      // 【注】RoPE：前半 x' = x_lo * cos - x_hi * sin，后半 x' = x_hi * cos + x_lo * sin，写法与 Inductor 生成的 fma 形式完全一致。
      x[0][i] = __fmaf_rn(xn_lo, cv[i], -__fmul_rn(xn_hi, sv[i]));
      x[1][i] = __fmaf_rn(xn_hi, cv[i], __fmul_rn(xn_lo, sv[i]));
    }
  }
  // 【注】打包成 bf16：每半 16 维 = 2 个 uint4。
  uint4 o[2][ATT_IN_DIMS / 8];
#pragma unroll
  for (int half = 0; half < 2; half++)
#pragma unroll
    for (int i = 0; i < ATT_IN_DIMS / 8; i++) o[half][i] = pack_bf16x8(&x[half][i * 8]);
  // 【注】目标小块：前半维度 d0.. 是小块 d0/8，后半 64+d0.. 是小块 8 + d0/8；v 行在 key 行里还要再偏移 16 个小块（排在 K 之后）。
  // 16-byte pieces of the row: dims d0.. at d0 / 8, 64 + d0.. at 8 + d0 / 8 (a k row's v is 16 pieces further)
  const uint32_t p0 = d0 / 8, vp = kind == ROW_V ? HDIM * 2 / 16 : 0u;
  // 【注】query 行写进 qs（按 att_piece swizzle）。
  if (kind == ROW_Q) {
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int i = 0; i < ATT_IN_DIMS / 8; i++) sts128(qs + att_piece(r, half * 8 + p0 + i, ATT_QROW), o[half][i]);
  // 【注】本 item 的 key：写进 kv 的第 j - k0 行。
  } else if (is_item_key) {
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int i = 0; i < ATT_IN_DIMS / 8; i++) sts128(kv + att_piece(j - k0, vp + half * 8 + p0 + i, ATT_KROW), o[half][i]);
    // 【注】已提交 token：k/v 还要写进 draft KV cache 的对应页。
    if (is_ctx_row) {  // the committed token's k / v into the draft KV cache (its block; the null block takes none)
      const uint32_t kvb = a.tab.kv_block;
      const int32_t blk = __ldcg(a.step.block_table + pos / kvb);
      // 【注】物理块号 0 是 vLLM 的空块，不写。
      if (blk != 0) {
        // 【注】cache 布局 [块][KV 头][kv_block][k|v]，每行 2*HDIM（= 4*HDIM/2）个 bf16；行内按 uint4（8 个 bf16）下标写，v 部分再偏移 vp = 16 个 uint4。
        uint4* row = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(g.cache) +
                                              (((size_t)blk * NKVH + h) * kvb + (size_t)(pos % kvb)) * (4 * HDIM / 2));
#pragma unroll
        for (int half = 0; half < 2; half++)
#pragma unroll
          for (int i = 0; i < ATT_IN_DIMS / 8; i++) row[vp + half * 8 + p0 + i] = o[half][i];
      }
    }
  }
  // 【注】split 0 的 item 额外把 block 的 q 和 k|v 写到 g.q / g.kvq。
  if (sp == 0 && !is_ctx_row) {  // the block's q and k | v rows
    uint4* dst = kind == ROW_Q
        ? reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(g.q) + ((size_t)t * NQH + tile) * HDIM)
        : reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(g.kvq) + ((size_t)t * NKVH + h) * (2 * HDIM)) + vp;
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int i = 0; i < ATT_IN_DIMS / 8; i++) dst[half * 8 + p0 + i] = o[half][i];
  }
}

// 【注】attn_merge_rows：一个头的所有 item 都写完部分结果后，把该头 32 行的合并工作分给它的 n_splits 个 item：item sp 合并行 [32 sp / n, 32 (sp+1) / n)。
// 【注】合并公式：M = max_s m_s，out = Σ_s O_s 2^(m_s - M) / Σ_s l_s 2^(m_s - M)（m 已是 log2 单位）。
// 【注】线程分工：一个"unit" = 某行的 4 个连续维度，由 4 个 lane 负责，每个 lane 处理 1/4 的 split（s = j, j+4, ...），所有加载一次发出，最后用 shuffle 合并 4 个 lane。
// the head's merge, distributed over its items once all are stored: item sp merges rows [32 sp / n, 32 (sp + 1) / n),
// out = sum_s O_s 2^(m_s - M) / sum_s l_s 2^(m_s - M); 4 lanes per 4 dims of a row, each a quarter of the splits
// (unrolled: every load of a pass, m, l and O, in flight at once), combined by shuffles
__device__ void attn_merge_rows(const AttnDesc& g, uint32_t h, uint32_t sp, int pt) {
  // 【注】UNITS：一行 32 个 unit；PER：每个 lane 最多处理 8 个 split。
  constexpr int UNITS = HDIM / 4, LANES = 4, PER = ATT_MAX_SPLITS / LANES;
  // 【注】本 item 负责的行区间。
  const uint32_t r0 = ATT_ROWS * sp / g.n_splits, r1 = ATT_ROWS * (sp + 1) / g.n_splits;
  // 【注】j：本线程在 unit 的 4 个 lane 中的序号。
  const int n_units = (int)(r1 - r0) * UNITS, j = pt % LANES;
  // 【注】相邻 split 的部分结果在全局内存中的步长。
  const size_t ml_stride = (size_t)NKVH * ATT_ROWS * 2, o_stride = (size_t)NKVH * ATT_ROWS * HDIM;
  // 【注】外层循环对整个 warp 统一（u0 对所有 lane 相同），保证下面的 shuffle 每个 lane 都参与；超出范围的 lane 用 has_unit 屏蔽。
  for (int u0 = 0; u0 < n_units; u0 += NWT / LANES) {  // whole warps iterate together (the shuffles)
    const int unit = u0 + pt / LANES;
    const bool has_unit = unit < n_units;
    const uint32_t r = r0 + (has_unit ? unit / UNITS : 0);
    const int d4 = (unit % UNITS) * 4;
    const float* pm = reinterpret_cast<const float*>(g.part_ml) + ((size_t)h * ATT_ROWS + r) * 2;
    const float* po = reinterpret_cast<const float*>(g.part_o) + ((size_t)h * ATT_ROWS + r) * HDIM + d4;
    float m[PER], l[PER];  // every split's (m, l) and O in one round trip
    float4 v[PER];
    // 【注】把本 lane 负责的所有 split 的 m、l、O 同时加载（__ldcg：别的 SM 刚写的，只经 L2）；不存在的 split 用 m = -inf、l = 0、O = 0 填充。
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const uint32_t s = j + i * LANES;
      const bool has_split = has_unit && s < g.n_splits;
      m[i] = has_split ? __ldcg(pm + s * ml_stride) : -INFINITY;
      l[i] = has_split ? __ldcg(pm + s * ml_stride + 1) : 0.f;
      v[i] = has_split ? __ldcg(reinterpret_cast<const float4*>(po + s * o_stride)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // 【注】先求本 lane 的最大 m，再与另 3 个 lane 交换求 4 个 lane 的最大。
    float mx = m[0];
#pragma unroll
    for (int i = 1; i < PER; i++) mx = fmaxf(mx, m[i]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    // 【注】所有 split 都没有有效 key（m 全是 -inf）时用 0 作基准，避免 -inf - (-inf) = NaN。
    const float ms = mx == -INFINITY ? 0.f : mx;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float lsum = 0.f;
    // 【注】加权累加：w = 2^(m_s - M)。
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const uint32_t s = j + i * LANES;
      if (!has_unit || s >= g.n_splits) continue;
      const float w = ex2_approx(m[i] - ms);  // (0 at m = -inf: ex2.approx.ftz(-inf) = +0, no select against zero)
      lsum = fmaf(l[i], w, lsum);
      acc.x = fmaf(v[i].x, w, acc.x), acc.y = fmaf(v[i].y, w, acc.y), acc.z = fmaf(v[i].z, w, acc.z), acc.w = fmaf(v[i].w, w, acc.w);
    }
    // 【注】4 个 lane 的 l 和 O 相加。
#pragma unroll
    for (int o = 1; o < LANES; o <<= 1) {
      lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
      acc.x += __shfl_xor_sync(0xffffffffu, acc.x, o), acc.y += __shfl_xor_sync(0xffffffffu, acc.y, o);
      acc.z += __shfl_xor_sync(0xffffffffu, acc.z, o), acc.w += __shfl_xor_sync(0xffffffffu, acc.w, o);
    }
    // 【注】每个 unit 只由 j == 0 的 lane 写出。
    if (!has_unit || j != 0) continue;
    // 【注】l = 0（没有任何 key）时输出 0。
    const float inv = lsum > 0.f ? 1.0f / lsum : 0.f;
    // 【注】行 r → q 头 GQA*h + gq、token t；输出 bf16 [QB][NQH][HDIM]，一次写 4 个 bf16（8 字节）。
    const int gq = r / QB, t = r % QB;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(g.out) + ((size_t)t * NQH + GQA * h + gq) * HDIM + d4;
    *reinterpret_cast<uint2*>(out) = make_uint2(pack_bf16x2(acc.x * inv, acc.y * inv), pack_bf16x2(acc.z * inv, acc.w * inv));
  }
}

// 【注】attn_item：一个 item 的完整流程（256 个 worker 线程，pt = 线程号）：
// 【注】1) 先算 old key 的 cache 地址（不依赖本步 qkv）；2) 等 B 缓冲空出来（上一条 GEMV 的 MMA 读完），发 cp.async 加载 old key；
// 【注】3) 等 qkv op 完成（in.dep 计数器），用 attn_inputs 写入 query 和本步新 key；4) 主循环：QKᵀ、掩码、online softmax、PV；
// 【注】5) 两个 key 组合并；6) 写部分结果，头计数器 +1；7) 等同头所有 item 写完后，合并本 item 负责的那些行。
// OP_ATTN: item = h * n_splits + s. Every key of the item into the B buffer once the MMA is done with it (cc), the old
// ones before the qkv op's counter, then the query rows; warp w: m-tile w % 2, the 16-key chunks c % 2 == (w / 2) % 2,
// the dims of half w / 4; the 2 key groups combine, then the head's items merge a share of its rows each.
__device__ void attn_item(const Instr& in, const AttnDesc& g_ref, const DkArgs& a, const Smem& sm, const RingPos& cc,
                          AttnSmem& as, int pt, uint32_t epoch, const Trace& tr) {
  // 【注】时间戳编号（Trace::stamp）。
  constexpr int TS_DEP = 1;      // the trace's points (Trace::stamp): the dependency's wait
  constexpr int TS_DEP_MET = 2;  // its end
  constexpr int TS_INPUTS = 6;   // the item's keys and query rows in
  constexpr int TS_KEYS = 3;     // the keys done
  constexpr int TS_STORED = 4;   // the partial stored
  constexpr int TS_HEAD = 5;     // every item of the head stored
  // 【注】把描述符拷到寄存器：如果通过全局引用读，每次 store 之后编译器都得重新读字段。
  const AttnDesc g = g_ref;  // (registers: read through the global reference, a field is re-read after every store)
  const StepState s = step_state(a);
  const AttnKeys ks = attn_keys(a, s);
  // 【注】in.r0 就是 item 号：h = KV 头，sp = 第几段。
  const uint32_t h = in.r0 / g.n_splits, sp = in.r0 % g.n_splits;
  // 【注】把 nk 个 key 均匀切成 n_splits 段，本 item 负责 [k0, k1)。
  const uint32_t k0 = (uint32_t)((uint64_t)ks.nk * sp / g.n_splits), k1 = (uint32_t)((uint64_t)ks.nk * (sp + 1) / g.n_splits);
  // 【注】nk_pad：向上取整到 16 的倍数（主循环按 16 个 key 一块）。
  const uint32_t nk = k1 - k0, nk_pad = (nk + ATT_KC - 1) / ATT_KC * ATT_KC;
  // 【注】key 和 query 都放在 B 缓冲里（attention 期间它是 worker 的 scratch）。
  uint8_t* kv = sm.bbuf;
  uint8_t* qs = sm.bbuf + ATT_Q_OFF;
  // 【注】w：本线程所在的 worker warp（0..7），lane：warp 内 lane。
  const int w = pt >> 5, lane = pt & 31;
  // 【注】warp 分工：mt = w & 1（query 行 0..15 还是 16..31），kg = (w >> 1) & 1（key 组），dh = w >> 2（输出维度的哪一半）。
  const int mt = w & 1, kg = (w >> 1) & 1, dh = w >> 2;
  // 【注】old key（本步之前已在 cache）的源地址：依赖块表查询，可以在等待依赖之前并行做完。
  // the rows of the keys written before this step (block-table lookups in parallel): before the dependency
  // 【注】本 item 中 old key 的个数（本 item 的 key 与 [0, old_end) 的交集）。
  const uint32_t n_old = ks.old_end > k0 ? min(nk, ks.old_end - k0) : 0u;
  for (uint32_t j = k0 + pt; j < k0 + n_old; j += NWT) {
    const int64_t pos = ks.lo + j;
    const int32_t blk = __ldcg(a.step.block_table + pos / a.tab.kv_block);
    const size_t row = ((size_t)blk * NKVH + h) * a.tab.kv_block + (size_t)(pos % a.tab.kv_block);
    // 【注】cache 一行 = K|V = 2 * HDIM 个 bf16 = 4 * HDIM 字节。
    as.rows[j - k0] = reinterpret_cast<const uint8_t*>(g.cache) + row * (4 * HDIM);
  }
  // 【注】0 号线程等 ring 排空：B 缓冲此时可能还被上一条 GEMV 的 MMA 读着（cc 是 worker 的 ring 位置）。
  if (pt == 0) wait_ring_drained(sm, cc);
  // 【注】BAR_WRK：worker 256 线程的具名 barrier（bar.sync id, 256），不影响其它角色。
  named_sync(BAR_WRK, NWT);
  // 【注】最后一个 16-key 块里超出 nk 的行清零：这些位置的 P 本来就是 0，但如果 V 里残留的旧字节恰好是 NaN，0 * NaN 仍是 NaN，所以必须清零。
  // the last chunk's rows past the item zeroed (P is 0 there, but stale bytes could be NaN), the old keys' loads
  for (uint32_t i = nk * ATT_PIECES + pt; i < nk_pad * ATT_PIECES; i += NWT)
    *reinterpret_cast<uint4*>(kv + att_piece(i / ATT_PIECES, i % ATT_PIECES, ATT_KROW)) = make_uint4(0u, 0u, 0u, 0u);
  // 【注】cp.async 把 old key 的 K|V（每 key 32 个 16 字节小块）从 cache 搬进 kv，按 att_piece swizzle 存放。
  for (uint32_t i = pt; i < n_old * ATT_PIECES; i += NWT)
    cp_async16(kv + att_piece(i / ATT_PIECES, i % ATT_PIECES, ATT_KROW), as.rows[i / ATT_PIECES] + (i % ATT_PIECES) * 16);
  cp_async_commit();
  // 【注】0 号线程等 qkv op 的完成计数器达到 (epoch + 1) × 应到数（计数器跨 launch 不清零，目标值随 epoch 增长）；这期间 cp.async 仍在后台搬数据。
  if (pt == 0) {
    tr.stamp(TS_DEP);
    if (in.dep != NO_CTR) wait_counter(a.counters + in.dep, (epoch + 1) * a.ctr_count[in.dep]);
    tr.stamp(TS_DEP_MET);
  }
  // 【注】依赖满足后整个 worker 组继续。
  named_sync(BAR_WRK, NWT);
  // the step's query rows and keys from the qkv op's sums
  // 【注】本步的 query 行和新 key（含写 cache）。
  attn_inputs(g, a, s, ks, h, sp, k0, k1, kv, qs, pt, epoch);
  // 【注】mma 的 C 片段布局（见下）：lane 持有第 lane/4 行和第 lane/4 + 8 行，所以本线程关心 m-tile 内的这两行 r_lo / r_hi。
  // this thread's rows (lane / 4, + 8 of the m-tile): their tokens' window starts
  const int r_lo = mt * 16 + lane / 4, r_hi = r_lo + 8;
  // 【注】两行各自的窗口下界：query token t = r % 8 的位置是 L + 1 + t，只能看位置 ≥ L + 1 + t - window_left 的 key。
  const int64_t win_lo = ks.L + 1 + (r_lo % QB) - (int64_t)a.tab.window_left;
  const int64_t win_hi = ks.L + 1 + (r_hi % QB) - (int64_t)a.tab.window_left;
  // 【注】o：本线程的输出累加器，8 个 n-tile × 4 个 fp32（C 片段：[0][1] 属于 r_lo 行的两列，[2][3] 属于 r_hi 行）。
  float o[ATT_NT][4];
#pragma unroll
  for (int i = 0; i < ATT_NT; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  // 【注】online softmax 状态：每行的当前最大值 m（原始分数单位）和指数和 l。
  float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.f, l_hi = 0.f;
  const float sl2 = g.scale_log2;
  // 【注】等 cp.async 全部完成，再 barrier，确保所有线程写的 query / key 都可见。
  cp_async_wait<0>();
  named_sync(BAR_WRK, NWT);
  if (pt == 0) tr.stamp(TS_INPUTS);
  // 【注】主循环：本 warp 的 key 组处理第 kg、kg+2、kg+4 ... 个 16-key 块（j0 每次跨 32 个 key）。
  for (uint32_t j0 = kg * ATT_KC; j0 < nk; j0 += ATT_KG * ATT_KC) {
    // 【注】sc：16 行 × 16 key 的分数，两个 n-tile（各 8 个 key），每个 4 个 fp32。
    float sc[ATT_KC / 8][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    // 【注】S = Q Kᵀ：head 维 128 分成 8 步，每步 16 维（mma 的 k = 16）。注意 dh = 0 和 dh = 1 两个 warp 会算出同样的 S（各自完整算一遍），换来不必在 warp 之间交换 P。
    // 【注】mma.sync.m16n8k16（第一次出现）：一个 warp 协作完成 D[16×8] += A[16×16] · B[16×8]，bf16 输入、fp32 累加。寄存器片段布局（g = lane/4，c = lane%4）：
    // 【注】A：a0 = (行 g, k 2c..2c+1)，a1 = (行 g+8, k 同)，a2 = (行 g, k 8+2c..)，a3 = (行 g+8, k 8+2c..)；B：b0 = (k 2c..2c+1, 列 g)，b1 = (k 8+2c.., 列 g)；D：d0,d1 = (行 g, 列 2c, 2c+1)，d2,d3 = (行 g+8, 同列)。
    // 【注】ldmatrix.x4（第一次出现）：warp 一次从 shared memory 读 4 个 8×8 的 bf16 矩阵，lane 0..7 / 8..15 / 16..23 / 24..31 分别给出第 0/1/2/3 个矩阵的 8 个行地址；
    // 【注】结果第 i 个寄存器是第 i 个矩阵中"第 lane/4 行、第 2(lane%4) 和 2(lane%4)+1 列"两个元素，正好是 mma 片段的形状。
#pragma unroll
    for (int kk = 0; kk < HDIM / 16; kk++) {
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      // 【注】Q 的 A 片段：lane%16 选行（0..15），lane/16 选维度的前 8 / 后 8。于是矩阵 0 = (行 0..7, 维 0..7) → a0，1 = (行 8..15, 维 0..7) → a1，2 = (行 0..7, 维 8..15) → a2，3 = (行 8..15, 维 8..15) → a3。
      ldsm_x4(qs + att_piece(mt * 16 + (lane % 16), kk * 2 + lane / 16, ATT_QROW), a0, a1, a2, a3);
      // two n-tiles: matrices (keys 0.., dims k), (keys 0.., dims k + 8), (keys 8.., dims k), (keys 8.., dims k + 8)
      // 【注】K 的 B 片段（不转置）：K 在 smem 中按"行 = key、列 = 维"存，正好就是 B（k = 维 × n = key）的列主序。lane%8 + (lane/16)*8 选 key，(lane/8)%2 选维度半：
      // 【注】b0/b1 = key 0..7 的维度前/后 8，b2/b3 = key 8..15 的维度前/后 8。
      ldsm_x4(kv + att_piece(j0 + (lane % 8) + (lane / 16) * 8, kk * 2 + (lane / 8) % 2, ATT_KROW), b0, b1, b2, b3);
      // 【注】sc[0]：key 0..7 的分数；sc[1]：key 8..15。
      mma16816(sc[0], a0, a1, a2, a3, b0, b1);
      mma16816(sc[1], a0, a1, a2, a3, b2, b3);
    }
    // 【注】掩码并求本块每行的最大值：sc[nt][e] 是 (r_lo 行, key nt*8 + 2c + e)，sc[nt][2+e] 是 r_hi 行的同一 key。
    float cmax_lo = -INFINITY, cmax_hi = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < ATT_KC / 8; nt++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        // 【注】本线程这个分数对应的 key（item 内下标）。
        const uint32_t j = j0 + nt * 8 + (lane % 4) * 2 + e;  // the key (item index)
        const uint32_t kj = k0 + j;
        // 【注】key 的全局位置：cache 部分是 lo + kj，block 部分是 L + 1 + (kj - nc)。
        const int64_t pos = kj < ks.nc ? ks.lo + kj : ks.L + 1 + (kj - ks.nc);
        // 【注】超出本 item 的 key（补齐行）或在窗口之外的 key 分数置 -inf。
        const bool in_item = j < nk;
        if (!in_item || pos < win_lo) sc[nt][e] = -INFINITY;
        if (!in_item || pos < win_hi) sc[nt][2 + e] = -INFINITY;
        cmax_lo = fmaxf(cmax_lo, sc[nt][e]);
        cmax_hi = fmaxf(cmax_hi, sc[nt][2 + e]);
      }
    }
    // 【注】同一行的分数分布在 4 个相邻 lane（lane%4 不同）上：xor 1、2 两次 shuffle 求行最大值。
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      cmax_lo = fmaxf(cmax_lo, __shfl_xor_sync(0xffffffffu, cmax_lo, o2));
      cmax_hi = fmaxf(cmax_hi, __shfl_xor_sync(0xffffffffu, cmax_hi, o2));
    }
    // 【注】mn：新的行最大值；ms：用作指数基准的最大值（全被遮挡仍为 -inf 时取 0，避免 NaN）。
    const float mn_lo = fmaxf(m_lo, cmax_lo), mn_hi = fmaxf(m_hi, cmax_hi);
    const float ms_lo = mn_lo == -INFINITY ? 0.f : mn_lo, ms_hi = mn_hi == -INFINITY ? 0.f : mn_hi;
    // 【注】al：旧状态的缩放因子 2^((m_old - m_new) * scale_log2)。m_old 为 -inf（之前什么都没看到）时让指数为 0、al = 1；此时 l 与 O 都是 0，乘 1 不影响。
    // 【注】写成 m * sl2 - ms * sl2 而不是 (m - ms) * sl2，是为了与 FlashAttention 的算术逐位一致。
    const float al_lo = ex2_approx((m_lo == -INFINITY ? ms_lo : m_lo) * sl2 - ms_lo * sl2);
    const float al_hi = ex2_approx((m_hi == -INFINITY ? ms_hi : m_hi) * sl2 - ms_hi * sl2);
    m_lo = mn_lo, m_hi = mn_hi;
    // 【注】按新最大值重新缩放已有的 l 和 O（online softmax 的核心）。
    l_lo *= al_lo, l_hi *= al_hi;
#pragma unroll
    for (int i = 0; i < ATT_NT; i++) {
      o[i][0] *= al_lo, o[i][1] *= al_lo;
      o[i][2] *= al_hi, o[i][3] *= al_hi;
    }
    // 【注】P = 2^(s * sl2 - m * sl2)（fmaf 一次完成）。行和 l 用 fp32 的 P 累加；乘 V 用舍入成 bf16 的 P。
    // P = exp2(s * sl2 - m * sl2): row sums from fp32 P, the PV product from bf16 P
    uint32_t pa[ATT_KC / 8][2];
    // 【注】b_lo / b_hi：-m * sl2，作为 fma 的加数。
    const float b_lo = -ms_lo * sl2, b_hi = -ms_hi * sl2;
#pragma unroll
    for (int nt = 0; nt < ATT_KC / 8; nt++) {
      const float p0 = ex2_approx(fmaf(sc[nt][0], sl2, b_lo)), p1 = ex2_approx(fmaf(sc[nt][1], sl2, b_lo));
      const float p2 = ex2_approx(fmaf(sc[nt][2], sl2, b_hi)), p3 = ex2_approx(fmaf(sc[nt][3], sl2, b_hi));
      // 【注】本线程的部分行和（只含自己的 2 列 × 2 个 n-tile），4 个 lane 的合并留到循环结束后。
      l_lo += p0 + p1, l_hi += p2 + p3;
      // 【注】关键技巧：S 的 C 片段布局与下一次 mma 的 A 片段布局对应，P 不必经过 shared memory，直接在寄存器里打包：
      // 【注】pa[0][0] = (r_lo 行, key 0..7 中的 2 个) = a0，pa[0][1] = (r_hi 行, key 0..7) = a1，pa[1][0] = (r_lo, key 8..15) = a2，pa[1][1] = (r_hi, key 8..15) = a3。
      pa[nt][0] = pack_bf16x2(p0, p1);
      pa[nt][1] = pack_bf16x2(p2, p3);
    }
    // 【注】O += P · V：P 为 16 行 × 16 key，V 为 16 key × 本 warp 的 64 维（8 个 n-tile），每次 ldmatrix 取两个 n-tile。
    // O += P (16 x 16 keys) V (16 keys x 64 dims): V^T fragments by transposed loads, two n-tiles per load
#pragma unroll
    for (int nt = 0; nt < ATT_NT; nt += 2) {
      uint32_t b0, b1, b2, b3;
      // 【注】小块号：V 在 key 行里排在 K 后面（+16），再加本 warp 维度半的偏移 dh*8、n-tile 号 nt，以及 lane/16 选第二个 n-tile。
      const uint32_t piece = HDIM * 2 / 16 + dh * ATT_NT + nt + lane / 16;  // (V's pieces follow K's)
      // 【注】V 的 B 片段需要 (k = key, n = 维)，而 smem 中是"行 = key、列 = 维"，所以用 .trans 转置加载：
      // 【注】lane%8 + ((lane/8)%2)*8 选 key 0..15，于是 b0 = (key 0..7, 第 nt 个 8 维)，b1 = (key 8..15, 同)，b2/b3 = 第 nt+1 个 8 维。
      ldsm_x4_t(kv + att_piece(j0 + (lane % 8) + ((lane / 8) % 2) * 8, piece, ATT_KROW), b0, b1, b2, b3);
      // 【注】两个 n-tile 分别做一次 mma，A 都是 pa。
      mma16816(o[nt], pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0, b1);
      mma16816(o[nt + 1], pa[0][0], pa[0][1], pa[1][0], pa[1][1], b2, b3);
    }
  }
  // 【注】循环结束：把同一行分布在 4 个 lane 上的 l 合并（m 已经在每块里做过 shuffle，4 个 lane 一致）。
#pragma unroll
  for (int o2 = 1; o2 < 4; o2 <<= 1) {
    l_lo += __shfl_xor_sync(0xffffffffu, l_lo, o2);
    l_hi += __shfl_xor_sync(0xffffffffu, l_hi, o2);
  }
  if (pt == 0) tr.stamp(TS_KEYS);
  // 【注】合并两个 key 组：对每个 (m-tile, 维度半)，kg = 1 的 warp 把 (O, m, l) 写进 shared memory，kg = 0 的 warp 读出并合并。
  // 【注】此时不再读 key，所以交换区直接复用 kv 的空间。循环按 half 折半写成通用形式，ATT_KG = 2 时只执行 half = 1 一轮。
  // the key groups of each (m-tile, dim half) combined through shared memory (no key read after this point): groups
  // [half, 2 half) hand their (O, m, l) to groups [0, half)
  float* xch = reinterpret_cast<float*>(kv);
  for (int half = ATT_KG / 2; half >= 1; half /= 2) {
    // 【注】先 barrier：确保所有 warp 都跑完主循环（不再读 kv）后才覆盖它。
    named_sync(BAR_WRK, NWT);
    // 【注】交换槽：按 (mt, dh, kg % half) 和 lane 定位，每个 lane ATT_XW 个 float。
    float* slot = xch + ((size_t)((mt * ATT_DH + dh) * ATT_KG + (kg % half)) * 32 + lane) * ATT_XW;
    // 【注】"上半"组写出：8 个 n-tile 的 O，以及 (m_lo, m_hi, l_lo, l_hi)。
    if (kg >= half && kg < 2 * half) {
#pragma unroll
      for (int i = 0; i < ATT_NT; i++) reinterpret_cast<float4*>(slot)[i] = make_float4(o[i][0], o[i][1], o[i][2], o[i][3]);
      reinterpret_cast<float4*>(slot)[ATT_NT] = make_float4(m_lo, m_hi, l_lo, l_hi);
    }
    named_sync(BAR_WRK, NWT);
    // 【注】"下半"组读出并合并：新最大值 mx，各自缩放 a = 2^((m_self - mx) * sl2)、b = 2^((m_other - mx) * sl2)。
    if (kg < half) {
      const float4 ml = reinterpret_cast<const float4*>(slot)[ATT_NT];
      const float mx_lo = fmaxf(m_lo, ml.x), mx_hi = fmaxf(m_hi, ml.y);
      // 【注】全为 -inf 时以 0 为基准，此时 ex2(-inf) = 0 自然把空的一方权重置 0，不需要额外的条件选择。
      const float mo_lo = mx_lo == -INFINITY ? 0.f : mx_lo, mo_hi = mx_hi == -INFINITY ? 0.f : mx_hi;
      // (0 where m = -inf: ex2.approx.ftz(-inf) = +0, so no select against zero)
      const float a_lo = ex2_approx(m_lo * sl2 - mo_lo * sl2), a_hi = ex2_approx(m_hi * sl2 - mo_hi * sl2);
      const float b_lo = ex2_approx(ml.x * sl2 - mo_lo * sl2), b_hi = ex2_approx(ml.y * sl2 - mo_hi * sl2);
#pragma unroll
      for (int i = 0; i < ATT_NT; i++) {
        const float4 v = reinterpret_cast<const float4*>(slot)[i];
        // 【注】O = O_self * a + O_other * b。
        o[i][0] = fmaf(o[i][0], a_lo, v.x * b_lo), o[i][1] = fmaf(o[i][1], a_lo, v.y * b_lo);
        o[i][2] = fmaf(o[i][2], a_hi, v.z * b_hi), o[i][3] = fmaf(o[i][3], a_hi, v.w * b_hi);
      }
      // 【注】l 同样合并，m 更新为合并后的最大值。
      l_lo = fmaf(l_lo, a_lo, ml.z * b_lo), l_hi = fmaf(l_hi, a_hi, ml.w * b_hi);
      m_lo = mx_lo, m_hi = mx_hi;
    }
  }
  // 【注】写出本 item 的部分结果（只由 kg = 0 的 warp 写）：O 按本 warp 的维度半写，(m, l) 由 dh = 0 的 warp 中每行一个 lane 写。
  // the item's partial (key group 0 of each m-tile and dim half): O over its dims, (m, l) per row
  if (kg == 0) {
    float* po = reinterpret_cast<float*>(g.part_o) + (((size_t)sp * NKVH + h) * ATT_ROWS) * HDIM;
#pragma unroll
    for (int nt = 0; nt < ATT_NT; nt++) {
      // 【注】本线程的列 = 维度：dh*64 + nt*8 + 2(lane%4)，每次写 2 个 fp32。
      const int dim = dh * (HDIM / ATT_DH) + nt * 8 + (lane % 4) * 2;
      __stcg(reinterpret_cast<float2*>(po + (size_t)r_lo * HDIM + dim), make_float2(o[nt][0], o[nt][1]));
      __stcg(reinterpret_cast<float2*>(po + (size_t)r_hi * HDIM + dim), make_float2(o[nt][2], o[nt][3]));
    }
    if (dh == 0 && (lane % 4) == 0) {
      // 【注】m 存成 m * sl2（log2 单位），合并时直接用 2^(m_s - M)。
      float* pm = reinterpret_cast<float*>(g.part_ml) + (((size_t)sp * NKVH + h) * ATT_ROWS) * 2;
      __stcg(reinterpret_cast<float2*>(pm + r_lo * 2), make_float2(m_lo * sl2, l_lo));
      __stcg(reinterpret_cast<float2*>(pm + r_hi * 2), make_float2(m_hi * sl2, l_hi));
    }
  }
  // 【注】所有 worker 线程的 store 都完成（barrier）后，0 号线程对头计数器做 release 加 1，再等到同一头的 n_splits 个 item 都到齐（acquire），然后大家开始合并。
  // 【注】release / acquire 保证：别的 item 写的 part_o / part_ml 在我读之前已对我可见。
  // every item of the head stored (the head's counter, acquired before the merge's loads): this item's rows merged
  named_sync(BAR_WRK, NWT);
  tr.stamp(TS_STORED);
  if (pt == 0) {
    uint32_t* hc = reinterpret_cast<uint32_t*>(g.head_ctr) + h;
    red_release_add(hc, 1);
    wait_counter(hc, (epoch + 1) * g.n_splits);
  }
  named_sync(BAR_WRK, NWT);
  tr.stamp(TS_HEAD);
  attn_merge_rows(g, h, sp, pt);
}

}  // namespace dk
