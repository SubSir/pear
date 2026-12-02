// The Gated DeltaNet core of a draft-tree verify step of up to GTT_N = 16 nodes (gdn_t.cuh's T-token core generalized):
// one item = one value head x a row third of its state, as gdn_t.cuh. The nodes come in topological order (parent[t] <
// t, node 0 the root, whose parent is the committed prefix); anc[t] is node t's inclusive ancestor bit mask. A node's
// output is the delta rule's recurrence along its root path: o_t = exp(G_t) h.q^_t + sum_{i anc t} N[t][i] e_i with
// G_t = sum_{j anc t} g_j, e_t = b_t (v_t - exp(G_t) h.k^_t) - sum_{i strict anc t} M[t][i] e_i (forward substitution
// over the ancestors: M, N are zero off the ancestor sets). A chain (anc[t] = 2^(t+1) - 1) runs gdn_t.cuh's arithmetic
// in its order: bit-exact with its T <= 8 core.
// The commit: the next step replays the accepted path (bits of a node mask, ascending = root first) token by token
// into the state rows, gdn_t.cuh's replay with slot s = the path's s-th node (gtt_replay_rows).
#pragma once
// (included by gdn_t.cuh after its helpers)

namespace mk {

constexpr int GTT_N = 16;           // the tree's nodes at most (the verify width)
constexpr int GTT_RS = 2 * GTT_N;   // floats per row of RS: the dots with the keys (0..15), the queries (16..31)
constexpr int GTT_RS_ROWS = GT_MAXR;  // RS's rows: the item's rows (the MMAs' rows 44..47 are not stored)

// GtMisc at N = 16 (the megakernel's GtMisc with GT_MAXT = 16; M and N share one matrix MN: M[t][i] (i < t) at MN[t][i],
// N[t][i] (i <= t) at MN[i][t], one KB less: the staging buffer's budget below)
struct GtMisc16 {
  float red_q[4][GTT_N], red_k[4][GTT_N];  // per-warp sums of squares of this block's raw q, k
  float red_p[4][GTT_N];                   // ... of the replayed tokens' raw keys
  float MN[GTT_N][GTT_N];
  float E[GTT_N], g[GTT_N], beta[GTT_N], rq[GTT_N], rk[GTT_N], G[GTT_N];
  float gp[GTT_N], bp[GTT_N];  // the replayed tokens' log decay, beta
  float bb[GTT_N], aa[GTT_N];  // this block's b, a
  float red[2][8];
  int32_t prm[16];
  float gn[2][GTT_N];
  uint32_t anc[GTT_N];  // node t's inclusive ancestors (bit i: node i)
  uint8_t cidx[GTT_N][4];  // node t's conv taps (3 up .. its parent): 3 + node, or the window's entry 3 + depth
  uint64_t go_act, go_zw, go_ssx;
  float go_eps, go_inv_s;
  uint32_t go_act_stride, go_zrs, go_act_cfg;
  float go_wn[GT_MAXR];
};
// smem (the 40 KB staging buffer): H [44][128] fp32 (gdn_t.cuh), GtMisc16, V [32][128] bf16 (keys at slots 0..15,
// queries at 16..31; gdn_t.cuh's swizzle), VV [16][44] bf16, RS [44][32] fp32 (float4 c of row r at c ^ (r & 7)), and
// the GT_BA_SMEM sums [2][16] at the end. The replay's RP [16][128] bf16 / RPV [16][44] bf16 in RS. GT_GZ_OFF / GT_XN_OFF
// (the first layer's gate copy, the T = 1 normed input) overlap: neither serves a T > 1 step (the gate copy is unused:
// schedule.py packs OP_GDNT with r0 = 0).
constexpr uint32_t GTT_MISC_OFF = GT_MISC_OFF;  // 22528
constexpr uint32_t GTT_MISC_BYTES = 3072;
constexpr uint32_t GTT_V_OFF = GTT_MISC_OFF + GTT_MISC_BYTES;            // 25600
constexpr uint32_t GTT_VV_OFF = GTT_V_OFF + 2 * GTT_N * GT_K * 2;        // 33792
constexpr uint32_t GTT_RS_OFF = GTT_VV_OFF + GTT_N * GT_MAXR * 2;        // 35200
constexpr uint32_t GTT_RS_END = GTT_RS_OFF + GTT_RS_ROWS * GTT_RS * 4;   // 40832
constexpr uint32_t GTT_RP_OFF = GTT_RS_OFF, GTT_RPV_OFF = GTT_RP_OFF + GTT_N * GT_K * 2;
static_assert(sizeof(GtMisc16) <= GTT_MISC_BYTES, "GtMisc16");
static_assert(GTT_RS_END <= GT_BA_OFF,  // (B_NT = 16: 40832)
              "smem: the N = 16 core in the 40 KB staging buffer");
static_assert(GTT_RPV_OFF + GTT_N * GT_MAXR * 2 <= GTT_RS_END, "smem: the replay's inputs in RS");
// RS during the conv (bytes from GTT_RS_OFF; the replay is past, the rows' MMAs not yet): the k channels' window, entry
// e of column c at e * 256 + 2 c, the q channels' at GTT_CW_Q + the same (the query slots' offset in V: one offset per
// thread for both), the v rows' window [3][44], the nodes' tap table (gdn_t.cuh), the v rows' raw inputs [16][44]
constexpr uint32_t GTT_CW_Q = GTT_N * GT_K * 2;  // 4096
constexpr uint32_t GTT_CW_V = 3 * GT_K * 2;      // 768
constexpr uint32_t GTT_CTAB = (GTT_CW_V + 3 * GT_MAXR * 2 + 15) / 16 * 16;  // 1040: 3 uint4 per node
constexpr uint32_t GTT_CRV = GTT_CTAB + GTT_N * 48;                         // 1808
static_assert(GTT_CRV + GTT_N * GT_MAXR * 2 <= GTT_CW_Q && GTT_CW_Q + 3 * GT_K * 2 <= GTT_RS_ROWS * GTT_RS * 4,
              "smem: the conv's staging in RS");

__device__ __forceinline__ int gtt_rs(int r, int c) { return r * GTT_RS + ((((c >> 2) ^ (r & 7)) << 2) | (c & 3)); }

// inclusive ancestor masks from a parent array (parent[t] < t, the root's < 0): thread t < n
__device__ __forceinline__ uint32_t gtt_anc_of(const int8_t* parent, int t) {
  uint32_t m = 1u << t;
  for (int p = parent[t]; p >= 0; p = parent[p]) m |= 1u << p;
  return m;
}

// The coefficients (warps 6-7, wt = pt - GT_COEF_PT0, named barrier bar2), from the raw vectors in V: warp 6 the raw
// key-key products (A: keys 0..15, B: keys 0..7 / 8..15), warp 7 the query-key ones (A: queries 0..15) after the norm
// factors and the gate prefixes along the ancestors; then M, N scaled and masked to the ancestors (gt_coeffs' order)
__device__ __forceinline__ void gtt_coeffs(int T, const uint16_t* V, GtMisc16* ms, float scale, int wt, int bar2) {
  const int lane = wt & 31, gq = lane >> 2, tg = lane & 3;
  if (wt >= 32 && lane < GTT_N) {
    const int t = lane;
    if (t < T) {
      ms->rk[t] = rsqrtf(((ms->red_k[0][t] + ms->red_k[1][t]) + (ms->red_k[2][t] + ms->red_k[3][t])) + GT_L2_EPS);
      ms->rq[t] =
          rsqrtf(((ms->red_q[0][t] + ms->red_q[1][t]) + (ms->red_q[2][t] + ms->red_q[3][t])) + GT_L2_EPS) * scale;
      const uint32_t a = ms->anc[t];
      float acc = 0.f;  // G_t = sum_{j anc t} g_j
#pragma unroll
      for (int j = 0; j < GTT_N; j++)
        if ((a >> j) & 1) acc += ms->g[j];
      ms->G[t] = acc;
      ms->E[t] = exp_tri(acc);
    }
  }
  {
    const int a_base = wt < 32 ? 0 : GTT_N;  // A: keys (warp 6) or queries (warp 7)
    const int nb_n = T > 8 ? 2 : 1;          // B's key tiles
    float d[2][2][4];
#pragma unroll
    for (int nb = 0; nb < 2; nb++)
#pragma unroll
      for (int j = 0; j < 2; j++) d[nb][j][0] = d[nb][j][1] = d[nb][j][2] = d[nb][j][3] = 0.f;
#pragma unroll 4
    for (int ks = 0; ks < GT_K / 8; ks++) {
      const int c0 = 8 * ks + 2 * tg;
      const uint32_t p0 = *reinterpret_cast<const uint32_t*>(V + gt_v(a_base + gq, c0));
      const uint32_t p1 = *reinterpret_cast<const uint32_t*>(V + gt_v(a_base + gq + 8, c0));
      const uint32_t x0 = p0 << 16, x1 = p0 & 0xffff0000u, y0 = p1 << 16, y1 = p1 & 0xffff0000u;
#pragma unroll
      for (int nb = 0; nb < 2; nb++) {
        if (nb < nb_n) {
          const uint32_t kp = *reinterpret_cast<const uint32_t*>(V + gt_v(8 * nb + gq, c0));
          gt_mma(d[nb][ks & 1], x0, y0, x1, y1, kp << 16, kp & 0xffff0000u);
        }
      }
    }
#pragma unroll
    for (int nb = 0; nb < 2; nb++) {
      if (nb < nb_n) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const int t = gq + 8 * h, i = 8 * nb + 2 * tg + j;
            const float x = d[nb][0][2 * h + j] + d[nb][1][2 * h + j];
            if (wt < 32) {
              if (i < t) ms->MN[t][i] = x;  // raw k_t.k_i
            } else if (i <= t) {
              ms->MN[i][t] = x;  // raw q_t.k_i
            }
          }
        }
      }
    }
  }
}
// M, N scaled and masked to the ancestors (gtt_coeffs' raw products, its norm factors and gate prefixes): entry (t, i)
// by prologue thread 16 t + i, every thread past the rows' / coefficients' barrier (on warps 6-7 alone, 4 entries a
// thread, they ended after the rows' MMAs)
__device__ __forceinline__ void gtt_coeffs_scale(int T, GtMisc16* ms, int pt) {
  static_assert(GTT_N * GTT_N == GT_NT, "one entry per prologue thread");
  {
    const int t = pt / GTT_N, i = pt % GTT_N;
    if (t < T && i <= t) {
      if ((ms->anc[t] >> i) & 1) {
        const float f = exp_tri(ms->G[t] - ms->G[i]);
        if (i < t) ms->MN[t][i] = ms->beta[t] * f * (ms->MN[t][i] * ms->rk[t] * ms->rk[i]);
        ms->MN[i][t] = f * (ms->MN[i][t] * ms->rk[i] * ms->rq[t]);
      } else {
        ms->MN[t][i] = 0.f;  // (i < t: not an ancestor)
        ms->MN[i][t] = 0.f;
      }
    }
  }
}

// Warps 0-5: the rows' dot products with the keys and queries (warp w: rows 16 (w / 2).., key slots 8 (w % 2).. and
// the same queries; the state's fp32 as two tf32 parts: gdn_t.cuh's rows MMAs) into RS. Warps of slots >= T: none.
__device__ __forceinline__ void gtt_rows_mma(int T, const float* H, const uint16_t* V, float* RS, int wp, int lane) {
  const int gq = lane >> 2, tg = lane & 3, mt = wp >> 1, half = wp & 1;
  if (8 * half >= T) return;  // (warp-uniform)
  const int r0 = 16 * mt + gq, r1 = r0 + 8, nk = 8 * half + gq, nq = GTT_N + nk;
  float dk[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}, dq[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 4
  for (int ks = 0; ks < GT_K / 8; ks++) {
    const int c0 = 8 * ks + 2 * tg;
    const float2 h0 = *reinterpret_cast<const float2*>(H + gt_h(r0, c0));
    const float2 h1 = *reinterpret_cast<const float2*>(H + gt_h(r1, c0));
    const uint32_t kp = *reinterpret_cast<const uint32_t*>(V + gt_v(nk, c0));
    const uint32_t qp = *reinterpret_cast<const uint32_t*>(V + gt_v(nq, c0));
    uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
    gt_split(h0.x, a0, l0), gt_split(h1.x, a1, l1), gt_split(h0.y, a2, l2), gt_split(h1.y, a3, l3);
    gt_mma(dk[ks & 1], a0, a1, a2, a3, kp << 16, kp & 0xffff0000u);
    gt_mma(dk[ks & 1], l0, l1, l2, l3, kp << 16, kp & 0xffff0000u);
    gt_mma(dq[ks & 1], a0, a1, a2, a3, qp << 16, qp & 0xffff0000u);
    gt_mma(dq[ks & 1], l0, l1, l2, l3, qp << 16, qp & 0xffff0000u);
  }
  const int ck = 8 * half + 2 * tg, cq = GTT_N + ck;
  if (r0 < GTT_RS_ROWS) {
    float k0 = dk[0][0], k1 = dk[0][1], q0 = dq[0][0], q1 = dq[0][1];
    add2(k0, k1, dk[1][0], dk[1][1]);
    add2(q0, q1, dq[1][0], dq[1][1]);
    *reinterpret_cast<float2*>(RS + gtt_rs(r0, ck)) = make_float2(k0, k1);
    *reinterpret_cast<float2*>(RS + gtt_rs(r0, cq)) = make_float2(q0, q1);
  }
  if (r1 < GTT_RS_ROWS) {
    float k0 = dk[0][2], k1 = dk[0][3], q0 = dq[0][2], q1 = dq[0][3];
    add2(k0, k1, dk[1][2], dk[1][3]);
    add2(q0, q1, dq[1][2], dq[1][3]);
    *reinterpret_cast<float2*>(RS + gtt_rs(r1, ck)) = make_float2(k0, k1);
    *reinterpret_cast<float2*>(RS + gtt_rs(r1, cq)) = make_float2(q0, q1);
  }
}

// Per row (thread row < 64 of warps 0-1; rows >= R on row 0's values, the caller stores none): the corrections e by
// forward substitution (M zero off the ancestors: the masked FMAs add exact zeros), the outputs o (gdn_t.cuh's order)
__device__ __forceinline__ void gtt_solve_e(int T, int rowc, const uint16_t* VV, const float* RS, const GtMisc16* ms,
                                            float (&e)[GTT_N]) {
  const float* rs = RS + rowc * GTT_RS;
  const int sw = rowc & 7;
#pragma unroll
  for (int t = 0; t < GTT_N; t++) {
    e[t] = 0.f;
    if (t < T) {
      const float hk = rs[(((t >> 2) ^ sw) << 2) | (t & 3)];
      float x = ms->beta[t] * (gt_bfu(VV[t * GT_MAXR + rowc]) - ms->E[t] * (hk * ms->rk[t]));
      float m[GTT_N];
#pragma unroll
      for (int k = 0; k < GTT_N / 4; k++) {
        if (k * 4 < t) {
          const float4 v = reinterpret_cast<const float4*>(ms->MN[t])[k];
          m[4 * k] = v.x, m[4 * k + 1] = v.y, m[4 * k + 2] = v.z, m[4 * k + 3] = v.w;
        }
      }
#pragma unroll
      for (int i = 0; i < t; i++) x = fmaf(-m[i], e[i], x);
      e[t] = x;
    }
  }
}
__device__ __forceinline__ void gtt_solve(int T, int rowc, const uint16_t* VV, const float* RS, const GtMisc16* ms,
                                          float (&e)[GTT_N], float (&o_)[GTT_N]) {
  gtt_solve_e(T, rowc, VV, RS, ms, e);
  const float* rs = RS + rowc * GTT_RS;
  const int sw = rowc & 7;
#pragma unroll
  for (int t = 0; t < GTT_N; t++) {
    o_[t] = 0.f;
    if (t < T) {
      const int c = GTT_N + t;
      const float hq = rs[(((c >> 2) ^ sw) << 2) | (c & 3)];
      float o = ms->E[t] * (hq * ms->rq[t]);
#pragma unroll
      for (int i = 0; i <= t; i++) o = fmaf(ms->MN[i][t], e[i], o);
      o_[t] = o;
    }
  }
}

// The replay of c committed tokens (the accepted path's nodes, compacted: slot s = its s-th node) into a row's state
// h[8] (float4 qd + 4 m of the row), gdn_t.cuh's replay loop: warps 0-5, 4 threads a row (every lane: shuffles); RP
// the raw keys (V's swizzle), RPV the raw values [s][44], gp / bp / red_p the tokens' log decay, beta, key sums
__device__ __forceinline__ void gtt_replay_rows(float4 (&h)[8], int c, int row, int qd, bool has_row, const uint16_t* RP,
                                                const uint16_t* RPV, const GtMisc16* ms) {
#pragma unroll 1
  for (int s = 0; s < c; s++) {
    const float r = rsqrtf(((ms->red_p[0][s] + ms->red_p[1][s]) + (ms->red_p[2][s] + ms->red_p[3][s])) + GT_L2_EPS);
    const float d = exp_tri(ms->gp[s]);
    const uint16_t* ks = RP + s * GT_K;
    const int sw = (s & 7) << 3;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int m = 0; m < 8; m++) {
      const uint2 kb = *reinterpret_cast<const uint2*>(ks + ((4 * (qd + 4 * m)) ^ sw));
      h[m].x *= d, h[m].y *= d, h[m].z *= d, h[m].w *= d;
      float& acc = (m & 1) ? a1 : a0;
      acc = fmaf(h[m].x, bf16lo(kb.x), acc);
      acc = fmaf(h[m].y, bf16hi(kb.x), acc);
      acc = fmaf(h[m].z, bf16lo(kb.y), acc);
      acc = fmaf(h[m].w, bf16hi(kb.y), acc);
    }
    float hk = a0 + a1;
    hk += __shfl_xor_sync(0xffffffffu, hk, 1);
    hk += __shfl_xor_sync(0xffffffffu, hk, 2);
    const float e = ms->bp[s] * ((has_row ? gt_bfu(RPV[s * GT_MAXR + row]) : 0.f) - hk * r) * r;
#pragma unroll
    for (int m = 0; m < 8; m++) {
      const uint2 kb = gt_lds2(ks + ((4 * (qd + 4 * m)) ^ sw));
      h[m].x = fmaf(e, bf16lo(kb.x), h[m].x);
      h[m].y = fmaf(e, bf16hi(kb.x), h[m].y);
      h[m].z = fmaf(e, bf16lo(kb.y), h[m].z);
      h[m].w = fmaf(e, bf16hi(kb.y), h[m].w);
    }
  }
}

}  // namespace mk
