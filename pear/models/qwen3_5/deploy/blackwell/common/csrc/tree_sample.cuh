// The spec sampler's phases for a draft tree (tree_build.cuh) of B nodes, the verify's B logits rows (row i: node i's
// next token). T > 0 (temperature 1, top_p): sglang's dflash_tree_rrs, recursive rejection sampling without
// replacement over each node's drawn children in draw order (the residual moves only on the node's 16 candidates),
// the bonus drawn from the last residual. T = 0: greedy tree verify (the target's argmax per node, go on iff a child
// holds it). Outputs: the chain sampler's (sampled[0 .. na]: the accepted nodes' tokens, then the bonus; num_sampled =
// na + 1; num_rejected = TREE_FRAME - na - 1) and the accepted nodes (path[0 .. na], path[0] = the root; -1 past).
//
// T > 0, phases as the chain's, the same instruction counts but A's items: A, item (row, chunk) over the B rows
// (ss_phase_a without draft rows: a.draft null), the row's last chunk also p at its node's candidates (pc); B, a slice
// per SM, every CTA first walks the tree (warp 0, from pc / q / the coins: no barrier of its own), then its slice of
// the bonus' Gumbel-max over the residual; C, the bonus. A at B = 16 holds 16 * ceil(V / LP_CHUNK_ELEMS) items at
// least: two items per SM on 148 SMs (chunks = 2 * nsm / B).
// Noise: the accept test of node u's rank-k child takes tl_rand32(seed, pos(u) | k << 32) (rank 0: the chain's coin of
// the row), the bonus the chain's Gumbel key of its row (pos(u) = pos(root) + depth(u)): a chain-shaped tree draws the
// chain sampler's tokens but for rounding at the tests' boundaries.
#pragma once
#include "spec_sample.cuh"
#include "tree_build.cuh"

namespace mk {

using tree::TB_K;
using tree::TB_MAX_DEPTH;
using tree::TB_MAX_NODES;

struct TreeArgs {
  const TreeBuf* tb;         // the draft's tree (B = a.T nodes, BFS order) and its child rows (draw order)
  float* pc;                 // [B][TB_K] (scratch, A): the target's p (its nucleus) at each node's candidates
  int32_t* path;             // [B] out: the accepted nodes, the root first (-1 past)
  unsigned long long* gmax;  // [B] (scratch, T = 0): the rows' argmax keys (lp_key), 0 between steps
};

// the walk's shared memory (over SsSmem::x: B's phase is done with the chunk)
struct TreeSmem {
  TreeNode nodes[TB_MAX_NODES];
  float pc[TB_MAX_NODES][TB_K];
  float q[TB_MAX_NODES][TB_K];
  int32_t cand[TB_MAX_NODES][TB_K];
  float coin[TB_MAX_DEPTH + 1][TB_K];  // the accept test's uniform of rank k at depth d
  float R[TB_K];                       // the last node's residual at its candidates
  float nm;                            // and its scale of every other token's p
  int u, na, has_cand;
  int32_t path[TB_MAX_NODES];
};
template <int NTH>
__device__ __forceinline__ TreeSmem& tree_smem(SsSmem<NTH>& sh) {
  static_assert(sizeof(TreeSmem) <= sizeof(SsSmem<NTH>::x), "the walk's scratch in the chunk's");
  return *reinterpret_cast<TreeSmem*>(sh.x);
}
__device__ __forceinline__ float tree_sum16(float v) {  // (lanes >= 16: zeros)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
  return v;
}
// the root's position (node u's: + its depth)
__device__ __forceinline__ int64_t tree_pos0(const SsArgs& a) { return a.positions[a.logits_indices[0]]; }

// A: ss_phase_a's item (a.draft null: the rows' nucleus, no test); the row's last chunk then p at its node's candidates
template <int NTH>
__device__ void tree_phase_a(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, const TreeArgs& ta, int item,
                             bool is_dry_run) {
  ss_phase_a(g, sh, a, item, is_dry_run);
  const int r = item / a.chunks;
  if (is_dry_run || r >= a.T) return;
  g.sync();  // (sh.is_last_chunk; rows[r] by thread 0; every thread past the chunk's wait on sh.bar)
  // (the SM's next item initializes sh.bar again: B = 16 runs two items an SM)
  if (g.tid == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(smem_u32(&sh.bar)) : "memory");
  if (!sh.is_last_chunk || g.tid >= TB_K) return;
  const SsRow o = ss_load_row(&a.rows[r]);
  const int32_t t = __ldcg(&ta.tb->child[r].cand[g.tid]);
  const float x = ss_target(a, r, t);
  const uint64_t k = ((uint64_t)ss_order(__float_as_uint(x) >> 16) << 32) | (uint32_t)t;
  const bool is_kept = k >= (((uint64_t)o.key << 32) | o.idx);
  ta.pc[r * TB_K + g.tid] = is_kept ? exp_tri(x - o.tlse) : 0.f;
}

// The walk (every thread loads, warp 0 walks; the result in sh's TreeSmem, every thread after the barrier)
template <int NTH>
__device__ void tree_walk(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, const TreeArgs& ta) {
  static_assert(NTH >= TB_MAX_NODES * TB_K, "a thread per (node, candidate)");
  TreeSmem& ts = tree_smem(sh);
  const int tid = g.tid, B = a.T;
  if (tid < B * TB_K) {
    const int n = tid / TB_K, i = tid % TB_K;
    ts.pc[n][i] = __ldcg(&ta.pc[tid]);
    ts.q[n][i] = __ldcg(&ta.tb->child[n].q[i]);
    ts.cand[n][i] = __ldcg(&ta.tb->child[n].cand[i]);
  }
  if (tid < B) ts.nodes[tid] = ta.tb->node[tid];
  if (tid < (TB_MAX_DEPTH + 1) * TB_K) {
    const uint64_t pos = (uint64_t)(tree_pos0(a) + tid / TB_K);
    ts.coin[tid / TB_K][tid % TB_K] = tl_rand32((uint64_t)*a.seed, pos | ((uint64_t)(tid % TB_K) << 32));
  }
  g.sync();
  if (tid < 32) {
    const int lane = tid, i = lane & (TB_K - 1);
    const bool lo = lane < TB_K;
    int u = 0, na = 0;
    float R = 0.f, nm = 1.f;
    bool has_cand = false;
    if (lane == 0) ts.path[0] = 0;
#pragma unroll 1
    for (;;) {
      const TreeNode nd = ts.nodes[u];
      R = lo ? ts.pc[u][i] : 0.f, nm = 1.f, has_cand = nd.nchild != 0;
      if (!has_cand) break;  // (the residual: p)
      const float mnc = fmaxf(1.f - tree_sum16(R), 0.f), qv = lo ? ts.q[u][i] : 0.f;
      float qused = 0.f;
      int acc = -1;
#pragma unroll 1
      for (int k = 0; k < nd.nchild; k++) {
        const float s = fmaxf(tree_sum16(R) + nm * mnc, 1e-20f);
        const float qi = lo && i >= k ? qv / fmaxf(1.f - qused, 1e-20f) : 0.f;  // (the draws left)
        const float xq = __shfl_sync(FULL_MASK, qi, k), xp = __shfl_sync(FULL_MASK, R, k) / s;
        if (xq > 0.f && ts.coin[nd.depth][k] * xq < xp) {
          acc = nd.first_child + k;
          break;
        }
        R = fmaxf(R / s - qi, 0.f), nm = nm / s, qused += __shfl_sync(FULL_MASK, qv, k);
      }
      if (acc < 0) break;
      na++, u = acc;
      if (lane == 0) ts.path[na] = acc;
    }
    if (lo) ts.R[i] = R;
    if (lane == 0) ts.nm = nm, ts.u = u, ts.na = na, ts.has_cand = has_cand;
  }
  g.sync();
}

// B: the walk, then slice sl of G: the residual at the walk's last node u (its candidates: R; every other token of
// its nucleus: p * nm), log + the Gumbel noise of the chain's key at u's position, the slice's argmax into amax[sl];
// slice 0 also the step's outputs but the bonus
template <int NTH>
__device__ void tree_phase_b(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, const TreeArgs& ta, int sl, int G,
                             bool is_dry_run) {
  constexpr int SL = SS_SLICE_ELEMS / NTH;
  tree_walk(g, sh, a, ta);
  const TreeSmem& ts = tree_smem(sh);
  const int u = ts.u, na = ts.na, B = a.T;
  const SsRow o = ss_load_row(&a.rows[u]);
  const uint64_t key =
      (uint64_t)philox_randint((uint64_t)*a.seed, (uint64_t)(tree_pos0(a) + ts.nodes[u].depth)) | SS_NOISE_KEY_HI;
  const uint64_t thr = ((uint64_t)o.key << 32) | o.idx;
  // (a leaf's residual is p: its logits as the chain's direct draw)
  const float shift = ts.has_cand ? log_tri(ts.nm) - o.tlse : 0.f;
  const int e0 = (int)((int64_t)a.V * sl / G), e1 = (int)((int64_t)a.V * (sl + 1) / G);
  float x[SL];  // (loaded at once, then a rolled loop, as the chain's)
#pragma unroll
  for (int j = 0; j < SL; j++) x[j] = ss_target(a, u, min(e0 + g.tid + j * NTH, e1 - 1));
  unsigned long long best_key = 0ull;
#pragma unroll 1
  for (int j = 0; j < (is_dry_run ? 1 : SL); j++) {
    const int t = e0 + g.tid + j * NTH;
    const float xt = x[0];
#pragma unroll
    for (int q = 0; q + 1 < SL; q++) x[q] = x[q + 1];
    const uint32_t kept_mask = ss_ge64(((uint64_t)ss_order(__float_as_uint(xt) >> 16) << 32) | (uint32_t)t, thr);
    float rl = lp_pick(kept_mask, xt + shift, -INFINITY);
    if (ts.has_cand)
#pragma unroll
      for (int c = 0; c < TB_K; c++)
        if (ts.cand[u][c] == t) rl = ts.R[c] > 0.f ? log_tri(ts.R[c]) : -INFINITY;
    const unsigned long long k = lp_key(fmaxf(rl + ss_gumbel(key, t), -INFINITY), (uint32_t)t) & lp_wide(lp_lt(t, e1));
    best_key = k > best_key ? k : best_key;
  }
  best_key = ss_cta_max(g, sh, best_key);
  if (is_dry_run) return;
  if (g.tid == 0) a.amax[sl] = best_key;
  if (sl == 0 && g.tid < B) {  // (sampled: the frame's rows; na < TREE_FRAME: depth <= 7)
    if (g.tid != na && g.tid < TREE_FRAME)
      a.sampled[g.tid] = g.tid < na ? (int64_t)ts.nodes[ts.path[g.tid + 1]].token : 0;
    ta.path[g.tid] = g.tid <= na ? ts.path[g.tid] : -1;
  }
  if (sl == 0 && g.tid == 0) a.num_sampled[0] = na + 1, a.num_rejected[0] = TREE_FRAME - (na + 1);
}

// C (one group): the bonus, the largest of the slices' keys, into row na
template <int NTH>
__device__ void tree_phase_c(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int G, bool is_dry_run) {
  const int na = __ldcg(a.num_sampled) - 1;
  unsigned long long best_key = 0ull;
#pragma unroll 1
  for (int b = g.tid; b < G; b += NTH) {
    const unsigned long long k = __ldcg(&a.amax[b]);
    best_key = k > best_key ? k : best_key;
  }
  best_key = ss_cta_max(g, sh, best_key);
  if (g.tid == 0 && !is_dry_run) a.sampled[na] = (int64_t)lp_index(best_key);
}

// T = 0, GA: item i of n_items (B rows of n_items / B chunks): the chunk's argmax key (lp_key: the first index of the
// max, torch.argmax's) into gmax[row]
template <int NTH>
__device__ void tree_phase_ga(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, const TreeArgs& ta, int item,
                              int n_items) {
  const int cpr = n_items / a.T, row = item / cpr, chunk = item % cpr;
  if (row >= a.T) return;
  const int nvec = (a.V + SS_VEC - 1) / SS_VEC;
  const int v0 = (int)((int64_t)nvec * chunk / cpr), v1 = (int)((int64_t)nvec * (chunk + 1) / cpr);
  const uint4* x = reinterpret_cast<const uint4*>(a.logits + (int64_t)row * a.stride);
  unsigned long long best = 0ull;
#pragma unroll 1
  for (int f = v0 + g.tid; f < v1; f += SS_BATCH * NTH) {
    uint4 q[SS_BATCH];
#pragma unroll
    for (int k = 0; k < SS_BATCH; k++) q[k] = __ldcg(x + min(f + k * NTH, v1 - 1));
#pragma unroll
    for (int k = 0; k < SS_BATCH; k++)
#pragma unroll
      for (int e = 0; e < SS_VEC; e++) {
        const int t = (f + k * NTH) * SS_VEC + e;
        const unsigned long long kk = lp_key(lp_elem<__nv_bfloat16>(q[k], e), (uint32_t)t);
        if (f + k * NTH < v1 && t < a.V && kk > best) best = kk;
      }
  }
  best = ss_cta_max(g, sh, best);
  if (g.tid == 0) atomicMax(&ta.gmax[row], best);
}

// T = 0, GW (one group, after GA): the walk on the rows' argmax (warp 0), the outputs, gmax back to 0
template <int NTH>
__device__ void tree_phase_gw(const LpGrp<NTH>& g, const SsArgs& a, const TreeArgs& ta) {
  if (g.tid >= 32) return;
  const int lane = g.tid, B = a.T;
  TreeNode nd{};
  int32_t am = 0;
  if (lane < B) {
    nd = ta.tb->node[lane];
    am = (int32_t)lp_index(__ldcg(&ta.gmax[lane]));
    ta.gmax[lane] = 0ull;
  }
  int u = 0, na = 0, path_lane = lane == 0 ? 0 : -1;
#pragma unroll 1
  for (;;) {
    const int32_t tgt = __shfl_sync(FULL_MASK, am, u);
    const uint32_t hit = __ballot_sync(FULL_MASK, lane < B && lane > 0 && nd.parent == u && nd.token == tgt);
    if (!hit) break;
    u = __ffs(hit) - 1, na++;
    if (lane == na) path_lane = u;
  }
  const int32_t tok_on_path = __shfl_sync(FULL_MASK, nd.token, max(__shfl_sync(FULL_MASK, path_lane, min(lane + 1, 31)), 0));
  const int32_t bonus = __shfl_sync(FULL_MASK, am, u);
  if (lane < TREE_FRAME) a.sampled[lane] = lane < na ? (int64_t)tok_on_path : lane == na ? (int64_t)bonus : 0;
  if (lane < B) {
    ta.path[lane] = path_lane;
  }
  if (lane == 0) a.num_sampled[0] = na + 1, a.num_rejected[0] = TREE_FRAME - (na + 1);
}

}  // namespace mk
