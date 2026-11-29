// The draft tree of a verify step (sglang's build_selector_tree_sampled): its shape, the best-first top B - 1 nodes
// by path probability under the selector's unperturbed (T = 1) transitions, and its tokens, each node's children the
// first draws without replacement (Gumbel-top-k at the request's temperature, the chain walk's noise) from the row of
// its own sampled token. A node's rank-0 child is the chain walk's pick: a B = NSTEP + 1 tree whose nodes each keep
// one child is the chain. Built by one warp from the selector lattice (dk_select.cuh's scores and noise).
#pragma once
#include <cstdint>
#include "tree.cuh"  // TreeBuf (tree/TREE_IFACE.md section 2)

namespace tree {

constexpr int TB_K = 16;          // candidates per position (the selector's TOPK)
constexpr int TB_MAX_NODES = TREE_MAX;  // nodes of a tree at most (the root included): a half warp's lanes
constexpr int TB_MAX_DEPTH = 7;   // the selector's steps at most (NSTEP)

__device__ __forceinline__ float tb_div_full(float a, float b) {  // (dk_select.cuh's walk: Triton's fp32 '/')
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// the build's scratch (shared memory, per warp)
struct TreeBuildSmem {
  float sp[TB_MAX_NODES][TB_K];    // a node's unperturbed (T = 1) child probabilities, descending
  uint8_t su[TB_MAX_NODES][TB_K];  // their candidates
  uint8_t so[TB_MAX_NODES][TB_K];  // the node's sampled draw order (candidates)
  float qo[TB_MAX_NODES][TB_K];    // q of the draws, in draw order
  uint8_t nidx[TB_MAX_NODES];      // the build's node -> its BFS index
  uint16_t mask[TB_MAX_NODES];     // (by BFS index)
  uint8_t first[TB_MAX_NODES];
};

// lane c < 16 holds element c of a 16-row: its place in the row by (value desc, index asc) (lanes >= 16: any)
__device__ __forceinline__ int tb_rank16(float v, int lane) {
  int r = 0;
#pragma unroll
  for (int j = 0; j < TB_K; j++) {
    const float o = __shfl_sync(0xffffffffu, v, j);
    r += (o > v) || (o == v && j < lane);
  }
  return r;
}
__device__ __forceinline__ float tb_max16(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float tb_sum16(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// One warp (every lane): tb's tree of tb->budget (<= TB_MAX_NODES) nodes, shape tb->shape, from the lattice of ns
// steps (<= TB_MAX_DEPTH): scores [ns][K][K] (step s, predecessor p, candidate c; step 0's rows all the anchor's: row
// 0 used), noise [ns][K] the walk's Gumbel noise of each (step, candidate), cand [ns][K] the candidates' tokens; temp
// 0: greedy (no noise, q at T = 1). The chain shape: node n the rank-0 child of node n - 1 (budget <= ns + 1).
__device__ inline void tree_build(const float* scores, const float* noise, const int64_t* cand, int64_t anchor,
                                  float temp, int ns, TreeBuildSmem& sm, TreeBuf* tb, int lane) {
  const int n_nodes = min(*(volatile const int32_t*)&tb->budget, TB_MAX_NODES);
  const bool is_chain = *(volatile const int32_t*)&tb->shape == TREE_SHAPE_CHAIN;
  TreeNode* nodes = tb->node;
  ChildRow* rows = tb->child;
  const int c = lane & (TB_K - 1);
  const float qt = temp != 0.0f ? temp : 1.0f;
  // a node's row of step s for its actual sampled parent rs: unperturbed scores (shape, unbiased: independent of
  // noise[s]) and Gumbel-noised draws (tokens / q), into slot k
  auto prep = [&](int k, int s, int ru, int rs) {
    (void)ru;
    const float xu = scores[(s * TB_K + rs) * TB_K + c];
    const float mu = tb_max16(xu), eu = expf(xu - mu), pu = eu / tb_sum16(eu);
    const int pos_u = tb_rank16(xu, c);
    const float xs = scores[(s * TB_K + rs) * TB_K + c];
    const float ys = temp != 0.0f ? __fadd_rn(tb_div_full(xs, temp), noise[s * TB_K + c]) : xs;  // (the walk's key)
    const int pos_s = tb_rank16(ys, c);
    const float ms = tb_max16(xs / qt), es = expf(xs / qt - ms), qs = es / tb_sum16(es);
    if (lane < TB_K) {
      sm.sp[k][pos_u] = pu, sm.su[k][pos_u] = (uint8_t)c;
      sm.so[k][pos_s] = (uint8_t)c, sm.qo[k][pos_s] = qs;
    }
  };
  // the build's node k in lane k: depth, the shape's / the sample's candidate at its step, path probability, children
  // so far, parent, rank, the rank path (4 bits a depth: BFS order = (depth, rank path))
  int depth = 0, cs = 0, nch = 0, par = -1, rank = 0;
  float score = 1.0f;
  uint32_t rpath = 0u;
  prep(0, 0, 0, 0);
  __syncwarp();
#pragma unroll 1
  for (int n = 1; n < n_nodes; n++) {
    // the frontier: each node's next child by rank; the best of them is node n (ties: the lower node)
    const bool can = (is_chain ? lane == n - 1 : lane < n) && depth < ns && nch < TB_K;
    const float f = can ? score * sm.sp[lane][min(nch, TB_K - 1)] : -1.0f;
    float best = f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    const int j = __ffs(__ballot_sync(0xffffffffu, can && f == best)) - 1;
    const int r = __shfl_sync(0xffffffffu, nch, j), d = __shfl_sync(0xffffffffu, depth, j) + 1;
    const uint32_t pp = __shfl_sync(0xffffffffu, rpath, j);
    const int nu = sm.su[j][r], nsamp = sm.so[j][r];
    if (lane == j) nch++;
    if (lane == n) depth = d, cs = nsamp, par = j, rank = r, score = best, rpath = (pp << 4) | (uint32_t)r;
    if (d < ns) prep(n, d, nu, nsamp);
    __syncwarp();
  }
  // BFS indices: (depth, rank path) ascending (rank paths of one depth: equal lengths)
  const uint64_t key = ((uint64_t)depth << 32) | (rpath << (4 * (TB_MAX_DEPTH - depth)));
  int bfs = 0;
#pragma unroll
  for (int j = 0; j < TB_MAX_NODES; j++) {
    const uint64_t o = __shfl_sync(0xffffffffu, key, j);
    bfs += j < n_nodes && o < key;
  }
  if (lane < n_nodes) sm.nidx[lane] = (uint8_t)bfs;
  __syncwarp();
  const int pb = par < 0 ? -1 : sm.nidx[par];
  // masks by depth (a parent's first), the first child of each node
  if (lane < n_nodes && rank == 0 && par >= 0) sm.first[pb] = (uint8_t)bfs;
  if (lane < n_nodes && nch == 0) sm.first[bfs] = 0;
#pragma unroll 1
  for (int d = 0; d <= ns; d++) {
    if (lane < n_nodes && depth == d) sm.mask[bfs] = (uint16_t)((d == 0 ? 0u : sm.mask[pb]) | (1u << bfs));
    __syncwarp();
  }
  if (lane < n_nodes) {
    const int64_t tok = depth == 0 ? anchor : cand[(depth - 1) * TB_K + cs];
    nodes[bfs] = TreeNode{(int32_t)tok, (int8_t)pb, (uint8_t)depth, (uint8_t)rank, (uint8_t)nch, sm.first[bfs], 0,
                          sm.mask[bfs]};
  }
  // rows: node k's (build slot k) draws, a lane a candidate
#pragma unroll 1
  for (int k = 0; k < n_nodes; k++) {
    const int dk = __shfl_sync(0xffffffffu, depth, k);
    if (lane < TB_K) {
      const bool has = dk < ns;
      ChildRow& row = rows[sm.nidx[k]];
      row.cand[lane] = has ? (int32_t)cand[dk * TB_K + sm.so[k][lane]] : 0;
      row.q[lane] = has ? sm.qo[k][lane] : 0.0f;
    }
  }
  if (lane == 0) tb->n = n_nodes;
}

}  // namespace tree
