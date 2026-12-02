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
constexpr int TB_MAX_DEPTH = TREE_FRAME - 1;  // the selector's steps at most (NSTEP: 7 for b8, 15 for b16)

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
  uint64_t rpath = 0ull;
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
    const uint64_t pp = __shfl_sync(0xffffffffu, rpath, j);
    const int nu = sm.su[j][r], nsamp = sm.so[j][r];
    if (lane == j) nch++;
    if (lane == n) depth = d, cs = nsamp, par = j, rank = r, score = best, rpath = (pp << 4) | (uint64_t)r;
    if (d < ns) prep(n, d, nu, nsamp);
    __syncwarp();
  }
  // BFS indices: (depth, rank path) ascending (rank paths of one depth: equal lengths; 4-bit depth + 60-bit rpath)
  const uint64_t key = ((uint64_t)depth << 60) | (rpath << (4 * (TB_MAX_DEPTH - depth)));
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


// Parallel precomputation scratch for tree_build_mt (fits inside 2 * SEL_ROWS * SEL_ROW = 118 KB of ring):
// All 1 + (ns-1)*16 (<= 97) rows precomputed in parallel by 16 half-warps (256 threads), plus skips duplicate expf/div
// when temp == 0 or temp == 1.0f, plus parallel ChildRow writes across all 16 half-warps (100% bit-exact).
#ifdef MK_DRAFT_B16
// For b16 (ns=15), precomputing all 1+14*16=225 rows wastes 15x SFU/SMEM work when a 16-node tree visits <= 15 rows.
// Compute only the <= 15 actually expanded nodes lazily in warp 0 (with same_q deduplication), then write ChildRows
// in parallel across all 16 half-warps (100% bit-exact).
struct TreeBuildMtSmem {
  float sp[TB_MAX_NODES][TB_K];
  float qo[TB_MAX_NODES][TB_K];
  uint8_t so[TB_MAX_NODES][TB_K];
  uint8_t nidx[TB_MAX_NODES];
  uint16_t mask[TB_MAX_NODES];
  uint8_t first[TB_MAX_NODES];
  uint8_t depth_of[TB_MAX_NODES];
};
#else
constexpr int TB_MAX_ROWS = TB_MAX_DEPTH * TB_K;  // 112
struct TreeBuildMtSmem {
  float sp[TB_MAX_ROWS][TB_K];    // 7168 B
  float qo[TB_MAX_ROWS][TB_K];    // 7168 B
  uint8_t so[TB_MAX_ROWS][TB_K];  // 1792 B
  uint8_t nidx[TB_MAX_NODES];
  uint16_t mask[TB_MAX_NODES];
  uint8_t first[TB_MAX_NODES];
  uint8_t depth_of[TB_MAX_NODES]; // build node k -> depth (kept separate from first[] to avoid warp WAR reuse)
  uint8_t row_of[TB_MAX_NODES];   // build node k -> precomputed row index (s * TB_K + rs)
};
#endif

__device__ __forceinline__ int tb_rank16_hw(float v, int lane_in_hw) {
  int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
  for (int j = 0; j < TB_K; j += 4) {
    const float o0 = __shfl_sync(0xffffffffu, v, j + 0, TB_K);
    const float o1 = __shfl_sync(0xffffffffu, v, j + 1, TB_K);
    const float o2 = __shfl_sync(0xffffffffu, v, j + 2, TB_K);
    const float o3 = __shfl_sync(0xffffffffu, v, j + 3, TB_K);
    r0 += (o0 > v) || (o0 == v && (j + 0) < lane_in_hw);
    r1 += (o1 > v) || (o1 == v && (j + 1) < lane_in_hw);
    r2 += (o2 > v) || (o2 == v && (j + 2) < lane_in_hw);
    r3 += (o3 > v) || (o3 == v && (j + 3) < lane_in_hw);
  }
  return (r0 + r1) + (r2 + r3);
}
__device__ __forceinline__ float tb_max16_hw(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, TB_K));
  return v;
}
__device__ __forceinline__ float tb_sum16_hw(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TB_K);
  return v;
}

__device__ inline void tree_build_mt(const float* scores, const float* noise, const int64_t* cand, int64_t anchor,
                                     float temp, int ns, TreeBuildMtSmem& sm, TreeBuf* tb, int pt, int nwt, int bar,
                                     bool is_dry_run = false) {
  const int n_nodes = is_dry_run ? 2 : min(*(volatile const int32_t*)&tb->budget, TB_MAX_NODES);
  const bool is_chain = is_dry_run ? false : (*(volatile const int32_t*)&tb->shape == TREE_SHAPE_CHAIN);
  const float qt = temp != 0.0f ? temp : 1.0f;
  const bool same_q = (qt == 1.0f);  // true for BOTH T=1.0 and T=0.0 (greedy): identical softmax!
  const int hw = pt >> 4;
  const int c = pt & (TB_K - 1);
#ifdef MK_DRAFT_B16
  if (pt < 32) {
    const int lane = pt;
    auto prep_node = [&](int slot, int s, int rs) {
      const int row_id = s * TB_K + rs;
      const float xu = scores[row_id * TB_K + c];
      const float mu = tb_max16_hw(xu);
      const float eu = expf(xu - mu);
      const float pu = eu / tb_sum16_hw(eu);
      const int pos_u = tb_rank16_hw(xu, c);
      const float ys = temp != 0.0f ? __fadd_rn((temp == 1.0f ? xu : tb_div_full(xu, temp)), noise[s * TB_K + c]) : xu;
      const int pos_s = temp != 0.0f ? tb_rank16_hw(ys, c) : pos_u;
      float qs = pu;
      if (!same_q) {
        const float xq = xu / qt;
        const float ms = tb_max16_hw(xq);
        const float es = expf(xq - ms);
        qs = es / tb_sum16_hw(es);
      }
      if (lane < TB_K && !is_dry_run) {
        sm.sp[slot][pos_u] = pu;
        sm.so[slot][pos_s] = (uint8_t)c;
        sm.qo[slot][pos_s] = qs;
      }
    };
    TreeNode* nodes = tb->node;
    int depth = 0, cs = 0, nch = 0, par = -1, rank = 0;
    float score = 1.0f;
    uint64_t rpath = 0ull;
    if (ns > 0) prep_node(0, 0, 0);
    __syncwarp();
#pragma unroll 1
    for (int n = 1; n < n_nodes; n++) {
      const bool can = (is_chain ? lane == n - 1 : lane < n) && depth < ns && nch < TB_K;
      const float f = can ? score * (is_dry_run ? 0.5f : sm.sp[lane][min(nch, TB_K - 1)]) : -1.0f;
      float best = f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o, 16));
      const int j = __ffs(__ballot_sync(0xffffffffu, can && f == best) & 0xffffu) - 1;
      const int r = __shfl_sync(0xffffffffu, nch, j), d = __shfl_sync(0xffffffffu, depth, j) + 1;
      const uint64_t pp = __shfl_sync(0xffffffffu, rpath, j);
      const int nsamp = is_dry_run ? 0 : sm.so[j][r];
      if (lane == j) nch++;
      if (lane == n) {
        depth = d, cs = nsamp, par = j, rank = r, score = best, rpath = (pp << 4) | (uint64_t)r;
      }
      if (d < ns) prep_node(n, d, nsamp);
      __syncwarp();
    }
    const uint64_t key = ((uint64_t)depth << 60) | (rpath << (4 * (TB_MAX_DEPTH - depth)));
    int bfs = 0;
#pragma unroll
    for (int j = 0; j < TB_MAX_NODES; j++) {
      const uint64_t o = __shfl_sync(0xffffffffu, key, j, 16);
      bfs += j < n_nodes && o < key;
    }
    if (lane < n_nodes && !is_dry_run) sm.nidx[lane] = (uint8_t)bfs;
    __syncwarp();
    const int pb = (par < 0 || is_dry_run) ? -1 : sm.nidx[par];
    if (lane < n_nodes && rank == 0 && par >= 0 && !is_dry_run) sm.first[pb] = (uint8_t)bfs;
    if (lane < n_nodes && nch == 0 && !is_dry_run) sm.first[bfs] = 0;
#pragma unroll 1
    for (int d = 0; d <= ns; d++) {
      if (lane < n_nodes && depth == d && !is_dry_run) sm.mask[bfs] = (uint16_t)((d == 0 ? 0u : sm.mask[pb]) | (1u << bfs));
      __syncwarp();
    }
    if (lane < n_nodes && !is_dry_run) {
      const int64_t tok = depth == 0 ? anchor : cand[(depth - 1) * TB_K + cs];
      nodes[bfs] = TreeNode{(int32_t)tok, (int8_t)pb, (uint8_t)depth, (uint8_t)rank, (uint8_t)nch, sm.first[bfs], 0,
                            sm.mask[bfs]};
      sm.depth_of[lane] = (uint8_t)depth;
    }
    if (lane == 0 && !is_dry_run) tb->n = n_nodes;
  }
  if (!is_dry_run) asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(nwt) : "memory");
  if (!is_dry_run && hw < n_nodes) {
    const int dk = sm.depth_of[hw];
    const bool has = dk < ns;
    ChildRow& row = tb->child[sm.nidx[hw]];
    row.cand[c] = has ? (int32_t)cand[dk * TB_K + sm.so[hw][c]] : 0;
    row.q[c] = has ? sm.qo[hw][c] : 0.0f;
  }
#else
  const int nhw = nwt >> 4;
  // Step 0 only uses row 0; steps 1..ns-1 can use any rs in 0..15 -> total 1 + (ns-1)*16 = 97 rows
  const int total_rows = is_dry_run ? nhw : (1 + max(ns - 1, 0) * TB_K);
  const int loop_rows = (total_rows + 1) & ~1;
  for (int idx = hw; idx < loop_rows; idx += nhw) {
    const bool valid = idx < total_rows;
    const int vidx = valid ? idx : 0;
    const int s = vidx == 0 ? 0 : 1 + (vidx - 1) / TB_K;
    const int rs = vidx == 0 ? 0 : (vidx - 1) % TB_K;
    const int row_id = s * TB_K + rs;
    const float xu = scores[row_id * TB_K + c];
    const float mu = tb_max16_hw(xu);
    const float eu = expf(xu - mu);
    const float pu = eu / tb_sum16_hw(eu);
    const int pos_u = tb_rank16_hw(xu, c);
    const float ys = temp != 0.0f ? __fadd_rn((temp == 1.0f ? xu : tb_div_full(xu, temp)), noise[s * TB_K + c]) : xu;
    const int pos_s = temp != 0.0f ? tb_rank16_hw(ys, c) : pos_u;
    float qs = pu;
    if (!same_q) {
      const float xq = xu / qt;
      const float ms = tb_max16_hw(xq);
      const float es = expf(xq - ms);
      qs = es / tb_sum16_hw(es);
    }
    if (!is_dry_run && valid) {
      sm.sp[row_id][pos_u] = pu;
      sm.so[row_id][pos_s] = (uint8_t)c;
      sm.qo[row_id][pos_s] = qs;
    }
  }
  if (!is_dry_run) asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(nwt) : "memory");
  if (pt < 32) {
    const int lane = pt;
    TreeNode* nodes = tb->node;
    int depth = 0, cs = 0, nch = 0, par = -1, rank = 0, row_id = 0;
    float score = 1.0f;
    uint64_t rpath = 0ull;
    if (lane == 0 && !is_dry_run) sm.row_of[0] = 0;
#pragma unroll 1
    for (int n = 1; n < n_nodes; n++) {
      const bool can = (is_chain ? lane == n - 1 : lane < n) && depth < ns && nch < TB_K;
      const float f = can ? score * (is_dry_run ? 0.5f : sm.sp[row_id][min(nch, TB_K - 1)]) : -1.0f;
      float best = f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o, 16));
      const int j = __ffs(__ballot_sync(0xffffffffu, can && f == best) & 0xffffu) - 1;
      const int r = __shfl_sync(0xffffffffu, nch, j, 16), d = __shfl_sync(0xffffffffu, depth, j, 16) + 1;
      const int j_row = __shfl_sync(0xffffffffu, row_id, j, 16);
      const uint64_t pp = __shfl_sync(0xffffffffu, rpath, j, 16);
      const int nsamp = is_dry_run ? 0 : sm.so[j_row][r];
      const int new_row = d < ns ? d * TB_K + nsamp : 0;
      if (lane == j) nch++;
      if (lane == n) {
        depth = d, cs = nsamp, par = j, rank = r, score = best, rpath = (pp << 4) | (uint64_t)r;
        row_id = new_row;
        if (!is_dry_run) sm.row_of[n] = (uint8_t)new_row;
      }
      __syncwarp();
    }
    const uint64_t key = ((uint64_t)depth << 60) | (rpath << (4 * (TB_MAX_DEPTH - depth)));
    int bfs = 0;
#pragma unroll
    for (int j = 0; j < TB_MAX_NODES; j++) {
      const uint64_t o = __shfl_sync(0xffffffffu, key, j, 16);
      bfs += j < n_nodes && o < key;
    }
    if (lane < n_nodes && !is_dry_run) sm.nidx[lane] = (uint8_t)bfs;
    __syncwarp();
    const int pb = (par < 0 || is_dry_run) ? -1 : sm.nidx[par];
    if (lane < n_nodes && rank == 0 && par >= 0 && !is_dry_run) sm.first[pb] = (uint8_t)bfs;
    if (lane < n_nodes && nch == 0 && !is_dry_run) sm.first[bfs] = 0;
#pragma unroll 1
    for (int d = 0; d <= ns; d++) {
      if (lane < n_nodes && depth == d && !is_dry_run) sm.mask[bfs] = (uint16_t)((d == 0 ? 0u : sm.mask[pb]) | (1u << bfs));
      __syncwarp();
    }
    if (lane < n_nodes && !is_dry_run) {
      const int64_t tok = depth == 0 ? anchor : cand[(depth - 1) * TB_K + cs];
      nodes[bfs] = TreeNode{(int32_t)tok, (int8_t)pb, (uint8_t)depth, (uint8_t)rank, (uint8_t)nch, sm.first[bfs], 0,
                            sm.mask[bfs]};
      sm.depth_of[lane] = (uint8_t)depth;
    }
    if (lane == 0 && !is_dry_run) tb->n = n_nodes;
  }
  if (!is_dry_run) asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(nwt) : "memory");
  if (!is_dry_run && hw < n_nodes) {
    const int dk = sm.depth_of[hw];
    const int rk = sm.row_of[hw];
    const bool has = dk < ns;
    ChildRow& row = tb->child[sm.nidx[hw]];
    row.cand[c] = has ? (int32_t)cand[dk * TB_K + sm.so[rk][c]] : 0;
    row.q[c] = has ? sm.qo[rk][c] : 0.0f;
  }
#endif
}

}  // namespace tree
