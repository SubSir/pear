// Standalone harness of the draft tree's build (common/csrc/tree_build.cuh) and of the spec sampler's tree phases
// (common/csrc/tree_sample.cuh) next to the chain's (spec_sample.cuh): one persistent launch per step, a CTA per SM
// of NTH = 256 threads (the megakernel's prologue group), the phases apart by a grid-wide counter (the megakernel's
// instruction counters). Built by tree/test_tree_sampler.py (torch cpp_extension).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "common.cuh"
#define SS_CHUNK_VECS 4096  // (the megakernel's at B_NT = 16: one item an SM at B = 16)
#include "../../common/csrc/step.cuh"
#include "../../common/csrc/logprobs.cuh"
__device__ uint64_t g_tree_stamps[8];  // (CTA 0's stamps inside the tree phases: TREE_STAMP)
__device__ __forceinline__ void tree_stamp_dev(int i) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    g_tree_stamps[i] = t;
  }
}
#define TREE_STAMP(i) tree_stamp_dev(i)
#include "../../common/csrc/tree_sample.cuh"

using namespace mk;

constexpr int NTH = 256;
enum Mode : int { M_CHAIN = 0, M_TREE = 1, M_GREEDY = 2 };

struct Launch {
  SsArgs a;
  TreeArgs ta;
  uint32_t* bar;
  uint64_t* stamps;  // [4] (CTA 0): the launch's start, A done, B done, C done (globaltimer ns)
  uint32_t base;  // the counter's value at the launch's start
  int mode, nsm, n_items;
};

__device__ void grid_barrier(const LpGrp<NTH>& g, const Launch& L, int k) {
  g.sync();
  if (g.tid == 0) {
    __threadfence();
    atomicAdd(L.bar, 1u);
    const uint32_t target = L.base + (uint32_t)(k + 1) * L.nsm;
    uint32_t v;
    do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(L.bar) : "memory");
    while ((int32_t)(v - target) < 0);
  }
  g.sync();
}
__device__ void mbar_inval(uint64_t* bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void stamp(const Launch& L, int i) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    L.stamps[i] = t;
  }
}

__global__ void __launch_bounds__(NTH, 1) step_kernel(const __grid_constant__ Launch L) {
  extern __shared__ __align__(16) uint8_t smem[];
  SsSmem<NTH>& sh = *reinterpret_cast<SsSmem<NTH>*>(smem);
  const LpGrp<NTH> g{(int)threadIdx.x, 0};
  const int sm = blockIdx.x;
  stamp(L, 0);
  if (L.mode == M_GREEDY) {
    tree_phase_ga(g, sh, L.a, L.ta, sm, L.nsm);
    grid_barrier(g, L, 0);
    stamp(L, 1);
    if (sm == 0) tree_phase_gw(g, L.a, L.ta);
    stamp(L, 2), stamp(L, 3);
    return;
  }
#pragma unroll 1
  for (int item = sm; item < L.n_items; item += L.nsm) {
    if (L.mode == M_CHAIN) {
      ss_phase_a0(g, sh, L.a, item);
      g.sync();
      ss_phase_a(g, sh, L.a, item, false);
    } else {
      tree_phase_a(g, sh, L.a, L.ta, item, L.n_items, L.nsm, false);
    }
    g.sync();
    if (L.mode == M_CHAIN && g.tid == 0 && item < L.a.T * L.a.chunks) mbar_inval(&sh.bar);  // (tree_phase_a's own)
    g.sync();
  }
  grid_barrier(g, L, 0);
  stamp(L, 1);
  if (L.mode == M_CHAIN) ss_phase_b(g, sh, L.a, sm, L.nsm, false);
  else tree_phase_b(g, sh, L.a, L.ta, sm, L.nsm, false);
  grid_barrier(g, L, 1);
  stamp(L, 2);
  if (sm == 0) {
    if (L.mode == M_CHAIN) ss_phase_c(g, sh, L.a, L.nsm, false);
    else tree_phase_c(g, sh, L.a, L.nsm, false);
  }
  stamp(L, 3);
}

// one warp per tree: the walk's noise of each (step, candidate) as dk_select.cuh's (vLLM's gumbel_noised_argmax at the
// step's position), then the build
__global__ void build_kernel(const float* scores, const int64_t* cand, const int64_t* anchor, const int64_t* seeds,
                             int64_t pos1, float temp, int ns, TreeBuf* tbs, float* noise_out) {
  __shared__ tree::TreeBuildSmem sm;
  __shared__ float noise[tree::TB_MAX_DEPTH * tree::TB_K];
  const int b = blockIdx.x, lane = threadIdx.x;
  const float* sc = scores + (size_t)b * ns * tree::TB_K * tree::TB_K;
  const int64_t* cd = cand + (size_t)b * ns * tree::TB_K;
  const uint64_t seed = (uint64_t)seeds[b];
  for (int i = lane; i < ns * tree::TB_K; i += 32) {
    noise[i] = ss_gumbel((uint64_t)philox_randint(seed, (uint64_t)(pos1 + i / tree::TB_K)), cd[i]);
    if (noise_out) noise_out[(size_t)b * ns * tree::TB_K + i] = noise[i];
  }
  __syncwarp();
  tree::tree_build(sc, noise, cd, anchor[b], temp, ns, sm, tbs + b, lane);
}

// the verify's logits rows of a tree: node n's row of the table by (depth, its token's candidate index at its step)
// (root: row 0; depth d >= 1: 1 + (d - 1) * 16 + c)
__global__ void gather_kernel(const TreeBuf* tb, const int64_t* cand, const __nv_bfloat16* table, int V,
                              __nv_bfloat16* logits) {
  const TreeNode nd = tb->node[blockIdx.x];
  int row = 0;
  if (nd.depth > 0)
    for (int c = 0; c < tree::TB_K; c++)
      if (cand[(nd.depth - 1) * tree::TB_K + c] == nd.token) row = 1 + (nd.depth - 1) * tree::TB_K + c;
  for (int t = threadIdx.x; t < V; t += blockDim.x) logits[(size_t)blockIdx.x * V + t] = table[(size_t)row * V + t];
}

static Launch make_launch(int64_t mode, torch::Tensor logits, torch::Tensor draft, torch::Tensor input_ids,
                          torch::Tensor positions, torch::Tensor lidx, torch::Tensor seed, double top_p, int64_t T,
                          int64_t chunks, const std::vector<torch::Tensor>& scratch, torch::Tensor tb, int64_t nsm) {
  // scratch: part, hist, rhist, done, dpart, amax, state, sampled, num_sampled, num_rejected, pc, path, gmax, bar
  Launch L{};
  SsArgs& a = L.a;
  a.logits = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), a.stride = logits.size(1);
  a.draft = draft.numel() ? draft.data_ptr<float>() : nullptr, a.draft_stride = logits.size(1);
  a.input_ids = input_ids.data_ptr<int32_t>(), a.positions = positions.data_ptr<int64_t>();
  a.logits_indices = lidx.data_ptr<int64_t>(), a.seed = seed.data_ptr<int64_t>();
  a.top_p = (float)top_p, a.V = (int)logits.size(1), a.T = (int)T, a.chunks = (int)chunks;
  a.part = reinterpret_cast<SsPart*>(scratch[0].data_ptr()), a.hist = reinterpret_cast<uint32_t*>(scratch[1].data_ptr());
  a.rhist = reinterpret_cast<uint32_t*>(scratch[2].data_ptr()), a.chunks_done = reinterpret_cast<uint32_t*>(scratch[3].data_ptr());
  a.dpart = reinterpret_cast<float2*>(scratch[4].data_ptr());
  a.amax = reinterpret_cast<unsigned long long*>(scratch[5].data_ptr());
  a.facts = reinterpret_cast<SsFact*>(scratch[6].data_ptr());
  a.rows = reinterpret_cast<SsRow*>(reinterpret_cast<uint8_t*>(scratch[6].data_ptr()) + sizeof(SsFact) * SS_MAX_T);
  a.sampled = scratch[7].data_ptr<int64_t>(), a.num_sampled = scratch[8].data_ptr<int32_t>();
  a.num_rejected = scratch[9].data_ptr<int32_t>();
  L.ta.tb = reinterpret_cast<const TreeBuf*>(tb.data_ptr());
  L.ta.pc = scratch[10].data_ptr<float>(), L.ta.path = scratch[11].data_ptr<int32_t>();
  L.ta.gmax = reinterpret_cast<unsigned long long*>(scratch[12].data_ptr());
  L.bar = reinterpret_cast<uint32_t*>(scratch[13].data_ptr());
  L.stamps = reinterpret_cast<uint64_t*>(scratch[14].data_ptr());
  // (A's items: rounds of nsm, as the schedule's instructions; the items past T * chunks idle)
  L.mode = (int)mode, L.nsm = (int)nsm, L.n_items = (int)((T * chunks + nsm - 1) / nsm * nsm);
  return L;
}

static void launch(Launch& L, uint32_t& base) {
  static bool attr = false;
  const int smem = (int)sizeof(SsSmem<NTH>);
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    attr = true;
  }
  L.base = base;
  step_kernel<<<L.nsm, NTH, smem, at::cuda::getCurrentCUDAStream()>>>(L);
  base += (L.mode == M_GREEDY ? 1 : 2) * L.nsm;
}

// counter's base: one per process (the counter only grows)
static uint32_t g_base = 0;

// iters launches of one step (timing; outputs of the last)
void run(int64_t mode, torch::Tensor logits, torch::Tensor draft, torch::Tensor input_ids, torch::Tensor positions,
         torch::Tensor lidx, torch::Tensor seed, double top_p, int64_t T, int64_t chunks, std::vector<torch::Tensor> scratch,
         torch::Tensor tb, int64_t nsm, int64_t iters) {
  Launch L = make_launch(mode, logits, draft, input_ids, positions, lidx, seed, top_p, T, chunks, scratch, tb, nsm);
  for (int64_t i = 0; i < iters; i++) launch(L, g_base);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// the tree build of a batch of lattices (scores [N, ns, 16, 16], cand [N, ns, 16], anchor [N], seeds [N]: the noise's)
// into tbs [N, sizeof(TreeBuf)] (budget, shape set by the caller); returns the noise
torch::Tensor build(torch::Tensor scores, torch::Tensor cand, torch::Tensor anchor, torch::Tensor seeds, int64_t pos1,
                    double temp, torch::Tensor tbs) {
  const int64_t N = scores.size(0), ns = scores.size(1);
  TORCH_CHECK(tbs.size(1) == (int64_t)sizeof(TreeBuf));
  auto opt = scores.options();
  auto noise = torch::zeros({N, ns, 16}, opt.dtype(torch::kFloat32));
  build_kernel<<<N, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      scores.data_ptr<float>(), cand.data_ptr<int64_t>(), anchor.data_ptr<int64_t>(), seeds.data_ptr<int64_t>(), pos1,
      (float)temp, (int)ns, reinterpret_cast<TreeBuf*>(tbs.data_ptr()), noise.data_ptr<float>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return noise;
}

// draws of the whole step (build from the lattice with seed s, the tree's rows of the target table, the verify) for
// each seed: sampled [n, B], num_sampled [n], path [n, B]
std::vector<torch::Tensor> draws(int64_t mode, torch::Tensor scores, torch::Tensor cand, torch::Tensor anchor,
                                 torch::Tensor table, torch::Tensor seeds, int64_t pos1, double temp, double top_p,
                                 torch::Tensor tb, int64_t chunks, std::vector<torch::Tensor> scratch,
                                 torch::Tensor positions, torch::Tensor lidx, torch::Tensor input_ids, int64_t nsm) {
  const int64_t n = seeds.size(0), V = table.size(1);
  auto opt = scores.options();
  const int64_t B = tb.view(torch::kInt32)[0].item<int32_t>();  // (budget)
  auto logits = torch::zeros({B, V}, opt.dtype(torch::kBFloat16));
  auto out_s = torch::zeros({n, B}, opt.dtype(torch::kInt64));
  auto out_n = torch::zeros({n}, opt.dtype(torch::kInt32));
  auto out_p = torch::zeros({n, B}, opt.dtype(torch::kInt32));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int ns = (int)scores.size(1);
  for (int64_t i = 0; i < n; i++) {
    auto seed = seeds.narrow(0, i, 1);
    build_kernel<<<1, 32, 0, stream>>>(scores.data_ptr<float>(), cand.data_ptr<int64_t>(), anchor.data_ptr<int64_t>(),
                                       seed.data_ptr<int64_t>(), pos1, (float)temp, ns,
                                       reinterpret_cast<TreeBuf*>(tb.data_ptr()), nullptr);
    gather_kernel<<<B, 256, 0, stream>>>(reinterpret_cast<const TreeBuf*>(tb.data_ptr()),
                                         cand.data_ptr<int64_t>(),
                                         reinterpret_cast<const __nv_bfloat16*>(table.data_ptr()), (int)V,
                                         reinterpret_cast<__nv_bfloat16*>(logits.data_ptr()));
    Launch L = make_launch(mode, logits, torch::empty({0}, opt), input_ids, positions, lidx, seed, top_p, B, chunks,
                           scratch, tb, nsm);
    launch(L, g_base);
    out_s[i].copy_(scratch[7].narrow(0, 0, B), true);
    out_n.narrow(0, i, 1).copy_(scratch[8], true);
    out_p[i].copy_(scratch[11].narrow(0, 0, B), true);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {out_s, out_n, out_p};
}

int64_t smem_bytes() { return (int64_t)sizeof(SsSmem<NTH>); }

// the last launch's stamps (ns): 0..3 the phases' (Launch::stamps), 4.. TREE_STAMP's
std::vector<int64_t> tree_stamps() {
  uint64_t h[8];
  TORCH_CHECK(cudaMemcpyFromSymbol(h, g_tree_stamps, sizeof(h)) == cudaSuccess);
  return std::vector<int64_t>(h, h + 8);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
  m.def("build", &build);
  m.def("draws", &draws);
  m.def("smem_bytes", &smem_bytes);
  m.def("tree_stamps", &tree_stamps);
}
