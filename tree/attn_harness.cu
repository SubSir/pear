// Debug-only: the NVFP4 megakernel's attention instructions (attention.cuh) outside the megakernel, for
// tree/test_tree_attention.py. One CTA per item with the megakernel's roles and smem layout: OP_ATTN items (producer
// warp 4, MMA warp 5, prologue warps 8..15), then OP_ATTN_COMBINE items, then OP_KVC items (prologue threads only).
// HARNESS_BASE: an older checkout's attention.cuh (no tree, no OP_KVC).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// (include path: a checkout's pear/models/qwen3_5/deploy/blackwell, the test's --base build an older one's)
#include "nvfp4/csrc/common.cuh"
#include "common/csrc/step.cuh"
#include "nvfp4/csrc/attention.cuh"

namespace {
using namespace mk;
constexpr int NST = 6, STAGE = 128 * 128 + 4 * 512, NPRO = 256;  // megakernel.cu NSTAGE, STAGE_BYTES, NPRO
constexpr int XB = 71680, STGB = 40960;  // the B buffers' region, the staging buffer (attention.cuh ATT_XB_BYTES, ATT_STG_BYTES)
constexpr int SMEM = NST * STAGE + XB + STGB;
constexpr uint16_t OP_ATTN = 3, OP_ATTN_COMBINE = 4;

__device__ void load_rec(const int32_t* rec) {
  if (threadIdx.x < SR_BT) rec_sh[threadIdx.x] = rec[threadIdx.x];
}

__global__ void __launch_bounds__(512, 1) h_split(const AttnDesc* gd, const float* qkv, float alpha) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NST], empty[NST];
  __shared__ uint32_t tmem_slot;
  const AttnDesc& g = *gd;
  load_rec(reinterpret_cast<const int32_t*>(g.rec));
  const int warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; s++) mbar_init(&full[s], 1), mbar_init(&empty[s], 1);
    attn_init();
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(smem_u32(&tmem_slot)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = tmem_slot;
  Instr in{};
  in.op = OP_ATTN, in.dep = INSTR_NO_CTR, in.done = INSTR_NO_CTR, in.r0 = blockIdx.x, in.aux = 0;
  uint8_t* xb = smem + NST * STAGE;
  uint8_t* stg = xb + XB;
  RingPos cc;
  if (warp == 4) {
    produce_attn<NST>(in, g, smem, STAGE, full, empty, xb, stg, cc);
  } else if (warp == 5) {
    attn_mma<NST>(in, g, smem, STAGE, full, empty, xb, cc, tmem);
  } else if (warp >= 8) {
    attn_split<NST, NPRO>(in, g, qkv, alpha, nullptr, 0, 0, smem, STAGE, full, empty, stg, xb, threadIdx.x - 256, cc, tmem);
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 5) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem));
}

__global__ void __launch_bounds__(NPRO, 1) h_combine(const AttnDesc* gd, const float* qkv, float alpha, const uint32_t* zero, int T) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const AttnDesc& g = *gd;
  load_rec(reinterpret_cast<const int32_t*>(g.rec));
  if (threadIdx.x == 0) {
    attn_init();
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  Instr in{};
  in.op = OP_ATTN_COMBINE, in.dep = 0, in.done = INSTR_NO_CTR, in.r0 = blockIdx.x, in.aux = 0;  // (dep: a zero counter)
  uint8_t* xb = smem;
  attn_combine<NPRO>(in, g, qkv, alpha, zero, 0, xb + XB, xb, threadIdx.x, T);
}

#ifndef HARNESS_BASE
__global__ void __launch_bounds__(NPRO, 1) h_kvc(const AttnDesc* gd, const uint32_t* zero, int slot) {
  const AttnDesc& g = *gd;
  load_rec(reinterpret_cast<const int32_t*>(g.rec));
  __syncthreads();
  Instr in{};
  in.op = 0, in.dep = 0, in.done = INSTR_NO_CTR, in.r0 = blockIdx.x;
  attn_kv_compact<NPRO>(in, g, zero, 0, slot, threadIdx.x);
}
#endif

AttnDesc* put_desc(const AttnDesc& h) {
  AttnDesc* d;
  C10_CUDA_CHECK(cudaMallocAsync(&d, sizeof(AttnDesc), at::cuda::getCurrentCUDAStream()));
  C10_CUDA_CHECK(cudaMemcpyAsync(d, &h, sizeof(AttnDesc), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()));
  return d;
}
}  // namespace

torch::Tensor make_tmap(torch::Tensor w, int64_t rows, int64_t row_bytes, int64_t box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&enc), cudaEnableDefault, &q) == cudaSuccess);
  }
  auto out = torch::zeros({128}, torch::kUInt8);
  CUtensorMap m;
  cuuint64_t gdim[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t gstride[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, (cuuint32_t)box_rows};
  cuuint32_t estride[2] = {1, 1};
  TORCH_CHECK(enc(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w.data_ptr(), gdim, gstride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
  memcpy(out.data_ptr<uint8_t>(), &m, 128);
  return out;
}

// d: the AttnDesc's fields as int64 [kv, tmap, qn_w, kn_w, cos_sin, po, act, rec, ml, n_splits, kb_per_mb, kb_shift,
// path, num_sampled], f: [scale_log2, eps, s_in]
static AttnDesc desc_of(std::vector<int64_t> d, std::vector<double> f) {
  AttnDesc h{};
  h.kv = d[0], h.tmap = d[1], h.qn_w = d[2], h.kn_w = d[3], h.cos_sin = d[4], h.po = d[5], h.act = d[6], h.rec = d[7], h.ml = d[8];
  h.n_splits = (uint32_t)d[9], h.kb_per_mb = (uint32_t)d[10], h.kb_shift = (uint32_t)d[11];
  h.scale_log2 = (float)f[0], h.eps = (float)f[1], h.s_in = (float)f[2];
#ifndef HARNESS_BASE
  h.path = d[12], h.num_sampled = d[13];
#endif
  return h;
}

void run_split(std::vector<int64_t> d, std::vector<double> f, torch::Tensor qkv, double alpha) {
  const AttnDesc h = desc_of(d, f);
  AttnDesc* g = put_desc(h);
  auto st = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(h_split, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  h_split<<<ATT_HKV * h.n_splits, 512, SMEM, st>>>(g, qkv.data_ptr<float>(), (float)alpha);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaFreeAsync(g, st));
}

void run_combine(std::vector<int64_t> d, std::vector<double> f, torch::Tensor qkv, double alpha, torch::Tensor zero, int64_t T) {
  AttnDesc* g = put_desc(desc_of(d, f));
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr int CSMEM = XB + STGB;
  C10_CUDA_CHECK(cudaFuncSetAttribute(h_combine, cudaFuncAttributeMaxDynamicSharedMemorySize, CSMEM));
  h_combine<<<ATT_HQ * 4, NPRO, CSMEM, st>>>(g, qkv.data_ptr<float>(), (float)alpha, reinterpret_cast<const uint32_t*>(zero.data_ptr<int32_t>()), (int)T);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaFreeAsync(g, st));
}

#ifndef HARNESS_BASE
void run_kvc(std::vector<int64_t> d, std::vector<double> f, torch::Tensor zero, int64_t slot) {
  AttnDesc* g = put_desc(desc_of(d, f));
  auto st = at::cuda::getCurrentCUDAStream();
  h_kvc<<<ATT_HKV, NPRO, 0, st>>>(g, reinterpret_cast<const uint32_t*>(zero.data_ptr<int32_t>()), (int)slot);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaFreeAsync(g, st));
}
#endif

std::vector<int64_t> consts() { return {ATT_NT, B_NT, B_GS, (int64_t)ATT_PO_BLOCK, SR_BT}; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make_tmap", &make_tmap);
  m.def("run_split", &run_split);
  m.def("run_combine", &run_combine);
  m.def("consts", &consts);
#ifndef HARNESS_BASE
  m.def("run_kvc", &run_kvc);
  m.attr("has_tree") = true;
#endif
}
