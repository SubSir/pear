// Standalone test of the N = 16 tree GDN core (nvfp4/csrc/gdn_tree.cuh): one CTA (256 threads, the 40 KB staging
// buffer) per item, 144 items. The harness stages the item's inputs as the megakernel's conv leaves them (H swizzled,
// the raw bf16 keys / queries / values, the per-warp sums of squares, g, beta), runs the verify core, writes the
// outputs, then replays a path (the next step's commit) and writes the state after it. MODE 1: gdn_t.cuh's T <= 8 output
// phase (gt_coeffs and the rows' MMAs / solve as in gdn_t_core), the bit-exactness reference of the chain.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "common.cuh"
#include "../../common/csrc/step.cuh"
#include "gdn_t.cuh"
#include "gdn_tree.cuh"

using namespace mk;

struct Args {
  const float* h0;              // [HV][V][K]
  const __nv_bfloat16 *k, *q;   // [N][H][K]
  const __nv_bfloat16* v;       // [N][HV][V]
  const float *g, *beta;        // [N][HV]
  const int8_t* parent;         // [16]
  uint32_t path;                // the accepted nodes (bit t: node t)
  int T;
  float scale;
  float* o;                     // [N][HV][V]
  float* h_out;                 // [HV][V][K]
  long long* tim;               // [items][2] clock64 cycles: verify core, commit replay
};

template <int MODE, int TT>
__global__ void __launch_bounds__(GT_NT) gtt_test_kernel(Args a) {
  extern __shared__ __align__(1024) uint8_t stg[];
  constexpr int NM = MODE ? GT_MAXT : GTT_N;  // the core's tokens at most
  const int pt = threadIdx.x, wp = pt >> 5, lane = pt & 31;
  const int bar = 1, bar2 = 2;
  const GtItem it = gt_item(blockIdx.x);
  const int T = TT ? TT : a.T;
  float* H = reinterpret_cast<float*>(stg);
  GtMisc* ms8 = reinterpret_cast<GtMisc*>(stg + GT_MISC_OFF);
  GtMisc16* ms = reinterpret_cast<GtMisc16*>(stg + GTT_MISC_OFF);
  uint16_t* V = reinterpret_cast<uint16_t*>(stg + (MODE ? GT_V_OFF : GTT_V_OFF));
  uint16_t* VV = reinterpret_cast<uint16_t*>(stg + (MODE ? GT_VV_OFF : GTT_VV_OFF));
  float* RS = reinterpret_cast<float*>(stg + (MODE ? GT_RS_OFF : GTT_RS_OFF));
  float* red_q = MODE ? &ms8->red_q[0][0] : &ms->red_q[0][0];
  float* red_k = MODE ? &ms8->red_k[0][0] : &ms->red_k[0][0];

  // ---- staging (the conv's results)
  for (int i = pt; i < it.R * (GT_K / 4); i += GT_NT) {
    const int r = i / (GT_K / 4), j = i % (GT_K / 4);
    const float4 x = reinterpret_cast<const float4*>(a.h0 + ((size_t)it.hv * GT_V + it.v0 + r) * GT_K)[j];
    reinterpret_cast<float4*>(H)[r * (GT_K / 4) + (j ^ (r & 7))] = x;
  }
  {
    const bool is_q = pt < GT_Q_THREADS;
    const int c = pt & (GT_Q_THREADS - 1);
    const __nv_bfloat16* src = (is_q ? a.q : a.k) + it.ih * GT_K + c;
    float sq[2][8];
#pragma unroll
    for (int t = 0; t < 16; t++) {
      sq[t >> 3][t & 7] = 0.f;
      if (t < NM && t < T) {
        const __nv_bfloat16 y = src[(size_t)t * GT_H * GT_K];
        V[gt_v((is_q ? NM : 0) + t, c)] = __bfloat16_as_ushort(y);
        const float yf = __bfloat162float(y);
        sq[t >> 3][t & 7] = yf * yf;
      }
    }
    float* red = (is_q ? red_q : red_k) + (wp & 3) * NM;
    gt_warp_sums(sq[0], min(T, 8), red, lane);
    if (T > 8) gt_warp_sums(sq[1], T - 8, red + 8, lane);
    if (pt < it.R)
      for (int t = 0; t < T; t++) VV[t * GT_MAXR + pt] = __bfloat16_as_ushort(a.v[((size_t)t * GT_HV + it.hv) * GT_V + it.v0 + pt]);
    if (pt < T) {
      (MODE ? ms8->g : ms->g)[pt] = a.g[pt * GT_HV + it.hv];
      (MODE ? ms8->beta : ms->beta)[pt] = a.beta[pt * GT_HV + it.hv];
    }
    if (!MODE && pt < GTT_N) ms->anc[pt] = gtt_anc_of(a.parent, pt);
  }
  __syncthreads();
  long long t0 = clock64();

  // ---- the verify core
  float o_[NM];
  if constexpr (MODE == 0) {
    if (wp >= GT_ROW_WARPS) gtt_coeffs(T, V, ms, a.scale, pt - GT_COEF_PT0, bar2);
    else gtt_rows_mma(T, H, V, RS, wp, lane);
    named_sync(bar, GT_NT);
    if (pt < GT_PAIR_THREADS) {
      float e[GTT_N];
      gtt_solve(T, pt < it.R ? pt : 0, VV, RS, ms, e, reinterpret_cast<float(&)[GTT_N]>(o_));
    }
  } else {  // gdn_t_core's T > 1 output phase (gt_coeffs; the rows' MMAs and the solve as there)
    if (wp >= GT_ROW_WARPS) {
      gt_coeffs(T, V, ms8, a.scale, pt - GT_COEF_PT0, bar2);
    } else {
      const int gq = lane >> 2, tg = lane & 3, mt = wp >> 1, nt = wp & 1;
      const int r0 = 16 * mt + gq, r1 = r0 + 8, n = 8 * nt + gq;
      float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
      for (int ks = 0; ks < GT_K / 8; ks++) {
        const int c0 = 8 * ks + 2 * tg;
        const float2 h0 = *reinterpret_cast<const float2*>(H + gt_h(r0, c0));
        const float2 h1 = *reinterpret_cast<const float2*>(H + gt_h(r1, c0));
        const uint32_t bp = *reinterpret_cast<const uint32_t*>(V + gt_v(n, c0));
        const uint32_t b0 = bp << 16, b1 = bp & 0xffff0000u;
        uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
        gt_split(h0.x, a0, l0), gt_split(h1.x, a1, l1), gt_split(h0.y, a2, l2), gt_split(h1.y, a3, l3);
        float(&d)[4] = ks & 1 ? d1 : d0;
        gt_mma(d, a0, a1, a2, a3, b0, b1);
        gt_mma(d, l0, l1, l2, l3, b0, b1);
      }
      float* rs0 = RS + r0 * GT_RS + 8 * nt + 2 * tg;
      float* rs1 = RS + r1 * GT_RS + 8 * nt + 2 * tg;
      rs0[0] = d0[0] + d1[0], rs0[1] = d0[1] + d1[1];
      rs1[0] = d0[2] + d1[2], rs1[1] = d0[3] + d1[3];
    }
    named_sync(bar, GT_NT);
    if (pt < GT_PAIR_THREADS) {
      const int rowc = pt < it.R ? pt : 0;
      const float* rs = RS + rowc * GT_RS;
      float e[GT_MAXT];
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        e[t] = 0.f;
        if (t < T) {
          const float4 m0 = reinterpret_cast<const float4*>(ms8->M[t])[0], m1 = reinterpret_cast<const float4*>(ms8->M[t])[1];
          const float m[GT_MAXT] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
          float x = ms8->beta[t] * (gt_bfu(VV[t * GT_MAXR + rowc]) - ms8->E[t] * (rs[t] * ms8->rk[t]));
#pragma unroll
          for (int i = 0; i < t; i++) x = fmaf(-m[i], e[i], x);
          e[t] = x;
        }
      }
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        o_[t] = 0.f;
        if (t < T) {
          const float4 n0 = reinterpret_cast<const float4*>(ms8->N[t])[0], n1 = reinterpret_cast<const float4*>(ms8->N[t])[1];
          const float nn[GT_MAXT] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
          float o = ms8->E[t] * (rs[GT_MAXT + t] * ms8->rq[t]);
#pragma unroll
          for (int i = 0; i <= t; i++) o = fmaf(nn[i], e[i], o);
          o_[t] = o;
        }
      }
    }
  }
  named_sync(bar, GT_NT);
  long long t1 = clock64();
  if (pt < it.R) {
#pragma unroll
    for (int t = 0; t < NM; t++)
      if (t < T) a.o[((size_t)t * GT_HV + it.hv) * GT_V + it.v0 + pt] = o_[t];
  }
  if constexpr (MODE != 0) {
    if (pt == 0) a.tim[2 * blockIdx.x] = t1 - t0, a.tim[2 * blockIdx.x + 1] = 0;
    return;
  }

  // ---- the commit: the path's nodes compacted into the replay's inputs (what the next step's replay conv leaves),
  // then gdn_t.cuh's replay from the block's start state
  uint16_t* RP = reinterpret_cast<uint16_t*>(stg + GTT_RP_OFF);
  uint16_t* RPV = reinterpret_cast<uint16_t*>(stg + GTT_RPV_OFF);
  const int c = __popc(a.path);
  {
    uint32_t m = a.path;
    for (int s = 0; s < c; s++, m &= m - 1) {
      const int n = __ffs(m) - 1;
      if (pt >= GT_Q_THREADS) RP[gt_v(s, pt - GT_Q_THREADS)] = V[gt_v(n, pt - GT_Q_THREADS)];
      if (pt < it.R) RPV[s * GT_MAXR + pt] = VV[n * GT_MAXR + pt];
      if (pt == 0) {
        ms->gp[s] = ms->g[n], ms->bp[s] = ms->beta[n];
        for (int w = 0; w < 4; w++) ms->red_p[w][s] = ms->red_k[w][n];
      }
    }
  }
  named_sync(bar, GT_NT);
  long long t2 = clock64();
  if (wp < GT_ROW_WARPS) {
    const int row = pt >> 2, qd = pt & 3;
    const bool has_row = row < it.R;
    float4 h[8];
    const float4* hr = reinterpret_cast<const float4*>(H) + row * (GT_K / 4);
#pragma unroll
    for (int m = 0; m < 8; m++) h[m] = has_row ? hr[(qd + 4 * m) ^ (row & 7)] : make_float4(0.f, 0.f, 0.f, 0.f);
    gtt_replay_rows(h, c, row, qd, has_row, RP, RPV, ms);
    if (has_row) {
      float4* dst = reinterpret_cast<float4*>(a.h_out + ((size_t)it.hv * GT_V + it.v0 + row) * GT_K);
#pragma unroll
      for (int m = 0; m < 8; m++) dst[qd + 4 * m] = h[m];
    }
  }
  named_sync(bar, GT_NT);
  long long t3 = clock64();
  if (pt == 0) a.tim[2 * blockIdx.x] = t1 - t0, a.tim[2 * blockIdx.x + 1] = t3 - t2;
}

template <int MODE, int TT>
static void launch(const Args& a, cudaStream_t s) {
  gtt_test_kernel<MODE, TT><<<GT_ITEMS, GT_NT, GT_STG_BYTES, s>>>(a);
}

void run(torch::Tensor h0, torch::Tensor k, torch::Tensor q, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
         torch::Tensor parent, int64_t path, int64_t T, double scale, int64_t mode, int64_t tt, torch::Tensor o,
         torch::Tensor h_out, torch::Tensor tim, int64_t iters) {
  TORCH_CHECK(T >= 1 && T <= (mode ? GT_MAXT : GTT_N), "T");
  Args a{h0.data_ptr<float>(),
         reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
         reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
         reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
         g.data_ptr<float>(), beta.data_ptr<float>(), parent.data_ptr<int8_t>(), (uint32_t)path, (int)T, (float)scale,
         o.data_ptr<float>(), h_out.data_ptr<float>(), reinterpret_cast<long long*>(tim.data_ptr<int64_t>())};
  const cudaStream_t s = at::cuda::getCurrentCUDAStream();
  for (int64_t i = 0; i < iters; i++) {
    if (mode == 1 && tt == 8) launch<1, 8>(a, s);
    else if (mode == 1) launch<1, 0>(a, s);
    else if (tt == 8) launch<0, 8>(a, s);
    else if (tt == 16) launch<0, 16>(a, s);
    else launch<0, 0>(a, s);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t clock_khz() {
  int v = 0;
  cudaDeviceGetAttribute(&v, cudaDevAttrClockRate, 0);
  return v;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
  m.def("clock_khz", &clock_khz);
}
