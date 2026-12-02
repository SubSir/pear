// 【注】本文件是"独立运行"的 draft megakernel 入口（另一种用法是被 target 的 nvfp4/csrc/megakernel.cu 通过 dk_roles.cuh 融合进 verify 的同一次 launch）。
// 【注】megakernel 概念：不是每个算子一次 kernel launch，而是一次 launch 跑完整个 draft 前向——每个 SM 上常驻一个 CTA（persistent），
// 【注】按 host（schedule.py）事先排好的"指令列表"依次执行；不同 SM 之间靠全局内存里的依赖计数器同步，省掉了几十次 launch 的开销与空隙。
// 【注】epoch：每次 launch 的序号。计数器从不清零，等待目标按 (epoch+1)×每次到达数 计算；每次 launch 末尾把 epoch 加 1。
// The draft-proposal megakernel: one persistent CTA per SM walks its instruction list (schedule.py); the warp roles
// (dk_layout.cuh) each replay the list, synchronized by mbarriers within the CTA and by counters across CTAs. Counter
// targets scale with the launch epoch, which the last step of every launch advances: nothing is reset between launches.
// 【注】CUDA driver API（cuTensorMapEncodeTiled）与 PyTorch 扩展所需的头文件。
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// 【注】dk_roles.cuh 依次包含了 dk_operand/dk_gemv/dk_layout/dk_common、attention、selector，带来所有角色的实现。
#include "dk_roles.cuh"

namespace dk {

// 【注】---- device 端：kernel 本体 ----
// ------------------------------------------------------------------------------------------------ kernel
// 【注】__launch_bounds__(640, 1)：每 CTA 640 线程，每 SM 只驻留 1 个 CTA（这样寄存器和 shared memory 全归它）。
// 【注】__grid_constant__：参数直接放在常量参数空间，按引用访问时不拷贝到本地内存。
__global__ void __launch_bounds__(NTHREADS, 1) dk_main(const __grid_constant__ DkArgs a_param) {
  // 【注】把 DkArgs 拷到 shared memory，所有角色都从这份副本读取参数（比从参数空间反复读更快、地址统一）。
  __shared__ DkArgs a_sh;  // the arguments in smem: referenced throughout by every role
  // 【注】640 个线程协作，每个线程按 8 字节拷贝。
  for (uint32_t i = threadIdx.x; i < sizeof(DkArgs) / 8; i += NTHREADS)
    reinterpret_cast<uint64_t*>(&a_sh)[i] = reinterpret_cast<const uint64_t*>(&a_param)[i];
  // 【注】动态 shared memory（大小 SMEM_BYTES 由 launch 指定）：放权重 ring 和 B 缓冲。
  extern __shared__ __align__(SMEM_ALIGN) uint8_t smem_raw[];
  // 【注】累加缓冲的屏障个数：dfull[2] 与 dempty[2]。
  constexpr int ACC_BARS = 4;  // the accumulator buffers' dfull, then their dempty
  // 【注】所有 mbarrier：ring 每个 stage 一对 full（权重已落地）/ empty（该 stage 的 MMA 已做完、槽可复用），再加累加器的 dfull/dempty。
  // 【注】mbarrier 概念：shared memory 中的硬件屏障，有"期望到达数"和"期望字节数"；凑齐即完成一个阶段、奇偶位翻转，等待方按奇偶等待。
  // 【注】ring 概念：NSTAGE 个 stage 槽循环使用，生产者（TMA）填 full、消费者（MMA）用完后通过 empty 归还。
  __shared__ uint64_t bars[2 * NSTAGE + ACC_BARS];  // the ring's full / empty, the accumulators' dfull / dempty
  // 【注】tmem_slot：tcgen05.alloc 把分配到的 TMEM 基址写在这里；irange：本 CTA 的指令范围 [i0, i1)。
  __shared__ uint32_t tmem_slot, irange[2];
  // 【注】生产者闸门字：epilogue 每 release 完一条 GEMV 就写入"该指令序号+1"，生产者据此决定能否开始加载下一个 GEMV 的权重。
  // 【注】volatile：每次都真的去 shared 读，不被编译器缓存到寄存器。
  __shared__ volatile uint32_t epi_rel;  // producer gate: 1 + the last instruction whose epilogue released its count
  // 【注】draft 自己的 shared 状态（B 槽屏障、base tap 屏障、交换缓冲、描述符副本等，定义在 dk_roles.cuh）。
  __shared__ DraftShared dsh;
  // 【注】等所有线程完成参数拷贝。
  __syncthreads();
  const DkArgs& a = a_sh;
  // 【注】把动态 shared 基址向上对齐到 1024 字节（SW128 tile 要求）。(0 - addr) & 1023 = 需要补的字节数。
  // 【注】英文注释：用指针算术而不是"转成整数再转回指针"，否则编译器丢失"这是 shared 地址"的信息，所有访问都会变成通用 LD/ST。
  // aligned by pointer arithmetic (an integer round trip would hide the shared space: generic LD / ST everywhere)
  uint8_t* base = smem_raw + ((0u - smem_u32(smem_raw)) & (SMEM_ALIGN - 1));
  // 【注】Smem：各角色共用的 shared memory 视图（一组指针）。先让 DraftShared 填入它自己的部分，再填 ring / B 缓冲 / 屏障。
  Smem sm;
  dsh.bind(sm);
  // 【注】ring 在前，B 缓冲紧随其后。
  sm.stages = base;
  sm.bbuf = base + NSTAGE * STAGE_STRIDE;
  sm.epi_rel = &epi_rel;
  sm.full = bars;
  sm.empty = bars + NSTAGE;
  sm.dfull = bars + 2 * NSTAGE;
  sm.dempty = bars + 2 * NSTAGE + N_ACC;
  // 【注】warp 号与 lane 号。
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // 【注】剖析用的 CTA 级时间戳：入口、各角色汇合、出口（借用 R_SF 角色的最后一个时间戳槽，即第 MAX_INSTR 格）。
  // profiling: the CTA's entry, its roles joined and its exit (R_SF's last stamp slot)
  constexpr int TS_ENTRY = 1;   // the CTA's entry
  constexpr int TS_JOIN = 2;    // its roles joined
  constexpr int TS_EXIT = 3;    // its exit
  constexpr int TS_CLOCK0 = 4;  // (not a time: the SM clock at the entry, over the CTA)
  constexpr int TS_CLOCK1 = 5;  // (and at the exit)
  // 【注】CTA 级 Trace：进度字写到 R_SF 角色那格；时间戳指向 tstamp[cta][R_SF][MAX_INSTR][...]（tstamp 为空则不记录）。
  const Trace frame{a.progress + blockIdx.x * NROLE + R_SF, 0,
                    a.tstamp ? a.tstamp + (((size_t)blockIdx.x * NROLE + R_SF) * (MAX_INSTR + 1) + MAX_INSTR) * NSUB : nullptr};
  if (threadIdx.x == 0) frame.stamp(TS_ENTRY), frame.put(TS_CLOCK0, clock64());
  // 【注】线程 0 记录入口时间和入口时的 SM 时钟。
  // the launch's epoch; CTA 0 advances it at the end once every CTA has read it
  // 【注】读取本次 launch 的 epoch（acquire：保证看到上一次 launch 结束时的所有写）；最后由 CTA 0 在所有 CTA 都读过后把它加 1。
  const uint32_t epoch = ld_acquire(a.epoch);
  // 【注】线程 0 负责一次性初始化：登记"我已读 epoch"、初始化所有 mbarrier、读本 CTA 指令范围。
  if (threadIdx.x == 0) {
    // 【注】epoch[1] 计数已读 epoch 的 CTA 数（累计值；目标 = (epoch+1)×CTA 数）。
    red_relaxed_add(a.epoch + 1, 1);
    dsh.init();
    // 【注】ring 的 full/empty 屏障各需 1 次 arrive：full 由生产者 expect_tx（加 TMA 字节）完成，empty 由 MMA warp 的 tcgen05.commit 完成。
    for (int s = 0; s < NSTAGE; s++) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], 1);
    }
    // 【注】dfull：MMA warp 一次 commit；dempty：epilogue 的 4 个 warp 各 arrive 一次。
    for (int b = 0; b < N_ACC; b++) {
      mbar_init(&sm.dfull[b], 1);
      mbar_init(&sm.dempty[b], WG_WARPS);
    }
    // 【注】闸门初始为 0（还没有 GEMV 被 release）。
    epi_rel = 0;
    irange[0] = a.sm_off[blockIdx.x];
    irange[1] = a.sm_off[blockIdx.x + 1];
    // 【注】mbarrier 初始化的 fence：确保初始化对其他线程以及异步代理（TMA、tcgen05）可见，之后才能使用。
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // 【注】MMA warp 分配 TMEM（必须整个 warp 执行）：分配 512 列，基址写入 tmem_slot；然后 relinquish：声明本 CTA 之后不再申请 TMEM（标准写法）。
  // 【注】TMEM 概念：Blackwell 每 SM 的 Tensor Memory（128 lane × 512 列），tcgen05.mma 的累加器在此，需显式分配/释放。
  if (warp == W_MMA) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(&tmem_slot)), "n"(T_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  // 【注】fence-before → __syncthreads → fence-after：标准的 tcgen05 跨线程同步三件套，确保 TMEM 分配结果对所有 warp 可见。
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  // 【注】读取 TMEM 基址（列 0、lane 0 的地址）。
  sm.tmem = tmem_slot;
  const uint32_t i0 = irange[0], i1 = irange[1];
  // 【注】按 warp 号分派角色。每个角色都从 i0 遍历到 i1，只做自己那部分工作，彼此用 mbarrier 和计数器同步。
  // 【注】warpgroup 0（warp 0-3）：BaseRole，把卷积的 base tap 预写进 TMEM。寄存器降到 32（它的工作很轻）。
  if (warp < W_EPI0) {  // warpgroup 0: the convs' base taps into TMEM
    set_max_regs<REG_IDLE>();
    BaseRole role;
// 【注】#pragma unroll 1：不展开循环，保持代码小（这类长生命周期的大循环展开只会增加指令缓存压力）。
#pragma unroll 1
    for (uint32_t ii = i0; ii < i1; ii++) {
      // 【注】把指令拷到寄存器（Instr 是 32 字节结构体）。
      const Instr in = a.instrs[ii];
      role.instr(in, a, sm, lane);
    }
  // 【注】warpgroup 2（warp 8-11）：生产者（TMA）和 MMA 发射者，寄存器 56。warp 10、11 不干活。
  } else if (warp >= W_PROD && warp < W_WRK0) {  // warpgroup 2: the TMA and MMA roles
    set_max_regs<REG_LO>();
    // 【注】cc：ring 位置（stage 计数）；seg：累加缓冲位置（segment 计数）。生产者和 MMA 各持一份，按相同顺序前进。
    RingPos cc, seg;
    if (warp == W_PROD) {
      ProdRole role;
      for (uint32_t ii = i0; ii < i1; ii++) {
        const Instr in = a.instrs[ii];
        role.instr(in, ii, i0, a, sm, cc, lane);
      }
      // 【注】结束时记录一次进度（i1 表示已完成全部指令）。
      if (lane == 0) mark(a, R_PROD, i1, i0);
    } else if (warp == W_MMA) {
      MmaRole role;
      for (uint32_t ii = i0; ii < i1; ii++) {
        const Instr in = a.instrs[ii];
        role.instr(in, ii, i0, a, sm, cc, seg, lane);
      }
      if (lane == 0) mark(a, R_MMA, i1, i0);
    }  // (warps 10, 11: idle)
  // 【注】warpgroup 1（warp 4-7）：epilogue，寄存器 120。ept = 0..127，对应 TMEM 的 128 行（权重输出行）。
  } else if (warp < W_PROD) {  // warpgroup 1: the epilogue
    set_max_regs<REG_EPI>();
    const int ept = threadIdx.x - W_EPI0 * 32;
    RingPos seg;
    EpiRole role;
    // 【注】begin：在第一个 op 之前把本步的标量表（StepSmem：anchor、位置、RoPE 行等）填进 shared。
    role.begin(a, sm, ept, epoch);
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      role.instr(in, ii, i0, a, sm, seg, ept, epoch);
    }
    if (ept == 0) mark(a, R_EPI, i1, i0);
  // 【注】warpgroup 3-4（warp 12-19）：worker，寄存器 136。pt = 0..255。
  } else {  // warpgroups 3-4: the workers
    set_max_regs<REG_HI>();
    const int pt = threadIdx.x - W_WRK0 * 32;
    // 【注】worker 也持有一个 ring 位置 cc：它不消费 ring，但要知道"MMA 是否已用完 B 缓冲"（wait_ring_drained），所以跟踪 stage 计数。
    RingPos cc;
    WrkRole role;
    for (uint32_t ii = i0; ii < i1; ii++) {
      const Instr in = a.instrs[ii];
      role.instr(in, ii, i0, i1, a, sm, cc, pt, epoch);
    }
    if (pt == 0) mark(a, R_WRK, i1, i0);
  }
  // 【注】所有角色完成后汇合（tcgen05 fence + __syncthreads）。
  tc_fence_before();
  __syncthreads();
  if (threadIdx.x == 0) frame.stamp(TS_JOIN);
  // 【注】CTA 0 的线程 0：等所有 CTA 都读过本次 epoch（epoch[1] 达到 (epoch+1)×gridDim），再把 epoch[0] 写为 epoch+1。
  // 【注】必须等大家都读过，否则慢的 CTA 可能读到已推进的 epoch，计数目标就错了。下一次 launch 的计数目标随之整体后移，不需要清零计数器。
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    while (ctr_before(ld_relaxed(a.epoch + 1), (epoch + 1) * gridDim.x)) {
    }
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(a.epoch), "r"(epoch + 1) : "memory");
  }
  // 【注】MMA warp 释放 TMEM（与分配是同一个 warp）。
  if (warp == W_MMA) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(sm.tmem), "n"(T_COLS));
  }
  // 【注】记录出口时间与 SM 时钟。
  if (threadIdx.x == 0) frame.stamp(TS_EXIT), frame.put(TS_CLOCK1, clock64());
}

}  // namespace dk

// 【注】---- host 端：PyTorch 扩展的 C++ 入口 ----
// ------------------------------------------------------------------------------------------------ host
namespace {

// 【注】从 schedule 的张量和本步的指针组装 DkArgs：大部分是设备张量的 data_ptr，StepArgs / Tables 则从 CPU 上的 int64 张量按字节拷入。
// the launch arguments from the schedule's tensors and the step's pointers (int64 addresses)
dk::DkArgs make_args(torch::Tensor instrs, torch::Tensor sm_off, torch::Tensor descs, torch::Tensor counters,
                     torch::Tensor ctr_count, torch::Tensor epoch, torch::Tensor ssq, torch::Tensor step, torch::Tensor tab,
                     torch::Tensor progress, torch::Tensor tstamp) {
  dk::DkArgs a{};
  a.instrs = reinterpret_cast<const dk::Instr*>(instrs.data_ptr());
  a.sm_off = reinterpret_cast<const uint32_t*>(sm_off.data_ptr());
  a.descs = reinterpret_cast<const dk::GemvDesc*>(descs.data_ptr());
  a.counters = reinterpret_cast<uint32_t*>(counters.data_ptr());
  a.ctr_count = reinterpret_cast<const uint32_t*>(ctr_count.data_ptr());
  a.epoch = reinterpret_cast<uint32_t*>(epoch.data_ptr());
  a.ssq_zero = reinterpret_cast<long long*>(ssq.data_ptr());
  // 【注】平方和缓冲的个数：张量总元素 / (2 个奇偶 × 8)。
  a.n_ssq = (uint32_t)(ssq.numel() / (2 * dk::QB));
  a.progress = reinterpret_cast<uint32_t*>(progress.data_ptr());
  // 【注】tstamp 为空张量表示关闭剖析。
  a.tstamp = tstamp.numel() ? reinterpret_cast<uint64_t*>(tstamp.data_ptr()) : nullptr;
  // 【注】检查 Python 打包的 StepArgs / Tables 大小与 C++ 结构体一致（布局契约）。
  TORCH_CHECK(step.device().is_cpu() && step.numel() * 8 == (int64_t)sizeof(dk::StepArgs), "StepArgs layout");
  TORCH_CHECK(tab.device().is_cpu() && tab.numel() * 8 == (int64_t)sizeof(dk::Tables), "Tables layout");
  memcpy(&a.step, step.data_ptr(), sizeof(dk::StepArgs));
  memcpy(&a.tab, tab.data_ptr(), sizeof(dk::Tables));
  return a;
}

}  // namespace

// 【注】一次提议：在 nsm 个 CTA 上 launch 一次 dk_main（每个 SM 一个 CTA）。proposal.py 的 DraftProposal.launch 调用它。
// One proposal: the schedule's launch over nsm CTAs.
void dk_run(torch::Tensor instrs, torch::Tensor sm_off, torch::Tensor descs, torch::Tensor counters, torch::Tensor ctr_count,
            torch::Tensor epoch, torch::Tensor ssq, torch::Tensor step, torch::Tensor tab, torch::Tensor progress, torch::Tensor tstamp, int64_t nsm) {
  // 【注】设置当前设备；第一次调用时把 kernel 允许的最大动态 shared memory 调到 SMEM_BYTES（超过 48 KB 必须显式设置）。
  const at::cuda::CUDAGuard guard(instrs.device());
  static bool is_smem_attr_set = false;
  if (!is_smem_attr_set) {
    TORCH_CHECK(cudaFuncSetAttribute(dk::dk_main, cudaFuncAttributeMaxDynamicSharedMemorySize, dk::SMEM_BYTES) == cudaSuccess,
                "shared memory");
    is_smem_attr_set = true;
  }
  const dk::DkArgs a = make_args(instrs, sm_off, descs, counters, ctr_count, epoch, ssq, step, tab, progress, tstamp);
  // 【注】在当前 PyTorch CUDA stream 上 launch：grid = nsm，block = 640 线程，动态 shared = SMEM_BYTES。
  dk::dk_main<<<(int)nsm, dk::NTHREADS, dk::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 【注】为 TMA 编码权重张量的 CUtensorMap：把权重看成 uint8 的 [rows][row_bytes] 矩阵，box = 128 字节 × box_rows 行，128B swizzle。
// 【注】返回 128 字节的 CPU uint8 张量，由 schedule.py 拷到设备内存，GemvDesc.tmap 指向它。
// TMA descriptor over a row-major byte matrix w[rows][row_bytes] for the MMA's A tiles: uint8 elements, box 128 bytes
// x box_rows rows, 128-byte swizzle; returned as a CPU uint8 tensor [128] to be copied into device memory.
torch::Tensor dk_make_tmap(torch::Tensor w, int64_t rows, int64_t row_bytes, int64_t box_rows) {
  // 【注】通过 runtime 获取 driver API 的 cuTensorMapEncodeTiled 函数指针（避免直接链接 libcuda），只取一次。
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&enc), cudaEnableDefault, &q) ==
                        cudaSuccess &&
                    q == cudaDriverEntryPointSuccess,
                "cuTensorMapEncodeTiled unavailable");
  }
  constexpr int TMAP_BYTES = 128;  // an encoded CUtensorMap
  constexpr int BOX_BYTES = 128;   // a box row: the 128-byte swizzle's span
  constexpr int TMA_ALIGN = 16;    // the global address alignment TMA requires
  // 【注】row_bytes 须为 128 的倍数，全局地址须 16 字节对齐（TMA 的要求）。
  TORCH_CHECK(row_bytes % BOX_BYTES == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % TMA_ALIGN == 0,
              "shape/alignment");
  auto out = torch::zeros({TMAP_BYTES}, torch::kUInt8);
  CUtensorMap m;
  // 【注】维度 0 = 字节（最快变化），维度 1 = 行；行步长 = row_bytes。
  cuuint64_t gdim[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t gstride[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {BOX_BYTES, (cuuint32_t)box_rows};
  cuuint32_t estride[2] = {1, 1};
  // 【注】L2 promotion 256B：TMA 读取时以 256 字节为单位提升进 L2。OOB 不填充（box 不会越界）。
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w.data_ptr(), gdim, gstride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  memcpy(out.data_ptr<uint8_t>(), &m, TMAP_BYTES);
  return out;
}

// 【注】返回结构体与缓冲区尺寸，schedule.py 用它校验打包格式并分配缓冲（顺序与 SizesField 枚举一致）。
// the sizes of the packed host structs (schedule.py checks its layouts against them), the shared memory, the B buffer,
// the stage ring
std::vector<int64_t> dk_sizes() {
  return {(int64_t)sizeof(dk::Instr), (int64_t)sizeof(dk::GemvDesc), (int64_t)sizeof(dk::StepArgs), (int64_t)sizeof(dk::Tables),
          (int64_t)dk::SMEM_BYTES, (int64_t)dk::BBUF_BYTES, (int64_t)dk::NSTAGE * dk::STAGE_STRIDE, (int64_t)sizeof(dk::DkArgs)};
}

// 【注】注册 PyTorch 自定义算子：torch.ops.pear_deploy_blackwell_nvfp4_draft.{run, make_tmap, sizes}。
// 【注】"Tensor(a!)" 表示该参数会被原地修改（计数器、epoch、平方和、进度）。
TORCH_LIBRARY(pear_deploy_blackwell_nvfp4_draft, m) {
  m.def("run(Tensor instrs, Tensor sm_off, Tensor descs, Tensor(a!) counters, Tensor ctr_count, Tensor(b!) epoch, "
        "Tensor(c!) ssq, Tensor step, Tensor tab, Tensor(d!) progress, Tensor(e!) tstamp, int nsm) -> ()");
  m.def("make_tmap(Tensor w, int rows, int row_bytes, int box_rows) -> Tensor");
  m.def("sizes() -> int[]");
}
// 【注】run 只有 CUDA 实现；make_tmap 设备无关（CPU 上编码）；sizes 任意后端。
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_nvfp4_draft, CUDA, m) { m.impl("run", &dk_run); }
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_nvfp4_draft, CompositeExplicitAutograd, m) {
  m.impl("make_tmap", &dk_make_tmap);
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_nvfp4_draft, CatchAll, m) { m.impl("sizes", &dk_sizes); }
