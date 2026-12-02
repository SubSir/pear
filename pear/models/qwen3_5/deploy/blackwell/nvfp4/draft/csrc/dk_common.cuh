// 【注】本文件是 draft megakernel（DFlash 2 draft 模型的"一次 launch 跑完整个提议"的大 kernel）的底层工具箱：
// 【注】几乎每个函数都是一条或几条 PTX 指令的薄包装，供 dk_gemv / dk_operand / dk_roles / dk_select 调用。
// 【注】内容分组：mbarrier（CTA 内同步）、bulk/TMA 异步拷贝、tcgen05（Blackwell 第 5 代张量核 + TMEM）、
// 【注】跨 CTA 的依赖计数器、以及数值转换——后者刻意复刻 vLLM 里 Triton/Inductor 内核的舍入方式，使 draft 输出和 vLLM 逐位一致。
// Device helpers of the draft-proposal megakernel: mbarriers, bulk and TMA copies, tcgen05, dependency counters, and
// the numeric conversions with the lowerings of the kernels whose arithmetic the proposal reproduces.
// 【注】"#pragma once"：头文件只被包含一次。本文件既被独立 draft kernel（dk_kernel.cu）包含，也经 dk_roles.cuh 被 target 的 megakernel.cu 包含。
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// 【注】所有 draft 代码都在命名空间 dk 里，和 target megakernel 的 mk 命名空间分开，fused 时两套同名辅助函数互不冲突。
namespace dk {

// 【注】把一个"通用指针"（generic address）转成 32 位 shared memory 地址。
// 【注】PTX 里带 .shared 的指令（ld.shared / mbarrier / cp.async.bulk 等）要求 shared 空间地址，而 C++ 指针是通用地址，需用 cvta 转换。
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 【注】mbarrier 概念：放在 shared memory 里的 64 位硬件屏障对象。它有一个"期望到达数"，每次 arrive 计数减一，
// 【注】还能记"期望字节数"（expect_tx），由异步拷贝（TMA/bulk copy）完成时自动扣减。两者都归零时当前"阶段（phase）"完成，
// 【注】phase 的奇偶位翻转；等待方用 try_wait.parity 等"某个奇偶的阶段完成"。它是 CTA 内生产者/消费者 warp 之间的主要握手手段。
// ---- mbarriers (CTA scope) ----
// 【注】初始化 mbarrier：count = 每个阶段需要的 arrive 次数（例如 ring 的 full 屏障是 1：只有生产者一个线程 arrive）。
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
// 【注】arrive 一次并声明本阶段还要等 bytes 个字节的异步拷贝落地（expect_tx）。生产者在发出 TMA 之前调用，
// 【注】之后 TMA 每写完一部分就用 complete_tx 扣减字节数；arrive 和字节都满足后阶段才完成。"_" 表示不要返回的 state。
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// 【注】普通 arrive：计数减 1（不带字节）。例如 MMA 完成或某个 warp 写完数据后通知等待方。
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// 【注】返回 a < b 时全 1、否则全 0 的 64 位掩码，用 set.lt 一条指令得到（结果为 0xffffffff 或 0）再拼成 64 位。
// 【注】用途：用"与掩码"代替 "cond ? x : 0" 的选择。英文注释说明了原因：ptxas 对"与 0 做 select"会先用 CS2R 生成 0，
// 【注】再做谓词写入，读取可能早于 0 写好而多一次等待；用掩码则没有这个依赖。
// a < b (unsigned) as an all-ones / zero 64-bit mask (set.lt): no select against zero (ptxas: a CS2R zero, then a
// predicated write, read sooner than the zero lands)
__device__ __forceinline__ uint64_t lt_mask64(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("set.lt.u32.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return ((uint64_t)r << 32) | r;
}
// 【注】把 bool 通过一条空 asm 藏起来，让编译器无法在编译期知道它的值。
// 【注】用途（见 dk_roles.cuh 的 OP_SELECT）：同一段代码先以 dry run（试跑）再以真实模式各跑一次，
// 【注】如果编译器知道 flag，会把循环拆成两份代码；藏起来后只有一份代码，试跑时指令缓存已经"热"了，真跑更快。
// b, hidden from the compiler (a loop testing it is not split into a copy per value: one code path, warm for both)
__device__ __forceinline__ bool opaque_flag(bool b) {
  uint32_t v = b;
  asm volatile("" : "+r"(v));
  return v != 0;
}
// 【注】下面几个是用 32 位 shared 地址直接读写 shared memory 的小函数。
// 【注】原因（英文注释）：通过结构体里的通用指针访问时，编译器会生成通用 LD/ST，每次访问都要做一次地址空间检查；
// 【注】直接写 ld.shared / st.shared 可省掉这一步。lds128 = 读 16 字节（4 个 u32）。
// shared-memory loads / stores by 32-bit shared addresses (through the generic pointers of a struct the compiler
// emits generic LD / ST: an address-space check on every access)
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}
// 【注】读 shared 中的 2 字节（例如一个 bf16），零扩展成 u32 返回。
__device__ __forceinline__ uint32_t lds16(const void* p) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(smem_u32(p)));
  return v;
}
// 【注】写 16 字节到 shared。
__device__ __forceinline__ void sts128(void* p, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(smem_u32(p)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// 【注】写 8 字节（两个 u32）到 shared。用于写 NVFP4 的 8 字节编码（16 个 4-bit 值）。
__device__ __forceinline__ void sts64(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(smem_u32(p)), "r"(a), "r"(b) : "memory");
}
// 【注】写 1 字节到 shared。用于写 NVFP4 的 1 字节 e4m3 缩放因子。
__device__ __forceinline__ void sts8(void* p, uint32_t v) {
  asm volatile("st.shared.u8 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
// 【注】一次性 arrive n 次（n 个"到达"合并成一条指令）。例如 B_FP4 时一个线程代表全部 NWRK 个 worker warp arrive。
// n arrivals at once
__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(n) : "memory");
}
// 【注】fp32 原子加到全局内存（red = reduction，不返回旧值，比 atomicAdd 便宜）。
// 【注】注释说明：通用 atomicAdd 会先检查地址空间，而 red.global 直接指定全局空间。
// an fp32 add to global memory (red.global: the generic atomicAdd checks the address space first)
__device__ __forceinline__ void red_add_f32(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}
// 【注】等待 mbarrier 上"奇偶为 parity 的阶段"完成：try_wait 在循环里反复尝试（WAIT_%= 是 asm 内唯一标签）。
// 【注】关键限制（英文注释）：奇偶等待只有 1 位信息，无法区分第 k 阶段和第 k-2 阶段，
// 【注】所以调用者绝不能领先屏障超过一个阶段——这就是后面 pace()/wait_ring_drained 存在的原因。
// Waits for the completion of the phase with the given parity. The caller must never be more than one phase ahead of
// the barrier (a parity wait cannot tell phase k from phase k-2).
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// 【注】非阻塞版本：只测试一次该奇偶阶段是否已完成，返回 true/false（MMA warp 用它判断"下一个 stage 也就绪了吗"以便连续发射）。
// non-blocking: has the phase with this parity completed?
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t p;
  asm volatile(
      "{\n .reg .pred P;\n mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n selp.b32 %0, 1, 0, P;\n}\n"
      : "=r"(p)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return p != 0;
}

// 【注】bulk copy 概念：cp.async.bulk 是 Hopper/Blackwell 的"批量异步拷贝"，一条指令把一段连续的全局内存搬到 shared memory，
// 【注】由硬件 DMA 完成，不占线程；完成时自动对指定 mbarrier 做 complete_tx（扣减期望字节数）。
// ---- bulk copies global -> shared, completing on an mbarrier ----
// 【注】把 gmem 开始的 bytes 字节异步拷到 smem，完成时通知 bar。bytes 需为 16 的倍数、地址 16 字节对齐。
__device__ __forceinline__ void bulk_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(smem)),
               "l"(gmem), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

// 【注】L2 缓存策略：权重和 KV 每步只读一次，用 "evict_first"（优先被逐出）策略加载，
// 【注】这样它们不会把小而常复用的数据（kernel 代码、norm 权重、累加器、计数器）挤出 L2。
// The weight and KV streams are read once per step: loaded with an L2 evict-first policy, they do not push the small,
// reused data out of L2 (the kernel's code, norm weights, accumulators, counters)
// 【注】createpolicy 生成一个 64 位"缓存策略描述符"，fraction 1.0 = 本次访问全部按 evict_first 处理；随后传给带 .L2::cache_hint 的拷贝指令。
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// 【注】TMA 概念：Tensor Memory Accelerator。host 端预先编码一个 CUtensorMap（描述全局张量的形状、步长、box 大小、swizzle），
// 【注】kernel 内只需给出坐标 {x, y}，硬件就把一个 box（这里是 128 字节 × 若干行的权重块）搬进 shared，并按 128B swizzle 重排。
// 【注】这里用于把权重 tile 搬进 stage ring；x 是第 0 维（字节）坐标，y 是行坐标；pol 为上面的 L2 策略。
// TMA tensor-map load (2D box: {x elements of dim 0, y rows}) global -> shared with an L2 cache policy
__device__ __forceinline__ void tma_load_2d_pol(void* smem, const void* tmap, int x, int y, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], "
      "%5;" ::"r"(smem_u32(smem)),
      "l"(tmap), "r"(x), "r"(y), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
// 【注】同 bulk_g2s，但附带 L2 缓存策略（用于 NVFP4 权重的缩放因子原子块）。
__device__ __forceinline__ void bulk_g2s_pol(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
                   smem_u32(smem)),
               "l"(gmem), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}

// 【注】cp.async 概念（Ampere 起）：每个线程发起 16 字节的"全局→shared"异步拷贝，.cg 表示只经过 L2 不进 L1；
// 【注】多条拷贝用 commit_group 打成一组，wait_group N 等到"未完成的组不超过 N 个"。worker warp 用它暂存输入行。
// 16-byte asynchronous copies global -> shared (L2 only), their groups
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// 【注】cp_async_wait<0>：等本线程之前提交的所有 cp.async 组全部完成（N 必须是编译期常量）。
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// 【注】ldmatrix + mma.sync 是 Ampere 风格的 warp 级张量核接口（区别于 Blackwell 新的 tcgen05）：
// 【注】ldmatrix 让 32 个 lane 协作从 shared 读 4 个 8x8 的 16 位矩阵到寄存器片段；.trans 版本读的同时转置。
// 【注】draft 里 selector 的 16x16 打分和 attention 用的是这套小 MMA，大 GEMV 用 tcgen05。
// ldmatrix fragments (x4, plain / transposed) and the warp-level bf16 MMA (mma.sync m16n8k16, fp32 accumulators)
__device__ __forceinline__ void ldsm_x4(const void* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(const void* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
// 【注】一条 warp 级 MMA：D(16x8, fp32) += A(16x16, bf16, 行主序) × B(16x8, bf16, 列主序)。
// 【注】a0..a3 / b0,b1 是 ldmatrix 读出的寄存器片段，d[4] 是本 lane 持有的 4 个累加值。
// D = A (16x16 bf16, row) x B (16x8 bf16, col) + D (fp32)
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 【注】ring（环形缓冲）上的位置：n 是总共前进了多少格（单调递增），slot 是当前格号（0..size-1），
// 【注】phase 是"这一格当前是第奇数次还是偶数次使用"——每绕一圈翻转一次，正好对应该格 mbarrier 要等的奇偶位。
// 【注】生产者/消费者各自持有一个 RingPos，按相同顺序前进，因此不用通信就能算出对方在哪一格、等哪个奇偶。
// position in a ring of `size` slots: slot index and the parity of the slot's current use
struct RingPos {
  uint32_t n = 0, slot = 0, phase = 0;
  // 【注】前进一格；回到 0 号格时翻转 phase。
  __device__ __forceinline__ void next(uint32_t size) {
    n++;
    if (++slot == size) {
      slot = 0;
      phase ^= 1;
    }
  }
  // 【注】一次前进 k 格（k 可大于 size）：slot / size 是绕过的圈数，圈数为奇数则 phase 翻转。
  // 【注】用于跳过整条指令的 stage（例如 worker 不消费 ring 但要和生产者保持同步计数）。
  __device__ __forceinline__ void advance(uint32_t k, uint32_t size) {  // k positions
    n += k;
    slot += k;
    phase ^= (slot / size) & 1;
    slot %= size;
  }
};

// 【注】elect.sync：在一个收敛的 warp 里硬件选出恰好一个 lane 返回 true。
// 【注】tcgen05.mma / TMA 这类指令只需一个线程发射，用它在 warp 统一的代码里挑出发射者。
// one lane of a converged warp (for single-thread tcgen05 / TMA issue from warp-uniform code)
__device__ __forceinline__ bool elect_one() {
  uint32_t p;
  asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.b32 %0, 1, 0, P;\n}\n" : "=r"(p));
  return p != 0;
}
// 【注】named barrier（bar.sync id, n）：只同步参与该编号屏障的 n 个线程，而不是整个 CTA（__syncthreads 用的是 0 号）。
// 【注】不同角色 warp 组各用自己的编号（BAR_EPI、BAR_WRK…）互不阻塞。
__device__ __forceinline__ void named_sync(int id, int nthreads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory"); }

// 【注】tcgen05 概念：Blackwell（sm_100）的第 5 代张量核指令。累加器不在寄存器，而在每个 SM 专有的 Tensor Memory（TMEM，
// 【注】128 行"lane" × 512 列 × 32 位）；MMA 由单个线程异步发射，A/B 操作数从 shared memory 读（用"矩阵描述符"描述布局），
// 【注】结果写入 TMEM，完成用 tcgen05.commit 通知 mbarrier；epilogue warp 再用 tcgen05.ld 把 TMEM 读回寄存器。
// ---- tcgen05 (5th-generation tensor cores, tensor memory) ----
// 【注】tcgen05 的 fence：在线程同步（mbarrier/bar.sync）"之前/之后"插入，保证 tcgen05 异步操作与普通同步之间的先后顺序
// 【注】（before：我之前的 tcgen05 操作对同步后的其他线程可见；after：同步之后再发的 tcgen05 操作排在同步之后）。
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// 【注】发射一条 NVFP4 块缩放 MMA（kind::mxf4nvf4, block16）：A、B 都是 e2m1（4 位浮点），每 16 个值共用一个 ue4m3 缩放因子。
// 【注】d_tmem = 累加器在 TMEM 中的地址；a_desc/b_desc = A/B 在 shared 中的矩阵描述符；idesc = 指令描述符（形状/类型）；
// 【注】acc != 0 表示累加到已有值（否则覆盖）；sfa/sfb = A/B 缩放因子在 TMEM 中的地址。asm 内用谓词 p 表达 acc。
// 【注】NVFP4 概念：每个值 4 位（1 符号 2 指数 1 尾数，最大 6.0），每 16 个值一个 8 位 e4m3 缩放，另有一个全局 fp32 缩放（alpha/gs）。
__device__ __forceinline__ void tc_mma_nvf4(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                            uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}
// 【注】tcgen05.cp：把 shared 中 32 行 × 16 字节拷到 TMEM 的 4 列，且复制到 4 个 lane 象限（warpx4），
// 【注】第 i 行进入每个象限 q 的 lane 32q+i。它和本线程其他 tcgen05 操作按发射顺序执行，因此 MMA 前发出即可，不必额外等待。
// 【注】用途：MMA 读取缩放因子必须从 TMEM 读，这里把权重缩放（vLLM 的 512 字节 swizzle 原子块 [32 行][4 行组][4 块]）放进 TMEM。
// 32 rows x 16 bytes of shared memory into 4 TMEM columns of every lane quadrant (row i -> lane 32 q + i of each q),
// in issue order with the thread's other tcgen05 operations: a 512-byte scale atom ([32 rows][4 row groups][4 blocks],
// vLLM's layout) lands as the MMA reads the weight scales (datapath q: column + q of its lanes)
__device__ __forceinline__ void tc_cp_32x128b_x4(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
// 【注】构造"无 swizzle、32 行 × 16 字节"shared 矩阵的描述符（供上面的 tcgen05.cp 使用）。
// 【注】描述符是 64 位位域：低 14 位是起始地址/16，32-45 位是 stride byte offset（相邻 8 行核心矩阵的间距）/16，46-48 位版本号 = 1。
// the descriptor of a no-swizzle [32 rows][16 bytes] shared-memory matrix (core matrices of 8 rows x 16 B, SBO 128 B)
__device__ __forceinline__ uint64_t sf_desc(const void* p) {
  // 【注】SBO = 128 字节：每个核心矩阵 8 行 × 16 字节 = 128 字节，下一组 8 行紧接其后。右移 4 = 以 16 字节为单位。
  constexpr uint32_t SF_SBO_FIELD = (128 >> 4);   // bits 32-45: the stride byte offset in 16-byte units
  constexpr uint32_t VERSION_FIELD = (1u << 14);  // bits 46-48: the descriptor version, 1
  constexpr uint32_t SF_ADDR_MASK = 0x3FFF;       // bits 0-13: the start address in 16-byte units
  // 【注】高 32 位放 SBO 和版本，低 32 位放起始地址（>>4 后截到 14 位）。
  return ((uint64_t)(SF_SBO_FIELD | VERSION_FIELD) << 32) | ((smem_u32(p) >> 4) & SF_ADDR_MASK);
}
// 【注】发射一条 bf16 × bf16 → fp32 的 tcgen05 MMA（kind::f16）。参数含义同 tc_mma_nvf4，但没有缩放因子。
// 【注】（schedule.py 目前总是打包 KIND_NVFP4，所以这条 bf16 路径在现有调度中不会被走到。）
__device__ __forceinline__ void tc_mma_bf16(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc)
      : "memory");
}
// 【注】tcgen05.commit：让 mbarrier 在"本线程此前发出的所有 tcgen05 异步操作（MMA/cp）完成"时 arrive 一次。
// 【注】MMA warp 用它：每个 stage 的 MMA 做完 → 释放 ring 槽（empty 屏障）；整段做完 → 通知 epilogue 累加器已满（dfull）。
__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// 【注】proxy fence：普通线程写 shared（generic proxy）后，要让"异步代理"（TMA / tcgen05.mma 读 shared）看到，必须插入此 fence。
// 【注】worker 写完 B 操作数后、通知 MMA 之前调用。
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// 【注】跨 CTA 依赖计数器：全局内存里的 uint32 计数，每个"生产"指令完成后 +1（release），
// 【注】依赖它的指令在开始前等到计数达到目标值（acquire）。这是 megakernel 中不同 SM 之间唯一的同步方式（不用 grid sync）。
// ---- cross-CTA dependency counters ----
// 【注】acquire 读（gpu 范围）：读到值后，之后的内存访问不会被重排到它前面，并能看到与之配对的 release 写之前的所有写。
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 【注】relaxed 读：只保证原子性，不建立顺序，便宜；用于自旋轮询。
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 【注】"计数器还没到目标吗"，按序列号比较：计数器和目标都只增不减（目标 = (epoch+1) × 每次 launch 的到达数），会在 2^32 回绕；
// 【注】由于同一次 launch 内计数离目标最多几百，(int32)(v - target) < 0 能在回绕后仍正确判断先后。
// whether a counter has not yet reached its target, in serial-number order: the counters and their epoch-scaled
// targets ((epoch + 1) * count, never reset) wrap at 2^32, and within a launch a counter is at most a few hundred
// arrivals from its target, so the signed difference orders them across the wrap
__device__ __forceinline__ bool ctr_before(uint32_t v, uint32_t target) { return (int32_t)(v - target) < 0; }
// 【注】自旋等待计数器达到 target：先用 relaxed 读轮询（便宜），满足后再做一次 acquire 读建立同步关系
// 【注】（它与所有 red.release 加法构成同一个 release sequence）。
// 【注】英文注释解释为何不用 fence.acq_rel.gpu：那个 fence 还会等本 SM 上所有在途的 TMA 加载落地，太慢。
// spin with relaxed loads until *p >= target, then one acquiring load of the counter (it synchronizes with every
// red.release of the count: they form one release sequence); a fence.acq_rel.gpu instead would also wait until the
// SM's in-flight TMA loads have landed
__device__ __forceinline__ void wait_counter(const uint32_t* p, uint32_t target) {
  while (ctr_before(ld_relaxed(p), target)) {
  }
  (void)ld_acquire(p);
}
// 【注】relaxed 原子加（不发布任何先前写）。
__device__ __forceinline__ void red_relaxed_add(uint32_t* p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// 【注】release 原子加：保证本线程之前的写在计数增加之前对 gpu 范围可见。生产者写完结果后用它给依赖计数器 +1。
__device__ __forceinline__ void red_release_add(uint32_t* p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// 【注】数值转换。很多函数刻意用特定 PTX（近似/舍入模式），目的是与 vLLM 运行 draft 时 Triton/Inductor 生成的 PTX 完全一致，
// 【注】使本 kernel 的 draft token 和参考实现逐位相同。
// ---- numeric conversions ----
// 【注】近似倒数 1/a（ftz：非规格化数冲刷为 0）。
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
  return b;
}
// 【注】fp32 → bf16（就近舍入）→ fp32：模拟"存成 bf16 再读回"的精度损失。
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16(x)); }
// 【注】从一个 u32 中取出低 16 位的 bf16 并转为 fp32：bf16 就是 fp32 的高 16 位，左移 16 即可。
__device__ __forceinline__ float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
// 【注】取高 16 位的 bf16：清掉低 16 位即得 fp32。
__device__ __forceinline__ float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
// 【注】两个 float → 两个 e2m1（4 位）打包成一个字节：lo 放低 4 位、hi 放高 4 位；就近偶数舍入、饱和到 ±6。
// 【注】注意 PTX 的 cvt.e2m1x2 操作数顺序是 (hi, lo)，所以 asm 里写成 %2, %1。
// e2m1x2 from two floats (first -> low nibble), round-to-nearest-even, saturating: as in vLLM's cvt_fp16_to_fp4
__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n cvt.u32.u8 %0, q;\n}" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
// 【注】Triton 的降级方式：fp32 的 '/' 生成 div.full.f32（近似除法，非 IEEE 精确），tl.rsqrt 生成 rsqrt.approx.ftz。
// 【注】这里照搬，以便 RMSNorm 的 1/rms 与 vLLM 编译版 draft 一致。
// Triton's lowerings (the PTX of vLLM's kernels): fp32 '/' = div.full, tl.rsqrt = rsqrt.approx.ftz
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// 【注】近似 1/sqrt(x)。
__device__ __forceinline__ float rsqrt_tri(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// 【注】SiLU(x) = x / (1 + exp(-x))，按 Triton 的写法：libdevice expf + div.full。
// x / (1 + exp(-x)) as the Triton kernel of vLLM's compiled draft computes it: libdevice expf, div.full.f32
__device__ __forceinline__ float silu_f32(float x) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(1.0f + expf(-x)));
  return r;
}

// 【注】warp 内求和：xor shuffle 蝶形规约，5 轮后 32 个 lane 都拿到总和。
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}


// 【注】TMEM 读写、swizzle tile 地址、定点平方和、原子操作等。
// ---- TMEM words, swizzled tiles, fixed-point sums, atomics ----
// 【注】tcgen05.ld 32x32b.x8：warp 的每个 lane 从 TMEM 中"自己那一行（lane）"读连续 8 列（每列 32 位）。
// 【注】在 GEMV 中 TMEM 的一行 = 一个权重输出行，一列 = 一个 token，故 v[i] 是该输出行对 token i 的 fp32 累加和。
// 【注】读之后必须 tcgen05.wait::ld 才能使用寄存器值。warp q 只能访问 lane 象限 q（lane 32q..32q+31）。
// 8 / 16 consecutive TMEM columns of this lane (one fp32 accumulator per token column)
__device__ __forceinline__ void tc_ld8(uint32_t taddr, float (&v)[8]) {
  uint32_t r[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(taddr)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = __uint_as_float(r[i]);
}
// 【注】向本 lane 的 TMEM 行写 4 列（32 位），并立即等待写完成。用于缓存 qkv 上下文行的 NVFP4 编码。
__device__ __forceinline__ void tc_st4_u32(uint32_t taddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(taddr), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// 【注】写 16 列（不等待，由 tc_wait_st 统一等待），以及读 16 列（读后立即等待）。用于卷积 base tap 的 TMEM 缓存。
// 16 columns of the warp's lane quadrant: the store (completed by tc_wait_st), the load (waited for)
__device__ __forceinline__ void tc_st16_u32(uint32_t taddr, uint4 a, uint4 b, uint4 c, uint4 d) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};" ::"r"(
          taddr),
      "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w), "r"(c.x), "r"(c.y), "r"(c.z), "r"(c.w),
      "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w)
      : "memory");
}
// 【注】等待本线程之前的 tcgen05.st 全部完成。
__device__ __forceinline__ void tc_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tc_ld16_u32(uint32_t taddr, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
        "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(taddr)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// 【注】读 4 列并等待。
__device__ __forceinline__ void tc_ld4_u32(uint32_t taddr, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(taddr)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// 【注】SW128 swizzle 概念：128 字节 swizzle 布局中，每 8 行组成 1024 字节的"原子"；行 r 内的第 c 个 16 字节块
// 【注】实际放在 (c XOR (r mod 8)) 的位置。这样 8 行同一列的数据落在不同 bank，避免 bank 冲突，也是 TMA/tcgen05 约定的布局。
// 【注】返回第 r 行第 c 个 16 字节块在 tile 中的字节偏移。
// byte offset of 16-byte chunk c of row r in a 128-byte-swizzled K-major tile (8-row atoms of 1024 bytes)
__device__ __forceinline__ uint32_t sw128(uint32_t r, uint32_t c) { return (r >> 3) * 1024u + (r & 7u) * 128u + ((c ^ (r & 7u)) << 4); }
// 【注】128B swizzle、K 主序 tile 的 shared 矩阵描述符（sm_100 编码）：起始地址/16、SBO = 1024（一个 8 行原子）、版本 1、
// 【注】61-63 位的布局类型 2 = SWIZZLE_128B。MMA warp 用它描述 ring 里的权重 tile（A）和 B 缓冲里的激活 tile（B）。
// shared-memory matrix descriptor of a 128-byte-swizzled K-major tile (SBO 1024: 8-row atoms), sm_100 encoding
__device__ __forceinline__ uint64_t sw128_desc(const void* tile) {
  constexpr uint32_t ADDR_MASK = 0x3FFFu;           // bits 0-13: the start address in 16-byte units
  constexpr uint32_t SBO_FIELD = (1024u >> 4);      // bits 32-45: the stride byte offset (an 8-row atom), 16-byte units
  constexpr uint32_t VERSION_FIELD = (1u << 14);    // bits 46-48: the descriptor version, 1
  constexpr uint32_t SWIZZLE_FIELD = (2u << 29);    // bits 61-63: the layout, the 128-byte swizzle
  const uint32_t lo_word = (smem_u32(tile) >> 4) & ADDR_MASK;
  const uint32_t hi_word = SBO_FIELD | VERSION_FIELD | SWIZZLE_FIELD;
  return ((uint64_t)hi_word << 32) | lo_word;
}
// 【注】平方和用 int64 定点（乘 2^16 再取整）累加：整数加法满足结合律，所以多个 SM 用原子加、不论顺序，结果都一样（可复现）。
// 【注】一行 5120 个平方的和保持在 2^47 以下，不会溢出。这些平方和用于下一个 op 的 RMSNorm（1/rms）。
// The sums of squares exact in any order: int64 fixed point at 2^-16 (a row's 5120 squares stay below 2^47)
constexpr float SSQ_ONE = 65536.0f;  // 2^16
// 【注】把 v 转成定点后原子加到 64 位全局计数（red.global.add.u64）。
__device__ __forceinline__ void red_add_ssq(long long* p, float v) {
  asm volatile("red.global.add.u64 [%0], %1;" ::"l"(p), "l"(__float2ll_rn(v * SSQ_ONE)) : "memory");
}
// 【注】定点和 → float。
__device__ __forceinline__ float ssq_val(long long s) { return __ll2float_rn(s) * (1.0f / SSQ_ONE); }
// 【注】4 个 fp32 一次原子加到全局（向量化 red，要求 16 字节对齐）。split-K 部分和就是用它累加进 acc 槽的。
// four fp32 atomically added to global memory (no return)
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
// 【注】acq_rel 原子加并返回旧值：split-K 中"我是不是最后一个到达的部分"就靠它判断（旧值 == parts-1 即最后一个）。
// atomic add with acquire-release semantics at gpu scope; returns the old value
__device__ __forceinline__ uint32_t atom_add_acq_rel(uint32_t* p, uint32_t v) {
  uint32_t old_value;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old_value) : "l"(p), "r"(v) : "memory");
  return old_value;
}
// 【注】两个 float → bf16x2（就近舍入）打包成一个 u32：lo 在低 16 位。
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace dk
