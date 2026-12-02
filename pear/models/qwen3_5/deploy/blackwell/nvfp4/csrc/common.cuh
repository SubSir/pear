// 【注】本文件是 megakernel 的"硬件原语层"：把 Blackwell（sm_100/sm_103）上需要的 PTX 指令包成小的 inline 函数。
// 【注】分几组：共享内存读写、mbarrier（异步屏障）、CTA pair（2-CTA cluster）通信、bulk/TMA 异步拷贝、
// 【注】tcgen05（第 5 代 Tensor Core + Tensor Memory）、跨 CTA 依赖计数器（全局原子），以及数值转换。
// 【注】数值转换部分刻意复刻 vLLM 参考实现（Triton / Inductor 生成的 PTX）的运算方式，使 megakernel 的结果与参考实现逐位一致。
// Device helpers of the decode megakernel: mbarriers, bulk and TMA copies, tcgen05, dependency counters, and the
// numeric conversions with the lowerings of the kernels whose arithmetic the megakernel reproduces.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace mk {

// 【注】smem_u32：把通用（generic）指针转成 32 位 shared::cta 地址。PTX 的 ld/st.shared、mbarrier、cp.async.bulk 等指令
// 【注】都要求这种 32 位共享内存窗口内的地址，而不是 64 位通用地址。
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 【注】下面的 sts_*：用内联 PTX st.shared 写共享内存，地址是寄存器里的 32 位值。
// 【注】原因：若通过通用指针写，ptxas 可能在每次写之前都重新算一遍共享窗口基址（S2R 读 SR_CgaCtaId 及后续指令），白白多出指令。
// 【注】"memory" clobber 告诉编译器此 asm 读写内存，不要把前后的内存访问跨它重排。
// stores to a 32-bit shared::cta address (a base held in a register: through a generic pointer ptxas may rebuild the
// window's base, S2R SR_CgaCtaId and its chain, at every store)
// 【注】sts_u8：写 1 字节（v 的低 8 位）。
__device__ __forceinline__ void sts_u8(uint32_t a, uint32_t v) { asm volatile("st.shared.u8 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
// 【注】sts_u16：写 2 字节；"h" 约束表示 16 位寄存器。
__device__ __forceinline__ void sts_u16(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"((uint16_t)v) : "memory");
}
// 【注】sts_u32 / sts_f32：写 4 字节整数 / 浮点。
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory"); }
// 【注】sts_f4：一次写 16 字节（4 个 float，向量化 st.shared.v4），地址需 16 字节对齐。
__device__ __forceinline__ void sts_f4(uint32_t a, float4 v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// 【注】下面的 lds_*：用 32 位共享地址读共享内存。asm volatile 使编译器不删除、不跨前后的 barrier 等待重排这些读。
// loads from a 32-bit shared::cta address (volatile: kept in order with the barrier waits around them)
// 【注】lds_f4：读 16 字节为 float4。
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
// 【注】lds_u4：读 16 字节为 4 个 uint32（常用于搬运打包的 bf16 / fp8 数据）。
__device__ __forceinline__ uint4 lds_u4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// 【注】lds_u2：读 8 字节。
__device__ __forceinline__ uint2 lds_u2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

// 【注】mbarrier（异步事务屏障）：放在共享内存里的 64 位对象，是 Hopper/Blackwell 上异步流水线的同步核心。
// 【注】它记录两样东西：本阶段还差几次 arrive（到达计数），以及还差多少字节的异步传输（tx-count）。
// 【注】两者都归零时本"阶段"(phase) 完成，phase 位翻转，等待者被放行；屏障随即自动进入下一阶段，可循环复用。
// 【注】TMA / tcgen05.commit / st.async 等异步操作完成时会自动对它 arrive 或扣减字节，所以线程不用轮询数据本身。
// ---- mbarriers (CTA scope) ----
// 【注】mbar_init：初始化屏障，count = 每个阶段需要的 arrive 次数（只能由一个线程在使用前执行，之后需 fence 再同步）。
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
// 【注】mbar_expect_tx：一次 arrive，同时声明"本阶段还要等 bytes 字节的异步传输"。典型用法：生产者线程先 expect_tx，
// 【注】再发出 TMA 拷贝；拷贝到达时硬件自动扣减字节，字节扣完且 arrive 数满足后阶段完成。"_" 表示不需要返回的状态值。
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// 【注】mbar_arrive：普通到达（到达计数减 1），用于"我这边的工作完成了"的通知。
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// 【注】mbar_wait：阻塞等待某个阶段完成。parity 是阶段号的奇偶（0/1）：阶段 0、2、4... 奇偶为 0，阶段 1、3... 为 1。
// 【注】调用方一般维护一个 phase 位，每用完一轮翻转一次（见 RingPos）。
// Waits for the completion of the phase with the given parity. The caller must never be more than one phase ahead of
// the barrier (a parity wait cannot tell phase k from phase k-2).
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  // 【注】实现：try_wait.parity 在硬件里限时挂起等待，返回谓词 p；p 为假（未完成）就跳回 WAIT_ 标签重试。
  // 【注】%= 让每个内联实例的标签名唯一。
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// 【注】mbar_test：非阻塞查询，只看一次该奇偶的阶段是否已完成（test_wait），返回 true/false。
// non-blocking: has the phase with this parity completed?
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t p;
  // 【注】selp：按谓词 P 选择 1 或 0 写入结果寄存器。
  asm volatile(
      "{\n .reg .pred P;\n mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n selp.b32 %0, 1, 0, P;\n}\n"
      : "=r"(p)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return p != 0;
}

// 【注】CTA pair：mk_main 以 __cluster_dims__(2,1,1) 启动，两个相邻 CTA 组成一个 cluster。
// 【注】同一 cluster 内的 CTA 可以通过"分布式共享内存"（DSMEM，shared::cluster 地址空间）直接读写对方的共享内存。
// 【注】这里用 st.async 往对方共享内存写数据，并在对方的 mbarrier 上扣减字节（complete_tx），对方等这个屏障即可知道数据到齐。
// 【注】到达用 relaxed 语义的原因：sm_103a 上 cluster 级 release fence 会被实现成 GPU 级 membar，
// 【注】它要等本 SM 所有在途 load（包括大量权重流 TMA）完成，代价太高。
// ---- the CTA pair (a cluster of 2 CTAs): the other CTA's shared memory, written by asynchronous stores (st.async:
// bytes completed on the receiving CTA's mbarrier) with relaxed arrivals, since a cluster-scope release fence is a
// GPU-scope membar on sm_103a, which waits for every load in flight on the SM (the weight stream) ----
// 【注】cluster_rank：本 CTA 在 cluster 内的编号（0 或 1），读特殊寄存器 %cluster_ctarank。
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// 【注】peer_addr：mapa 指令把本 CTA 的共享地址 a 映射成 cluster 内 peer 号 CTA 的同一偏移处的 shared::cluster 地址。
// 【注】两个 CTA 的共享内存布局相同，所以同一偏移就是对方的同一变量。
// the other CTA's shared::cluster address of this CTA's shared-memory address a (both CTAs have the same layout)
__device__ __forceinline__ uint32_t peer_addr(uint32_t a, uint32_t peer) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(peer));
  return r;
}
// 【注】st_async_b32：异步把 4 字节写到对方 CTA 的共享内存 raddr，写完后在对方的 mbarrier rbar 上扣减 4 字节 tx-count。
__device__ __forceinline__ void st_async_b32(uint32_t raddr, uint32_t v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(raddr), "r"(v), "r"(rbar)
               : "memory");
}
// 【注】st_async_v4：同上，一次写 16 字节（4 个 32 位字），扣减 16 字节。
__device__ __forceinline__ void st_async_v4(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(raddr),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar)
               : "memory");
}
// 【注】mbar_arrive_peer：在对方 CTA 的 mbarrier（shared::cluster 地址）上做一次 relaxed、cluster 作用域的 arrive。
__device__ __forceinline__ void mbar_arrive_peer(uint32_t rbar) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(rbar) : "memory");
}
// 【注】mbar_wait_cluster：等待一个由对方 CTA 的 st.async 完成的阶段。带 .acquire.cluster：等到后，
// 【注】对方写进来的数据对本线程可见（与 complete_tx 的 cluster 级 release 配对）。
// a phase completed by the other CTA's asynchronous stores (their complete_tx releases at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// 【注】cluster_sync：cluster 内两个 CTA 的所有线程一起同步（arrive 带 release，wait 带 acquire）。
// 【注】.aligned 要求 warp 内所有线程都执行到这里。只在 kernel 开始与结束时用（开销大）。
// every thread of both CTAs (the kernel's start and end only)
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// 【注】bulk copy：cp.async.bulk 是 TMA 单元提供的"一维连续字节"异步拷贝（不需要 tensor map），
// 【注】一个线程发出即可，由硬件搬运；地址需 16 字节对齐、长度为 16 的倍数。完成时在 mbarrier 上扣减字节。
// ---- bulk copies global -> shared, completing on an mbarrier ----
// 【注】bulk_g2s：全局 → 本 CTA 共享内存，拷 bytes 字节，完成通知 bar（调用前需对 bar 做 expect_tx(bytes)）。
__device__ __forceinline__ void bulk_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(smem)),
               "l"(gmem), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
// 【注】bulk_s2g：共享内存 → 全局。这类拷贝用 bulk_group 跟踪（不是 mbarrier）：发出后 commit_group 把它封成一组。
// ---- bulk copies shared -> global (bulk async-group): issue, commit, wait until the source smem has been read ----
__device__ __forceinline__ void bulk_s2g(void* gmem, const void* smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gmem), "r"(smem_u32(smem)), "r"(bytes)
               : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
// 【注】bulk_wait_read：等本线程所有已提交的 bulk 组"读完源共享内存"（.read），之后该共享内存可被复用；
// 【注】注意它不保证数据已写到全局内存并对其它 SM 可见。
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }

// 【注】L2 缓存策略：权重流和 KV 流每步只读一次，用 evict_first（优先被淘汰）策略加载，
// 【注】避免把小而反复使用的数据（kernel 代码、norm 权重、累加器、计数器）挤出 L2。
// The weight and KV streams are read once per step: loaded with an L2 evict-first policy, they do not push the small,
// reused data out of L2 (the kernel's code, norm weights, accumulators, counters)
// 【注】l2_evict_first：createpolicy 生成一个 64 位缓存策略描述符，fraction 1.0 表示该策略作用于全部访问；
// 【注】把它作为 .L2::cache_hint 操作数传给拷贝指令。
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// 【注】TMA（Tensor Memory Accelerator）：SM 里专门搬数据的硬件单元。host 先用 cuTensorMapEncodeTiled 建一个 128 字节的
// 【注】tensor map（描述全局张量的基址、各维大小与跨度、每次搬的 box 大小、swizzle 方式），kernel 里一个线程发出指令，
// 【注】TMA 就把一个 box 从全局内存搬到共享内存（可按 swizzle 重排），完成时在 mbarrier 上扣减字节。
// 【注】tma_load_2d_pol：二维 box 加载，x 为第 0 维（最内维）坐标（单位是元素），y 为行号；pol 为 L2 缓存策略。
// 【注】目标写成 shared::cluster 但传入的是本 CTA 地址（本 CTA 地址在 cluster 窗口中同样有效）。
// TMA tensor-map load (2D box: {x elements of dim 0, y rows}) global -> shared with an L2 cache policy
__device__ __forceinline__ void tma_load_2d_pol(void* smem, const void* tmap, int x, int y, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], "
      "%5;" ::"r"(smem_u32(smem)),
      "l"(tmap), "r"(x), "r"(y), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
// 【注】bulk_g2s_pol：带 L2 缓存策略的一维 bulk 拷贝（全局 → 共享），其余同 bulk_g2s。
__device__ __forceinline__ void bulk_g2s_pol(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
                   smem_u32(smem)),
               "l"(gmem), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}

// 【注】RingPos：环形缓冲里的位置。生产者/消费者共用 size 个 stage 槽，每个槽配 full / empty 两个 mbarrier。
// 【注】n = 累计用过的位置数，slot = 当前槽号，phase = 该槽本轮使用对应的 mbarrier 阶段奇偶；
// 【注】每绕环一圈 phase 翻转一次，正好匹配 mbar_wait 的 parity 语义。各角色各自维护一份，按同样顺序推进，因此无需互相通信即可对齐。
// position in a ring of `size` slots: slot index and the parity of the slot's current use
struct RingPos {
  uint32_t n = 0, slot = 0, phase = 0;
  // 【注】next：前进一个位置；走到末尾回到 0 并翻转 phase。
  __device__ __forceinline__ void next(uint32_t size) {
    n++;
    if (++slot == size) {
      slot = 0;
      phase ^= 1;
    }
  }
  // 【注】advance：一次前进 k 个位置。(slot / size) 是绕过的圈数，其奇偶决定 phase 是否翻转；再对 size 取模得新槽号。
  __device__ __forceinline__ void advance(uint32_t k, uint32_t size) {  // k positions
    n += k;
    slot += k;
    phase ^= (slot / size) & 1;
    slot %= size;
  }
};

// 【注】elect_one：从一个已收敛（全部 32 线程都在）的 warp 中选出恰好一个 lane 返回 true。
// 【注】TMA、tcgen05.mma 等指令只需一个线程发出；用 elect.sync 而不是 "lane == 0"，可保持 warp 级统一的控制流。
// one lane of a converged warp (for single-thread tcgen05 / TMA issue from warp-uniform code)
__device__ __forceinline__ bool elect_one() {
  uint32_t p;
  // 【注】elect.sync _|P, 0xffffffff：在全掩码中选举一个 leader，P 只在 leader 上为真；"_" 丢弃 leader 的 lane 号。
  asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.b32 %0, 1, 0, P;\n}\n" : "=r"(p));
  return p != 0;
}
// 【注】named_sync：命名屏障 bar.sync id, nthreads。只让参与的 nthreads 个线程（32 的倍数）在第 id 号屏障上同步，
// 【注】而不是整个 CTA（__syncthreads 用的是 0 号）。megakernel 里不同角色的 warp 各干各的，靠它做局部同步。
__device__ __forceinline__ void named_sync(int id, int nthreads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory"); }

// 【注】tcgen05：Blackwell 的第 5 代 Tensor Core 指令族。与 Hopper 的 wgmma 不同：
// 【注】1) MMA 由单个线程发出，异步执行；2) 累加器 D 不在寄存器，而在 Tensor Memory（TMEM）：每 SM 一块
// 【注】128 行（lane）x 512 列 x 32 位的专用存储，用 tcgen05.alloc 分配；TMEM 地址高 16 位是 lane、低 16 位是列；
// 【注】3) 操作数 A/B 从共享内存经 64 位"共享内存描述符"读取（A 也可来自 TMEM）；4) 完成情况通过 tcgen05.commit 通知 mbarrier。
// 【注】另外，warp w 只能用 tcgen05.ld/st 访问 TMEM 的第 (w % 4) 个 lane 四分区（lane 32*(w%4) .. +31）。
// ---- tcgen05 (5th-generation tensor cores, tensor memory) ----
// 【注】tc_fence_before：tcgen05.fence::before_thread_sync。在线程同步（barrier / mbarrier arrive）之前调用，
// 【注】保证本线程此前的 tcgen05 操作（如 tcgen05.st/ld）排在该同步之前，别的线程同步后能看到其效果。
// 【注】tc_fence_after：tcgen05.fence::after_thread_sync。在同步（等待）之后调用，保证之后发出的 tcgen05 操作排在同步之后。
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// 【注】tc_mma_nvf4：NVFP4 块缩放 MMA，D(TMEM) (+)= A x B。
// 【注】NVFP4：每个数 4 位 e2m1（可表示 0, 0.5, 1, 1.5, 2, 3, 4, 6 及负数），每 16 个连续元素共享一个 FP8(e4m3) 缩放因子，
// 【注】真实值 = 4 位码值 x 块缩放（再乘一个张量级 fp32 全局 scale，由 epilogue 处理）。
// 【注】参数：d_tmem 累加器的 TMEM 地址；a_desc / b_desc 共享内存描述符；idesc 32 位"指令描述符"（编码数据类型、M、N、主序等）；
// 【注】acc 非 0 表示累加（D += AB），为 0 表示覆盖（D = AB）；sfa / sfb 是 A、B 缩放因子在 TMEM 中的地址。
__device__ __forceinline__ void tc_mma_nvf4(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                            uint32_t sfa, uint32_t sfb) {
  // 【注】setp 把 acc 转成谓词 p，作为 tcgen05.mma 的 enable-input-d 操作数。kind::mxf4nvf4.block_scale.block16 = 每 16 元素一个 scale。
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}
// 【注】tc_mma_f8：kind::f8f6f4，FP8（或 FP6/FP4，类型由 idesc 指定）无块缩放 MMA，fp32 累加到 TMEM。参数同上。
__device__ __forceinline__ void tc_mma_f8(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc)
      : "memory");
}
// 【注】tc_mma_bf16：kind::f16，fp16/bf16 输入、fp32 累加的 MMA。参数同上。
__device__ __forceinline__ void tc_mma_bf16(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc)
      : "memory");
}
// 【注】tc_mma_nvf4_ts：同 tc_mma_nvf4，但 A 来自 TMEM（a_tmem 为 TMEM 地址，PTX 里写成 [%1]），B 仍来自共享内存。
// 【注】用于"停放"（park）的 stage：B 还没准备好时，先把已到的权重 stage 拷进 TMEM 并释放其共享内存槽（见 megakernel.cu 的 TMEM parking）。
// the same with A from tensor memory (a parked stage: 128 lanes = rows, 8 columns per 32-byte k-step)
__device__ __forceinline__ void tc_mma_nvf4_ts(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                               uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%5], [%6], p;\n}\n" ::"r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}
// 【注】tc_cp_32x128b_x4：tcgen05.cp，把共享内存里 32 行 x 16 字节的数据拷进 TMEM，并用 .warpx4 复制到 4 个 lane 四分区
// 【注】（第 i 行 → 每个四分区 q 的 lane 32q+i），每行占 4 列。用于把 512 字节的 NVFP4 缩放因子块（vLLM 的 swizzle 布局）
// 【注】直接放到 MMA 读取缩放因子的位置。tcgen05.cp 与同一线程发出的其它 tcgen05 操作按发出顺序执行，所以紧接着发 MMA 是安全的。
// 32 rows x 16 bytes of shared memory into 4 TMEM columns of every lane quadrant (row i -> lane 32 q + i of each q):
// a 512-byte scale atom ([32 lanes][4 row groups][4 blocks], vLLM's swizzled layout) lands as the MMA reads it
// (datapath q: column + q of its lanes); executed in issue order with the thread's other tcgen05 operations
__device__ __forceinline__ void tc_cp_32x128b_x4(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
// 【注】sf_desc：为"无 swizzle 的 [32 行][16 字节]"共享内存矩阵构造 64 位共享内存描述符（供上面的 tcgen05.cp 读取）。
// 【注】共享内存描述符：告诉 Tensor Core 操作数在共享内存中怎么排。基本单位是 8 行 x 16 字节的 core matrix；
// 【注】字段：bit 0-13 起始地址/16，bit 16-29 LBO（leading byte offset）/16，bit 32-45 SBO（stride byte offset，
// 【注】相邻 8 行组之间的字节距离）/16，bit 46-48 版本号（Blackwell 固定为 1），bit 61-63 swizzle 模式（0 = 无）。
// 【注】这里 SBO = 128 字节：8 行 x 16 字节的 core matrix 紧挨着排。
// descriptor of a no-swizzle [32 rows][16 bytes] shared-memory matrix (core matrices of 8 rows x 16 B, SBO 128 B)
__device__ __forceinline__ uint64_t sf_desc(const void* p) {
  constexpr uint32_t SBO_FIELD = 128 >> 4;      // bits 32-45: the stride byte offset in 16-byte units
  constexpr uint32_t VERSION_FIELD = 1u << 14;  // bits 46-48: the descriptor version, 1
  constexpr uint32_t ADDR_MASK = 0x3FFF;        // bits 0-13: the start address in 16-byte units
  // 【注】高 32 位放 SBO 与版本号，低 32 位放起始地址（>>4 后只保留 14 位）。
  return ((uint64_t)(SBO_FIELD | VERSION_FIELD) << 32) | ((smem_u32(p) >> 4) & ADDR_MASK);
}
// 【注】tc_mma_f8_ts：A 来自 TMEM 的 FP8 MMA（停放的 FP8 stage）。
__device__ __forceinline__ void tc_mma_f8_ts(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n}\n" ::"r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(acc)
      : "memory");
}
// 【注】tc_cp_128x256b：把共享内存里 128 行 x 32 字节（如 SW128 K-major tile 的一个 k-step）拷进 TMEM 的 8 列，
// 【注】第 r 行 → lane r。用于把权重 stage 停放到 TMEM。同样与本线程其它 tcgen05 操作按序执行。
// 128 rows x 32 bytes of a shared-memory matrix (descriptor: e.g. one k-step of an SW128 K-major tile) into 8 TMEM
// columns (row r -> lane r); executed in issue order with the issuing thread's other tcgen05 operations
__device__ __forceinline__ void tc_cp_128x256b(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
// 【注】tc_commit：让 mbarrier bar 跟踪本线程此前发出的所有异步 tcgen05 操作（MMA、cp）；它们全部完成后硬件对 bar arrive 一次。
// 【注】这是"MMA 完成 → 通知消费者 / 释放输入槽"的标准做法。
__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// 【注】tc_ld_x8：tcgen05.ld 32x32b.x8：warp 的 32 个线程各读自己对应的 TMEM lane（本 warp 的四分区）里连续 8 列（8 个 fp32），
// 【注】即一次把累加器的一小块读进寄存器。.sync.aligned 要求整个 warp 一起执行。
// 8 consecutive accumulator columns of this thread's TMEM lane (a warp's own lane quadrant)
__device__ __forceinline__ void tc_ld_x8(uint32_t taddr, float (&v)[8]) {
  uint32_t r[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(taddr)
               : "memory");
  // 【注】tcgen05.wait::ld：等本线程发出的 tcgen05.ld 完成，之后寄存器里的值才能用。
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  // 【注】TMEM 里是 32 位原始位，按 float 重新解释。
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = __uint_as_float(r[i]);
}
// 【注】fence_async_smem：fence.proxy.async.shared::cta。普通 st.shared 属于 "generic proxy"，而 TMA / tcgen05 通过 "async proxy"
// 【注】访问共享内存，两者之间默认不保证可见性；线程写完共享内存、要让 MMA 或 TMA 去读之前，必须执行这个 fence。
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// 【注】cp_async_16：Ampere 风格的 cp.async.cg：经 LSU（load/store 单元）把 16 字节从全局异步拷到共享内存，.cg = 只缓存在 L2、不进 L1。
// 【注】走 LSU 而不是 TMA，好处是不会排在 TMA 单元里大量权重 / KV 拷贝后面。
// 16 bytes global -> shared through the LSU (cp.async, L2 only), and the wait for this thread's copies
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}
// 【注】cp_async_wait_all：等待本线程发出的所有 cp.async 完成（只保证本线程自己的拷贝，其它线程需另行同步）。
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// 【注】跨 CTA 依赖计数器：megakernel 没有 kernel 边界，"算子 B 依赖算子 A 的输出"表达为：A 的每条指令完成时
// 【注】对一个全局 uint32 计数器原子加 1（release 语义），B 的指令先自旋等该计数器达到目标值（acquire 语义）。
// 【注】计数器从不清零：第 epoch 次 launch 的目标是 (epoch + 1) * count。
// ---- cross-CTA dependency counters ----
// 【注】ld_acquire：GPU 作用域的 acquire 读。读到值后，本线程之后的读不会被提前到它之前，
// 【注】且能看到与之配对的 release 写之前的所有写入。
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 【注】ld_relaxed：GPU 作用域的 relaxed 读：保证读到的是一致的最新值（不读到陈旧的 L1），但不建立顺序关系，开销最低，适合轮询。
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 【注】ld/st_relaxed_b64：8 字节 relaxed 访问。对齐的 8 字节访问是"单副本原子"的：读者要么看到整个旧值，要么看到整个新值。
// 【注】用于"带标签的字" {数据, token}：数据和一个 epoch 标签写在同一个 8 字节里，读者检查标签是否为本步，
// 【注】就能确认数据有效（"validated hand-off"），无需等计数器。
// 8-byte relaxed accesses at gpu scope: single-copy atomic (aligned), for tagged words {data, token}
__device__ __forceinline__ uint64_t ld_relaxed_b64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_b64(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// 【注】st_relaxed_b32：4 字节带标签字 {bf16 数据, 16 位 token}（in_proj_z → out_proj 的门控值）。
// 【注】ld_relaxed_v4：一次读 16 字节；注意向量读的每个 32 位元素各自是一次单副本原子访问，所以每个元素的标签只证明它自己的数据。
// 4-byte tagged words {bf16, 16-bit token} (in_proj_z -> out_proj's gate): a vector load is one access per element
__device__ __forceinline__ void st_relaxed_b32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint4 ld_relaxed_v4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
// 【注】ld_relaxed_v2：从 L2 读 8 字节（.relaxed.gpu 是"强"访问，不会命中陈旧的 L1 行），用于读其它 CTA 写的、读者自己校验的数据。
// 8 bytes from L2 (strong: never a stale L1 line), for validated reads of data written by other CTAs
__device__ __forceinline__ uint2 ld_relaxed_v2(const void* p) {
  uint2 v;
  asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
// 【注】ctr_before：计数器 v 是否还没到 target。计数器与目标都会在 2^32 处回绕，
// 【注】但一次 launch 里计数器离目标至多几百次，所以用有符号差 (int32)(v - target) < 0 判断先后（序列号算术），回绕后也正确。
// whether a counter has not yet reached its target, in serial-number order: the counters and their epoch-scaled
// targets ((epoch + 1) * count, never reset) wrap at 2^32, and within a launch a counter is at most a few hundred
// arrivals from its target, so the signed difference orders them across the wrap
__device__ __forceinline__ bool ctr_before(uint32_t v, uint32_t target) { return (int32_t)(v - target) < 0; }
// 【注】wait_counter：先用便宜的 relaxed 读自旋直到 *p >= target，再做一次 acquire 读。
// 【注】所有生产者的 red.release 加法构成同一个 release 序列，一次 acquire 读即可与它们全部同步。
// 【注】不用 fence.acq_rel.gpu 的原因：那个 fence 要等本 SM 在途的 TMA 加载（权重流）全部落地，会拖慢。
// spin with relaxed loads until *p >= target, then one acquiring load of the counter (it synchronizes with every
// red.release of the count: they form one release sequence); a fence.acq_rel.gpu instead would wait for the SM's
// in-flight TMA loads (the weight stream) to land
__device__ __forceinline__ void wait_counter(const uint32_t* p, uint32_t target) {
  while (ctr_before(ld_relaxed(p), target)) {
  }
  (void)ld_acquire(p);
}
// 【注】wait_counter_relaxed：只做 relaxed 轮询，不建立 acquire 顺序；用于消费者自己会校验数据（带标签字 / 哨兵值）的场合。
// relaxed polling only (the consumer validates the data itself)
__device__ __forceinline__ void wait_counter_relaxed(const uint32_t* p, uint32_t target) {
  while (ctr_before(ld_relaxed(p), target)) {
  }
}
// 【注】red_relaxed_add：relaxed 的原子加（red = reduction，不返回旧值，发出即走，在 L2 执行），用于没有人需要据此同步的计数。
__device__ __forceinline__ void red_relaxed_add(uint32_t* p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// 【注】red_add_f32_global：显式 .global 的 fp32 原子加，用于 GEMV epilogue 往累加器里加部分和。
// 【注】用通用地址的 atomicAdd 时编译器每次都要检查地址空间（分支 + 共享内存回退路径），
// 【注】导致每个原子操作都等完 L2 往返才发下一个；T 行就要 T 次往返。显式 .global 让多行的原子操作可以连续发出。
// Explicitly global atomics for the GEMV epilogues' accumulators (atomicAdd's semantics: relaxed, gpu scope; f32: ftz,
// round to nearest): through a generic address the compiler checks the address space after each atomic (a branch, then
// a shared-memory fallback), so each waits for its L2 round trip before the next is issued (T rows: T round trips)
__device__ __forceinline__ void red_add_f32_global(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}
// 【注】atom_add_u64_global：带谓词的 64 位原子加，返回旧值到 r。用谓词 q 而不是 if 分支，
// 【注】这样循环里每行的原子操作都能先全部发出、再统一使用结果；is_enabled 为假时 r 保持原值。
// (predicated: no branch around it, so that a row loop issues every row's atomic before the first result is used; r
// keeps its value when !is_enabled)
__device__ __forceinline__ void atom_add_u64_global(unsigned long long* p, unsigned long long v, bool is_enabled,
                                                    unsigned long long& r) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n}"
               : "+l"(r)
               : "l"(p), "l"(v), "r"((uint32_t)is_enabled)
               : "memory");
}
// 【注】red_release_add：release 语义的原子加：本线程此前（以及通过 barrier 等已与本线程同步的其它线程）的写入，
// 【注】在其它 SM 用 acquire 读到这个加法之后都可见。指令完成后的"发布"就用它。
__device__ __forceinline__ void red_release_add(uint32_t* p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// 【注】has_sent4：4 个 bf16（打包在 uint2 里）中是否有哨兵值 0xFFFF。
// 【注】校验式交接的缓冲事先填成 0xFFFF（megakernel.cu 的 sentinel），还有元素是 0xFFFF 就说明数据还没写到，需重读。
// 【注】~v 后低/高 16 位为 0 等价于原 16 位全为 1。
// does any of the 4 bf16 values hold the sentinel 0xFFFF
__device__ __forceinline__ bool has_sent4(uint2 v) {
  return (~v.x & 0xffffu) == 0u || (~v.x >> 16) == 0u || (~v.y & 0xffffu) == 0u || (~v.y >> 16) == 0u;
}

// 【注】数值转换。很多函数的目的是"与 vLLM 参考实现逐位一致"，所以严格选择与参考相同的 PTX 指令和舍入方式。
// ---- numeric conversions ----
// 【注】rcp_approx_ftz：近似倒数 1/a（rcp.approx，ftz = 非规格化数清零）。
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
  return b;
}
// 【注】bf16_round：把 fp32 按 round-to-nearest-even 舍入到 bf16 再转回 fp32，用来模拟参考实现中"结果存成 bf16"的那一步。
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16(x)); }
// 【注】add2 / mul2 / fma2：Blackwell 的打包 fp32 指令（FADD2 / FMUL2 / FFMA2），一条指令做两路 fp32 运算，
// 【注】每路结果与标量 IEEE 运算相同（就近偶数舍入）。这里把两个标量拼成 float2 来用。
// packed fp32 pairs (FADD2 / FMUL2 / FFMA2: per lane the scalar IEEE operation, round to nearest even) on two scalars
__device__ __forceinline__ void add2(float& a, float& b, float c, float d) {
  const float2 r = __fadd2_rn(make_float2(a, b), make_float2(c, d));
  a = r.x, b = r.y;
}
__device__ __forceinline__ void mul2(float& a, float& b, float c, float d) {
  const float2 r = __fmul2_rn(make_float2(a, b), make_float2(c, d));
  a = r.x, b = r.y;
}
// 【注】fma2：a = x*u + a，b = y*v + b。
// a = x * u + a, b = y * v + b
__device__ __forceinline__ void fma2(float& a, float& b, float x, float y, float u, float v) {
  const float2 r = __ffma2_rn(make_float2(x, y), make_float2(u, v), make_float2(a, b));
  a = r.x, b = r.y;
}
// 【注】bf16lo_add：把 32 位字 w 的低 16 位当 bf16，精确转成 fp32 后加 c，只舍入一次（add.rn.f32.bf16 混合精度指令）。
// 【注】mov.b32 {l, h} 把 32 位拆成低/高两个 16 位寄存器。bf16hi_add 用高 16 位。
// float(a bf16 half of w) + c in one instruction (FHADD.BF16: the exact conversion, one rounding)
__device__ __forceinline__ float bf16lo_add(uint32_t w, float c) {
  float d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n add.rn.f32.bf16 %0, l, %2;\n}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float bf16hi_add(uint32_t w, float c) {
  float d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n add.rn.f32.bf16 %0, h, %2;\n}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}
// 【注】bf16lo_fma：fma(a 的低半 bf16, b 的低半 bf16, c)，一条混合精度 FMA；bf16hi_fma 用高半。
// fma(float(a bf16 half of a), float(the same half of b), c) in one instruction (FHFMA.BF16)
__device__ __forceinline__ float bf16lo_fma(uint32_t a, uint32_t b, float c) {
  float d;
  asm("{\n .reg .b16 al, ah, bl, bh;\n mov.b32 {al, ah}, %1;\n mov.b32 {bl, bh}, %2;\n fma.rn.f32.bf16 %0, al, bl, %3;\n}"
      : "=f"(d) : "r"(a), "r"(b), "f"(c));
  return d;
}
__device__ __forceinline__ float bf16hi_fma(uint32_t a, uint32_t b, float c) {
  float d;
  asm("{\n .reg .b16 al, ah, bl, bh;\n mov.b32 {al, ah}, %1;\n mov.b32 {bl, bh}, %2;\n fma.rn.f32.bf16 %0, ah, bh, %3;\n}"
      : "=f"(d) : "r"(a), "r"(b), "f"(c));
  return d;
}
// 【注】max_u16x2：两个字的高/低 16 位分别取无符号最大值（SIMD）。megakernel.cu 用它快速检查一批 bf16 中是否有哨兵 0xFFFF（最大的 16 位值）。
// the per-half unsigned max of two words (16-bit lanes)
__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// 【注】bf16lo / bf16hi：bf16 就是 fp32 的高 16 位，所以把低半左移 16 位、或把高半保留并清掉低 16 位，即得精确的 fp32 值。
__device__ __forceinline__ float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
// 【注】ld_bf16：从 bf16 数组读第 i 个元素并转 fp32。
__device__ __forceinline__ float ld_bf16(const void* p, size_t i) {
  return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
}
// 【注】f32x2_to_e2m1x2：两个 fp32 转成两个 4 位 e2m1（FP4）码，打包进一个字节（lo 在低 4 位）。
// 【注】cvt 的 PTX 约定是第一个源进高 4 位，所以先传 hi（%2）再传 lo（%1）。satfinite：超出范围饱和到 ±6，不产生 Inf/NaN。
// e2m1x2 from two floats (first -> low nibble), round-to-nearest-even, saturating: as in vLLM's cvt_fp16_to_fp4
__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n cvt.u32.u8 %0, q;\n}" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
// 【注】f32x2_to_e4m3x2：两个 fp32 转成两个 FP8 e4m3 码（lo 在低字节），就近偶数、饱和到 ±448。
// e4m3 codes of two floats (first -> low byte), round-to-nearest-even, saturating
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
  return r;
}
// 【注】下面复刻 Triton 的指令选择（vLLM 的 Triton kernel 编译出的 PTX）：fp32 除法用 div.full（近似除法），
// 【注】tl.exp 用 ex2.approx(x * log2(e))，tl.sqrt / tl.rsqrt 用 approx.ftz，tl.sigmoid = 1 / (1 + exp(-x)) 且乘和加不合并成 FMA。
// Triton's lowerings (the PTX of vLLM's kernels): fp32 '/' = div.full, tl.exp = ex2.approx of x * log2(e),
// tl.sqrt / tl.rsqrt = approx.ftz, tl.sigmoid = 1 / (1 + tl.exp(0 - x)) with the mul and add not contracted
// 【注】div_full：div.full.f32，Triton 对 fp32 '/' 的翻译（非 IEEE 精确除法，误差约 2 ulp）。
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// 【注】LOG2E_F32：log2(e) 的 fp32 值，用于 e^x = 2^(x*log2 e)。
constexpr float LOG2E_F32 = 1.44269504f;  // log2(e) in fp32 (0f3FB8AA3B): tl.exp's factor
// 【注】exp_tri：先单独一条 mul（不让编译器合并），再 ex2.approx（无 ftz），与 tl.exp 相同。
__device__ __forceinline__ float exp_tri(float x) {
  float m, e;
  asm("mul.f32 %0, %1, %2;" : "=f"(m) : "f"(x), "f"(LOG2E_F32));
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(m));
  return e;
}
// 【注】sqrt_tri / rsqrt_tri：近似平方根 / 近似倒数平方根（ftz），与 tl.sqrt / tl.rsqrt 相同。
__device__ __forceinline__ float sqrt_tri(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rsqrt_tri(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// 【注】sigmoid_triton：按 Triton 的方式算 sigmoid：m = (0 - x) * log2e，e = 2^m，d = e + 1，结果 = div.full(1, d)。
// 【注】每一步用独立 asm，防止编译器把乘加合并或换用别的指令，保证逐位一致。
__device__ __forceinline__ float sigmoid_triton(float x) {
  float m, e;
  asm("mul.f32 %0, %1, %2;" : "=f"(m) : "f"(0.0f - x), "f"(LOG2E_F32));
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(m));
  float d;
  asm("add.f32 %0, %1, %2;" : "=f"(d) : "f"(e), "f"(1.0f));
  return div_full(1.0f, d);
}
// 【注】silu_f32：x / (1 + exp(-x))，按 vLLM 经 Inductor 编译后 Triton kernel 的写法：expf 用 libdevice（精确版），除法用 div.full。
// x / (1 + exp(-x)) as the Triton kernel of vLLM's Inductor-compiled model computes it: libdevice expf, div.full.f32
__device__ __forceinline__ float silu_f32(float x) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(1.0f + expf(-x)));
  return r;
}

// 【注】lt_mask：a < b 时返回全 1（0xFFFFFFFF），否则 0（set.lt 指令）。用掩码与运算代替"与 0 的选择"，
// 【注】因为 ptxas 生成的 CS2R 清零 + 谓词写序列可能在清零落地前就被读到（作者观察到的编译器行为）。
// a < b as an all-ones / zero mask (set.lt): no select against zero (ptxas: a CS2R zero, then a predicated write, read
// sooner than the zero lands)
__device__ __forceinline__ uint32_t lt_mask(int a, int b) {
  uint32_t r;
  asm("set.lt.u32.s32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// 【注】ne_mask：a != b（或任一为 NaN）时返回全 1，否则 0（set.neu），原因同上。
// a != b (or unordered) as an all-ones / zero mask (set.neu), the same reason
__device__ __forceinline__ uint32_t ne_mask(float a, float b) {
  uint32_t r;
  asm("set.neu.u32.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
// 【注】warp_sum：warp 内蝶形归约求和：每轮与 lane ^ o 交换并相加（o = 16, 8, 4, 2, 1），5 轮后 32 个 lane 都持有总和；
// 【注】加法顺序固定，所以结果是确定性的。
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// 【注】warp_sum2：同时对 a、b 做两个 warp_sum，用 FADD2 一次加两路，每路的加法顺序与 warp_sum 相同（结果一致）。
// two warp_sums at once (FADD2 lanes, each in warp_sum's order)
__device__ __forceinline__ void warp_sum2(float& a, float& b) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) add2(a, b, __shfl_xor_sync(0xffffffffu, a, o), __shfl_xor_sync(0xffffffffu, b, o));
}

}  // namespace mk
