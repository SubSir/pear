// 【注】本文件概览（新手先读这段）：
// 【注】draft 的每个线性层都是"很多行权重 × 很少几个 token"：B 只有 n = 8 行（query block 的 8 个 token）或 n = 16 行（qkv：8 个 query + 8 个已提交的上下文 token）。
// 【注】所以它本质是 GEMV（矩阵 × 少量向量），但仍用 Blackwell 的张量核做：一条 MMA 的 M = 128 行权重，N = n 个 token。
// 【注】术语：A = 权重 tile（128 行 × 128 字节 K），B = 激活（n 行 × 128 字节 K），D = fp32 累加器（128 行 × n 列）。
// The draft's tensor-core GEMV: M = 128 weight rows x N = 8 / 16 tokens per tile, the weights by TMA through a ring of
// 128-byte K chunks, the SM's K band of B built once per op by the worker warps (dk_operand.cuh), fp32 accumulators in
// TMEM, split-K parts reduced by fp32 atomics, the last part finishing the tile (dk_finish.cuh).
// 【注】硬件概念速览（第一次出现）：
// 【注】- Blackwell (sm_100) 的张量核指令叫 tcgen05.mma：由"一个线程"发起，异步执行，A/B 从 shared memory 读（用 64 位"矩阵描述符"指明地址与布局），
// 【注】累加器 D 不在寄存器里，而在每个 SM 专有的 TMEM（tensor memory，512 列 × 128 lane 的 32 位单元）里；完成后用 tcgen05.commit 在 mbarrier 上通知。
// 【注】- TMA（cp.async.bulk.tensor）：一条指令把全局内存里的一个 2D 方块搬到 shared memory，完成时把"到达字节数"记到一个 mbarrier 上。
// 【注】- mbarrier：shared memory 里的 64 位同步对象，有"相位(phase)"；等待方用 parity（相位奇偶）等某一相位完成。
// 【注】- 本 megakernel 是 warp 专用化的：每个 CTA（一个 SM）20 个 warp 分角色（见 dk_layout.cuh）：warp 8 = producer（TMA 搬权重），warp 9 = MMA 发射者，
// 【注】warp 4..7 = epilogue（从 TMEM 取结果、split-K 归约、finisher），warp 12..19 = worker（造 B 操作数、attention 等），warp 0..3 = 往 TMEM 放卷积 base taps。
// 【注】各角色各自按顺序走本 SM 的指令表，彼此只靠 mbarrier 握手。
// 【注】GEMV 怎么切到 SM（schedule.py 的 DraftSchedule.add_gemv 决定，结果写进每个 SM 的 Instr）：
// 【注】- 一个 "stage" = (M tile, K chunk) 对：128 行权重 × 128 字节 K（NVFP4 下是 256 个 K 值）。
// 【注】- 小 op（M tile 数不超过 SM 数，"pieces"）：每个 SM 负责一个 tile 的一段 K 范围；大 op（"bands"）：先把 K chunk 切成若干 band（每个 band 最多 13 个 chunk），
// 【注】每个 band 分到一部分 SM，这些 SM 对 band 内的 (tile, chunk) stage 序列做 stream-K 式的连续切段。Instr 的 [r0, r1) 就是本 SM 的 stage 区间，kb0/kbw 是 band 的 chunk 范围。
// 【注】- 同一个 tile 被多个 SM 各算了一段 K（split-K）：每个 SM 算出的部分和叫一个 part，用 fp32 原子加到全局累加器，最后一个到达的 part（finisher）把它们加总并做后处理（dk_finish.cuh）。
#pragma once
#include "dk_layout.cuh"

namespace dk {

// 【注】Smem：本 CTA 各角色共享的 shared memory 视图（一组指针 + TMEM 基址），由 DraftShared::bind（dk_roles.cuh）和动态 smem 的划分填好。
struct Smem {
  // 【注】stages：权重 ring（NSTAGE 个槽，每槽 STAGE_STRIDE 字节）。槽内先放 A（128 行 × 128 B，SW128 swizzle，16 KB），NVFP4 时后面紧跟这 128 行的权重 scale（SFA_BYTES）。
  uint8_t* stages;   // [NSTAGE][STAGE_STRIDE]: A (16 KB, SW128), then NVFP4's weight-scale atoms (SFA_BYTES)
  // 【注】bbuf：B 缓冲区，存本 SM 负责的 K band 的 B 操作数（每个 chunk 一个 [n 行][128 B] 的 tile + scale）；GEMV 之间被 worker 当 scratch 用（attention、selector）。
  uint8_t* bbuf;     // [BBUF_BYTES]: the B operand's chunk tiles of the SM's band (or the workers' scratch)
  // 【注】bbar：每个 B chunk 槽一个 mbarrier，8 个 worker warp 各写完自己那一行后 arrive（计数 NWRK），MMA warp 等它。
  uint64_t* bbar;    // [BBUF_CHUNKS]: a B chunk tile built (the workers' arrival; one phase per op that uses the slot)
  // 【注】wrk_gemv：worker 正在为哪条 GEMV 指令（指令序号 + 1）造 B。
  volatile uint32_t* wrk_gemv;  // the GEMV instruction (index + 1) the workers build B for
  // 【注】full/empty：权重 ring 的经典生产者-消费者对：full[s] 由 TMA 的字节计数完成（A 到了），empty[s] 由 MMA 的 tcgen05.commit 完成（这个槽的 MMA 读完了，可以覆盖）。
  uint64_t* full;    // [NSTAGE]: A landed (the producer's transaction bytes)
  uint64_t* empty;   // [NSTAGE]: the stage's MMAs done (tcgen05.commit)
  // 【注】dfull/dempty：TMEM 里 N_ACC=2 个累加器缓冲的握手：MMA 写满一个 segment 后 commit 到 dfull；epilogue 读完后 4 个 warp 各 arrive 到 dempty。双缓冲让 MMA 和 epilogue 重叠。
  uint64_t* dfull;   // [N_ACC]: accumulator buffer complete
  uint64_t* dempty;  // [N_ACC]: accumulator buffer read (the epilogue's WG_WARPS warps)
  // 【注】base_full/base_empty：卷积 base taps 在 TMEM 里的 2 个区域的握手（warpgroup 0 写 → worker 卷积阶段读）。
  uint64_t* base_full;   // [N_BASE]: a TMEM base-tap region written (warpgroup 0's WG_WARPS warps)
  uint64_t* base_empty;  // [N_BASE]: a TMEM base-tap region read (the worker warps' conv phase)
  // 【注】xchg / ered / eflag：epilogue 128 个线程之间交换数据、做跨 warp 归约、广播一个标志字用的 shared memory。
  float* xchg;       // [XCHG_FLOATS]: epilogue exchange
  float* ered;       // [ERED_ROWS][NB]: epilogue reductions (the warps' sums, then per-token results)
  uint32_t* eflag;   // epilogue broadcast word
  // 【注】prod_n：producer 已发出的 ring stage 总数（单调递增）。不逐个 stage 跟随的角色（worker）靠它判断某个 ring 位置是否已发出（见 pace）。
  volatile uint32_t* prod_n;  // ring stages the producer has issued: the roles that skip ops pace their barrier waits
  // 【注】epi_rel：producer 的"闸门"：epilogue 释放某条 GEMV 后写入 1 + 指令号；producer 开始下一条 GEMV 的权重前要等它（dk_roles.cuh ProdRole）。
  volatile uint32_t* epi_rel;  // 1 + the last instruction whose epilogue released its count (the producer gate)
  struct StepSmem* step;       // the step's tables (the epilogue's finishers)
  struct WorkerConst* wc;      // the workers' per-op constants
  struct AttnSmem* att;        // the attention item's state
  // 【注】wdesc/edesc/pdesc：GEMV 描述符（GemvDesc，256 字节）在 shared memory 里的拷贝：分别给 worker、epilogue、以及"提前准备的下一条两阶段 GEMV"用，避免反复读全局内存。
  GemvDesc* wdesc;             // the role copies of the GEMV descriptors: the workers', the epilogue's, the prepared
  GemvDesc* edesc;             // op's (the next two-phase GEMV's first phase)
  GemvDesc* pdesc;
  // 【注】tmem：tcgen05.alloc 得到的 TMEM 基地址（高 16 位 lane，低 16 位列）；下文所有 TMEM 地址都是它加列偏移。
  uint32_t tmem;
};

// 【注】进度字（用于卡死诊断）：高 16 位是指令号，低 16 位是指令内的 stage / 步骤号。
constexpr uint32_t PROG_SHIFT = 16;          // a progress word: the instruction << PROG_SHIFT | its stage or step
constexpr uint32_t PROG_SUB_MASK = 0xffffu;  // a progress word's stage or step
// a role's progress word (hang diagnosis): its instruction << PROG_SHIFT | the stage or segment it waits on; and its
// timestamps within the instruction (profiling: null when off)
// 【注】Trace：一个角色的调试/性能记录器。word 指向全局内存里的进度字，主机在 kernel 卡住时读它就知道每个角色停在哪；ts 非空时记录 %globaltimer 纳秒时间戳。
struct Trace {
  uint32_t* word;
  uint32_t instr;
  uint64_t* ts;  // [NSUB]: 0 the instruction's start, then points within it
  // 【注】at(sub)：用 st.relaxed.gpu 写进度字（relaxed：只要最终可见，不需要和其他访存排序）。
  __device__ __forceinline__ void at(uint32_t sub) const {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(word), "r"((instr << PROG_SHIFT) | (sub & PROG_SUB_MASK))
                 : "memory");
  }
  // 【注】stamp(k)：读 GPU 全局纳秒计时器 %globaltimer，存为第 k 个时间点。
  __device__ __forceinline__ void stamp(int k) const {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    put(k, t);
  }
  // 【注】put：ts 为空（关闭 profiling）或 k 越界时什么都不做。
  __device__ __forceinline__ void put(int k, uint64_t v) const {
    if (ts != nullptr && k < NSUB) ts[k] = v;
  }
};

// 【注】NVFP4 = 4 位浮点 e2m1（取值 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6）+ 每 16 个值一个 e4m3（8 位浮点）块 scale + 一个张量级的 fp32 全局 scale。
// 【注】权重的块 scale 采用 vLLM 的 swizzle 布局：每 128 行 × 64 个 K 值组成一个 512 字节的 "atom"，内部排成 [32 行][4 个行组][4 个块]，
// 【注】即第 rg*32+i 行的 4 个块 scale 放在 atom 的 [i][rg][0..3]。这正好是 tcgen05.cp 把 scale 搬进 TMEM 时 MMA 期望的形状，所以可以整块原样拷贝。
// NVFP4 weight scales in vLLM's swizzled layout: an atom per 128 rows and SF_ATOM_K K values
// 【注】一个 atom 覆盖 64 个 K 值 = 一条 MMA k-step（32 字节 = 64 个 fp4）的 4 个 16 值块。
constexpr int SF_ATOM_K = 64;       // K values an atom covers (a k-step's 4 blocks)
// 【注】512 = 32 × 4 × 4 字节。
constexpr int SF_ATOM_BYTES = 512;  // an atom: [32 rows][4 row groups][4 blocks] of e4m3 scales

// ------------------------------------------------------------------------------------------------ producer
// 【注】producer 和 MMA warp 的时间戳编号：本指令所有 stage 都已发出。
constexpr int TS_ISSUED = 1;  // the producer's and the MMA warp's timestamp: the instruction's stages all issued
// 【注】produce_gemv：由 warp W_PROD（整个 warp 调用，但只有 elect_one 选出的一个 lane 真正发 TMA）执行。
// 【注】按 StageOrder 规定的顺序遍历本指令的每个 stage，把该 stage 的权重 tile（及 NVFP4 scale）用 TMA 搬进 ring 的下一个槽。
// 【注】它从不等待数据依赖（权重是常量），只等 ring 槽空出来，所以权重流可以远远跑在计算前面。cc 是 producer 自己的 ring 位置。
// Warp W_PROD: the instruction's weight tiles into the ring, waiting only for free slots.
__device__ __forceinline__ void produce_gemv(const Instr& in, const GemvDesc& d, const Smem& sm, RingPos& cc, const Trace& tr) {
  // 【注】本 stage 要到达的总字节数：A 16 KB，NVFP4 再加 128 行 × 16 字节的 scale。
  const bool is_fp4 = d.kind == KIND_NVFP4;
  const uint32_t bytes = A_BYTES + (is_fp4 ? SFA_BYTES : 0u);
  // 【注】d.tmap 是主机建好的 CUtensorMap（TMA 描述符）的全局地址：权重视为 uint8 [rows][row_bytes] 的 2D 张量，方块 128 字节 × 128 行，SW128。
  const void* tmap = reinterpret_cast<const void*>(d.tmap);
  // 【注】StageOrder 把 [r0, r1) 重排为：开头的不完整 tile、结尾的不完整 tile、中间的完整 tile（理由见 dk_layout.cuh），所有角色都用同一顺序。
  const StageOrder ord(in);
  for (uint32_t k = 0; k < ord.len(); k++) {
    // 【注】st → (mt = 第几个 M tile, kc = 第几个 K chunk)。
    const auto [mt, kc] = stage_at(in, ord.at(k));
    // 【注】记录进度：正在处理第 k 个 stage。
    if (elect_one()) tr.at(k);
    // 【注】ring 已绕过一圈（发过 ≥ NSTAGE 个）才需要等：等这个槽上一次使用的 MMA 完成。parity 取 phase ^ 1 = "上一相位"。
    if (cc.n >= NSTAGE) mbar_wait(&sm.empty[cc.slot], cc.phase ^ 1);
    if (elect_one()) {
      // 【注】expect_tx：本线程对 full 屏障 arrive 一次，并登记"还要等 bytes 字节到达"；TMA 每到达一批字节就扣减，扣完且 arrive 数满时该相位完成。
      uint64_t* bar = &sm.full[cc.slot];
      mbar_expect_tx(bar, bytes);
      uint8_t* dst = sm.stages + cc.slot * STAGE_STRIDE;
      // 【注】L2 evict-first 策略：权重每步只读一次，标记为优先淘汰，免得把会复用的小数据（norm 权重、累加器、计数器等）挤出 L2。
      const uint64_t pol = l2_evict_first();
      // 【注】paired：一个 M tile 由 64 行 gate + 64 行 up（同一批输出）拼成，给 E_SILU 用。注意 nvfp4 的 schedule.py 打包描述符时 paired 恒为 0、kind 恒为 KIND_NVFP4，
      // 【注】gate_up 的配对在 weights.py 的行重排里完成，所以本格式下这条分支不走（且它不搬 scale）。
      if (d.paired) {  // an M tile is 64 gate rows and the 64 up rows of the same outputs
        // 【注】TMA 坐标 {x = K 方向字节偏移, y = 行号}：gate 的 64 行。
        tma_load_2d_pol(dst, tmap, kc * CHUNK, mt * (TILE_M / 2), bar, pol);
        // 【注】up 的 64 行在权重后半部分（d.rows / 2 起），放到槽内 A 的后半 8 KB。
        tma_load_2d_pol(dst + A_BYTES / 2, tmap, kc * CHUNK, d.rows / 2 + mt * (TILE_M / 2), bar, pol);
      } else {
        // 【注】普通情况：一次搬 128 行 × 128 字节。
        tma_load_2d_pol(dst, tmap, kc * CHUNK, mt * TILE_M, bar, pol);
        if (is_fp4) {  // the 128 rows' scale atoms of this chunk's 4 k-steps (vLLM's swizzled layout)
          // 【注】定位这个 chunk 的 scale：atom 下标 = mt * (K/64) + kc * KSTEPS（一个 chunk = 256 个 K 值 = 4 个 atom），每个 atom 512 字节，连续 4 个 atom = SFA_BYTES = 2 KB。
          const uint8_t* sf =
              reinterpret_cast<const uint8_t*>(d.sf) + ((size_t)mt * (d.K / SF_ATOM_K) + kc * KSTEPS) * SF_ATOM_BYTES;
          // 【注】非张量的 bulk 拷贝（cp.async.bulk），同样把完成字节记到同一个 full 屏障上。
          bulk_g2s_pol(dst + A_BYTES, sf, SFA_BYTES, bar, pol);
        }
      }
    }
    // 【注】整个 warp 重新汇合（只有一个 lane 走了上面的分支）。
    __syncwarp();
    // 【注】ring 位置前进一格（槽号 +1，绕回时 phase 翻转）。
    cc.next(NSTAGE);
    // 【注】公布已发出的 stage 数，供 pace() 使用。
    *sm.prod_n = cc.n;
  }
  if (elect_one()) tr.stamp(TS_ISSUED);
}

// 【注】pace：解决 parity 等待的歧义。mbarrier 的 parity 等待只看相位奇偶，分不清"第 k 相位"和"第 k-2 相位"。
// 【注】worker 这类会跳过别的 op 的 stage 的角色，可能在 producer 还没发到某个 ring 位置时就去等它的 empty 屏障，此时屏障可能落后好几个相位。
// 【注】解决办法：先自旋直到 producer 已发出 ring_pos 这个位置（producer 发它之前自己等过上一轮的 empty，所以这时屏障最多差一个相位），再做 parity 等待。
// A role that skips other ops' stages can reach a slot's barrier several phases early, where a parity wait cannot
// tell phase k from k - 2: it first waits until the producer has issued ring position `ring_pos` (its own empty wait
// orders it).
__device__ __forceinline__ void pace(const Smem& sm, uint32_t ring_pos) {
  constexpr uint32_t ISSUE_POLL_NS = 32;  // the poll interval on the producer's issued count
  // 【注】__nanosleep 让出发射槽，避免空转抢占其它 warp。
  while (*sm.prod_n <= ring_pos) __nanosleep(ISSUE_POLL_NS);
}

// 【注】wait_ring_drained：B 缓冲可以被重新使用的条件 = MMA 已经提交完到目前为止 ring 里最后一个 stage（位置 cc.n - 1）。
// 【注】tcgen05.commit 按发出顺序完成，所以最后一个 stage 的 empty 完成意味着之前所有 MMA（包括读旧 B 的那些）都完成了。由 worker 的 0 号线程调用。
// The B buffer free for another use: the MMA has committed the ring's last stage so far (position cc.n - 1; commits
// complete in order). Once the producer has issued it, that slot's previous use is consumed: the parity is unambiguous.
__device__ __forceinline__ void wait_ring_drained(const Smem& sm, const RingPos& cc) {
  if (cc.n == 0) return;
  // 【注】cc 是调用者（worker）记录的 ring 位置：它每处理完一条 GEMV 指令就前进该指令的 stage 数，与 producer/MMA 保持同步计数。
  const uint32_t last_pos = cc.n - 1;
  pace(sm, last_pos);
  // 【注】槽号 = 位置 % NSTAGE，相位奇偶 = (位置 / NSTAGE) & 1。
  mbar_wait(&sm.empty[last_pos % NSTAGE], (last_pos / NSTAGE) & 1);
}

// 【注】BSlots：MMA warp（MmaRole）记录每个 B chunk 槽屏障（bbar[j]）当前相位的位图，第 j 位每被一条 op 构建一次就翻转。
// 【注】因为 worker 必须等 MMA 用完上一次的 B（wait_ring_drained）才会重建同一个槽，所以屏障不可能领先两个相位，parity 等待无歧义。
// the phases of the B slots' barriers a role waits on: bit j flips with every op that builds slot j (its slots b_slot0
// .. + b_slots(in) - 1). Each use of a slot is built after the MMAs of its previous use: never two phases early.
struct BSlots {
  uint64_t bits = 0;
  // 【注】取第 j 位作为等待用的 parity。
  __device__ __forceinline__ uint32_t phase_of(uint32_t j) const { return (uint32_t)(bits >> j) & 1u; }
  // 【注】把 [slot0, slot0 + n) 这 n 位一起翻转：构造低 n 位全 1 的掩码再左移 slot0；n ≥ 64 时 (1ull << 64) 是未定义行为，所以单独用 ~0。
  __device__ __forceinline__ void flip(uint32_t slot0, uint32_t n) {
    bits ^= (n >= 64 ? ~0ull : (1ull << n) - 1) << slot0;
  }
};
static_assert(BBUF_CHUNKS <= 64, "BSlots bits");
// 【注】b_slots：本指令实际用到的不同 K chunk 数 = min(band 宽度 kbw, stage 数)。stage 数少于 kbw 时只用到其中一部分 chunk。
// the distinct K chunks of a GEMV instruction's range: its B slots
__device__ __forceinline__ uint32_t b_slots(const Instr& in) { return min((uint32_t)in.kbw, in.r1 - in.r0); }

// ------------------------------------------------------------------------------------------------ MMA issuer
// 【注】mma_gemv：由 warp W_MMA 执行（每次发射只用一个 lane）。
// 【注】把本指令的 stage 按"segment"分组：一个 segment = 同一个 M tile 的连续若干 stage，累加到同一个 TMEM 累加器缓冲（seg 记录用哪个缓冲）。
// 【注】每个 stage 的 MMA 完成后 commit 到 empty[槽]（释放权重槽）；整个 segment 完成后 commit 到 dfull[缓冲]（把累加器交给 epilogue）。
// 【注】KIND 是模板参数：NVFP4（e2m1 × e2m1，带块 scale）或 BF16。
// Warp W_MMA: per M-tile segment of the instruction, its stages' MMAs into one accumulator buffer (seg); each stage's
// commit frees its ring slot, the segment's commit hands the accumulator to the epilogue. bs: the B slots' phases.
template <int KIND>
__device__ __forceinline__ void mma_gemv(const Instr& in, const GemvDesc& d, const Smem& sm, RingPos& cc, RingPos& seg,
                                         BSlots& bs, const Trace& tr) {
  // 【注】idesc：tcgen05.mma 的 32 位"指令描述符"，编码数据类型、M=128、N=d.n 等（见 dk_layout.cuh idesc_*）。
  const uint32_t idesc = KIND == KIND_NVFP4 ? idesc_nvf4(d.n) : idesc_bf16(d.n);
  // the descriptors of ring slot 0 and of the first B tile (16-byte units: + a slot's / a tile's size): the range's
  // chunk tiles from d.b_off in slot order (B_FP4, the LM head: the whole operand, in K order)
  // 【注】a0/b0：shared memory 矩阵描述符（sw128_desc）。描述符的低 14 位是起始地址（以 16 字节为单位），所以"指向下一个槽/tile"只需在描述符上加 字节数 >> 4。
  const uint64_t a0 = sw128_desc(sm.stages);
  const uint64_t b0 = sw128_desc(sm.bbuf + d.b_off);
  // 【注】A_STEP：相邻 ring 槽相差的 16 字节单位数。
  constexpr uint32_t A_STEP = STAGE_STRIDE >> 4;
  // 【注】b_step：B 缓冲里相邻 chunk tile 相差 n 行 × 128 字节。
  const uint32_t b_step = (d.n * CHUNK) >> 4;
  // 【注】B_FP4（LM head）：B 缓冲里是 OP_QUANT 做好的整份操作数，按绝对 K chunk 下标排；其它情况按 B 槽号排。
  const bool is_whole_operand = d.bsrc == B_FP4;
  // 【注】B 的 scale 在 B 缓冲的 sfb_off 处，分两个"平面"（plane），见 dk_layout.cuh 的 sfb_pos。
  const uint8_t* sfb0 = sm.bbuf + d.sfb_off;  // the B scales' first plane
  // 【注】TMEM scale 槽内的列布局：权重 scale 每个 k-step 占 4 列（一个 atom = 32 行 × 16 字节，被 warpx4 拷贝成每个 lane 象限 4 列）。
  constexpr uint32_t SFA_KSTEP_COLS = 4;  // a scale slot's TMEM columns per k-step of the weight scales
  // 【注】B scale 每个 k-step 占 2 列（MMA 只在偶数列读 B scale）。
  constexpr uint32_t SFB_KSTEP_COLS = 2;  // and of the B scales
  // 【注】第二个 B scale 平面（k-step 2、3）放在第一个之后 4 列。
  constexpr uint32_t SFB_PLANE_COLS = 4;  // the second B scale plane's columns past the first's (k-steps 2, 3)
  const StageOrder ord(in);
  for (uint32_t k = 0; k < ord.len();) {
    // 【注】st：这一个 segment 的第一个 stage；n：segment 长度（不跨 tile，也不跨 StageOrder 的三段之一）。
    const uint32_t st = ord.at(k), n = ord.seg(k, in.kbw);  // this segment's stages (one M tile)
    // 【注】累加器缓冲双缓冲：用过 N_ACC 次以后要等 epilogue 把这个缓冲读完（dempty 的上一相位）。
    if (seg.n >= N_ACC) mbar_wait(&sm.dempty[seg.slot], seg.phase ^ 1);
    // 【注】tcgen05.fence::after_thread_sync：把前面的同步（mbarrier 等待）和后面的 tcgen05 操作排好序，tcgen05 指令是异步的，需要这种显式 fence。
    tc_fence_after();
    // 【注】本 segment 的累加器在 TMEM 里的列起点：每个缓冲 T_ACC = 16 列。
    const uint32_t t_d = sm.tmem + seg.slot * T_ACC;
    // 【注】j：本 stage 用 B 的哪个槽；kc：本 stage 的 K chunk。之后每个 stage 都 +1。
    uint32_t j = b_slot(in, st), kc = stage_at(in, st).kc;  // the next stage's B slot and K chunk (+ 1 per stage)
    for (uint32_t i = 0; i < n;) {
      // 【注】内层循环：整个 warp 一起等下一个 stage 就绪（A 到了 + 该 chunk 的 B 造好了），然后一个 lane 连续发射它以及"屏障已经完成的"后续 stage（不再整 warp 等待）。
      // 【注】这样在 B 刚造好、很多 stage 同时就绪时可以一口气追上，因为整 warp 每 stage 一次等待比张量核还慢。
      // a warp-wide wait for the next stage, then one lane issues it and every following stage whose barriers have
      // completed, in one run (the catch-up once B is built: a warp-wide wait per stage is slower than the tensor pipe)
      if (elect_one()) tr.at(k + i);
      // 【注】等权重到达（full 屏障当前相位）。
      mbar_wait(&sm.full[cc.slot], cc.phase);
      // 【注】等这个 chunk 的 B 被 8 个 worker warp 全部写好（bbar 屏障，相位来自 bs）。
      mbar_wait(&sm.bbar[d.b_slot0 + j], bs.phase_of(d.b_slot0 + j));
      tc_fence_after();
      uint32_t run = 0;
      if (elect_one()) {
        // 【注】r/jj/kk：发射 lane 本地的 ring 位置、B 槽号、K chunk，用于连续发射。
        RingPos r = cc;
        uint32_t jj = j, kk = kc;
        bool is_next_ready;
        do {
          // 【注】第二个及以后的 stage 是用 mbar_test 判定就绪的，也要补一次 fence。
          if (run) tc_fence_after();
          const uint32_t pos = is_whole_operand ? kk : jj;  // the stage's B chunk position
          // 【注】ad/bd：本 stage 的 A、B 描述符。
          const uint64_t ad = a0 + r.slot * A_STEP, bd = b0 + pos * b_step;
          // 【注】ss：本 stage 的 TMEM scale 槽（共 N_SC = 2 个，按 stage 序号交替）。
          const uint32_t ss = sm.tmem + T_SC + (r.n % N_SC) * SC_COLS;  // the stage's scale slot
          // 【注】tcgen05.cp 与 tcgen05.mma 由同一线程发出、按发出顺序执行，所以先 cp scale 再发 MMA 是安全的；下下个 stage 才会覆盖同一个 scale 槽，那时本 stage 的 MMA 已经排在前面。
          // NVFP4: the stage's scales into its TMEM scale slot right before its MMAs (tcgen05.cp of the weight-scale
          // atoms in its ring slot and of the B scales of its chunk), executed in order with them
          if (KIND == KIND_NVFP4) {
            // 【注】at：ring 槽里 A 之后的 4 个权重 scale atom。
            const uint8_t* at = sm.stages + r.slot * STAGE_STRIDE + A_BYTES;
            // 【注】sb：本 chunk 位置的 B scale（第一平面），每个 chunk 占 n 行 × SFB_ROW 字节。
            const uint8_t* sb = sfb0 + pos * (d.n * SFB_ROW);
            // 【注】每个 k-step 一个 atom：32 行 × 16 字节 → 每个 lane 象限 4 列（warpx4 把同样 32 行复制到 4 个象限，MMA 第 q 个数据通路读第 q 列，正好对上 vLLM 的 [32][4 行组][4 块] 布局）。
#pragma unroll
            for (uint32_t q = 0; q < KSTEPS; q++)
              tc_cp_32x128b_x4(ss + SFA_KSTEP_COLS * q, sf_desc(at + SF_ATOM_BYTES * q));
            // 【注】B scale 也按 32 行 × 16 字节一次拷贝；只有前 n（≤ 16）行有效，多读的行落在后面的 chunk 或平面末尾的 SFB_SLACK 余量里，MMA 不会用到。
            tc_cp_32x128b_x4(ss + SC_SFB, sf_desc(sb));  // k-steps 0, 1 at columns + 0, + 2
            tc_cp_32x128b_x4(ss + SC_SFB + SFB_PLANE_COLS, sf_desc(sb + d.sfb_plane));  // k-steps 2, 3 at + 4, + 6
          }
          // 【注】每个 stage 128 字节 K = 4 条 MMA，每条吃 32 字节 K（NVFP4 = 64 个值，BF16 = 16 个值）。
#pragma unroll
          for (uint32_t q = 0; q < KSTEPS; q++) {
            // 【注】accum = 0 表示覆盖写 D（不累加），只在 segment 的第一条 MMA 用，这样不需要先把 TMEM 清零。
            const uint32_t accum = (i + run > 0 || q > 0) ? 1u : 0u;
            // 【注】在 SW128 的 K-major tile 里沿 K 前进 32 字节，只需把描述符起始地址加 2（16 字节单位）；swizzle 由硬件按绝对地址位计算，所以这种"在 128 字节行内偏移"是成立的。
            const uint64_t step = 2 * q;  // 32 bytes in the descriptor's 16-byte units
            if (KIND == KIND_NVFP4)
              // 【注】NVFP4 块缩放 MMA：D[128 × n] (+)= (A 的 e2m1 × A scale) · (B 的 e2m1 × B scale)ᵀ，scale 地址是 TMEM 列。
              tc_mma_nvf4(t_d, ad + step, bd + step, idesc, accum, ss + SFA_KSTEP_COLS * q,
                          ss + SC_SFB + SFB_KSTEP_COLS * q);
            else tc_mma_bf16(t_d, ad + step, bd + step, idesc, accum);
          }
          // 【注】本 stage 的 MMA 完成后让 empty[槽] 到达一次：producer 就可以复用这个槽。
          tc_commit(&sm.empty[r.slot]);
          r.next(NSTAGE);
          // 【注】B 槽号循环 +1（band 内 chunk 绕回）。
          jj = jj + 1 == in.kbw ? 0 : jj + 1;
          kk++;
          run++;
          // 【注】看下一个 stage 是否已就绪（非阻塞 test_wait）：B 造好且 A 到了才继续连发。
          is_next_ready = i + run < n && mbar_test(&sm.bbar[d.b_slot0 + jj], bs.phase_of(d.b_slot0 + jj)) &&
                          mbar_test(&sm.full[r.slot], r.phase);
        } while (is_next_ready);
      }
      // 【注】只有发射 lane 的 run 非 0：ballot 找出这个 lane，shuffle 把它的 run 广播给全 warp，所有 lane 一起推进状态。
      run = __shfl_sync(0xffffffffu, run, __ffs(__ballot_sync(0xffffffffu, run != 0)) - 1);  // (the issuing lane's)
      // 【注】cc 前进 run 个 ring 位置（可能跨越多个相位翻转）。
      cc.advance(run, NSTAGE);
      j = (j + run) % in.kbw;
      kc += run;
      i += run;
    }
    // 【注】segment 结束：commit 到 dfull，等前面所有 MMA 完成后 epilogue 就能读这个累加器。
    if (elect_one()) tc_commit(&sm.dfull[seg.slot]);
    __syncwarp();
    // 【注】下一个 segment 用另一个累加器缓冲。
    seg.next(N_ACC);
    k += n;
  }
  // 【注】本指令用过的 B 槽，相位位翻转，供下一次使用。
  bs.flip(d.b_slot0, b_slots(in));
  if (elect_one()) tr.stamp(TS_ISSUED);
}

// ------------------------------------------------------------------------------------------------ epilogue
// 【注】acc_slots<N>：一个 tile 在全局累加器里最多有几个"槽"（每槽 128 行 × N 个 fp32）。finisher 每行最多持有 64 个 fp32，所以 N=8 时 8 个槽，N=16 时 4 个。
// a tile's accumulator slots at most
template <int N>
__host__ __device__ constexpr uint32_t acc_slots() {
  constexpr int ACC_FLOATS = 64;  // fp32 slot values a finisher holds per row (schedule.py ACC_FLOATS)
  return ACC_FLOATS / N;
}
// 【注】PartSlot：一个 split-K part 在它的 tile 里的位置：tile 共几个 part、用了几个累加器槽、本 part 写哪个槽。
// a split-K part's place in its tile: the tile's parts, its accumulator slots in use, the part's slot
struct PartSlot {
  uint32_t parts, slots, slot;
};
// 【注】part_slot：从描述符的 tile_parts 表查本 part 的信息（在累加器就绪之前提前读，隐藏延迟）。
// 【注】pieces 型 op：Instr.slot 直接就是槽号；bands 型 op：Instr.slot 带 BAND_SLOT 标志，里面编码 band 号与 band 数，真正的槽号要查 tile 计数表之后的 slot 表。
// The part's place in tile mt (loaded ahead: before the segment's accumulator is ready); a band op's slot from the
// table after the tile counts, by the part's band and whether it starts mid-tile.
__device__ __forceinline__ PartSlot part_slot(const GemvDesc& d, const Instr& in, uint32_t mt) {
  constexpr uint32_t TAB_PARTS_MASK = 0xFFu;  // a tile_parts entry: the tile's split-K parts,
  constexpr uint32_t TAB_SLOTS_SHIFT = 8;     // then its accumulator slots in use
  constexpr uint32_t BAND_MASK = 0xFFu;       // a band op's Instr::slot: its band,
  constexpr uint32_t BAND_NB_SHIFT = 8;       // then the band count
  constexpr uint32_t BAND_NB_MASK = 0x7Fu;    // its bits (BAND_SLOT above them)
  // 【注】tile_parts 前 mtiles 个 uint16：低 8 位 = 该 tile 的 part 数，高 8 位 = 用到的槽数。
  const uint32_t tab = reinterpret_cast<const uint16_t*>(d.tile_parts)[mt];
  uint32_t slot = in.slot;
  // 【注】band op：slot 表 uint8 [mtiles][bands][2]，最后一维 j = 本 part 是否从 tile 中间开始（本 SM 的 stage 区间起点在 tile 首 stage 之后）。
  // 【注】schedule.py 按 band 顺序给同一 tile 的 part 编号，每两个 part 共用一个槽。
  if (slot & BAND_SLOT) {
    // 【注】j = (max(r0, tile 起点) > tile 起点)：本 SM 的区间是否在这个 tile 的中途开始。
    const uint32_t nb = (slot >> BAND_NB_SHIFT) & BAND_NB_MASK, b = slot & BAND_MASK,
                   j = max(in.r0, mt * in.kbw) > mt * in.kbw;
    // 【注】跳过前面 2 * mtiles 字节（uint16 表）。
    slot = reinterpret_cast<const uint8_t*>(d.tile_parts)[2 * d.mtiles + (mt * nb + b) * 2 + j];
  }
  return {tab & TAB_PARTS_MASK, tab >> TAB_SLOTS_SHIFT, slot};
}
// 【注】reduce_part：split-K 归约的核心，由 epilogue warpgroup 的 128 个线程执行（线程 ept 对应 tile 的第 ept 行，v 是这一行 N 个 token 的部分和）。
// 【注】确定性设计：每个槽最多被两个 part 加（0 + a + b 与 0 + b + a 在 fp32 下结果相同），finisher 再按槽号固定顺序相加，
// 【注】所以无论各 SM 谁先谁后到达，最终和都是逐位一致的。返回 true 表示本 part 是 tile 的最后一个（finisher），此时 v 已换成完整和；槽与计数器都被清回 0，供下次 launch 用。
// The tile's split-K part (this thread's row, N columns) added into its accumulator slot (at most two parts a slot: 0 +
// a + b in either order); true on the part that completes the tile, its v then the slots summed in slot order (the same
// sums whichever part came last); the slots and the counter are left zeroed.
template <int N>
__device__ __forceinline__ bool reduce_part(const GemvDesc& d, const PartSlot& ps, uint32_t mt, int ept, float (&v)[N],
                                            const Smem& sm) {
  const uint32_t parts = ps.parts, slots = ps.slots;
  // 【注】只有一个 part（这个 SM 算了整个 K）：不用全局累加，v 已是完整和。
  if (parts <= 1) return true;
  // 【注】一个槽的 float 数 = 128 行 × N。
  constexpr size_t SLOT = TILE_M * N;  // (floats)
  // 【注】全局累加器布局 [mtiles][acc_slots][128 行][N]；acc 指向本 tile、第 0 槽、本线程这一行。
  float* acc = reinterpret_cast<float*>(d.acc) + (size_t)mt * acc_slots<N>() * SLOT + (size_t)ept * N;
  float* slot_acc = acc + ps.slot * SLOT;
  // 【注】red.global.add.v4.f32：一次原子加 4 个 fp32，不取回旧值（比 atomicAdd 便宜）。
#pragma unroll
  for (int i = 0; i < N; i += 4) red_add_v4(slot_acc + i, v[i], v[i + 1], v[i + 2], v[i + 3]);
  // 【注】epilogue 128 线程的具名 barrier：保证本 CTA 所有线程的原子加都已发出，再由 0 号线程去数到达。
  named_sync(BAR_EPI, NEPI);
  if (ept == 0) {
    // 【注】tile_ctr[mt]：这个 tile 已到达的 part 数。
    uint32_t* ctr = reinterpret_cast<uint32_t*>(d.tile_ctr) + mt;
    // 【注】acq_rel 原子加取回旧值：旧值 == parts - 1 说明我是最后一个。release 让本 CTA 之前的累加（经 bar.sync 排序）对后来者可见；acquire 让我看到之前所有 part 的累加。
    const bool is_last_part = atom_add_acq_rel(ctr, 1) == parts - 1;
    // 【注】最后一个 part 负责把计数器清零（本次 launch 内不会再有人碰它）。
    if (is_last_part) *ctr = 0;  // (no other part touches it again in this launch)
    // 【注】通过 shared memory 把"是否最后一个"广播给 128 个线程。
    *sm.eflag = is_last_part;
  }
  named_sync(BAR_EPI, NEPI);
  // 【注】volatile 读，强制从 shared memory 取最新值。不是最后一个就到此为止。
  if (!*reinterpret_cast<volatile uint32_t*>(sm.eflag)) return false;
  // 【注】finisher：按槽号顺序把所有槽加起来，每次同时加载 GROUP_VALUES 个值（受寄存器数限制，避免溢出到 local memory）。
  // the slots summed in slot order, a group of GROUP_VALUES values per row in flight at once
  constexpr int GROUP_VALUES = 16;  // a row's values in flight at once (the registers' limit: no spills)
  // 【注】G：一次并行处理几个槽（N=8 时 2 个，N=16 时 1 个）。
  constexpr uint32_t G = GROUP_VALUES / N;
  float4 t[N / 4];
  // 【注】槽数 slots 是运行期值，但循环上界用编译期常量 acc_slots<N>()，让循环完全展开、数组留在寄存器里；越界的槽用 if 跳过。
#pragma unroll
  for (uint32_t k0 = 0; k0 < acc_slots<N>(); k0 += G) {
    if (k0 >= slots) break;
    float4 g[G][N / 4];
#pragma unroll
    for (uint32_t k = 0; k < G; k++)
#pragma unroll
      for (int i = 0; i < N / 4; i++)
        // 【注】__ldcg：只经 L2 读（绕过 L1），因为这些值刚被其它 SM 的原子加改过，L1 里可能是旧的。
        if (k0 + k < slots) g[k][i] = __ldcg(reinterpret_cast<const float4*>(acc + (k0 + k) * SLOT) + i);
#pragma unroll
    for (uint32_t k = 0; k < G; k++)
#pragma unroll
      for (int i = 0; i < N / 4; i++) {
        // 【注】第 0 槽直接赋值，之后按顺序累加：固定的求和顺序 = 确定性。
        if (k0 + k == 0) t[i] = g[k][i];
        else if (k0 + k < slots) t[i].x += g[k][i].x, t[i].y += g[k][i].y, t[i].z += g[k][i].z, t[i].w += g[k][i].w;
      }
  }
  // 【注】float4 拆回 v[]。
#pragma unroll
  for (int i = 0; i < N / 4; i++)
    v[4 * i] = t[i].x, v[4 * i + 1] = t[i].y, v[4 * i + 2] = t[i].z, v[4 * i + 3] = t[i].w;
  // 【注】把用过的槽写回 0（__stcg：写到 L2），下次 launch 的原子加从 0 开始。
#pragma unroll
  for (uint32_t k = 0; k < acc_slots<N>(); k++)
#pragma unroll
    for (int i = 0; i < N / 4; i++)
      if (k < slots) __stcg(reinterpret_cast<float4*>(acc + k * SLOT) + i, make_float4(0.f, 0.f, 0.f, 0.f));
  return true;
}

// 【注】load_acc：epilogue 线程从 TMEM 读自己这一行的累加器。epilogue warp q（W_EPI0 + q）只能访问 TMEM 的 lane 象限 q（lane 32q..32q+31），
// 【注】MMA 的 D 在 TMEM 里是 lane = 输出行、列 = token，所以线程 ept 正好读到第 ept 行的 N 个值。
// this thread's accumulator row of buffer `slot` (N columns)
template <int N>
__device__ __forceinline__ void load_acc(const Smem& sm, uint32_t slot, float (&v)[N]) {
  float h[8];
  // 【注】tcgen05.ld 32x32b.x8：每个线程读自己 lane 的连续 8 列（8 个 token 的 fp32）。
  tc_ld8(sm.tmem + slot * T_ACC, h);
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = h[i];
  // 【注】N = 16 时再读后 8 列；(8 + i) % N 只是让 N = 8 时这段死代码的下标也合法。
  if (N > 8) {
    tc_ld8(sm.tmem + slot * T_ACC + 8, h);
#pragma unroll
    for (int i = 0; i < 8; i++) v[(8 + i) % N] = h[i];
  }
}

}  // namespace dk
