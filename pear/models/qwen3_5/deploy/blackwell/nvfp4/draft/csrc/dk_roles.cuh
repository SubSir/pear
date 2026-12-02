// 【注】本文件是 draft megakernel 的"角色层"：每个 warp 角色（BaseRole / ProdRole / MmaRole / EpiRole / WrkRole）一次处理一条指令的逻辑，
// 【注】以及 worker 执行的各个 op（PREP、GEMV 的 B 操作数构造、ATTN、QUANT、SELECT）和 epilogue 的 GEMV 收尾。
// 【注】它被两处使用：独立的 dk_kernel.cu（每个角色一个循环），以及 target 的 nvfp4/csrc/megakernel.cu（"fused draft"：在 verify 的指令之后，
// 【注】同一次 launch 内用同样的角色结构继续执行 draft 的指令，共用 ring / TMEM / B 缓冲 / 屏障，op code 从 DK_OP_BASE=32 起编号）。
// 【注】DFlash 2 draft 一次提议的计算流程（op 顺序由 proposal.py 的 build 决定）：
// 【注】1) fc：target 5 个层的 aux hidden（本步已提交 token，≤ 8 行，拼成 5×5120 维）× fc 权重 → 上下文行 ctx（每 token 5120 维）。
// 【注】2) PREP：query 块 8 个 token = [anchor（上一步最后接受/采样的 token）, mask×7]，取其 embedding 作为第 0 层输入，并算 1/rms。
// 【注】3) 每层（DFlash 2 draft 共 5 层，层数取自权重）：
// 【注】a_kp：RMSNorm(x) × kernel projection → 每 token 的卷积系数（2 side × 2 tap × 320 组）；
// 【注】qkv：B 的 0-7 行 = 对 RMSNorm(x) 做 side-0 分组卷积（query 块），8-15 行 = hidden_norm(ctx)（已提交 token）→ q/k/v；
// 【注】ATTN：已提交 token 的 K/V 写进 draft KV cache；query 块对滑动窗口内的 cache + 块内 key 做注意力；
// 【注】o：attention 输出 × o_proj，再做 side-1 卷积并加残差 → x2；
// 【注】m_kp / gate_up / down：MLP 同理（side-0 卷积 → gate_up → silu*up → down → side-1 卷积 + 残差）→ x3。
// 【注】4) QUANT + sel_proj + lm_head：最终 norm 取位置 1..7 → LM head 的 logits（各 SM 的 top-16）和 selector 的 hidden projection。
// 【注】5) SELECT：合并 top-16 候选、selector 打分、Gumbel-max walk → 7 个 draft token 和稀疏 draft logits（dk_select.cuh）。
// The draft proposal's device code as the roles run it per instruction: the workers' ops (B operands, the attention,
// PREP, QUANT, SELECT), warpgroup 0's base taps, the epilogue, the producer / MMA (dk_gemv.cuh); the standalone kernel
// (dk_kernel.cu) and a host kernel (the verify megakernel, csrc/megakernel.cu) run the draft through the same roles.
#pragma once
// 【注】dk_operand.cuh：B 操作数（激活）的 NVFP4 构造；dk_attention.cuh（common 目录，bf16 版 draft 的 dk_roles.cuh 也包含它）：draft 注意力；dk_select.cuh：候选与 selector。
#include "dk_operand.cuh"
#include "../../../common/csrc/dk_attention.cuh"
#include "dk_select.cuh"

namespace dk {

// 【注】编译期检查：这些 op 的临时 shared 空间都能放进 B 缓冲（因为 GEMV 之间 B 缓冲是空闲的，被复用为草稿区）。
static_assert(ATT_SMEM <= BBUF_BYTES, "the attention's scratch in the B buffer");
// 【注】GemvDesc 与 AttnDesc（以及 SelectDesc）同为 256 字节，所以能放在同一张描述符表里用 in.desc 索引。
static_assert(sizeof(GemvDesc) == sizeof(AttnDesc), "descriptors share a table");
static_assert(SEL_SS_OFF + sizeof(SelectSmem) <= BBUF_BYTES && SEL_SS_OFF % 128 == 0, "the selector's scratch in the B buffer");
// 【注】LM head 的 NVFP4 B 镜像放在 B 缓冲开头，必须在 selector 的 SelectSmem（偏移 SEL_SS_OFF）之下。
static_assert(fp4_image_bytes(HID) <= SEL_SS_OFF, "the LM head's operand below the selector's dry run");
// 【注】selector 先把各 SM 的列表、再把 codebook 行放在 ring 开头（ring 后面紧接 B 缓冲，所有 host 都如此）；两者都不能伸到 SelectSmem。
// the selector's lists, then its rows, from the ring's start (the B buffer follows the ring in every host)
static_assert(SEL_MAX_PARTS * NSTEP * TOPK * 8 <= NSTAGE * STAGE_STRIDE + SEL_SS_OFF &&
              SEL_ROWS * SEL_ROW * 2 + NSTEP * SEL_ROW <= NSTAGE * STAGE_STRIDE + SEL_SS_OFF, "the selector's lists, its rows");
// 【注】B_FP4 时整个 LM head B 操作数（编码 + 缩放）一次放进 B 缓冲。
static_assert(fp4_image_bytes(HID) <= BBUF_BYTES, "the LM head's NVFP4 B operand and its scales");
// 【注】E_LOGITS 借用 epilogue 的交换缓冲放：running 列表 [7][16]、每 warp 的候选列表 [7][4][16]、候选数 [7][4]。
static_assert(NSTEP * TOPK * 8 * (1 + WG_WARPS) + NSTEP * WG_WARPS * 4 <= XCHG_FLOATS * 4,
              "the LM head's running lists in the exchange buffer");

// 【注】本角色在第 ii 条指令上的时间戳地址；剖析关闭（tstamp 为空）或超过 MAX_INSTR 时返回空指针。
// 【注】英文注释：用掩码而不是条件选择得到空指针——两个 lt_mask64 分别检查"tstamp 非空"和"ii-i0 < 64"，任一不满足则地址被清零。
// the role's timestamps of instruction ii (null when off or past MAX_INSTR)
// (null by a mask: no select against zero; a null tstamp gives an address the mask clears)
__device__ __forceinline__ uint64_t* stamps(const DkArgs& a, int role, uint32_t ii, uint32_t i0) {
  // 【注】地址 = tstamp + 8 × (((cta × 5 + role) × 64 + 相对指令号) × 8)。
  const uint64_t p = reinterpret_cast<uint64_t>(a.tstamp) +
                     sizeof(uint64_t) * (((size_t)blockIdx.x * NROLE + role) * (MAX_INSTR + 1) + (ii - i0)) * NSUB;
  const uint64_t stamp_mask =
      lt_mask64(0u, (uint32_t)(a.tstamp != nullptr)) & lt_mask64(ii - i0, (uint32_t)MAX_INSTR + 1);
  return reinterpret_cast<uint64_t*>(p & stamp_mask);
}

// 【注】写本角色的进度字（卡死诊断）：(相对指令号 + 1) << 16 | 指令内的 stage/步号，并在剖析开启时记录起始时间。
// 【注】st.relaxed.gpu：普通原子存储，host 侧或调试器可随时读到。
// the role's progress word: the instruction it is on (relative, + 1) << 16 | its stage / step within it
__device__ __forceinline__ void mark(const DkArgs& a, int role, uint32_t ii, uint32_t i0, uint32_t sub = 0) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(a.progress + blockIdx.x * NROLE + role),
               "r"(((ii - i0 + 1) << PROG_SHIFT) | (sub & PROG_SUB_MASK))
               : "memory");
  if (uint64_t* ts = stamps(a, role, ii, i0)) {
    uint64_t t;
    // 【注】%globaltimer：GPU 全局纳秒计时器（各 SM 一致，可跨 SM 比较时间）。
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    ts[0] = t;
  }
}

// 【注】构造本角色在第 ii 条指令上的 Trace（进度字地址、指令号、时间戳数组）。
__device__ __forceinline__ Trace trace(const DkArgs& a, int role, uint32_t ii, uint32_t i0) {
  return Trace{a.progress + blockIdx.x * NROLE + role, ii - i0 + 1, stamps(a, role, ii, i0)};
}

// 【注】计数器 ctr 在本次 launch 的完成目标：(epoch+1) × 每次 launch 的到达数。计数器从不清零，目标随 epoch 递增。
__device__ __forceinline__ uint32_t ctr_target(const DkArgs& a, uint16_t ctr, uint32_t epoch) {
  return (epoch + 1) * a.ctr_count[ctr];
}

// 【注】把一个 op 的描述符（256 字节，在全局内存）拷一份到 shared，供本角色组的所有线程读。
// 【注】named barrier 概念：named_sync(bar, n) 即 PTX 的 bar.sync，只同步使用同一编号的 n 个线程（例如 256 个 worker 线程用 BAR_WRK），
// 【注】不会阻塞其他角色的 warp；__syncthreads 则是 0 号屏障、整个 CTA。
// 【注】英文注释的原因：本角色自己会写内存，编译器无法证明那些写不影响描述符，于是每次用字段都要重读；全局读可能 L1 不命中。
// A role's copy of its op's descriptor in shared memory (the descriptors are global memory: read again after the
// role's own stores, which the compiler cannot tell apart from them, each read could miss the small L1)
// 【注】t = 本组内线程号，nthreads = 组大小，bar = 该组的具名屏障号。
__device__ __forceinline__ const GemvDesc& local_desc(const GemvDesc& g, GemvDesc& copy, int t, int nthreads, int bar) {
  constexpr int WORDS = sizeof(GemvDesc) / 16;
  // 【注】第一次同步：确保上一个 op 的读者都已读完旧副本，才能覆盖。
  named_sync(bar, nthreads);  // (the previous op's readers are done)
  // 【注】前 16 个线程各拷 16 字节（共 256 字节）；__ldg 走只读缓存。
  if (t < WORDS) reinterpret_cast<uint4*>(&copy)[t] = __ldg(reinterpret_cast<const uint4*>(&g) + t);
  // 【注】第二次同步：副本写完，所有线程才能读。
  named_sync(bar, nthreads);
  return copy;
}

// 【注】---- worker（warp 12-19）执行的 op ----
// ------------------------------------------------------------------------------------------------ workers
// 【注】OP_PREP：SM 0 把平方和缓冲的"下一次 launch 那一半"清零；每个 SM 都计算 query 块的 token id 和 embedding 行的 1/rms
// 【注】（第 0 层的输入 norm），存进 worker 常量 wc。schedule.py 在 fc 之后插入它（每个 SM 一条，tile = SM 号）。
// OP_PREP: CTA 0 zeroes the sums-of-squares buffers' next-launch halves; every CTA computes the query block's ids and
// the 1 / rms of its embedding rows (layer 0's input norm) into its worker constants.
__device__ void op_prep(const Instr& in, const DkArgs& a, WorkerConst& wc, float* red, int pt, uint32_t epoch) {
  // 【注】fused 时：等 host sampler 的计数器（本步 token 已确定）；独立运行时 dep 为空。
  if (in.dep != NO_CTR) {  // (in a host step: its sampler's counter, the step's tokens)
    if (pt == 0) wait_counter(a.counters + in.dep, ctr_target(a, in.dep, epoch));
    named_sync(BAR_WRK, NWT);
  }
  // 【注】平方和缓冲按奇偶分两半：本次 launch 用 epoch&1 那一半，SM 0 把 (epoch+1)&1 那一半清零，下次 launch 直接累加，免去单独的清零 kernel。
  // 【注】下标 = (缓冲号) × 16 + 奇偶 × 8 + token。
  if (in.tile == 0)
    for (uint32_t i = pt; i < a.n_ssq * QB; i += NWT) a.ssq_zero[(i / QB) * 2 * QB + ((epoch + 1) & 1) * QB + i % QB] = 0;
  // 【注】读本步标量（anchor、请求槽等），前 8 个线程写 query 块的 token id：第 0 个是 anchor，其余是 mask token。
  const StepState s = step_state(a);
  if (pt < QB) wc.ids[pt] = query_id(a, s, pt);
  named_sync(BAR_WRK, NWT);
  // 【注】一个 warp 负责一个 token（8 个 warp 正好 8 个 token）：对其 bf16 embedding 行求 fp32 平方和，按编译版 norm 的算法得到 1/rms。
  // one warp per token: the fp32 sum of the bf16 row's squares, 1 / rms as the compiled norm computes it
  const int w = pt >> 5, lane = pt & 31;
  if (w < QB) {
    // 【注】embedding 行指针（每次读 16 字节 = 8 个 bf16）。
    const uint4* row = reinterpret_cast<const uint4*>(a.tab.embed + (size_t)wc.ids[w] * HID);
    float ss = 0.f;
    // 【注】32 个 lane 跨步读 5120/8 = 640 个 16 字节块，用 fma 累加平方。
    for (int i = lane; i < HID / 8; i += 32) {
      const uint4 u = __ldg(row + i);
      const uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        ss = fmaf(bf16lo(uu[j]), bf16lo(uu[j]), ss);
        ss = fmaf(bf16hi(uu[j]), bf16hi(uu[j]), ss);
      }
    }
    // 【注】warp 内求和后，1/rms = rsqrt(ss / 5120 + eps)，除法和 rsqrt 都用与 Triton 一致的 PTX。
    ss = warp_sum(ss);
    if (lane == 0) wc.rstd_emb[w] = rsqrt_tri(div_full(ss, (float)HID) + NORM_EPS);
  }
  named_sync(BAR_WRK, NWT);
}

// 【注】本 op 的 B 行的 1/rms：由产生它的 op 累加的平方和（定点，本次 launch 的奇偶半区）计算，写到 wc.rstd[0..15]。
// the B rows' 1 / rms for this op (from the producing ops' sums of squares, parity of this launch: fixed point)
__device__ __forceinline__ void op_rstd(const GemvDesc& d, WorkerConst& wc, int pt, uint32_t epoch) {
  // 【注】只有前 16 个线程（每个对应一个 B 行）工作。
  if (pt >= NB) return;
  // 【注】qkv 的 8-15 行（上下文行）用 fc 输出的平方和，其余用 x 的平方和。
  const bool is_qkv_ctx = d.bsrc == B_QKV && pt >= QB;
  const long long* ssq = reinterpret_cast<const long long*>(is_qkv_ctx ? d.b[BT_CTX_SSQ] : d.b[BT_SSQ]);
  // 【注】没有平方和（无 norm 的 op），或 8-15 行但不是 qkv，就不需要。
  if (ssq == nullptr || (pt >= QB && !is_qkv_ctx)) return;
  // 【注】__ldcg：绕过 L1 读（数据由其他 SM 刚写出，L1 可能是旧的）。
  const float s = ssq_val(__ldcg(ssq + (epoch & 1) * QB + (pt % QB)));
  // 【注】上下文行模拟 vLLM 的 _C rms_norm（用 IEEE 除法 div.rn），query 行模拟编译版 draft（div.full）——两条路径对齐不同的参考实现。
  // vLLM's _C rms_norm (the committed tokens' hidden_norm) divides with div.rn, the compiled draft with div.full
  wc.rstd[pt] =
      is_qkv_ctx ? rsqrt_tri(__fdiv_rn(s, (float)HID) + NORM_EPS) : rsqrt_tri(div_full(s, (float)HID) + NORM_EPS);
}

// 【注】B 操作数按槽序构造（槽 i = stage r0+i 的 chunk）。worker warp w 负责每个 chunk 的第 w 行，每步两个 chunk（各半个 warp，16 lane）；
// 【注】一个 chunk 的槽屏障在所有 8 个 warp 都写完各自那行后完成。英文注释：循环保持紧凑，因为构造时间受代码大小（取指）影响。
// The B operand's chunks in slot order (slot i: the chunk of stage r0 + i), worker warp w row w of every chunk, two
// chunks per step (a half warp each); a chunk's slot barrier completes once every warp's row is in. Compact loops: a
// build's time follows its code size (instruction fetch).
// 【注】第 i 个槽对应的 K chunk（i 超出范围时夹到最后一个）。
__device__ __forceinline__ uint32_t chunk_kc(const Instr& in, uint32_t nch, uint32_t i) {
  return stage_at(in, in.r0 + min(i, nch - 1)).kc;
}
// 【注】chunk_kc 的循环版：构造时做一次除法，之后每个槽只做一次"旋转"（加一、越界回绕）。
// 【注】range 从 r0 开始，r0 % kbw 是起始 chunk 在 band 内的偏移 rot；第 i 个槽 = kb0 + (rot + i) mod kbw。
// chunk_kc for a loop over the slots: one division at construction, a rotation per slot
struct ChunkSeq {
  uint32_t kb0, rot, kbw, last_slot;
  __device__ __forceinline__ ChunkSeq(const Instr& in, uint32_t nch)
      : kb0(in.kb0), rot(in.r0 % in.kbw), kbw(in.kbw), last_slot(nch - 1) {}
  __device__ __forceinline__ uint32_t at(uint32_t i) const {
    const uint32_t j = rot + min(i, last_slot);
    return kb0 + (j >= kbw ? j - kbw : j);
  }
};
// 【注】本 warp 写完 chunk i0、i0+1 的那一行后通知 MMA：每个 chunk 的屏障要等全部 warp 的行都到齐才算构造完毕。
// 【注】mbarrier 概念：shared memory 中的硬件屏障，初始化时给定到达数（bbar 为 8，即 8 个 worker warp 各一次）；
// 【注】到达数凑齐即完成一个"阶段"、奇偶位翻转，MMA warp 按奇偶等待（BSlots 记录每个槽当前该等哪个奇偶）。
// 【注】英文注释：不用 release 标志，因为 release 会等待在途的加载完成。
// the warp's rows of chunks i0, i0 + 1 (below nch) are in: each ready for the MMA once every warp's is (no fence: a
// release flag would wait for the loads in flight)
__device__ __forceinline__ void rows_done(const GemvDesc& d, const Smem& sm, uint32_t i0, uint32_t nch, int lane) {
  // 【注】proxy fence：让普通写入的 B tile 对 tcgen05.mma（异步代理）可见。
// 【注】（普通线程的 st.shared 属于 generic proxy，tcgen05/TMA 读 shared 走 async proxy，两者之间必须用 fence.proxy.async 建立顺序。）
  fence_async_smem();
  __syncwarp();
  // 【注】lane 0 管 chunk i0，lane 16 管 chunk i0+1（每半个 warp 一个 chunk），在对应的 bbar 上 arrive。
  const uint32_t i = i0 + (lane >> 4);
  if ((lane & (HALF - 1)) == 0 && i < nch) mbar_arrive(&sm.bbar[d.b_slot0 + i]);
}

// 【注】两阶段 GEMV 在 F_XN 模式下的第一阶段：query 行的归一化行由 kernel projection 的 tile 0 那些 SM 写到全局（b[0]），
// 【注】在卷积阶段（finish_operand）、projection 完成后再拷贝，所以第一阶段只需处理 B_QKV 的上下文行。
// The first phase with the kernel projection's normed rows (F_XN: bf16(RMSNorm(x)) of every chunk, b[0], written by
// its first tile's SMs, copied by the conv phase once the projection completes): B_QKV's context rows only.
template <int SRC>
__device__ __forceinline__ void copy_prep(const Instr& in, const GemvDesc& d, const DkArgs& a, const Smem& sm,
                                          WorkerConst& wc, int pt, uint32_t epoch) {
  // 【注】wid = worker warp 号（0..7，也是它负责的 B 行），h = 半 warp 号（0/1，负责第 i0+h 个 chunk），b = 半 warp 内 lane（= chunk 内第 b 个 16 值块）。
  const int wid = pt >> 5, lane = pt & 31;
  const uint32_t h = lane >> 4, b = lane & (HALF - 1), nch = b_slots(in);
  const ChunkSeq cs(in, nch);
  if constexpr (SRC == B_QKV) {
    // 【注】本 warp 的上下文缓存列：TMEM 中按 lane 象限存放，两个 warp 共享一个象限（wid / 4 选择前后两半区域）。
    const uint32_t ctx_col = sm.tmem + T_CTX + (wid / WG_WARPS) * (CTX_STEPS * CTX_WORDS);  // (the warp's half)
    // 【注】第 0 层：现算 hidden_norm(fc 输出) 并量化成 NVFP4，同时缓存进 TMEM；后面的层直接从 TMEM 取（上下文行每层都相同）。
    if (d.layer == 0) {  // computed (hidden_norm of the fc output, quantized) and cached in TMEM
      // 【注】先发出第一步的加载，再在屏障中间计算 1/rms（op_rstd），让加载与计算重叠。
      RowIn c = load_ctx(d, a, cs.at(h), wid, b);
      named_sync(BAR_WRK, NWT);
      op_rstd(d, wc, pt, epoch);
      named_sync(BAR_WRK, NWT);
      const Fp4Q f(d.gs);
      // 【注】wid < n_ctx 的行才有上下文 token，其余行置零。
      const bool has_ctx = (uint32_t)wid < a.step.n_ctx;
      const float r_ctx = wc.rstd[QB + wid];
#pragma unroll 1
      // 【注】每步处理两个 chunk（CPS = 2），同时预取下一步的输入（软件流水）。
      for (uint32_t i0 = 0; i0 < nch; i0 += CPS) {
        const uint32_t i = i0 + h;
        const RowIn cn = load_ctx(d, a, cs.at(i + CPS), wid, b);
        float v[BLK_K];
        // 【注】上下文值 = bf16((ctx × rstd) × hidden_norm 权重)，无 token 的行为 0；随后量化成 16 个 e2m1 + 1 个 e4m3 缩放。
        ctx_values(c, has_ctx, r_ctx, v);
        uint32_t w3[3];
        ChunkOut::quant16(v, f, w3);
        // 【注】3 个字（2 个编码字 + 缩放）写入 TMEM 缓存（第 4 个字为 0）。
        tc_st4_u32(ctx_col + (i0 / CPS) * CTX_WORDS, w3[0], w3[1], w3[2], 0u);
        // 【注】同时写入本 chunk 的 B tile 的第 8+wid 行。
        if (i < nch) ChunkOut(d, sm, i).store(QB + wid, b, w3);
        c = cn;
      }
    // 【注】第 1 层及之后：从 TMEM 缓存读出编码，写入 B tile。
    } else {  // copied from the TMEM cache
#pragma unroll 1
      for (uint32_t i0 = 0; i0 < nch; i0 += CPS) {
        const uint32_t i = i0 + h;
        uint32_t cq[CTX_WORDS];
        tc_ld4_u32(ctx_col + (i0 / CPS) * CTX_WORDS, cq);
        if (i < nch) ChunkOut(d, sm, i).store(QB + wid, b, {cq[0], cq[1], cq[2]});
      }
    }
  }
}

// 【注】两阶段 B 操作数（指令 in 是"下一个"GEMV）的第一阶段：在当前 GEMV 的 B 构造完之后、它的 MMA 运行期间执行。
// 【注】把输入的 RMSNorm 写进暂存区，并把 B_QKV 的上下文行写进 tile。输入及其平方和此时都已完整（前一个 op 等过它们）。
// 【注】aux_seen：本 SM 已确认完成的 aux 计数器，避免重复等待。
// 【注】两阶段的动机：卷积系数要等 kernel projection（上一个 op）全部完成才有，而 norm 部分不依赖它，可以提前做，让大部分 B 构造与上一个 op 重叠。
// the first phase of a two-phase B operand (instruction `in`, the next GEMV), after the previous op's B is built: its
// input's norm into the staging, B_QKV's context rows into the tiles (the input and its sums of squares are complete:
// the previous op waited for them; aux_seen: the aux counter this SM saw complete)
template <int SRC>
__device__ __forceinline__ void prep_operand(const Instr& in, const GemvDesc& d_smem, const DkArgs& a, const Smem& sm,
                                             WorkerConst& wc, int pt, uint32_t epoch, uint16_t& aux_seen) {
  // 【注】把描述符拷进寄存器：若通过 shared 副本读字段，每次内存 clobber 后都会重新加载。
  const GemvDesc dr = d_smem;  // (registers: the shared copy's fields would be reloaded after every memory clobber)
  const GemvDesc& d = dr;
  const int wid = pt >> 5, lane = pt & 31;
  const uint32_t h = lane >> 4, b = lane & (HALF - 1), nch = b_slots(in);
  const ChunkSeq cs(in, nch);
  // 【注】若有第二依赖且尚未确认（例如 qkv 依赖 fc），线程 0 等待计数器，然后所有 worker 屏障同步，此后再读它的输出。
  if (in.aux && in.aux != aux_seen) {  // (every worker's loads of its outputs after thread 0's acquire: the barrier)
    if (pt == 0) wait_counter(a.counters + in.aux - 1, ctr_target(a, (uint16_t)(in.aux - 1), epoch));
    named_sync(BAR_WRK, NWT);
    aux_seen = in.aux;
  }
  // 【注】F_XN：只做上下文行（copy_prep）；query 行留给卷积阶段从全局拷贝。
  if (in.flags & F_XN) return copy_prep<SRC>(in, d, a, sm, wc, pt, epoch);
  // B_QKV's context rows: computed by layer 0 (and cached in TMEM, CTX_WORDS columns per step), copied by the others
  // 【注】B_QKV 的上下文行：第 0 层现算并缓存进 TMEM（每步 4 列），其他层拷贝。
  const bool is_ctx_new = SRC == B_QKV && d.layer == 0;
  // 【注】q = 本 warp 那一行的输入（x 与 norm 权重），c = 上下文输入（仅第 0 层需要）。
  RowIn q = load_prep(d, a, wc, cs.at(h), wid, b), c = q;
  if (is_ctx_new) c = load_ctx(d, a, cs.at(h), wid, b);
  named_sync(BAR_WRK, NWT);
  op_rstd(d, wc, pt, epoch);
  named_sync(BAR_WRK, NWT);
  const Fp4Q f(d.gs);
  // 【注】emb：第 0 层的 x 是 embedding 行；r = 该行 1/rms；r_ctx = 上下文行 1/rms。
  const bool emb = d.xemb, has_ctx = (uint32_t)wid < a.step.n_ctx;
  const float r = row_rstd(emb, wc, wid), r_ctx = wc.rstd[QB + wid];
  const uint32_t ctx_col = sm.tmem + T_CTX + (wid / WG_WARPS) * (CTX_STEPS * CTX_WORDS);  // (this warp's half)
#pragma unroll 1
  // 【注】主循环：每步两个 chunk，预取下一步（qn / cn），当前步做 norm → 写暂存（bf16）→ 处理上下文行。
  for (uint32_t i0 = 0; i0 < nch; i0 += CPS) {
    const uint32_t i = i0 + h;
    const RowIn qn = load_prep(d, a, wc, cs.at(i + CPS), wid, b);
    RowIn cn = qn;
    if (is_ctx_new) cn = load_ctx(d, a, cs.at(i + CPS), wid, b);
    float v[BLK_K];
    // 【注】归一化 16 个值：bf16((x × r) × w)。
    norm16(q, emb, r, v);
    if (i < nch) {
      // 【注】暂存区位置：[chunk i][行 wid][256 个 bf16]，本 lane 写第 b 个 16 值块（32 字节）。这些行在卷积阶段读回。
      uint8_t* stg = sm.bbuf + d.stg_off + (i * QB + wid) * STG_ROW + 32 * b;
      sts128(stg, pack_bf16x8(v)), sts128(stg + 16, pack_bf16x8(v + 8));
    }
    // 【注】B_QKV：第 0 层计算上下文行并写 TMEM 缓存，其他层从缓存读；然后写进 tile 的第 8+wid 行。
    if constexpr (SRC == B_QKV) {
      uint32_t cq[CTX_WORDS] = {0u, 0u, 0u, 0u};
      const uint32_t col = ctx_col + (i0 / CPS) * CTX_WORDS;
      if (is_ctx_new) {
        ctx_values(c, has_ctx, r_ctx, v);
        uint32_t w3[3];
        ChunkOut::quant16(v, f, w3);
        cq[0] = w3[0], cq[1] = w3[1], cq[2] = w3[2];
        tc_st4_u32(col, cq[0], cq[1], cq[2], 0u);
      } else {
        tc_ld4_u32(col, cq);
      }
      if (i < nch) ChunkOut(d, sm, i).store(QB + wid, b, {cq[0], cq[1], cq[2]});
    }
    q = qn;
    c = cn;
  }
}
// 【注】两阶段的第二阶段（卷积系数已就绪）：先把各 chunk 的系数一次性暂存，再对暂存的归一化行做卷积并量化进 tile。
// 【注】base tap 从 TMEM 区域 conv_n % 2 读取（conv_n = 本 SM 到目前为止的两阶段 GEMV 数），读完交还给 warpgroup 0。
// the second phase once the op's coefficients exist: the chunks' coefficients staged at once, then the conv over the
// staged rows, quantized into the tiles; the base taps from TMEM region conv_n % 2 (conv_n: the SM's two-phase GEMVs
// so far), handed back to warpgroup 0 once read
__device__ __forceinline__ void finish_operand(const Instr& in, const GemvDesc& d_smem, const Smem& sm, int pt, uint32_t conv_n,
                                               uint32_t epoch, const Trace& tr) {
  const GemvDesc dr = d_smem;  // (registers: the shared copy's fields would be reloaded after every memory clobber)
  const GemvDesc& d = dr;
  const int wid = pt >> 5, lane = pt & 31;
  const uint32_t h = lane >> 4, b = lane & (HALF - 1), nch = b_slots(in);
  const ChunkSeq cs(in, nch);
  // 【注】本次 launch 奇偶半区的卷积系数（fp32），只读 side 0。
  const float* coef = reinterpret_cast<const float*>(d.b[BT_COEF]) + (epoch & 1) * COEF_HALF;  // (the launch's sums)
  // 【注】系数暂存区（借用一阶段输入暂存的位置 ist_off）。
  uint8_t* coefs = sm.bbuf + ist_off(d);
  // 【注】把各 chunk 的系数舍入成 bf16 写进暂存：每个 16 字节"片"是一个组记录的一半（一个 tap 的 8 个 token，32 字节 fp32 → 16 字节 bf16）；
  // 【注】每线程每轮 2 片，加载同时在途，并排在归一化行拷贝之前。
  // the chunks' coefficients rounded to bf16 into the staging (16-byte piece q is half a group's record: a tap's 8
  // tokens, 32 bytes of sums; PT_PIECES pieces per thread, their loads in flight together, ahead of the rows' copies)
  // 【注】每个 chunk 的片数 = CONV_REC / 16（一个 chunk 有 16 组 × 2 tap × 8 token × 2 字节 = 512 字节 → 32 片）。
  constexpr uint32_t PIECES = CONV_REC / 16;
  constexpr int PT_PIECES = 2;  // a thread's pieces per round
  const uint32_t npc = nch * PIECES;
  float4 c[PT_PIECES][2];
  // 【注】加载：片 q → (chunk 位置 q / PIECES, 组内偏移 j)；组号 g = chunk 的 K 起点 /16 + j/2，tap = j&1。
  auto load = [&](uint32_t q0) {
#pragma unroll
    for (int u = 0; u < PT_PIECES; u++) {
      const uint32_t q = q0 + u * NWT, j = q % PIECES, g = cs.at(q / PIECES) * HALF + j / 2;
      const float4* src = reinterpret_cast<const float4*>(coef + coef_row(0, j & 1, g) * QB);
      if (q < npc) c[u][0] = __ldcg(src), c[u][1] = __ldcg(src + 1);
    }
  };
  // 【注】存储：fp32 → bf16 打包后写入暂存。
  auto store = [&](uint32_t q0) {
#pragma unroll
    for (int u = 0; u < PT_PIECES; u++) {
      const uint32_t q = q0 + u * NWT;
      if (q < npc)
        sts128(coefs + q * 16, make_uint4(pack_bf16x2(c[u][0].x, c[u][0].y), pack_bf16x2(c[u][0].z, c[u][0].w),
                                          pack_bf16x2(c[u][1].x, c[u][1].y), pack_bf16x2(c[u][1].z, c[u][1].w)));
    }
  };
  load(pt);
  // 【注】F_XN：归一化行由 kernel projection 写到全局（它的计数器即本 op 的依赖，已等过），这里用 cp.async 拷本 warp 那一行进暂存区。
  if (in.flags & F_XN) {  // the projection's normed rows (its counter, the dependency, covers them): this warp's row
    const __nv_bfloat16* xn = reinterpret_cast<const __nv_bfloat16*>(d.b[BT_X]);
#pragma unroll 1
    for (uint32_t i = 0; i < nch; i++)
      cp_async16(sm.bbuf + d.stg_off + (i * QB + wid) * STG_ROW + 16 * lane,
                 xn + (size_t)wid * HID + cs.at(i) * CHUNK_K + 8 * lane);
    cp_async_commit();
  }
  store(pt);
  // 【注】只有超过 16 个 chunk 时才需要更多轮。
  // (more than 16 chunks only)
  for (uint32_t q0 = pt + PT_PIECES * NWT; q0 < npc; q0 += PT_PIECES * NWT) load(q0), store(q0);
  // 【注】r = 本次使用的 base tap 区域；线程 0 等待 warpgroup 0 写完该区域（base_full，奇偶 = (conv_n/2)&1）。
  const uint32_t r = conv_n & 1;
  if (pt == 0) mbar_wait(&sm.base_full[r], (conv_n >> 1) & 1);
  // 【注】等归一化行的 cp.async 落地，屏障同步全部 worker，再 fence 后才能读 TMEM。
  cp_async_wait<0>();
  named_sync(BAR_WRK, NWT);
  tc_fence_after();
  // 【注】tbase = base tap 区域起始列；last_step = 最后一步的编号（预取时不越界）。
  const uint32_t tbase = sm.tmem + T_BASE + r * BASE_REGION, last_step = (nch - 1) / CPS;  // (the last step's taps)
  const Fp4Q f(d.gs);
  // 【注】先加载第一步的卷积输入（系数 + base tap），循环内预取下一步。
  ConvIn conv_in = load_conv(coefs + min(h, nch - 1) * CONV_REC, tbase, wid, b);
#pragma unroll 1
  for (uint32_t i0 = 0; i0 < nch; i0 += CPS) {
    const uint32_t i = i0 + h;
    const ConvIn next_conv_in = load_conv(coefs + min(i + CPS, nch - 1) * CONV_REC,
                                          tbase + min((i0 + CPS) / CPS, last_step) * BASE_WORDS, wid, b);
    // 【注】卷积：v = bf16(c0 × xn[t] + c1 × xn[t-1])（c_tap = base + 系数），然后量化写入 B tile 第 wid 行。
    if (i < nch) {
      float v[BLK_K];
      conv_values(conv_in, sm.bbuf + d.stg_off + i * (QB * STG_ROW), wid, b, v);
      ChunkOut(d, sm, i).put(wid, b, v, f);
    }
    // 【注】通知 MMA 这两个 chunk 的本行已写好。
    rows_done(d, sm, i0, nch, lane);
    conv_in = next_conv_in;
  }
  // 【注】读完 TMEM 后 fence，warp 内同步，lane 0 在 base_empty 上 arrive：该区域可被 warpgroup 0 重新写入。
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(&sm.base_empty[r]);
}
// 【注】worker 在 GEMV 指令上的时间戳编号（剖析用）。
// the workers' timestamps of a GEMV instruction (Trace::ts; 0: its start)
constexpr int TS_WRK_DEPS = 1;    // its dependencies met
constexpr int TS_WRK_BUILD = 2;   // its B operand built
constexpr int TS_WRK_COPIES = 3;  // a one-phase build: its first inputs' copies issued
constexpr int TS_WRK_HEAD = 4;    // its first chunks built
constexpr int TS_WRK_TAIL = 5;    // its last chunks built
constexpr int TS_WRK_PREP = 6;    // the next GEMV's first phase done

// 【注】一阶段 B 操作数：输入按批（每批 ist_n 个 chunk）用 cp.async 暂存（第一批在计算 norm 缩放之前就发出），再从暂存逐 chunk 量化。
// 【注】用于 B_AUX（fc）、B_COPY（o / down）、B_NORM（kp）、B_FINAL（sel_proj）。
// a one-phase B operand: the inputs staged per batch of chunks (ist_n of them; the first batch's copies go out before
// the norms' scales), each chunk's row quantized from the staging
template <int SRC>
__device__ __forceinline__ void build_operand(const Instr& in, const GemvDesc& d_smem, const DkArgs& a, const Smem& sm,
                                              WorkerConst& wc, int pt, uint32_t epoch, const Trace& tr) {
  // the descriptor in registers (the fields used): through the shared copy, every field would be reloaded after each
  // copy's or store's memory clobber; the chunks by one rotation instead of a division each
  const GemvDesc dr = d_smem;
  const GemvDesc& d = dr;
  // 【注】nch = 本 SM 要构造的 chunk 数（band 宽度与 stage 数取小）。
  const ChunkSeq cs(in, min((uint32_t)in.kbw, in.r1 - in.r0));
  const int wid = pt >> 5, lane = pt & 31;
  const uint32_t h = lane >> 4, b = lane & (HALF - 1);
  const uint32_t nch = min((uint32_t)in.kbw, in.r1 - in.r0), nb = ist_n(d);
  // 【注】本 warp 在暂存区的起始位置（每 chunk 有 8 行，每行 in_row 字节）。
  uint8_t* stage = sm.bbuf + ist_off(d) + wid * in_row<SRC>();  // this warp's row of the batch's first chunk
  constexpr uint32_t CH = QB * in_row<SRC>();                    // a chunk's rows
#pragma unroll 1
  // 【注】第一批：发出所有 cp.async，然后（与拷贝重叠地）计算 1/rms。
  for (uint32_t i = 0; i < min(nb, nch); i++)
    stage_row<SRC>(d, a, wc, cs.at(i), wid, lane, stage + i * CH);
  cp_async_commit();
  op_rstd(d, wc, pt, epoch);
  named_sync(BAR_WRK, NWT);
  if (pt == 0) tr.stamp(TS_WRK_COPIES);
  const Fp4Q f(d.gs);
  const bool emb = d.xemb;
  // 【注】本 warp 对应的 token（B_FINAL 的行 t 对应 token t+1；B_AUX 超出 n_ctx 为 -1）以及它的 1/rms（只有带 norm 的源需要）。
  const int tok = row_token<SRC>(a, wid);
  const float r = (SRC == B_NORM || SRC == B_FINAL) && tok >= 0 ? row_rstd(emb, wc, tok) : 0.f;
  // 【注】B_NORM 带 F_XN：顺带把归一化行（bf16）写到全局，供下一个两阶段 GEMV 的卷积阶段拷贝。
  __nv_bfloat16* xn_out =
      SRC == B_NORM && (in.flags & F_XN) ? reinterpret_cast<__nv_bfloat16*>(d.b[BT_XN_OUT]) : nullptr;
#pragma unroll 1
  // 【注】逐批处理：发出本批拷贝（第一批已发）→ 等待 → 量化本批的每个 chunk。
  for (uint32_t b0 = 0; b0 < nch; b0 += nb) {
    const uint32_t b1 = min(b0 + nb, nch);
    // 【注】第二批起，本 warp 只覆盖自己的行（它已读完上一批），所以不需要跨 warp 同步。
    if (b0) {  // (the warp's own rows: it has read the previous batch)
#pragma unroll 1
      for (uint32_t i = b0; i < b1; i++)
        stage_row<SRC>(d, a, wc, cs.at(i), wid, lane, stage + (i - b0) * CH);
      cp_async_commit();
    }
    // 【注】等本线程的拷贝完成，再 __syncwarp：半个 warp 要读整个 warp 拷来的数据。
    cp_async_wait<0>();
    __syncwarp();  // (a half warp reads what the whole warp copied)
#pragma unroll 1
    for (uint32_t i0 = b0; i0 < b1; i0 += CPS) {
      if (pt == 0 && (i0 == 0 || i0 + CPS >= nch)) tr.stamp(i0 == 0 ? TS_WRK_HEAD : TS_WRK_TAIL);
      const uint32_t i = i0 + h;
      // 【注】读暂存行 → 值（拷贝源直接转 fp32，norm 源做 RMSNorm）→ 量化写入 tile。
      if (i < b1) {
        float v[BLK_K];
        row_values<SRC>(a, staged_row<SRC>(stage + (i - b0) * CH, b, emb), wid, emb, r, v);
        ChunkOut(d, sm, i).put(wid, b, v, f);
        // 【注】F_XN 写者：把归一化值（bf16）写到全局 xn_out[wid][K]，__stcg 绕过 L1。
        if (SRC == B_NORM && xn_out) {  // (the next two-phase GEMV's first phase copies these)
          uint4* o = reinterpret_cast<uint4*>(xn_out + (size_t)wid * HID + cs.at(i) * CHUNK_K + BLK_K * b);
          __stcg(o, pack_bf16x8(v)), __stcg(o + 1, pack_bf16x8(v + 8));
        }
      }
      rows_done(d, sm, i0, b1, lane);
    }
  }
  // 【注】F_XN 写者：所有 worker 写完后，线程 0 对计数器 xn-1 做 release +1；下一个两阶段 op 的卷积阶段等这个计数器。
  if (xn_out) {  // (the normed rows written: counted on the op's counter, which the conv phase copying them waits for)
    named_sync(BAR_WRK, NWT);
    if (pt == 0) red_release_add(a.counters + in.xn - 1, 1);
  }
}

// 【注】GEMV 指令的 worker 部分：在 B 缓冲中构造本指令 stage 范围内的不同 K chunk（即 band 的，或更少），等前一个 op 的 MMA 用完 B 缓冲后才开始；
// 【注】B_FP4（LM head）由全部 worker 整体拷贝。seq = 指令号 + 1（发布在 Smem::wrk_gemv）。
// a GEMV instruction's B operand: the distinct K chunks of its stage range (the band's, or fewer), built once into
// the B buffer after the previous op's MMAs are done with it; B_FP4 the whole operand by all workers. seq: the
// instruction's index + 1 (published in Smem::wrk_gemv)
__device__ void worker_gemv(const Instr& in, const GemvDesc& d, const DkArgs& a, const Smem& sm, WorkerConst& wc, int pt,
                            uint32_t epoch, RingPos& cc, uint32_t seq, bool is_prepared, uint16_t aux_seen,
                            uint32_t& conv_n, const Trace& tr) {
  // 【注】线程 0：等依赖计数器 dep 和第二依赖 aux（若本 SM 尚未确认过）。
  if (pt == 0) {
    if (in.dep != NO_CTR) wait_counter(a.counters + in.dep, ctr_target(a, in.dep, epoch));
    if (in.aux && in.aux != aux_seen) wait_counter(a.counters + in.aux - 1, ctr_target(a, (uint16_t)(in.aux - 1), epoch));
    tr.stamp(TS_WRK_DEPS);
    // 【注】非预备的 B 要覆盖 B 缓冲，必须等 MMA 用完前一个 op 的 B（ring 已排空）；预备的 B（两阶段）放在不冲突的位置，不用等。
    if (!is_prepared) wait_ring_drained(sm, cc);  // (prepared tiles keep clear of the previous op's)
    // 【注】发布"worker 正在为第 seq 条指令构造 B"。
    *sm.wrk_gemv = seq;
  }
  named_sync(BAR_WRK, NWT);
  // 【注】两阶段：第一阶段已在上一个 op 期间完成，这里只做卷积阶段；cc 前进本指令的 stage 数，与生产者保持同步。
  if (is_prepared) {
    finish_operand(in, d, sm, pt, conv_n++, epoch, tr);
    if (pt == 0) tr.stamp(TS_WRK_BUILD);
    cc.advance(in.r1 - in.r0, NSTAGE);
    return;
  }
  // 【注】一阶段：按 B 源实例化对应模板（编译期展开不同的加载/变换路径）。
  switch (d.bsrc) {
    case B_AUX: build_operand<B_AUX>(in, d, a, sm, wc, pt, epoch, tr); break;
    case B_COPY: build_operand<B_COPY>(in, d, a, sm, wc, pt, epoch, tr); break;
    case B_NORM: build_operand<B_NORM>(in, d, a, sm, wc, pt, epoch, tr); break;
    case B_FINAL: build_operand<B_FINAL>(in, d, a, sm, wc, pt, epoch, tr); break;
    // 【注】B_FP4：OP_QUANT 已把 LM head 的整个 B 操作数镜像（编码 + 缩放）写在全局，这里每线程 cp.async 16 字节整体拷进 B 缓冲。
    default: {  // B_FP4: OP_QUANT's image (its counter is the aux dependency) copied whole
      const uint8_t* img = reinterpret_cast<const uint8_t*>(d.e[ET_IMAGE]);
      for (uint32_t i = pt; i < fp4_image_bytes(d.K) / 16; i += NWT) cp_async16(sm.bbuf + i * 16, img + i * 16);
      cp_async_commit();
      cp_async_wait<0>();
      fence_async_smem();
      named_sync(BAR_WRK, NWT);
      // 【注】每个槽的屏障期望 8 次 arrive（每 worker warp 一次），这里一个线程一次性 arrive 8 次。
      if (pt < (int)b_slots(in)) mbar_arrive_n(&sm.bbar[pt], NWRK);  // (a slot's barrier counts every worker warp)
      break;
    }
  }
  if (pt == 0) tr.stamp(TS_WRK_BUILD);
  // 【注】所有路径最后都把 cc 前进本指令的 stage 数（worker 不消费 ring，只跟踪位置）。
  cc.advance(in.r1 - in.r0, NSTAGE);
}

// 【注】OP_QUANT：本 SM 负责 LM head NVFP4 B 操作数中 (行, 16 值块) 对的 [r0, r1) 部分，写进全局镜像（e[1]），在最后一层输出之后执行。
// 【注】所有 SM 各量化一份，之后每个 lm_head 指令把整份镜像拷进自己的 B 缓冲——避免每个 SM 重复做最终 norm。
// OP_QUANT: the SM's share [r0, r1) of the LM head's NVFP4 B operand's (row, block) pairs into its image (GemvDesc of
// the LM head's input: b[] as B_FP4's, e[1] the image), after the final layer's output
__device__ void op_quant(const Instr& in, const GemvDesc& d, const DkArgs& a, WorkerConst& wc, int pt, uint32_t epoch) {
  // 【注】等最后一层 down 的计数器；然后计算 1/rms；再逐块量化。
  if (pt == 0 && in.dep != NO_CTR) wait_counter(a.counters + in.dep, ctr_target(a, in.dep, epoch));
  named_sync(BAR_WRK, NWT);
  op_rstd(d, wc, pt, epoch);
  named_sync(BAR_WRK, NWT);
  for (uint32_t i = in.r0 + pt; i < in.r1; i += NWT)
    quant_block(d, a, wc, i, reinterpret_cast<uint8_t*>(d.e[ET_IMAGE]));
}

// 【注】---- epilogue（warp 4-7，128 线程，每线程 = TMEM 一行 = 一个权重输出行）----
// ------------------------------------------------------------------------------------------------ epilogue
// 【注】epilogue 的时间戳编号（在指令的最后一段记录）。
// the epilogue's timestamps of a GEMV instruction (Trace::ts: at its last segment; 0: its start)
constexpr int TS_EPI_ACC = 1;      // the accumulator ready
constexpr int TS_EPI_PART = 2;     // the split-K part added (not the tile's finisher)
constexpr int TS_EPI_SUMS = 3;     // the tile's sums complete (its finisher), or qkv's part added
constexpr int TS_EPI_FINISH = 4;   // the finisher done
constexpr int TS_EPI_RELEASE = 5;  // the instruction's count released (EpiRole)
constexpr int TS_EPI_NSEG = 6;     // (a count: the instruction's segments)
// 【注】一个 GEMV 的 epilogue，N = B 行数（8 或 16）：对每个段（一个 M tile 的连续 stage）读出 TMEM 累加 → split-K 归约 → 最后一个部分执行 finisher。
// 【注】split-K 概念：一个 128 行的输出 tile 需要把整条 K（如 5120 或 25600）累加完，但只有 8 个 token、计算量很小，
// 【注】为了让所有 SM 都在读权重，schedule.py 把同一 tile 的 K 切成几段分给多个 SM，每个 SM 算出"部分和"；
// 【注】各部分用 fp32 原子加汇总到全局累加槽，最后到达的那个部分（由 tile 计数器判定）读出总和并执行 finisher。
// 【注】TMEM 概念：Blackwell 每个 SM 的 Tensor Memory，tcgen05.mma 的累加器所在；128 个 lane（行）× 512 列，epilogue 线程 ept 读第 ept 行。
template <int N>
__device__ void epilogue_gemv(const Instr& in, const GemvDesc& d_smem, const DkArgs& a, const Smem& sm, RingPos& seg, int ept,
                              uint32_t epoch, const Trace& tr) {
  // 【注】描述符拷进寄存器（同前）。
  const GemvDesc dr = d_smem;  // (registers: the shared copy's fields would be reloaded after every memory clobber)
  const GemvDesc& d = dr;
  const int lane = ept & 31;
  // 【注】E_LOGITS：交换缓冲里先放本 SM 的 running top-16 列表，再放 tile 内各 warp 的候选列表与计数。
  // E_LOGITS: the SM's running top-16 lists in the exchange buffer, then its candidate lists of the tile's warps
  uint64_t* run = reinterpret_cast<uint64_t*>(sm.xchg);
  uint64_t* cand = run + NSTEP * TOPK;
  uint32_t* ncand = reinterpret_cast<uint32_t*>(cand + NSTEP * WG_WARPS * TOPK);  // [NSTEP][WG_WARPS]
  // 【注】E_LOGITS：开始时把 running 列表清空（全部 KEY_NONE）。
  if (d.epi == E_LOGITS) {
    for (int i = ept; i < NSTEP * TOPK; i += NEPI) run[i] = KEY_NONE;
    named_sync(BAR_EPI, NEPI);
  }
  // 【注】E_RESID：finisher 要提前加载残差和卷积系数（load_fin），所以先等本 op 的依赖完成。
  if (d.epi == E_RESID) {  // the finisher's inputs are loaded ahead: the op's dependencies first
    if (ept == 0) {
      if (in.dep != NO_CTR) wait_counter(a.counters + in.dep, ctr_target(a, in.dep, epoch));
      if (in.aux) wait_counter(a.counters + in.aux - 1, ctr_target(a, (uint16_t)(in.aux - 1), epoch));
    }
    named_sync(BAR_EPI, NEPI);
  }
  // 【注】按统一的 StageOrder 遍历本指令的 stage，每次处理一个段。
  const StageOrder ord(in);
  uint32_t nseg = 0;
  for (uint32_t k = 0; k < ord.len();) {
    // 【注】n = 本段的 stage 数，mt = 本段的 M tile。
    const uint32_t n = ord.seg(k, in.kbw), mt = ord.at(k) / in.kbw;
    const bool is_last_seg = k + n == ord.len() && ept == 0;  // profiling: the last segment's points
    if (ept == 0) tr.at(k);
    // 【注】在累加器就绪之前先发出 finisher 的输入加载和 split-K 槽查表（隐藏延迟）。
    const FinIn fin_in = load_fin(d, mt, ept, sm, a, epoch);
    const PartSlot ps = part_slot(d, in, mt);
    // 【注】等 MMA 提交本段的累加缓冲（dfull），fence 后读 TMEM。
    mbar_wait(&sm.dfull[seg.slot], seg.phase);
    if (is_last_seg) tr.stamp(TS_EPI_ACC);
    tc_fence_after();
    float v[N];
    // 【注】每线程读自己那一行的 N 个 token 的累加值；fence + syncwarp 后每个 warp 的 lane 0 在 dempty 上 arrive（4 个 warp 到齐 = 该缓冲可被 MMA 复用）。
    load_acc<N>(sm, seg.slot, v);
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.dempty[seg.slot]);
    // 【注】NVFP4：乘 alpha 还原真实尺度（LM head 例外，它在 finish_logits 里才乘）。
    if (d.kind == KIND_NVFP4 && d.epi != E_LOGITS) {  // (the LM head's logits apply alpha to the tile's sums)
#pragma unroll
      for (int i = 0; i < N; i++) v[i] *= d.alpha;
    }
    // 【注】E_QKV（N = 16）：不做归约轮，各部分直接加进累加槽，attention item 再把各槽相加。
    // (no reduction round for qkv: the attention items sum its slots)
    const bool is_qkv_part = N == NB && d.epi == E_QKV;
    if constexpr (N == NB) {
      if (is_qkv_part) qkv_part(d, mt, ept, v, epoch, in.r0 <= mt * in.kbw, ps.slot);
    }
    // 【注】其他：reduce_part 把本部分加进跨 SM 的累加槽，若本部分是该 tile 最后到达的则返回 true（is_finisher），此时 v 是完整的和。
    const bool is_finisher = !is_qkv_part && reduce_part<N>(d, ps, mt, ept, v, sm);
    if (is_last_seg) tr.stamp(is_finisher || is_qkv_part ? TS_EPI_SUMS : TS_EPI_PART);
    // 【注】finisher 按 epi 类型分派（只对 N = 8 的 op 存在）：fc 输出、卷积+残差、silu、logits top-k、卷积系数、bf16 输出。
    if (is_finisher) {
      if constexpr (N == QB) {
        switch (d.epi) {
          case E_FC: finish_fc<N>(d, mt, ept, v, sm, epoch); break;
          case E_RESID: finish_resid(d, mt, ept, v, sm, fin_in, epoch); break;
          case E_SILU: finish_silu(d, mt, ept, v, sm); break;
          case E_LOGITS: finish_logits(d, mt, ept, v, sm, run, cand, ncand, a.tab.topk_chunk, a.tab.nstep); break;
          case E_COEF: finish_coef(d, mt, ept, v, epoch); break;
          default: finish_bf16<N>(d, mt, ept, v); break;
        }
      }
    }
    if (is_last_seg) tr.stamp(TS_EPI_FINISH);
    // 【注】前进到下一段，累加缓冲位置 seg 也前进（双缓冲轮换）。
    k += n;
    seg.next(N_ACC);
    nseg++;
  }
  if (ept == 0) tr.put(TS_EPI_NSEG, nseg);
  // 【注】E_LOGITS：把本 SM 的 running 列表写到全局 part[指令 tile 号][7][16]，SELECT 再合并所有 SM 的列表。
  if (d.epi == E_LOGITS) {  // this SM's lists: part [instruction][NSTEP][TOPK]
    uint64_t* part = reinterpret_cast<uint64_t*>(d.e[ET_PARTS]) + (size_t)in.tile * NSTEP * TOPK;
    for (int i = ept; i < NSTEP * TOPK; i += NEPI) __stcg(part + i, run[i]);
  }
}

// 【注】DraftShared：draft 自己的 shared 状态（每个 CTA 一份）。
// 【注】fused 时 host kernel（megakernel.cu）在自己的 shared 里放一份，用 bind 把 Smem 视图指向它，再把 Smem 的 ring（stages、full/empty）、
// 【注】累加器交接屏障（dfull/dempty）、生产者闸门字、draft 的 B 区和 TMEM 指向 host 自己的资源；由一个线程（或一个 warp）调用 init，
// 【注】mbarrier 初始化的 fence 由调用者负责。
// The draft's own shared state (one per CTA). A host kernel declares one, binds the Smem view to it and to its ring
// (stages, full / empty), its accumulator hand-off (dfull / dempty), its producer-gate word, the draft's B area and
// TMEM, and has one thread init it before the roles start (the mbarrier inits fenced by the caller).
struct DraftShared {
  // 【注】epilogue 归约用的行数：各 warp 的部分和，然后是每 token 的结果。
  static constexpr int ERED_ROWS = 5;  // the epilogue's reduction rows: the warps' sums, then per-token results
  // 【注】base tap 屏障：base_full[2] 和 base_empty[2]。
  static constexpr int BASE_BARS = 4;  // base_full[N_BASE], then base_empty[N_BASE]
  // 【注】epilogue 的交换缓冲（128×16 float），E_LOGITS 也借用它。
  __align__(16) float xchg[XCHG_FLOATS];       // the epilogue's exchange buffer
  // 【注】epilogue 的归约缓冲 [5][16]。
  __align__(16) float ered[ERED_ROWS * NB];    // the epilogue's reductions
  // 【注】三份描述符副本：worker 当前 GEMV 的、epilogue 当前 GEMV 的、预备的（下一个两阶段 GEMV 的第一阶段）。
  __align__(16) GemvDesc wdesc, edesc, pdesc;  // the workers' and the epilogue's GEMV, the prepared one
  // 【注】本步标量表（epilogue 的 finisher 用）、worker 每个 op 的常量、attention item 状态。
  StepSmem step;
  WorkerConst wc;
  AttnSmem att;
  // 【注】每个 B chunk 一个屏障：8 个 worker warp 都写完各自的行后完成。
  uint64_t bbar[BBUF_CHUNKS];  // a B chunk built (every worker warp's rows)
  uint64_t base_bar[BASE_BARS];
  // 【注】eflag：epilogue 内的广播字（是否最后一个部分）；prod_n：生产者已发出的 ring stage 数；wrk_gemv：worker 正在构造 B 的 GEMV 序号。
  uint32_t eflag;
  volatile uint32_t prod_n, wrk_gemv;
  // 【注】把 Smem 视图中 draft 专属的指针指向本结构体的成员。
  __device__ __forceinline__ void bind(Smem& sm) {
    sm.bbar = bbar;
    sm.base_full = base_bar;
    sm.base_empty = base_bar + N_BASE;
    sm.wrk_gemv = &wrk_gemv;
    sm.step = &step;
    sm.wc = &wc;
    sm.att = &att;
    sm.wdesc = &wdesc;
    sm.edesc = &edesc;
    sm.pdesc = &pdesc;
    sm.xchg = xchg;
    sm.ered = ered;
    sm.eflag = &eflag;
    sm.prod_n = &prod_n;
  }
  // 【注】初始化（线程 t / 共 nt 个线程分摊）：bbar 期望 8 次 arrive（每个 worker warp）；base_full 期望 4 次（warpgroup 0 的 4 个 warp）；
  // 【注】base_empty 期望 8 次（每个 worker warp 读完后 arrive）。
  __device__ __forceinline__ void init(int t = 0, int nt = 1) {  // (thread t of nt, each one's inits fenced by it)
    for (int j = t; j < BBUF_CHUNKS; j += nt) mbar_init(&bbar[j], NWRK);
    for (int b = t; b < N_BASE; b += nt) {
      mbar_init(&base_bar[b], WG_WARPS);
      mbar_init(&base_bar[N_BASE + b], NWRK);
    }
    if (t == 0) wrk_gemv = 0, prod_n = 0;
  }
};

// 【注】---- 角色 ----
// ------------------------------------------------------------------------------------------------ roles
// 【注】每次调用处理本 SM 指令列表中的一条（ii；i0 = 列表起点，i1 = 终点），被独立 kernel 的角色循环或 verify megakernel 的角色循环调用。
// 【注】角色跨指令的状态放在各自 struct 里；ring 和累加缓冲的位置（cc、seg）由调用者持有——fused 时 host 的角色直接接着 verify 用过的位置继续，
// 【注】因此 draft 与 target 共用同一个 ring 和同一组屏障而不会错相位。
// One instruction of the SM's list per call (ii; i0 the list's first, i1 its end), by the standalone kernel's role
// loops or the verify megakernel's (the draft's op codes). A role's state across instructions is its struct's; the ring
// and accumulator positions (cc, seg) are the caller's, so a host kernel's roles continue theirs.

// 【注】warpgroup 0（warp q 对应 TMEM lane 象限 q）：为每个两阶段 GEMV 把本 SM 那些 chunk 的 base 卷积 tap（side 0）写进 TMEM 区域 n % 2，
// 【注】前提是两个此类 op 之前使用该区域的卷积阶段已经读完。英文注释：若直接从全局读，卷积阶段每一步都要等一次 L2 往返。
// 【注】（fused 时由 epilogue warpgroup 在等待累加器的空隙里提前两条指令执行，见 megakernel.cu。）
// warpgroup 0 (warp q: TMEM lane quadrant q): each two-phase GEMV's base conv taps (side 0) of this SM's chunks into
// TMEM region n % 2 (n: the SM's two-phase GEMVs so far), once the conv phase two such ops back has read it (read from
// global memory, every step of the conv phase would wait for an L2 round trip).
struct BaseRole {
  // 【注】n = 本 SM 到目前为止处理过的两阶段 GEMV 数（决定用哪个区域、等哪个奇偶）。
  uint32_t n = 0;
  __device__ __forceinline__ void instr(const Instr& in, const DkArgs& a, const Smem& sm, int lane) {
    // 【注】只处理两阶段 GEMV（qkv、gate_up），其他指令直接跳过。
    if (in.op != OP_GEMV || !is_two_phase(a.descs[in.desc].bsrc)) return;
    const uint32_t h = lane >> 4, b = lane & (HALF - 1);
    const uint32_t r = n & 1, nch = b_slots(in);
    // 【注】第 3 次起（n ≥ 2）要等区域 r 上一次的使用者读完：base_empty 的奇偶 = ((n/2)&1)^1，即等"上一轮"那个阶段。
    if (n >= N_BASE) mbar_wait(&sm.base_empty[r], ((n >> 1) & 1) ^ 1);
    tc_fence_after();
    // 【注】静态 base 卷积核（bf16 [2 tap][HID]），从描述符 b[4] 取。
    const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(a.descs[in.desc].b[BT_BASE]);
    const uint32_t col = sm.tmem + T_BASE + r * BASE_REGION;
#pragma unroll 1
    // 【注】每步两个 chunk（半 warp 各一个），每 lane 把它那 16 个通道的 tap 0、tap 1 写进 16 列。
    for (uint32_t i = 0; i < nch; i += CPS) store_base(base, chunk_kc(in, nch, i + h), b, col + (i / CPS) * BASE_WORDS);
    // 【注】等 TMEM 写完 → fence → warp 同步 → lane 0 在 base_full 上 arrive（4 个 warp 到齐即区域就绪）。
    tc_wait_st();
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.base_full[r]);
    n++;
  }
};

// 【注】warp 8（生产者）：用 TMA 把每个 GEMV 的权重 tile 搬进 ring。
// 【注】"闸门"：一次 release 会等待本 SM 所有在途的 TMA 加载，所以本 SM 的 GEMV 权重要等本 SM 上一个 GEMV 被 release 后才开始加载
// 【注】（反正它的下游在那次 release 之前也无法开始）。F_NOGATE 的 GEMV（lm_head）不受此限。
// warp W_PROD: each GEMV's weight tiles into the ring. The gate: a release waits for every TMA load in flight on the
// SM, so a GEMV's weights wait for this SM's release of its previous GEMV (its dependents cannot start before that
// release anyway).
struct ProdRole {
  // 【注】本 SM 上一个 GEMV 的相对指令号 + 1（0 表示还没有）。
  uint32_t last_gemv = 0;  // 1 + this SM's previous GEMV instruction (relative to i0); 0: none yet
  __device__ __forceinline__ void instr(const Instr& in, uint32_t ii, uint32_t i0, const DkArgs& a, const Smem& sm,
                                        RingPos& cc, int lane) {
    if (lane == 0) mark(a, R_PROD, ii, i0);
    if (in.op != OP_GEMV) return;
    // 【注】轮询闸门字 epi_rel（epilogue 写入的"已 release 的最后一条指令 + 1"），未到则短暂休眠。
    if (last_gemv && !(in.flags & F_NOGATE))
      while (*sm.epi_rel < last_gemv) __nanosleep(PACE_NS);
    last_gemv = ii - i0 + 1;
    // 【注】发出本 GEMV 所有 stage 的 TMA 加载（dk_gemv.cuh 的 produce_gemv）。
    produce_gemv(in, a.descs[in.desc], sm, cc, trace(a, R_PROD, ii, i0));
  }
};

// 【注】warp 9（MMA）：发出每个 GEMV 的 tcgen05.mma；bs 记录各 B 槽屏障当前要等的相位。
// warp W_MMA: each GEMV's MMAs (bs: the B slots' phases)
struct MmaRole {
  BSlots bs;
  __device__ __forceinline__ void instr(const Instr& in, uint32_t ii, uint32_t i0, const DkArgs& a, const Smem& sm,
                                        RingPos& cc, RingPos& seg, int lane) {
    if (lane == 0) mark(a, R_MMA, ii, i0);
    if (in.op != OP_GEMV) return;
    const GemvDesc& d = a.descs[in.desc];
    // 【注】按权重类型选模板（NVFP4 带缩放因子，bf16 不带）。
    if (d.kind == KIND_NVFP4) mma_gemv<KIND_NVFP4>(in, d, sm, cc, seg, bs, trace(a, R_MMA, ii, i0));
    else mma_gemv<KIND_BF16>(in, d, sm, cc, seg, bs, trace(a, R_MMA, ii, i0));
  }
};

// 【注】warpgroup 1：每个 GEMV 的 epilogue，然后 release（这会打开生产者闸门）。
// 【注】begin：读本步的标量表；fused 时先等 dep（host sampler 的计数器：本步 token 已确定）。
// warpgroup 1: each GEMV's epilogue, then its release (which opens the producer's gate); begin: the step's tables,
// after counter dep in a host step (its sampler's: the step's tokens)
struct EpiRole {
  __device__ __forceinline__ void begin(const DkArgs& a, const Smem& sm, int ept, uint32_t epoch, uint16_t dep = NO_CTR) {
    if (dep != NO_CTR && ept == 0) wait_counter(a.counters + dep, ctr_target(a, dep, epoch));
    // 【注】填 StepSmem（anchor、位置、RoPE 等，见 dk_finish.cuh 的 fill_step）。
    fill_step(a, *sm.step, ept);
  }
  __device__ __forceinline__ void instr(const Instr& in, uint32_t ii, uint32_t i0, const DkArgs& a, const Smem& sm,
                                        RingPos& seg, int ept, uint32_t epoch) {
    if (ept == 0) mark(a, R_EPI, ii, i0);
    if (in.op != OP_GEMV) return;
    // 【注】描述符副本放在 sm.edesc，epilogue 的 128 线程共享。
    const GemvDesc& d = local_desc(a.descs[in.desc], *sm.edesc, ept, NEPI, BAR_EPI);
    // 【注】按 B 行数选模板（qkv 为 16，其他为 8）。
    if (d.n == NB) epilogue_gemv<NB>(in, d, a, sm, seg, ept, epoch, trace(a, R_EPI, ii, i0));
    else epilogue_gemv<QB>(in, d, a, sm, seg, ept, epoch, trace(a, R_EPI, ii, i0));
    // 【注】所有 epilogue 线程写完后（bar.sync 保证），线程 0 对 done 计数器 release +1，告诉其他 SM 本 SM 这一份已完成。
    named_sync(BAR_EPI, NEPI);
    if (ept == 0 && in.done != NO_CTR) red_release_add(a.counters + in.done, 1);  // (bar.sync before: all stores)
    if (ept == 0) {
      // 【注】写闸门字：本 SM 的第 ii 条指令已 release，生产者可以开始加载下一个 GEMV 的权重。
      *sm.epi_rel = ii - i0 + 1;  // (opens the producer's gate)
      trace(a, R_EPI, ii, i0).stamp(TS_EPI_RELEASE);
    }
  }
};

// 【注】warpgroup 3-4（8 个 worker warp）：B 操作数（以及下一个两阶段 GEMV 的第一阶段）、attention、PREP、QUANT、SELECT。
// warpgroups 3-4: the B operands (and the next two-phase GEMV's first phase), the attention, PREP, QUANT, SELECT
struct WrkRole {
  // 【注】is_prepared：当前 GEMV 的 B 已在上一个 op 期间完成第一阶段。
  bool is_prepared = false;  // the current GEMV's B operand has had its first phase during the previous op
  // 【注】aux_seen：预备操作数最近确认完成的第二依赖（计数器 + 1）。
  uint16_t aux_seen = 0;  // the last second dependency (counter + 1) a prepared operand saw complete
  // 【注】conv_n：到目前为止的两阶段 GEMV 数（其 base tap 区域 = conv_n % 2）。
  uint32_t conv_n = 0;    // the two-phase GEMVs so far (their base taps' TMEM region: conv_n % 2)
  __device__ __forceinline__ void instr(const Instr& in, uint32_t ii, uint32_t i0, uint32_t i1, const DkArgs& a,
                                        const Smem& sm, RingPos& cc, int pt, uint32_t epoch) {
    WorkerConst& wc = *sm.wc;
    if (pt == 0) mark(a, R_WRK, ii, i0);
    if (in.op == OP_PREP) {
      op_prep(in, a, wc, sm.ered, pt, epoch);
    // 【注】GEMV：构造本指令的 B 操作数。
    } else if (in.op == OP_GEMV) {
      worker_gemv(in, local_desc(a.descs[in.desc], *sm.wdesc, pt, NWT, BAR_WRK), a, sm, wc, pt, epoch, cc, ii + 1,
                  is_prepared, aux_seen, conv_n, trace(a, R_WRK, ii, i0));
      // 【注】B 构造完后，若下一条指令是两阶段 GEMV，立即做它的第一阶段（与本 GEMV 的 MMA / epilogue 重叠）。
      // the next GEMV's first phase right after this one, if its B operand is built in two
      is_prepared = false;
      // 【注】越界时 nx 取当前指令（仅为避免越界读，下面的条件会排除它）。
      const Instr nx = a.instrs[ii + 1 < i1 ? ii + 1 : ii];
      if (ii + 1 < i1 && nx.op == OP_GEMV && is_two_phase(a.descs[nx.desc].bsrc)) {
        // 【注】预备描述符放在 sm.pdesc，与当前 GEMV 的 wdesc 分开。
        const GemvDesc& nd = local_desc(a.descs[nx.desc], *sm.pdesc, pt, NWT, BAR_WRK);
        if (nd.bsrc == B_QKV) prep_operand<B_QKV>(nx, nd, a, sm, wc, pt, epoch, aux_seen);
        else prep_operand<B_NORM_CONV>(nx, nd, a, sm, wc, pt, epoch, aux_seen);
        is_prepared = true;
        if (pt == 0) trace(a, R_WRK, ii + 1, i0).stamp(TS_WRK_PREP);  // profiling: the next GEMV's first phase done
      }
    // 【注】非 GEMV op：ATTN、QUANT、SELECT（PREP 已在上面处理）。
    } else {
      // 【注】ATTN：一个 item = 一个 (KV 头, key 分段)；实现在 common/csrc/dk_attention.cuh。描述符按 AttnDesc 重解释。
      if (in.op == OP_ATTN)
        attn_item(in, reinterpret_cast<const AttnDesc&>(a.descs[in.desc]), a, sm, cc, *sm.att, pt, epoch, trace(a, R_WRK, ii, i0));
      else if (in.op == OP_QUANT) op_quant(in, local_desc(a.descs[in.desc], *sm.wdesc, pt, NWT, BAR_WRK), a, wc, pt, epoch);
      // 【注】SELECT（只在 SM 0）：跑两遍同一调用点——第一遍是 dry run（LM head 权重还在流式加载时用陈旧输入预热指令缓存，不等待、不写输出），
      // 【注】第二遍才是真跑。opaque_flag 让编译器不能把两遍拆成两份代码。
      else if (in.op == OP_SELECT) {  // (warmed by a dry run while the LM head streams: one call site)
        constexpr int SELECT_RUNS = 2;  // the dry run, then the real one
#pragma unroll 1
        for (int rep = 0; rep < SELECT_RUNS; rep++)
          select_op(in, reinterpret_cast<const SelectDesc&>(a.descs[in.desc]), a, sm.bbuf, sm.stages, pt, epoch,
                    trace(a, R_WRK, ii, i0), opaque_flag(rep == 0));
      }
      // 【注】所有 worker 写完后，线程 0 对 done 计数器 release +1。
      named_sync(BAR_WRK, NWT);
      if (pt == 0 && in.done != NO_CTR) red_release_add(a.counters + in.done, 1);  // (bar.sync before: all stores)
    }
  }
};

}  // namespace dk
