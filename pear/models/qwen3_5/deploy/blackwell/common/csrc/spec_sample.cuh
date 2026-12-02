// 【注】================================ 文件总览（中文导读） ================================
// 【注】这个文件是 megakernel 里的"投机采样器"（spec sampler）：在同一次 kernel launch 里，LM head 刚算出 target 模型的 T 行 logits，
// 【注】就直接在 GPU 上完成 vLLM V2 拒绝采样器（rejection sampler）的全部工作，不再回到 Python/vLLM 去采样。
// 【注】背景：投机解码（speculative decoding）里，小的 draft 模型（这里是 DFlash 2）先一次提议 K = T - 1 个 token（部署里 K = 7，T = 8），
// 【注】大的 target 模型再一步把"上一个已确定 token + K 个 draft"共 T 行一起算出 logits，然后逐个验证 draft：
// 【注】target 第 i 行（i < K）的 logits 给出"在第 i 个 draft token 这个位置上 target 的分布 p"，用它来验证 draft token i；最后一行（第 K 行）是 bonus 行。
// 【注】验证规则（标准拒绝采样，本文件实现的唯一规则）：设 q 是 draft 在该位置的分布，draft token 为 x，
// 【注】以概率 min(1, p(x)/q(x)) 接受（实现为：取均匀随机数 u，若 p(x) > u·q(x) 则接受，代码里用对数形式 log p > log u + log q）。
// 【注】从第 0 行起依次验证，遇到第一个被拒绝的行 ra 就停：前 ra 个 draft 全部被接受，第 ra 行改为从"残差分布" norm(max(0, p - q)) 重新采样一个 token；
// 【注】如果 K 个都被接受（ra = K），就从第 K 行（bonus 行）的 p 直接采样一个额外的 token。这样每步输出 ra + 1 个 token，且输出分布与只用 target 采样严格相同。
// 【注】p 的定义：target logits 先做 top-p 截断（只保留 nucleus，见下文 SS_MASS_ONE 处的说明）再归一化；q 是 draft logits 在全词表上的 softmax。温度固定为 1。
// 【注】注意：本文件只处理"temperature == 1、除 top-p 外没有任何 logits 处理（无 top-k/min-p/惩罚/logit bias/bad words）、不要 logprobs、单请求"的情形，
// 【注】条件见 nvfp4/runner.py 的 SpecSampler.is_applicable。其它情况（包括 temperature = 0 的贪心验证：逐位比较 draft 与 target argmax）
// 【注】kernel 只写出 logits，交给 vLLM 自己的 sampler / rejection sampler 处理；本文件里没有贪心路径。
// 【注】执行流程（每个阶段由每个 SM 上 megakernel 的 "prologue warps" 这一组线程执行，阶段之间用全局计数器等待，见 nvfp4/schedule.py add_spec_sample）：
// 【注】A0：在第一个 OP_SS_A 开头先做，统计 draft 各行每个 chunk 的 (max, sum exp)，这时 LM head 还在跑（draft logits 是本次 launch 的输入，早已就绪）；
// 【注】A ：每个 SM 负责 target 某一行的一个 chunk：统计 (max, sum exp)、top-p 用的直方图；每行最后完成的 chunk 负责算整行的 nucleus 和这一行 draft 的接受测试；
// 【注】B ：每个 SM 负责词表的一片（slice）：对第 ra 行算残差 + Gumbel 噪声后的 argmax；slice 0 顺便写出其余输出；
// 【注】C ：只在 SM 0：在所有 slice 的 argmax 里取最大，得到重采样的 token。
// 【注】结果写到设备端的输出 ring（step.py 的 ss_ring，RING = 4 个槽），下一次 launch 的 OP_PREV（本文件末尾 prev_outputs）再把它写进 pinned host 内存并置 flag，
// 【注】供 vLLM 的异步输出（runner.py LaunchedOutput）读取，同时完成 vLLM post_update 的一部分。
// 【注】随机数与 vLLM 的 Triton 实现逐位一致（Philox、log 的实现都照搬），因此接受/拒绝的判定与 vLLM 相同；重采样用的噪声故意与 vLLM 不同（见 SS_NOISE_KEY_HI）。
// 【注】===================================================================================
// The spec engine's sampling of one request's verify step as phases of its launch: vLLM's rejection sampler (the
// standard rule over probabilistic draft logits, temperature 1) over the top-p nucleus of the target rows, with vLLM's
// Philox noise for the acceptance and noise of its own for the resampled token.
#pragma once
#include "logprobs.cuh"

namespace mk {

// 【注】【随机数】Philox4x32-10 是"基于计数器"的随机数生成器：输出 = f(key, counter)，没有内部状态，同样的 (key, counter) 永远得到同样的数。
// 【注】所以 GPU 上任意线程都可以独立、并行地生成"第 offset 个随机数"，而且只要 key（这里是请求的 seed）和 offset（这里是 token 位置或 token id）一样，
// 【注】就能与 vLLM 的 Triton 代码（tl.randint / tl.rand）得到逐位相同的结果。下面的 log/log1p 也逐条照搬 Triton 内联的 libdevice 实现，同样为了逐位一致。
// vLLM's sampling noise as its Triton kernels compute it: Triton's Philox4x32-10 (tl.randint / tl.rand), libdevice's
// logf and log1pf as Triton inlines them (ftz), Gumbel noise of vLLM's gumbel_noised_argmax (the draft extension's
// dk_select.cuh holds the same lowerings; this extension builds from its own sources)
// 【注】TL_RAND_SCALE = 2^-31：把非负 int32 映射到 [0, 1)。
constexpr float TL_RAND_SCALE = 4.6566127342e-10f;  // tl.rand: 2^-31 per step of the int32 draw
// 【注】TL_RAND_MIN = 2^-31：vLLM 的 includes_zero=False，均匀数至少取 2^-31，保证 u > 0，从而 log(u) 有限。
constexpr float TL_RAND_MIN = 4.6566127342e-10f;    // vLLM's _TL_RAND_MIN (includes_zero=False)

// 【注】Philox 的轮数和常数（来自 Philox 论文/Triton 实现）：M0/M1 是每轮的乘数，W0/W1 是每轮 key 的递增量（Weyl 序列）。
constexpr int PHILOX_ROUNDS = 10;            // Philox4x32-10
constexpr uint32_t PHILOX_M0 = 0xD2511F53u;  // the rounds' multipliers
constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;  // the key's increments per round
constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
// 【注】philox_randint(seed, offset)：计数器 = (offset 低 32 位, offset 高 32 位, 0, 0)，key = (seed 低 32 位, seed 高 32 位)，跑 10 轮后取第一个输出字。
// tl.randint(seed, offset): the first word of philox(seed, offset_lo, offset_hi, 0, 0)
__device__ __forceinline__ uint32_t philox_randint(uint64_t seed, uint64_t offset) {
  uint32_t c0 = (uint32_t)offset, c1 = (uint32_t)(offset >> 32), c2 = 0u, c3 = 0u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
  // 【注】每轮：两个 32×32→64 位乘法（__umulhi 取高 32 位，普通乘法取低 32 位），再与另外两个计数器字和 key 异或混合；然后 key 加上 Weyl 常数。
#pragma unroll
  for (int r = 0; r < PHILOX_ROUNDS; r++) {
    const uint32_t hi_b = __umulhi(PHILOX_M1, c2), lo_b = PHILOX_M1 * c2;
    const uint32_t hi_a = __umulhi(PHILOX_M0, c0), lo_a = PHILOX_M0 * c0;
    c0 = hi_b ^ c1 ^ k0;
    c2 = hi_a ^ c3 ^ k1;
    c1 = lo_b;
    c3 = lo_a;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
  return c0;
}
// 【注】tl_rand32：把 Philox 的 32 位输出变成 (0, 1) 内的 float，逐位等同 vLLM 的 tl_rand32(seed, offset, includes_zero=False)。
// vLLM's tl_rand32(seed, offset, includes_zero=False): tl.rand's uniform from the int32 draw, at least TL_RAND_MIN
__device__ __forceinline__ float tl_rand32(uint64_t seed, uint64_t offset) {
  const int32_t x = (int32_t)philox_randint(seed, offset);
  // 【注】x ^ (x >> 31)：x 为负时（算术右移得全 1）等于 ~x = -x - 1，非负时不变；结果落在 [0, 2^31 - 1]。
  const int32_t y = x ^ (x >> 31);  // (x < 0: -x - 1)
  // 【注】__fmul_rn：明确"就近舍入、不与其它运算融合成 FMA"，与 Triton 生成的指令一致；再与 TL_RAND_MIN 取 max 去掉 0。
  return fmaxf(__fmul_rn((float)y, TL_RAND_SCALE), TL_RAND_MIN);
}
// 【注】log1p_tri(a) = log(1 + a)，逐条复刻 libdevice 的 log1pf（Triton 内联、flush-to-zero 版本）。
// 【注】大致步骤：把 1 + a 分解成 2^e × m（m 落在 [0.75, 1.5) 附近，0x3F400000 = 0.75），令 r = m - 1，
// 【注】用多项式逼近 log(1 + r)，再加上 e × ln2（0x3F317218 是 ln2 的 fp32 位模式）。十六进制常数都直接抄自 PTX，保证与 Triton 结果逐位相同。
// 【注】本文件只在 a ∈ (-1, 0] 上用它（a = -u 或 -ratio）。
// libdevice's log1pf as Triton inlines it (ftz), on a in (-1, 0]
__device__ __forceinline__ float log1p_tri(float a) {
  // 【注】__fadd_rz：向零舍入的加法，与 libdevice 一致。
  const float t = __fadd_rz(a, 1.0f);
  // 【注】e：1 + a 相对 0.75 的指数差，只保留指数位（& 0xFF800000，含符号位）。
  const int e = (__float_as_int(t) - 0x3F400000) & 0xFF800000;  // add.s32 -1061158912; and -8388608
  const float m = __int_as_float(__float_as_int(a) - e);
  const float s4 = __int_as_float(0x40800000 - e);  // 1082130432 - e
  const float r = __fadd_rn(__fmaf_rn(0.25f, s4, -1.0f), m);
  // 【注】1.1920928955078125e-07 = 2^-23：把"移到指数位上的整数 e"换算成真正的指数值（浮点数）。
  const float ie = __fmul_rn((float)e, 1.1920928955078125e-07f);  // 0f34000000
  float p = __fmaf_rn(__int_as_float(0xBD39BF78), r, __int_as_float(0x3DD80012));
  p = __fmaf_rn(p, r, __int_as_float(0xBE0778E0));
  p = __fmaf_rn(p, r, __int_as_float(0x3E146475));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2A68DD));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CAF9E));
  p = __fmaf_rn(p, r, __int_as_float(0xBE800042));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAAE6));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  float y = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  // 【注】特殊值：位模式按无符号数 >= 0x7F800000 说明 a 为负或 a 是 inf/NaN。这时 a < -1、+inf、NaN 用 a*inf + inf 得到 NaN/inf，-0 返回 -0，与 libdevice 相同。
  if (!((uint32_t)__float_as_int(a) < 0x7F800000u)) {  // a < 0 or not finite (setp.lt.u32 a, 0x7f800000)
    if (!(__float_as_int(a) < (int)0xBF800001)) y = __fmaf_rn(a, INFINITY, INFINITY);
    if (a == 0.f) y = -0.0f;
  }
  return y;
}
// 【注】log_tri(a) = log(a)，逐条复刻 libdevice 的 logf（ftz 版本），a > 0。思路同上：区间约化（0x3F2AAAAB ≈ 2/3）+ 多项式 + e × ln2。
// 【注】次正规数（< 2^-126）先乘 2^23 放大，指数再减 23。
// libdevice's logf as Triton inlines it (ftz), on a > 0
__device__ __forceinline__ float log_tri(float a) {
  const bool is_subnormal = a < 1.17549435e-38f;  // 0f00800000
  const float x = is_subnormal ? a * 8388608.0f : a;
  const float bias = is_subnormal ? -23.0f : 0.0f;
  const int e = (__float_as_int(x) - 0x3F2AAAAB) & 0xFF800000;  // add.s32 -1059760811
  const float m = __int_as_float(__float_as_int(x) - e);
  const float ie = __fmaf_rn((float)e, 1.1920928955078125e-07f, bias);
  const float r = __fadd_rn(m, -1.0f);
  float p = __fmaf_rn(__int_as_float(0xBE055027), r, __int_as_float(0x3E1039F6));
  p = __fmaf_rn(p, r, __int_as_float(0xBDF8CDCC));
  p = __fmaf_rn(p, r, __int_as_float(0x3E0F2955));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2AD8B9));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CED0B));
  p = __fmaf_rn(p, r, __int_as_float(0xBE7FFF22));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAA78));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  float y = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  // 【注】a 为 inf/NaN（或非正，但调用方保证 a > 0）时返回 inf/NaN，与 libdevice 一致。
  if (!((uint32_t)__float_as_int(x) < 0x7F800000u)) y = __fmaf_rn(x, INFINITY, INFINITY);
  return y;
}
// 【注】【Gumbel-max 技巧】给每个类别 i 的 logit 加上独立的 Gumbel 噪声 g_i = -log(-log(U_i))，再取 argmax，
// 【注】得到的 i 恰好服从 softmax(logit) 分布。于是"按分布采样"变成"加噪声后求最大值"，可以把词表切片并行求局部最大、再合并（见阶段 B/C）。
// 【注】这里写成 -log(-log1p(-u))（= -log(-log(1-u))，1-u 与 u 同分布），与 vLLM gumbel.py 的 fp32 版一致：精度好的那端落在 u→0。
// 【注】key 是本行的 Philox key，offset 是 token id t：同一行里每个 token 一个独立的噪声。
// the Gumbel noise of token t under a Philox key: -log(-log1p(-u)), u = tl_rand32 of the key at offset t (vLLM's
// gumbel_noised_argmax: the key tl.randint(seed, pos))
__device__ __forceinline__ float ss_gumbel(uint64_t key, int64_t t) {
  return -log_tri(-log1p_tri(-tl_rand32(key, (uint64_t)t)));
}


// 【注】SS_MAX_T：一步最多 16 行 logits（1 + draft 数）；输出 state 缓冲区按 16 行分配。
constexpr int SS_MAX_T = 16;  // a step's logits rows at most (1 + the drafts)
// 【注】SS_F4：draft logits 是 fp32，一个 16 字节向量（float4）4 个。
constexpr int SS_F4 = 4;      // floats per 16-byte vector of the draft logits
// 【注】SS_VEC：target logits 是 bf16，一个 16 字节向量 8 个。
constexpr int SS_VEC = LP_VEC_BYTES / (int)sizeof(__nv_bfloat16);  // logits per 16-byte vector
// 【注】SS_SLICE_ELEMS：阶段 B 每个 SM 负责的词表片最多 2048 个 token（schedule.py 断言 SM 数 × 2048 >= V）。
constexpr int SS_SLICE_ELEMS = 2048;  // a slice's elements of the resampled row at most (slices >= V / 2048)
// 【注】SS_NOISE_KEY_HI：重采样 token 的 Gumbel 噪声 key = philox_randint(seed, pos) 再把高 32 位置成 1。
// 【注】原因（英文注释的意思）：draft 采样它的 token 时用的噪声 key 是 tl.randint(seed, pos)（高位为 0）；vLLM 的 resample 复用同一个 key。
// 【注】但"draft 被拒绝"这件事本身与 draft 当时抽到的噪声相关，复用同一份噪声去抽残差分布，会让结果偏离 draft 偏爱的 token（有偏）。
// 【注】把高位设为 1 换成一份独立的噪声，消除这种相关。因此重采样出的 token 与 vLLM 的不逐位一致，这是有意为之。
// the resampled token's Philox key: the draft's noise key (tl.randint(seed, pos)) with high word 1, so that its noise
// is apart from the draft's (the draft's noise is conditioned by the rejected draft's draw: reused, as vLLM's resample
// does, its sample of the residual leans away from the tokens the draft favored)
constexpr uint64_t SS_NOISE_KEY_HI = 1ull << 32;

// 【注】【top-p（nucleus）在 kernel 里怎么做】top-p 的定义：把 token 按概率从大到小排，保留最短的前缀使累计概率达到 top_p，其余概率置 0 再归一化。
// 【注】本实现精确定义为：按 logit 降序、同 logit 时 index 大的在前排序；一个 token 被保留，当且仅当排在它前面的总质量 < top_p × S（S 是整行 sum exp）。
// 【注】完整排序 V（< 2^18）个 token 太贵，这里利用 logits 是 bf16 这一点：bf16 只有 65536 种取值，同一取值的 token 概率完全相同。
// 【注】所以只要统计"每个取值有多少个 token"（直方图，一个取值一个 bin），从最大的 bin 往下累加质量，第一个让累计质量达到目标的 bin 就是"穿越点"（crossing）；
// 【注】穿越点之上的 bin 全保留，穿越点这个 bin 里按 index 从大到小保留够数的若干个，阈值记为 (order, index)。
// 【注】质量用整数表示：exp(x - max) × 2^40 四舍五入成 uint64（单位是 max 那个 token 质量的 2^-40）。整数加法满足结合律，
// 【注】所以不管线程/SM 以什么顺序累加，结果都完全一样（确定性）；V < 2^18，总和 < 2^58，不会溢出。
// 【注】窗口：只统计 logit 在 max 往下 log(V / (1 - top_p)) + 1 以内的 token。窗口外的 token 质量都 < max 质量 × (1-top_p)/(V·e)，
// 【注】总和 < (1 - top_p)·S，所以窗口内的质量已经超过 top_p·S，穿越点一定在窗口内，窗口外的 token 一定不被保留。
// The nucleus of a target row (top_p < 1; 1: every token): its tokens by logit, of equal logits the higher index first,
// each kept while the mass ranked above it is below top_p of the row's sum of exp; masses exp(x - max) in integer units
// of 2^-40 of the max's, counted by bin (a logit each) over the window within log(V / (1 - top_p)) + 1 of the max.
// 【注】SS_MASS_ONE = 2^40：max 那个 token 的质量。
constexpr float SS_MASS_ONE = 1099511627776.0f;  // 2^40
// 【注】窗口在 log(V / (1 - top_p)) 之外多留的余量（1，自然对数单位）。
constexpr float SS_WINDOW_MARGIN = 1.0f;         // the window past log(V / (1 - top_p))
// 【注】SS_HIST_BINS：每个 chunk 的直方图从自己的 max 往下最多 4096 个 bin（英文注释：V < 2^18 时窗口最多跨 3843 个 bin）。
constexpr int SS_HIST_BINS = 4096;               // a chunk's bins below its max's (a window spans <= 3843: V < 2^18)
// 【注】计数用 16 位，两个 bin 挤一个 uint32 字，节省共享内存。
constexpr int SS_HIST_WORDS = SS_HIST_BINS / 2;  // (16-bit counts, two a word)
// 【注】"微小 logit"（micro）：绝对值 < 2^-10 且不为 0 的 logit。117 是 2^-10 在 bf16 里的指数字段（117 - 127 = -10）。
// 【注】0 附近的 bf16 取值极密（指数一直到 2^-133），如果每个取值一个 bin，窗口跨 0 时 bin 数会爆掉；所以把正的微小值合成 bin 1、负的合成 bin -1，单独处理。
constexpr int SS_MICRO_EXP = 117;                // the bf16 exponent of 2^-10
// 【注】bf16 有 7 位尾数，所以每个指数下有 128 个取值。
constexpr int SS_MANT = 128;                     // bf16 mantissas per exponent
// 【注】"order"（序）：把 bf16 的 16 位映射成随值单调递增的 uint16（与 logprobs.cuh 的 lp_key 同一技巧，只是 16 位）。
// 【注】SS_ORDER_ZERO = 0x8000 是 0 的序；SS_ORDER_POS 是 +2^-10 的序（最小的、拥有独立 bin 的正数）；SS_ORDER_NEG 是 -2^-10 的序（最大的、拥有独立 bin 的负数）。
// the orders (ss_order) of zero, of the smallest positive logit with a bin of its own and of the largest negative one
constexpr int SS_ORDER_ZERO = 0x8000, SS_ORDER_POS = SS_ORDER_ZERO + SS_MICRO_EXP * SS_MANT,
              SS_ORDER_NEG = SS_ORDER_ZERO - 1 - SS_MICRO_EXP * SS_MANT;
// 【注】bin 的编号从 -SS_BIN_TOP 到 SS_BIN_TOP（SS_BIN_TOP 是最大 order 0xFFFF 的 bin）；行直方图的下标（place）= SS_BIN_TOP - bin，
// 【注】即越大的值下标越小。SS_ROW_BINS = 35587（schedule.py 里同名常数），覆盖所有可能的 bin。
// a row's histogram: every bin of a 16-bit order (place SS_BIN_TOP - bin), the window from the max's place on
constexpr int SS_BIN_TOP = 0xFFFF - SS_ORDER_POS + 2, SS_ROW_BINS = 2 * SS_BIN_TOP + 1;
// 【注】SS_MICRO_CAP：每个 chunk 记录最多 32 个窗口内微小 logit 的 bf16 位；超过时，整行的微小质量改为直接扫描整行计算（见 ss_micro_mass）。
// a chunk's list of its micro logits (logits of unit spread hold about V / 2^11 of them in a row); past the list the
// row's masses of them come from the row itself
constexpr int SS_MICRO_CAP = 32;
// 【注】SS_BATCH：扫描整行时，每个线程同时发出 8 个 16 字节 load（提高内存并行度）。SS_RUN：求穿越点时每个线程一轮处理 4 个 bin。
constexpr int SS_BATCH = 8;  // 16-byte loads a thread has in flight in a sweep over a row
constexpr int SS_RUN = 4;    // a thread's bins per round of the crossing's scan (their exps at once)
// 【注】一个 chunk 最多 2048 × 8 = 16384 个 logit < 2^16，所以 16 位计数不会溢出。
static_assert(LP_CHUNK_VECS * SS_VEC < 1 << 16, "a chunk's counts in 16 bits");

// 【注】用 PTX set.* 产生全 1 / 全 0 掩码的比较：ss_eq（32 位相等）、ss_ge64（64 位无符号 >=）。
// a == b, a >= b (64-bit) as all-ones / zero masks (set.*)
__device__ __forceinline__ uint32_t ss_eq(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("set.eq.u32.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t ss_ge64(uint64_t a, uint64_t b) {
  uint32_t r;
  asm("set.ge.u32.u64 %0, %1, %2;" : "=r"(r) : "l"(a), "l"(b));
  return r;
}
// 【注】bf16 的符号位、幅值位掩码。
constexpr uint32_t SS_SIGN16 = 0x8000u;  // a bf16's sign bit
constexpr uint32_t SS_MAG16 = 0x7FFFu;   // its magnitude bits
// 【注】ss_order：bf16 位模式 → 单调序。负数：幅值位取反、符号位清零，落在 [0, 0x7FFF]，绝对值越大序越小；非负：置符号位，落在 [0x8000, 0xFFFF]。-0 当作 +0（序 0x8000）。
// a bf16 logit's order: its 16 bits b as an increasing uint16 (negative: inverted, else the sign set), -0 as 0
__device__ __forceinline__ uint32_t ss_order(uint32_t b) {
  // 【注】若 b == 0x8000（-0），把符号位清掉变成 +0。
  b &= ~(ss_eq(b, SS_SIGN16) & SS_SIGN16);
  // 【注】(int32)(b << 16) >> 31：把 bf16 的符号位扩成全 1/全 0；& 0x7FFF 后负数异或翻转幅值位；最后异或 0x8000 翻转符号位。
  return (b ^ ((uint32_t)((int32_t)(b << 16) >> 31) & SS_MAG16)) ^ SS_SIGN16;
}
// 【注】ss_logit：ss_order 的逆。k >= 0x8000（正）时 (k>>15)-1 = 0，只翻符号位；否则还要翻幅值位。<< 16 放到 float 高半得到 bf16 对应的 float。
// the logit of an order
__device__ __forceinline__ float ss_logit(uint32_t k) {
  return __uint_as_float((k ^ SS_SIGN16 ^ (((k >> 15) - 1u) & SS_MAG16)) << 16);
}
// 【注】ss_bin：order → bin。|x| >= 2^-10 的每个取值各占一个 bin（随值递增，正数从 2 开始，负数从 -2 开始往下）；
// 【注】正的微小值全归 bin 1，负的微小值全归 bin -1，0 归 bin 0。用掩码拼接两段（正/负）代替分支。
// an order's bin: one per logit of magnitude 2^-10 or more (increasing with it), the smaller ones 1 (positive) and -1
// (negative), zero 0
__device__ __forceinline__ int ss_bin(uint32_t k) {
  const int o = (int)k;
  // 【注】第一项只在 o > 0 的序（正数）时有效：o >= POS 时 o - POS + 2 >= 2，微小正数取 max 得 1；第二项只在负数时有效，对称地得到 <= -2 或 -1。
  return (max(o - SS_ORDER_POS + 2, 1) & (int)lp_lt(SS_ORDER_ZERO, o)) |
         (min(o - SS_ORDER_NEG - 2, -1) & (int)lp_lt(o, SS_ORDER_ZERO));
}
// 【注】ss_bin_order：bin → order（ss_bin 的逆），只对"一个 bin 一个取值"的 bin 有意义（bin 0 → 0 的序；bin ±1 返回 0，调用方不会用它）。
// a bin's order (a bin of one logit: not 1 or -1)
__device__ __forceinline__ uint32_t ss_bin_order(int j) {
  return ((uint32_t)(j + SS_ORDER_POS - 2) & lp_lt(1, j)) | ((uint32_t)(j + SS_ORDER_NEG + 2) & lp_lt(j, -1)) |
         ((uint32_t)SS_ORDER_ZERO & lp_lt(-1, j) & lp_lt(j, 1));
}
// 【注】ss_mass：logit x 在 max 为 m 的行里的整数质量 round(exp(x - m) × 2^40)。exp_tri 与 Triton 的 tl.exp 逐位一致。
// a logit's mass in its row of max m
__device__ __forceinline__ unsigned long long ss_mass(float x, float m) {
  return __float2ull_rn(exp_tri(x - m) * SS_MASS_ONE);
}

// 【注】SsFact：每行一个，由阶段 A 里该行 chunk 0 的 0 号线程写入。tok：这一行要验证的 draft token（bonus 行为 0）；pos：这一行的位置（用作随机数 offset）；
// 【注】xt：target 在这一行对 tok 的 logit；xd：draft 对应行对 tok 的 logit。pad 补齐到 32 字节，方便用两个 16 字节 load 读。
// what a row's phases need of its tokens (CTA (row, 0) in A): its draft token (row T - 1: 0), the position, the
// target's and the draft's logits of the draft token
struct SsFact {
  int64_t tok, pos;
  float xt, xd, pad[2];
};
// 【注】SsPart：target 某行某个 chunk 的结果（阶段 A 写，按 item = SM 编号存放）。m/s：chunk 的 max 与 sum exp；
// 【注】bins：chunk 窗口跨的 bin 数；micro：chunk 窗口内微小 logit 的个数（可能超过 32）；mlist：前 32 个微小 logit 的 bf16 位。
// a target chunk's max and sum of exp, its window's bins and its micro logits in the window (count, bf16 bits) (A)
struct alignas(16) SsPart {
  float m, s;
  uint32_t bins, micro;
  uint16_t mlist[SS_MICRO_CAP];
};
// 【注】SsRow：每行的 nucleus 和接受测试结果，由该行最后完成的 chunk 写入，阶段 B/C 读取。
// 【注】accept：这一行的 draft 是否被接受（1/0）；key/idx：nucleus 阈值，(order, index) >= (key, idx) 的 token 被保留；
// 【注】tlse：log(nucleus 的总质量)（以 logit 为单位，= M + log(质量/2^40)），用于把 target logit 归一化成 log p；dlse：draft 行的 log-sum-exp，用于得到 log q。
// a row's nucleus and test (A's last chunk of the row): whether its draft token is accepted, the nucleus' threshold
// (the tokens at or above (order, index) kept), the log of the target's nucleus mass and of the draft's sum of exp
struct SsRow {
  uint32_t accept, key, idx;
  float tlse, dlse;
  uint32_t pad[3];
};

// 【注】SsStepWord：step record（每步的参数记录，见 common/csrc/step.cuh）里 [SR_SS, SR_SS + 12) 这些 int32 字的含义，由 nvfp4/step.py 的 launch() 填写
// 【注】（数据来自 runner.py SpecSampler.inputs）：5 个设备地址（各占两个 int32 字拼成 uint64）——draft logits、logits_indices、seed、input_ids、positions；
// 【注】SS_SLOT：本次 launch 的输出 ring 槽号；SS_TOP_P：请求的 top_p（fp32 位模式）。合法的 top_p 在 (0, 1]，位模式非 0，所以用 0 表示"这一步不由 kernel 采样，交给 vLLM"。
// the spec sampler's step words at SR_SS (step.py SS_*): the request's draft logits [T - 1, V], V2's logits indices,
// its seed, the step's input ids and positions (uint64 addresses), the output ring slot, the request's top_p (fp32
// bits; 0: the launch leaves the sampling to vLLM)
enum SsStepWord : int { SS_DRAFT = 0, SS_LIDX = 2, SS_SEED = 4, SS_IDS = 6, SS_POSV = 8, SS_SLOT = 10, SS_TOP_P = 11 };

// 【注】SsArgs：各阶段的参数，由 ss_args() 从描述符和 step record 拼出来，放在共享内存里供组内所有线程读。
struct SsArgs {
  // 【注】logits：target 的 T 行 logits（LM head 在本次 launch 写入），bf16，行跨度 stride。
  const __nv_bfloat16* logits;     // [T, V] the target's
  int64_t stride;
  // 【注】draft：draft 模型这一步的 logits [T-1, V]，fp32，未除温度（温度为 1，无所谓）。来自 vLLM speculator.draft_logits[req]。
  const float* draft;              // [T - 1, V] the request's draft logits (pre-temperature: temperature 1)
  int64_t draft_stride;
  // 【注】input_ids：vLLM V2 的 input batch 的 token；第 i+1 行 logits 对应的输入 token 就是第 i 行要验证的 draft（输入是"上一个 token + 7 个 draft"）。
  const int32_t* input_ids;        // V2's input batch: the step's tokens (logit i + 1's: the draft verified by row i)
  // 【注】positions：每个输入 token 的位置；logits_indices：logits 第 i 行对应 input batch 里的哪个 token。
  const int64_t* positions;
  const int64_t* logits_indices;
  // 【注】seed：请求的采样种子（vLLM sampling_states.seeds），Philox 的 key。
  const int64_t* seed;             // the request's sampling seed
  float top_p;                     // the request's
  // 【注】V：词表大小；T：本步行数；chunks：每行切成几块（阶段 A 每个 SM 一块）。
  int V, T, chunks;                // chunks per row
  // 【注】以下都是 schedule.py add_spec_sample 分配的临时缓冲区（scratch），常驻、跨 launch 复用；注释里的 A/B 表示由哪个阶段写。
  SsPart* part;                    // [T * chunks] the target chunks' (scratch, A)
  uint32_t* hist;                  // [T * chunks][SS_HIST_WORDS] their histograms (scratch, A)
  // 【注】rhist：每行的直方图（全部 bin），由各 chunk 原子累加，该行最后的 chunk 读完后清零，保证下一步开始时为 0。
  uint32_t* rhist;                 // [T][SS_ROW_BINS] the rows' (scratch: A's chunks add, the row's last reads, zeroes)
  float2* dpart;                   // [(T - 1) * chunks] the draft rows' chunk (max, sum of exp) (scratch, A0)
  // 【注】amax：阶段 B 每个 slice 的 argmax 键，阶段 C 合并。
  unsigned long long* amax;        // [slices] the resample's per-slice argmax keys (scratch, B)
  SsFact* facts;                   // [T] per row its draft token's facts (scratch, A)
  SsRow* rows;                     // [T] per row its nucleus and test (scratch, A's last chunk of the row)
  // 【注】chunks_done：每行完成的 chunk 计数，最后一个 chunk 把它复位为 0。
  uint32_t* chunks_done;           // [T] per row its chunks done (scratch, A; the last one back to 0)
  // 【注】以下是输出，指向设备端输出 ring 的当前槽：sampled 是这一步的 sampled_token_ids（T 个 int64），num_sampled / num_rejected 各 1 个 int32。
  int64_t* sampled;                // [T] out: the request's row of sampled_token_ids
  int32_t* num_sampled;            // [1] out
  int32_t* num_rejected;           // [1] out (the step's logits less num_sampled: a decode step, no chunked prefill)
};

// 【注】SsSmem：一组线程（一个 SM 的 prologue warps）在各阶段用的共享内存。真实运行时放在 megakernel 的 B 缓冲区（LM head 完成后空闲），
// 【注】dry run（预热）时放在较小的 staging 缓冲区，所以小字段放前面：dry run 只碰到前面几 KB（megakernel.cu 用 static_assert 检查）。
// 【注】注释里 "A:" 表示阶段 A 的 chunk 用，"row:" 表示该行最后的 chunk 计算整行 nucleus 时用。
// A group's shared memory for the phases; the small fields first: a dry run touches the first few KB only
template <int NTH>
struct SsSmem {
  static constexpr int W = LpGrp<NTH>::WARPS;
  // 【注】bar：TMA 批量拷贝 chunk 的 mbarrier；mn：chunk 窗口内微小 logit 计数；is_last_chunk：本 chunk 是否是该行最后完成的。
  uint64_t bar;                          // A: the chunk's bulk copy
  uint32_t mn;                           // A: the chunk's micro logits in the window
  uint32_t is_last_chunk;                // A: whether the chunk is its row's last done
  uint16_t ml[SS_MICRO_CAP];             // A: their bf16 bits (the first SS_MICRO_CAP)
  // 【注】list_overflowed：有没有 chunk 的微小 logit 超过 32 个（需要扫描整行）。
  int list_overflowed;                   // row: whether a chunk's list overflowed
  // 【注】f/u：组内归约的每 warp 中间结果（float 或 64 位整数）。
  float f[W];                            // per warp: a max or a sum
  unsigned long long u[W];               // per warp: a key or an integer sum
  // 【注】整行的 max、sum exp，以及 draft 行的 log-sum-exp。
  float m, s, dlse;                      // row: its max and sum of exp, the draft row's log of its sum of exp
  // 【注】micro[0]/micro[1]：整行窗口内正/负微小 logit 的总质量（即 bin 1 和 bin -1 的质量）。
  unsigned long long micro[2];           // row: the masses of its logits below 2^-10 in magnitude (positive, negative)
  // 【注】goal：要达到的 nucleus 质量；above：穿越点以上的累计质量。
  unsigned long long goal, above;        // row: the nucleus' mass to reach, the mass above the crossing
  // 【注】cross：穿越点 bin 相对行 max 的 bin 往下数第几个。
  int cross;                             // row: the crossing's bin below the row max's
  // 【注】key/n：穿越点 logit 的 order 和个数；tie/rank/holder/rest：寻找"同值 token 里第几个"时的中间量。
  uint32_t key, n, tie, rank;            // row: crossing logit's order and count, a walk's index or exponent, a rank
  uint32_t holder, rest;                 // row: the thread whose share holds a walk's logit, the logits left to pass
  // 【注】delta[c]：chunk c 的 max 的 bin 在行 max 的 bin 之下多少个（用于把 chunk 直方图对齐到行直方图）。rend：行直方图被写到的最远位置（用于清零）。
  int delta[LP_MAX_CHUNKS];              // row: each chunk's bins below the row max's
  int rend;                              // row: where the chunks' bins in its histogram end (below the max's place)
  // 【注】em / mc：微小 logit 精确定位穿越点时，按指数累加的质量、某个指数下按尾数统计的个数。
  unsigned long long em[SS_MICRO_EXP];   // row: the masses of its micro logits of a sign by exponent
  uint32_t mc[SS_MANT];                  // row: the counts of an exponent's micro logits by mantissa
  // 【注】hist：chunk 的直方图（16 位计数两两一字），16 字节对齐以便整块拷到全局内存。
  alignas(16) uint32_t hist[SS_HIST_WORDS];  // A: the chunk's counts by bin below its max's (16-byte copies)
  // 【注】x：chunk 的 logits（TMA 拷入）；整行阶段复用它来放行直方图在窗口内的计数（uint32）。
  uint4 x[LP_CHUNK_VECS];                // A: the chunk; row: its counts by bin (uint32)
};

// 【注】ss_row_reduce：lane c 持有 chunk c 的 (m, s)（无效 lane 是 (-inf, 0)），xor 蝶形归约后每条 lane 都得到整行的 (max, sum exp)。
// 【注】因为配对的两条 lane 合并的是同样两个值、lp_combine 满足交换律，所以任何 CTA 算出的结果都逐位相同（确定性）。
// a row's (max, sum of exp) over its chunks' (m, s) (lane c: chunk c's; dead lanes (-inf, 0)) by an xor butterfly:
// partners combine the same two values (lp_combine commutes), so every lane, of any CTA, ends with the same result
__device__ __forceinline__ void ss_row_reduce(float& m, float& s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lp_combine(m, s, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, s, o));
}
// 【注】读 target 第 r 行 token tok 的 logit（bf16 转 float）/ draft 第 r 行 token tok 的 logit（fp32）。
// logit `tok` of target row r / draft row r
__device__ __forceinline__ float ss_target(const SsArgs& a, int r, int64_t tok) {
  return __bfloat162float(a.logits[(int64_t)r * a.stride + tok]);
}
__device__ __forceinline__ float ss_draft(const SsArgs& a, int r, int64_t tok) { return a.draft[(int64_t)r * a.draft_stride + tok]; }
// 【注】ss_draft_token：第 r 行要验证的 draft token = input_ids[logits_indices[r + 1]]。最后一行（bonus 行）没有 draft：
// 【注】min 防止越界读，再用 lp_lt(r, T-1) 掩码把结果清成 0。
// the draft token logit row r verifies (row T - 1: none, 0)
__device__ __forceinline__ int64_t ss_draft_token(const SsArgs& a, int r) {
  return (int64_t)a.input_ids[a.logits_indices[min(r + 1, a.T - 1)]] & (int64_t)(int32_t)lp_lt(r, a.T - 1);
}
// 【注】ss_window：窗口深度 log(V) - log(1 - top_p) + 1（只在 top_p < 1 时用）。
// the depth below a row's max past which its tokens are never kept (top_p < 1)
__device__ __forceinline__ float ss_window(const SsArgs& a) {
  return logf((float)a.V) - logf(1.0f - a.top_p) + SS_WINDOW_MARGIN;
}
// 【注】ss_bottom：窗口下界 lo 之上的最低 bin。先把 lo 向下舍入到 bf16，取它的 bin 再加 1；若落在 -1..1（0 附近）就返回 -1，把 bin 1、0、-1 整个包含进来。
// the lowest bin of a logit above lo (bins 1, 0, -1 whole when lo falls in them)
__device__ __forceinline__ int ss_bottom(float lo) {
  const int low_bin = ss_bin(ss_order(__bfloat16_as_ushort(__float2bfloat16_rd(lo))));
  return low_bin >= -1 && low_bin <= 1 ? -1 : low_bin + 1;
}
// 【注】ss_load_fact / ss_load_row：读另一个 SM 写的 SsFact / SsRow。用两个 16 字节 __ldcg（只走 L2，跳过 L1）：
// 【注】L1 不与其它 SM 保持一致，跨 SM 的数据必须从 L2 读。memcpy 只是把寄存器里的字重新解释成结构体，编译后没有额外开销。
// a row's fact / outcome as another SM published it (two 16-byte loads past L1)
__device__ __forceinline__ SsFact ss_load_fact(const SsFact* p) {
  static_assert(sizeof(SsFact) == 2 * sizeof(uint4), "SsFact: two 16-byte words");
  const uint4 w[2] = {__ldcg(reinterpret_cast<const uint4*>(p)), __ldcg(reinterpret_cast<const uint4*>(p) + 1)};
  SsFact f;
  memcpy(&f, w, sizeof(f));
  return f;
}
__device__ __forceinline__ SsRow ss_load_row(const SsRow* p) {
  static_assert(sizeof(SsRow) == 2 * sizeof(uint4), "SsRow: two 16-byte words");
  const uint4 w[2] = {__ldcg(reinterpret_cast<const uint4*>(p)), __ldcg(reinterpret_cast<const uint4*>(p) + 1)};
  SsRow o;
  memcpy(&o, w, sizeof(o));
  return o;
}
// 【注】ss_accepted：本步被接受的 draft 个数 ra（一个 warp 的所有 lane 都执行、都得到结果）。
// 【注】lane i（i < K）读第 i 行的 accept；__ballot_sync 得到 32 位掩码，取反后 __ffs 找第一个"没被接受"的 lane，减 1 得到 0-based 下标。
// 【注】lane >= K 恒为未接受，所以全部接受时结果是 K（第 K 行就是 bonus 行）。这就是"从前往后验证、遇到第一个拒绝即停"。
// the step's accepted prefix (a warp, every lane): the first row whose test failed, K = T - 1 when none did (the bonus
// row is sampled)
__device__ __forceinline__ int ss_accepted(const SsArgs& a, int lane) {
  const int K = a.T - 1;
  const bool is_accepted = lane < K && __ldcg(&a.rows[min(lane, K - 1)].accept) != 0u;
  return __ffs(~__ballot_sync(FULL_MASK, is_accepted)) - 1;
}

// 【注】组内归约（所有线程都要到 barrier，所有线程都拿到结果，归约树固定所以结果确定）：
// 【注】ss_cta_max_f（float 最大值）、ss_cta_sum_f（float 求和）、ss_cta_max（64 位键最大值）、ss_cta_exscan（64 位整数按线程顺序的前缀和 + 总和）。
// 【注】做法相同：先 warp 内 shuffle 归约，lane 0 把 warp 结果写进 sh.f / sh.u，同步后每个线程按固定顺序把各 warp 的结果合起来。
// The group's reductions of every thread's v (all threads at the barriers, every thread gets the result; deterministic
// trees): the max of floats, the sum of floats, the max of keys, the exclusive prefix sum of integers in thread order
// and their total
template <int NTH>
__device__ __forceinline__ float ss_cta_max_f(const LpGrp<NTH>& g, SsSmem<NTH>& sh, float v) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const int warp = g.tid >> 5, lane = g.tid & 31;
  // 【注】warp 内 xor 蝶形求最大值。
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
  // 【注】第一次同步：确保上一次归约里读 sh.f 的线程都读完了，才能覆盖它。
  g.sync();  // (sh.f's earlier readers done)
  if (lane == 0) sh.f[warp] = v;
  g.sync();
  // 【注】每个线程按 warp 0, 1, 2... 的固定顺序合并，所以每个线程得到完全相同的结果。
  v = sh.f[0];
#pragma unroll
  for (int w = 1; w < W; w++) v = fmaxf(v, sh.f[w]);
  return v;
}
template <int NTH>
__device__ __forceinline__ float ss_cta_sum_f(const LpGrp<NTH>& g, SsSmem<NTH>& sh, float v) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const int warp = g.tid >> 5, lane = g.tid & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
  g.sync();
  if (lane == 0) sh.f[warp] = v;
  g.sync();
  v = sh.f[0];
#pragma unroll
  for (int w = 1; w < W; w++) v += sh.f[w];
  return v;
}
template <int NTH>
__device__ __forceinline__ unsigned long long ss_cta_max(const LpGrp<NTH>& g, SsSmem<NTH>& sh, unsigned long long v) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const int warp = g.tid >> 5, lane = g.tid & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long ov = __shfl_xor_sync(FULL_MASK, v, o);
    v = ov > v ? ov : v;
  }
  g.sync();
  if (lane == 0) sh.u[warp] = v;
  g.sync();
  v = sh.u[0];
#pragma unroll
  for (int w = 1; w < W; w++) v = sh.u[w] > v ? sh.u[w] : v;
  return v;
}
// 【注】ss_cta_exscan：线程 tid 得到"所有编号比它小的线程的 v 之和"（排他前缀和），total 得到全组总和。
template <int NTH>
__device__ __forceinline__ unsigned long long ss_cta_exscan(const LpGrp<NTH>& g, SsSmem<NTH>& sh, unsigned long long v,
                                                            unsigned long long& total) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const int warp = g.tid >> 5, lane = g.tid & 31;
  // 【注】warp 内包含式前缀和（Hillis-Steele）：每步加上 lane - o 的值，lane < o 时没有前驱，用掩码清 0。
  unsigned long long inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) inc += __shfl_up_sync(FULL_MASK, inc, o) & lp_wide(~lp_lt(lane, o));
  g.sync();
  // 【注】lane 31 的包含式前缀和就是整个 warp 的和。
  if (lane == 31) sh.u[warp] = inc;
  g.sync();
  unsigned long long base = 0ull, all_sum = 0ull;
  // 【注】base：编号更小的 warp 的总和；all_sum：所有 warp 的总和。返回 base + 包含式前缀和 - 自己 = 排他前缀和。
#pragma unroll
  for (int w = 0; w < W; w++) base += sh.u[w] & lp_wide(lp_lt(w, warp)), all_sum += sh.u[w];
  total = all_sum;
  return base + inc - v;
}

// 【注】下面是各阶段的实现。每个阶段由一组 NTH 个线程（megakernel 里是一个 SM 的 prologue warps）处理一个 item，前提是上一阶段已全部完成（全局计数器保证）。
// 【注】is_dry_run（预热）：同样的代码、不写全局内存、只处理 chunk 的一个向量。megakernel 在 LM head 还在流式计算时先跑一遍 dry run，
// 【注】让这些每步只跑一次的代码提前进入指令缓存，否则它们在每步的尾部（关键路径上）才被冷启动取指。
// 【注】寄存器：这些阶段函数在 megakernel 的 ss_phase（__noinline__）里被调用，与 prologue 循环共享寄存器预算，多用寄存器会让循环状态溢出到 local memory。
// The phases, each run by a group of NTH threads on one item once the phase before is complete. is_dry_run: the phase's
// code without its global stores, on one vector of its chunk (a warm-up while the LM head streams). A phase's registers
// are the prologue loop's (ss_phase: an internal call): holding more spills the loop's state

// 【注】ss_item：item i → (row, chunk)，以及该 chunk 在这一行 bf16 logits 里负责的向量区间 [v0, v1)（均分 nvec 个向量）。
// 【注】在 megakernel 里 item 就是 SM 编号，所以 SM i 负责第 i / chunks 行的第 i % chunks 块。
// a's item i: its (row, chunk) and the chunk's vectors [v0, v1) of the row's bf16 logits
__device__ __forceinline__ void ss_item(const SsArgs& a, int i, int& row, int& chunk, int& v0, int& v1) {
  const int nvec = (a.V + SS_VEC - 1) / SS_VEC;
  row = i / a.chunks, chunk = i % a.chunks;
  v0 = (int)((int64_t)nvec * chunk / a.chunks), v1 = (int)((int64_t)nvec * (chunk + 1) / a.chunks);
}
// 【注】ss_draft_chunk：一组线程算 draft 第 r 行元素 [e0, e1) 的 (max, sum exp)，写到 *dst。
// 【注】两遍扫描（先 max，再 sum exp），循环不展开：寄存器少、代码只有一份。draft logits 是本次 launch 之前就写好的输入，所以可以用 __ldg（只读缓存）。
// The group's (max, sum of exp) of draft row r's elements [e0, e1) into *dst: rolled sweeps over the row's 16-byte
// vectors (the max, then the sum of exp; few registers, one copy of the code)
template <int NTH>
__device__ __forceinline__ void ss_draft_chunk(const LpGrp<NTH>& g, const SsArgs& a, int r, int e0, int e1, SsSmem<NTH>& sh,
                                               float2* dst) {
  const int tid = g.tid;
  const float4* d = reinterpret_cast<const float4*>(a.draft + (int64_t)r * a.draft_stride);
  // 【注】f0/f1：元素区间换算成 float4 向量区间（e1 向上取整，越界元素下面用掩码排除）。
  const int f0 = e0 / SS_F4, f1 = (e1 + SS_F4 - 1) / SS_F4;
  float m = -INFINITY;
  // 【注】第一遍：每个线程的 max，越界元素用 -inf 代替。
#pragma unroll 1
  for (int f = f0 + tid; f < f1; f += NTH) {
    const float4 q = __ldg(d + f);
    const float v[SS_F4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int e = 0; e < SS_F4; e++) m = fmaxf(m, lp_pick(lp_lt(f * SS_F4 + e, e1), v[e], -INFINITY));
  }
  // 【注】组内求整个 chunk 的 max。
  m = ss_cta_max_f(g, sh, m);
  float s = 0.f;
  // 【注】第二遍：exp(x - max) 求和，越界元素的 exp 按位与掩码清成 0。
#pragma unroll 1
  for (int f = f0 + tid; f < f1; f += NTH) {
    const float4 q = __ldg(d + f);
    const float v[SS_F4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int e = 0; e < SS_F4; e++) s += __uint_as_float(__float_as_uint(lp_exp_diff(v[e], m)) & lp_lt(f * SS_F4 + e, e1));
  }
  s = ss_cta_sum_f(g, sh, s);
  // 【注】0 号线程写出 (max, sum exp)。
  if (tid == 0) *dst = make_float2(m, s);
}
// 【注】阶段 A0：item = (row, chunk)，只处理 draft 的 K 行（row < T - 1），chunk 的切分与 target 相同（向量数按 bf16 算，再换成元素区间）。
// 【注】结果写到 dpart[row * chunks + chunk]，阶段 A 里该行最后的 chunk 用它算 draft 行的 log-sum-exp。在 megakernel 里它在 LM head 还在跑的时候执行。
// A0 (the megakernel: while the LM head streams, its inputs are the launch's): item i = (row, chunk) of the draft rows,
// the chunk's (max, sum of exp) into dpart
template <int NTH>
__device__ void ss_phase_a0(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int item) {
  int row, chunk, v0, v1;
  ss_item(a, item, row, chunk, v0, v1);
  if (row < a.T - 1) ss_draft_chunk(g, a, row, v0 * SS_VEC, min(v1 * SS_VEC, a.V), sh, &a.dpart[row * a.chunks + chunk]);
}

// 【注】ss_chunk_issue（0 号线程）：用 TMA 批量拷贝把 target 第 row 行的向量 [v0, v1) 异步搬进 sh.x，完成时 mbarrier 计数（同 logprobs.cuh lp_chunk_issue）。
// thread 0: the chunk's bulk copy (row x's vectors [v0, v1)) into sh.x on sh.bar (initialized here: one use per launch)
template <int NTH>
__device__ __forceinline__ void ss_chunk_issue(const __nv_bfloat16* x, int v0, int v1, SsSmem<NTH>& sh) {
  mbar_init(&sh.bar, 1);
  // 【注】让 mbarrier 的初始化对异步拷贝单元可见。
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const uint32_t bytes = (uint32_t)(v1 - v0) * LP_VEC_BYTES;
  // 【注】声明期望到达的字节数，然后发起拷贝；所有字节到齐时 mbarrier 的 phase 0 完成。
  mbar_expect_tx(&sh.bar, bytes);
  bulk_g2s(sh.x, reinterpret_cast<const uint4*>(x) + v0, bytes, &sh.bar);
}

// 【注】ss_crossing：在窗口的计数 cnt[0..span)（cnt[j] 是行 max 的 bin 往下第 j 个 bin 的 token 数）上找穿越点：
// 【注】从最高的 bin 往下累加质量，第一个"它之上的质量 + 它自己的质量 >= 目标 P"的 bin，写入 sh.cross，它之上的质量写入 sh.above，最终目标写入 sh.goal。
// 【注】每轮每个线程处理 SS_RUN 个相邻 bin，用组内前缀和定位。若整个窗口的质量都达不到 P（只可能是舍入误差，或微小 bin 的质量还没算），
// 【注】就做第二遍，目标改为窗口总质量，即穿越点取最后一个有质量的 bin。
// The window's crossing (cnt [span]: its counts by bin below the max's bin top): the first bin whose mass, with the
// masses above it, reaches the goal P, into sh.cross and sh.above, the goal into sh.goal (every thread); rounds of
// SS_RUN bins a thread from the top, and a second pass to the window's mass when P lies beyond it
template <int NTH>
__device__ void ss_crossing(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const uint32_t* cnt, int span, int top, float M,
                            unsigned long long P) {
  const int tid = g.tid;
  // 【注】sh.cross 和 sh.above 先置 0（没找到时的默认值）。
  if (tid == 0) sh.cross = 0, sh.above = 0ull;
  unsigned long long goal = P, carry = 0ull;
  // 【注】最多两遍；第一遍已经达到目标（carry >= goal）就不做第二遍。
#pragma unroll 1
  for (int pass = 0; pass < 2 && carry < goal; pass++) {
    goal = pass == 0 ? P : carry;
    carry = 0ull;
    // 【注】一轮处理 SS_RUN × NTH 个 bin；已找到（carry >= goal）就提前结束。
#pragma unroll 1
    for (int base = 0; base < span && carry < goal; base += SS_RUN * NTH) {
      const int j0 = base + tid * SS_RUN;
      unsigned long long w[SS_RUN], own_mass = 0ull, total;
#pragma unroll
      for (int q = 0; q < SS_RUN; q++) {
        // 【注】bin = top - j 是绝对 bin 号。bin ±1 是微小 bin，质量来自 sh.micro（正：micro[0]，负：micro[1]）；
        // 【注】其它 bin 里的 token 取值完全相同，质量 = 个数 × 单个质量。min(j, span-1) 防越界，越界的再用掩码清 0。
        const int j = min(j0 + q, span - 1), bin = top - j;
        const unsigned long long mass =
            (bin == 1 || bin == -1) ? sh.micro[bin < 0] : cnt[j] * ss_mass(ss_logit(ss_bin_order(bin)), M);
        w[q] = mass & lp_wide(lp_lt(j0 + q, span));
        own_mass += w[q];
      }
      // 【注】above：这一轮里本线程的 bin 之上的总质量 = 之前各轮的累计 carry + 本轮编号更小线程的质量（排他前缀和）；total 是本轮总质量。
      unsigned long long above = carry + ss_cta_exscan(g, sh, own_mass, total);
      // 【注】目标落在本线程的 SS_RUN 个 bin 里：逐个找出具体是哪一个。整组只有一个线程满足条件，所以写 sh.cross/sh.above 没有竞争。
      if (above < goal && goal <= above + own_mass) {
#pragma unroll
        for (int q = 0; q < SS_RUN; q++) {
          if (above < goal && goal <= above + w[q]) sh.cross = j0 + q, sh.above = above;
          above += w[q];
        }
      }
      carry += total;
    }
  }
  // 【注】sh.goal 记录最终使用的目标（第二遍时是窗口总质量）。
  if (tid == 0) sh.goal = goal;
  g.sync();
}
// 【注】ss_sweep：扫描一整行 V 个 bf16 logits（直接从全局内存，不经共享内存）。线程 tid 处理向量 tid, tid + NTH, ...，
// 【注】每次先同时发出 SS_BATCH 个 load 再逐个交给 fn(q, f) 处理（f 是向量下标）。__ldcg 走 L2：logits 是本次 launch 里别的 SM（LM head）写的。
// every thread's vectors f = tid, tid + NTH, .. of a row's V logits, SS_BATCH loads at once, each passed to fn(q, f)
template <int NTH, typename Fn>
__device__ __forceinline__ void ss_sweep(const uint4* x, int V, int tid, Fn&& fn) {
  const int nvec = (V + SS_VEC - 1) / SS_VEC;
#pragma unroll 1
  for (int f = tid; f < nvec; f += SS_BATCH * NTH) {
    uint4 q[SS_BATCH];
    // 【注】min(..., nvec - 1) 让越界的 load 读最后一个向量（安全地址），处理时再用 if 跳过。
#pragma unroll
    for (int k = 0; k < SS_BATCH; k++) q[k] = __ldcg(x + min(f + k * NTH, nvec - 1));
#pragma unroll
    for (int k = 0; k < SS_BATCH; k++)
      if (f + k * NTH < nvec) fn(q[k], f + k * NTH);
  }
}
// 【注】ss_micro_mass：算整行窗口内（> lo）正、负微小 logit 的总质量，写入 sh.micro[0] / sh.micro[1]（所有线程可见）。
// 【注】快路径：warp 0 的 lane c 读 chunk c 记录的微小 logit 列表（最多 32 个）求和；只要有一个 chunk 的列表溢出（个数 > 32），就退回慢路径：扫描整行。
// The masses of row r's logits below 2^-10 in magnitude (not zero) above the window's bottom lo, by sign, into
// sh.micro (every thread): from the chunks' lists (lane c: chunk c's), or with a list short of its chunk's from the row
template <int NTH>
__device__ void ss_micro_mass(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int r, float M, float lo) {
  const int lane = g.tid & 31;
  // 【注】快路径只用 warp 0。lane c 读 chunk c 的 SsPart（lane >= chunks 时计数掩成 0）。
  if (g.tid < 32) {
    const SsPart& p = a.part[r * a.chunks + min(lane, a.chunks - 1)];
    const uint32_t n = __ldcg(&p.micro) & lp_lt(lane, a.chunks);
    // 【注】mlist 的 32 个 bf16 = 4 个 16 字节向量，一次读完。
    uint4 w[SS_MICRO_CAP / SS_VEC];
#pragma unroll
    for (int k = 0; k < SS_MICRO_CAP / SS_VEC; k++) w[k] = __ldcg(reinterpret_cast<const uint4*>(p.mlist) + k);
    unsigned long long pos_mass = 0ull, neg_mass = 0ull;
#pragma unroll
    for (int k = 0; k < SS_MICRO_CAP / SS_VEC; k++)
#pragma unroll 4
      for (int e = 0; e < SS_VEC; e++) {
        const float f = lp_elem<__nv_bfloat16>(w[k], e);
        // 【注】只累加列表里有效的项（下标 < n）且在行窗口之上（> lo；chunk 自己的窗口下界更低，可能包含行窗口之外的值）；按符号分别累加。
        if ((uint32_t)(k * SS_VEC + e) < n && f > lo) {
          if (__float_as_uint(f) >> 31) neg_mass += ss_mass(f, M);
          else pos_mass += ss_mass(f, M);
        }
      }
    // 【注】warp 内把各 chunk 的质量求和；__any_sync 判断是否有列表溢出。
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      pos_mass += __shfl_xor_sync(FULL_MASK, pos_mass, o), neg_mass += __shfl_xor_sync(FULL_MASK, neg_mass, o);
    const bool list_overflowed = __any_sync(FULL_MASK, n > (uint32_t)SS_MICRO_CAP);
    if (lane == 0) sh.micro[0] = pos_mass, sh.micro[1] = neg_mass, sh.list_overflowed = list_overflowed;
  }
  // 【注】同步后所有线程读 sh.list_overflowed；没溢出就结束。
  g.sync();
  if (!sh.list_overflowed) return;
  // 【注】慢路径：扫描整行，挑出非零、幅值 < 2^-10（mag < 117×128）、且 > lo 的 logit，按符号累加质量。
  unsigned long long pos_mass = 0ull, neg_mass = 0ull, t;
  ss_sweep<NTH>(reinterpret_cast<const uint4*>(a.logits + (int64_t)r * a.stride), a.V, g.tid, [&](const uint4& q, int f) {
#pragma unroll 1
    for (int e = 0; e < SS_VEC; e++) {
      const float x = lp_elem<__nv_bfloat16>(q, e);
      const uint32_t b = __float_as_uint(x) >> 16, mag = b & SS_MAG16;
      if (f * SS_VEC + e < a.V && mag != 0u && mag < SS_MICRO_EXP * SS_MANT && x > lo) {
        if (b >> 15) neg_mass += ss_mass(x, M);
        else pos_mass += ss_mass(x, M);
      }
    }
  });
  // 【注】借用前缀和函数的 total 输出得到全组总和（整数求和，结果与顺序无关）。
  ss_cta_exscan(g, sh, pos_mass, t);
  if (g.tid == 0) sh.micro[0] = t;
  ss_cta_exscan(g, sh, neg_mass, t);
  if (g.tid == 0) sh.micro[1] = t;
  g.sync();
}
// 【注】ss_micro_crossing：穿越点落在某个微小 bin（bin 1 或 -1）里时，精确找出是哪个 bf16 取值。
// 【注】先按指数（mag / 128）在共享内存里原子累加质量，0 号线程按值从大到小走指数找到穿越的那个指数；
// 【注】再扫一遍按尾数统计这个指数下每个取值的个数，0 号线程按值从大到小走 128 个尾数找到穿越的取值。
// 【注】结果：sh.key = 该取值的 order，sh.n = 它的个数，sh.above = 它之上的质量。sh.above 进来时是"所有比这个微小 bin 大的 bin 的质量"。
// The crossing among row r's micro logits of one sign (is_neg) above lo, sh.above the mass above them: their masses by
// exponent, then the counts of the crossing exponent's by mantissa (a logit each); the crossing logit's order and count
// into sh.key and sh.n, the mass above it into sh.above (every thread)
template <int NTH>
__device__ void ss_micro_crossing(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int r, float M, float lo,
                                  bool is_neg) {
  const uint4* x = reinterpret_cast<const uint4*>(a.logits + (int64_t)r * a.stride);
  const uint32_t sign = is_neg ? SS_SIGN16 : 0u;
  // 【注】清零按指数的质量表和按尾数的计数表。
  for (int i = g.tid; i < SS_MICRO_EXP; i += NTH) sh.em[i] = 0ull;
  for (int i = g.tid; i < SS_MANT; i += NTH) sh.mc[i] = 0u;
  g.sync();
  // 【注】第一次扫描整行：只统计符号匹配、非零、微小、> lo 的 logit，按指数累加质量（共享内存 64 位原子加）。
  ss_sweep<NTH>(x, a.V, g.tid, [&](const uint4& q, int f) {
#pragma unroll 1
    for (int e = 0; e < SS_VEC; e++) {
      const float v = lp_elem<__nv_bfloat16>(q, e);
      const uint32_t b = __float_as_uint(v) >> 16, mag = b & SS_MAG16;
      if (f * SS_VEC + e < a.V && (b & SS_SIGN16) == sign && mag != 0u && mag < SS_MICRO_EXP * SS_MANT && v > lo)
        atomicAdd(&sh.em[mag / SS_MANT], ss_mass(v, M));
    }
  });
  g.sync();
  // 【注】0 号线程按值降序走指数：正数从大指数往小走，负数从小幅值（小指数）往大走；累加到 >= goal 时停下，记录指数到 sh.tie。
  if (g.tid == 0) {  // the exponents by value (negative logits: the smaller magnitudes first)
    unsigned long long above = sh.above;
    int ex = 0;
    for (int i = 0; i < SS_MICRO_EXP; i++) {
      ex = is_neg ? i : SS_MICRO_EXP - 1 - i;
      if (above + sh.em[ex] >= sh.goal) break;
      above += sh.em[ex];
    }
    sh.above = above, sh.tie = (uint32_t)ex;
  }
  g.sync();
  const uint32_t ex = sh.tie;
  // 【注】第二次扫描：只统计指数等于 ex 的微小 logit，按尾数（mag % 128）计数。
  ss_sweep<NTH>(x, a.V, g.tid, [&](const uint4& q, int f) {
#pragma unroll 1
    for (int e = 0; e < SS_VEC; e++) {
      const float v = lp_elem<__nv_bfloat16>(q, e);
      const uint32_t b = __float_as_uint(v) >> 16, mag = b & SS_MAG16;
      if (f * SS_VEC + e < a.V && (b & SS_SIGN16) == sign && mag != 0u && mag / SS_MANT == ex && v > lo)
        atomicAdd(&sh.mc[mag % SS_MANT], 1u);
    }
  });
  g.sync();
  // 【注】0 号线程在这个指数里按值降序走 128 个尾数：b 是对应 bf16 位模式，质量 = 个数 × 单个质量，累加到 >= goal 时停下。
  if (g.tid == 0) {  // the exponent's logits by value
    unsigned long long above = sh.above;
    uint32_t b = 0u;
    for (int i = 0; i < SS_MANT; i++) {
      b = sign | ex * SS_MANT | (uint32_t)(is_neg ? i : SS_MANT - 1 - i);
      const unsigned long long w = (unsigned long long)sh.mc[b % SS_MANT] * ss_mass(__uint_as_float(b << 16), M);
      if (above + w >= sh.goal) break;
      above += w;
    }
    sh.key = ss_order(b), sh.n = sh.mc[b % SS_MANT], sh.above = above;
  }
  g.sync();
}
// 【注】ss_ties：数向量 q（第 f 个向量）里位模式等于 b1 或 b2 的 bf16 有几个，只数下标 < e1 的元素。
// the count of the logits of bits b1 or b2 (a logit's: zero has two) in vector f, of its elements below e1 (half-word
// compares of its words, a match 16 bits)
__device__ __forceinline__ uint32_t ss_ties(const uint4& q, int f, uint32_t b1, uint32_t b2, int e1) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
  // 【注】n：这个向量里有几个元素在 e1 之前（只有行尾的向量会不足 8 个）。
  const int n = e1 - f * SS_VEC;  // (the vector's elements below e1: all of them but in the row's last vector)
  uint32_t c = 0u;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t in = (0xFFFFu & lp_lt(2 * k, n)) | (0xFFFF0000u & lp_lt(2 * k + 1, n));
    // 【注】__vcmpeq2：把 32 位字当成两个 16 位做 SIMD 比较，相等的半字得到 0xFFFF。b1 * 0x10001 把 16 位值复制到高低两半。
    // 【注】in 掩码只保留有效的半字；__popc 数 1 的位数，每个匹配贡献 16 位，所以最后除以 16。
    c += __popc((__vcmpeq2(w[k], b1 * 0x10001u) | __vcmpeq2(w[k], b2 * 0x10001u)) & in);
  }
  return c / 16;
}
// 【注】ss_tie_index：在第 r 行元素 [e0, e1) 里，所有 order 为 k 的 logit 中，按 index 从大到小数第 rho 个（rho 从 1 起），返回它的 index（所有线程都拿到）。
// 【注】做法：每个线程负责一段连续的向量 [t0, t1)，先数自己段内的匹配数 c；再对线程做"后缀和"（编号越大的线程 index 越大，排在前面），找到包含第 rho 个的线程（holder）；
// 【注】最后 warp 0 在 holder 的段里从高往低、每次 32 个向量（一 lane 一个）地找具体位置。跨 barrier 不保留寄存器状态（结果都经共享内存）。
// The index of the rho-th highest index among the logits of order k in elements [e0, e1) of row r (e0: a vector's
// first; every thread): each thread's count over its share of the vectors, the counts' suffix over the threads, then
// warp 0 walks the share holding it down, a vector a lane (nothing held across the barriers)
template <int NTH>
__device__ uint32_t ss_tie_index(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int r, int e0, int e1, uint32_t k,
                                 uint32_t rho) {
  constexpr int W = LpGrp<NTH>::WARPS;
  const int tid = g.tid, warp = tid >> 5, lane = tid & 31;
  const uint4* x = reinterpret_cast<const uint4*>(a.logits + (int64_t)r * a.stride);
  // 【注】per：每个线程分到的向量数（连续分段，而不是跨步，这样线程编号的顺序就是 index 的顺序）。
  const int f0 = e0 / SS_VEC, f1 = (e1 + SS_VEC - 1) / SS_VEC, per = (f1 - f0 + NTH - 1) / NTH;
  const int t0 = min(f0 + tid * per, f1), t1 = min(t0 + per, f1);
  // 【注】b1：order k 对应的 bf16 位模式；如果 k 是 0，b2 再加上 -0 的位模式（0x8000），因为 +0 和 -0 是同一个取值。
  const uint32_t b1 = __float_as_uint(ss_logit(k)) >> 16, b2 = b1 | (ss_eq(k, SS_ORDER_ZERO) & SS_SIGN16);  // (-0 too)
  uint32_t c = 0u;
  // 【注】每个线程数自己段内的匹配数，一次发出 SS_BATCH 个 load。
#pragma unroll 1
  for (int f = t0; f < t1; f += SS_BATCH) {
    uint4 q[SS_BATCH];
#pragma unroll
    for (int i = 0; i < SS_BATCH; i++) q[i] = __ldcg(x + min(f + i, t1 - 1));
#pragma unroll
    for (int i = 0; i < SS_BATCH; i++) c += ss_ties(q[i], f + i, b1, b2, e1) & lp_lt(f + i, t1);
  }
  // 【注】suf：warp 内从本 lane 到 lane 31 的匹配数之和（后缀和，用 __shfl_down_sync，lane >= 32 - o 时没有后继，掩成 0）。
  uint32_t suf = c;  // (the warp's from this lane up, then the later warps')
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) suf += __shfl_down_sync(FULL_MASK, suf, o) & lp_lt(lane, 32 - o);
  g.sync();
  if (lane == 0) sh.u[warp] = suf;
  g.sync();
  // 【注】再加上编号更大的 warp 的总数，得到"本线程及所有更大编号线程"的匹配总数。
#pragma unroll
  for (int w = 0; w < W; w++) suf += (uint32_t)sh.u[w] & lp_lt(warp, w);
  // 【注】第 rho 个落在本线程段内：(suf - c) < rho <= suf。记录 holder 线程和段内还要数几个（rest）。
  if (suf - c < rho && rho <= suf) sh.holder = (uint32_t)tid, sh.rest = rho - (suf - c);
  g.sync();
  // 【注】warp 0 在 holder 的段里从高往低找：每轮 lane i 处理从顶端往下第 i 个向量，一轮覆盖 32 个向量。
  if (warp == 0) {  // the holder's share from its top: lane i its vector i below the top, 32 at once
    const int h0 = min(f0 + (int)sh.holder * per, f1), h1 = min(h0 + per, f1);
    uint32_t rest = sh.rest;
#pragma unroll 1
    for (int top = h1; top > h0 && rest != 0u; top -= 32) {
      const int f = top - 1 - lane;
      const uint4 q = __ldcg(x + max(f, h0));
      // 【注】越过段底（f < h0）的 lane 计数清 0；它们读的是 max(f, h0) 这个安全地址。
      const uint32_t vc = ss_ties(q, f, b1, b2, e1) & ~lp_lt(f, h0);
      // 【注】inc：从顶端到本 lane（包含）的匹配数（包含式前缀和，lane 0 是最高的向量）。
      uint32_t inc = vc;  // (the counts of the lanes from the top through this one)
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) inc += __shfl_up_sync(FULL_MASK, inc, o) & ~lp_lt(lane, o);
      // 【注】目标在本 lane 的向量里：从高下标元素往低数，数到第 ties_left 个就把它的 index 写入 sh.tie。
      if (inc - vc < rest && rest <= inc) {  // (this lane's vector holds it: its elements from the top)
        uint32_t ties_left = rest - (inc - vc);
#pragma unroll 1
        for (int e = SS_VEC - 1; e >= 0; e--) {
          const int t = f * SS_VEC + e;
          const uint32_t b = __float_as_uint(lp_elem<__nv_bfloat16>(q, e)) >> 16;
          if (ties_left != 0u && t < e1 && (b == b1 || b == b2) && --ties_left == 0u) sh.tie = (uint32_t)t;
        }
      }
      // 【注】这一轮 32 个向量总共有 inc(lane 31) 个匹配，从 rest 里扣掉，进入下一轮（更低的 32 个向量）。
      rest -= min(rest, __shfl_sync(FULL_MASK, inc, 31));
    }
  }
  g.sync();
  return sh.tie;
}
// 【注】ss_nucleus：第 r 行（M、S 是整行 max 和 sum exp）的 nucleus：返回 nucleus 的整数质量，并通过 key/idx 返回阈值 (order, index)。
// 【注】步骤：(1) 从行直方图读出窗口内各 bin 的计数，并把行直方图清零；(2) 求穿越点；(3) 若穿越点在微小 bin 附近，补算微小质量后再求一次；
// 【注】(4) 确定穿越点的取值和个数，算出这个取值要保留几个（kept_count）；(5) 若没全保留，找出最后一个被保留的 token 的 index（同值时 index 大的先保留）。
// Row r's nucleus (top_p < 1; M, S: its max and sum of exp): its threshold (order, index) and its mass (every thread):
// the window's counts by bin from the chunks' histograms, the crossing over their masses, the kept count of the
// crossing's logits and, short of all of them, the index of the last one kept (ss_tie_index)
template <int NTH>
__device__ unsigned long long ss_nucleus(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int r, float M, float S,
                                         uint32_t& key, uint32_t& idx, bool is_dry_run) {
  const int tid = g.tid, warp = tid >> 5, lane = tid & 31;
  // 【注】lo：行窗口下界；P：目标质量 top_p × S × 2^40（至少 1）；top：行 max 的 bin；span：窗口跨的 bin 数（dry run 只看 1 个）。
  const float lo = M - ss_window(a);
  const unsigned long long P = max(__float2ull_rn(__fmul_rn(a.top_p, S) * SS_MASS_ONE), 1ull);
  const int top = ss_bin(ss_order(__float_as_uint(M) >> 16));
  const int span = is_dry_run ? 1 : top - ss_bottom(lo) + 1;
  // 【注】cnt 复用 sh.x 的空间（阶段 A 的 chunk 数据已经用完）。hist 指向这一行各 chunk 的直方图。
  uint32_t* cnt = reinterpret_cast<uint32_t*>(sh.x);  // (A's chunk is done with)
  const uint32_t* hist = a.hist + (int64_t)r * a.chunks * SS_HIST_WORDS;
  // 【注】所有 load 先发出（每线程 PER 个），再写进共享内存。rh 对齐到行 max 的位置，rh[j] 就是 bin (top - j) 的计数。
  // the row's counts in the window by bin (every load at once), then the row's histogram back to zero past the chunks'
  constexpr int PER = (SS_HIST_BINS + NTH - 1) / NTH;
  uint32_t* rh = a.rhist + (int64_t)r * SS_ROW_BINS + (SS_BIN_TOP - top);
  uint32_t n[PER];
#pragma unroll
  for (int q = 0; q < PER; q++) n[q] = __ldcg(rh + min(tid + q * NTH, span - 1)) & lp_lt(tid + q * NTH, span);
#pragma unroll
  for (int q = 0; q < PER; q++)
    if (tid + q * NTH < span) cnt[tid + q * NTH] = n[q];
  // 【注】微小 bin 的质量先当作 0，第一次求穿越点时不需要它们（除非穿越点就在它们附近）。
  if (tid == 0) sh.micro[0] = sh.micro[1] = 0ull;
  g.sync();
  // 【注】行直方图清零：清到 rend（各 chunk 写到的最远位置），保证下一步开始时全为 0（dry run 不写）。
  if (!is_dry_run)
    for (int j = tid; j < sh.rend; j += NTH) rh[j] = 0u;
  ss_crossing(g, sh, cnt, span, top, M, P);
  if (is_dry_run) return 0ull;
  // 【注】jp/jn：bin 1 和 bin -1 在 cnt 里的下标。has_micro_bins：窗口里是否有微小 logit。
  const int jp = top - 1, jn = top + 1;  // (the micro bins': 1 and -1)
  const bool has_micro_bins = (jp >= 0 && jp < span && cnt[jp] != 0u) || (jn >= 0 && jn < span && cnt[jn] != 0u);
  // 【注】穿越点在 bin 1 或更低（top - cross <= 1）且窗口里有微小 logit：这时微小 bin 的质量会影响结果，算出来再求一次穿越点。
  if (top - sh.cross <= 1 && has_micro_bins) {  // (the crossing not above them, or none found: their masses)
    ss_micro_mass(g, sh, a, r, M, lo);
    ss_crossing(g, sh, cnt, span, top, M, P);
  }
  // 【注】j：穿越点下标；bin：穿越点的绝对 bin 号。
  const int j = sh.cross, bin = top - j;
  // 【注】穿越点在微小 bin：要精确找出是哪个取值（ss_micro_crossing）；否则 bin 就对应唯一一个取值，个数就是 cnt[j]。
  if (bin == 1 || bin == -1) {
    ss_micro_crossing(g, sh, a, r, M, lo, bin < 0);
    key = sh.key;
  } else {
    key = ss_bin_order(bin);
    if (tid == 0) sh.n = cnt[j];
    g.sync();
  }
  // 【注】one：穿越点取值单个 token 的质量。这个取值的第 k 个 token（k 从 0 起）之上的质量是 above + k × one，
  // 【注】被保留当且仅当它 < goal，所以保留个数 = ceil((goal - above) / one)，再与总个数 n 取小。
  const unsigned long long one = ss_mass(ss_logit(key), M), above = sh.above;
  const unsigned long long kept_count = min((unsigned long long)sh.n, (sh.goal - above + one - 1) / one);
  // 【注】idx = 0 表示同值的全部保留（阈值 (key, 0)：这个取值的所有 index 都 >= 0）。
  idx = 0u;
  // 【注】只保留了一部分：需要找出"按 index 从大到小第 kept_count 个"的 index，作为阈值的 index 部分。
  if (kept_count < sh.n) {
    // 【注】微小 bin 没有按 chunk 的计数，直接在整行里找。
    if (bin == 1 || bin == -1) {
      idx = ss_tie_index(g, sh, a, r, 0, a.V, key, (uint32_t)kept_count);
    } else {
      // 【注】普通 bin：先用各 chunk 的直方图定位目标在哪个 chunk。lane c 读 chunk c 里这个 bin 的计数（i 是该 bin 在 chunk 直方图里的下标，i < 0 说明不在该 chunk 的范围内）。
      // 【注】16 位计数：第 ic/2 个字的低半或高半。
      if (warp == 0) {  // the chunk of the kept-th highest index (lane c: chunk c's count of the bin; a suffix)
        const int c = min(lane, a.chunks - 1), i = j - sh.delta[c], ic = max(i, 0);
        const uint32_t nc =
            (__ldcg(hist + c * SS_HIST_WORDS + ic / 2) >> (ic % 2 * 16)) & 0xFFFFu & ~lp_lt(i, 0) & lp_lt(lane, a.chunks);
        // 【注】对 chunk 做后缀和（index 大的 chunk 在前）；第一个满足条件的 lane 就是目标所在 chunk，sh.rank 是目标在该 chunk 内按 index 从大到小的名次。
        uint32_t suf = nc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) suf += __shfl_down_sync(FULL_MASK, suf, o) & lp_lt(lane, 32 - o);
        const uint32_t hit = __ballot_sync(FULL_MASK, suf - nc < (uint32_t)kept_count && (uint32_t)kept_count <= suf);
        if (lane == __ffs(hit) - 1) sh.tie = (uint32_t)lane, sh.rank = (uint32_t)kept_count - (suf - nc);
      }
      g.sync();
      // 【注】只在这个 chunk 的元素范围内找具体 index，比扫整行快。
      int row, chunk, v0, v1;
      ss_item(a, r * a.chunks + (int)sh.tie, row, chunk, v0, v1);
      idx = ss_tie_index(g, sh, a, r, v0 * SS_VEC, min(v1 * SS_VEC, a.V), key, sh.rank);
    }
  }
  // 【注】nucleus 质量 = 穿越点之上的质量 + 保留的同值 token 的质量。
  return above + kept_count * one;
}
// 【注】ss_row：第 r 行的所有 chunk 都完成后（由最后完成的 chunk 调用）：合并出整行 max 和 sum exp，算 nucleus（top_p < 1 时），
// 【注】再做这一行 draft token 的接受测试（对应 vLLM rejection_sample 的 _rejection_kernel：log p > log u + log q，u 用这一行的 position 作 offset），写入 rows[r]。
// Row r (its chunks' outputs complete): its max and sum of exp from its chunks, its nucleus (top_p < 1) and the test
// of the draft token it verifies (rejection_sample's _rejection_kernel: log p > log u + log q, u at the row's
// position), into rows[r]
template <int NTH>
__device__ void ss_row(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int r, bool is_dry_run) {
  const int tid = g.tid, warp = tid >> 5, lane = tid & 31, K = a.T - 1;
  // 【注】先发出 fact 的读取（与下面 chunk 部分结果的读取并行），接受测试放在最后。
  const SsFact f = ss_load_fact(&a.facts[r]);  // (with the chunks' partials: the test at the end)
  // 【注】warp 0：lane c 读 target 第 r 行 chunk c 的 SsPart 前 16 字节（m, s, bins, micro）以及 draft 行 chunk c 的 (max, sum exp)；所有 load 先发出。
  // 【注】bonus 行没有 draft 行，读 draft 行 K-1（结果不会被用到，只为不越界）。
  if (warp == 0) {  // (lane c: chunk c's, the target's and the draft row's; every load first)
    const uint32_t has_chunk_mask = lp_lt(lane, a.chunks);
    const int c = min(lane, a.chunks - 1);
    const uint4 p = __ldcg(reinterpret_cast<const uint4*>(&a.part[r * a.chunks + c]));
    const float2 d = __ldcg(&a.dpart[min(r, K - 1) * a.chunks + c]);
    // 【注】无效 lane（c >= chunks）用 (-inf, 0) 填充；mc 记住本 chunk 自己的 max。
    float m = lp_pick(has_chunk_mask, __uint_as_float(p.x), -INFINITY), s = __uint_as_float(p.y & has_chunk_mask);
    float dm = lp_pick(has_chunk_mask, d.x, -INFINITY), ds = __uint_as_float(__float_as_uint(d.y) & has_chunk_mask);
    const float mc = m;
    // 【注】蝶形归约得到整行的 target (M, S) 和 draft (dm, ds)。
    ss_row_reduce(m, s);
    ss_row_reduce(dm, ds);
    // 【注】delta：本 chunk 的 max 的 bin 在行 max 的 bin 之下几个，即 chunk 直方图在行直方图里的起点；end = delta + bins 是它写到的终点，取所有 chunk 的最大值得到 rend。
    const int delta = ss_bin(ss_order(__float_as_uint(m) >> 16)) - ss_bin(ss_order(__float_as_uint(mc) >> 16));
    int end = (delta + (int)p.z) & (int)has_chunk_mask;  // (the chunk's bins in the row's histogram end there)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) end = max(end, __shfl_xor_sync(FULL_MASK, end, o));
    sh.delta[lane] = delta;
    // 【注】lane 0 写出整行的 M、S、draft 的 log-sum-exp（dm + log ds）和 rend。
    if (lane == 0) sh.m = m, sh.s = s, sh.dlse = dm + log_tri(ds), sh.rend = end;
  }
  g.sync();
  const float M = sh.m, S = sh.s;
  // 【注】默认（top_p = 1）：阈值 (0, 0)，所有 token 都保留；tlse 就是整行的 log-sum-exp。
  uint32_t key = 0u, idx = 0u;  // (top_p 1: every token at or above (0, 0))
  float tlse = M + log_tri(S);
  // 【注】top_p < 1：tlse = M + log(nucleus 质量 / 2^40)，即 nucleus 内 exp(x) 之和的对数。
  if (a.top_p < 1.0f)
    tlse = M + log_tri(__ull2float_rn(ss_nucleus(g, sh, a, r, M, S, key, idx, is_dry_run)) * (1.0f / SS_MASS_ONE));
  // 【注】以下只由 0 号线程做（dry run 不做）：接受测试。
  if (tid != 0 || is_dry_run) return;
  // 【注】tk：draft token 的 (order, index) 64 位键；is_kept：它在 nucleus 里（tok < 0 的占位 draft 一定不保留）。
  const uint64_t tk = ((uint64_t)ss_order(__float_as_uint(f.xt) >> 16) << 32) | (uint32_t)f.tok;
  const bool is_kept = f.tok >= 0 && tk >= (((uint64_t)key << 32) | idx);
  // 【注】tlp = log p(tok)（target 在 nucleus 上归一化后的对数概率），dlp = log q(tok)（draft 的对数概率）。
  const float tlp = f.xt - tlse, dlp = f.xd - sh.dlse;
  // 【注】u：均匀随机数，Philox key = 请求 seed，offset = 这一行的位置，与 vLLM 完全相同。
  const float u = tl_rand32((uint64_t)*a.seed, (uint64_t)f.pos);
  // 【注】accept = 不是 bonus 行 且 在 nucleus 内 且 log p > log u + log q（即 u < p/q，以概率 min(1, p/q) 接受）。
  a.rows[r] = SsRow{(uint32_t)(r < K && is_kept && tlp > log_tri(u) + dlp), key, idx, tlse, sh.dlse, {0u, 0u, 0u}};
}

// 【注】阶段 A：item = (row, chunk)，处理 target 某行的一个 chunk：算 chunk 的 max 和 sum exp；top_p < 1 时再统计直方图（chunk 窗口内各 bin 的计数）和微小 logit 列表；
// 【注】chunk 0 还负责写该行的 SsFact。chunk 数据用 TMA 拷进共享内存后循环扫描。每行用一个计数器统计完成的 chunk，最后完成的那个负责算整行（ss_row），并把计数器复位为 0。
// A: item i = (row, chunk) of the target rows: the chunk's max and sum of exp, with top_p < 1 its histogram (the counts
// of its logits in the window below its max by bin) and its micro logits, the row's facts (chunk 0): rolled sweeps over
// the chunk in smem; the row's last chunk to finish (a count per row, back to 0 for the next launch) then runs the row
template <int NTH>
__device__ void ss_phase_a(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int item, bool is_dry_run) {
  int row, chunk, v0, v1;
  ss_item(a, item, row, chunk, v0, v1);
  // 【注】item 数 = SM 数，可能多于 T × chunks，多出来的 item 直接返回。
  if (row >= a.T) return;  // (T rows of a.chunks items: the items past them idle)
  // 【注】dry run 只处理一个向量。
  v1 = is_dry_run ? v0 + 1 : v1;
  const int tid = g.tid, K = a.T - 1;
  const bool is_top_p_masked = a.top_p < 1.0f;
  // 【注】0 号线程发起 chunk 拷贝并清零微小计数。
  if (tid == 0) ss_chunk_issue(a.logits + (int64_t)row * a.stride, v0, v1, sh), sh.mn = 0u;
  // 【注】top_p < 1：直方图（共享内存）清零，以 16 字节为单位。
  if (is_top_p_masked)
    for (int w = tid; w < SS_HIST_WORDS / 4; w += NTH) reinterpret_cast<uint4*>(sh.hist)[w] = make_uint4(0u, 0u, 0u, 0u);
  // 【注】chunk 0 的 0 号线程写该行的 fact：draft token、位置、target/draft 对它的 logit。t = max(dtok, 0) 防止用 -1 占位符去索引。
  if (chunk == 0 && tid == 0 && !is_dry_run) {
    const int64_t dtok = ss_draft_token(a, row), t = max(dtok, (int64_t)0);
    a.facts[row] = SsFact{dtok, a.positions[a.logits_indices[row]], ss_target(a, row, t), ss_draft(a, min(row, K - 1), t),
                          {0.f, 0.f}};
  }
  // 【注】同步：确保 mbarrier 已初始化，才能 mbar_wait。
  g.sync();  // (sh.bar initialized)
  mbar_wait(&sh.bar, 0);
  // 【注】第一遍：chunk 的 max（越界元素当 -inf）。
  float m = -INFINITY;
#pragma unroll 1
  for (int v = v0 + tid; v < v1; v += NTH) {
    const uint4 q = sh.x[v - v0];
#pragma unroll
    for (int e = 0; e < SS_VEC; e++)
      m = fmaxf(m, lp_pick(lp_lt(v * SS_VEC + e, a.V), lp_elem<__nv_bfloat16>(q, e), -INFINITY));
  }
  // 【注】max 已知后，算 chunk 窗口下界 lo 和 chunk max 的 bin（top）。
  m = ss_cta_max_f(g, sh, m);  // (its barriers also order the histogram's zeroing before the counts)
  const float lo = m - ss_window(a);
  const int top = ss_bin(ss_order(__float_as_uint(m) >> 16));
  // 【注】第二遍：sum exp；top_p < 1 时同时把 > lo 的 logit 计入直方图。
  float s = 0.f;
#pragma unroll 1
  for (int v = v0 + tid; v < v1; v += NTH) {
    const uint4 q = sh.x[v - v0];
#pragma unroll
    for (int e = 0; e < SS_VEC; e++) {
      const float f = lp_elem<__nv_bfloat16>(q, e);
      const uint32_t in_row_mask = lp_lt(v * SS_VEC + e, a.V);
      s += __uint_as_float(__float_as_uint(lp_exp_diff(f, m)) & in_row_mask);
      if (is_top_p_masked && in_row_mask && f > lo) {
        // 【注】b：bf16 位模式；i：它的 bin 在 chunk max 的 bin 之下第几个。
        const uint32_t b = __float_as_uint(f) >> 16, mag = b & SS_MAG16;
        const int i = top - ss_bin(ss_order(b));
        // 【注】16 位计数挤在一个字里：i >> 1 选字，(i & 1) << 4 选低 16 位或高 16 位，加 1 << 0 或 1 << 16。
        atomicAdd(&sh.hist[i >> 1], 1u << ((i & 1) << 4));
        // 【注】微小 logit：原子地分配一个列表位置，前 32 个记下 bf16 位（之后的只计数）。
        if (mag != 0u && mag < SS_MICRO_EXP * SS_MANT) {
          const uint32_t slot = atomicAdd(&sh.mn, 1u);
          if (slot < SS_MICRO_CAP) sh.ml[slot] = (uint16_t)b;
        }
      }
    }
  }
  s = ss_cta_sum_f(g, sh, s);  // (its barriers also complete the counts)
  // 【注】以下写全局内存（dry run 跳过）。
  if (!is_dry_run) {
    const int bins = is_top_p_masked ? top - ss_bottom(lo) + 1 : 0;
    // 【注】写本 chunk 的 SsPart：0 号线程写 m/s/bins/micro，前若干个线程写微小列表。
    SsPart& p = a.part[item];
    if (tid == 0) p.m = m, p.s = s, p.bins = (uint32_t)bins, p.micro = sh.mn;
    if (is_top_p_masked) {
      if (tid < min((int)sh.mn, SS_MICRO_CAP)) p.mlist[tid] = sh.ml[tid];
      // 【注】chunk 直方图整块拷到全局（hist[item]），阶段末该行做 tie 定位时要用。
      for (int w = tid; w < SS_HIST_WORDS / 4; w += NTH)
        reinterpret_cast<uint4*>(a.hist + (int64_t)item * SS_HIST_WORDS)[w] = reinterpret_cast<const uint4*>(sh.hist)[w];
      // 【注】同时把 chunk 直方图加到行直方图：rh 对齐到"本 chunk 的 max 的位置"，所以不同 chunk 的计数会落在正确的绝对 bin 上。
      // 【注】一个字两个 16 位计数，拆开后分别原子加（计数为 0 的跳过以减少原子操作）。
      uint32_t* rh = a.rhist + (int64_t)row * SS_ROW_BINS + (SS_BIN_TOP - top);  // (the row's, at this chunk's max)
      for (int w = tid; 2 * w < bins; w += NTH) {
        const uint32_t c = sh.hist[w];
        if (c & 0xFFFFu) atomicAdd(rh + 2 * w, c & 0xFFFFu);
        if (c >> 16) atomicAdd(rh + 2 * w + 1, c >> 16);
      }
    }
    // 【注】__threadfence：本 chunk 写的全局数据先对其它 SM 可见，再递增计数器（配合下面的 atomicAdd，"最后一个完成的块做收尾"模式）。
    __threadfence();  // (the chunk's outputs before its count)
    g.sync();
    // 【注】atomicAdd 返回旧值，等于 chunks - 1 说明本 chunk 是这一行最后一个完成的。
    if (tid == 0) sh.is_last_chunk = atomicAdd(&a.chunks_done[row], 1u) == (uint32_t)a.chunks - 1;
    g.sync();
    if (!sh.is_last_chunk) return;
    // 【注】最后的 chunk：计数器复位为 0（下一步复用）；再一次 __threadfence 保证之后读到其它 chunk 已写好的数据。
    if (tid == 0) a.chunks_done[row] = 0u;
    __threadfence();  // (the row's other chunks' outputs after their counts)
  }
  // 【注】整行收尾：nucleus 与接受测试（dry run 也会走一遍，但不写全局）。
  ss_row(g, sh, a, row, is_dry_run);
}

// 【注】阶段 B：每个 SM 处理词表的第 sl 片（共 G 片，G = SM 数）。目标行是 ra（第一个被拒绝的行；全部接受时 ra = K，即 bonus 行）。
// 【注】对片内每个 token t 算"要采样的分布的 logit"再加 Gumbel 噪声，求片内 argmax（同值取最小 index），写到 amax[sl]，阶段 C 再在所有片之间取最大。
// 【注】要采样的分布：
// 【注】- 被拒绝的普通行：残差 r(t) = max(0, p(t) - q(t))（p 只在 nucleus 内非 0），对数形式 log r = log p + log(1 - q/p)，q/p >= 1 时 r = 0（-inf）；
// 【注】- bonus 行，或该行的 draft 是 -1 占位符（vLLM 用 -1 标记必须拒绝的占位 draft）：直接从 p（nucleus 内的 target 分布）采样，用原始 logit 即可（常数偏移不影响 argmax）。
// 【注】Gumbel-max 不需要把 r 归一化：argmax(log r + g) 服从 r / sum(r)。片 0 还顺便写出 ra 以外各行的输出和 num_sampled / num_rejected。
// B: slice s of G: the resampled row's residual log(max(p - q, 0)) over its nucleus (the bonus row and a rejected
// placeholder draft: the nucleus' logits) + the Gumbel noise of the row's own key, as vLLM's resample, its argmax over
// the slice (the first index of the max) into amax[s]; slice 0 also the step's outputs but the resampled token
template <int NTH>
__device__ void ss_phase_b(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int sl, int G, bool is_dry_run) {
  // 【注】SL：一个线程在一片里最多处理的元素数（片最多 2048 个元素）。
  constexpr int SL = SS_SLICE_ELEMS / NTH;  // a thread's elements of the slice at most
  // 【注】ra 由 warp 内 ballot 求出（每个线程用自己的 lane 号参与，组内每个 warp 各算一遍，结果相同）；rd：draft 行号，bonus 行没有 draft 行，取 K-1 只为不越界。
  const int K = a.T - 1, ra = ss_accepted(a, g.tid & 31), rd = min(ra, K - 1);  // (the bonus row: draft row K - 1's)
  // 【注】读第 ra 行的 nucleus/lse（阶段 A 写的）和 fact（draft token、位置）。
  const SsRow o = ss_load_row(&a.rows[ra]);
  const SsFact f = ss_load_fact(&a.facts[ra]);
  // 【注】direct_draw_mask：全 1 表示直接从 p 采样（ra >= K 即 bonus 行，或 draft token < 0 即占位符）。
  const uint32_t direct_draw_mask = ~lp_lt(ra, K) | lp_lt((int)f.tok, 0);
  // 【注】重采样噪声的 key：philox_randint(seed, pos) 再把高 32 位置 1（见 SS_NOISE_KEY_HI 的说明）。
  const uint64_t key = (uint64_t)philox_randint((uint64_t)*a.seed, (uint64_t)f.pos) | SS_NOISE_KEY_HI;
  // 【注】thr：nucleus 阈值 (order, index) 拼成的 64 位数。
  const uint64_t thr = ((uint64_t)o.key << 32) | o.idx;
  // 【注】本片负责的元素区间 [e0, e1)，把 V 尽量均分成 G 片。
  const int e0 = (int)((int64_t)a.V * sl / G), e1 = (int)((int64_t)a.V * (sl + 1) / G);
  // 【注】先把本线程要处理的 SL 个 target/draft logit 一次全部发出 load（提高内存并行度），再用不展开的循环处理：
  // 【注】噪声计算（Philox + 两个 log）代码很长，且每步只跑一次（指令缓存里是冷的），不展开就只有一份代码。
  float xt[SL], xd[SL];  // (loaded at once, then a rolled loop: one copy of the noise's code, which runs cold)
#pragma unroll
  for (int j = 0; j < SL; j++) {
    // 【注】t 超出片尾时 clamp 到 e1 - 1（安全地址），后面用掩码排除。
    const int t = min(e0 + g.tid + j * NTH, e1 - 1);
    xt[j] = ss_target(a, ra, t), xd[j] = ss_draft(a, rd, t);
  }
  unsigned long long best_key = 0ull;
  // 【注】循环每次只用 xt[0]/xd[0]，处理完把数组整体往前移一格（编译后是寄存器之间的 mov）。这样避免用运行时下标访问寄存器数组，否则数组会被放进 local memory。
#pragma unroll 1
  for (int j = 0; j < (is_dry_run ? 1 : SL); j++) {  // (element j in xt[0] / xd[0]: the arrays shift down after each)
    // 【注】t：本次处理的 token id；kept_mask：t 是否在 nucleus 内（(order, index) >= 阈值）。
    const int t = e0 + g.tid + j * NTH;
    const uint32_t kept_mask = ss_ge64(((uint64_t)ss_order(__float_as_uint(xt[0]) >> 16) << 32) | (uint32_t)t, thr);
    // 【注】tlp = log p(t)（不在 nucleus 内为 -inf）；dlp = log q(t)。
    const float tlp = lp_pick(kept_mask, xt[0] - o.tlse, -INFINITY), dlp = xd[0] - o.dlse;
    // 【注】ratio = q(t) / p(t)；p = 0 时 ratio = inf。
    const float ratio = exp_tri(dlp - tlp);
    // 【注】ratio < 1 的掩码：~(ratio >= 1) & (1 >= ratio)。第二项排除 NaN（NaN 的两个比较都为假），ratio == 1 也被排除（此时 p = q，残差为 0）。
    const uint32_t below_one_mask = ~lp_ge(ratio, 1.0f) & lp_ge(1.0f, ratio);  // ratio < 1 (NaN: no)
    // 【注】rl：要加噪声的 logit。直接采样时 = nucleus 内的原始 logit（否则 -inf）；残差时 = log p + log1p(-q/p) = log(p - q)（p <= q 时 -inf）。
    const float rl = lp_pick(direct_draw_mask, lp_pick(kept_mask, xt[0], -INFINITY),
                             lp_pick(below_one_mask, tlp + log1p_tri(-ratio), -INFINITY));
    // 【注】加上 token t 的 Gumbel 噪声，fmaxf(…, -inf) 把可能的 NaN 变成 -inf；打包成 (值, ~index) 的 64 位键（同值时 index 小的键大）；片外的 t 键清 0。
    const unsigned long long k = lp_key(fmaxf(rl + ss_gumbel(key, t), -INFINITY), (uint32_t)t) & lp_wide(lp_lt(t, e1));
    // 【注】保留本线程见过的最大键。
    best_key = k > best_key ? k : best_key;
#pragma unroll
    for (int q = 0; q + 1 < SL; q++) xt[q] = xt[q + 1], xd[q] = xd[q + 1];
  }
  // 【注】组内求全片最大键；0 号线程写到 amax[sl]。
  best_key = ss_cta_max(g, sh, best_key);
  if (is_dry_run) return;
  if (g.tid == 0) a.amax[sl] = best_key;
  // 【注】片 0：除第 ra 行外，各行的输出 token —— ra 之前的行是被接受的 draft token（fact 里的 tok），ra 之后的行填 0（无效位置）。第 ra 行由阶段 C 写。
  if (sl == 0 && g.tid < a.T && g.tid != ra)  // the rows' tokens but row ra's: their drafts below it, 0 above
    a.sampled[g.tid] = ss_load_fact(&a.facts[g.tid]).tok & (int64_t)(int32_t)lp_lt(g.tid, ra);
  // 【注】num_sampled = ra + 1（ra 个被接受的 draft + 1 个重采样/bonus token）；num_rejected = T - (ra + 1)（这一步的 logits 行里没被用上的行数）。
  if (sl == 0 && g.tid == 0) a.num_sampled[0] = ra + 1, a.num_rejected[0] = a.T - (ra + 1);
}

// 【注】阶段 C（只在 SM 0 的一组线程上）：读所有片的 argmax 键，取最大，它的 index 就是重采样（或 bonus）token，写到输出的第 ra 行。
// 【注】因为每片的键已经是"值 + 噪声"的最大值，全局最大值就是整行 Gumbel-max 的结果，与切片方式无关。
// C (one group): the resampled token, the largest of the slices' keys, into row ra
template <int NTH>
__device__ void ss_phase_c(const LpGrp<NTH>& g, SsSmem<NTH>& sh, const SsArgs& a, int G, bool is_dry_run) {
  const int ra = ss_accepted(a, g.tid & 31);
  unsigned long long best_key = 0ull;
  // 【注】每个线程读若干片的键（__ldcg：别的 SM 写的，走 L2），求最大。
#pragma unroll 1
  for (int b = g.tid; b < G; b += NTH) {
    const unsigned long long k = __ldcg(&a.amax[b]);
    best_key = k > best_key ? k : best_key;
  }
  // 【注】组内求最大，0 号线程写出 token id（lp_index 从键的低 32 位还原 index）。
  best_key = ss_cta_max(g, sh, best_key);
  if (g.tid == 0 && !is_dry_run) a.sampled[ra] = (int64_t)lp_index(best_key);
}

// 【注】SsDesc：megakernel 里 OP_SS_A/B/C 指令的描述符（每个描述符 256 字节，Python 侧 schedule.py 用 struct "<12Q4I144x" 打包，见 SSD）。
// 【注】logits：LM head 的输出 [NT, V]；part ~ state：上面各 scratch 缓冲区的地址；rec：step record 的设备地址；
// 【注】sampled / num_sampled / num_rejected：设备端输出 ring（RING 个槽，每槽 NT 行）的基址。
// The megakernel's OP_SS_* descriptor (an OpDesc's 256 bytes, schedule.py SSD): the LM head's logits, the scratch, the
// step record (its SR_SS words), the output ring (step.py RING slots of NT rows), the sizes
struct SsDesc {
  uint64_t logits, part, hist, rhist, done, dpart, amax, state, rec;
  uint64_t sampled, num_sampled, num_rejected;
  // 【注】V：词表大小；chunks：每行最多几个 chunk（LP_MAX_CHUNKS = 32）；nt：每个 ring 槽的行数 NT；slices：阶段 B 的片数 = SM 数。
  uint32_t V, chunks, nt, slices;  // chunks: per row at most (LP_MAX_CHUNKS); slices: the SMs
  uint32_t pad[36];
};
static_assert(sizeof(SsDesc) == 256, "SsDesc layout");
// 【注】ss_args：由描述符和 step record 拼出本步的 SsArgs（T 是本步行数）。megakernel 的 ss_phase 里由 0 号线程调用，结果放在共享内存。
// a phase's SsArgs from the descriptor and the step's record words (T: the step's rows)
__device__ __forceinline__ SsArgs ss_args(const SsDesc& d, int T) {
  const int32_t* rec = reinterpret_cast<const int32_t*>(d.rec);
  // 【注】r：本步输出写到 ring 的第几个槽（step.py launch() 写在 SS_SLOT）。
  const int64_t r = rec_i32(rec, SR_SS + SS_SLOT);
  SsArgs a;
  a.logits = reinterpret_cast<const __nv_bfloat16*>(d.logits), a.stride = d.V;
  // 【注】rec_u64(w)：读 record 头（launch 参数，每个 CTA 拷在共享内存 rec_sh 里）第 w、w+1 两个 int32 字拼成的 64 位值（step.cuh 定义）。这里取出 vLLM 各张量的设备地址。
  a.draft = reinterpret_cast<const float*>(rec_u64(SR_SS + SS_DRAFT)), a.draft_stride = d.V;
  a.input_ids = reinterpret_cast<const int32_t*>(rec_u64(SR_SS + SS_IDS));
  a.positions = reinterpret_cast<const int64_t*>(rec_u64(SR_SS + SS_POSV));
  a.logits_indices = reinterpret_cast<const int64_t*>(rec_u64(SR_SS + SS_LIDX));
  a.seed = reinterpret_cast<const int64_t*>(rec_u64(SR_SS + SS_SEED));
  // 【注】top_p 以 fp32 位模式存放在一个 int32 字里。
  a.top_p = __int_as_float(rec_i32(rec, SR_SS + SS_TOP_P));
  // 【注】chunks = min(32, SM 数 / T)：阶段 A 把所有 SM 分给 T 行，每个 SM 一个 chunk。
  a.V = (int)d.V, a.T = T, a.chunks = min((int)d.chunks, (int)d.slices / T);  // (phase A: the SMs over the T rows)
  a.part = reinterpret_cast<SsPart*>(d.part), a.hist = reinterpret_cast<uint32_t*>(d.hist);
  a.rhist = reinterpret_cast<uint32_t*>(d.rhist), a.chunks_done = reinterpret_cast<uint32_t*>(d.done);
  a.dpart = reinterpret_cast<float2*>(d.dpart), a.amax = reinterpret_cast<unsigned long long*>(d.amax);
  // 【注】state 缓冲区：前面 SS_MAX_T 个 SsFact，后面 SS_MAX_T 个 SsRow。
  a.facts = reinterpret_cast<SsFact*>(d.state);
  a.rows = reinterpret_cast<SsRow*>(d.state + sizeof(SsFact) * SS_MAX_T);
  // 【注】输出指针偏移到第 r 个 ring 槽：sampled 每槽 nt 个 int64，num_sampled / num_rejected 每槽一个 int32。
  a.sampled = reinterpret_cast<int64_t*>(d.sampled) + r * d.nt, a.num_sampled = reinterpret_cast<int32_t*>(d.num_sampled) + r;
  a.num_rejected = reinterpret_cast<int32_t*>(d.num_rejected) + r;
  return a;
}

// 【注】PrevDesc：OP_PREV 指令的描述符（256 字节，schedule.py 用 struct "<9Q2q2I160x" 打包，见 add_prev）。
// 【注】rec：step record；sampled / num_sampled：设备端输出 ring；h_sampled / h_num_sampled：host ring（pinned host 内存，布局与设备 ring 相同）；
// 【注】h_flags：host ring 每个槽一个 int32 标志（也在 pinned 内存）；total_len / all_token_ids / bin_counts：vLLM V2 的请求状态（post_update 要更新的那部分）。
// 【注】【pinned memory】用 cudaHostAlloc/pin_memory 分配的页锁定主机内存，GPU 可以直接用地址读写（英文注释说在这里是经 NVLink-C2C 写的），
// 【注】不需要单独发起一次 cudaMemcpy；GPU 写完后，CPU 直接读这块内存就能拿到结果。
// OP_PREV's descriptor (an OpDesc's 256 bytes, schedule.py PREV): the step record, the spec sampler's output ring, its
// host ring (pinned host memory, the same layout: the device writes it over NVLink-C2C) and the host ring slots' flags,
// V2's request states (bin_counts: the penalties' output counts, 0 when V2 has none; strides in elements)
struct PrevDesc {
  uint64_t rec;
  uint64_t sampled, num_sampled;
  uint64_t h_sampled, h_num_sampled, h_flags;
  // 【注】total_len：每个请求已有的 token 总数（int32）；all_token_ids：每个请求的全部 token（行跨度 all_stride）；
  // 【注】bin_counts：惩罚项（penalties）用的"每个 token 已输出几次"计数（行跨度 bin_stride），vLLM 没有该状态时为 0。nt：每个 ring 槽的行数。
  uint64_t total_len, all_token_ids, bin_counts;
  int64_t all_stride, bin_stride;
  uint32_t nt, pad0;
  uint32_t pad[40];
};
static_assert(sizeof(PrevDesc) == 256, "PrevDesc layout");

// 【注】OP_PREV（prev_outputs）：最后一个 SM 的 prologue warps 执行的第一条指令（这组线程本来就要等 embedding，此时空闲；本次 launch 里没人读它写的东西，所以不需要同步）。
// 【注】它处理的是"上一次 launch 的那一步"的输出 ring 槽：因为在同一个 CUDA stream 上，上一次 launch（以及 host 在两次 launch 之间排进 stream、作用于该槽的操作）都已完成，
// 【注】所以这里读到的就是最终结果，不需要任何跨 SM 的等待。（推测：放到下一次 launch 做，而不是在本次 launch 的尾部做，就是为了不必在尾部等阶段 C 完成，也省掉一次单独的拷贝。）
// 【注】它做两件事（由 step record 的 BK_PREV 字指示）：
// 【注】PREV_POST：完成 vLLM V2 post_update 中的一部分——把采样出的 token 追加到 all_token_ids、更新 total_len 和 bin_counts
// 【注】（last_sampled_tokens 和 num_computed_tokens 由同一次 launch 的 OP_BOOK 处理，见 step.cuh book_inputs）；
// 【注】PREV_OUT：把输出写进 host ring，再写该槽的 flag，vLLM 的异步输出（runner.py LaunchedOutput.get_output → mk_wait_flag）一直轮询这个 flag，看到后直接读 host ring，不需要再拷贝。
// 【注】__noinline__：让这段代码不内联进 mk_main，避免影响主循环的代码布局。pt 是组内线程号（一个线程负责一行），nth 是组内线程数，bar 是命名 barrier。
// OP_PREV, the first instruction of the last SM's prologue warps (nth threads, which wait for the embedding otherwise;
// nothing in the launch reads what it writes): the previous launched step's ring slot as the host left it (its sampler
// output, after anything its caller enqueued on it before this launch); not inlined: its code out of mk_main's
__device__ __noinline__ void prev_outputs(const PrevDesc& d, int pt, int nth, int bar) {
  const int32_t* rec = reinterpret_cast<const int32_t*>(d.rec);
  // 【注】w：BK_PREV 字（由 step.py launch() 按 runner.py take_pending 的结果填写）。位 0 PREV_OUT、位 1 PREV_POST、位 2-3 ring 槽号、位 4-7 行数 T、位 8-31 请求在 V2 请求状态里的行号。
  const uint32_t w = (uint32_t)rec_i32(rec, SR_BK + BK_PREV);
  const bool out_pending = (w & PREV_OUT) != 0u, post_pending = (w & PREV_POST) != 0u;
  const int64_t r = (w >> PREV_SLOT_SHIFT) & PREV_SLOT_MASK, T = (w >> PREV_T_SHIFT) & PREV_T_MASK;
  const int64_t req = w >> PREV_REQ_SHIFT;
  // 【注】row0：该槽在 sampled ring 里的起始下标。
  const int64_t row0 = r * d.nt;
  // 【注】所有 load 先发出、并行执行：本槽的 num_sampled、本线程那一行的 token（__ldcg 走 L2）、请求当前的 total_len。
  // (every load first, in parallel)
  const int32_t ns = __ldcg(reinterpret_cast<const int32_t*>(d.num_sampled) + r);
  const int64_t tok = pt < T ? __ldcg(reinterpret_cast<const int64_t*>(d.sampled) + row0 + pt) : 0;
  int32_t* total = reinterpret_cast<int32_t*>(d.total_len) + req;
  const int32_t len = post_pending ? *total : 0;
  // 【注】PREV_POST：前 ns 个线程各把一个 token 写到 all_token_ids[req, len + pt]；bin_counts[req, tok] 原子加 1（加法可交换，顺序无关）。
  // PREV_POST: the rest of V2's post_update (OP_BOOK takes the last sampled token and the computed tokens): the sampled
  // tokens appended to the token ids at the total length, with their output counts (the sums commute)
  if (post_pending && pt < ns) {
    reinterpret_cast<int32_t*>(d.all_token_ids)[req * d.all_stride + len + pt] = (int32_t)tok;
    if (d.bin_counts) atomicAdd(reinterpret_cast<int32_t*>(d.bin_counts) + req * d.bin_stride + tok, 1);
  }
  // 【注】PREV_OUT：每个线程把一行的 token 写进 host ring，0 号线程写 num_sampled；__threadfence_system 保证这些写在之后的 flag 之前对 host 可见。
  // PREV_OUT: its outputs into the host ring, then the slot's flag (V2's async output waits for it: no copies)
  if (out_pending) {
    if (pt < T) reinterpret_cast<int64_t*>(d.h_sampled)[row0 + pt] = tok;
    if (pt == 0) reinterpret_cast<int32_t*>(d.h_num_sampled)[r] = ns;
    __threadfence_system();  // (each thread's host stores before the flag: system scope)
  }
  // 【注】同步：所有线程都已读过 total_len（上面的 len），0 号线程才能改写它。
  named_sync(bar, nth);  // (the total length written once every thread has read it)
  // 【注】0 号线程：total_len += ns；然后写 flag。
  if (pt == 0) {
    if (post_pending && ns > 0) *total = len + ns;
    if (out_pending) {
      // 【注】再一次系统级 fence，然后用 st.release.sys（系统范围的 release 存储）把 flag 写成本次的序号 BK_SEQ。
      // 【注】host 侧 mk_wait_flag 用 acquire load 轮询 flags[slot] == seq，看到后再读 host ring，保证读到的是 GPU 已写完的数据。
      // 【注】序号每次加 1（runner.py DecodeLaunch.seq），所以旧的 flag 值不会被误认成这一次。
      __threadfence_system();
      asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(reinterpret_cast<uint32_t*>(d.h_flags) + r),
                   "r"((uint32_t)rec_i32(rec, SR_BK + BK_SEQ)) : "memory");
    }
  }
}

}  // namespace mk
