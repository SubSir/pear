// 【注】=== 文件总览（新手先读这一段）===
// 【注】本文件实现 Qwen3.5/3.8 混合模型中 Gated DeltaNet（GDN，一种"线性注意力"）层的核心，是 megakernel 的指令 OP_GDNT。
// 【注】megakernel：整个解码步只启动一个常驻 kernel，每个 SM 一个 CTA，按 schedule.py 预先排好的"指令表"依次执行各算子；
// 【注】  算子之间靠全局内存里的计数器（counter）和"带标签字"（tagged word，见下文 GT_IN_LL）同步，而不是靠多次 kernel launch。
// 【注】线性注意力 vs 普通注意力：普通注意力要缓存全部历史 token 的 K/V；GDN 把历史压缩进每个 value 头一个固定大小的
// 【注】  状态矩阵 S（这里每头 [V=128][K=128] fp32），每来一个 token 更新一次 S，显存和单步计算量都与上下文长度无关。
// 【注】GDN 每个 token 的递推（与 vLLM / FLA 的 fused_recurrent 一致；按状态的一行 h = S[r][:]（长度 K=128）来写）：
// 【注】  d = exp(g)            g<0 是对数衰减（"门控"），d∈(0,1)，让旧记忆按指数遗忘
// 【注】  h ← d·h               先衰减
// 【注】  u = beta·(v_r − h·k̂)  delta rule：状态对 k̂ 的"预测" h·k̂ 与真实值 v_r 的误差，beta∈(0,1) 是写入强度
// 【注】  h ← h + u·k̂           沿 k̂ 方向写入修正量 u（本文件把 u 叫"correction" e）
// 【注】  o_r = h·q̂             输出 = 更新后的状态行与查询的点积
// 【注】  其中 k̂、q̂ 是 L2 归一化后的 key / query（q̂ 还乘了 scale = K^-0.5），v_r 是 value 向量的第 r 个分量。
// 【注】q/k/v/a/b/z 是什么：
// 【注】  q、k、v：输入 hidden 经 in_proj_qkv 投影，再过宽度 4 的因果短卷积 conv1d + SiLU 得到（每个通道独立卷积）；
// 【注】  a、b：in_proj_ba 投影出的每头一个标量：beta = sigmoid(b)，g = −exp(A_log)·softplus(a + dt_bias)；
// 【注】  z：in_proj_z 投影出的门，用在输出端的 gated RMSNorm：y = RMSNorm(o)·w·(z·sigmoid(z))，然后送进 out_proj。
// 【注】投机解码下的问题：target 一步 verify 一个 T 个 token 的"块"（T<=8：上一步采样出的 token + 若干 draft token），
// 【注】  但只有前 c 个会被接受（committed），所以不能把"块末状态"直接写回当作下一步的起点。
// 【注】replaySSM（本文件的核心机制）：本步只保存"块开始时"的状态（run）和本块的输入记录（record：卷积输入、b/a）；
// 【注】  下一步拿到被接受数 c 后，先把上一块前 c 个 token 在状态上"重放"（replay）一遍，得到新块的起始状态，再算新块。
// 【注】  被拒 token 的影响因此永远不会进入状态，也不需要备份 / 回滚状态。
// 【注】块内 T 个 token 的输出不逐个串行算，而用 delta rule 的"并行形式"（见 gt_coeffs 前的推导）：先用 tensor core
// 【注】  一次算出起始状态与所有 k、q 的点积，再在 T×T 的下三角小系统上做前代求解。
// 【注】与其它文件的连接：megakernel.cu 的 OP_GDNT / OP_GDNT_PRE 分支调用本文件的 gdn_t_core_any / gdn_t_replay_any /
// 【注】  gdn_t_finish；schedule.py 的 add_gdn_t 打包 GdnTDesc；step.py 填步参数字（GdnStepWord）；runner.py 维护 parity 与 c 的指针。
// Gated DeltaNet core of a step of T <= 8 tokens under replaySSM, as megakernel instructions: one instruction per
// (value head hv, third of its 128 state rows), 144 items (GDN_ITEMS), run by the 256 prologue threads: the state rows
// replay the previous block's committed tokens, then give this block's outputs by the delta rule's parallel form.
#pragma once
#include "common.cuh"

namespace mk {

// 【注】形状常量：GT_H=16 个 key 头（q/k 共用），GT_HV=48 个 value 头，每头 key 维 GT_K=128、value 维 GT_V=128。
// 【注】48 个 value 头共享 16 个 key 头（每 3 个 value 头共用一组 q/k，类似 GQA）。数值与 common/csrc/gdn.cuh 的 GDN_* 相同。
constexpr int GT_H = 16, GT_HV = 48, GT_K = 128, GT_V = 128;
// 【注】卷积通道总数 = q(16×128) + k(16×128) + v(48×128) = 10240；三者在通道维上按 q、k、v 顺序拼接。
constexpr int GT_CONV = 2 * GT_H * GT_K + GT_HV * GT_V;  // 10240: q, k, v channels
// 【注】q、k、v 在 10240 个卷积通道里各自的起始下标。
constexpr int GT_QOFF = 0, GT_KOFF = GT_H * GT_K, GT_VOFF = 2 * GT_H * GT_K;
// 【注】工作单元 item = (value 头 hv, 该头 128 行状态的第几段 rb∈{0,1,2})，共 48×3 = 144 个。
// 【注】schedule.py add_gdn_t 给每个 SM 发一条 OP_GDNT 指令，tile = SM 编号 = item 编号；SM 多于 144 时多出的 SM 无工作。
constexpr int GT_ITEMS = GT_HV * 3;
// 【注】一步最多 verify 的 token 数 T（gdn_t_core_any：T=8 对应 7 个 draft 的 verify 步）。
constexpr int GT_MAXT = 8;
// 【注】record 中每个通道保存的条目数：3 个窗口（块前 3 个卷积输入，卷积核宽 4 所以要 3 个历史）+ 最多 8 个本块输入。
constexpr int GT_SEQ = GT_MAXT + 3;  // record entries per channel: the window (3), the block's inputs (<= MAXT)
// 【注】一个 item 的状态行数上限：每头 128 行按偶数边界切成 42、42、44。
constexpr int GT_MAXR = 44;          // state rows per item (42, 42, 44)
// 【注】模型隐藏维 5120 = in_proj_ba 的输入维（GT_BA_DOT 模式在本文件里自己做点积时的长度）。
constexpr int GT_DMODEL = 5120;      // in_proj_ba's K (GT_BA_DOT)
// 【注】参与 GDN 核心的线程数：megakernel 每个 CTA 的 prologue 角色有 8 个 warp（CTA 内 warp 8..15）共 256 线程。
// 【注】下文 pt 是 prologue 内的线程号 0..255，wp = pt>>5 是 prologue 内的 warp 号 0..7，lane = pt&31。
constexpr int GT_NT = 256;           // threads
// the instances compiled in: T = 8 (bit 1), T = 4 (5), any T (2), the split mode's T = 8 / 4 cores (6)
// 【注】GT_INSTANCES 是编译期位掩码，决定 gdn_t_core 模板实例化哪些版本（每个实例都是一大段代码，全编会占指令缓存）。
// 【注】默认 110 = 2+4+8+32+64：T=8、任意 T、（位 8：下面没有对应常量，推测为遗留位）、T=4、拆分模式；
// 【注】T=1 专用实例（位 1）和直通实例（位 16）默认不编译，T=1 的步走通用实例 gdn_t_core<0>。
#ifndef GT_INSTANCES
#define GT_INSTANCES 110
#endif
// 【注】下面每个常量是 GT_INSTANCES 的一位，gdn_t_core_any 按位判断该实例是否被编译进来。
constexpr int GT_INST_T1 = 1;        // GT_INSTANCES' bits: T = 1
constexpr int GT_INST_T8 = 2;        // T = 8
constexpr int GT_INST_ANY = 4;       // any T
constexpr int GT_INST_DIR = 16;      // the direct mode's T = 1
constexpr int GT_INST_T4 = 32;       // T = 4
constexpr int GT_INST_REP = 64;      // the split mode's T = 8 / 4
// 【注】item 内线程分工：warp 0-5 负责状态行（每行 4 个线程，6×32/4 = 48 行 >= 44）以及行与 k/q 点积的 tensor core MMA；
// 【注】warp 6-7（pt >= 192）计算块内系数矩阵 M、N（gt_coeffs）。
constexpr int GT_ROW_WARPS = 6;      // warps 0-5: the state rows (4 threads a row), the rows' MMAs
constexpr int GT_COEF_PT0 = 192;     // warps 6-7 (from this thread): the coefficients (gt_coeffs)
// 【注】第二个具名 barrier（bar2，megakernel.cu 的 BAR_GDNT）的参与线程数：系数阶段是 warp 6-7，输出阶段是 warp 0-1。
constexpr int GT_PAIR_THREADS = 64;  // two warps: bar2's (warps 6-7; warps 0-1 in the output phase)
// 【注】卷积阶段：pt<128 的线程各负责本 key 头 q 的一个通道，pt>=128 的负责 k 的一个通道（下标 pt−128）；
// 【注】另外 pt<R 的线程还负责 v 的一个通道（本 item 的第 pt 行，即 value 维 v0+pt）。
constexpr int GT_Q_THREADS = 128;    // threads pt < GT_Q_THREADS: the q channels, the others k (pt - GT_Q_THREADS)
// 【注】门控计算：线程 GT_GATE_PT0+t 算本块第 t 个 token 的 g、beta；线程 t（t<c）算第 t 个被重放 token 的。
constexpr int GT_GATE_PT0 = 32;      // this block's gates: threads GT_GATE_PT0 + t (the replayed tokens': t)
// 【注】L2 归一化的 epsilon（与 FLA 的 l2norm 相同）：k̂ = k·rsqrt(Σk² + eps)，q 同理。
constexpr float GT_L2_EPS = 1e-6f;   // FLA's l2norm epsilon (q and k)

// 【注】重放记录（replay record）：每个 GDN 层一份，按步的奇偶（parity）有两个副本：本步写 parity 副本，读 1−parity 副本
// 【注】（上一步写的），读写互不冲突。一个副本 GTR_BYTES = 227072 字节（与 step.py 的 GDNT_REC_BYTES 相同），布局：
// 【注】  [0, 256)      头部：int32 P（该块第一个 token 的位置）、T（该块 token 数）
// 【注】  [256, ...)    GTR_SEQ：bf16 [11][10240]，第 e 项是位置 P−3+e 的卷积输入（e=0..2 是窗口，3..3+T−1 是该块的输入）
// 【注】  之后          GTR_AB：bf16 [8][96]，该块每个 token、每个 value 头的 b 和 a（重放时据此重算 g、beta）
// the replay record of one layer, one copy (two by step parity): bytes
constexpr uint32_t GTR_HDR = 0;      // int32 [GTR_P] the block's first position P, [GTR_T] its tokens T
constexpr int GTR_P = 0;             // GTR_HDR's word P
constexpr int GTR_T = 1;             // its word T
constexpr uint32_t GTR_SEQ = 256;    // bf16 [GT_SEQ][GT_CONV]: entry e, the conv input at position P - 3 + e
// 【注】GTR_AB 的字节偏移 = 256 + 11×10240×2。
constexpr uint32_t GTR_AB = GTR_SEQ + GT_SEQ * GT_CONV * 2;  // bf16 [GT_MAXT][2 * GT_HV]: head h's b at h, a at 48 + h
// 【注】副本总字节数，向上取整到 256 的倍数。
constexpr uint32_t GTR_BYTES = (GTR_AB + GT_MAXT * 2 * GT_HV * 2 + 255) / 256 * 256;

// 【注】步参数字（step words）：host 每次 launch 前填进 step record 头部（step.py launch 的 gdn_words），
// 【注】megakernel 开始时把头部复制到每个 CTA 的共享内存 rec_sh（common/csrc/step.cuh），本文件用 gt_word() 读取。
// 【注】下面的枚举值是各个字在 SR_GDNT 区段内的下标。
// the step's words for this op (int32, GdnTDesc::step)
enum GdnStepWord : int {
  GS_T = 0,         // the block's tokens (1..GT_MAXT)
  // 【注】GS_FIRST=1：上一步是 vLLM 自己跑的（如 prefill），没有本文件的 record，起始状态 / 窗口要从 vLLM 的缓存槽读。
  GS_FIRST = 1,     // 1: no record (the first step after a vLLM step of the request)
  GS_PARITY = 2,    // the record copy this step writes (it reads 1 - parity)
  // 【注】vLLM 的 mamba 前缀缓存按块（block，以 token 计）保存状态检查点；块大小 > 8，所以一个块内最多跨一次块边界。
  // 【注】块边界处的状态要写回 vLLM 的槽（见 gdn_t_finish 的 boundary candidate）。
  GS_BLOCK = 3,     // vLLM's mamba block size (tokens, > GT_MAXT)
  // 【注】vLLM 投机解码的 conv 状态每槽有 3+num_spec 项，窗口从第 num_accepted−1 项起；step.py 目前总是填 0。
  GS_CONV_OFF = 4,  // GS_FIRST: the window's first entry in vLLM's conv slot (num_accepted - 1; 0 after a prefill)
  // 【注】直通模式（direct）：T=1 且没有 draft（K=0）的普通解码步。这个 token 一定被提交，所以直接把它之后的状态写进 run，
  // 【注】record 里不留需要重放的内容。
  GS_DIRECT = 5,    // 1 (T = 1 only): the block's token is committed (a q_len = 1 step, K = 0): the state after it is
                    // written (after the release) and the record holds nothing to replay
  // 【注】上一块被接受（committed）的 token 数 c 的设备地址。runner.py 让它指向上一次 spec 采样器的 num_sampled 或 vLLM 的
  // 【注】num_accepted_tokens（推测：= 接受的 draft 数 + 1，即上一块 T 个输入中真正进入序列的个数）。异步调度下 host 不知道它，
  // 【注】只能给指针由 kernel 读。
  GS_C_PTR = 6,     // [6, 7] uint64: the previous block's committed count (int32 on the device)
  // 【注】指向 vLLM 的 num_computed_tokens[req]：本块第一个 token 的位置 P（已算过的 token 数）。
  GS_POS_PTR = 8,   // [8, 9] uint64: this block's first position, the request's computed tokens (int32 on the device)
  // 【注】host 已知 c 时填 1+c（kernel 省掉一次依赖于指针的读），否则填 0 表示去读 GS_C_PTR；step.py 在 direct 或 first 步填 1（c=0）。
  GS_C_HOST = 10,   // 1 + the previous block's committed count when the host knows it (no dependent loads: the count
                    // and the record's length; the q_len = 1 step's: 0 after a direct step); 0: from GS_C_PTR
  // 【注】每个 mamba KV cache group 一行 block table 的设备地址（64 位，占两个字）；表项是该 group 每个块对应的 vLLM 状态槽号。
  // 【注】Qwen 混合模型的 GDN 层分属若干 group（vLLM 的 hybrid KV cache 管理），每层用 GdnTDesc::group 选自己那行。
  GS_BT = 16,       // [16 + 2g, 17 + 2g] uint64: mamba group g's block-table row (int32 slot of each block column)
};
constexpr int GS_MAX_GROUPS = 16;  // mamba groups at most (the spec engine's model has 10)
// 【注】步参数字总数 48；step.cuh 中 SR_GDNT 的区段 [32, 80) 正好容纳。
constexpr int GS_WORDS = GS_BT + 2 * GS_MAX_GROUPS;

// 【注】本块卷积输入（q/k/v 通道的投影结果）从哪里来。in_proj_qkv 是 NVFP4 GEMV，它给出 fp32 的部分和，
// 【注】真实值 x = bf16(q_alpha × 和)，q_alpha 是该 GEMV 的全局缩放（NVFP4 权重的 per-tensor scale 等折算进来）。
enum GdnInMode : uint32_t {  // this block's conv inputs x(t, ch) = bf16(q_alpha * sum)
  // 【注】LL 模式（第 1 层起用）："带标签字"（tagged word）= 64 位：低 32 位是数据（这里是 fp32 部分和），高 32 位是标签。
  // 【注】标签 = (epoch+1)<<1 | 是否有两个部分（K 维被拆成两半分别计算，各写一个字）。epoch 是 launch 序号，+1 让初值 0 无效。
  // 【注】消费者不等计数器，直接轮询这些字，标签等于本次 launch 的值就说明数据已到——省掉"等计数器→再读数据"的一次往返。
  GT_IN_LL = 0,   // in_proj_qkv's sums per part as tagged words {fp32, (epoch + 1) << 1 | part 0 of two}, polled:
                  // word (part, t, ch) at qw + part * qw_part + ch * qw_ch + t * qw_t
  // 【注】ACC 模式（第 0 层用）：等 in_proj_qkv 的完成计数器后，直接读它的 fp32 累加器（按 epoch 奇偶有两个副本）。
  GT_IN_ACC = 1,  // after the dependency's counter: in_proj_qkv's fp32 accumulator, copy epoch & 1 (qw + parity *
                  // qw_part bytes), sum (t, ch) at ch * qw_ch + t * qw_t floats
};
// 【注】b、a（in_proj_ba 的 bf16 输出）从哪里来，三种模式：
enum GdnBaMode : uint32_t {  // b / a of this block's tokens: in_proj_ba's bf16 output
  // 【注】T=1 时在本文件里自己做点积：in_proj_ba 权重的两行（本头的 b 行、a 行）× in_proj_qkv 的 prologue 留在 smem 的归一化输入。
  GT_BA_DOT = 0,   // T = 1: dot products of its rows (ba_w) with the normed input bf16 at GT_XN_OFF
  // 【注】in_proj_qkv 的 prologue 已在本 SM 的 smem 里算好本 item 所在头的 b、a 的和（megakernel.cu 的 pro_ba_pub）；第 1 层起用这个。
  GT_BA_SMEM = 1,  // fp32 sums [2][GT_MAXT] (b, then a) at GT_BA_OFF, left by in_proj_qkv's prologue on this SM
  // 【注】第 0 层：in_proj_ba 是单独的算子，等它的计数器后读其 bf16 输出。
  GT_BA_OP = 2,    // after the dependency's counter: an op's bf16 output, token t's b of head h at
                   // ba + t * GT_BA_RS + h, a at + 48 (copy epoch & 1 at + ba_stride bytes)
};
// GT_BA_OP: the op's token row stride, its M tiles' rows (an ACC_CNT op writes token t's outputs at t * mtiles * 128:
// the 96 rows in one tile)
// 【注】= 128：每个 token 的 96 个输出（48 个 b + 48 个 a）占一个 128 行的 M tile，所以 token t 的那一行从 t×128 开始。
constexpr uint32_t GT_BA_RS = (2 * GT_HV + 127) / 128 * 128;
// 【注】flags 位 1：beta 先舍入成 bf16（schedule.py 的 add_gdn_t 目前不设置此位）。
constexpr uint32_t GT_BETA_BF16 = 1;  // GdnTDesc::flags: beta rounded to bf16
// GdnTDesc::flags: the split mode's core: the replay is an instruction of its own (gdn_t_replay_any, OP_GDNT_PRE, any
// earlier instruction of this SM: it depends only on the previous step), leaving this block's start state in `run` and
// its window in its record copy (entries 0..2), where the core starts from (no replay, no previous block's record)
// 【注】拆分模式（split mode）：把"重放"拆成单独的指令 OP_GDNT_PRE，排在同一 SM 更早的位置（step.py 的 pre_at：上一层的
// 【注】gate_up 之后），因为重放只依赖上一步，可以和前面的算子重叠；之后的 OP_GDNT 核心直接从 run 读本块起始状态，
// 【注】从本步 record 副本的 0..2 项读窗口，不再重放。
constexpr uint32_t GT_REPLAYED = 2;
// GdnTDesc::flags: the output phase applies out_proj's gated RMSNorm (FLA's y = (x * rstd) * w * (z * sigmoid(z)) per
// head, x = bf16(o), the head's three items' sums of squares through ssx) and writes e4m3(clamp(y * inv_s)) into act in
// out_proj's B layout, which out_proj only bulk-copies (PRO_ACT)
// 【注】输出阶段融合 out_proj 之前的 gated RMSNorm 并量化成 FP8（e4m3），按 out_proj GEMV 的 B 操作数布局写好；add_gdn_t 总是设置此位。
constexpr uint32_t GT_GNORM = 4;

// 【注】OP_GDNT 的描述符：megakernel 里每个算子占一个 256 字节的 OpDesc 槽，这里按同样大小解释它。
// 【注】由 schedule.py 用 struct 格式 GDNT 打包，字段顺序和类型必须与这里逐一对应。
struct GdnTDesc {        // an OpDesc's 256 bytes (schedule.py GDNT)
  // 【注】卷积权重：每个通道 4 个 tap，bf16。
  uint64_t conv_w;       // bf16 [GT_CONV][4]
  // 【注】每个 value 头的 A_log（fp32）与 dt_bias（bf16），用于算对数衰减 g。
  uint64_t a_log;        // fp32 [HV]
  uint64_t dt_bias;      // bf16 [HV]
  // 【注】run：本层自己的 fp32 运行状态 [48][128][128]，存"上一块开始时"（重放之后则是本块开始时）的状态。
  // 【注】行内 float4 按 j^(r&7) 交错存放（swizzle，原因见下方 smem 布局），这样 bulk copy 进 smem 后直接就是 MMA 要的布局。
  uint64_t run;          // fp32 [HV][V][K]: the running state (the start of the previous block), each row's float4 j at
                         // j ^ (r & 7), r the row's index in its item: the swizzled layout of H, which the core's bulk
                         // copy then lands as its MMAs read it
  // 【注】vLLM 自己的状态缓存（每槽 [48][128][128] fp32，自然布局）：first 步从这里读起始状态，块边界处把状态写回这里。
  uint64_t ssm_state;    // vLLM's fp32 state cache, slot stride ssm_slot_stride floats
  // 【注】vLLM 的卷积状态缓存：每槽 [conv_len][10240] bf16。
  uint64_t conv_state;   // vLLM's bf16 conv cache [slots][conv_len][GT_CONV], slot stride conv_slot_stride elements
  uint64_t rec;          // the replay record: 2 copies of GTR_BYTES
  // 【注】本块卷积输入的地址（含义随 in_mode 而定）。
  uint64_t qw;           // this block's conv inputs (GdnInMode)
  // 【注】ll / out：不融合 gated norm 时的输出（带标签字版本、普通 bf16 版本）；GT_GNORM 路径不写它们。
  uint64_t ll;           // the output as tagged words [GT_MAXT][HV][V / 2] {bf16 pair, launch token}
  uint64_t out;          // the output bf16 [GT_MAXT][HV * V]
  // 【注】（本文件读步参数字走 rec_sh / gt_word，不经由这个字段。）
  uint64_t step;         // the step's words (GdnStepWord)
  uint64_t ba;           // GT_BA_DOT: in_proj_ba's weights bf16 [2 * HV][GT_DMODEL]; GT_BA_OP: its output
  // 【注】下一条指令（out_proj）的门控 z 的 fp32 和（第 0 层预取 gate 时用，见 gate_rng）。
  uint64_t gate_src;     // the next instruction's gate z: its fp32 sums, copy 0
  float scale;           // K^-0.5
  float q_alpha;         // in_proj_qkv's alpha (sum -> value)
  // 【注】conv_state、ssm_state 相邻槽之间的距离（元素数）。
  uint32_t conv_slot_stride, ssm_slot_stride;
  uint32_t conv_len;     // vLLM's conv state length (3 + speculative tokens)
  // 【注】qw_part：qw 中两个部分之间的距离；qw_ch：相邻通道之间的距离（以字或 float 计）。
  uint32_t qw_part, qw_ch;
  uint32_t group;        // the layer's mamba KV cache group
  // 【注】in_mode：GdnInMode；ba_mode：GdnBaMode；flags：GT_BETA_BF16 / GT_REPLAYED / GT_GNORM 的组合。
  uint32_t in_mode, ba_mode, flags;
  uint32_t ba_stride;    // GT_BA_OP: bytes between its parity copies (0: one)
  uint32_t gate_stride;  // the gate z's parity stride (bytes)
  uint32_t qw_t;         // `qw`'s stride (words / floats) between the tokens of a channel (0: 1, the tokens contiguous)
  // 【注】以下字段只在 GT_GNORM（融合 gated RMSNorm + FP8 量化）时使用：
  // GT_GNORM:
  // 【注】zw：in_proj_z 输出的带标签字 {低 16 位 bf16 的 z, 高 16 位 token 标签}，每个 token 一行，行距 zrs。
  uint64_t zw;           // in_proj_z's tagged words [NT][zrs] {bf16, token16} (0: layer 0, z from the qkvz sums at qw)
  // 【注】act：out_proj 的 FP8 输入；每个 value 头一个 K chunk（GT_CHUNK_B = 8 个 token × 128 字节）。
  uint64_t act;          // out_proj's FP8 operand: K chunk (head) h's GT_MAXT rows at act + h * GT_CHUNK_B (B layout)
  uint64_t nw;           // the gated norm's weight bf16 [V]
  // 【注】ssx：RMSNorm 要整个头 128 行的平方和，而一个头分在 3 个 item（3 个 SM）上；每个 item 把自己那部分平方和以
  // 【注】带标签字 {fp32, epoch+1} 发布到 ssx[hv][rb][t]，再轮询另外两个 item 的。
  uint64_t ssx;          // the heads' partial sums of squares {fp32, token32} [HV][3][GT_MAXT]
  float eps, inv_s;      // the gated norm's epsilon; 1 / out_proj's FP8 input scale
  uint32_t zrs;          // in_proj_z's token row stride (values)
  // 【注】act_stride：out_proj 轮询 act 中仍为 0xFF 的字节来判断数据是否到达（e4m3 截断到 ±448 后不会产生 0xFF）。
  // 【注】所以本 launch 写入的同时，要把另一个奇偶副本重置成 0xFF，留给下一次 launch。
  uint32_t act_stride;   // bytes between act's parity copies: out_proj polls copy epoch & 1 for bytes still 0xFF (no
                         // code is: |q| <= 448), so the item's bytes of the other copy go back to 0xFF here (0: one
                         // copy, copied after this op's counter)
  uint32_t pad[12];
};
static_assert(sizeof(GdnTDesc) == 256, "GdnTDesc layout");
// 【注】out_proj GEMV 的 B 操作数的一个 K chunk（这里一个 chunk = 一个 value 头的 128 个值）：8 个 token 行 × 128 字节。
constexpr uint32_t GT_CHUNK_B = GT_MAXT * 128;  // one K chunk of a GEMV's B operand: GT_MAXT rows x 128 bytes


// 【注】共享内存布局：每个 SM 的 prologue 有一块 40 KB 的 staging buffer（stg），GDN 核心借用它：
// 【注】  [0, 22528)        H：本 item 的状态行 [44][128] fp32（bulk copy 进来）
// 【注】  [22528, 24576)    GtMisc：各种小标量与 T×T 系数
// 【注】  [24576, 32768)    GT_GZ_OFF：第 0 层为 out_proj 预取的 gate
// 【注】  [30720, 40960)    GT_XN_OFF：GT_BA_DOT 时的归一化输入（与后面的 V/VV/RS 重叠，在它们被写入之前读完）
// 【注】  [32768, 36864)    V：16 个 bf16 向量 ×128（槽 0..7 是本块原始 key，8..15 是原始 query）
// 【注】  [36864, 37568)    VV：本 item 各行的原始 value [8][44] bf16
// 【注】  [37568, 40640)    RS：每行的点积暂存 [48][16] fp32（重放时还放 RP/RPV）
// 【注】  [40896, 40960)    GT_BA_OFF：GT_BA_SMEM 的 b、a 和
// 【注】swizzle 的原因：smem 分 32 个 bank（每 bank 4 字节宽），同一 warp 的多个线程访问同一 bank 的不同地址会被串行化；
// 【注】把"列块号"与"行号低 3 位"异或后存放，可让不同行的同一列落在不同 bank，MMA 取片段时无冲突。
// smem (the prologue's 40 KB staging buffer): first H, the state rows [44][128] fp32 (bulk-copied; after the replay
// float4 j of row r at j ^ (r & 7): the MMA's fragment loads conflict-free), then GtMisc
constexpr uint32_t GT_MISC_OFF = GT_MAXR * GT_K * 4;  // 22528
// the first layer's out_proj gate copy, to 32768 (GT_IN_ACC, T = 1: lands after the dependency)
constexpr uint32_t GT_GZ_OFF = 24576;
// GT_BA_DOT, T = 1: the normed input in_proj_qkv's prologue left, to 40960 (read before V, VV, RS are written)
constexpr uint32_t GT_XN_OFF = 30720;
// V: the raw keys (slots 0..7) and queries (8..15) [16][128] bf16, element k of slot n at k ^ 8 (n & 7); VV: the raw
// values of the item's rows [8][44] bf16; RS: the rows' scratch [48][16] fp32, their dot products with the keys (0..7)
// and queries (8..15), after the outputs the corrections e
// 【注】V 中的向量槽数：0..7 放本块 T 个 token 的原始 key，8..15 放原始 query。
constexpr int GT_V_SLOTS = 16;      // V's vectors: the keys, then the queries
constexpr uint32_t GT_V_OFF = 32768, GT_VV_OFF = GT_V_OFF + GT_V_SLOTS * GT_K * 2,
                   GT_RS_OFF = GT_VV_OFF + GT_MAXT * GT_MAXR * 2;
// 【注】RS 每行 16 个 float：该状态行与 8 个 key、8 个 query 的点积；输出之后前 T 项被改写成修正量 e_t（供块边界状态用）。
constexpr int GT_RS = 2 * GT_MAXT;  // floats per row of RS
// 【注】RS 的行数：warp 0-5 的 MMA 覆盖三个 16 行 tile = 48 行（>= 44）。
constexpr int GT_RS_ROWS = 48;      // rows of RS: the rows' MMAs' three 16-row tiles
// the replay's raw keys RP [8][128] bf16 (V's swizzle) and values RPV [8][44] bf16 in RS, apart from V / VV, which this
// block's conv overwrites while slower warps still replay (every warp is past the replay at the barrier after the conv)
// 【注】RP / RPV 的起止偏移（落在 RS 区内）。
constexpr uint32_t GT_RP_OFF = GT_RS_OFF, GT_RPV_OFF = GT_RP_OFF + GT_MAXT * GT_K * 2;
// 【注】staging buffer 总大小 40 KB；最后 64 字节是 GT_BA_SMEM 的 b/a 和。
constexpr uint32_t GT_STG_BYTES = 40960;  // the prologue's staging buffer
constexpr uint32_t GT_BA_BYTES = 64;      // GT_BA_SMEM's sums: fp32 [2][GT_MAXT]
constexpr uint32_t GT_BA_OFF = GT_STG_BYTES - GT_BA_BYTES;
// 【注】编译期检查各区域不越界。
static_assert(GT_RS_OFF + GT_RS_ROWS * GT_RS * 4 <= GT_BA_OFF, "smem");
static_assert(GT_RPV_OFF + GT_MAXT * GT_MAXR * 2 <= GT_RS_OFF + GT_RS_ROWS * GT_RS * 4,
              "smem: the replay's inputs in RS");

// 【注】GtMisc：H 之后的一小块 smem，存放线程之间交换的标量。各字段：
struct GtMisc {  // at GT_MISC_OFF (<= 2 KB)
  // 【注】本块原始 q、k 的平方和，按 warp 分开（q 由 warp 0-3、k 由 warp 4-7 算），相加后得 L2 范数。下标 [warp][token]。
  float red_q[4][GT_MAXT], red_k[4][GT_MAXT];  // per-warp sums of squares of this block's raw q, k
  // 【注】被重放 token 的原始 key 的平方和（warp 4-7 → 0..3）。
  float red_p[4][GT_MAXT];                      // ... of the replayed tokens' raw keys
  // 【注】M[t][i]（i<t）= beta_t·exp(G_t−G_i)·(k̂_i·k̂_t)：token i 的修正量对 token t 的影响；gt_coeffs 先写原始点积再原地缩放。
  float M[GT_MAXT][GT_MAXT];  // b_t exp(G_t - G_i) k_i.k_t (i < t) of the normed keys (first the raw k_t.k_i)
  // 【注】N[t][i]（i<=t）= exp(G_t−G_i)·(k̂_i·q̂_t)：token i 的修正量对 token t 输出的贡献。
  float N[GT_MAXT][GT_MAXT];  // exp(G_t - G_i) k_i.q_t (i <= t), normed keys, scaled normed queries (first raw)
  // 【注】本块每 token：E_t = exp(G_t)（块起点到 token t 的累计衰减）、g（对数衰减）、beta、rq / rk（q、k 的 L2 归一化因子，
  // 【注】rq 已乘 scale）、G_t = Σ_{j<=t} g_j（对数衰减的前缀和）。
  float E[GT_MAXT], g[GT_MAXT], beta[GT_MAXT], rq[GT_MAXT], rk[GT_MAXT], G[GT_MAXT];  // this block's
  float gp[GT_MAXT], bp[GT_MAXT];  // the replayed tokens' log decay, beta
  // 【注】bb / aa：本块 b、a（bf16 值），在 gdn_t_finish 里写进 record 供下一步重放。
  float bb[GT_MAXT], aa[GT_MAXT];  // this block's b, a (bf16 values, for the record)
  // 【注】GT_BA_DOT 的每 warp 部分和（[0] 是 b，[1] 是 a）。
  float red[2][8];                 // GT_BA_DOT's per-warp sums
  // 【注】线程 0 写、其余线程读的步参数（下标见 GtParam）。
  int32_t prm[16];                 // the step's parameters (GP_*)
  // 【注】GT_GNORM：warp 0-1 各自的每 token 平方和。
  float gn[2][GT_MAXT];            // GT_GNORM: warps 0-1's partial sums of squares
  // GT_GNORM's operands, loaded at the core's start (off the output phase's critical path: a load there is an L2 round
  // trip under the weight streams): the descriptor's fields (thread GT_NT - 1), the rows' norm weights (threads < R)
  uint64_t go_act, go_zw, go_ssx;
  // 【注】go_*：线程 255 预读的 GdnTDesc 字段（act、zw、ssx 的地址，eps、1/s_in、act 副本距离、z 行距）；go_wn：每行的 norm 权重。
  float go_eps, go_inv_s;
  uint32_t go_act_stride, go_zrs;
  float go_wn[GT_MAXR];
};
static_assert(GT_MISC_OFF + sizeof(GtMisc) <= GT_GZ_OFF, "GtMisc");
// 【注】GtMisc::prm 的下标。常用的：GP_POS 本块位置 P；GP_BND 本块内到下一个 vLLM 块边界的 token 数 j（j<=T 时本块跨过
// 【注】边界，需要在 finish 中保存那里的状态，否则为 0）；GP_SLOT / GP_BSLOT：first 步读的 vLLM 槽、边界状态写入的槽。
enum GtParam : int {
  GP_T = 0, GP_C, GP_POS, GP_FIRST, GP_PARITY, GP_BLOCK, GP_BND, GP_CONVOFF, GP_SLOT, GP_BSLOT, GP_DIRECT,
  GP_HNAT,  // H in the natural layout (the T = 1 instance), else swizzled
  GP_HPOST, // H holds the state after the block (the T = 1 instance), else at its start
};

// 【注】item 编号 → (hv 头, rb 段号, v0 起始行, R 行数, ih 对应的 key 头)。item>=144 时 has_work=false：
// 【注】这种 SM 不算任何东西，但仍要走完同样的 barrier / mbarrier 序列，否则会和其他线程错位。
// one item's rows and key head
struct GtItem {
  int hv, rb, v0, R, ih;
  bool has_work;
};
__device__ __forceinline__ GtItem gt_item(uint32_t item) {
  GtItem it;
  it.has_work = item < GT_ITEMS;
  it.hv = it.has_work ? item / 3 : 0;
  it.rb = it.has_work ? item % 3 : 0;
  // rows [v0, v1) of the head: even boundaries (0, 42, 84, 128: the tagged words carry row pairs)
  // 【注】v0 = 2·floor(64·rb/3)：0、42、84；边界取偶数，因为输出的带标签字一次装两行（一对 bf16）。
  it.v0 = 2 * ((GT_V / 2) * it.rb / 3);
  const int v1 = it.rb == 2 ? GT_V : 2 * ((GT_V / 2) * (it.rb + 1) / 3);
  it.R = it.has_work ? v1 - it.v0 : 0;
  // 【注】48 个 value 头对 16 个 key 头：hv / 3 即共享的 key 头号。
  it.ih = it.hv / (GT_HV / GT_H);
  return it;
}

  // 【注】忙等宏：条件为真就空转。（宏体的续行里不能插注释。）
#define GT_WATCH(cond) \
  while (cond) {       \
  }
// 【注】mbarrier：Hopper/Blackwell 的共享内存硬件屏障对象，可声明"期望 N 字节"（expect_tx），由 TMA / bulk 异步拷贝
// 【注】完成时自动扣减；一轮完成后相位（phase）翻转，等待方按相位奇偶判断是否完成。这里用非阻塞的 test_wait 自旋。
__device__ __forceinline__ void gt_mbar_wait(uint64_t* bar, uint32_t parity) { GT_WATCH(!mbar_test(bar, parity)) }
// 【注】等全局计数器到达 target：先用 relaxed 读自旋（便宜），满足后再做一次 acquire 读，使生产者在增加计数器之前写的数据
// 【注】对本线程可见。ctr_before 用有符号差比较（回绕也正确）；计数器跨 launch 单调递增，target 一般是 (epoch+1)×每次增量。
__device__ __forceinline__ void gt_wait_counter(const uint32_t* p, uint32_t target) {
  GT_WATCH(ctr_before(ld_relaxed(p), target))
  (void)ld_acquire(p);
}

// 【注】bf16 → float：bf16 就是 fp32 的高 16 位，左移 16 位即得（gt_bfu 直接对原始 16 位做）。
__device__ __forceinline__ float gt_bf(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float gt_bfu(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
// 【注】因果短卷积 conv1d 的一个输出：窗口里的 3 个旧输入 s0,s1,s2 与当前输入 x 分别乘 4 个 tap 后累加，再 SiLU(y)=y·sigmoid(y)，
// 【注】最后舍入到 bf16。卷积核宽 4：每个通道的输出只依赖最近 4 个输入，所以只要保存最近 3 个输入（"窗口"）就能接着算。
// 【注】FMA 顺序、exp_tri、div_full 都刻意模仿 vLLM 的 Triton kernel 的 PTX，以求与 vLLM 逐位一致。
// causal_conv1d's SiLU of the fp32 FMA chain over (s0, s1, s2, x), bf16
__device__ __forceinline__ float gt_conv(float s0, float s1, float s2, float x, const float (&w)[4]) {
  float acc = 0.f;
  acc = fmaf(s0, w[0], acc);
  acc = fmaf(s1, w[1], acc);
  acc = fmaf(s2, w[2], acc);
  acc = fmaf(x, w[3], acc);
  return bf16_round(div_full(acc, 1.0f + exp_tri(-acc)));
}
// 【注】warp shuffle：__shfl_xor_sync(mask, x, m) 让 lane l 直接读 lane l^m 的寄存器 x，不经过 smem。
// 【注】gt_warp_sums 用"转置式归约"同时求 8 个值的 warp 和：xor 16 一步让每个 lane 只保留 8 个里的 4 个（与对方交换另一半并相加），
// 【注】xor 8 再减半到 2 个，xor 4 到 1 个，最后 xor 2、xor 1 把同组 4 个 lane 相加；共 9 次 shuffle，比 8 次独立 warp_sum（40 次）少。
// The per-warp sums of v[0..7] (zeros past n): a transpose-reduce (xor 16, 8, 4 halve the vector, 2 and 1 finish), 9
// shuffles; lane l holds the sum of v[(l >> 2) & 7], stored by lanes l % 4 == 0 into out[t] (n == 1: one warp sum)
__device__ __forceinline__ void gt_warp_sums(const float (&v)[GT_MAXT], int n, float* out, int lane) {
  if (n == 1) {
    const float s = warp_sum(v[0]);
    if (lane == 0) out[0] = s;
    return;
  }
  float a[4], b[2], c;
  // 【注】u16 / u8 / u4：本 lane 在每一步保留"后一半"还是"前一半"（由 lane 号的第 4、3、2 位决定）。
  const bool u16 = lane & 16, u8 = lane & 8, u4 = lane & 4;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    // 【注】发给对方的是自己不保留的那一半；收到的正好是自己要保留那一半在对方的部分和。
    const float send = u16 ? v[k] : v[4 + k];
    a[k] = (u16 ? v[4 + k] : v[k]) + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const float send = u8 ? a[k] : a[2 + k];
    b[k] = (u8 ? a[2 + k] : a[k]) + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  c = (u4 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, u4 ? b[0] : b[1], 4);
  c += __shfl_xor_sync(0xffffffffu, c, 2);
  c += __shfl_xor_sync(0xffffffffu, c, 1);
  // 【注】此时 lane l 持有 v[(l>>2)&7] 的整 warp 和；每组 4 个 lane 中由 l%4==0 的写出。
  const int t = (lane >> 2) & 7;
  if ((lane & 3) == 0 && t < n) out[t] = c;
}
// 【注】由 b、a 算门控：g = −exp(A_log)·softplus(a + dt_bias)（对数衰减，恒 < 0；exp(g) 是每步的遗忘系数），
// 【注】beta = sigmoid(b)（delta rule 的写入强度）。与 vLLM 的 fused_sigmoid_gating 相同：softplus 的输入 > 20 时直接取 x。
// log decay and beta of a head from its bf16 b, a (fused_sigmoid_gating: softplus with threshold 20)
__device__ __forceinline__ void gt_gate(float b, float a, float alog, float dtb, bool beta_bf16, float& g, float& beta) {
  constexpr float SOFTPLUS_THRESHOLD = 20.0f;  // softplus(x) = x above it
  const float x = a + dtb;
  const float sp = x <= SOFTPLUS_THRESHOLD ? logf(1.0f + exp_tri(x)) : x;
  g = -exp_tri(alog) * sp;
  beta = sigmoid_triton(b);
  if (beta_bf16) beta = bf16_round(beta);
}
// 【注】PTX：一条 16 字节的 relaxed 全局读，取回两个 64 位带标签字；每个 64 位字单独原子（值与标签一起读到，不会半新半旧）。
// 【注】.gpu 作用域保证能看到其他 SM 的写；relaxed 不带顺序保证，正确性靠标签本身。
__device__ __forceinline__ void gt_ld2(const uint64_t* p, uint64_t& a, uint64_t& b) {  // 2 tagged words (each atomic)
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
// 【注】volatile 共享内存读：每次都真的从 smem 读，编译器不会把值一直留在寄存器里（省寄存器）。
__device__ __forceinline__ uint2 gt_lds2(const void* p) {  // (volatile: re-read, not held in registers)
  uint2 v;
  asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(smem_u32(p)));
  return v;
}
// 【注】gt_h：H 第 r 行第 c 列（fp32）在 smem 中的下标：4 个 float 一组（float4），组号 c>>2 与 r&7 异或。
// 【注】gt_v：V 第 n 个向量的第 k 个 bf16 元素：8 个元素（16 字节）一组，组号与 n&7 异或。
// the swizzled smem layouts: H(r, c) (fp32 index), V(n, k) (bf16 index)
__device__ __forceinline__ int gt_h(int r, int c) { return r * GT_K + ((((c >> 2) ^ (r & 7)) << 2) | (c & 3)); }
__device__ __forceinline__ int gt_v(int n, int k) { return n * GT_K + (k ^ ((n & 7) << 3)); }
// 【注】tensor core MMA（mma.sync m16n8k8，tf32）：一个 warp 合作计算 D[16×8] += A[16×8]·B[8×8]，输入 tf32（fp32 的指数 + 10 位尾数），
// 【注】累加 fp32。lane = 4·gq + tg（gq=lane>>2，tg=lane&3）持有的片段：A 的 a0..a3 = (行 gq,列 tg)、(gq+8,tg)、(gq,tg+4)、(gq+8,tg+4)；
// 【注】B 的 b0、b1 = (k=tg, n=gq)、(k=tg+4, n=gq)；D 的 d0..d3 = (gq,2tg)、(gq,2tg+1)、(gq+8,2tg)、(gq+8,2tg+1)。
// d += a b (m16n8k8, tf32 operands, fp32 accumulators)
__device__ __forceinline__ void gt_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 【注】状态是 fp32，直接截成 tf32 会丢精度。做法：x = hi + lo 拆成两个 tf32，分别做 MMA 再累加（B 是 bf16 原值，在 tf32 中精确），
// 【注】总误差约 2^-22·|x|，接近 fp32。hi 用整数运算做"四舍五入到 tf32"：加半个 tf32 ulp，再清掉低 13 位。
// x = hi + lo as tf32 operands: hi = x rounded to tf32 (half an ulp added to the magnitude, the 13 low bits dropped),
// lo = x - hi (exact in fp32, at most 13 significant bits; the MMA reads its top 11: |error| <= 2^-22 |x|); integer
// operations, as cvt.rna.tf32 is emulated on sm_103
__device__ __forceinline__ void gt_split(float x, uint32_t& hi, uint32_t& lo) {
  constexpr uint32_t TF32_HALF_ULP = 0x1000u;  // bit 12: half an ulp of tf32
  constexpr uint32_t TF32_MASK = 0xffffe000u;  // the bits above the 13 dropped
  hi = (__float_as_uint(x) + TF32_HALF_ULP) & TF32_MASK;
  lo = __float_as_uint(x - __uint_as_float(hi));
}

// 【注】GtStep：本步参数。每个线程自己从 rec_sh 读（smem 广播读），无需等待其他线程的依赖读链。
// The step's words, read by every thread (one broadcast load per warp: no thread waits on another's chain of loads)
struct GtStep {
  int T, first, parity, B, conv_off, direct, c_host;
  const int32_t* cp;  // -> the previous block's committed count
  const int32_t* pp;  // -> this block's first position
  const int32_t* bt;  // -> the layer's group's block-table row
};
// the step's word w: in the megakernel from the CTA's copy of the record header (step.cuh rec_sh: the step's words are
// its words from SR_GDNT on, GdnTDesc::step)
// 【注】读第 w 个步参数字：rec_sh 是 step record 头部在本 CTA smem 中的副本，SR_GDNT 是本算子区段的起点。
__device__ __forceinline__ int32_t gt_word(int w) {
  return rec_sh[SR_GDNT + w];
}
// 【注】两个相邻 32 位字拼成一个 64 位值（低字在前），用于设备指针。
__device__ __forceinline__ uint64_t gt_word64(int w) {
  return (uint64_t)(uint32_t)gt_word(w) | ((uint64_t)(uint32_t)gt_word(w + 1) << 32);
}
// 【注】把本步参数全部读进 GtStep；bt 选本层所属 mamba group 的那行 block table。
__device__ __forceinline__ GtStep gt_step(const GdnTDesc& g) {
  GtStep s;
  s.T = gt_word(GS_T), s.first = gt_word(GS_FIRST), s.parity = gt_word(GS_PARITY);
  s.B = gt_word(GS_BLOCK), s.conv_off = gt_word(GS_CONV_OFF), s.direct = gt_word(GS_DIRECT);
  s.c_host = gt_word(GS_C_HOST);
  s.cp = reinterpret_cast<const int32_t*>(gt_word64(GS_C_PTR));
  s.pp = reinterpret_cast<const int32_t*>(gt_word64(GS_POS_PTR));
  s.bt = reinterpret_cast<const int32_t*>(gt_word64(GS_BT + 2 * g.group));
  return s;
}

// 【注】GtDep：外部依赖，由 megakernel.cu 的 OP_GDNT 分支构造。ctr/target：第 0 层（GT_IN_ACC / GT_BA_OP）要等的上游计数器；
// 【注】gate_rng、stg2_full：顺带为下一条指令预取 gate；done_ctr/done_target：本算子自己的完成计数器（gdn_t_finish 在 first 步等它）。
// The dependency of the GT_IN_ACC / GT_BA_OP inputs: a counter and its target (none: ctr == nullptr), and the gate
// copy of the next instruction issued right after it (gate_rng = kc0 | n1 << 8 | nck << 16 | 1 << 31)
struct GtDep {
  const uint32_t* ctr;
  uint32_t target;
  uint32_t gate_rng;
  uint64_t* stg2_full;
  // the op's own completion counter and its full target: on a first step the q / k window is read from vLLM's conv slot
  // by the 9 items of a key head, so a boundary candidate's window there waits until every item has released
  const uint32_t* done_ctr;
  uint32_t done_target;
  float* dbg_o;  // (debug) the outputs in fp32 [GT_MAXT][HV * V]; null: off
};

// 【注】GtCarry：core 结束后交给 gdn_t_finish 的少量值（release 之后才做的存储需要它们）。
// What the core leaves for the stores after the release (the rows' corrections e, for the boundary candidate, in RS)
struct GtCarry {
  int T, P, bnd, parity, first, direct;
};

// 【注】=== 并行形式推导（理解本函数与输出阶段的关键）===
// 【注】块内 T 个 token，h0 是块起始状态的一行，G_t = Σ_{j<=t} g_j，E_t = exp(G_t)。逐 token 递推是
// 【注】  h_t = exp(g_t)·h_{t−1} + e_t·k̂_t，   e_t = beta_t·(v_t − exp(g_t)·h_{t−1}·k̂_t)
// 【注】展开得 h_t = E_t·h0 + Σ_{i<=t} exp(G_t−G_i)·e_i·k̂_i，代回得
// 【注】  e_t = beta_t·(v_t − E_t·(h0·k̂_t)) − Σ_{i<t} M[t][i]·e_i,   M[t][i] = beta_t·exp(G_t−G_i)·(k̂_i·k̂_t)
// 【注】  o_t = E_t·(h0·q̂_t) + Σ_{i<=t} N[t][i]·e_i,               N[t][i] = exp(G_t−G_i)·(k̂_i·q̂_t)
// 【注】M、N 只依赖 k、q 和门控，与状态行无关，整个 item 只算一次（本函数，warp 6-7）；每行只需要 h0·k_t、h0·q_t 两组点积
// 【注】（warp 0-5 用 MMA 算），然后每行独立地前代求 e（下三角系统），再得 o。
// The coefficients of this block (warps 6-7, wt = pt - GT_COEF_PT0, named barrier bar2), from the raw vectors in V:
// warp 6's 16 MMAs give the raw key-key (rows 0..7 of [keys; queries] x keys^T) and query-key (rows 8..15) products,
// warp 7 the norm factors and the prefix sums G of the log decays; then M, N scaled (the rows solve with them)
__device__ __forceinline__ void gt_coeffs(int T, const uint16_t* V, GtMisc* ms, float scale, int wt, int bar2) {
  // 【注】MMA 片段坐标：gq = lane>>2（0..7），tg = lane&3（0..3）。
  const int lane = wt & 31, gq = lane >> 2, tg = lane & 3;
  // 【注】warp 6：16 次 m16n8k8 MMA 算 [8 个 key; 8 个 query] × keys^T。A 的前 8 行是 key、后 8 行是 query，B 是 key。
  if (wt < 32) {
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < GT_K / 8; ks++) {  // (k slots tg, tg + 4: columns c0, c0 + 1, as the rows' dots below)
      const int c0 = 8 * ks + 2 * tg;
      // 【注】从 V 读第 gq 个 key / query 在列 c0、c0+1 的一对 bf16（一个 32 位字）。
      const uint32_t kp = *reinterpret_cast<const uint32_t*>(V + gt_v(gq, c0));
      const uint32_t qp = *reinterpret_cast<const uint32_t*>(V + gt_v(gq + 8, c0));
      // 【注】拆成两个 tf32：低 bf16 左移 16 位、高 bf16 清掉低 16 位，即为合法的 fp32/tf32（bf16 在 tf32 中精确）。
      const uint32_t k0 = kp << 16, k1 = kp & 0xffff0000u, q0 = qp << 16, q1 = qp & 0xffff0000u;
      // 【注】k 维的排列（tg → 列 c0、tg+4 → 列 c0+1）对 A、B 一致即可，求和不变。两组累加器 d0/d1 按 ks 奇偶交替，
      // 【注】打断累加的依赖链、提高指令级并行。
      gt_mma(ks & 1 ? d1 : d0, k0, q0, k1, q1, k0, k1);  // A rows: keys 0..7, queries 8..15; B: the keys
    }
    // 【注】d 的前两项是行 gq（key）的结果 → M（原始 k·k），后两项是行 gq+8（query）→ N（原始 q·k）。
#pragma unroll
    for (int j = 0; j < 2; j++) {
      ms->M[gq][2 * tg + j] = d0[j] + d1[j];
      ms->N[gq][2 * tg + j] = d0[2 + j] + d1[2 + j];
    }
  } else {
    // 【注】warp 7：线程 t（t<T）算 rk_t、rq_t（四个 warp 部分平方和相加后 rsqrt），以及对数衰减前缀和 G_t 与 E_t = exp(G_t)。
    const int t = wt - 32;
    if (t < T) {
      ms->rk[t] = rsqrtf(((ms->red_k[0][t] + ms->red_k[1][t]) + (ms->red_k[2][t] + ms->red_k[3][t])) + GT_L2_EPS);
      ms->rq[t] =
          rsqrtf(((ms->red_q[0][t] + ms->red_q[1][t]) + (ms->red_q[2][t] + ms->red_q[3][t])) + GT_L2_EPS) * scale;
      float acc = 0.f;  // G_t = sum_{j <= t} g_j
#pragma unroll
      for (int j = 0; j < GT_MAXT; j++)
        if (j <= t) acc += ms->g[j];
      ms->G[t] = acc;
      ms->E[t] = exp_tri(acc);
    }
  }
  // 【注】warp 6、7 在 bar2 汇合：原始点积与归一化因子都已就绪。
  named_sync(bar2, GT_PAIR_THREADS);
  // 【注】64 个线程各负责一项 (t, i) = (wt/8, wt%8)，把原始点积原地缩放成 M、N 的最终值（归一化、衰减、beta）。
  {  // scaled by the norm factors and the decays exp(G_t - G_i): entry (t, i) by thread 8 t + i
    const int t = wt / GT_MAXT, i = wt % GT_MAXT;
    if (t < T && i <= t) {
      const float f = exp_tri(ms->G[t] - ms->G[i]);
      if (i < t) ms->M[t][i] = ms->beta[t] * f * (ms->M[t][i] * ms->rk[t] * ms->rk[i]);
      ms->N[t][i] = f * (ms->N[t][i] * ms->rk[i] * ms->rq[t]);
    }
  }
}

// 【注】=== gdn_t_core 执行流程（一个 SM 的 256 个 prologue 线程处理一个 item）===
// 【注】 1) 依赖到来之前（in_proj_qkv 还在跑）：读步参数；发起状态行的 bulk copy（来自 run 或 vLLM 槽）；
// 【注】    预取卷积权重、record 中的窗口与被重放输入、被重放 token 的 b/a；算门控。
// 【注】 2) 重放（state_rows）：把上一块被接受的 c 个 token 逐个应用到状态行上，得到本块起始状态，写回 run 并放入 H。
// 【注】 3) 本块输入：轮询 in_proj_qkv 的带标签字（或等计数器后读累加器），做 conv1d 得原始 q/k（V）、v（VV），同时写本块 record。
// 【注】 4) 输出：warp 0-5 用 MMA 算 h0·k_t、h0·q_t，warp 6-7 算系数；每行前代求 e_t 与 o_t，再融合 gated RMSNorm + FP8 量化写给 out_proj。
// 【注】之后调用者 release（通知下游可以开始），再调 gdn_t_finish 做不在关键路径上的存储。
// 【注】模板参数：TT 编译期 T（0 = 运行时读）；MODE=1 只做重放（拆分模式的 OP_GDNT_PRE）；DIR=1 直通 T=1 实例；REP=1 拆分模式下的核心。
// The core of one item up to its outputs (the caller then releases and calls gdn_t_finish). stg: the prologue's 40 KB
// staging buffer; stg_full / stg_phase: its mbarrier; bar: a named barrier of the 256 threads, bar2 one of warps 6-7.
// TT: the block's tokens at compile time (0: from the step's words); MODE 1: the replay alone; DIR, REP: gdn_t_core_any
template <int TT, int MODE = 0, int DIR = 0, int REP = 0>
__device__ __forceinline__ void gdn_t_core(uint32_t item, const GdnTDesc& g, uint8_t* stg, uint64_t* stg_full,
                                           uint32_t& stg_phase, uint32_t epoch, int pt, int bar, int bar2, const GtDep& dep,
                                           GtCarry& cy) {
  // 【注】本 item 的行范围与头号；ms 指向 smem 中的 GtMisc。
  const GtItem it = gt_item(item);
  GtMisc* ms = reinterpret_cast<GtMisc*>(stg + GT_MISC_OFF);
  // ---- before the dependency (while in_proj_qkv streams): every load at most two dependent round trips deep (the
  // step's words, then what they point to), all in flight at once; the state rows' copy as soon as its source is known
  const GtStep sp = gt_step(g);
  // (split mode: the replay is done; not in a direct step, T = 1 with nothing to replay, whose replay instruction
  // returns at once: such a step runs as without the split)
  // 【注】is_replayed：本步的重放是否已由 OP_GDNT_PRE 完成。REP 实例必然是；否则看 flags 的 GT_REPLAYED，但 direct 且
  // 【注】无需重放（c_host==1）的步除外——那种步的重放指令直接返回，核心按未拆分的方式自己处理。
  const bool is_replayed = REP || (MODE == 0 && (g.flags & GT_REPLAYED) && !(sp.direct && sp.T == 1 && sp.c_host == 1));
  // 【注】已重放的步对核心来说不再是 first（起始状态已在 run 里）。
  const int T = TT ? TT : sp.T, is_first = is_replayed ? 0 : sp.first, parity = sp.parity;
  const bool is_direct = DIR || (sp.direct && T == 1);  // (K = 0)
  // 【注】rin：本步要读的 record 副本——通常是上一步写的 1−parity；已重放时是本步的 parity（重放指令把本块窗口写进了它的 0..2 项）。
  // the previous block's record (replayed: this block's, whose window the replay instruction wrote)
  const uint8_t* rin =
      reinterpret_cast<const uint8_t*>(g.rec) + (size_t)(is_replayed ? parity : 1 - parity) * GTR_BYTES;
  // 【注】sin：该副本的卷积序列区（bf16 [11][10240]）。
  const __nv_bfloat16* sin = reinterpret_cast<const __nv_bfloat16*>(rin + GTR_SEQ);
  // 【注】staging buffer 内各区域的指针（见上方 smem 布局）。
  float* H = reinterpret_cast<float*>(stg);
  uint16_t* V = reinterpret_cast<uint16_t*>(stg + GT_V_OFF);
  uint16_t* VV = reinterpret_cast<uint16_t*>(stg + GT_VV_OFF);
  float* RS = reinterpret_cast<float*>(stg + GT_RS_OFF);
  uint16_t* RP = reinterpret_cast<uint16_t*>(stg + GT_RP_OFF);
  uint16_t* RPV = reinterpret_cast<uint16_t*>(stg + GT_RPV_OFF);
  const int wp = pt >> 5, lane = pt & 31;
  // the channels: q (pt < GT_Q_THREADS) or k of the key head (its index in the head: pt & (GT_Q_THREADS - 1)); v row
  // v0 + pt (pt < R)
  const bool is_q = pt < GT_Q_THREADS;
  const int ch = is_q ? GT_QOFF + it.ih * GT_K + pt : GT_KOFF + it.ih * GT_K + (pt - GT_Q_THREADS);
  const bool has_v = pt < it.R;
  const int chv = GT_VOFF + it.hv * GT_V + it.v0 + pt;
  // 【注】state_copy：发起状态行的异步 bulk copy（cp.async.bulk，TMA 的一维版本）：全局 → smem H，共 R×128×4 字节，
  // 【注】数据到齐时硬件自动在 mbarrier stg_full 上扣减期望字节数。无工作的 item 只 arrive 一次，保持 mbarrier 的相位序列一致。
  auto state_copy = [&](const float* src) {  // (thread 0; one copy per op: the barrier's phase)
    if (it.has_work) {
      mbar_expect_tx(stg_full, it.R * GT_K * 4);
      bulk_g2s(stg, src + ((size_t)it.hv * GT_V + it.v0) * GT_K, it.R * GT_K * 4, stg_full);
    } else {
      mbar_arrive(stg_full);
    }
  };
  // 【注】非 first：起始状态在 run 中，立即发 copy（first 步要先读出 vLLM 槽号，见下文）。
  if (pt == 0 && !is_first) {
    // 【注】fence.proxy.async：run 可能刚被本 SM 用普通写（generic proxy）写过（拆分模式的重放指令），而 bulk copy 走 async proxy；
    // 【注】这个 fence 保证 async proxy 能读到这些写。
    if (is_replayed) asm volatile("fence.proxy.async.global;" ::: "memory");  // (run: this SM's generic stores)
    state_copy(reinterpret_cast<const float*>(g.run));
  }
  // 【注】NE：要预取的 record 条目数 = 3 个窗口 + 本实例可能重放的最多输入数（上一块最多 T 个）。在知道 c 之前就全部发出读请求，
  // 【注】用一点多余带宽换掉一次依赖往返。DIR 实例只需要窗口。
  // the conv weights; the record's entries 0 .. NE - 1 of the channels (the window and up to NE - 3 replayed inputs:
  // all a block of TT tokens can need, before its committed count is known), its length, the replayed tokens' b / a
  constexpr int NE = DIR ? 3 : (TT ? TT : GT_MAXT) + 3;
  // 【注】卷积权重以 bf16 对的形式留在寄存器（4 个 tap = 8 字节 = uint2），用到时再拆。
  uint2 wqp = make_uint2(0, 0), wvp = make_uint2(0, 0);  // (bf16 pairs: unpacked where used)
  // 【注】eq[e] / ev[e]：本线程 q/k 通道、v 通道的第 e 个 record 条目。
  float eq[NE], ev[NE];
#pragma unroll
  for (int e = 0; e < NE; e++) eq[e] = ev[e] = 0.f;
  // 【注】c：要重放的 token 数（上一块被接受的数目），默认 0。
  int c = 0;
  // 【注】rb / ra：线程 pt（pt<c）预取的被重放 token pt 的 b、a。
  float rb = 0.f, ra = 0.f;  // (threads pt < c: token pt's b, a)
  if (it.has_work) {
    // 【注】__ldg：经只读缓存加载卷积权重（整个 launch 不变）。
    wqp = __ldg(reinterpret_cast<const uint2*>(g.conv_w) + ch);
    if (has_v) wvp = __ldg(reinterpret_cast<const uint2*>(g.conv_w) + chv);
    if (!is_first) {  // (the committed count: constant during the launch, the same for every layer: L1)
#pragma unroll
      for (int e = 0; e < NE; e++) {
        // 【注】direct 或已重放：只读窗口（0..2）；否则还读被重放的输入（3..）。__ldcg 只缓存在 L2、不进 L1，因为 record 是其他 SM 上一步写的。
        if (e < 3 || (!is_direct && !is_replayed)) {  // (direct, replayed: the window only)
          eq[e] = __bfloat162float(__ldcg(sin + (size_t)e * GT_CONV + ch));
          if (has_v) ev[e] = __bfloat162float(__ldcg(sin + (size_t)e * GT_CONV + chv));
        }
      }
      if constexpr (!DIR && !REP) {  // (REP: nothing to replay, c = 0)
        // (the count from the host, or from the device clamped to the record's length: two more dependent loads)
        // 【注】c 的原始值：host 给出（c_host−1）或从设备指针读。
        const int craw = sp.c_host ? sp.c_host - 1 : __ldg(sp.cp);
        // 【注】上一块的 token 数（record 头部的 T），用来截断 c；host 已知时不必截断（取上限 8）。
        const int tprev = is_replayed ? 0
                          : sp.c_host ? GT_MAXT
                                      : __ldcg(reinterpret_cast<const int32_t*>(rin + GTR_HDR) + GTR_T);
        // 【注】线程 pt（pt < NE−3）预取被重放 token pt 在本 value 头的 b、a。
        if (pt < NE - 3 && !is_replayed) {
          const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(rin + GTR_AB) + pt * 2 * GT_HV;
          rb = gt_bf(ab, it.hv), ra = gt_bf(ab, GT_HV + it.hv);
        }
        // 【注】c 截断到 [0, tprev]。
        c = min(max(craw, 0), tprev);
      }
    }
    // 【注】GT_GNORM 输出阶段要用的参数提前放进 smem（输出阶段处在权重流之下，那时再读一次 L2 代价高）：每行的 norm 权重、描述符的几个字段。
    if (MODE == 0 && (REP || (g.flags & GT_GNORM))) {  // the output phase's operands (in the record's round trip)
      if (pt < it.R) ms->go_wn[pt] = ld_bf16(reinterpret_cast<const void*>(g.nw), it.v0 + pt);
      if (pt == GT_NT - 1) {
        ms->go_act = g.act, ms->go_zw = g.zw, ms->go_ssx = g.ssx;
        ms->go_eps = g.eps, ms->go_inv_s = g.inv_s, ms->go_act_stride = g.act_stride, ms->go_zrs = g.zrs;
      }
    }
  }
  // Gates: the replayed tokens' (the record's b / a), this block's (GT_BA_SMEM: the dot products' sums; GT_BA_DOT:
  // computed here)
  // 【注】A_log、dt_bias：本 value 头的门控参数。
  const float alog = it.has_work ? reinterpret_cast<const float*>(g.a_log)[it.hv] : 0.f;
  const float dtb = it.has_work ? ld_bf16(reinterpret_cast<const void*>(g.dt_bias), it.hv) : 0.f;
  const bool beta_bf16 = g.flags & GT_BETA_BF16;
  // 【注】GT_BA_DOT（只在 TT<=1 的实例里编译）：每个线程用 uint4 一次读 8 个 bf16，在 5120 维上同时做 b、a 两个点积；
  // 【注】warp 内归约后，8 个 warp 的结果按固定顺序相加（结果可复现）。
  // T = 1: fp32 FMAs over the bf16 normed input, warp tree, warps in order
  if (MODE == 0 && TT <= 1 && g.ba_mode == GT_BA_DOT) {
    float sb = 0.f, sa = 0.f;
    if (it.has_work) {
      const uint4* xn = reinterpret_cast<const uint4*>(stg + GT_XN_OFF);
      const uint4* wb = reinterpret_cast<const uint4*>(g.ba) + (size_t)it.hv * (GT_DMODEL / 8);
      const uint4* wa = reinterpret_cast<const uint4*>(g.ba) + (size_t)(GT_HV + it.hv) * (GT_DMODEL / 8);
      // 【注】每线程处理的 uint4 个数 = ceil(640/256) = 3。
      constexpr int NIT = (GT_DMODEL / 8 + GT_NT - 1) / GT_NT;
      uint4 wbv[NIT], wav[NIT];  // (defined on every path)
      // 【注】先把权重全部发出加载（提高并行度），再计算。
#pragma unroll
      for (int j = 0; j < NIT; j++) {
        const int i = pt + j * GT_NT;
        wbv[j] = wav[j] = make_uint4(0, 0, 0, 0);
        if (i < GT_DMODEL / 8) {
          wbv[j] = __ldg(wb + i);
          wav[j] = __ldg(wa + i);
        }
      }
#pragma unroll
      for (int j = 0; j < NIT; j++) {
        const int i = pt + j * GT_NT;
        if (i < GT_DMODEL / 8) {
          const uint4 x = xn[i];
          const uint32_t xu[4] = {x.x, x.y, x.z, x.w}, bu[4] = {wbv[j].x, wbv[j].y, wbv[j].z, wbv[j].w},
                         au[4] = {wav[j].x, wav[j].y, wav[j].z, wav[j].w};
          // 【注】bf16lo / bf16hi：取一个 32 位字里低 / 高 16 位的 bf16 转成 float。
#pragma unroll
          for (int k = 0; k < 4; k++) {
            sb = fmaf(bf16lo(bu[k]), bf16lo(xu[k]), sb);
            sa = fmaf(bf16lo(au[k]), bf16lo(xu[k]), sa);
            sb = fmaf(bf16hi(bu[k]), bf16hi(xu[k]), sb);
            sa = fmaf(bf16hi(au[k]), bf16hi(xu[k]), sa);
          }
        }
      }
    }
    // 【注】warp_sum：xor 蝶形归约，所有 lane 都得到整 warp 的和。
    sb = warp_sum(sb);
    sa = warp_sum(sa);
    if (lane == 0) {
      ms->red[0][wp] = sb;
      ms->red[1][wp] = sa;
    }
    // 【注】具名 barrier（bar.sync id, n）：只同步参与该 id 的 n 个线程（这里是 256 个 prologue 线程），不影响 CTA 里其他角色的 warp。
    named_sync(bar, GT_NT);
    // 【注】线程 32 把 8 个 warp 的部分和按顺序相加并舍入成 bf16（in_proj_ba 的输出是 bf16）。
    if (pt == GT_GATE_PT0) {  // (the gates below: one thread per token)
      float tb = 0.f, ta = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        tb += ms->red[0][w];
        ta += ms->red[1][w];
      }
      ms->bb[0] = bf16_round(tb);
      ms->aa[0] = bf16_round(ta);
    }
  } else if (MODE == 0 && (REP || g.ba_mode == GT_BA_SMEM) && pt >= GT_GATE_PT0 && pt < GT_GATE_PT0 + T) {
    // 【注】GT_BA_SMEM：in_proj_qkv 的 prologue 已把 fp32 和放在 smem GT_BA_OFF；舍入成 bf16 即 in_proj_ba 的输出。
    const float* sums = reinterpret_cast<const float*>(stg + GT_BA_OFF);
    ms->bb[pt - GT_GATE_PT0] = bf16_round(sums[pt - GT_GATE_PT0]);  // in_proj_ba's bf16 output
    ms->aa[pt - GT_GATE_PT0] = bf16_round(sums[GT_MAXT + pt - GT_GATE_PT0]);
  }
  // 【注】每个线程至多算一个门：线程 pt<c 算被重放 token pt 的（b/a 来自 record），线程 32+t 算本块 token t 的；
  // 【注】GT_BA_OP 模式下本块的 b/a 要等依赖，放到后面再算。
  {  // a gate per thread: the replayed tokens' (threads 0..c-1), this block's (GT_GATE_PT0 + t; GT_BA_OP: below)
    const bool is_replay_gate = pt < c,
               is_block_gate = MODE == 0 && (REP || g.ba_mode != GT_BA_OP) && pt >= GT_GATE_PT0 && pt < GT_GATE_PT0 + T;
    if (is_replay_gate || is_block_gate) {
      float b = rb, a = ra;
      // 【注】上一块比本实例的 TT 长时，这部分 b/a 没预取到，这里补读。
      if (is_replay_gate && pt >= NE - 3) {  // (a previous block longer than this instance's TT: not prefetched)
        const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(rin + GTR_AB) + pt * 2 * GT_HV;
        b = gt_bf(ab, it.hv), a = gt_bf(ab, GT_HV + it.hv);
      }
      if (!is_replay_gate) b = ms->bb[pt - GT_GATE_PT0], a = ms->aa[pt - GT_GATE_PT0];
      float gg, be;
      gt_gate(b, a, alog, dtb, beta_bf16, gg, be);
      // 【注】结果写到 gp / bp（被重放 token）或 g / beta（本块 token）。
      (is_replay_gate ? ms->gp : ms->g)[is_replay_gate ? pt : pt - GT_GATE_PT0] = gg;
      (is_replay_gate ? ms->bp : ms->beta)[is_replay_gate ? pt : pt - GT_GATE_PT0] = be;
    }
  }
  // this block's position (the record's header, the boundary candidate; a first step's slot below): loaded now, into
  // the parameters after the inputs (no barrier before them waits on its dependent loads)
  // 【注】线程 0 读本块起始位置 P（依赖于指针的读，先发出；写进 prm 推迟到读完输入之后，不让任何 barrier 等它）。
  const int P = pt == 0 ? __ldg(sp.pp) : 0;
  // 【注】store_params：线程 0 在读完输入之后把 P、边界 j、H 的布局标志写进 prm（推迟写，避免 barrier 等 P 的依赖读）。
  auto store_params = [&]() {
    if (pt == 0) {
      // 【注】j = 本块内到下一个 vLLM 块边界的 token 数；若 j<=T，本块在第 j 个 token 后跨过边界，是"边界候选"（GP_BND = j）。
      const int j = sp.B - P % sp.B;  // (this block's tokens up to the next block boundary)
      ms->prm[GP_POS] = P;
      ms->prm[GP_BND] = it.has_work && j <= T ? j : 0;
      // 【注】TT=1 实例的 H 用自然布局，且输出后 H 存的是块末状态。
      ms->prm[GP_HNAT] = TT == 1;
      ms->prm[GP_HPOST] = TT == 1;
    }
  };

  // the window and the replay's conv: the replayed tokens' raw keys (RP) and values (RPV), the keys' per-warp sums of
  // squares; each channel's window shifted through the c replayed inputs (this block's window)
  // 【注】w0..w2 / u0..u2：q/k 通道、v 通道的卷积窗口（最近 3 个输入），默认取 record 条目 0..2。
  float w0 = eq[0], w1 = eq[1], w2 = eq[2], u0 = ev[0], u1 = ev[1], u2 = ev[2];
  // 【注】first 步：起始状态和窗口都来自 vLLM 的缓存。槽号 = block_table[(P−1)/B]，即包含位置 P−1（最后一个已算 token）的块的槽。
  // 【注】线程 0 读到槽号后才能发 state copy，并通过 barrier 把槽号交给其他线程。
  if (is_first && it.has_work) {  // (CTA-uniform) the window from vLLM's conv slot of the block of position P - 1
    if (pt == 0) {
      ms->prm[GP_SLOT] = __ldcg(sp.bt + (P - 1) / sp.B);
      state_copy(reinterpret_cast<const float*>(g.ssm_state) + (size_t)ms->prm[GP_SLOT] * g.ssm_slot_stride);
    }
    named_sync(bar, GT_NT);
    // 【注】窗口 = 该 conv_state 槽中第 conv_off .. conv_off+2 项。
    const __nv_bfloat16* cs = reinterpret_cast<const __nv_bfloat16*>(g.conv_state) +
                              (size_t)ms->prm[GP_SLOT] * g.conv_slot_stride + (size_t)sp.conv_off * GT_CONV;
    w0 = gt_bf(cs, ch), w1 = gt_bf(cs, GT_CONV + ch), w2 = gt_bf(cs, 2 * GT_CONV + ch);
    if (has_v) u0 = gt_bf(cs, chv), u1 = gt_bf(cs, GT_CONV + chv), u2 = gt_bf(cs, 2 * GT_CONV + chv);
  } else if (is_first && pt == 0) {
    // 【注】无工作的 item 在 first 步也要 arrive 一次，保持相位。
    state_copy(nullptr);  // (no item: keeps the barrier's phase sequence)
  }
  // 【注】重放的卷积：把窗口依次推过被重放的 c 个输入，得到它们卷积后的原始 k（存 RP）、v（存 RPV），窗口也随之推进到本块开始处。
  // 【注】q 不需要重放（重放只更新状态，不产生输出），但 q 通道的窗口同样要推进。
  if (it.has_work && c > 0) {  // (CTA-uniform)
    const float wq[4] = {bf16lo(wqp.x), bf16hi(wqp.x), bf16lo(wqp.y), bf16hi(wqp.y)};
    const float wv[4] = {bf16lo(wvp.x), bf16hi(wvp.x), bf16lo(wvp.y), bf16hi(wvp.y)};
    float sq[GT_MAXT];
#pragma unroll
    for (int s = 0; s < GT_MAXT; s++) {
      sq[s] = 0.f;
      if (s < c) {
        // 【注】该输入已预取在寄存器 eq 中就直接用，否则（超出 NE 或 direct）从 record 读；'? 3+s : 0' 只是让编译期展开时下标不越界。
        const float x =
            3 + s < NE && !is_direct ? eq[3 + s < NE ? 3 + s : 0] : gt_bf(sin, (size_t)(3 + s) * GT_CONV + ch);
        // 【注】只有 k 通道（warp 4-7）存重放的卷积输出并累加平方和。
        if (!is_q) {  // (keys: warps 4-7)
          const float y = gt_conv(w0, w1, w2, x, wq);
          RP[gt_v(s, pt - GT_Q_THREADS)] = __bfloat16_as_ushort(__float2bfloat16(y));
          sq[s] = y * y;
        }
        // 【注】窗口左移一格。
        w0 = w1, w1 = w2, w2 = x;
      }
    }
    // 【注】被重放 key 的平方和按 warp 存到 red_p[0..3]（来自 warp 4-7）。
    if (!is_q) gt_warp_sums(sq, c, ms->red_p[wp - 4], lane);
    // 【注】v 通道同理：卷积结果存 RPV[s][行]。
    if (has_v) {
#pragma unroll
      for (int s = 0; s < GT_MAXT; s++) {
        if (s < c) {
          const float x =
              3 + s < NE && !is_direct ? ev[3 + s < NE ? 3 + s : 0] : gt_bf(sin, (size_t)(3 + s) * GT_CONV + chv);
          RPV[s * GT_MAXR + pt] = __bfloat16_as_ushort(__float2bfloat16(gt_conv(u0, u1, u2, x, wv)));
          u0 = u1, u1 = u2, u2 = x;
        }
      }
    }
  }
  // 【注】只做重放的指令（MODE 1）：把推进后的窗口（= 本块开始时的窗口）写进本步 record 副本的 0..2 项，供随后的核心读。
  // 【注】q/k 通道由共享同一 key 头的 9 个 item 中的一个（hv%3==0 且 rb==0）写，v 由拥有该行的 item 写。
  if (MODE == 1 && it.has_work) {  // this block's window (the replay's shifted one) into its record copy, entries 0..2
    __nv_bfloat16* so =
        reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(g.rec) + (size_t)parity * GTR_BYTES + GTR_SEQ);
    if (it.hv % 3 == 0 && it.rb == 0) so[ch] = __float2bfloat16(w0), so[GT_CONV + ch] = __float2bfloat16(w1), so[2 * GT_CONV + ch] = __float2bfloat16(w2);
    if (has_v)
      so[chv] = __float2bfloat16(u0), so[GT_CONV + chv] = __float2bfloat16(u1),
          so[2 * GT_CONV + chv] = __float2bfloat16(u2);
  }
  // 【注】state_rows：等状态行到达 smem，再做重放的状态更新（拆分模式的 REP 实例只等待，不重放）。
  // the state rows in (their wait; the replay, or the pass into the swizzled layout): before the inputs, or for the
  // split mode's core (REP) after this block's conv, which needs only the inputs and the window: its inputs' poll
  // then starts at the core's start, not behind the state's copy and pass
  auto state_rows = [&]() {
    // 【注】等 bulk copy 完成（mbarrier 当前相位完成），然后翻转本地记录的相位位。
    gt_mbar_wait(stg_full, stg_phase);  // the state rows
    stg_phase ^= 1;
    // 【注】barrier：保证所有线程都能看到 H 以及之前写进 smem 的 RP/RPV/red_p/gp/bp。
    if constexpr (!REP) named_sync(bar, GT_NT);  // (REP: each row's pass by its own warp, after its own wait)

    // ---- the replay: the previous block's c committed tokens into the state rows, token by token per row as vLLM's
    // recurrence (h *= exp(g); h += b (v - h.k) k, k normed), 4 threads per row; the result into the running state
    // (its one write; direct: after the block, gdn_t_finish) and into H (swizzled for the MMAs; TT = 1: natural)
    if (!REP) {  // (CTA-uniform; REP: H lands from run swizzled: no pass; TT = 1: run swizzled, H not: a pass always)
      // 【注】每行 4 个线程：row = pt>>2，qd = pt&3。线程持有该行 32 个 float（8 个 float4，列块 qd、qd+4、…、qd+28），
      // 【注】同一行的 4 个线程交错持有整行。
      const int row = pt >> 2, qd = pt & 3;
      const bool has_row = row < it.R;
      float4 h[8];
      // 【注】只有 warp 0-5（48 行）参与；R 以外的行用 0 占位，确保 shuffle 时整个 warp 都在场。
      if (wp < GT_ROW_WARPS) {  // (warp-uniform: the rows' shuffles take every lane of warps 0-5; rows >= R on zeros)
        float4* hr = reinterpret_cast<float4*>(H) + row * (GT_K / 4);
        // 【注】从 H 读：first 步 H 来自 vLLM 槽（自然布局），否则来自 run（swizzle 布局）。
  #pragma unroll
        for (int m = 0; m < 8; m++)
          h[m] = has_row ? hr[is_first ? qd + 4 * m : (qd + 4 * m) ^ (row & 7)] : make_float4(0.f, 0.f, 0.f, 0.f);
        // 【注】逐个重放 token s（相互串行依赖，不展开）：r 是该 key 的 L2 归一化因子，d = exp(g_s) 是衰减。
  #pragma unroll 1
        for (int s = 0; s < c; s++) {
          const float r =
              rsqrtf(((ms->red_p[0][s] + ms->red_p[1][s]) + (ms->red_p[2][s] + ms->red_p[3][s])) + GT_L2_EPS);
          const float d = exp_tri(ms->gp[s]);
          const uint16_t* ks = RP + s * GT_K;
          // 【注】sw：V 布局里槽 s 的 swizzle 量（槽号低 3 位 × 8 个元素）。
          const int sw = (s & 7) << 3;  // (V's swizzle of slot s)
          float a0 = 0.f, a1 = 0.f;
  #pragma unroll
          for (int m = 0; m < 8; m++) {  // h *= decay; the dot with the raw key (times r: the normed key's)
            // 【注】读 4 个 bf16 key 元素（8 字节）；下标按 swizzle 换算。
            const uint2 kb = *reinterpret_cast<const uint2*>(ks + ((4 * (qd + 4 * m)) ^ sw));
            h[m].x *= d, h[m].y *= d, h[m].z *= d, h[m].w *= d;
            float& acc = (m & 1) ? a1 : a0;
            acc = fmaf(h[m].x, bf16lo(kb.x), acc);
            acc = fmaf(h[m].y, bf16hi(kb.x), acc);
            acc = fmaf(h[m].z, bf16lo(kb.y), acc);
            acc = fmaf(h[m].w, bf16hi(kb.y), acc);
          }
          // 【注】同一行 4 个线程的部分点积用 xor 1、xor 2 加起来，得到整行的 h·k（原始 key）。
          float hk = a0 + a1;
          hk += __shfl_xor_sync(0xffffffffu, hk, 1);
          hk += __shfl_xor_sync(0xffffffffu, hk, 2);
          // the correction times r: the update's factor of the raw key
          // 【注】e = beta·(v − h·k̂)·r，其中 h·k̂ = hk·r。末尾再乘 r 是因为下面用原始 key 更新：h += e·k = beta·(v − h·k̂)·k̂，
          // 【注】正好是开头所列的 delta rule。
          const float e = ms->bp[s] * ((has_row ? gt_bfu(RPV[s * GT_MAXR + row]) : 0.f) - hk * r) * r;
  #pragma unroll
          for (int m = 0; m < 8; m++) {  // (the key re-read: not held in registers across the dot's reduction)
            const uint2 kb = gt_lds2(ks + ((4 * (qd + 4 * m)) ^ sw));
            h[m].x = fmaf(e, bf16lo(kb.x), h[m].x);
            h[m].y = fmaf(e, bf16hi(kb.x), h[m].y);
            h[m].z = fmaf(e, bf16lo(kb.y), h[m].z);
            h[m].w = fmaf(e, bf16hi(kb.y), h[m].w);
          }
        }
        // 【注】把重放后的状态（= 本块起始状态）写回 run（swizzle 布局）。direct 步不在这里写（finish 里写块末状态）；
        // 【注】c==0 且非 first 时 run 本来就是对的，不用写。
        // the running state (the start of this block)
        if (has_row && it.has_work && !is_direct && (c > 0 || is_first)) {
          float4* run = reinterpret_cast<float4*>(g.run) + (((size_t)it.hv * GT_V + it.v0 + row) * GT_K) / 4;
  #pragma unroll
          for (int m = 0; m < 8; m++) run[(qd + 4 * m) ^ (row & 7)] = h[m];
        }
        // 【注】__syncwarp：等同一行 4 个线程都读完 H 的这一行再写回（swizzle 在行内置换位置，先写会覆盖别的线程还没读的数据）。
        __syncwarp();  // (the row's 4 threads, one warp, have read it: the swizzle permutes within the row)
        // 【注】把状态放进 H 供 MMA 使用：swizzle 布局；TT=1 实例用自然布局。MODE 1 不需要 H。
        if (MODE == 0 && has_row) {
  #pragma unroll
          for (int m = 0; m < 8; m++) hr[TT == 1 ? qd + 4 * m : (qd + 4 * m) ^ (row & 7)] = h[m];
        }
      }
    }
  };
  // 【注】非拆分的核心现在就做重放；MODE 1 到此结束，barrier 保证 staging buffer 已无人读，本 SM 的下一条指令可以使用它。
  if constexpr (!REP) state_rows();
  if constexpr (MODE == 1) {  // the replay alone: done (every write issued; the staging buffer free for the SM)
    named_sync(bar, GT_NT);
    return;
  }

  // ---- this block's inputs
  // (REP: the layers after the first, whose modes gdn_t_core_any checked: GT_IN_LL words, GT_BA_SMEM sums, GT_GNORM
  // with in_proj_z's words, token-major words; the first layer's paths are not compiled into its code)
  // 【注】第 0 层：线程 0 等上游（in_proj_qkv / in_proj_ba）的计数器，barrier 后全体可读其输出。
  if (!REP && dep.ctr) {  // GT_IN_ACC / GT_BA_OP: the dependency's counter; then the next instruction's gate copy
    if (pt == 0) gt_wait_counter(dep.ctr, dep.target);
    named_sync(bar, GT_NT);
    constexpr uint32_t RNG_ON_SHIFT = 31;   // gate_rng's fields: the copy's flag
    constexpr uint32_t RNG_N1_SHIFT = 8;    // n1
    constexpr uint32_t RNG_NCK_SHIFT = 16;  // nck
    constexpr uint32_t RNG_FIELD = 0xff;    // a field's bits (kc0: the lowest)
    // 【注】线程 255 顺带为下一条指令发起 gate z 的 bulk copy：gate_rng 编码 {起始 chunk kc0, 第一段 n1 个 chunk, 共 nck 个 chunk, 开关位}，
    // 【注】每个 chunk 128 个 fp32；超出 ring 末尾的部分作为第二段从 0 开始拷。完成信号挂在 stg2_full 上（下一条指令等它）。
    if (pt == GT_NT - 1 && (dep.gate_rng >> RNG_ON_SHIFT)) {
      const uint32_t kc0 = dep.gate_rng & RNG_FIELD, n1 = (dep.gate_rng >> RNG_N1_SHIFT) & RNG_FIELD,
                     nck = (dep.gate_rng >> RNG_NCK_SHIFT) & RNG_FIELD;
      const uint8_t* z = reinterpret_cast<const uint8_t*>(g.gate_src + (epoch & 1) * g.gate_stride);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_expect_tx(dep.stg2_full, nck * 128 * 4);
      bulk_g2s(stg + GT_GZ_OFF, z + kc0 * 128 * 4, n1 * 128 * 4, dep.stg2_full);
      if (nck > n1) bulk_g2s(stg + GT_GZ_OFF + n1 * 128 * 4, z, (nck - n1) * 128 * 4, dep.stg2_full);
    }
  }
  // 【注】GT_BA_OP：依赖已满足，读 in_proj_ba 的 bf16 输出（token 行距 GT_BA_RS），直接算本块的门。
  if (!REP && g.ba_mode == GT_BA_OP && pt >= GT_GATE_PT0 && pt < GT_GATE_PT0 + T) {
    const int t = pt - GT_GATE_PT0;
    const unsigned short* o = reinterpret_cast<const unsigned short*>(g.ba + (epoch & 1) * g.ba_stride) + t * GT_BA_RS;
    // 【注】无符号 16 位左移 16 即 bf16 → float。
    ms->bb[t] = __uint_as_float((uint32_t)__ldcg(o + it.hv) << 16);
    ms->aa[t] = __uint_as_float((uint32_t)__ldcg(o + GT_HV + it.hv) << 16);
    gt_gate(ms->bb[t], ms->aa[t], alog, dtb, beta_bf16, ms->g[t], ms->beta[t]);
  }
  // the inputs of the q / k and the v channel: in_proj_qkv's tagged words, polled with every word in flight, or its
  // accumulator
  // 【注】xq / xv：本线程 q/k 通道、v 通道在本块 T 个 token 上的输入值。
  float xq[GT_MAXT], xv[GT_MAXT];
#pragma unroll
  for (int t = 0; t < GT_MAXT; t++) xq[t] = xv[t] = 0.f;
  if (it.has_work) {
    if (REP || g.in_mode == GT_IN_LL) {  // {fp32 part, (epoch + 1) << 1 | part 0 of two}: value = 0 + p0 (+ p1)
      const uint64_t* q0 = reinterpret_cast<const uint64_t*>(g.qw) + (size_t)ch * g.qw_ch;
      const uint64_t* v0 = reinterpret_cast<const uint64_t*>(g.qw) + (size_t)chv * g.qw_ch;
      // 【注】期望的标签：(epoch+1)<<1（最低位是"有两个部分"的标志，比较前去掉）。
      const uint32_t tok = (epoch + 1) << 1;
      // (the descriptor's fields in registers: read inside the loop they are reloaded after every polled load)
      const uint32_t qpart = g.qw_part, qwt = g.qw_t;
      const float qalpha = g.q_alpha;
      // 【注】check：检查一组字的标签是否都属于本次 launch，同时算出值 x = bf16(q_alpha·(0 + p0 [+ p1]))。
      auto check = [&](const uint64_t (&a)[GT_MAXT], const uint64_t (&b)[GT_MAXT], float (&x)[GT_MAXT],
                       bool& all_current) {
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++) {
          if (t < T) {
            const uint32_t ta = (uint32_t)(a[t] >> 32);
            const bool has_two_parts = ta & 1;
            // (bitwise: short-circuit operators branch, one reconvergence per word)
            all_current &= ((ta & ~1u) == tok) & (!has_two_parts | ((uint32_t)(b[t] >> 32) == tok));
            float v = 0.f + __uint_as_float((uint32_t)a[t]);
            if (has_two_parts) v += __uint_as_float((uint32_t)b[t]);
            x[t] = bf16_round(qalpha * v);
          }
        }
      };
      // 【注】load：一次发出所有字的加载（不等结果）。三种方式：T=1；token 连续时用 16 字节读一对 token；否则按步长 qwt 逐个读。
      auto load = [&](const uint64_t* p, uint64_t (&a)[GT_MAXT], uint64_t (&b)[GT_MAXT]) {
        // 【注】T=1：每个通道、每个部分只有一个字。
        if (T == 1) {  // (one word per channel and part)
          a[0] = ld_relaxed_b64(p), b[0] = ld_relaxed_b64(p + qpart);
        } else if (!REP && qwt <= 1) {  // (the tokens contiguous: 16-byte loads of token pairs)
#pragma unroll
          // 【注】token 连续：gt_ld2 一次 16 字节读 token t、t+1 的两个字（part 0 与 part 1 各一次）。
          for (int t = 0; t < GT_MAXT; t += 2) {
            if (t < T) {
              gt_ld2(p + t, a[t], a[t + 1]);
              gt_ld2(p + qpart + t, b[t], b[t + 1]);
            }
          }
        } else {
#pragma unroll
          for (int t = 0; t < GT_MAXT; t++) {
            if (t < T) {
              // 【注】token-major：同一通道相邻 token 相隔 qwt 个字，逐个读。
              a[t] = ld_relaxed_b64(p + (size_t)t * qwt);
              b[t] = ld_relaxed_b64(p + qpart + (size_t)t * qwt);
            }
          }
        }
      };
      // 【注】轮询：反复重新加载所有字，直到全部标签有效。
      for (;;) {
        // (every word defined on every path, also past T and without a v channel: a register written only under a
        // condition stays live around the caller's whole instruction loop)
        uint64_t aq[GT_MAXT], bq[GT_MAXT], av[GT_MAXT], bv[GT_MAXT];
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++) aq[t] = bq[t] = av[t] = bv[t] = 0;
        load(q0, aq, bq);
        if (has_v) load(v0, av, bv);
        bool all_current = true;
        check(aq, bq, xq, all_current);
        if (has_v) check(av, bv, xv, all_current);
        if (all_current) break;
      }
    } else if constexpr (!REP) {  // the accumulator (the dependency met above)
      // 【注】GT_IN_ACC：依赖已满足，直接读 fp32 累加器（epoch 奇偶副本）。
      const float* acc = reinterpret_cast<const float*>(g.qw + (epoch & 1) * g.qw_part);
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        if (t < T) {
          const size_t to = (size_t)t * (g.qw_t ? g.qw_t : 1);
          xq[t] = bf16_round(g.q_alpha * __ldcg(acc + (size_t)ch * g.qw_ch + to));
          if (has_v) xv[t] = bf16_round(g.q_alpha * __ldcg(acc + (size_t)chv * g.qw_ch + to));
        }
      }
    }
  }
  // the conv over [window, inputs]: raw q / k (V: keys at slots t, queries at 8 + t) and v (VV) of the T tokens, the
  // q / k sums of squares per warp; this block's record: [window, inputs] of the q / k channels by one of the 9 items
  // of the key head, of v by its owner (copy parity: no reader in this step); direct: the window after the token only
  {
    // 【注】so：本步 record 副本（parity）的卷积序列区；本步没有读者读它（读的是另一个副本），可以放心写。
    __nv_bfloat16* so =
        reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(g.rec) + (size_t)parity * GTR_BYTES + GTR_SEQ);
    // 【注】wq_rec / wv_rec：本线程是否负责把 q/k 通道 / v 通道写进 record（避免 9 个 item 重复写同一个 q/k 通道）。
    const bool wq_rec = it.has_work && it.hv % 3 == 0 && it.rb == 0, wv_rec = it.has_work && has_v;
    // 【注】direct：token 已提交，record 只存 token 之后的窗口（位置 P−2..P 的输入），下一步无需重放。
    if (is_direct) {  // (T = 1: the window after the token, entries 0..2: inputs P - 2 .. P)
      if (wq_rec) so[ch] = __float2bfloat16(w1), so[GT_CONV + ch] = __float2bfloat16(w2), so[2 * GT_CONV + ch] = __float2bfloat16(xq[0]);
      if (wv_rec) so[chv] = __float2bfloat16(u1), so[GT_CONV + chv] = __float2bfloat16(u2), so[2 * GT_CONV + chv] = __float2bfloat16(xv[0]);
    } else if (!is_replayed) {  // (replayed: written by the replay instruction)
      // 【注】普通步：写块开始时的窗口（条目 0..2），本块输入在下面的循环里写到条目 3+t。
      if (wq_rec) so[ch] = __float2bfloat16(w0), so[GT_CONV + ch] = __float2bfloat16(w1), so[2 * GT_CONV + ch] = __float2bfloat16(w2);
      if (wv_rec) so[chv] = __float2bfloat16(u0), so[GT_CONV + chv] = __float2bfloat16(u1), so[2 * GT_CONV + chv] = __float2bfloat16(u2);
    }
    const float wq[4] = {bf16lo(wqp.x), bf16hi(wqp.x), bf16lo(wqp.y), bf16hi(wqp.y)};  // (held as bf16 pairs)
    const float wv[4] = {bf16lo(wvp.x), bf16hi(wvp.x), bf16lo(wvp.y), bf16hi(wvp.y)};
    float sq[GT_MAXT];
    // 【注】slot0：q 放到 V 的槽 8+t，k 放到槽 t。
    const int slot0 = is_q ? GT_MAXT : 0;
    // 【注】每个 token：卷积得原始 q 或 k（未归一化），以 bf16 存进 V，累加平方和，推进窗口，写 record。
#pragma unroll
    for (int t = 0; t < GT_MAXT; t++) {
      sq[t] = 0.f;
      if (t < T) {
        const float y = gt_conv(w0, w1, w2, xq[t], wq);
        V[gt_v(slot0 + t, pt & (GT_Q_THREADS - 1))] = __bfloat16_as_ushort(__float2bfloat16(y));
        sq[t] = y * y;
        w0 = w1, w1 = w2, w2 = xq[t];
        if (wq_rec && !is_direct) so[(size_t)(3 + t) * GT_CONV + ch] = __float2bfloat16(xq[t]);
      }
    }
    // 【注】q 的部分平方和存 red_q[warp 0..3]，k 的存 red_k[warp 4..7 → 0..3]。
    gt_warp_sums(sq, T, (is_q ? ms->red_q : ms->red_k)[wp & 3], lane);
    // 【注】v 通道：卷积结果存 VV[t][行]。
    if (has_v) {
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        if (t < T) {
          // (no select on it.has_work: a branch around each token's conv kept the tokens apart; an item without work
          // has zero weights and inputs, whose conv is 0)
          VV[t * GT_MAXR + pt] = __bfloat16_as_ushort(__float2bfloat16(gt_conv(u0, u1, u2, xv[t], wv)));
          u0 = u1, u1 = u2, u2 = xv[t];
          if (wv_rec && !is_direct) so[(size_t)(3 + t) * GT_CONV + chv] = __float2bfloat16(xv[t]);
        }
      }
    }
  }
  // 【注】线程 0 写 prm（P、边界）；REP 实例此时才等状态行；最后的 barrier 之后 V、VV、平方和、prm、H 全部就绪。
  store_params();
  if constexpr (REP) state_rows();
  named_sync(bar, GT_NT);

  // ---- the outputs
  // 【注】（默认 GT_INSTANCES 不编译 TT=1 实例。注意这个分支不做 GT_GNORM，只写 out / ll。）
  if constexpr (TT == 1) {
    // T = 1: per row (its 4 threads, warps 0-5; H natural) h.k, h.q of the raw vectors and k.q, then u = b (v - exp(g)
    // h.k^) and o = exp(g) h.q^ + u k^.q^ (normed vectors, q^ scaled): vLLM's one-token update h <- exp(g) h + u k^, o
    // = h.q^; the state after the token into H in place (stored by one bulk copy after the release: gdn_t_finish)
    if (it.has_work && wp < GT_ROW_WARPS) {  // (warp-uniform: the rows' shuffles take every lane)
      const int row = pt >> 2, qd = pt & 3;
      const bool has_row = row < it.R;
      float4* hr = reinterpret_cast<float4*>(H) + (has_row ? row : 0) * (GT_K / 4);
      float hk = 0.f, hq = 0.f, kq = 0.f;
      float4 hs[8];
#pragma unroll
      for (int m = 0; m < 8; m++) {
        // 【注】一次遍历同时算 h·k、h·q、k·q（都用原始向量，最后再乘归一化因子）。
        const float4 h4 = hr[qd + 4 * m];
        hs[m] = h4;
        const uint2 kb = *reinterpret_cast<const uint2*>(V + gt_v(0, 4 * (qd + 4 * m)));
        const uint2 qb = *reinterpret_cast<const uint2*>(V + gt_v(GT_MAXT, 4 * (qd + 4 * m)));
        const float k[4] = {bf16lo(kb.x), bf16hi(kb.x), bf16lo(kb.y), bf16hi(kb.y)};
        const float q[4] = {bf16lo(qb.x), bf16hi(qb.x), bf16lo(qb.y), bf16hi(qb.y)};
        const float h[4] = {h4.x, h4.y, h4.z, h4.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          hk = fmaf(h[i], k[i], hk);
          hq = fmaf(h[i], q[i], hq);
          kq = fmaf(k[i], q[i], kq);
        }
      }
      // 【注】同一行 4 个线程的部分和归约。
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        hk += __shfl_xor_sync(0xffffffffu, hk, o);
        hq += __shfl_xor_sync(0xffffffffu, hq, o);
        kq += __shfl_xor_sync(0xffffffffu, kq, o);
      }
      const float rk = rsqrtf(((ms->red_k[0][0] + ms->red_k[1][0]) + (ms->red_k[2][0] + ms->red_k[3][0])) + GT_L2_EPS);
      const float rq =
          rsqrtf(((ms->red_q[0][0] + ms->red_q[1][0]) + (ms->red_q[2][0] + ms->red_q[3][0])) + GT_L2_EPS) * g.scale;
      const float d = exp_tri(ms->g[0]);
      // 【注】u = beta·(v − d·(h·k̂))：这一个 token 的 delta rule 修正量。
      const float u = ms->beta[0] * (gt_bfu(VV[has_row ? row : 0]) - d * (hk * rk));
      // 【注】o = (更新后的 h)·q̂ = d·(h·q̂) + u·(k̂·q̂)。
      const float o = d * (hq * rq) + u * (kq * rk * rq);
      // 【注】取下一行（lane+4）的 o，以便偶数行一次写出两行的带标签字。
      const float o1 = __shfl_down_sync(0xffffffffu, o, 4);  // (row + 1's: the next 4 lanes)
      if (has_row && qd == 0) {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(g.out) + it.hv * GT_V + it.v0 + row;
        *out = __float2bfloat16(o);
        if (dep.dbg_o) dep.dbg_o[it.hv * GT_V + it.v0 + row] = o;
        // 【注】带标签字：低 32 位是两个 bf16（行 r 与 r+1），高 32 位是 epoch+1；消费者（out_proj）轮询标签。
        if (!(row & 1)) {  // rows r (even), r + 1 as one tagged word {bf16 r | bf16 r + 1 << 16, token}
          const __nv_bfloat162 hb = __floats2bfloat162_rn(o, o1);
          st_relaxed_b64(reinterpret_cast<uint64_t*>(g.ll) + (size_t)it.hv * (GT_V / 2) + ((it.v0 + row) >> 1),
                         ((uint64_t)(epoch + 1) << 32) | *reinterpret_cast<const uint32_t*>(&hb));
        }
        // 【注】保存 u（= e_0）到 RS。
        RS[row * GT_RS] = u;
      }
      // 【注】原地把 H 更新成 token 之后的状态（之后 gdn_t_finish 走 hpost 分支整块存出）。
      if (has_row) {  // h <- exp(g) h + u k^ (the key re-read: not held in registers)
        const float uk = u * rk;
#pragma unroll
        for (int m = 0; m < 8; m++) {
          const uint2 kb = gt_lds2(V + gt_v(0, 4 * (qd + 4 * m)));
          float4 h = hs[m];
          h.x = fmaf(uk, bf16lo(kb.x), h.x * d);
          h.y = fmaf(uk, bf16hi(kb.x), h.y * d);
          h.z = fmaf(uk, bf16lo(kb.y), h.z * d);
          h.w = fmaf(uk, bf16hi(kb.y), h.w * d);
          hr[qd + 4 * m] = h;
        }
      }
      if (pt == 0) ms->rk[0] = rk;
    }
    // 【注】fence.proxy.async.shared::cta：保证对 H 的普通写，对之后 bulk copy（async proxy）读 H 可见。
    fence_async_smem();  // (H's generic writes before the async proxy's bulk store after the release)
  } else {
  // 【注】mt = wp>>1 选 16 行的 tile（0..2，共 48 行），nt = wp&1 选 8 个向量（0..7 是 key、8..15 是 query）。
  // 【注】每个 ks 处理 k 维的 8 列：状态 fp32 拆成 hi、lo 两个 tf32 各做一次 MMA，结果累加。
  // Warps 0-5: the rows' dot products with the keys and queries on the tensor cores (warp w: rows
  // 16 (w / 2).., slots 8 (w % 2)..; the state's fp32 as two tf32 parts, the raw vectors exact in tf32) into RS; warps
  // 6-7: the coefficients
  if (wp >= GT_ROW_WARPS) {
    gt_coeffs(T, V, ms, g.scale, pt - GT_COEF_PT0, bar2);
  } else {
    // 【注】r0、r1：本 lane 负责的两行（A 片段的行 gq 与 gq+8）；n：本 lane 负责的向量（B 片段的列 gq）。
    const int gq = lane >> 2, tg = lane & 3, mt = wp >> 1, nt = wp & 1;
    const int r0 = 16 * mt + gq, r1 = r0 + 8, n = 8 * nt + gq;
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < GT_K / 8; ks++) {
      // k slots tg and tg + 4 of step ks: columns c0 = 8 ks + 2 tg and c0 + 1 (any bijection of the columns onto the
      // slots gives the same sums): one 8-byte load per row, one 4-byte load of the vector's bf16 pair
      const int c0 = 8 * ks + 2 * tg;
      // 【注】读两行在列 c0、c0+1 的一对 fp32（swizzle 布局下这两个 float 相邻），以及向量 n 在同两列的 bf16 对。
      const float2 h0 = *reinterpret_cast<const float2*>(H + gt_h(r0, c0));
      const float2 h1 = *reinterpret_cast<const float2*>(H + gt_h(r1, c0));
      const uint32_t bp = *reinterpret_cast<const uint32_t*>(V + gt_v(n, c0));
      const uint32_t b0 = bp << 16, b1 = bp & 0xffff0000u;
      uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
      // 【注】四个 A 元素各拆成 hi / lo：a0..a3 对应 (r0,c0)、(r1,c0)、(r0,c0+1)、(r1,c0+1)。
      gt_split(h0.x, a0, l0), gt_split(h1.x, a1, l1), gt_split(h0.y, a2, l2), gt_split(h1.y, a3, l3);
      float(&d)[4] = ks & 1 ? d1 : d0;
      gt_mma(d, a0, a1, a2, a3, b0, b1);
      gt_mma(d, l0, l1, l2, l3, b0, b1);
    }
    // 【注】D 片段写回 RS：rs0 是行 r0 与向量 8nt+2tg、+1 的点积，rs1 是行 r1 的。两组累加器相加。
    float* rs0 = RS + r0 * GT_RS + 8 * nt + 2 * tg;
    float* rs1 = RS + r1 * GT_RS + 8 * nt + 2 * tg;
    rs0[0] = d0[0] + d1[0], rs0[1] = d0[1] + d1[1];
    rs1[0] = d0[2] + d1[2], rs1[1] = d0[3] + d1[3];
  }
  // 【注】barrier：RS（每行点积）和 M、N、E、rk、rq（warp 6-7 算的系数）都已就绪。
  named_sync(bar, GT_NT);
  // per row (thread r < 48, warps 0-1): u_t = b_t (v_t - exp(G_t) h.k_t); the corrections
  // e_t = u_t - sum_{i<t} M[t][i] e_i by forward substitution (one FMA per token on the dependency chain);
  // o_t = exp(G_t) h.q_t + sum_{i<=t} N[t][i] e_i
  // 【注】warp 0-1 的 64 个线程，每线程一行（R <= 44 < 64）。
  if (it.has_work && pt < GT_PAIR_THREADS) {  // (warp-uniform: the row pairs' shuffles take every lane of warps 0-1)
    const int row = pt;
    const bool has_row = row < it.R;
    const int rowc = has_row ? row : 0;  // (rows past R compute on row 0's values, unstored: no branch per token)
    const float* rs = RS + rowc * GT_RS;
    float e[GT_MAXT];
#pragma unroll
    for (int t = 0; t < GT_MAXT; t++) {
      e[t] = 0.f;
      if (t < T) {
        const float4 m0 = reinterpret_cast<const float4*>(ms->M[t])[0], m1 = reinterpret_cast<const float4*>(ms->M[t])[1];
        const float m[GT_MAXT] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        // 【注】x = beta_t·(v_t − E_t·(h0·k̂_t))；rs[t] 是 h0 与原始 k_t 的点积，乘 rk_t 得 h0·k̂_t。
        float x = ms->beta[t] * (gt_bfu(VV[t * GT_MAXR + rowc]) - ms->E[t] * (rs[t] * ms->rk[t]));
        // 【注】前代：减去前面各 token 修正量的影响 Σ M[t][i]·e_i。
#pragma unroll
        for (int i = 0; i < t; i++) x = fmaf(-m[i], e[i], x);
        e[t] = x;
      }
    }
    float o_[GT_MAXT];
#pragma unroll
    for (int t = 0; t < GT_MAXT; t++) {
      o_[t] = 0.f;
      if (t < T) {
        const float4 n0 = reinterpret_cast<const float4*>(ms->N[t])[0], n1 = reinterpret_cast<const float4*>(ms->N[t])[1];
        const float nn[GT_MAXT] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        // 【注】o_t = E_t·(h0·q̂_t) + Σ_{i<=t} N[t][i]·e_i；rs[8+t] 是 h0 与原始 q_t 的点积。
        float o = ms->E[t] * (rs[GT_MAXT + t] * ms->rq[t]);
#pragma unroll
        for (int i = 0; i <= t; i++) o = fmaf(nn[i], e[i], o);
        o_[t] = o;
      }
    }
    // 【注】gated RMSNorm：y = RMSNorm(o)·w·(z·sigmoid(z))，RMS 在一个头的 128 个值上算。一个头分在 3 个 item（3 个 SM）上，
    // 【注】所以要跨 SM 交换各自的平方和（ssx）。
    if (REP || (g.flags & GT_GNORM)) {
      // out_proj's gated RMSNorm and FP8 operand (GT_GNORM): x = bf16(o), the item's per-token sums of squares (warps
      // 0-1) published and the head's three items' polled (rb 0, 1, 2), z of the rows (in_proj_z's words; layer 0: the
      // qkvz sums); y = bf16((x rstd) w (z sigmoid z)), its e4m3 code of y / s_in into out_proj's B layout (row pairs)
      const uint32_t tok = epoch + 1;
      const int b = it.v0 + row;  // (the row's byte in its head's chunk: 16-byte group b / 16 of each token row)
      // the rows' z, loaded first (in flight during the sums and the partials' exchange)
      // 【注】chz：本行在 z 中的通道下标（value 头 hv 的第 v0+row 维）。
      const int chz = it.hv * GT_V + it.v0 + rowc;
      const uint32_t* zw = reinterpret_cast<const uint32_t*>(ms->go_zw);
      const uint32_t zrs = ms->go_zrs;
      uint32_t zr[GT_MAXT];
      float z_[GT_MAXT];
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) zr[t] = 0, z_[t] = 0.f;
      // 【注】第 1 层起：z 来自 in_proj_z 的带标签字（高 16 位 token 标签、低 16 位 bf16 值），先把读请求发出去。
      if (REP || zw) {
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++)
          if (t < T) zr[t] = ld_relaxed(zw + (size_t)t * zrs + chz);
      } else if constexpr (!REP) {  // (layer 0: the qkvz accumulator's z sums, final after this op's dependency)
        // 【注】第 0 层：z 在 qkvz 累加器中位于 10240 个 qkv 通道之后（依赖已满足，值已是最终值）。
        const float* acc = reinterpret_cast<const float*>(g.qw + (epoch & 1) * g.qw_part) + GT_CONV + chz;
        const float alpha = g.q_alpha;
        const size_t ts = g.qw_t ? g.qw_t : 1;
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++)
          if (t < T) z_[t] = bf16_round(alpha * __ldcg(acc + (size_t)t * ts));
      }
      // x = bf16(o); the item's sums of squares per token over its rows: warp_sum's butterfly, the tokens' shuffles
      // of a level issued together (one shuffle latency per level, not per token and level; the same sums)
      float x_[GT_MAXT], s_[GT_MAXT];
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        // (a set.lt mask, not a select against zero)
        // 【注】x = bf16(o)；行 >= R 或 t >= T 的用掩码清零（lt_mask 生成全 1 / 全 0 的掩码，代替 select）。
        x_[t] = __uint_as_float(__float_as_uint(bf16_round(o_[t])) & lt_mask(row, it.R) & lt_mask(t, T));
        s_[t] = x_[t] * x_[t];
        if (dep.dbg_o && has_row && t < T) dep.dbg_o[(size_t)t * GT_HV * GT_V + it.hv * GT_V + it.v0 + row] = o_[t];
      }
      // 【注】蝶形归约：每一层把所有 token 的 shuffle 一起发出。
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++)
          if (t < T) s_[t] += __shfl_xor_sync(0xffffffffu, s_[t], o);
      }
      // 【注】每个 warp 的 lane 0 存部分和到 gn[warp][t]。
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++)
          if (t < T) ms->gn[wp][t] = s_[t];
      }
      named_sync(bar2, GT_PAIR_THREADS);  // (warps 0-1; the coefficient warps are past their use of this barrier)
      uint64_t* ssx = reinterpret_cast<uint64_t*>(ms->go_ssx) + (size_t)it.hv * 3 * GT_MAXT;
      // 【注】线程 t 发布本 item 对 token t 的平方和：带标签字 {fp32, epoch+1} 写到 ssx[hv][rb][t]。
      if (pt < T)  // this item's part of the head's sum of squares for token pt
        st_relaxed_b64(ssx + it.rb * GT_MAXT + pt, ((uint64_t)tok << 32) | __float_as_uint(ms->gn[0][pt] + ms->gn[1][pt]));
      // every thread: the other two items' parts of every token and its rows' z words, polled in one loop (one round
      // trip after the later of the two, not the exchange's then z's)
      // 【注】r1、r2：另外两个 item 的 rb。
      const int r1 = it.rb == 0 ? 1 : 0, r2 = it.rb == 2 ? 1 : 2;
      const uint32_t tok16 = tok & 0xffffu;
      uint64_t w1[GT_MAXT], w2[GT_MAXT];
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        // 【注】初值带当前标签：t >= T 的项直接视为有效。
        w1[t] = w2[t] = (uint64_t)tok << 32;
        if (t < T) w1[t] = ld_relaxed_b64(ssx + r1 * GT_MAXT + t), w2[t] = ld_relaxed_b64(ssx + r2 * GT_MAXT + t);
      }
      // 【注】轮询另外两个 item 的平方和和本行的 z，直到全部到达。
      for (;;) {
        bool all_current = true;
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++) {
          if (t < T) {
            if ((uint32_t)(w1[t] >> 32) != tok) all_current = false, w1[t] = ld_relaxed_b64(ssx + r1 * GT_MAXT + t);
            if ((uint32_t)(w2[t] >> 32) != tok) all_current = false, w2[t] = ld_relaxed_b64(ssx + r2 * GT_MAXT + t);
            if ((REP || zw) && (zr[t] >> 16) != tok16)
              all_current = false, zr[t] = ld_relaxed(zw + (size_t)t * zrs + chz);
          }
        }
        if (all_current) break;
      }
      constexpr float GNORM_N = 128.0f;  // the head's values: the norm's mean is over them
      constexpr float E4M3_MAX = 448.f;  // the FP8 operand's largest magnitude
      constexpr uint32_t SENTINEL_PAIR = 0xffffu;  // two of the sentinel bytes 0xFF
      const float wn = ms->go_wn[rowc], eps = ms->go_eps, inv_s = ms->go_inv_s;
      // 【注】out_proj 的 B 布局：每个头一个 1024 字节的 chunk；行 b 的字节在 (b/16)·128 + b%16，token t 再加 16·t。
      // 【注】即每 16 个值一组，每组占 8 个 token × 16 字节。act 有两个奇偶副本（epoch & 1）。
      uint8_t* act = reinterpret_cast<uint8_t*>(ms->go_act) + (size_t)it.hv * GT_CHUNK_B;
      const uint32_t act_stride = ms->go_act_stride;
      uint8_t* ac = act + (epoch & 1) * act_stride + (b >> 4) * 128 + (b & 15);
      // the codes of the T tokens computed without a branch (four per word), then stored one byte per row: no row-pair
      // shuffle, whose convergence check per token kept the tokens' chains apart
      // 【注】cw：把 T 个 token 的 FP8 码打包进 32 位字（每字 4 个），先无分支算完再逐字节存。
      uint32_t cw[GT_MAXT / 4];
#pragma unroll
      for (int k = 0; k < GT_MAXT / 4; k++) cw[k] = 0u;
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        if (t < T) {
          // the head's sum of squares in the order rb 0, 1, 2 on every item (one rstd per token)
          // 【注】三个部分和按 rb 0、1、2 的固定顺序相加，保证三个 item 算出的 rstd 逐位相同。
          const float own_sum = ms->gn[0][t] + ms->gn[1][t];
          const float v1 = __uint_as_float((uint32_t)w1[t]), v2 = __uint_as_float((uint32_t)w2[t]);
          const float p0 = it.rb == 0 ? own_sum : v1, p1 = it.rb == 0 ? v1 : it.rb == 1 ? own_sum : v2,
                      p2 = it.rb == 2 ? own_sum : v2;
          const float rstd = rsqrt_tri(((p0 + p1) + p2) / GNORM_N + eps);
          const float zz = (REP || zw) ? bf16lo(zr[t]) : z_[t];
          // 【注】y = bf16((x·rstd)·w·(z·sigmoid(z)))，运算顺序与 FLA 的 gated norm 一致。
          const float y = bf16_round(((x_[t] * rstd) * wn) * (zz * sigmoid_triton(zz)));
          // 【注】量化：y / s_in，截断到 ±448（e4m3 的最大值）后转 e4m3（cvt.rn.satfinite）。
          const float q = fminf(fmaxf(y * inv_s, -E4M3_MAX), E4M3_MAX);
          cw[t >> 2] |= (f32x2_to_e4m3x2(q, 0.f) & 0xffu) << (8 * (t & 3));
        }
      }
      if (has_row) {
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++)
          if (t < T) ac[t * 16] = (uint8_t)(cw[t >> 2] >> (8 * (t & 3)));
      }
      // 【注】把下一次 launch 用的另一个奇偶副本重置成 0xFF（偶数行一次写两行共 2 字节）；8 个 token 全部重置，因为下一步的 T 未知。
      if (act_stride && has_row && !(row & 1)) {  // the next launch's copy back to 0xFF (every row: its T is unknown)
        uint8_t* nx = act + ((epoch + 1) & 1) * act_stride + (b >> 4) * 128 + (b & 15);
#pragma unroll
        for (int t = 0; t < GT_MAXT; t++) *reinterpret_cast<uint16_t*>(nx + t * 16) = SENTINEL_PAIR;
      }
    } else if constexpr (!REP) {
      // 【注】不融合 gated norm 的路径：写 bf16 输出和带标签字（schedule.py 的 add_gdn_t 总是设 GT_GNORM，据此 nvfp4 当前不走这里）。
      uint64_t* ll = reinterpret_cast<uint64_t*>(g.ll) + (size_t)it.hv * (GT_V / 2) + ((it.v0 + row) >> 1);
      __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(g.out) + it.hv * GT_V + it.v0 + row;
      const uint64_t ll_token = (uint64_t)(epoch + 1) << 32;
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++) {
        if (t < T) {
          const float o = o_[t];
          // rows r (even), r + 1 as one tagged word {bf16 r | bf16 r + 1 << 16, token}
          // 【注】一行一个线程，所以下一行就是 lane+1。
          const float o1 = __shfl_down_sync(0xffffffffu, o, 1);
          if (has_row) {
            out[(size_t)t * GT_HV * GT_V] = __float2bfloat16(o);
            if (dep.dbg_o) dep.dbg_o[(size_t)t * GT_HV * GT_V + it.hv * GT_V + it.v0 + row] = o;
            if (!(row & 1)) {
              const __nv_bfloat162 hb = __floats2bfloat162_rn(o, o1);
              st_relaxed_b64(ll + (size_t)t * GT_HV * (GT_V / 2), ll_token | *reinterpret_cast<const uint32_t*>(&hb));
            }
          }
        }
      }
    }
    // 【注】边界候选：把修正量 e 存进本行的 RS（覆盖已用完的点积），供 gdn_t_finish 推算块边界处的状态。
    if (ms->prm[GP_BND] && has_row) {  // the corrections, for the boundary candidate (over the key products)
      float* er = RS + row * GT_RS;
#pragma unroll
      for (int t = 0; t < GT_MAXT; t++)
        if (t < T) er[t] = e[t];
    }
  }
  }
  // 【注】把 finish 需要的值存进 cy。
  cy.T = T, cy.P = ms->prm[GP_POS], cy.parity = parity, cy.first = sp.first, cy.bnd = ms->prm[GP_BND],
      cy.direct = is_direct;
}

// The core at the step's T: compiled for T = 8 (verify steps of 7 drafts) and T = 4 (3 drafts), any other T <= 8 by
// the generic instance
// 【注】按本步 T 和描述符选择模板实例：编译期固定 T 可以完全展开循环、少用寄存器。
__device__ __forceinline__ void gdn_t_core_any(uint32_t item, const GdnTDesc& g, uint8_t* stg, uint64_t* stg_full,
                                               uint32_t& stg_phase, uint32_t epoch, int pt, int bar, int bar2,
                                               const GtDep& dep, GtCarry& cy) {
  const int T = gt_word(GS_T);
  cy = GtCarry{0, 0, 0, 0, 0, 0};  // (defined on every path)
  // DIR: the direct mode (T = 1, K = 0: the committed count 0 from the host) without replay code (the q_len = 1 step's
  // instance: its code is fetched cold every layer, the weight streams evict it)
  const bool dir = T == 1 && gt_word(GS_DIRECT) && gt_word(GS_C_HOST) == 1;
  // REP: the split mode's core (GT_REPLAYED: no direct step at T > 1) in the modes of the layers after the first,
  // without replay, first-step or committed-count code (its code is fetched cold every layer)
  // 【注】拆分模式核心实例只覆盖"第 1 层起"的配置组合（LL 输入、SMEM b/a、GNORM、有 in_proj_z 字、token-major）；第 0 层回退普通实例。
  const bool rep = (GT_INSTANCES & GT_INST_REP) && (g.flags & GT_REPLAYED) && (g.flags & GT_GNORM) &&
                   g.in_mode == GT_IN_LL && g.ba_mode == GT_BA_SMEM && g.zw != 0 && g.qw_t > 1;
  if ((GT_INSTANCES & GT_INST_DIR) && dir)
    gdn_t_core<1, 0, 1>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if ((GT_INSTANCES & GT_INST_REP) && rep && T == 8)
    gdn_t_core<8, 0, 0, 1>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if ((GT_INSTANCES & GT_INST_REP) && rep && T == 4)
    gdn_t_core<4, 0, 0, 1>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if ((GT_INSTANCES & GT_INST_T8) && T == 8)
    gdn_t_core<8>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if ((GT_INSTANCES & GT_INST_T4) && T == 4)
    gdn_t_core<4>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if ((GT_INSTANCES & GT_INST_T1) && T == 1)
    gdn_t_core<1>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  else if (GT_INSTANCES & GT_INST_ANY)
    gdn_t_core<0>(item, g, stg, stg_full, stg_phase, epoch, pt, bar, bar2, dep, cy);
  // 【注】__trap：本步的 T 没有任何已编译的实例，直接让 kernel 出错。
  else __trap();  // (no instance compiled for this step: GT_INSTANCES)
}

// The replay alone (split mode, OP_GDNT_PRE): the state at the start of this step's block into `run`, this block's
// window into its record copy (entries 0..2); the core then runs with GT_REPLAYED. The staging buffer is free after it.
// 【注】拆分模式的重放指令就是 MODE=1 的 gdn_t_core；epoch 传 0（不读任何带标签输入），bar2 传 bar（用不到）。
__device__ __forceinline__ void gdn_t_replay_any(uint32_t item, const GdnTDesc& g, uint8_t* stg, uint64_t* stg_full,
                                                 uint32_t& stg_phase, int pt, int bar) {
  const int T = gt_word(GS_T);
  if (T == 1 && gt_word(GS_DIRECT) && gt_word(GS_C_HOST) == 1) return;  // (a direct step: nothing to replay)
  GtCarry cy;
  const GtDep dep{nullptr, 0, 0, nullptr, nullptr, 0, nullptr};
  if ((GT_INSTANCES & GT_INST_T8) && T == 8)
    gdn_t_core<8, 1>(item, g, stg, stg_full, stg_phase, 0, pt, bar, bar, dep, cy);
  else if ((GT_INSTANCES & GT_INST_T4) && T == 4)
    gdn_t_core<4, 1>(item, g, stg, stg_full, stg_phase, 0, pt, bar, bar, dep, cy);
  else gdn_t_core<0, 1>(item, g, stg, stg_full, stg_phase, 0, pt, bar, bar, dep, cy);
}

// 【注】gdn_t_finish 在 release 之后执行（下游 out_proj 已可开始），做不在关键路径上的存储：
// 【注】  1) 本步 record 的头部（P、T）与本块 b/a（下一步重放用）；
// 【注】  2) direct 步：把 token 之后的状态写进 run；
// 【注】  3) 本块跨过 vLLM 块边界（bnd = j）：把"前 j 个 token 之后"的状态及对应卷积窗口写进 vLLM 那个块的缓存槽，
// 【注】     使之后回到 vLLM 执行（或前缀缓存命中）时能接上。叫 candidate 是因为这 j 个 token 不一定都会被接受
// 【注】     （推测：若被拒，vLLM 不会把这个块视为已计算完成，该槽之后会被重写）。
// After the release: this block's record header and b / a; the state after the first j tokens of the block: a direct
// step's (j = T = 1) into the running state, a boundary candidate's (j = bnd, a block of vLLM's ends there) into vLLM's
// slot of that block with its window. bar: the 256 threads' named barrier.
__device__ __forceinline__ void gdn_t_finish(uint32_t item, const GdnTDesc& g, uint8_t* stg, int pt, int bar,
                                             const GtDep& dep, const GtCarry& cy) {
  const GtItem it = gt_item(item);
  if (!it.has_work) return;  // (CTA-uniform)
  GtMisc* ms = reinterpret_cast<GtMisc*>(stg + GT_MISC_OFF);
  uint8_t* rout = reinterpret_cast<uint8_t*>(g.rec) + (size_t)cy.parity * GTR_BYTES;
  const bool is_direct = cy.direct;
  // 【注】只有 item 0 的线程 0 写头部。direct 时下一块从 P+T 开始，T 记 0（没有可重放的）。
  if (pt == 0 && item == 0) {  // (direct: the next block starts after this one, nothing to replay)
    int32_t* hdr = reinterpret_cast<int32_t*>(rout + GTR_HDR);
    hdr[GTR_P] = is_direct ? cy.P + cy.T : cy.P;
    hdr[GTR_T] = is_direct ? 0 : cy.T;
  }
  const int T = cy.T;
  // 【注】每个 value 头由 rb==0 的 item 写本块的 b/a（bf16）到 record。
  if (!is_direct && it.rb == 0 && pt < T) {  // this block's b / a of the head
    __nv_bfloat16* ab = reinterpret_cast<__nv_bfloat16*>(rout + GTR_AB) + pt * 2 * GT_HV;
    ab[it.hv] = __float2bfloat16(ms->bb[pt]);
    ab[GT_HV + it.hv] = __float2bfloat16(ms->aa[pt]);
  }
  // 【注】j：要从块起点推进的 token 数（direct：整块 T=1；否则是边界候选的 j，0 表示无事可做）。
  const int j = is_direct ? T : cy.bnd;
  if (j) {  // (CTA-uniform)
    if (cy.bnd) {
      // 【注】线程 0 读边界所在块的 vLLM 槽号：位置 P+bnd−1（边界前最后一个 token）所在的块。
      if (pt == 0) {  // vLLM's slot of the block ending there (a dependent load: here, off the critical path)
        const GtStep sp = gt_step(g);
        ms->prm[GP_BSLOT] = __ldcg(sp.bt + (cy.P + cy.bnd - 1) / sp.B);
      }
      named_sync(bar, GT_NT);
    }
    const int64_t slot = ms->prm[GP_BSLOT];
    // 【注】hnat：H 是否自然布局；hpost：H 是否已经是所需的状态（TT=1 实例且 j==T）。
    const bool hnat = ms->prm[GP_HNAT], hpost = ms->prm[GP_HPOST] && j == T;
    const int row = pt >> 2, qd = pt & 3;
    const float* H = reinterpret_cast<const float*>(stg);
    const uint16_t* V = reinterpret_cast<const uint16_t*>(stg + GT_V_OFF);
    // 【注】er：本行在 RS 中存的修正量 e_0..e_{T-1}（输出阶段写入）；H、V 仍是块起始状态与本块原始 key。
    const float* er = reinterpret_cast<const float*>(stg + GT_RS_OFF) + row * GT_RS;
    if (hpost) {  // H holds the state after the block (rows in the natural layout): bulk copies, thread 0
      // 【注】direct：把 H（自然布局）逐行写成 run 的 swizzle 布局。
      if (is_direct && row < it.R) {  // (run's layout: swizzled, by the rows' threads)
        float4* run = reinterpret_cast<float4*>(reinterpret_cast<float*>(g.run) + ((size_t)it.hv * GT_V + it.v0 + row) * GT_K);
#pragma unroll
        for (int m = 0; m < 8; m++) run[(qd + 4 * m) ^ (row & 7)] = reinterpret_cast<const float4*>(H + row * GT_K)[qd + 4 * m];
      }
      // 【注】边界候选：一次 bulk copy 把整段 H 存进 vLLM 槽；bulk_wait_read 等 smem 被读完（不必等写到全局）。
      if (pt == 0) {
        const size_t off = ((size_t)it.hv * GT_V + it.v0) * GT_K;
        if (cy.bnd) bulk_s2g(reinterpret_cast<float*>(g.ssm_state) + slot * g.ssm_slot_stride + off, H, it.R * GT_K * 4);
        bulk_wait_read();  // (the staging buffer read: the SM's next instruction may overwrite it)
      }
    } else if (row < it.R) {  // h after the first j tokens: h <- exp(g_i) h + e_i (normed k_i), from the block's start
      // 【注】从块起始状态 H 出发，按 h ← exp(g_i)·h + e_i·k̂_i 推进 j 步（e_i 是输出阶段存的修正量，k̂_i = 原始 k_i × rk_i）。
      float4 h[8];
#pragma unroll
      for (int m = 0; m < 8; m++)
        h[m] = reinterpret_cast<const float4*>(H + row * GT_K)[hnat ? qd + 4 * m : (qd + 4 * m) ^ (row & 7)];
#pragma unroll 1
      for (int i = 0; i < j; i++) {
        const float d = exp_tri(ms->g[i]), e = er[i], r = ms->rk[i];
#pragma unroll
        for (int m = 0; m < 8; m++) {
          const uint2 kb = *reinterpret_cast<const uint2*>(V + gt_v(i, 4 * (qd + 4 * m)));
          h[m].x = fmaf(e, bf16lo(kb.x) * r, h[m].x * d);
          h[m].y = fmaf(e, bf16hi(kb.x) * r, h[m].y * d);
          h[m].z = fmaf(e, bf16lo(kb.y) * r, h[m].z * d);
          h[m].w = fmaf(e, bf16hi(kb.y) * r, h[m].w * d);
        }
      }
      const size_t off = ((size_t)it.hv * GT_V + it.v0 + row) * GT_K;
      // 【注】direct：块末状态写进 run（swizzle）。
      if (is_direct) {  // the running state: after the block (swizzled)
        float4* run = reinterpret_cast<float4*>(reinterpret_cast<float*>(g.run) + off);
#pragma unroll
        for (int m = 0; m < 8; m++) run[(qd + 4 * m) ^ (row & 7)] = h[m];
      }
      // 【注】边界候选：写进 vLLM 槽（自然布局）。
      if (cy.bnd) {  // (direct: bnd = j)
        float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(g.ssm_state) + slot * g.ssm_slot_stride + off);
#pragma unroll
        for (int m = 0; m < 8; m++) dst[qd + 4 * m] = h[m];
      }
    }
    if (cy.bnd) {
      // the window there, entries [0, 3) of the conv slot: inputs at P + j - 3 .. P + j - 1, entries j .. j + 2 of this
      // block's record (direct: its entries 0 .. 2), which this thread wrote for its channels
      // 【注】first 步：本步各 item 的窗口读自 vLLM 的 conv 槽；写之前等本算子的完成计数器到全额（所有 item 都读完了），防止覆盖。
      if (cy.first && dep.done_ctr) {  // (the slot this step's windows are read from: every reader done)
        if (pt == 0) gt_wait_counter(dep.done_ctr, dep.done_target);
        named_sync(bar, GT_NT);
      }
      // 【注】e0：窗口在 record 中的起始条目（direct：0；否则 j）。
      const int e0 = is_direct ? 0 : j;
      const bool is_q = pt < GT_Q_THREADS;
      const int ch = is_q ? GT_QOFF + it.ih * GT_K + pt : GT_KOFF + it.ih * GT_K + (pt - GT_Q_THREADS);
      const int chv = GT_VOFF + it.hv * GT_V + it.v0 + pt;
      const __nv_bfloat16* so = reinterpret_cast<const __nv_bfloat16*>(rout + GTR_SEQ);
      __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(g.conv_state) + slot * g.conv_slot_stride;
#pragma unroll
      for (int e = 0; e < 3; e++) {
        // 【注】q/k 通道由每个 key 头的一个 item 写，v 由拥有该行的 item 写。
        if (it.hv % 3 == 0 && it.rb == 0) cs[(size_t)e * GT_CONV + ch] = so[(size_t)(e0 + e) * GT_CONV + ch];
        if (pt < it.R) cs[(size_t)e * GT_CONV + chv] = so[(size_t)(e0 + e) * GT_CONV + chv];
      }
    }
  }
  named_sync(bar, GT_NT);  // (every read of the staging buffer done: the SM's next instruction may overwrite it)
}

}  // namespace mk
