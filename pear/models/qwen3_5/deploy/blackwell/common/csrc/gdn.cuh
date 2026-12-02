// 【注】本文件：GDN 的形状常量和 GdnDesc 描述符（nvfp4 与 bf16 两个 megakernel 共用）。
// 【注】在 nvfp4 的 megakernel 里真正执行 GDN 的是 nvfp4/csrc/gdn_t.cuh 的 OP_GDNT；OP_GDN / OP_GDN_QK 在 megakernel.cu 的
// 【注】枚举里还占着编号，但分发代码里没有对应分支（据 grep）。GdnDesc 现在的用途：in_proj_qkv 的 prologue 通过 OpDesc::xn
// 【注】找到 GDN 核心的描述符，按 GdnDesc 来解释它，从而取到 ba_w；megakernel.cu 用 static_assert 保证 GdnDesc::ba_w 与
// 【注】GdnTDesc::ba 的偏移相同（都是第 12 个 uint64，偏移 88 字节）。
// 【注】item 的含义：一个 value 头 128 行状态的三分之一（42/42/44 行），每个 SM 处理一个 item。
// The Gated DeltaNet shapes (an item: a value head's third of its 128 state rows) and GdnDesc, the descriptor through
// which in_proj_qkv's prologue reads in_proj_ba's rows (ba_w, at the offset of gdn_t.cuh's GdnTDesc::ba)
#pragma once
// (after the checkpoint format's csrc/common.cuh, which every includer includes first)

namespace mk {

// 【注】形状：16 个 key 头（q/k）、48 个 value 头、每头 key 维 128、value 维 128；48 个 value 头每 3 个共用一组 q/k。
// 【注】每个 value 头的递推状态是 [V][K] = [128][128] 的 fp32 矩阵。
constexpr int GDN_H = 16, GDN_HV = 48, GDN_K = 128, GDN_V = 128;
// 【注】短卷积 conv1d 作用在 q、k、v 拼接后的全部通道上：16×128 + 16×128 + 48×128 = 10240。
constexpr int GDN_CONV_DIM = 2 * GDN_H * GDN_K + GDN_HV * GDN_V;  // 10240: q, k, v channels
// 【注】item 总数 = 48 个 value 头 × 3 段 = 144。
constexpr int GDN_ITEMS = GDN_HV * 3;                              // (value head, third of its rows)

// 【注】GdnDesc：一个 256 字节的算子描述符（与 OpDesc 同大小，按字段解释）。下面各字段的英文注释给出形状与 dtype。
struct GdnDesc {  // an OpDesc's 256 bytes for OP_GDN / OP_GDN_QK
  uint64_t conv_w;      // bf16 [conv_dim][4]
  // 【注】conv_state：每槽保存最近 3 个卷积输入（窗口），宽 4 的因果卷积靠它接续。
  uint64_t conv_state;  // bf16 cache: per slot [3][conv_dim]
  // 【注】ssm_state：每槽 48 个头的 [V][K] 递推状态。
  uint64_t ssm_state;   // fp32 cache: per slot [HV][V][K]
  // 【注】A_log、dt_bias：门控参数，g = −exp(A_log)·softplus(a + dt_bias)。
  uint64_t a_log;       // fp32 [HV]
  uint64_t dt_bias;     // bf16 [HV]
  uint64_t out;         // bf16 [HV * V]: the core output before the gated RMSNorm
  uint64_t state_idx;   // int32 [2] in the step record: the read and the write slot (<= 0: none; zeros out)
  // 【注】ll：带标签字（低 32 位一对 bf16 输出，高 32 位本次 launch 的标签），out_proj 轮询标签即知数据已到。
  uint64_t ll;          // tagged words [HV][V / 2] {bf16 pair, launch token} of the output, which the out_proj polls
  uint64_t qw;          // in_proj_qkv's tagged words per K part (the input, polled; 0: read the qkvz accumulator)
  uint64_t gate_src;    // (unused)
  uint64_t gate_stride; // (unused)
  // 【注】ba_w：in_proj_ba 的权重，前 48 行算 b（→ beta = sigmoid(b)），后 48 行算 a（→ 衰减 g）。
  uint64_t ba_w;        // in_proj_ba's weights bf16 [2 * HV][K] at GdnTDesc::ba's offset, which in_proj_qkv's
                        // prologue reads through OpDesc::xn
  // 【注】scale：q 的缩放 K^-0.5（与 softmax 注意力的 1/sqrt(d) 同义）。
  float scale;          // K^-0.5
  uint32_t conv_slot_stride, ssm_slot_stride;
  uint32_t src_qkvz;    // the qkvz projection's desc
  uint32_t src_ba;      // the in_proj_ba op's desc (not ba_dot)
  uint32_t ba_dot;      // b and a computed here from ba_w and the normed input in_proj_qkv's prologue left
  uint32_t qstash;      // (unused)
  // 【注】填充到 256 字节。
  uint32_t pad[33];
};
static_assert(sizeof(GdnDesc) == 256, "GdnDesc layout");

}  // namespace mk
