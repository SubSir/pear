# 【注】==== 本文件概览 ====
# 【注】DecodeStep 把"一个请求的一步 verify（T <= NT = 8 个 token 行）"整个变成一次 megakernel launch：
# 【注】embedding → 全部 decoder 层（GDN 线性注意力层与全注意力层混合）→ final norm → NVFP4 LM head → 投机采样器（拒绝采样）
# 【注】→ DFlash 2 draft 的下一轮提议，全部在一个常驻 kernel（nvfp4/csrc/megakernel.cu 的 mk_main）里完成。
# 【注】megakernel 的工作方式：每个 SM 上一个 CTA，按预先排好的"指令表"（schedule.py 生成，每条 Instr 32 字节）依次执行；
# 【注】指令之间通过 GPU 全局内存里的"完成计数器"同步（Instr.dep 等某个计数器到达目标值，Instr.done 完成后给某计数器加一）。
# 【注】指令表和描述符（OpDesc，每个 256 字节，记录权重 / 输入输出缓冲区地址）在构造 DecodeStep 时一次性建好并常驻 GPU，
# 【注】之后每步只变"step record"（步记录）：一小块 int32 数组，描述本步的 token、位置、块表地址、GDN 状态参数、采样输入等。
# 【注】本文件三部分：
# 【注】(1) 常量：step record 每个字段的下标，必须与 common/csrc/step.cuh、gdn_t.cuh、spec_sample.cuh 中的枚举一一对应；
# 【注】(2) ModelView 等 dataclass：从 vLLM V2 model runner 里取出权重、KV cache、GDN 状态、runner 内部缓冲区的引用；
# 【注】(3) DecodeStep：build() 建指令表，launch() 每步填 record 头并发起 kernel。
from __future__ import annotations

# 【注】dataclass 用来定义下面几种"权重视图"的纯数据容器。
from dataclasses import dataclass
from typing import TYPE_CHECKING

# 【注】numpy 用于在 pinned 内存的 record 头上按 int32 / int64 / float32 不同视图写字段（见 launch）。
import numpy as np
import torch

# 【注】schedule.py 提供的常量和指令表构建器：
# 【注】ATT_*：全注意力 KV cache 的页形状；CHUNK_B：一个 128 字节 K 分块 × NT 行的 B 操作数字节数；
# 【注】INSTR：Instr 的 struct 打包格式；K_NORM = 5120 隐藏维；NO_CTR = 0xFFFF 表示"无计数器"；NT = 8 token 行；
# 【注】SS_HOST：host 环里要放的采样输出键（"sampled", "num_sampled"）；Kind：GEMV 权重格式；Pro：GEMV 的前处理类型；
# 【注】Schedule：指令表构建器。
from pear.models.qwen3_5.deploy.blackwell.nvfp4.schedule import (
    ATT_KV_HEADS,
    ATT_PAGE,
    ATT_ROW_BYTES,
    CHUNK_B,
    INSTR,
    K_NORM,
    NO_CTR,
    NT,
    SS_HOST,
    Kind,
    Pro,
    Schedule,
)
from pear.utils.logging_utils import get_logger

# 【注】TYPE_CHECKING 块只在类型检查时 import，运行时不执行（GPUModelRunner 等仅用于注解）。
if TYPE_CHECKING:  # annotations only
    from collections.abc import Callable

    # 【注】vLLM V2 model runner：vLLM v1 引擎里新一代的 GPU model runner（vllm/v1/worker/gpu/model_runner.py），
    # 【注】它把每个请求的持久状态放在 req_states（按"请求行" req_idx 索引的一组 GPU/CPU 张量），
    # 【注】每步把调度结果整理成 input_batch，再跑模型、采样、更新状态。本文件直接读它的内部张量地址。
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.proposal import DraftProposal

logger = get_logger(__name__)

# 【注】==== step record（步记录）的字段下标，单位是 int32 字（word）====
# 【注】对应 common/csrc/step.cuh 的 enum StepRecWord。record 前 REC_HDR = 112 个字称为"头"（header），
# 【注】host 每步填好后作为 kernel 的启动参数（RecParam，按值传递）一起 launch，kernel 开头把它拷进每个 CTA 的共享内存 rec_sh；
# 【注】这样 launch 之前不需要任何 host→device 拷贝。（step.cuh 里 SR_BT = 112 之后的块表字段本 host 不用。）
# 【注】64 位的值（地址、计数）占两个相邻字：低 32 位在前、高 32 位在后。
# the step record (step.cuh StepRecWord): int32 words; its header, the words before REC_HDR, goes with the launch
REC_HDR = 112
# 【注】SR_FLAGS（字 0）：标志位，见下面的 TOKEN_ON_DEVICE / POS_ON_DEVICE。
SR_FLAGS = 0
# 【注】SR_TOK_PTR（字 2-3）：uint64，本步输入 token（int32 × T）在 GPU 上的地址，这里是 vLLM 的 input_buffers.input_ids。
SR_TOK_PTR = 2
# 【注】SR_POS（字 4）：host 认为的本步第一个 token 的位置（= 之前已计算的 token 数）。
# 【注】异步调度下 host 的值只是上界，真正的位置由 kernel 从 SR_POS_PTR 指向的 GPU 值读取。
SR_POS = 4
# 【注】SR_MPOS（字 5-7）：M-RoPE 三个分区（时间 t、高 h、宽 w）的位置。kernel 实际用的是
# 【注】"设备位置 + (SR_MPOS[sec] - SR_POS) + t"，即只取 host 两者之差（多模态的 delta），见 attention.cuh。
SR_MPOS = 5
# 【注】SR_RNG（字 10-11）：uint64 采样计数器（本 host 填每次 launch 自增的 self.steps）。
# 【注】注：在本格式的 csrc 里没有读取 SR_RNG / SR_SEED 的地方，投机采样器用的是 vLLM 请求自己的 seed 和位置（SS_SEED / SS_POSV）。
SR_RNG = 10
# 【注】SR_SEED（字 12-13）：uint64 采样种子（host 填 self.seed）。
SR_SEED = 12
# 【注】SR_NTOK（字 15）：本步 token 行数 T（1..NT）。kernel 只处理前 T 行，其余行不用。
SR_NTOK = 15
# 【注】SR_GDNT（字 32 起，共 GS_WORDS = 48 个字）：OP_GDNT（GDN 核心，replaySSM 方案）的步参数，
# 【注】对应 gdn_t.cuh 的 enum GdnStepWord；下面 GS_* 是在这一段内部的偏移。
SR_GDNT = 32  # OP_GDNT's step words (csrc/gdn_t.cuh GdnStepWord)
# 【注】SR_POS_PTR（字 80-81）：uint64，本步第一个位置在 GPU 上的地址 = vLLM req_states.num_computed_tokens.gpu[req_idx]。
SR_POS_PTR = 80  # the step's first position on the device (uint64 address of an int32)
# 【注】SR_ATT_BT（字 82 起，每组 2 字）：每个全注意力 KV cache 组在 GPU 上的块表行地址（vLLM block_tables[g].gpu[req_idx]）。
SR_ATT_BT = 82  # per attention KV cache group its block-table row on the device (uint64 addresses)
# 【注】SR_SS（字 96-107）：投机采样器（OP_SS_*）的步参数，对应 spec_sample.cuh 的 enum SsStepWord。
SR_SS = 96  # the spec sampler's step words (spec_sample.cuh SsStepWord)
# 【注】SR_BK（字 108-111）：OP_BOOK / OP_PREV 用的"记账"参数，对应 step.cuh 的 enum BookWord。
SR_BK = 108  # the step's inputs written by the launch (step.cuh BookWord)
# 【注】BookWord 四个字：
# 【注】BK_REQ：请求在 vLLM req_states 中的行号；BK_ON：1 = 本次 launch 的 OP_BOOK 自己写本步输入（代替 vLLM 的 prepare_inputs）；
# 【注】BK_PREV：上一次 launch 还没做完的收尾工作（位打包，见下）；BK_SEQ：OP_PREV 写完 host 环槽后存进该槽标志位的序号。
# BookWord: the request's row, whether OP_BOOK writes the step's inputs, the previous launched step, its host flag value
BK_REQ, BK_ON, BK_PREV, BK_SEQ = 0, 1, 2, 3
# 【注】BK_PREV 的低两位：
# 【注】PREV_OUT（bit0）= 由本次 launch 的 OP_PREV 把上一步的采样输出拷到 host 环（pinned 内存），并置标志位；
# 【注】PREV_POST（bit1）= 由本次 launch 代做上一步 vLLM 的 post_update（更新 num_computed、last_sampled、all_token_ids 等）。
PREV_OUT, PREV_POST = 1, 2  # BK_PREV's bits: the previous launched step's outputs into the host ring, its post_update
# 【注】BK_PREV 的其余位段：bit2-3 上一步的环槽号（RING = 4，2 位够用），bit4-7 上一步的行数 T（<= 8，4 位），
# 【注】bit8-31 上一步的请求行号（24 位）。打包代码见 launch()。
PREV_SLOT_SHIFT, PREV_T_SHIFT, PREV_REQ_SHIFT = 2, 4, 8  # BK_PREV's fields: its ring slot, rows, request row
# 【注】注意力组最多几个：SR_ATT_BT 到 SR_SS 之间有 14 个字，每组 2 字 → 7 组。
MAX_ATT_GROUPS = (SR_SS - SR_ATT_BT) // 2
# 【注】SsStepWord（相对 SR_SS 的偏移）：
# 【注】SS_DRAFT（0-1）：该请求的 draft logits 地址（fp32 [T-1, V]，拒绝采样要用 draft 分布）；
# 【注】SS_LIDX（2-3）：vLLM input_batch.logits_indices 地址；SS_SEED（4-5）：该请求采样种子在 GPU 上的地址；
# 【注】SS_IDS（6-7）：本步输入 token ids 地址（第 i+1 个是第 i 行要验证的 draft）；SS_POSV（8-9）：positions 地址；
# 【注】SS_SLOT（10）：本次输出写到采样输出环的哪个槽；SS_TOP_P（11）：请求的 top_p（以 fp32 位模式存）。
# 【注】SS_TOP_P 为 0 表示"本次 launch 不做采样，交给 vLLM"（launch 时不传 spec_inputs，整个头先清零，于是该字是 0）。
# SsStepWord: the inputs' device addresses (uint64), the output ring slot, the request's top_p (fp32 bits; 0: the launch
# leaves the sampling to vLLM)
SS_DRAFT, SS_LIDX, SS_SEED, SS_IDS, SS_POSV, SS_SLOT, SS_TOP_P = 0, 2, 4, 6, 8, 10, 11
# 【注】地址字段 → spec_inputs 字典里的键名的映射（SpecSampler.inputs 在 runner.py 里生成这些地址）。
SS_INPUTS = {SS_DRAFT: "draft", SS_LIDX: "logits_indices", SS_SEED: "seed", SS_IDS: "input_ids", SS_POSV: "positions"}
# 【注】SR_FLAGS 位：TOKEN_ON_DEVICE = 输入 token 从 SR_TOK_PTR 指向的 GPU int32 数组读（每行一个），
# 【注】而不是 record 里的 SR_TOK 单个值。异步调度下上一步采出的 token 只在 GPU 上，所以总是设这个位。
TOKEN_ON_DEVICE = 1  # SR_FLAGS: the input tokens are the int32s at SR_TOK_PTR (one per token row)
# 【注】SR_FLAGS 位：POS_ON_DEVICE = 第一个位置从 SR_POS_PTR 指向的 GPU int32 读（step.cuh 的 rec_pos）。
POS_ON_DEVICE = 2  # SR_FLAGS: the step's first position is the int32 at SR_POS_PTR
# 【注】GdnStepWord（相对 SR_GDNT 的偏移），对应 gdn_t.cuh：
# 【注】GS_T：本块 token 数；GS_FIRST：1 = 没有上一块的重放记录（请求的第一次 launch，或中间插过 vLLM 自己的步），
# 【注】此时 GDN 状态从 vLLM 的状态槽读；GS_PARITY：本步写哪一份重放记录（0/1），读另一份；
# 【注】GS_BLOCK：vLLM 的 mamba 块大小（token 数）；GS_CONV_OFF：GS_FIRST 时 conv 窗口在 vLLM conv 槽里的起始条目；
# 【注】GS_DIRECT：1（仅 T = 1）= 这一个 token 直接视为已提交，状态写进运行态，不留待重放的东西。
# GdnStepWord
GS_T, GS_FIRST, GS_PARITY, GS_BLOCK, GS_CONV_OFF, GS_DIRECT = 0, 1, 2, 3, 4, 5
# 【注】GS_C_PTR（6-7）：上一块"已提交 token 数"在 GPU 上的地址；GS_POS_PTR（8-9）：本块第一个位置的地址（num_computed）；
# 【注】GS_C_HOST（10）：host 已知时填"1 + 已提交数"（这里只填 1，即已提交 0 个），为 0 则从 GS_C_PTR 读；
# 【注】GS_BT（16 起，每组 2 字）：每个 mamba 组（GDN 层所在 KV cache 组）的块表行地址（int32，每个块列对应一个状态槽）。
GS_C_PTR, GS_POS_PTR, GS_C_HOST, GS_BT = 6, 8, 10, 16
# 【注】最多 16 个 mamba 组（gdn_t.cuh 的 GS_MAX_GROUPS）。
GS_MAX_GROUPS = 16  # gdn_t.cuh: the mamba groups' block-table rows the step words hold
# 【注】GDN 步参数总字数 = 16 + 2 × 16 = 48，正好占满 record 的字 32..79，接上 SR_POS_PTR = 80。
GS_WORDS = GS_BT + 2 * GS_MAX_GROUPS
# 【注】一层 GDN 的一份重放记录的字节数（gdn_t.cuh 的 GTR_BYTES）：记录头（起始位置 P、token 数 T）、
# 【注】conv 输入序列（3 个窗口条目 + 最多 8 个本块输入，每条 10240 个通道的 bf16）、本块每个 token 每个头的 b/a 门控（bf16）。
# 【注】每层有两份（按 parity 交替写），见 gdn()。
GDNT_REC_BYTES = 227072  # gdn_t.cuh GTR_BYTES: one copy of a layer's replay record
# 【注】RING = 4：采样输出、record 头、host 环都是 4 个槽轮转。异步调度下最多有几步"在途"（已 launch、结果还没被 vLLM 取走），
# 【注】用环可以让新一步不覆盖旧一步还要被读的数据。
RING = 4  # output / record buffers in flight
# 【注】Qwen3.5 的交错 M-RoPE：前 ROTARY_DIM = 64 维里 t/h/w 三个分区分别占 11/11/10 个频率对。
# 【注】ModelView.from_runner 会断言 vLLM 的 rotary 配置与此一致。
MROPE_SECTIONS = (11, 11, 10)  # Qwen3.5's interleaved M-RoPE (t, h, w) over the first ROTARY_DIM dims
ROTARY_DIM = 64
# 【注】GDN 的因果 conv1d 核宽 4，所以 conv 状态只需存最近 3 个输入（taps）。
GDN_CONV_TAPS = 3  # the conv state's stored inputs (kernel width 4)
# 【注】GDN 尺寸：48 个 value 头（HV），每个 value 维 128，key 维 128（与 gdn_t.cuh 的 GT_HV / GT_V / GT_K 一致）。
GDN_HV, GDN_V, GDN_K = 48, 128, 128  # Gated DeltaNet value heads, their dim, the key dim (csrc/gdn_t.cuh)


# 【注】==== 权重视图：把 vLLM 已加载的层权重以 kernel 需要的形式（字节视图、标量 scale）记下来，不拷贝数据 ====
# 【注】Fp8Linear：每张量（per-tensor）FP8 量化的线性层（ModelOpt 导出），用于注意力与 GDN 的投影。
# 【注】weight：[N, K] 的 e4m3 权重，按 uint8 字节看；input_scale：激活量化 scale；alpha = input_scale × weight_scale，
# 【注】即 GEMV 结果要乘回的总缩放因子。
@dataclass
class Fp8Linear:
    """A per-tensor FP8 linear (ModelOpt): weight [N, K] e4m3 as bytes, the input scale, the product of the scales."""

    weight: torch.Tensor
    input_scale: float
    alpha: float

    # 【注】从 vLLM 的线性层模块构造。
    @classmethod
    def from_vllm(cls, linear: torch.nn.Module) -> Fp8Linear:
        """vLLM's linear (its weight stored as the transposed view)."""
        # 【注】vLLM 的 FP8 线性层把权重存成 [K, N] 的转置视图，.t() 转回 [N, K]；断言它确实是连续的 e4m3。
        weight = linear.weight.t()
        assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous(), "per-tensor FP8 weight [N, K] expected"
        # 【注】只支持每张量一个 scale（scale 张量只有一个元素）。
        assert linear.input_scale.numel() == 1 and linear.weight_scale.numel() == 1
        input_scale, weight_scale = float(linear.input_scale), float(linear.weight_scale)

        # 【注】weight.view(torch.uint8)：同一块内存按字节重新解释，kernel 的 TMA 按字节搬运。
        return cls(weight=weight.view(torch.uint8), input_scale=input_scale, alpha=input_scale * weight_scale)


# 【注】Nvfp4Linear：NVFP4 线性层（MLP 的 gate_up / down 和 LM head）。
# 【注】weight：每字节打包 2 个 e2m1（4 位）值，形状 [N, K/2]；block_scales：每 16 个元素一个 e4m3 块缩放，已按 kernel 需要的方式 swizzle；
# 【注】alpha：输出缩放；input_global_scale_inv：激活量化成 NVFP4 时用的全局 scale 的倒数。
@dataclass
class Nvfp4Linear:
    """An NVFP4 linear (ModelOpt): packed e2m1 weight [N, K / 2], swizzled e4m3 block scales, the global scales."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    alpha: float
    input_global_scale_inv: float

    # 【注】从 vLLM 的 NVFP4 线性层模块构造（ModelOpt 的 NVFP4 线性层已经是 kernel 能直接读的布局）。
    @classmethod
    def from_vllm(cls, linear: torch.nn.Module) -> Nvfp4Linear:
        """vLLM's linear."""
        assert linear.weight.dtype == torch.uint8 and linear.weight.is_contiguous()
        # 【注】vLLM 有时会给权重列做 padding，kernel 不支持，断言没有。
        assert not getattr(linear, "weights_padding_cols", 0)

        # 【注】weight_scale 是 e4m3 块缩放，按字节视图传给 kernel；两个全局 scale 转成 Python float（作为描述符里的常数）。
        return cls(
            weight=linear.weight,
            block_scales=linear.weight_scale.view(torch.uint8),
            alpha=float(linear.alpha),
            input_global_scale_inv=float(linear.input_global_scale_inv),
        )


# 【注】Norm：RMSNorm 的权重向量和 epsilon。
@dataclass
class Norm:
    """An RMSNorm's weight and epsilon."""

    weight: torch.Tensor
    eps: float


# 【注】GDNCore：一层 Gated DeltaNet 的全部参数和状态。
# 【注】in_proj（FP8）一次算出 q、k、v、z 四组行；ba_weight 算门控 b（→β）和 a（→衰减），保持 bf16（ModelOpt 不量化它）；
# 【注】conv_weight：因果卷积核 [conv_dim, 4]；a_log / dt_bias：衰减参数；norm：输出处的门控 RMSNorm；out_proj（FP8）。
# 【注】conv_state / ssm_state：vLLM 为这一层分配的状态缓存，按"状态槽"（slot）索引：
# 【注】conv_state [槽][taps][conv_dim] bf16，ssm_state [槽][头][v][k] fp32。
# 【注】group：该层所在的 vLLM KV cache 组号（混合模型里 GDN 层用 mamba 类型的组）；scale：q 的缩放 head_k_dim^-0.5。
@dataclass
class GDNCore:
    """A Gated DeltaNet layer's projections, core parameters and state cache (its KV cache group)."""

    in_proj: Fp8Linear  # q, k, v, z rows
    ba_weight: torch.Tensor  # in_proj_ba, bf16 [2 * heads, K]
    conv_weight: torch.Tensor  # [conv_dim, 4]
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm: Norm
    out_proj: Fp8Linear
    conv_state: torch.Tensor  # [slots][taps][conv_dim] bf16
    ssm_state: torch.Tensor  # [slots][heads][v][k] fp32
    group: int
    scale: float


# 【注】AttentionCore：一层全注意力的参数和 KV cache。
# 【注】qkv / o_proj 为 FP8；q_norm / k_norm 为 q、k 的 RMSNorm 权重；cos_sin：rotary 的 cos/sin 表（bf16 [位置][64]）；
# 【注】kv_cache：vLLM 为该层分配的分页 KV cache，bf16，形状 [kernel 块][kv 头][块内 64 个 token][k | v]（HND 布局）；
# 【注】group：KV cache 组号。
@dataclass
class AttentionCore:
    """A full-attention layer's projections, norms, rotary table and KV cache (its KV cache group)."""

    qkv: Fp8Linear
    o_proj: Fp8Linear
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    eps: float
    cos_sin: torch.Tensor  # bf16 [positions][64]
    scale: float
    kv_cache: torch.Tensor  # bf16 [kernel blocks][kv heads][64][k | v]
    group: int


# 【注】Layer：一个 decoder 层 = 核心（GDN 或全注意力）+ 输入 RMSNorm + 注意力后 RMSNorm + MLP（gate_up、down 均为 NVFP4）。
@dataclass
class Layer:
    """A decoder layer: its core (GDNCore / AttentionCore), norms and MLP."""

    core: GDNCore | AttentionCore
    in_norm: Norm
    post_norm: Norm
    gate_up: Nvfp4Linear
    down: Nvfp4Linear


# 【注】ModelView：DecodeStep 需要从 vLLM 拿的所有东西的集合。字段说明：
# 【注】layers / embed / final_norm / lm_head：模型权重；block_size：vLLM KV cache 块大小（token 数，所有组必须相同）；
# 【注】zero_meta：vLLM 的 KVBlockZeroer（新分配块清零器）的内部段信息；
# 【注】block_tables：每个 KV cache 组的 GPU 块表 [请求行][块]（int32）；num_computed：每个请求已计算 token 数（GPU int32）；
# 【注】aux_layers：DFlash draft 需要读取哪些层"之前"的残差流（draft 的输入特征）；
# 【注】book_tensors / post_tensors：OP_BOOK / OP_PREV 要直接读写的 vLLM runner 内部张量（见下面两个静态方法）。
@dataclass
class ModelView:
    """What the step reads of the model and its caches."""

    layers: list[Layer]
    embed: torch.Tensor
    final_norm: Norm
    lm_head: Nvfp4Linear
    block_size: int
    zero_meta: tuple | None = None  # vLLM's KVBlockZeroer segments (addresses, strides, pages), if any
    # per KV cache group the V2 runner's device block table [requests][blocks] int32
    block_tables: list[torch.Tensor] | None = None
    num_computed: torch.Tensor | None = None  # the V2 runner's computed tokens per request (int32, device)
    aux_layers: tuple[int, ...] = ()  # the layers whose input (the residual stream before them) the draft reads
    # the V2 runner's input buffers, request states and block tables OP_BOOK writes / reads
    book_tensors: dict | None = None
    # the V2 runner's request states its post_update writes (OP_PREV writes them instead)
    post_tensors: dict | None = None

    # 【注】from_runner：从 vLLM V2 GPUModelRunner 抽取 ModelView。
    # 【注】要求：只有一个注意力 KV cache 组设定（英文注释），mamba 缓存模式为 "align" 且打开前缀缓存。
    # 【注】align 模式下，vLLM 按块对齐地为每个 mamba 块分配状态槽（块表中每个块列对应一个槽），GDN kernel 正是按这个规则找槽的。
    @classmethod
    def from_runner(cls, runner: GPUModelRunner) -> ModelView:
        """vLLM's V2 model runner's model and caches (one attention KV cache group, align-mode state slots)."""
        # 【注】runner.get_model() 是 Qwen3_5ForConditionalGeneration（多模态外壳），.language_model 是文本模型，.model 是 decoder 主体。
        model = runner.get_model()
        language_model = model.language_model
        decoder = language_model.model
        cache_config = runner.cache_config
        assert cache_config.mamba_cache_mode == "align" and cache_config.enable_prefix_caching, (
            "the state slots of align mode"
        )
        # 【注】kv_cache_config.kv_cache_groups：vLLM 把各层按 KV cache 规格分组（全注意力层一组、GDN 层若干 mamba 组）。
        # 【注】static_forward_context：vLLM 编译配置里"层名 → 层对象"的字典，层对象上挂着 vLLM 分配好的 kv_cache 张量。
        kv_cache_config = runner.kv_cache_config
        context = runner.compilation_config.static_forward_context
        # 【注】group_of：层名 → 所在 KV cache 组号。
        group_of = {
            name: group_index
            for group_index, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }

        # 【注】逐层抽取权重。layer_type 区分 "full_attention" 与 GDN（linear_attention）层。
        layers = []
        for layer in decoder.layers:
            if layer.layer_type == "full_attention":
                attention = layer.self_attn
                # 【注】断言 vLLM 的 rotary 是交错式 M-RoPE、分区为 (11, 11, 10)、旋转维 64、NeoX 风格，与 kernel 的实现一致。
                rotary = attention.rotary_emb
                assert getattr(rotary, "mrope_interleaved", False) and tuple(rotary.mrope_section) == MROPE_SECTIONS
                assert rotary.rotary_dim == ROTARY_DIM and rotary.is_neox_style
                # 【注】attn.layer_name 是在 static_forward_context 里的键，用来取这一层的 kv_cache 和组号。
                name = attention.attn.layer_name
                core = AttentionCore(
                    qkv=Fp8Linear.from_vllm(attention.qkv_proj),
                    o_proj=Fp8Linear.from_vllm(attention.o_proj),
                    q_norm=attention.q_norm.weight,
                    k_norm=attention.k_norm.weight,
                    eps=attention.q_norm.variance_epsilon,
                    # 【注】rotary 的 cos/sin 缓存转成 bf16 连续张量，kernel 直接按位置查表。
                    cos_sin=rotary.cos_sin_cache.to(torch.bfloat16).contiguous(),
                    scale=attention.scaling,
                    # 【注】context[name].kv_cache：vLLM 给该层分配的 KV cache 张量（attention() 里会断言它是 4 维 bf16 张量）。
                    kv_cache=context[name].kv_cache,
                    group=group_of[name],
                )
            else:
                # 【注】GDN 层：gdn.prefix 是它在 static_forward_context 里的名字，kv_cache[:2] 是 (conv_state, ssm_state) 两个状态张量。
                gdn = layer.linear_attn
                conv_state, ssm_state = context[gdn.prefix].kv_cache[:2]
                conv_dim = gdn.conv1d.weight.shape[0]
                # 【注】数值约定的断言：A_log 是 fp32、dt_bias 是 bf16、in_proj_ba 保持 bf16（ModelOpt 的量化配方不量化它）。
                assert gdn.A_log.dtype == torch.float32 and gdn.dt_bias.dtype == torch.bfloat16
                assert gdn.in_proj_ba.weight.dtype == torch.bfloat16, "in_proj_ba stays bf16 (ModelOpt's recipe)"
                core = GDNCore(
                    in_proj=Fp8Linear.from_vllm(gdn.in_proj_qkvz),
                    ba_weight=gdn.in_proj_ba.weight.contiguous(),
                    # 【注】conv1d 权重原形状 [conv_dim, 1, 4]，view 成 [conv_dim, 4]。
                    conv_weight=gdn.conv1d.weight.view(conv_dim, -1).contiguous(),
                    a_log=gdn.A_log,
                    dt_bias=gdn.dt_bias,
                    norm=Norm(gdn.norm.weight, gdn.norm.eps),
                    out_proj=Fp8Linear.from_vllm(gdn.out_proj),
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    group=group_of[gdn.prefix],
                    scale=gdn.head_k_dim**-0.5,
                )
            # 【注】每层再加上两个 RMSNorm 和 MLP 的两个 NVFP4 线性层。
            layers.append(
                Layer(
                    core=core,
                    in_norm=Norm(layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon),
                    post_norm=Norm(
                        layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
                    ),
                    gate_up=Nvfp4Linear.from_vllm(layer.mlp.gate_up_proj),
                    down=Nvfp4Linear.from_vllm(layer.mlp.down_proj),
                )
            )

        # 【注】所有被用到的 KV cache 组必须有相同的 block_size（kernel 只接受一个 block_size）。
        groups = {layer.core.group for layer in layers}
        block_size = kv_cache_config.kv_cache_groups[next(iter(groups))].kv_cache_spec.block_size
        assert all(kv_cache_config.kv_cache_groups[group].kv_cache_spec.block_size == block_size for group in groups)
        # 【注】vLLM 的 KVBlockZeroer（新分配 KV 块的清零器）的私有元数据 _meta（段地址、步长、页数）；没有就为 None。
        # 【注】用 getattr 防御 vLLM 版本差异。
        meta = getattr(getattr(runner, "_kv_block_zeroer", None), "_meta", None)

        return cls(
            layers=layers,
            embed=decoder.embed_tokens.weight,
            final_norm=Norm(decoder.norm.weight, decoder.norm.variance_epsilon),
            lm_head=Nvfp4Linear.from_vllm(language_model.lm_head),
            block_size=block_size,
            zero_meta=meta,
            # 【注】block_tables.block_tables[g].gpu：vLLM 每个 KV cache 组的 GPU 块表；req_states.num_computed_tokens.gpu：每请求已计算 token 数。
            # 【注】aux_hidden_state_layers：vLLM 模型上记录的、要输出给 EAGLE/DFlash 类 draft 的辅助隐藏层下标。
            block_tables=[block_table.gpu for block_table in runner.block_tables.block_tables],
            num_computed=runner.req_states.num_computed_tokens.gpu,
            aux_layers=tuple(getattr(decoder, "aux_hidden_state_layers", ())),
            book_tensors=cls.book_tensors_of(runner),
            post_tensors=cls.post_tensors_of(runner),
        )

    # 【注】book_tensors_of：OP_BOOK（step.cuh 的 book_inputs，SM 0 的第一条指令）要读写的 vLLM runner 张量。
    # 【注】OP_BOOK 的作用：代替 vLLM 的 prepare_inputs + gather_block_tables，在 kernel 里直接写出本步的输入
    # 【注】（input_ids = 上一步最后采出的 token + 7 个 draft；positions；seq_lens；is_padding；块表行复制到 input 块表），
    # 【注】这样 host 在 launch 前不必为准备输入再发若干个小 kernel，也不必等上一步结果。
    @staticmethod
    def book_tensors_of(runner: GPUModelRunner) -> dict:
        """The V2 runner's tensors OP_BOOK reads and writes (schedule.py add_book)."""
        # 【注】input_buffers：V2 runner 的持久输入缓冲区；req_states：每请求持久状态；block_tables：块表管理对象。
        input_buffers, req_states, block_tables = runner.input_buffers, runner.req_states, runner.block_tables
        # 【注】英文注释：draft token 直接从 speculator 的输出张量读（它的第 0 行就是本 launch 唯一请求的 draft）。
        # 【注】expand(R, -1) 造出一个"行步长为 0"的视图：不管 OP_BOOK 用哪个请求行去索引，读到的都是第 0 行。
        # 【注】这替代了 V2 在 sample_tokens 末尾把 draft 拷进 req_states.draft_tokens 的那一步（runner.py 在 vLLM 自己的步之前会补上这份拷贝）。
        # the drafts from the speculator's output (its batch row 0, the launch's one request: a row stride of 0), which
        # the next launch reads in place of V2's copy into its request states (runner.py: synced before a vLLM step)
        drafts = runner.speculator.draft_tokens[:1].expand(req_states.draft_tokens.shape[0], -1)

        # 【注】三组张量：inputs（OP_BOOK 写）、states（OP_BOOK 读，带 PREV_POST 时也写 last_sampled 和 num_computed）、
        # 【注】tables（每个 KV cache 组的源块表基址、目标 input 块表基址、行步长、每请求块数）。
        # 【注】block_table_ptrs / input_block_table_ptrs 是 vLLM 存放各组块表基址的 uint64 张量（推测：V2 为批量 gather 准备的指针数组）。
        return dict(
            inputs=dict(
                input_ids=input_buffers.input_ids,
                positions=input_buffers.positions,
                seq_lens=input_buffers.seq_lens,
                is_padding=input_buffers.is_padding,
            ),
            states=dict(
                last_sampled=req_states.last_sampled_tokens,
                draft_tokens=drafts,
                num_computed=req_states.num_computed_tokens.gpu,
            ),
            tables=dict(
                src=block_tables.block_table_ptrs,
                dst=block_tables.input_block_table_ptrs,
                stride=block_tables.block_table_strides,
                num_blocks=block_tables.num_blocks.gpu,
            ),
        )

    # 【注】post_tensors_of：OP_PREV（spec_sample.cuh 的 prev_outputs，最后一个 SM 的第一条指令）代做 post_update 时要写的张量。
    # 【注】vLLM 的 post_update 本来更新：num_computed、last_sampled、all_token_ids（追加采出的 token）、total_len、惩罚项计数 bin_counts。
    # 【注】其中 num_computed 和 last_sampled 由 OP_BOOK 写，剩下三个由 OP_PREV 写。
    @staticmethod
    def post_tensors_of(runner: GPUModelRunner) -> dict:
        """The V2 runner's request states that OP_PREV's part of V2's post_update writes (schedule.py add_prev), as
        GPUModelRunner.postprocess_sampled passes them: the total length, the token ids (UVA), the penalties' counts."""
        # 【注】penalties_state.output_bin_counts：每请求每个词的已输出次数（重复惩罚用），只在流水线最后一级 rank 且有 sampler 时存在。
        req_states, sampler = runner.req_states, getattr(runner, "sampler", None)
        bin_counts = (
            sampler.penalties_state.output_bin_counts if runner.is_last_pp_rank and sampler is not None else None
        )

        return dict(
            total_len=req_states.total_len.gpu, all_token_ids=req_states.all_token_ids.gpu, bin_counts=bin_counts
        )


# 【注】==== DecodeStep：一步 verify = 一次 megakernel launch ====
# 【注】构造时（每进程一次）：建 schedule（每个 SM 的指令表 + 描述符 + 计数器），把 draft 的提议指令附加在后面，上传到 GPU。
# 【注】每步（launch）：只往 pinned 的 record 头里填字段，然后调用 torch.ops.pear_deploy_blackwell_nvfp4.run 发起 kernel。
class DecodeStep:
    """One sequence's verify step of T <= NT tokens as one megakernel launch: embedding, the decoder layers, the final
    norm, the NVFP4 LM head (logits [T, vocab]), the spec sampler and the draft's proposal, on vLLM's KV cache and
    Gated DeltaNet states."""

    # 【注】英文注释讲数值约定：kernel 逐位复现 vLLM 编译后 decode 步的舍入点，例如注意力后的残差 h = o + resid 保持 fp32，
    # 【注】下一层残差为 bf16(mlp + h)，FP8 输入从 fp32 的 norm 结果量化，注意力 gate 在量化前不先舍入成 bf16，等等。
    # Numerics follow vLLM's compiled decode step: the post-attention residual h = o + resid stays fp32, the next
    # residual is bf16(mlp + h), the FP8 inputs are quantized from the fp32 normed value, the attention gate is not
    # rounded before its quantization; the cores follow vLLM's decode kernels, the LM head and the sampler vLLM's

    # 【注】draft 的指令操作码从 32 开始（megakernel.cu 的 DK_OP_BASE），与 verify 步自己的操作码区分开。
    DRAFT_OP_BASE = 32  # the draft's op codes in the step's instruction lists (megakernel.cu DK_OP_BASE)
    # 【注】投机采样至少 2 行（目标 token + 1 个 draft）。
    SPEC_MIN_ROWS = 2  # a spec step's rows at least: the token and one draft
    # 【注】record 中 M-RoPE 位置占 3 个字（t, h, w）。
    MPOS_WORDS = 3  # the record's M-RoPE positions (t, h, w) from SR_MPOS
    # 【注】record 字和 num_computed 每个元素都是 4 字节，用于把"第 req_idx 个元素"换算成字节地址偏移。
    INT32_BYTES = 4  # of a step record word and of an entry of num_computed
    # 【注】GDN 核心的工作划分：每个 value 头 3 个工作项（各管 128 行状态中的约 1/3），各自产出 gated RMSNorm 需要的平方和片段。
    GDN_HEAD_ITEMS = 3  # the core's work items per value head (gdn_t.cuh), each with its part of ssx's sums of squares
    # 【注】采样器 Philox 种子的来源：固定种子 0x5EED 生成一个 62 位随机数（可复现）。
    SEED = 0x5EED  # the sampler's Philox seed is drawn from it
    SEED_BITS = 62  # the drawn seed's width in bits
    # 【注】out_proj 的 FP8 操作数缓冲区初始填 0xFF 作为"还没写好"的哨兵：e4m3 编码里没有 0xFF 这个合法值（它是 NaN 之一，
    # 【注】kernel 不会产生），所以 out_proj 可以轮询"字节是否还是 0xFF"来判断数据是否就绪，而不需要显式依赖计数器。
    ACT_SENTINEL = 0xFF  # out_proj's operand bytes until the core's gated RMSNorm writes them (no FP8 code is 0xFF)

    # 【注】构造：view 为 vLLM 模型/缓存视图，draft 为 DFlash 2 draft 的 DraftProposal（它自己的指令表会被挂到本步后面）。
    def __init__(self, view: ModelView, device: torch.device, draft: DraftProposal) -> None:
        # 【注】SM 数决定每个 SM 一个 CTA、指令表按 SM 分列表。
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        # 【注】kernel 的 RMSNorm 前处理按隐藏维 5120 写死。
        assert view.embed.shape[1] == K_NORM, (
            f"the kernel's RMSNorm prologues are written for a hidden size of {K_NORM}"
        )

        # 【注】统计注意力层和 GDN 层分别属于哪些 KV cache 组；注意力组数受 record 空间限制（最多 7），mamba 组最多 16。
        # the KV cache groups: those of the attention layers, up to GS_MAX_GROUPS of the Gated DeltaNet layers
        self.attn_groups = sorted({layer.core.group for layer in view.layers if isinstance(layer.core, AttentionCore)})
        self.mamba_groups = sorted({layer.core.group for layer in view.layers if isinstance(layer.core, GDNCore)})
        assert 1 <= len(self.attn_groups) <= MAX_ATT_GROUPS and len(self.mamba_groups) >= 1
        assert len(self.mamba_groups) <= GS_MAX_GROUPS
        self.block_size = view.block_size

        # 【注】record：GPU 上的 record 张量（REC_HDR 个 int32，全 0）。描述符里存的是它的地址，
        # 【注】但 kernel 实际从启动参数（rec_sh）读头部字，所以这块 GPU 内存只是"地址占位"，不需要每步拷贝。
        # 【注】header_ring：RING 份 pinned host 内存里的 record 头，每次 launch 轮流用一份；
        # 【注】mk_run 在 launch 时把选中那份 memcpy 进 kernel 参数（RecParam），所以填完即生效。
        # the record's header, filled in a pinned host ring slot and passed with the launch (step.cuh RecParam),
        # which the kernel reads instead of the device record the descriptors point at
        self.record = torch.zeros(REC_HDR, dtype=torch.int32, device=device)
        self.header_ring = [torch.zeros(REC_HDR, dtype=torch.int32).pin_memory() for _ in range(RING)]
        # 【注】ss_ring：投机采样器的 GPU 输出环（每槽：sampled [NT] int64、num_sampled、num_rejected），这就是 vLLM 的 SamplerOutput 内容。
        # the spec sampler's (OP_SS_*) outputs per ring slot, vLLM's SamplerOutput of the request
        self.ss_ring = self.spec_ring(device)
        # 【注】ss_host：同形状的 pinned host 内存环，只含 vLLM 异步输出需要的 sampled 和 num_sampled。
        # 【注】下一次 launch 里的 OP_PREV 直接从 GPU 把上一步的结果写进这里（pinned 内存可被 GPU 直接访问，GB300 上走 NVLink-C2C），
        # 【注】因此不需要单独的 D2H 拷贝（cudaMemcpyAsync）或 host 端的流同步。
        # its outputs V2's async output reads, in pinned host memory the launch writes (OP_PREV): no copies after it
        self.ss_host = {
            k: torch.zeros(self.ss_ring[k].shape, dtype=self.ss_ring[k].dtype).pin_memory() for k in SS_HOST
        }
        # 【注】ss_flags：每个 host 环槽一个 pinned int32 标志；OP_PREV 写完槽数据后用 release 语义写入序号（BK_SEQ），
        # 【注】host 的 LaunchedOutput.get_output 用 wait_flag 轮询它等于期望序号，就知道数据已到。
        # a flag per host ring slot: its outputs written
        self.ss_flags = torch.zeros(RING, dtype=torch.int32).pin_memory()
        # 【注】有 book_tensors 才在 schedule 里加 OP_BOOK / OP_PREV 两条指令。
        self.has_book_op = view.book_tensors is not None  # (OP_BOOK in the schedule: launch(book_req=...))
        self.post_tensors = view.post_tensors
        # 【注】logits：LM head 的输出 [NT, vocab] bf16。不用 kernel 内采样器时，vLLM 的 sampler 在它上面采样。
        self.logits = torch.zeros(NT, view.lm_head.weight.shape[0], dtype=torch.bfloat16, device=device)
        # 【注】hidden：交给 vLLM 记账用的"最终隐藏状态"缓冲区。本文件里没有任何 op 写它：
        # 【注】runner.py 的 sample 补丁只用它的地址（data_ptr）来识别"这一步是 megakernel 跑的"。
        # what vLLM's bookkeeping holds on to
        self.hidden = torch.zeros(NT, K_NORM, dtype=torch.bfloat16, device=device)
        # 【注】aux：draft 要的辅助残差（aux_layers 每层之前的残差流），build() 里填充。
        self.aux: list[torch.Tensor] = []  # the residual stream before each of view.aux_layers (the draft's inputs)
        # 【注】用固定种子生成 62 位的 Philox 种子，写入 record 的 SR_SEED。
        self.seed = int(torch.randint(0, 2**self.SEED_BITS, (1,), generator=torch.Generator().manual_seed(self.SEED)))
        # 【注】OP_GDNT（replaySSM 方案）的说明：
        # 【注】GDN 是循环模型，verify 时 T 个 token 中只有被接受的那部分应该提交到状态里。replaySSM 的做法是：
        # 【注】本步只"试算"这 T 个 token 的输出，不把状态推进；把这 T 个 token 的 conv 输入和门控写进"重放记录"；
        # 【注】下一步开头先读上一步的"已提交数 c"（= 上一步采样器接受的 token 数），把上一块的前 c 个 token 重放进运行态 state，
        # 【注】再算本块。所以每层需要：一份运行态 state（fp32），两份重放记录（按 parity 交替：本步写一份、读上一步写的另一份）。
        # 【注】committed_count：默认的"已提交数"所在 GPU 地址（值为 1），调用方没提供 committed_ptr 时使用。
        # OP_GDNT (replaySSM): its step words point into the V2 runner's device state (the mamba groups' block-table
        # rows, the computed tokens) and at the previous block's committed count (self.committed_count unless the caller
        # passes its own)
        self.committed_count = torch.ones(1, dtype=torch.int32, device=device)
        # 【注】GDN 步参数里要填 vLLM 的块表行地址和 num_computed 地址，所以保存这两个引用。
        self.block_tables, self.num_computed = view.block_tables, view.num_computed
        assert self.block_tables is not None and self.num_computed is not None
        # 【注】steps：launch 次数（写进 SR_RNG）；slot：下一次 launch 用的环槽。
        self.steps = 0
        self.slot = 0
        # 【注】建 verify 步本身的指令表（见 build）。
        self.schedule = self.build(view, device)

        # 【注】英文注释：把 draft 的提议附加到每个 SM 的指令表末尾。draft 有自己独立的描述符、计数器、epoch，
        # 【注】只是把操作码整体平移到 DRAFT_OP_BASE 之后；draft 阶段要等两个计数器：
        # 【注】采样器最后一阶段完成（draft 的锚点 token 来自采样结果）和最后一个 aux 层的残差就绪（draft 的输入特征）。
        # the draft's proposal (draft.proposal.DraftProposal) after the step on every SM, the spec sampler's tokens its
        # anchor: its standalone schedule's lists (its descriptors, counters and epoch its own), the launch's draft
        # phase waiting for the sampler's last counter and the last aux layer's
        self.schedule.attach_draft(draft.schedule.relocated(self.DRAFT_OP_BASE), {self.sampler_ctr, self.aux_ctr})
        # 【注】finalize：给指令打各种优化标记，拼上 draft 指令，打包成 GPU 张量（instrs、sm_off、descs、counters、ctr_count、epoch、sm_draft）。
        self.tensors = self.schedule.finalize()

        # 【注】INSTR.size = 32 字节，算出总指令条数打日志。
        n_instr = self.tensors["instrs"].numel() // INSTR.size
        logger.info(
            "decode megakernel: %d instructions (%d per SM), %d ops",
            n_instr,
            n_instr // self.num_sms,
            len(self.schedule.descs),
        )

    # 【注】unsupported_reason：检查 vLLM 的模型/缓存是否是本 kernel 能跑的形状，返回原因字符串或 None。
    # 【注】runner.py 在初始化时调用，若不支持就直接报错（不是静默回退）。
    @staticmethod
    def unsupported_reason(view: ModelView) -> str | None:
        """Why the step cannot run the view's model and caches, or None."""
        # 【注】draft 读的是第 1..L 层"之前"的残差流（由各层的前处理顺手交给它），所以 aux 层号必须在这个范围内。
        # the draft reads the residual stream before decoder layers 1..L, which the step's prologues hand it
        if not view.aux_layers or not all(0 < layer_index <= len(view.layers) for layer_index in view.aux_layers):
            return f"the draft's aux layers {view.aux_layers}, not of decoder layers 1..{len(view.layers)}"

        # 【注】注意力 kernel 按 ATT_PAGE = 64 个 token 一页读 KV cache：每个 kernel 块形状必须是 [4 个 kv 头, 64 token, 512 个 bf16（k 256 + v 256）]。
        # its attention reads kernel blocks of ATT_PAGE tokens
        for layer in view.layers:
            if isinstance(layer.core, AttentionCore):
                shape = tuple(layer.core.kv_cache.shape[1:])
                if shape != (ATT_KV_HEADS, ATT_PAGE, ATT_ROW_BYTES // 2):
                    return f"attention KV cache blocks {shape} (block size {view.block_size})"

        return None

    # 【注】==== launch：一步 verify 的 host 侧全部工作 ====
    # 【注】填当前环槽的 record 头 → 调 torch.ops...run 异步发起 megakernel（不等待完成）→ 返回采样输出视图（或 None）。
    # 【注】参数说明：
    # 【注】token_ptr：输入 token（GPU int32 × n_tok）的地址，runner 传 vLLM input_buffers.input_ids；
    # 【注】pos / mpos：host 侧位置与 M-RoPE 位置（kernel 只信 GPU 上的位置，host 值用于算 delta）；
    # 【注】n_tok：本步行数 T；req_idx：请求在 vLLM req_states 中的行号；
    # 【注】gdnt_first / gdnt_parity：GDN 是否第一次 launch、本步写哪份重放记录；committed_ptr：上一块已提交数的 GPU 地址；
    # 【注】spec_inputs：给 kernel 内采样器的输入地址和 top_p（None = 不在 kernel 内采样，交给 vLLM）；
    # 【注】book_req：非 None 时 OP_BOOK 写本步输入；prev_launch：上一步还需 OP_PREV / OP_BOOK 补做的收尾；
    # 【注】draft_args：给定环槽号返回 draft 参数块 GPU 地址的回调（None = 本次 launch 不跑 draft）。
    def launch(
        self,
        *,
        token_ptr: int,
        pos: int,
        mpos: list[int],
        n_tok: int = 1,
        req_idx: int = 0,
        gdnt_first: bool = True,
        gdnt_parity: int = 0,
        committed_ptr: int | None = None,
        spec_inputs: dict[str, int | float] | None = None,
        book_req: int | None = None,
        prev_launch: dict[str, int] | None = None,
        draft_args: Callable[[int], int] | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Fill the step record's header and launch the step of n_tok tokens at positions pos.., returning with
        spec_inputs the spec sampler's outputs (spec_outputs), else None (the logits in self.logits[:n_tok])."""
        # token_ptr: a device int32 tensor of n_tok; spec_inputs: the spec sampler's inputs (the SS_INPUTS addresses,
        # top_p); book_req: the request's row of V2's request states, whose inputs OP_BOOK writes; prev_launch: the
        # previous launched step (its ring slot, rows T, request row, out / post / seq), which OP_PREV completes
        # 【注】参数合法性：T 在 1..8；kernel 内采样至少 2 行；OP_BOOK / OP_PREV 只有 schedule 里有这两条指令时才能用。
        assert 1 <= n_tok <= NT
        assert spec_inputs is None or n_tok >= self.SPEC_MIN_ROWS
        assert book_req is None or self.has_book_op
        assert prev_launch is None or self.has_book_op

        # 【注】取当前环槽并前移（mod 4）。header 是该槽的 pinned CPU 张量，words 是同一块内存的 numpy int32 视图（写 words 即写 header）。
        slot = self.slot
        self.slot = (slot + 1) % RING
        header = self.header_ring[slot]
        words = header.numpy()

        # 【注】先整体清零，再填字段：没填的字段（如 SS_TOP_P、BK_ON、SR_NZERO）就是 0，表示对应功能本步关闭。
        words[:] = 0
        words[SR_FLAGS] = TOKEN_ON_DEVICE
        # 【注】64 位地址拆成两个 int32：低 32 位、高 32 位（右移 32）；self.int32 把 0..2^32-1 映射成有符号 int32，以便放进 int32 数组。
        words[SR_TOK_PTR], words[SR_TOK_PTR + 1] = self.int32(token_ptr), self.int32(token_ptr >> 32)
        words[SR_POS] = pos
        words[SR_MPOS : SR_MPOS + self.MPOS_WORDS] = mpos
        # 【注】采样计数器 = 已 launch 次数（64 位拆两半），种子同理；然后计数器加一。
        words[SR_RNG], words[SR_RNG + 1] = self.int32(self.steps), self.int32(self.steps >> 32)
        words[SR_SEED], words[SR_SEED + 1] = self.int32(self.seed), self.int32(self.seed >> 32)
        self.steps += 1
        words[SR_NTOK] = n_tok

        # 【注】填 GDN 步参数（gdn_t.cuh GdnStepWord）。gdn_words 是 words 的切片视图（写它就写到 record 的 SR_GDNT 段）。
        # 【注】英文注释：本块 T 个 token 的位置来自请求的 num_computed（GPU）；上一块已提交数来自 GPU（committed_ptr，否则 self.committed_count）；
        # 【注】每个 mamba 组的块表行；GS_FIRST = 没有记录（请求第一次 launch）；T = 1 走 direct 模式（K = 0，没东西可重放）。
        # (gdn_t.cuh GdnStepWord) this block's T tokens from the request's computed ones (device), the previous block's
        # committed count (device: committed_ptr, else self.committed_count), each mamba group's block-table row;
        # GS_FIRST: no record yet (the request's first launch); T = 1: direct (K = 0), nothing to replay
        gdn_words = words[SR_GDNT : SR_GDNT + GS_WORDS]
        # 【注】GS_T = T；GS_FIRST = 是否第一次；GS_PARITY = 本步写哪份记录（读 1 - parity 那份）。
        gdn_words[GS_T], gdn_words[GS_FIRST], gdn_words[GS_PARITY] = n_tok, int(gdnt_first), gdnt_parity
        # 【注】GS_BLOCK = vLLM 的 mamba 块大小（GDN 在块边界处把状态写回 vLLM 对应块的状态槽，用于前缀缓存）；
        # 【注】GS_CONV_OFF 恒为 0：GS_FIRST 时从 vLLM conv 槽的第 0 个条目开始读窗口。gdn_t.cuh 的注释说该值应为 "num_accepted - 1，prefill 后为 0"，
        # 【注】host 这里总填 0，即假定"请求重新开始"时 vLLM 槽里的窗口从条目 0 开始（prefill 之后成立；vLLM 自己的 verify 步之后是否成立取决于 vLLM align 模式的后处理，推测）。
        gdn_words[GS_BLOCK], gdn_words[GS_CONV_OFF] = self.block_size, 0
        # 【注】GS_DIRECT：T = 1（没有 draft 的普通 decode）时，这个 token 一定被提交，直接把状态推进写入运行态。
        gdn_words[GS_DIRECT] = int(n_tok == 1)
        # 【注】GS_C_HOST：direct 步或第一次 launch 时，上一块的已提交数 host 已知（都是 0，没有可重放的），填 1（= 1 + 0），
        # 【注】kernel 就不必从 GPU 再做一次依赖加载；否则填 0，kernel 从 GS_C_PTR 读。
        # the previous block's committed count is known on the host after a direct or a first step (nothing to replay);
        # else it comes from the device (GS_C_PTR)
        gdn_words[GS_C_HOST] = int(bool(gdn_words[GS_DIRECT]) or gdnt_first)
        # 【注】把 GDN 段按 int64 重新解释，以便直接写 64 位地址（GS_* 是 int32 下标，除以 2 得 int64 下标；这些下标都是偶数，8 字节对齐）。
        gdn_addresses = gdn_words.view(np.int64)
        # 【注】GS_C_PTR：上一块已提交数的地址。runner 传入的通常是上一步采样输出环槽里的 num_sampled（= 接受的 draft 数 + 1）。
        gdn_addresses[GS_C_PTR // 2] = committed_ptr if committed_ptr is not None else self.committed_count.data_ptr()
        # 【注】GS_POS_PTR：本块第一个位置 = num_computed_tokens.gpu[req_idx] 的地址（int32 元素，所以加 4 × req_idx 字节）。
        gdn_addresses[GS_POS_PTR // 2] = self.num_computed.data_ptr() + self.INT32_BYTES * req_idx
        # 【注】GS_BT：每个 mamba 组的块表行地址 = 块表基址 + 行步长（元素数）× 元素字节数 × 行号。
        for j, group in enumerate(self.mamba_groups):
            block_table = self.block_tables[group]
            gdn_addresses[GS_BT // 2 + j] = (
                block_table.data_ptr() + block_table.stride(0) * block_table.element_size() * req_idx
            )

        # 【注】全注意力需要的：设置 POS_ON_DEVICE 位，SR_POS_PTR 指向 num_computed[req_idx]，SR_ATT_BT 各组的块表行地址。
        # the position and the attention groups' block-table rows on the device
        words[SR_FLAGS] |= POS_ON_DEVICE
        # 【注】words[SR_POS_PTR:SR_SS] 共 16 个字，按 int64 看成 8 个地址：第 0 个是位置指针，第 1.. 个是各注意力组的块表行。
        addresses = words[SR_POS_PTR:SR_SS].view(np.int64)
        addresses[0] = self.num_computed.data_ptr() + self.INT32_BYTES * req_idx
        for group_index, group in enumerate(self.attn_groups):
            block_table = self.block_tables[group]
            addresses[1 + group_index] = (
                block_table.data_ptr() + block_table.stride(0) * block_table.element_size() * req_idx
            )

        # 【注】OP_BOOK：本步输入由 kernel 自己写（book_req 是请求行号），BK_ON = 1 打开。
        if book_req is not None:
            words[SR_BK + BK_REQ], words[SR_BK + BK_ON] = book_req, 1
        # 【注】OP_PREV / OP_BOOK 对上一步的收尾。prev_launch 来自 runner.py 的 take_pending：
        # 【注】slot（上一步的环槽）、T（上一步行数）、req（请求行）、out（是否要把输出写进 host 环）、post（是否要代做 post_update）、seq（标志序号）。
        if prev_launch is not None:  # (step.cuh BookWord BK_PREV) the previous launched step for OP_BOOK and OP_PREV
            # 【注】位段宽度检查：槽号 < 4（2 位）、T 在 2..8（4 位）、请求行 < 2^24（24 位）。
            assert (
                prev_launch["slot"] < RING
                and self.SPEC_MIN_ROWS <= prev_launch["T"] <= NT
                and prev_launch["req"] < 1 << (32 - PREV_REQ_SHIFT)
            )
            # 【注】OP_BOOK 只能代做"同一个请求"的 post_update（它是在给这个请求写新输入时顺便把上一步的结果并进去）。
            assert not prev_launch["post"] or prev_launch["req"] == book_req, (
                "OP_BOOK takes the post_update of its own request"
            )
            # 【注】按 step.cuh 的位布局打包 BK_PREV：bit0 out、bit1 post、bit2-3 槽、bit4-7 T、bit8-31 请求行；再转成有符号 int32。
            words[SR_BK + BK_PREV] = self.int32(
                PREV_OUT * prev_launch["out"]
                | PREV_POST * prev_launch["post"]
                | prev_launch["slot"] << PREV_SLOT_SHIFT
                | prev_launch["T"] << PREV_T_SHIFT
                | prev_launch["req"] << PREV_REQ_SHIFT
            )
            # 【注】BK_SEQ：OP_PREV 写完 host 环后存入 ss_flags[slot] 的值，host 等这个值出现。
            words[SR_BK + BK_SEQ] = self.int32(prev_launch["seq"])
        # 【注】kernel 内采样器的参数（spec_sample.cuh SsStepWord）：5 个地址、输出环槽号、top_p。
        # (spec_sample.cuh SsStepWord) the request's sampling inputs, this launch's ring slot
        if spec_inputs is not None:
            # 【注】sampler_words 是 SR_SS 段的切片；每个地址占 2 个字，按 int64 视图写入。
            sampler_words = words[SR_SS:REC_HDR]
            for word, key in SS_INPUTS.items():
                sampler_words[word : word + 2].view(np.int64)[0] = spec_inputs[key]
            # 【注】SS_SLOT = 本次 launch 的环槽：采样器把 sampled / num_sampled / num_rejected 写进 ss_ring 的这一槽。
            sampler_words[SS_SLOT] = slot
            # 【注】top_p 以 float32 的位模式写入 int32 字（同一内存按 float32 视图写）。非 0 即表示"本次在 kernel 内采样"。
            sampler_words[SS_TOP_P : SS_TOP_P + 1].view(np.float32)[0] = spec_inputs["top_p"]

        # 【注】发起 megakernel（megakernel.cu 的 mk_run）：
        # 【注】instrs / sm_off（每个 SM 指令表的起止）/ descs / counters / ctr_count（每个计数器每次 launch 的目标值）/ epoch（launch 代数，
        # 【注】很多缓冲区按 epoch 奇偶双缓冲）/ SM 数 / GPU record 地址 / 两个调试 trace 地址（0 = 关）/ record 头（pinned CPU 张量）/
        # 【注】draft 的 4 个参数。这是异步调用：kernel 进入当前 CUDA 流后立即返回，host 不等待。
        tensors = self.tensors
        torch.ops.pear_deploy_blackwell_nvfp4.run(
            tensors["instrs"],
            tensors["sm_off"],
            tensors["descs"],
            tensors["counters"],
            tensors["ctr_count"],
            tensors["epoch"],
            self.num_sms,
            self.record,
            0,  # (no trace buffers: the op's trace and strace)
            0,
            header,
            *self.draft_launch(draft_args, slot),
        )

        # 【注】有 spec_inputs 时返回本槽采样输出的 GPU 视图（之后包装成 vLLM 的 SamplerOutput）；否则返回 None，logits 在 self.logits[:T]。
        return self.spec_outputs(slot, n_tok) if spec_inputs is not None else None

    # 【注】==== build：构造整步的指令表（只在 __init__ 调一次）====
    # 【注】数据流：[OP_PREV, OP_BOOK] → [清零新块] → embedding → 每层（in_proj → 核心 → out/o_proj → 残差+RMSNorm → gate_up → down）
    # 【注】→ final RMSNorm + LM head → 投机采样器。每个 add_* 返回该 op 的完成计数器（以及描述符下标），后一个 op 以它作为依赖。
    def build(self, view: ModelView, device: torch.device) -> Schedule:
        """The schedule of the whole step."""
        schedule = Schedule(self.num_sms, device)
        # 【注】pre_at：下一个 GDN 层的"重放"指令插入位置（上一层 gate_up 之后）。重放只依赖重放记录和已提交数、不依赖本层输入，
        # 【注】所以可以提前排在上一层 MLP 中间执行（推测目的是与 MLP 重叠）。
        self.pre_at = None  # where the next GDN layer's replay instructions go: after the previous layer's gate_up
        # 【注】各 op 的描述符里记 GPU record 的地址（kernel 实际读 rec_sh 中的头）。
        record_ptr = self.record.data_ptr()
        hidden_size = K_NORM
        layers = view.layers

        # 【注】OP_PREV（放在最后一个 SM 的第一条）和 OP_BOOK（放在 SM 0 的第一条），本步最先执行。
        # the previous launched step's outputs, then the step's inputs first (launch(prev_launch=..., book_req=...))
        if self.has_book_op:
            schedule.add_prev(
                rec=record_ptr, ring=self.ss_ring, host=self.ss_host, flags=self.ss_flags, post=self.post_tensors
            )
            schedule.add_book(rec=record_ptr, ring=self.ss_ring, **view.book_tensors)

        # 【注】新分配 KV 块的清零（模仿 vLLM 的 KVBlockZeroer）：本 host 从不填 SR_NZERO（恒为 0），
        # 【注】所以这条 op 实际不清任何块——新块已在 runner.update_requests 里由 vLLM 清零（见 runner.py 的英文注释）。
        # 【注】zero_ctr 仍作为注意力 op 的依赖传入。
        # newly allocated blocks: vLLM's KVBlockZeroer segments (attention layers), zeroed by the step itself
        zero_ctr = None
        if view.zero_meta is not None:
            meta = view.zero_meta
            zero_ctr = schedule.add_zero(seg_addrs=meta[0], seg_strides=meta[1], seg_pages=meta[2], rec=record_ptr)

        # 【注】embedding 输出缓冲 [NT, 5120] bf16；embedding op（SM 0）按 record 里的 token 查表。
        embeddings = torch.zeros(NT, hidden_size, dtype=torch.bfloat16, device=device)
        embed_ctr = schedule.add_embed(table=view.embed, out=embeddings, rec=record_ptr)
        # 【注】第 0 层的输入投影（前处理 NORM_IN：对 embedding 做输入 RMSNorm）。
        dep, in_proj_outputs = self.in_proj(
            schedule, layers[0], dep=embed_ctr, pro=dict(pro=Pro.NORM_IN, in0=embeddings)
        )
        residual = embeddings
        # 【注】schedule.keep：保存所有被描述符引用的张量，防止被 Python 回收（描述符里只有裸地址）。
        schedule.keep.append(embeddings)

        # 【注】finisher_x：shared-B 机制中上一个 finisher 产出的 x 副本，作为下一个 finisher 的残差输入（细节见 schedule.py 的 link_shared_b）。
        finisher_x = None  # (shared B) the previous finisher's x copies: the next finisher's residual (link_shared_b)
        # 【注】逐层：先建核心（注意力或 GDN），得到其输出投影（o_proj / out_proj）的计数器和描述符。
        for i, layer in enumerate(layers):
            if isinstance(layer.core, AttentionCore):
                out_proj_ctr, out_proj_desc = self.attention(
                    schedule, layer, dep, in_proj_outputs, record_ptr, zero_ctr
                )
            else:
                out_proj_ctr, out_proj_desc = self.gdn(schedule, layer, dep, in_proj_outputs, record_ptr, device)

            # 【注】注意力后的残差相加 + RMSNorm，然后 MLP。post_attention_residual 是 fp32 的 h = o + resid（数值约定见类注释）。
            # the post-attention residual add + RMSNorm, the MLP
            post_norm, gate_up, down = layer.post_norm, layer.gate_up, layer.down
            post_attention_residual = torch.zeros(NT, hidden_size, dtype=torch.float32, device=device)
            schedule.keep.append(post_attention_residual)
            # 【注】gate_up（NVFP4，[gate; up] 成对的行）：前处理 NORM_RESID = 读 out_proj 的输出 + 残差 → RMSNorm → 量化；
            # 【注】x_out 写出 fp32 残差 h；res_bf16 表示输入残差是 bf16；act_gs 表示 epilogue 直接产出 down 的 NVFP4 输入（SiLU(gate)×up 量化）。
            gate_up_ctr, gate_up_desc = schedule.add_gemv(
                w=gate_up.weight,
                kind=Kind.NVFP4,
                K=hidden_size,
                dep=out_proj_ctr,
                sf=gate_up.block_scales,
                alpha=gate_up.alpha,
                gs=gate_up.input_global_scale_inv,
                eps=post_norm.eps,
                pro=Pro.NORM_RESID,
                src=out_proj_desc,
                nw=post_norm.weight,
                x_out=post_attention_residual,
                res_in=residual,
                res_bf16=True,
                act_gs=down.input_global_scale_inv,
            )
            # 【注】英文注释：o_proj / out_proj 的 finisher 构建 gate_up 的 B 操作数（把残差+norm 的结果直接发布给下一个 GEMV，省一次往返）。
            # o_proj / out_proj's finishers build gate_up's B (the residual: the previous down's x copies)
            finisher_x = schedule.link_shared_b(
                out_proj_desc, gate_up_desc, rin=finisher_x, ssq_prev=schedule.shared_b_last_ssq
            )
            schedule.shared_b_consumer(gate_up_desc)
            # 【注】记下当前各 SM 的指令位置：下一个 GDN 层的重放指令插在这里（gate_up 之后）。
            self.pre_at = schedule.mark()
            # 【注】down 投影（NVFP4，K = 字节数 × 2，因为每字节两个 e2m1）：前处理 ACT 直接读 gate_up epilogue 产出的激活；
            # 【注】val / fin 表示其输出走"已验证的交接 + shared B"路径，供下一层的 RMSNorm 前处理消费。
            down_ctr, down_desc = schedule.add_gemv(
                w=down.weight,
                kind=Kind.NVFP4,
                K=down.weight.shape[1] * 2,  # (two e2m1 values a byte)
                dep=gate_up_ctr,
                sf=down.block_scales,
                alpha=down.alpha,
                gs=down.input_global_scale_inv,
                pro=Pro.ACT,
                src=gate_up_desc,
                in0=schedule.acc[gate_up_desc]["act"],
                is_exact=True,
                val=True,
                fin=True,
            )

            # 【注】还有下一层：分配下一层的残差 r_out（bf16），若下一层是 aux 层，把这个残差也记给 draft。
            if i + 1 < len(layers):
                residual = torch.zeros(NT, hidden_size, dtype=torch.bfloat16, device=device)
                schedule.keep.append(residual)
                if i + 1 in view.aux_layers:  # (the residual stream before layer i + 1: its in_proj prologue's r_out)
                    self.aux.append(residual)
                # 【注】下一层的输入投影：前处理 NORM_RESID 读 down 的输出 + fp32 残差 h，写出 bf16 残差 r_out 并做输入 RMSNorm。
                dep, in_proj_outputs = self.in_proj(
                    schedule,
                    layers[i + 1],
                    dep=down_ctr,
                    pro=dict(pro=Pro.NORM_RESID, src=down_desc, res_in=post_attention_residual, r_out=residual),
                )
                next_is_attn = isinstance(layers[i + 1].core, AttentionCore)
                # 【注】英文注释：down 的 finisher 构建下一层 in_qkv / qkv 的 B 操作数（GDN 层额外给 in_proj_ba 一份 bf16 的 x_n）；
                # 【注】aux 层时由 finisher 直接把残差行写给 draft，draft 等的是它们的计数而不是 in_proj 的。
                # down's finishers build the next layer's in_qkv / qkv B (+ bf16(x_n) for in_proj_ba)
                # (an aux layer: the consumer's prologue writes no r_out: the finishers write the draft's residual rows,
                # and the draft waits for their count instead of in_proj's)
                finisher_x = schedule.link_shared_b(
                    down_desc,
                    in_proj_outputs[0],
                    rin=finisher_x,
                    xn=not next_is_attn,
                    aux=residual if i + 1 in view.aux_layers else None,
                    ssq_prev=schedule.shared_b_last_ssq,
                    ba_w=None if next_is_attn else in_proj_outputs[2],
                )
                schedule.shared_b_consumer(in_proj_outputs[0])
                # 【注】GDN 层的 in_proj_z 与 in_proj_qkv 共用同一个 B 操作数（"twin"）。
                if not next_is_attn:  # (in_proj_z: in_proj_qkv's twin, staged from the same B by its prologue)
                    schedule.shared_b_twin(in_proj_outputs[1], in_proj_outputs[0])
                # 【注】aux 层：记下 draft_rows_ctr，draft 的 fc 等待这个计数器（构造函数里 attach_draft 会用到 self.aux_ctr）。
                if i + 1 in view.aux_layers:  # (its counter releases the residual slices: the draft's fc waits on it)
                    self.aux_ctr = schedule.draft_rows_ctr

        # 【注】最后：final RMSNorm + LM head（NVFP4）写出 logits [NT, vocab]；然后投机采样器（OP_SS_A/B/C 三个阶段，
        # 【注】分布在所有 SM 的前处理 warp 上），结果写进 ss_ring 的 SS_SLOT 槽。sampler_ctr 是它最后一个阶段的计数器（draft 会等它）。
        # the final RMSNorm + the LM head, the sampler
        final_norm, lm_head = view.final_norm, view.lm_head
        lm_head_ctr, lm_head_desc = schedule.add_gemv(
            w=lm_head.weight,
            kind=Kind.NVFP4,
            K=hidden_size,
            dep=down_ctr,
            sf=lm_head.block_scales,
            alpha=lm_head.alpha,
            gs=lm_head.input_global_scale_inv,
            eps=final_norm.eps,
            pro=Pro.NORM_RESID,
            src=down_desc,
            nw=final_norm.weight,
            res_in=post_attention_residual,
            logits=self.logits.view(-1),
        )
        # the last down's finishers build the LM head's B
        schedule.link_shared_b(down_desc, lm_head_desc, rin=finisher_x, xs=False, ssq_prev=schedule.shared_b_last_ssq)
        schedule.shared_b_consumer(lm_head_desc)
        self.sampler_ctr = schedule.add_spec_sample(
            lm_ctr=lm_head_ctr, logits=self.logits, ring=self.ss_ring, rec=record_ptr
        )
        schedule.keep += [self.record, self.logits]

        return schedule

    # 【注】in_proj：一层的输入 RMSNorm + 输入投影；返回 (依赖计数器, [描述符...])。
    # 【注】注意力层：一个 FP8 qkv GEMV。GDN 层分两种情况见下。
    def in_proj(self, schedule: Schedule, layer: Layer, *, dep: int, pro: dict) -> tuple[int, list]:
        """Layer `layer`'s input RMSNorm + projections (FP8 qkv / qkvz, bf16 ba); returns (dependency, [desc, ...])."""
        in_norm = layer.in_norm
        gemv_args = dict(eps=in_norm.eps, nw=in_norm.weight, K=K_NORM, is_aligned=True, **pro)
        if isinstance(layer.core, AttentionCore):
            qkv = layer.core.qkv
            proj_ctr, proj_desc = schedule.add_gemv(
                w=qkv.weight, kind=Kind.FP8, dep=dep, alpha=qkv.alpha, gs=qkv.input_scale, **gemv_args
            )
            return proj_ctr, [proj_desc]

        # 【注】GDN 层的输入投影：in_proj_qkvz（FP8）+ in_proj_ba（bf16）。
        core = layer.core
        qkvz, ba_weight = core.in_proj, core.ba_weight
        # 【注】第 0 层（输入是 embedding，前处理 NORM_IN）：qkvz 和 ba 各一个普通 GEMV op，核心读两者的输出。
        if pro["pro"] == Pro.NORM_IN:
            # the first layer, on the embedding: in_proj_qkvz and in_proj_ba as ops (the core reads both outputs)
            proj_ctr, proj_desc = schedule.add_gemv(
                w=qkvz.weight, kind=Kind.FP8, dep=dep, alpha=qkvz.alpha, gs=qkvz.input_scale, **gemv_args
            )
            gemv_args.pop("is_aligned")
            # 【注】bf16 权重按字节视图传入（每行 2 × K 字节）。
            ba_bytes = ba_weight.view(torch.uint8).view(ba_weight.shape[0], -1)
            ba_ctr, ba_desc = schedule.add_gemv(
                w=ba_bytes, kind=Kind.BF16, dep=dep, alpha=1.0, gs=1.0, is_exact=True, **gemv_args
            )
            # 【注】返回 ba 的计数器作为依赖：它在每个 SM 上都在 qkvz 之后完成，等它就等于两者都完成。
            return ba_ctr, [proj_desc, ba_desc]  # ba_ctr completes after proj_ctr on every SM

        # 【注】后续层：in_proj_qkv（只含 q、k、v 行，核心要读）把每个 K 分段的部分和以"带标签的字"发布给 GDN 核心轮询（has_ll_parts），
        # 【注】其前处理留下归一化输入给核心自己算 b / a；随后 in_proj_z（z 行，48 × 128）在同一个 B 操作数上算（COPY_B），
        # 【注】输出为带标签字（has_ll_out），out_proj 的门控 RMSNorm 轮询它作为门 z。
        # in_proj_qkv (the rows the core reads; its sums as tagged words per K part, its prologue leaving the normed
        # input for the core's b / a), then in_proj_z on the same B operand: the out_proj polls its outputs as the gate
        # 【注】z 的行数 = 48 个 value 头 × 128；qkvz 权重的最后 z_rows 行是 z，前面是 conv 通道（q、k、v）。
        z_rows = GDN_HV * GDN_V
        qkvz_weight = qkvz.weight
        assert qkvz_weight.shape[0] == core.conv_weight.shape[0] + z_rows
        proj_ctr, proj_desc = schedule.add_gemv(
            w=qkvz_weight[:-z_rows],
            kind=Kind.FP8,
            dep=dep,
            alpha=qkvz.alpha,
            gs=qkvz.input_scale,
            has_ll_parts=True,
            **gemv_args,
        )
        _, z_desc = schedule.add_gemv(
            w=qkvz_weight[-z_rows:],
            kind=Kind.FP8,
            K=K_NORM,
            dep=NO_CTR,
            alpha=qkvz.alpha,
            gs=qkvz.input_scale,
            pro=Pro.COPY_B,
            is_exact=True,
            balance=proj_desc,
            has_ll_out=True,
        )

        # 【注】返回 [qkv 描述符, z 描述符, ba 权重]：后续层的 b / a 由核心自己用 ba 权重算。
        return proj_ctr, [proj_desc, z_desc, ba_weight]

    # 【注】attention：全注意力层的核心（OP_ATTN 系列：q/k norm、M-RoPE、写 KV cache、分页注意力、combine、门控）和 o_proj。
    # 【注】返回 o_proj 的 (计数器, 描述符)。
    def attention(
        self, schedule: Schedule, layer: Layer, dep: int, in_proj_outputs: list, record_ptr: int, zero_ctr: int | None
    ) -> tuple[int, int]:
        """A full-attention layer's core and o_proj; returns the o_proj's (counter, desc)."""
        core = layer.core
        kv_cache = core.kv_cache
        assert isinstance(kv_cache, torch.Tensor) and kv_cache.dtype == torch.bfloat16 and kv_cache.dim() == 4, (
            "a bf16 HND KV cache"
        )
        # 【注】vLLM 的块大小必须是 kernel 页（64 token）的整数倍：一个 vLLM 块（"manager block"）= kb_per_mb 个 kernel 块。
        assert self.block_size % kv_cache.shape[2] == 0
        o_proj = core.o_proj

        # 【注】注意力 op：在记录里读位置和块表（SR_POS_PTR、SR_ATT_BT[att_group]），att_group 是该层组在 attn_groups 中的下标。
        combine_ctr = schedule.add_attn(
            dep=dep,
            src=in_proj_outputs[0],
            kv_cache=kv_cache,
            kb_per_mb=self.block_size // kv_cache.shape[2],
            q_norm_w=core.q_norm,
            k_norm_w=core.k_norm,
            cos_sin=core.cos_sin,
            rec=record_ptr,
            scale=core.scale,
            eps=core.eps,
            sections=MROPE_SECTIONS,
            zero_ctr=zero_ctr,
            o_s_in=o_proj.input_scale,
            att_group=self.attn_groups.index(core.group),
        )

        # 【注】英文注释：combine 阶段发布带门控的 FP8 操作数，o_proj 用 PRO_ACT 直接读。
        # the combine publishes the gated FP8 operand
        return schedule.add_gemv(
            w=o_proj.weight,
            kind=Kind.FP8,
            K=o_proj.weight.shape[1],
            dep=combine_ctr,
            alpha=o_proj.alpha,
            gs=o_proj.input_scale,
            pro=Pro.ACT,
            in0=schedule.act_of_ctr[combine_ctr],
            is_exact=True,
            val=True,
            fin=True,
        )

    # 【注】gdn：一层 Gated DeltaNet 的核心（OP_GDNT）和 out_proj，返回 out_proj 的 (计数器, 描述符)。
    def gdn(
        self, schedule: Schedule, layer: Layer, dep: int, in_proj_outputs: list, record_ptr: int, device: torch.device
    ) -> tuple[int, int]:
        """A Gated DeltaNet layer's core (OP_GDNT) and out_proj; returns the out_proj's (counter, desc)."""
        core = layer.core
        conv_state, ssm_state = core.conv_state, core.ssm_state
        conv_dim = core.conv_weight.shape[0]
        # 【注】状态格式检查：conv_state bf16、ssm_state fp32 四维 [槽][头][v][k]。
        assert conv_state.dtype == torch.bfloat16 and ssm_state.dtype == torch.float32 and ssm_state.dim() == 4
        # 【注】英文注释：conv 状态是 (state_len, dim) 布局（SD）：先是窗口的 3 个条目，有 draft 时后面每个投机 token 再一个条目。
        # the (state_len, dim) conv state (SD): the window's 3 entries, then (with a draft) one per speculative token
        assert conv_state.shape[1] >= GDN_CONV_TAPS and conv_state.shape[2] == conv_dim, (
            "the (state_len, dim) conv state"
        )
        assert conv_state.stride(1) == conv_dim and conv_state.stride(2) == 1
        assert ssm_state[0].is_contiguous(), "a slot's recurrent state [heads][v][k]"

        # 【注】core_output：核心输出 [NT, 48 × 128] bf16；tagged_output：同样内容的"带标签字"版本（每个 int64 = 一对 bf16 + 标签），
        # 【注】消费者轮询标签判断数据是否属于本次 launch。
        core_output = torch.zeros(NT, GDN_HV * GDN_V, dtype=torch.bfloat16, device=device)
        # the core's output as tagged words (gdn_t.cuh ll: a bf16 pair each)
        tagged_output = torch.zeros(NT, GDN_HV * GDN_V // 2, dtype=torch.int64, device=device)
        # 【注】in_proj_outputs 长度为 2 说明是第 0 层（见 in_proj 的返回值）。
        # (the first layer: b / a and the qkvz sums from ops; the later ones: see in_proj)
        is_first = len(in_proj_outputs) == 2
        # 【注】本层 mamba 组在 self.mamba_groups 中的下标：kernel 用它选 GS_BT 中的哪一个块表行。
        group = self.mamba_groups.index(core.group)
        # 【注】b / a 门控来源：第 0 层来自 in_proj_ba op 的输出；后续层由核心自己用 ba 权重和 qkv 前处理留在共享内存的数据计算。
        # b / a: layer 0's in_proj_ba op; the later layers' from in_proj_qkv's prologue (its sums in smem)
        ba_source = dict(src_ba=in_proj_outputs[1]) if is_first else dict(ba_w=in_proj_outputs[2], reads_src_words=True)
        out_proj = core.out_proj
        # 【注】running_state：本层的运行态 SSM 状态 [48, 128, 128] fp32（"已提交 token 之后的状态"），由 kernel 持有和更新，
        # 【注】不在 vLLM 的状态槽里——这就是为什么 launch 的步不需要 vLLM 的 postprocess_state 去搬状态（见 runner.py）。
        # 【注】replay_record：两份重放记录（按 GS_PARITY 交替），每份 GDNT_REC_BYTES 字节。
        running_state = torch.zeros(GDN_HV, GDN_V, GDN_K, dtype=torch.float32, device=device)
        replay_record = torch.zeros(2, GDNT_REC_BYTES, dtype=torch.uint8, device=device)

        # 【注】英文注释：out_proj 的门控 RMSNorm 在核心的输出阶段完成，写出 out_proj 的 FP8 操作数；
        # 【注】按 launch 奇偶有 2 份，未写时为 0xFF，out_proj 不设依赖而是轮询仍为 0xFF 的字节；门 z 来自 in_proj_z 的带标签字（第 0 层来自 qkvz 的输出）。
        # out_proj's gated RMSNorm in the core's output phase (GT_GNORM) writes out_proj's FP8 operand, 2 copies by
        # launch parity at 0xFF until written (no code is 0xFF), which out_proj copies (PRO_ACT) without a dependency,
        # re-polling the bytes still 0xFF; the gate z from in_proj_z's tagged words (layer 0: the qkvz sums)
        out_proj_operand = torch.full((2, GDN_HV * CHUNK_B), self.ACT_SENTINEL, dtype=torch.uint8, device=device)
        z_words = None if is_first else schedule.acc[in_proj_outputs[1]]["llw"]
        # 【注】ssx：各头的平方和片段在工作项之间交换，用于门控 RMSNorm。
        # (ssx: the heads' partial sums of squares, exchanged)
        gated_norm = dict(
            act=out_proj_operand,
            act_stride=GDN_HV * CHUNK_B,
            nw=core.norm.weight,
            eps=core.norm.eps,
            s_in=out_proj.input_scale,
            ssx=torch.zeros(GDN_HV * self.GDN_HEAD_ITEMS * NT, dtype=torch.int64, device=device),
            zw=z_words,
            zrs=0 if z_words is None else z_words.numel() // NT,
        )
        # 【注】OP_GDNT：step 参数地址 = GPU record 地址 + 4 × SR_GDNT（kernel 实际读 rec_sh[SR_GDNT + w]，见 gdn_t.cuh 的 gt_word）。
        # 【注】pre_at：后续层的重放指令放在上一层 gate_up 之后。
        schedule.add_gdn_t(
            dep=dep,
            conv_w=core.conv_weight,
            conv_state=conv_state,
            ssm_state=ssm_state,
            a_log=core.a_log,
            dt_bias=core.dt_bias,
            out=core_output,
            ll=tagged_output,
            scale=core.scale,
            src_qkvz=in_proj_outputs[0],
            run=running_state,
            rec=replay_record,
            step=record_ptr + self.INT32_BYTES * SR_GDNT,
            group=group,
            gnorm=gated_norm,
            pre_at=None if is_first else self.pre_at,
            **ba_source,
        )

        # 【注】out_proj（FP8）：dep = NO_CTR（不等计数器），靠轮询 0xFF 哨兵判断操作数就绪。
        out_proj_ctr, out_proj_desc = schedule.add_gemv(
            w=out_proj.weight,
            kind=Kind.FP8,
            K=out_proj.weight.shape[1],
            dep=NO_CTR,
            alpha=out_proj.alpha,
            gs=out_proj.input_scale,
            pro=Pro.ACT,
            in0=out_proj_operand,
            act_stride=GDN_HV * CHUNK_B,
            is_exact=True,
            val=True,
            fin=True,
        )
        # 【注】gn_out：登记"操作数由门控 norm 产生"的 out_proj，finalize 的标记阶段会用到。
        schedule.gn_out.add(out_proj_desc)

        return out_proj_ctr, out_proj_desc

    # 【注】draft_launch：组装 mk_run 最后 4 个参数（megakernel.cu 的 MKArgs）：
    # 【注】draft 参数块 DkArgs 的 GPU 地址（0 = 本次不跑 draft）、每个 SM 第一条 draft 指令的下标表、采样器计数器、最后一个 aux 层的计数器。
    def draft_launch(self, draft_args: Callable[[int], int] | None, slot: int) -> tuple[int, int, int, int]:
        """The launch's draft arguments (megakernel.cu MKArgs): the DkArgs address (0: no draft in the launch), the SMs'
        first draft instructions, the sampler's and the last aux layer's counters."""
        # 【注】draft_args(slot) 由 runner.py 提供（ProposalLaunch.hosted_args），按环槽缓存参数块：draft 要读该槽的采样结果作为锚点。
        # draft_args(slot): the device address of the draft's arguments for the sampler outputs of ring slot `slot`
        args_ptr = draft_args(slot) if draft_args is not None else 0

        return args_ptr, self.tensors["sm_draft"].data_ptr(), self.sampler_ctr, self.aux_ctr

    # 【注】spec_outputs：本槽采样输出的 GPU 视图：sampled [1, T] int64，num_sampled / num_rejected 各 [1] int32。
    # 【注】num_sampled = 本步实际产出的 token 数（接受的 draft 数 + 1）；num_rejected = 被拒的 draft 数。
    def spec_outputs(self, slot: int, T: int) -> tuple[torch.Tensor, ...]:
        """The spec sampler's outputs of a T-row step in ring slot `slot`: sampled [1, T] int64, num_sampled /
        num_rejected [1] int32."""
        ring = self.ss_ring

        return (
            ring["sampled"][slot, :T].view(1, T),
            ring["num_sampled"][slot : slot + 1],
            ring["num_rejected"][slot : slot + 1],
        )

    # 【注】spec_ring：在 GPU 上分配采样输出环：RING 个槽，每槽 NT 行。
    @staticmethod
    def spec_ring(device: torch.device) -> dict[str, torch.Tensor]:
        """The spec sampler's outputs per ring slot (schedule.py SS_RING: NT rows each)."""
        return dict(
            sampled=torch.zeros(RING, NT, dtype=torch.int64, device=device),
            num_sampled=torch.zeros(RING, dtype=torch.int32, device=device),
            num_rejected=torch.zeros(RING, dtype=torch.int32, device=device),
        )

    # 【注】int32：取 x 的低 32 位并解释为有符号 int32（两补码）：先 & 0xFFFFFFFF，再用 ^0x80000000 − 0x80000000 做符号扩展。
    # 【注】例如 0xFFFFFFFF → -1。numpy 的 int32 数组不接受超出范围的 Python int，所以要先转。
    @staticmethod
    def int32(x: int) -> int:
        """The int32 with the low 32 bits of x."""
        return ((x & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
