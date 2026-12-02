# 【注】本文件：vLLM 侧的 GDN 层与注意力后端替身（在 gpu_backend.py 中以 out-of-tree 方式注册替换 vLLM 的实现）。
# 【注】megakernel 只负责一次一个请求的解码 / verify 步；prefill 等步仍由 vLLM 自己执行，用的就是这里的类。
# 【注】它们不改变数学结果：只是在"纯 prefill 且每条序列都接续已有状态"的步里，用更少的 host 端工作调用与 vLLM 相同的 kernel
# 【注】（causal_conv1d → fused_post_conv_prep → FlashInfer 的 chunk_gated_delta_rule → gated RMSNorm），输出与状态逐位相同。
# 【注】chunk（分块）形式：prefill 时 token 很多，GDN 把序列切成 chunk，块内用矩阵乘并行、块间传递状态，与 gdn_t.cuh 的并行形式同理。
from __future__ import annotations

import copy
import functools
import math
from typing import TYPE_CHECKING, Any

import torch
from flashinfer.gdn_kernels.blackwell.gdn_prefill import chunk_gated_delta_rule_sm100
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block, layer_norm_fwd_kernel
from vllm.triton_utils import triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend, GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

if TYPE_CHECKING:  # annotations only
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata


# 【注】DeployGDNAttention：继承 vLLM 的 Qwen GDN 层，只替换 prefill 时的核心计算（"lean path"）。
class DeployGDNAttention(QwenGatedDeltaNetAttention):
    """vLLM's Qwen Gated DeltaNet layer whose prefill core runs vLLM's kernels with less host work (registered out of
    tree in its place)."""

    # 【注】类变量：is_warmed_up 是进程级标志（FlashInfer 的 CuTe DSL kernel 每个进程 JIT 一次）。
    # the prefill core runs outside the piecewise CUDA graphs, once per layer and prefill step: the lean path runs the
    # same kernels in the same order on the same inputs as vLLM's, to bitwise equal outputs and states
    is_warmed_up = False  # FlashInfer's state_indices variant compiled in this process
    WARM_TOKENS = 64  # tokens of the warm-up call that compiles FlashInfer's state_indices variant of its kernel
    # vLLM's layer_norm_fwd tile configuration: one warp per 256 values of a group, at most 8
    NORM_VALUES_PER_WARP = 256
    NORM_MAX_WARPS = 8

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # the lean path runs FlashInfer's core: with another prefill backend every call is vLLM's
        # 【注】只有 vLLM 选择的 prefill 后端是 FlashInfer 时才走 lean path，否则全部交给父类。
        self.is_lean = self.gdn_prefill_backend == "flashinfer"
        # 【注】gated norm 必须是按头做（group_size 等于 head_v_dim 或不分组），下面手动调用的 norm kernel 依赖这一点。
        assert self.norm.group_size in (None, self.head_v_dim), "the gated norm per head"

    # 【注】输入：mixed_qkvz = in_proj_qkvz 的输出（q、k、v、z 拼在一行），ba = in_proj_ba 的输出（b、a 拼在一行），
    # 【注】core_attn_out：要写入的核心输出（gated norm 之后）。返回 None，结果原地写入。
    def _forward_core_fused_norm_packed(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        if not self.is_lean:
            return super()._forward_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out)

        # 【注】attn_metadata 为 None：vLLM 的 warm-up / profile 运行；先走父类，再借机编译 FlashInfer 的 state_indices 版本。
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:  # vLLM's warm-up and profile runs
            super()._forward_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out)
            if not DeployGDNAttention.is_warmed_up:
                self.warm(mixed_qkvz)
                DeployGDNAttention.is_warmed_up = True
            return

        # 【注】按层名取本层所属 group 的元数据；以下任一情况回退父类：有 decode、有投机解码 token、或有序列没有已缓存的状态。
        attn_metadata = attn_metadata[self.prefix]
        if (
            attn_metadata.num_prefills == 0
            or attn_metadata.num_decodes != 0
            or attn_metadata.spec_sequence_masks is not None
            or not attn_metadata.pear_has_state
        ):
            return super()._forward_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out)

        # 【注】z 不复制：直接用 mixed_qkvz 中按行跨步的视图（vLLM 的路径会做连续化拷贝）。
        # a, b and the gate z as row-strided views of the projections (vLLM's path makes contiguous copies)
        num_tokens = attn_metadata.num_actual_tokens
        qkv_size, conv_weight, norm_weight = self.prefill_weights
        mixed_qkv = mixed_qkvz[:num_tokens, :qkv_size]
        z = mixed_qkvz[:num_tokens, qkv_size:]
        b, a = ba[:num_tokens].chunk(2, dim=-1)
        # 【注】kv_cache[0] 是 conv 状态（转置成 [槽][dim][len]），kv_cache[1] 是 SSM 递推状态 [槽][HV][V][K]。
        conv_state, ssm_state = self.kv_cache[0].transpose(-1, -2), self.kv_cache[1]

        # 【注】短卷积：宽 4 的因果 conv1d + 激活（SiLU），按 cache_indices 从 conv 状态池读初始窗口并写回新窗口；
        # 【注】输入转置成 [dim, tokens]。
        conv_output = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_weight,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=attn_metadata.has_initial_state,
            cache_indices=attn_metadata.non_spec_state_indices_tensor,
            query_start_loc=attn_metadata.non_spec_query_start_loc,
            metadata=attn_metadata,
        ).transpose(0, 1)
        # 【注】卷积之后的准备：拆出 q、k、v，对 q、k 做 L2 归一化，由 a、b 算出 g（对数衰减）与 beta = sigmoid(b)。
        # 【注】output_g_exp=False：返回的是 g 本身，下面传给 FlashInfer 时再取 exp。
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv_output,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=self.num_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )

        # 【注】FlashInfer 直接按 state_indices 读写本层状态池（vLLM 的做法是 gather 出副本 → 清零 → 跑 kernel → scatter 回去），输出也原地写。
        # FlashInfer reads each sequence's state from, and writes it to, the layer's state pool through the prefill
        # state indices (vLLM: gather -> zero -> kernel -> scatter of packed copies), its output in place
        core_output = core_attn_out[:num_tokens]
        # 【注】FlashInfer 的 SM100 chunked gated delta rule：参数依次是 q、k、v、exp(g)、beta、输出、序列起点、初始状态池、
        # 【注】最终状态池（同一个张量，原地更新）、scale = K^-0.5，以及每条序列在池中的行号。
        chunk_gated_delta_rule_sm100(
            q,
            k,
            v,
            torch.exp(g),
            beta,
            core_output,
            attn_metadata.pear_cu_seqlens,
            ssm_state,
            ssm_state,
            1.0 / math.sqrt(self.head_k_dim),
            state_indices=attn_metadata.pear_state_indices,
        )

        # 【注】gated RMSNorm：对每个头的 o 做 RMSNorm，再乘 z 经激活后的门（与 gdn_t.cuh 的 GT_GNORM 同一公式），原地写回。
        # the gated RMS norm per head, in place: vLLM's kernel with vLLM's tile config (rows per program from its
        # [tokens * heads, dim] view), here over [tokens, heads * dim] rows in groups of dim with the row-strided z
        output_rows = core_output.view(num_tokens, -1)
        num_heads, head_dim = core_output.shape[1], core_output.shape[2]
        # 【注】rows_per_block 按 vLLM 的 [tokens×heads, dim] 视图来算，保证与 vLLM 选同样的 tile 配置（因而逐位相同）。
        rows_per_block = calc_rows_per_block(num_tokens * num_heads, core_output.device)
        rstd = torch.empty(num_heads * num_tokens, dtype=torch.float32, device=core_output.device)
        block_n = triton.next_power_of_2(head_dim)
        # 【注】Triton kernel 的网格：(token 分块数, 头数)；每个程序处理 rows_per_block 个 token 的一个头。
        # 【注】参数依次为：输入 x、输出 y（同一块内存，原地）、norm 权重、bias、门 z、均值缓冲（RMSNorm 不需要，传 None）、rstd 缓冲、x/y/z 的行距、行数、每组维数、eps；
        # 【注】HAS_Z=True 表示乘门 z，IS_RMS_NORM=True 表示 RMSNorm（不减均值），num_warps 与 vLLM 的选法相同。
        layer_norm_fwd_kernel[(triton.cdiv(num_tokens, rows_per_block), num_heads)](
            output_rows,
            output_rows,
            norm_weight,
            self.norm.bias,
            z,
            None,
            rstd,
            output_rows.stride(0),
            output_rows.stride(0),
            z.stride(0),
            num_tokens,
            head_dim,
            self.norm.eps,
            BLOCK_N=block_n,
            ROWS_PER_BLOCK=rows_per_block,
            HAS_BIAS=self.norm.bias is not None,
            HAS_Z=True,
            NORM_BEFORE_GATE=self.norm.norm_before_gate,
            IS_RMS_NORM=True,
            num_warps=min(max(block_n // self.NORM_VALUES_PER_WARP, 1), self.NORM_MAX_WARPS),
            ACTIVATION=self.norm.activation,
        )

    # 【注】warm：用全零输入跑一次，以触发 FlashInfer kernel 的 JIT 编译；不关心结果。
    def warm(self, activations: torch.Tensor) -> None:
        """Compile FlashInfer's state_indices variant of its kernel (a CuTe DSL JIT per process) in vLLM's warm-up."""
        # 【注】q、k、v 全零，g（这里同时充当 exp(g) 与 beta）全 1：只为编译，数值无意义。
        q = torch.zeros(
            self.WARM_TOKENS, self.num_k_heads, self.head_k_dim, dtype=activations.dtype, device=activations.device
        )
        v = torch.zeros(
            self.WARM_TOKENS, self.num_v_heads, self.head_v_dim, dtype=activations.dtype, device=activations.device
        )
        g = torch.ones(self.WARM_TOKENS, self.num_v_heads, dtype=torch.float32, device=activations.device)

        # a pool of two rows of the layer's state dtype, the warm-up's sequence on row 1: vLLM's profile run has not
        # allocated the layer's state pool yet
        # 【注】只有两行的临时状态池（vLLM 的 profile 运行时本层状态池还没分配）；序列放在第 1 行，state_indices = [1]。
        pool = torch.zeros(
            2,
            self.num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            dtype=self.get_state_dtype()[1],
            device=activations.device,
        )
        cu_seqlens = torch.tensor([0, self.WARM_TOKENS], dtype=torch.int32, device=activations.device)

        # 【注】调用方式与正式路径相同（带 state_indices），从而编译出同一个 kernel 变体。
        chunk_gated_delta_rule_sm100(
            q,
            torch.zeros_like(q),
            v,
            g,
            g.clone(),
            torch.empty_like(v),
            cu_seqlens,
            pool,
            pool,
            1.0 / math.sqrt(self.head_k_dim),
            state_indices=torch.ones(1, dtype=torch.int32, device=activations.device),
        )

    # 【注】prefill_weights 只算一次并缓存：qkv 通道数、卷积权重 [通道, 宽度]、按头重复的 norm 权重。
    # cached: the served weights are never updated in place
    @functools.cached_property
    def prefill_weights(self) -> tuple[int, torch.Tensor, torch.Tensor]:
        """The qkv channels, the conv weight [channels, width] and the norm weight repeated per head."""
        conv_weight = self.conv1d.weight
        qkv_size = self.key_dim * 2 + self.value_dim

        return (
            qkv_size,
            conv_weight.view(conv_weight.size(0), conv_weight.size(2)),
            self.norm.weight.repeat(self.num_v_heads),
        )


# 【注】DeployGDNMetadataBuilder：每步为每个 mamba group 构建 GDN 元数据。额外做两件事：
# 【注】  1) 判断本步是否满足 lean path 的条件（纯 prefill 且每条序列已有缓存状态），并准备 FlashInfer 要的 int32 输入；
# 【注】  2) 同一步里多个 group 的元数据除状态槽号外完全相同，只构建一次，其余 group 复制后换上自己的槽号。
class DeployGDNMetadataBuilder(GDNAttentionMetadataBuilder):
    """vLLM's GDN metadata builder that also marks a prefill-only step whose sequences all continue a cached state,
    with FlashInfer's int32 sequence starts and state indices."""

    # 【注】step_build：None 表示不在 prepare_attn 中；() 表示已武装但还没有结果；(key, metadata) 表示已构建。
    # a prefill-only step's Mamba groups build the same metadata but for their state indices: within one prepare_attn
    # (install's wrap: () while it runs, else None) the first group's build is kept as (key, metadata), and the later
    # groups copy it with their own indices
    step_build: tuple | None = None

    # 【注】install：给 vLLM 的 MambaHybridModelState.prepare_attn 打补丁，在它运行期间开启共享构建，结束后关闭。
    @classmethod
    def install(cls) -> None:
        """Arm the shared build for the duration of each hybrid model state's prepare_attn."""
        vllm_prepare_attn = MambaHybridModelState.prepare_attn

        def armed_prepare_attn(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            cls.step_build = ()
            try:
                return vllm_prepare_attn(self, *args, **kwargs)
            finally:
                cls.step_build = None

        MambaHybridModelState.prepare_attn = armed_prepare_attn

    def build(
        self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata, *args: Any, **kwargs: Any
    ) -> GDNAttentionMetadata:
        # 【注】key 用张量对象的 id 标识"同一步的同一组输入"，加上 kv_cache_spec（不同 spec 的 group 不能共享）。
        # the step's shared inputs (one CommonAttentionMetadata per group, the same tensors in each) and the spec
        key = (
            id(common_attn_metadata.query_start_loc_cpu),
            id(common_attn_metadata.seq_lens),
            common_attn_metadata.num_reqs,
            common_attn_metadata.num_actual_tokens,
            self.kv_cache_spec,
        )
        step_build = DeployGDNMetadataBuilder.step_build
        # 【注】同一步里已有别的 group 建好了：直接复制并换上本 group 的状态槽号。
        if step_build and step_build[0] == key:
            return self.with_indices(step_build[1], common_attn_metadata)

        attn_metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)

        # 【注】lean path 只接受每条序列都接续已有缓存状态的步：vLLM 会把无初始状态的序列清零起步，而 FlashInfer 会把池里那一行原样读进来。
        # the lean path takes only steps whose sequences all continue a cached state: vLLM zeroes the initial state of a
        # sequence that has none, while FlashInfer would read its pool row as it is
        attn_metadata.pear_has_state = False
        is_prefill_only = (
            attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes == 0
            and attn_metadata.spec_sequence_masks is None
        )
        if is_prefill_only:
            # the V2 runner's CPU sequence lengths (the device's would cost a sync): an upper bound that is exact in a
            # prefill-only step, since it exceeds the true lengths only past rejected draft tokens
            # 【注】已算过的 token 数 = 序列长度上界 − 本步的 query 长度；全部 > 0 才说明每条序列都有缓存状态。
            query_start_loc = common_attn_metadata.query_start_loc_cpu[: common_attn_metadata.num_reqs + 1]
            num_computed_tokens = common_attn_metadata.seq_lens_cpu_upper_bound[: common_attn_metadata.num_reqs] - (
                query_start_loc[1:] - query_start_loc[:-1]
            )
            attn_metadata.pear_has_state = bool((num_computed_tokens > 0).all())
        # 【注】FlashInfer 需要 int32 的序列起点和状态槽号；每步算一次，所有层共用。
        if attn_metadata.pear_has_state:  # FlashInfer's int32 inputs, once per step for all layers
            attn_metadata.pear_cu_seqlens = attn_metadata.prefill_query_start_loc.to(torch.int32)
            attn_metadata.pear_state_indices = attn_metadata.prefill_state_indices.to(torch.int32).contiguous()

        # 【注】第一个 group 的构建结果存起来，供本步其余 group 复用。
        if step_build is not None and is_prefill_only:
            DeployGDNMetadataBuilder.step_build = (key, attn_metadata)

        return attn_metadata

    # 【注】with_indices：复制另一 group 的元数据，换成本 group 的状态槽号（取 mamba block table 的第一列，与 vLLM build 的推导相同）。
    def with_indices(
        self, prefill_metadata: GDNAttentionMetadata, common_attn_metadata: CommonAttentionMetadata
    ) -> GDNAttentionMetadata:
        """A copy of prefill_metadata (this step's prefill-only build of another group) with this group's state indices,
        as vLLM's build derives them: the first column of the mamba block table (align mode: the request's last
        blocks)."""
        attn_metadata = copy.copy(prefill_metadata)
        block_table = mamba_get_block_table_tensor(
            common_attn_metadata.block_table_tensor,
            common_attn_metadata.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.mamba_cache_mode,
        )
        attn_metadata.non_spec_state_indices_tensor = block_table[:, 0]
        attn_metadata.prefill_state_indices = attn_metadata.non_spec_state_indices_tensor
        if attn_metadata.pear_has_state:
            attn_metadata.pear_state_indices = attn_metadata.prefill_state_indices.to(torch.int32).contiguous()

        return attn_metadata


# 【注】DeployGDNBackend：vLLM 的 GDN 注意力后端，只把 builder 换成上面的 DeployGDNMetadataBuilder（替换 GDN_ATTN 注册）。
class DeployGDNBackend(GDNAttentionBackend):
    """vLLM's GDN attention backend with DeployGDNMetadataBuilder (registered in place of GDN_ATTN)."""

    @staticmethod
    def get_builder_cls() -> type[GDNAttentionMetadataBuilder]:
        return DeployGDNMetadataBuilder
