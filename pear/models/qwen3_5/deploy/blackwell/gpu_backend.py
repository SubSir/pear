# 【注】本文件定义"数据中心 Blackwell（SM103：B300 / GB300）部署后端"：它决定在这台 GPU、这个 checkpoint 上，
# 【注】要给 vLLM 打哪些补丁，才能让每一步投机解码的 verify 走 PEAR 的 megakernel 而不是 vLLM 逐层的 kernel。
# 【注】后端的选择流程在父类（pear/models/qwen3_5/gpu_backend.py 的 VllmGpuBackend.select）：
# 【注】按顺序检查每个后端的 compute capability 和 can_implement(vllm_config)，第一个都满足的被选中，
# 【注】然后调用它的 install(vllm_config) 打补丁。一个进程只选一个后端。
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

# 【注】torch 只用于下面 bf16 后端比较 model_config.dtype。
import torch
# 【注】vLLM 里 Qwen3.5 的 Gated DeltaNet（GDN，线性注意力）层类；下面用 register_oot 把它替换成 PEAR 的子类。
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
# 【注】vLLM 的注意力后端注册表：用来把 GDN_ATTN 这个 mamba 类后端换成 PEAR 的实现。
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum, register_backend

# 【注】CudaExtension：把 csrc/ 编译成 torch.ops 的基类（见 nvfp4/extension.py 的说明）。
from pear.models.qwen3_5.cuda_extension import CudaExtension
# 【注】下面几行 import 分别来自 bf16 / nvfp4 两套实现：每套都有
# 【注】"decode 步的补丁（runner.DecodeLaunch）""draft 提议的补丁（draft.speculator.ProposalLaunch）""draft 的 CUDA 扩展"三样东西。
from pear.models.qwen3_5.deploy.blackwell.bf16.draft.extension import BlackwellBf16DraftExtension
from pear.models.qwen3_5.deploy.blackwell.bf16.draft.speculator import ProposalLaunch as Bf16ProposalLaunch
from pear.models.qwen3_5.deploy.blackwell.bf16.runner import DecodeLaunch as Bf16DecodeLaunch
# 【注】common/gdn.py：两种格式共用的 GDN 层、GDN 后端、GDN 元数据构建器（主要服务 prefill，即 vLLM 自己跑的步）。
from pear.models.qwen3_5.deploy.blackwell.common.gdn import (
    DeployGDNAttention,
    DeployGDNBackend,
    DeployGDNMetadataBuilder,
)
# 【注】RopeStaging：替换 vLLM M-RoPE 的 prefill 位置暂存逻辑（common/rope.py），减少新请求时的 host 开销。
from pear.models.qwen3_5.deploy.blackwell.common.rope import RopeStaging
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.extension import BlackwellNvfp4DraftExtension
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.speculator import ProposalLaunch as Nvfp4ProposalLaunch
from pear.models.qwen3_5.deploy.blackwell.nvfp4.runner import DecodeLaunch as Nvfp4DecodeLaunch
# 【注】DeployGpuBackend（deploy/gpu_backend.py）：部署后端的公共父类，can_implement 里检查
# 【注】max_num_seqs == 1、使用 V2 model runner、投机方法为 dflash、draft token 数 == DRAFT_TOKENS、draft 采样为 probabilistic、
# 【注】KV cache dtype 在 KV_CACHE_DTYPES 里，最后再调 reads_checkpoint 检查 checkpoint 格式。
# 【注】Nvfp4CheckpointMixin：识别 ModelOpt 混合精度导出（MLP/LM head 为 NVFP4，注意力和 GDN 投影为 FP8）的 mixin。
from pear.models.qwen3_5.deploy.gpu_backend import DeployGpuBackend, Nvfp4CheckpointMixin
from pear.models.qwen3_5.gpu_generation import GpuGeneration

# 【注】仅用于类型标注，运行时不 import（避免循环依赖 / 减少导入开销）。
if TYPE_CHECKING:  # annotations only
    from vllm.config import VllmConfig


# 【注】BlackwellDeployGpuBackend：bf16 / nvfp4 两个具体后端的共同父类。
# 【注】它规定：每个 verify 步 = 一次 megakernel launch，DFlash draft 的下一轮提议也放在同一次 launch 里跑（"fused"），
# 【注】每种 checkpoint 格式各有一个 megakernel（子类通过 decode_launch / proposal_launch / draft_extension 三个类属性指定）。
class BlackwellDeployGpuBackend(DeployGpuBackend):
    """The decode megakernels of datacenter Blackwell for a deploy of a Qwen3.5 model: every verify step of a DFlash
    draft one megakernel launch, the draft's proposal in it, a megakernel per checkpoint format."""

    # 【注】GPU 代际：GpuGeneration.BLACKWELL_ULTRA = compute capability (10, 3)，即只在 SM103 上选中本后端，
    # 【注】因为 megakernel 里的 tcgen05（第五代 Tensor Core 指令）代码是按 sm_103a 编译的。
    generation = GpuGeneration.BLACKWELL_ULTRA  # the megakernels' tcgen05 code, built for SM103
    # 【注】megakernel 的注意力只读 bf16 的 K/V；vLLM 的 kv_cache_dtype 必须解析成 bfloat16，否则 can_implement 拒绝。
    KV_CACHE_DTYPES = ("bfloat16",)  # the attention core reads bf16 k and v
    # 【注】每步 verify 有 NT = 8 行 token（schedule.py 的 NT）：1 个"目标模型上一步采出的 token" + 7 个 draft token。
    # 【注】所以 vLLM 的 num_speculative_tokens 必须正好是 7（父类 can_implement 检查）。
    DRAFT_TOKENS = 7  # a verify step's NT = 8 token rows (schedule.py): the target's token and 7 drafts
    # 【注】下面三个类属性由具体子类赋值（ClassVar 只是声明）：
    # 【注】decode_launch：给 vLLM V2 runner 打补丁、负责发起 megakernel 的类（nvfp4 是 nvfp4/runner.py 的 DecodeLaunch）；
    # 【注】proposal_launch：给 DFlash2 speculator 打补丁的类（draft/speculator.py 的 ProposalLaunch）；
    # 【注】draft_extension：draft megakernel 的 CUDA 扩展。
    # the checkpoint format's megakernel: the runner's patches that launch it, the draft's, and the draft's library
    decode_launch: ClassVar[type]
    proposal_launch: ClassVar[type]
    draft_extension: ClassVar[type[CudaExtension]]

    # 【注】install：后端被选中后由框架调用一次，此时 vLLM 引擎还没建 worker / 模型。
    # 【注】它只做"注册和打补丁"，真正构建 megakernel（DecodeStep）要等 worker 分配好 KV cache 之后，
    # 【注】在被补丁替换的 Worker.initialize_from_config 里进行（见 nvfp4/runner.py 的 DecodeLaunch.install）。
    @classmethod
    def install(cls, vllm_config: VllmConfig) -> None:
        # 【注】英文注释：megakernel 自己的扩展库由 runner 在拿到 draft 之后再加载；这里先加载 draft 的扩展。
        # the megakernel's library is loaded by the runner, once it has a draft its verify step runs
        cls.draft_extension.load()

        # 【注】通过 vLLM 正规的扩展点替换：
        # 【注】register_oot（out-of-tree）把 vLLM 的 QwenGatedDeltaNetAttention 换成 DeployGDNAttention；
        # 【注】register_backend 把 GDN_ATTN 这个 mamba 注意力后端换成 DeployGDNBackend（它带 DeployGDNMetadataBuilder）。
        # through vLLM's extension points: the GDN layer and its metadata builder
        QwenGatedDeltaNetAttention.register_oot(DeployGDNAttention)
        register_backend(MambaAttentionBackendEnum.GDN_ATTN, is_mamba=True)(DeployGDNBackend)

        # 【注】vLLM 没有扩展点的地方只能 monkey-patch（直接替换类上的方法）：
        # 【注】GDN 元数据构建、M-RoPE 位置暂存、decode 步（DecodeLaunch.install 替换 GPUModelRunner.execute_model 等）、
        # 【注】draft 提议（ProposalLaunch.install 替换 DFlash2Speculator.propose）。
        # patches of what vLLM offers no extension point for
        DeployGDNMetadataBuilder.install()
        RopeStaging.install()
        cls.decode_launch.install()
        cls.proposal_launch.install()


# 【注】BlackwellNvfp4DeployGpuBackend：ModelOpt NVFP4/FP8 混合导出对应的后端。
# 【注】MRO 中 Nvfp4CheckpointMixin 在前：它的 reads_checkpoint 检查 quantization_config 为 ("modelopt", "MIXED_PRECISION")，
# 【注】它的 install 先把 vLLM 的 linear_backend 设为 flashinfer_cutlass（prefill 等 vLLM 自己跑的步用），再调用上面的 install。
class BlackwellNvfp4DeployGpuBackend(Nvfp4CheckpointMixin, BlackwellDeployGpuBackend):
    """The megakernel of ModelOpt's NVFP4 / FP8 export (blackwell/nvfp4/)."""

    draft_extension = BlackwellNvfp4DraftExtension
    decode_launch = Nvfp4DecodeLaunch
    proposal_launch = Nvfp4ProposalLaunch


# 【注】BlackwellBf16DeployGpuBackend：未量化（bf16）checkpoint 对应的后端，megakernel 直接读 vLLM 加载好的 bf16 权重。
class BlackwellBf16DeployGpuBackend(BlackwellDeployGpuBackend):
    """The megakernel of the unquantized checkpoint in its own bf16, reading vLLM's bf16 weights in place
    (blackwell/bf16/)."""

    draft_extension = BlackwellBf16DraftExtension
    decode_launch = Bf16DecodeLaunch
    proposal_launch = Bf16ProposalLaunch
    # 【注】checkpoint 自身（config.json）的 dtype 必须是 bfloat16，且引擎也以 bfloat16 运行。
    CHECKPOINT_DTYPE = "bfloat16"  # the checkpoint's own dtype (config.json), which the engine keeps

    # 【注】reads_checkpoint：判断 checkpoint 是否是本后端 kernel 能读的格式；返回 (能否, 不能的原因)。
    @classmethod
    def reads_checkpoint(cls, vllm_config: VllmConfig) -> tuple[bool, str | None]:
        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        quantization_config = getattr(hf_config, "quantization_config", None)
        # 【注】有任何 quantization_config 就说明是量化 checkpoint，bf16 kernel 读不了。
        if quantization_config:
            return False, f"its kernels read an unquantized checkpoint, not quantization {quantization_config}"

        # 【注】多模态 checkpoint 把文本模型的 dtype 放在 text_config 里；没有 text_config 就用顶层 config。
        # 【注】新版 transformers 用 dtype 字段，老版用 torch_dtype，两者都试；值可能是 torch.dtype，统一转成 "bfloat16" 这样的字符串。
        # the text model's config: a multimodal checkpoint keeps the dtype there
        text_config = getattr(hf_config, "text_config", hf_config)
        checkpoint_dtype = getattr(text_config, "dtype", None) or getattr(text_config, "torch_dtype", None)
        checkpoint_dtype = str(checkpoint_dtype).removeprefix("torch.") if checkpoint_dtype is not None else None
        # 【注】checkpoint 存的 dtype 和引擎运行的 dtype 都必须是 bf16，否则拒绝。
        if checkpoint_dtype != cls.CHECKPOINT_DTYPE or model_config.dtype != torch.bfloat16:
            return (
                False,
                f"its kernels read bf16 weights in bf16: checkpoint {checkpoint_dtype}, engine {model_config.dtype}",
            )

        return True, None
