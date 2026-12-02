# 【注】==== 本文件概览：把 megakernel 接进 vLLM V2 model runner ====
# 【注】vLLM v1 引擎每一步对 worker 的调用顺序是：execute_model(scheduler_output) → sample_tokens(grammar_output) → 返回 AsyncOutput，
# 【注】引擎稍后（通常在下一步已经发出之后）才调 AsyncOutput.get_output() 取 token 回 CPU。这就是"异步调度"：
# 【注】调度器在不知道上一步接受了几个 draft 的情况下就排下一步，上一步采出的 token 只在 GPU 上，靠 GPU 张量回填进下一步输入。
# 【注】本文件 monkey-patch 这几个方法（DecodeLaunch.install），一步解码在 host 侧的时序如下：
# 【注】1) execute_model（补丁）：request_to_launch 判断本步能否用 megakernel；不能就"回退"（sync 后调 vLLM 原方法）。
# 【注】能则 DecodeLaunch.launch：照常做 vLLM 的请求记账（update_requests 等），算出 record 参数，
# 【注】take_pending 决定上一步还没做完的 post_update / 输出拷贝交给本次 launch 的 OP_BOOK / OP_PREV，
# 【注】然后 DecodeStep.launch 填 record 头、发起 kernel；最后伪造一个 ExecuteModelState 交给 sample_tokens。
# 【注】2) sample_tokens（补丁）：若本步是"自采样"（kernel 内采样 + OP_BOOK），走 launched_sample_tokens：
# 【注】直接用 kernel 写在环槽里的结果构造 SamplerOutput 和 LaunchedOutput，不做 post_update，不做 D2H 拷贝；
# 【注】draft 已在同一次 launch 里提议完（ProposalLaunch.is_fused），propose 直接返回结果。否则走 vLLM 原 sample_tokens（sample 已被补丁）。
# 【注】3) 下一次 launch：其 OP_BOOK 把上一步的 last_sampled / num_computed 并入状态并写新输入，OP_PREV 把上一步输出写进 pinned host 环并置标志，
# 【注】同时代做 post_update 剩余部分；引擎调上一步的 get_output 时只需轮询这个标志（wait_flag），无需 cudaEvent 同步。
# 【注】4) 若下一步要回退到 vLLM（prefill、多请求等），先 sync()：用 vLLM 自己的 post_update kernel 补上欠的更新、补拷 draft 和已提交数。
# 【注】为什么推迟到下一次 launch 做：两次 megakernel launch 之间若插入 post_update kernel、D2H 拷贝、draft 拷贝等小操作，
# 【注】GPU 上会出现空隙，host 也可能要等流同步；把它们折进下一次 launch 的开头，launch 可以背靠背连续执行。
from __future__ import annotations

from typing import TYPE_CHECKING

# 【注】numpy：构造 InputBatch 需要的 host 端数组。
import numpy as np
import torch
# 【注】下面这些都是 vLLM V2 model runner（vllm/v1/worker/gpu/）的内部类型 / 函数，本文件依赖其具体实现：
# 【注】CUDAGraphMode / BatchExecutionDescriptor：描述一步的 CUDA graph 模式和 batch 形状（prepare_inputs 需要）；
# 【注】LogprobsTensors / ModelRunnerOutput：返回给引擎的输出结构；gpu_worker：vLLM 的 GPU worker 模块（补丁 initialize_from_config）；
# 【注】AsyncOutput：V2 的异步输出（构造时在拷贝流上发起 D2H 拷贝，get_output 时等事件）；
# 【注】InputBatch：一步的输入批；post_update：V2 在采样后更新请求状态的 Triton kernel 封装；
# 【注】ExecuteModelState：execute_model 留给 sample_tokens 的中间状态；MambaHybridModelState：混合（mamba/GDN + 注意力）模型的状态管理；
# 【注】SamplerOutput：采样输出；NO_LOGPROBS：表示不需要 logprobs 的哨兵；rejection_sampler：V2 的拒绝采样模块；
# 【注】use_workspace_lane：切换 vLLM 工作区（workspace）的上下文，V2 在调用 draft 的 propose 时用它（推测：让 draft 用自己的一份临时缓冲区）。
from vllm.config import CUDAGraphMode
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, post_update
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample import sampler as vllm_sampler
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as vllm_rejection
from vllm.v1.worker.workspace import use_workspace_lane

# 【注】ProposalLaunch：draft 提议的补丁类（draft/speculator.py）；NT = 8 行；SS_HOST = host 环字段；DecodeStep / ModelView 见 step.py。
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.speculator import ProposalLaunch
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension
from pear.models.qwen3_5.deploy.blackwell.nvfp4.schedule import NT, SS_HOST
from pear.models.qwen3_5.deploy.blackwell.nvfp4.step import DecodeStep, ModelView
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.sample.sampler import Sampler

# 【注】launch_log：每次 launch / 回退打一行日志，用独立的 logger 名字，方便单独路由或过滤。
launch_log = get_logger(__name__ + ".launches", default_level="INFO")  # one line per launch and fallback, routed apart

# 【注】M-RoPE 位置有 3 个分区（t, h, w）。
MROPE_SECTIONS = 3  # the (t, h, w) positions of a token
# 【注】num_accepted_tokens_gpu 每个元素 4 字节（int32），用于算第 req_idx 个元素的地址。
INT32_BYTES = 4  # of an entry of num_accepted_tokens_gpu


# 【注】TopKLogProbs：替代 vLLM compute_topk_scores 的快速路径（top-32 logprobs），一次 kernel launch 完成
# 【注】（kernel 在 common/csrc/logprobs.cuh，经 torch.ops.pear_deploy_blackwell_nvfp4.topk_logprobs 调用）。
# 【注】它与 megakernel 解码本身无关，是请求带 logprobs=32 时 vLLM 采样路径上的加速。
class TopKLogProbs:
    """vLLM's top-k log-probs of a step's logits rows (compute_topk_scores' fast path) as one launch."""

    # 【注】常量与 logprobs.cuh 对应：K = 32；每个分块的部分结果 LpPartial = 16 字节头 + 32 个 8 字节键；
    # 【注】每次最多 64 行；每行最多 32 个 CTA；每次加载 16 字节；每个 CTA 最多 2048 个向量。
    K = 32  # the top k the kernel computes (logprobs.cuh LP_K)
    PARTIAL_BYTES = 16 + 8 * K  # a chunk's LpPartial (logprobs.cuh): m, s, count, padding and K 8-byte keys
    MAX_ROWS = 64  # rows of one call at most: the partials' and the row counters' rows
    MAX_CHUNKS = 32  # CTAs per row at most (logprobs.cuh LP_MAX_CHUNKS)
    VEC_BYTES = 16  # the kernel's loads: 16-byte vectors of a row (logprobs.cuh LP_VEC_BYTES)
    CHUNK_VECS = 256 * 8  # a CTA's vectors at most (logprobs.cuh LP_CHUNK_VECS)

    # 【注】预分配 scratch：partials（每行每块的部分 top-k）和 row_counters（每行完成计数，kernel 用它判断最后一个块来合并）。
    def __init__(self, device: torch.device) -> None:
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.partials = torch.empty(
            self.MAX_ROWS * self.MAX_CHUNKS * self.PARTIAL_BYTES, dtype=torch.uint8, device=device
        )
        self.row_counters = torch.zeros(self.MAX_ROWS, dtype=torch.int32, device=device)

    # 【注】is_applicable：只有"正好要 32 个 logprobs、没有每请求额外 token、不是 logits 模式、二维连续的 bf16/fp32 logits、行数 1..64"时才走快速路径；
    # 【注】另外要求行步长和首地址 16 字节对齐、每行长度不超过 kernel 能覆盖的范围。其他情况仍用 vLLM 原实现。
    def is_applicable(
        self, logits: torch.Tensor, num_logprobs: int, max_per_req_token_ids: int, logits_mode: bool
    ) -> bool:
        """Whether the call is the fast path this kernel computes."""
        if not (
            num_logprobs == self.K
            and max_per_req_token_ids == 0
            and not logits_mode
            and logits.dim() == 2
            and logits.stride(1) == 1
            and logits.dtype in (torch.bfloat16, torch.float32)
            and 0 < logits.shape[0] <= self.MAX_ROWS
        ):
            return False

        # 【注】每个 16 字节向量含几个元素（bf16 为 8，fp32 为 4）。
        values_per_vec = self.VEC_BYTES // logits.element_size()

        return (
            logits.stride(0) % values_per_vec == 0
            and logits.data_ptr() % self.VEC_BYTES == 0
            and logits.shape[1] <= self.MAX_CHUNKS * self.CHUNK_VECS * values_per_vec
        )

    # 【注】__call__：返回与 vLLM compute_topk_scores 相同结构的 LogprobsTensors（每行 K+1 个：被采样 token + top-K）。
    def __call__(
        self, logits: torch.Tensor, sampled_token_ids: torch.Tensor, cu_num_logits: list[int] | torch.Tensor | None
    ) -> LogprobsTensors:
        """The rows' LogprobsTensors, as compute_topk_scores returns them."""
        rows = logits.shape[0]
        # 【注】每行分几块：尽量把 SM 用满（SM 数 / 行数），但不超过 32、至少 1。
        chunks = max(1, min(self.MAX_CHUNKS, self.num_sms // rows))
        token_ids = torch.empty((rows, self.K + 1), dtype=torch.int64, device=logits.device)
        logprobs = torch.empty((rows, self.K + 1), dtype=torch.float32, device=logits.device)
        ranks = torch.empty(rows, dtype=torch.int64, device=logits.device)
        torch.ops.pear_deploy_blackwell_nvfp4.topk_logprobs(
            logits,
            sampled_token_ids.to(torch.int64),
            self.partials,
            self.row_counters,
            chunks,
            token_ids,
            logprobs,
            ranks,
        )

        return LogprobsTensors(
            logprob_token_ids=token_ids,
            logprobs=logprobs,
            selected_token_ranks=ranks,
            cu_num_generated_tokens=cu_num_logits,
        )


# 【注】SpecSampler：vLLM 的拒绝采样器（带 top-p）在单请求 verify 步上的等价实现，作为 megakernel 内的指令（OP_SS_A/B/C）运行。
# 【注】这里只做三件事：判断本步能否用它（is_applicable）、收集它的输入地址（inputs）、把输出包装成 vLLM 的 SamplerOutput（output）。
class SpecSampler:
    """vLLM's rejection sampler over the top-p nucleus of one request's verify step, as instructions of its launch."""

    MIN_ROWS = 2  # a verify step: the token and at least one draft

    # 【注】is_applicable：条件必须与 kernel 实现的采样规则完全一致，否则交给 vLLM 采样（kernel 只算 logits）。
    def is_applicable(self, runner: GPUModelRunner, input_batch: InputBatch, logits: torch.Tensor) -> bool:
        """Whether the launch samples this step: one request, the standard rule, temperature 1, no logits processing but
        top-p, no log-probs."""
        # 【注】需要：有拒绝采样器、batch 只有 1 个请求、没有"合成接受率"（synthetic_conditional_rates，vLLM 的测试/模拟功能，推测）。
        rejection_sampler, speculator = runner.rejection_sampler, runner.speculator
        if (
            rejection_sampler is None
            or input_batch.num_reqs != 1
            or rejection_sampler.synthetic_conditional_rates is not None
        ):
            return False
        # 【注】不支持块验证（block verification）这一变体规则；必须有 speculator。
        if rejection_sampler.use_block_verification or speculator is None:
            return False
        # 【注】logits 行数 = draft 数 + 1，且在 2..NT 之间。
        if not self.MIN_ROWS <= logits.shape[0] == input_batch.num_draft_tokens + 1 <= NT:
            return False

        # 【注】idx_mapping_np[0]：batch 第 0 个请求在 req_states 中的行号。要求温度正好为 1、除 top-p 外没有其它 logits 处理。
        sampler, req_idx = rejection_sampler.sampler, int(input_batch.idx_mapping_np[0])
        if sampler.sampling_states.temperature.np[req_idx] != 1.0 or not self.is_only_top_p(sampler, req_idx):
            return False
        # 【注】compute_nans：vLLM 统计 logits 中 NaN 数量的调试选项，kernel 不支持。
        if sampler.compute_nans:
            return False

        # 【注】draft_logits：speculator 保存的 draft 分布（拒绝采样需要 p_draft），要求 fp32、连续、词表维与目标 logits 一致；
        # 【注】不要 logprobs；输入张量 dtype 与 kernel 的读法一致（input_ids int32，positions / logits_indices int64）。
        draft_logits = speculator.draft_logits

        return (
            sampler.sampling_states.max_num_logprobs(input_batch.idx_mapping_np) == NO_LOGPROBS
            and draft_logits.dtype == torch.float32
            and draft_logits.is_contiguous()
            and draft_logits.shape[-1] == logits.shape[1]
            and input_batch.input_ids.dtype == torch.int32
            and input_batch.positions.dtype == torch.int64
            and input_batch.logits_indices.dtype == torch.int64
        )

    # 【注】is_only_top_p：该请求的 logits 处理是否最多只有 top-p：没有 logit bias、惩罚项、bad words、thinking budget，
    # 【注】min_p 为 0，top_k 等于词表大小（即不限制）。
    @staticmethod
    def is_only_top_p(sampler: Sampler, req_idx: int) -> bool:
        """Whether the request's logits processing (vLLM's Sampler.add_request) is at most top-p."""
        states, budget = sampler.sampling_states, sampler.thinking_budget_state

        return not (
            sampler.logit_bias_state.use_logit_bias[req_idx]
            or sampler.penalties_state.use_penalty[req_idx]
            or sampler.bad_words_state.num_bad_words.np[req_idx] > 0
            or (budget.enabled and budget.use_thinking_budget[req_idx])
            or states.min_p.np[req_idx] != 0.0
            or states.top_k.np[req_idx] != states.vocab_size
        )

    # 【注】inputs：采样器的输入地址（对应 step.py 的 SS_INPUTS）和 top_p：
    # 【注】draft logits 中该请求的那一行、该请求 seed 的 GPU 地址、logits_indices、input_ids、positions（kernel 用 seed + 位置生成随机数，与 vLLM 一致，推测）。
    @staticmethod
    def inputs(runner: GPUModelRunner, input_batch: InputBatch) -> dict[str, int | float]:
        """The launch's sampling inputs: their device addresses (step.py SS_INPUTS) and the request's top_p."""
        req_idx = int(input_batch.idx_mapping_np[0])
        states = runner.rejection_sampler.sampler.sampling_states

        return dict(
            draft=runner.speculator.draft_logits[req_idx].data_ptr(),
            seed=states.seeds.gpu[req_idx : req_idx + 1].data_ptr(),
            logits_indices=input_batch.logits_indices.data_ptr(),
            input_ids=input_batch.input_ids.data_ptr(),
            positions=input_batch.positions.data_ptr(),
            top_p=float(states.top_p.np[req_idx]),
        )

    # 【注】output：把 launch 返回的三个 GPU 张量（step.py spec_outputs）包装成 vLLM RejectionSampler 的输出格式；不带 logprobs / NaN 计数。
    @staticmethod
    def output(launch_outputs: tuple[torch.Tensor, ...]) -> SamplerOutput:
        """vLLM's RejectionSampler output for the step, from the launch's outputs (step.py spec_outputs)."""
        sampled_token_ids, num_sampled, num_rejected = launch_outputs

        return SamplerOutput(
            sampled_token_ids=sampled_token_ids,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


# 【注】LaunchedOutput：V2 的 AsyncOutput 子类，用于"自采样"的 launch 步。
# 【注】V2 原版 AsyncOutput 在构造时就在拷贝流上把 sampled_token_ids 等 D2H 拷到 CPU，get_output 时等拷贝事件。
# 【注】这里不发起拷贝：sampled_token_ids / num_sampled_tokens_np 直接是 pinned host 环（step.ss_host）里该槽的 numpy 视图，
# 【注】由下一次 launch 的 OP_PREV 从 GPU 直接写进来；get_output 只需等该槽的标志位变成约定的序号。
# 【注】注意它没有调用父类 __init__，而是手工设置父类 get_output 要用到的所有属性（依赖 vLLM 实现细节）。
class LaunchedOutput(AsyncOutput):
    """V2's AsyncOutput of a launched spec step whose outputs the next launch's OP_PREV copies into the host ring."""

    # 【注】英文注释：get_output 等待"下一次 launch 置位该槽的标志"（槽数据已在 host 环里）；
    # 【注】如果没有下一次 launch 会来写（seq 为 None）或等待超时，就自己把槽拷过来。
    # get_output's wait for the next launch to set the slot's flag (the slot is in the host ring), else it copies the
    # slot itself
    # 【注】等待上限 30 秒（单位微秒）。
    WAIT_US = 30_000_000

    # 【注】model_runner_output / sampler_output：与 V2 相同；step：DecodeStep（持有环和标志）；slot：本步用的环槽。
    def __init__(
        self, model_runner_output: ModelRunnerOutput, sampler_output: SamplerOutput, step: DecodeStep, slot: int
    ) -> None:
        # 【注】T：本步行数（sampled_token_ids 形状 [1, T]）。
        T = sampler_output.sampled_token_ids.shape[1]
        self.model_runner_output, self.sampler_output = model_runner_output, sampler_output
        # 【注】父类 get_output 会读这些属性：num_sampled_tokens、routed_experts（MoE 路由记录，这里没有）、_has_fault（EP 故障检查，这里没有）。
        self.num_sampled_tokens, self.routed_experts, self._has_fault = sampler_output.num_sampled, None, None
        # 【注】seq：OP_PREV 写完后标志位应等于的值，由 take_pending 在下一次 launch 认领本输出时设置；None 表示还没有 launch 认领。
        # 【注】is_copied：是否已由 copy_slot 自己拷过（这样下一次 launch 就不必再让 OP_PREV 写）。
        self.step, self.slot, self.seq, self.is_copied = step, slot, None, False
        # 【注】sampled_token_ids 和 num_sampled_tokens_np 是 pinned host 环的 numpy 视图（零拷贝），数据由 OP_PREV 或 copy_slot 写入。
        host_ring = step.ss_host
        self.sampled_token_ids = host_ring["sampled"][slot, :T].view(1, T).numpy()
        self.logprobs_tensors = None
        self.num_nans, self.sampling_mask_tensors, self.routed_experts_cpu = None, None, None
        self.num_sampled_tokens_np = host_ring["num_sampled"][slot : slot + 1].numpy()
        # 【注】prompt logprobs（若有）仍按 V2 方式异步拷到 CPU；verify 步通常为 None。
        self.prompt_logprobs_dict = {
            req_id: None if logprobs is None else logprobs.to_cpu_nonblocking()
            for req_id, logprobs in model_runner_output.prompt_logprobs_dict.items()
        }
        # 【注】copy_event：仅在 copy_slot 自己拷贝时 record；父类 get_output 会对它 synchronize（blocking=True 表示等待时睡眠而非忙等）。
        self.copy_event = torch.cuda.Event(blocking=True)  # recorded by copy_slot only

    # 【注】get_output：引擎线程取本步结果时调用。
    # 【注】若已被某次 launch 认领（seq 非 None），用 wait_flag 在 CPU 上轮询 pinned 标志 ss_flags[slot] == seq（acquire 语义，最多 30 秒）；
    # 【注】等到了说明 OP_PREV 已把数据写进 host 环，copy_event 从未 record，父类的 synchronize 立即返回。
    # 【注】否则（未被认领或超时）退回 copy_slot：在当前流上发 D2H 拷贝并 record 事件，父类 get_output 会等它完成。
    def get_output(self) -> ModelRunnerOutput:
        if self.seq is None or not torch.ops.pear_deploy_blackwell_nvfp4.wait_flag(
            self.step.ss_flags, self.slot, self.seq, self.WAIT_US
        ):
            self.copy_slot()

        return super().get_output()

    # 【注】copy_slot：把 GPU 环槽（ss_ring）的 sampled / num_sampled 非阻塞拷进 pinned host 环同一槽，并标记 is_copied。
    def copy_slot(self) -> None:
        """Copy the ring slot's outputs into the host ring on the current stream."""
        for k in SS_HOST:
            self.step.ss_host[k][self.slot].copy_(self.step.ss_ring[k][self.slot], non_blocking=True)
        self.is_copied = True
        self.copy_event.record()


# 【注】==== DecodeLaunch：给 V2 runner 打补丁、在合适的步发起 megakernel ====
# 【注】全部用类属性保存状态（每进程一个 runner，TP = 1），方法全是 classmethod。
class DecodeLaunch:
    """vLLM's V2 model runner with every decode or verify step of a single request run as one megakernel launch."""

    # 【注】host 环标志序号的掩码：序号在非负 int32 范围内回绕（wait_flag 按 int32 比较）。
    SEQ_MASK = 0x7FFFFFFF  # the host ring flags' sequence wraps within non-negative int32 (wait_flag's)

    # 【注】step：DecodeStep 实例；topk：TopKLogProbs；spec_sampler：SpecSampler。都在 initialize_from_config 补丁里创建。
    # one model runner per process (TP1): the process's step and the sampling paths its launches take
    step: DecodeStep | None = None
    topk: TopKLogProbs | None = None
    spec_sampler: SpecSampler | None = None
    # 【注】刚发起那步的输出：用了 kernel 内采样时是采样输出（三个 GPU 张量），否则是 logits，交给 vLLM 采样。sample 补丁取走后清空。
    # the outputs of the step just launched: its spec sampler's, or its logits for vLLM's sampler
    pending_spec_outputs: tuple[torch.Tensor, ...] | None = None
    pending_logits: torch.Tensor | None = None
    # 【注】const_inputs：own_inputs 里用到的常量索引张量的缓存，键 (请求行, T)，避免每步新建 GPU 张量（新建会触发 H2D 拷贝）。
    const_inputs: dict[tuple[int, int], dict[str, torch.Tensor]] = {}  # (request row, T) -> own_inputs' index tensors
    # 【注】is_post_of_launch：接下来的 postprocess_state 调用是否属于 launch 的步（是则只更新已提交数，不搬 GDN 状态）。
    # whether vLLM's state post-processing to come is the launched step's, which keeps only the committed counts
    is_post_of_launch: bool = False
    # 【注】gdnt_parities：请求 id → 该请求上一次 launch 写的 GDN 重放记录份号（0/1）。
    # 【注】下一次 launch 写另一份并读这一份。键不存在表示"重新开始"（GS_FIRST）：请求的第一次 launch、或中间跑过 vLLM 自己的步
    # 【注】（那时 GDN 状态由 vLLM 的状态槽持有，重放记录已失效）。
    # the OP_GDNT record copy written by each request's last step if that was a launch (the next launch writes the
    # other); a vLLM step in between starts the request over from vLLM's state slots
    gdnt_parities: dict[str, int] = {}
    # 【注】ring_slot：上一次 kernel 内采样的 launch 所用环槽（下一次 launch 从这里读已提交数；vLLM 步前 sync 清掉）；
    # 【注】stale_row：(请求行, 环槽)：自采样 launch 跳过了 V2 的 draft 拷贝和已提交数写入，vLLM 步之前要补；
    # 【注】is_own_sample：sample_tokens 是否走 launched_sample_tokens。
    # the launch's outputs stand in for V2's per-step copies: the ring slot of the last spec launch, the request row
    # whose copies a vLLM step must sync first, and whether sample_tokens is the launch's own
    ring_slot: int | None = None
    stale_row: tuple[int, int] | None = None
    is_own_sample: bool = False
    # 【注】pending_launch：上一个自采样 launch 的信息（环槽、T、请求行、请求 id、LaunchedOutput），其 post_update 和 host 输出
    # 【注】由下一次 launch 的 OP_PREV / OP_BOOK 代做；若下一步是 vLLM 的步或请求结束，则改用 V2 的 post_update kernel 在 host 侧发起。
    # 【注】seq：host 环标志的当前序号。
    # the last own-sample launch, whose post_update and host outputs the next launch's OP_PREV applies (a vLLM step or
    # its request's end applies them with V2's kernel instead), and the host ring flags' sequence
    pending_launch: dict | None = None
    seq: int = 0
    # 【注】launch / 回退计数，仅用于日志。
    launches: int = 0  # the launch log's counts
    fallbacks: int = 0

    # 【注】install：保存 vLLM 原方法的引用，定义替换函数，最后统一赋值到类上（monkey-patch）。
    @classmethod
    def install(cls) -> None:
        """Patch the worker's KV cache initialization, the V2 runner's step and sampling, and vLLM's top-k log-probs."""
        vllm_initialize = gpu_worker.Worker.initialize_from_config
        vllm_execute = GPUModelRunner.execute_model
        vllm_sample = GPUModelRunner.sample
        vllm_post = MambaHybridModelState.postprocess_state
        vllm_topk = vllm_rejection.compute_topk_scores
        vllm_sample_tokens = GPUModelRunner.sample_tokens

        # 【注】initialize_from_config（Worker 的方法）补丁：vLLM 分配完 KV cache 之后，从 runner 构建 ModelView，
        # 【注】检查形状是否支持（不支持直接报错，不静默回退），确保 draft 的 DraftProposal 已建且 draft 步数 = NT - 1，
        # 【注】加载 megakernel 扩展，构造 DecodeStep（建指令表，耗时一次）、TopKLogProbs、SpecSampler。
        def initialize_from_config(self, kv_cache_config):
            vllm_initialize(self, kv_cache_config)
            runner = self.model_runner
            view = ModelView.from_runner(runner)
            reason = DecodeStep.unsupported_reason(view)
            if reason is not None:
                raise RuntimeError(f"the decode megakernel cannot run this engine: {reason}")

            # 【注】ProposalLaunch.ensure：构建（或取已构建的）DFlash 2 draft 的 DraftProposal；proposal.nstep 为每轮 draft 的 token 数。
            proposal = ProposalLaunch.ensure(runner)
            # the kernel is built for verify steps of NT rows: NT - 1 drafts
            if proposal is None or proposal.nstep + 1 != NT:
                raise RuntimeError(
                    f"the decode megakernel runs the verify steps of a DFlash 2 draft of {NT - 1} tokens"
                )
            BlackwellNvfp4Extension.load()
            cls.step = DecodeStep(view, runner.device, proposal)
            cls.topk = TopKLogProbs(runner.device)
            cls.spec_sampler = SpecSampler()

        # 【注】compute_topk_scores 补丁：能走快速路径就用 TopKLogProbs，否则调 vLLM 原函数（参数原样透传）。
        def compute_topk_scores(
            logits,
            num_logprobs,
            sampled_token_ids,
            cu_num_logits=None,
            logprob_token_ids_state=None,
            expanded_idx_mapping=None,
            max_per_req_token_ids=0,
            logits_mode=False,
        ):
            if cls.topk is not None and cls.topk.is_applicable(
                logits, num_logprobs, max_per_req_token_ids, logits_mode
            ):
                return cls.topk(logits, sampled_token_ids, cu_num_logits)

            return vllm_topk(
                logits,
                num_logprobs,
                sampled_token_ids,
                cu_num_logits,
                logprob_token_ids_state,
                expanded_idx_mapping,
                max_per_req_token_ids,
                logits_mode,
            )

        # 【注】execute_model 补丁（GPUModelRunner 的方法，每步调度后由引擎调用）：
        # 【注】dummy_run（预热 / 显存探测）或 step 未构建时直接走 vLLM。
        @torch.inference_mode()
        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, *args, **kwargs):
            if not dummy_run and cls.step is not None:
                # 【注】已结束的请求：丢掉它的 GDN 记录份号。
                for req_id in scheduler_output.finished_req_ids:
                    cls.gdnt_parities.pop(req_id, None)
                # 【注】intermediate_tensors 非 None 意味着流水线并行的中间级，不用 megakernel。
                # 【注】request_to_launch 返回可 launch 的请求 id，或 None 和原因。
                if intermediate_tensors is None:
                    req_id, reason = cls.request_to_launch(self, scheduler_output)
                    if req_id is not None:
                        # 【注】回退：记一条日志（含原因）。
                        return cls.launch(self, scheduler_output, req_id)
                    cls.fallbacks += 1
                    launch_log.info("decode megakernel fallback %d: vLLM's step (%s)", cls.fallbacks, reason)
                # 【注】走 vLLM 的步：本步被调度的每个请求的 GDN 状态将由 vLLM 自己推进，下次 launch 必须从 vLLM 的状态槽重新开始，所以丢掉份号。
                for req_id in scheduler_output.num_scheduled_tokens:  # vLLM's step: the next launch starts over
                    cls.gdnt_parities.pop(req_id, None)

            # 【注】vLLM 步之前把 V2 的请求状态补到最新（上一个 launch 欠下的 post_update、draft 拷贝、已提交数）。
            cls.sync(self)

            return vllm_execute(self, scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs)

        # 【注】sample 补丁（GPUModelRunner.sample，在 sample_tokens 内被调用）：
        # 【注】用 hidden_states 的地址是否等于 step.hidden 来识别"这是 launch 的步"（launch 时把 step.hidden 放进了 ExecuteModelState）。
        # 【注】不是就走 vLLM 原 sample（它会在 hidden_states 上算 logits 再采样）。
        def sample(self, hidden_states, input_batch, grammar_output):
            if cls.step is None or hidden_states.data_ptr() != cls.step.hidden.data_ptr():
                return vllm_sample(self, hidden_states, input_batch, grammar_output)
            # 【注】kernel 已经采好样：直接把环槽里的结果包装成 SamplerOutput 返回（返回值格式与 vLLM sample 一致：输出、num_sampled、num_rejected）。
            if cls.pending_spec_outputs is not None:  # the launch sampled its step (OP_SS_*)
                launch_outputs, cls.pending_spec_outputs = cls.pending_spec_outputs, None
                sample_output = SpecSampler.output(launch_outputs)
                return sample_output, sample_output.num_sampled, sample_output.num_rejected

            # 【注】kernel 只算了 logits：交给 vLLM 的普通 sampler（无 draft）或拒绝采样器（有 draft，需要 draft_logits）。
            # 【注】注意：此路径不应用 grammar bitmask，但 request_to_launch 已排除了结构化输出请求。
            # the step's logits [T, V]: vLLM's sampler or rejection sampler
            logits, cls.pending_logits = cls.pending_logits, None
            if input_batch.num_draft_tokens == 0:
                sample_output = self.sampler(logits, input_batch)
            else:
                sample_output = self.rejection_sampler(logits, input_batch, self.speculator.draft_logits)

            return sample_output, sample_output.num_sampled, sample_output.num_rejected

        # 【注】postprocess_state 补丁（MambaHybridModelState 的方法）：V2 在 post_update 之后调用它，
        # 【注】写 num_accepted_tokens_gpu（每请求本步接受数，min 1），并在 align 模式下把运行中的 mamba 状态存到块对齐位置（需要 num_computed_tokens）。
        def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
            # 【注】launch 的步：GDN 状态由 kernel 自己保存（运行态 + 重放记录，块边界处 kernel 自己写 vLLM 槽），
            # 【注】所以把 num_computed_tokens 设成 None，跳过 align 搬运，只写已提交数。
            if cls.is_post_of_launch:  # the launch's step: the committed counts only (OP_GDNT keeps the states itself)
                cls.is_post_of_launch = False
                num_computed_tokens = None
                # 【注】若本步用了 kernel 内采样（ring_slot 非 None），连已提交数都不写：下一次 launch 直接从环槽读；
                # 【注】若下一步是 vLLM 的步，sync 会补写（仅自采样的情况，见 sync）。
                if cls.ring_slot is not None:  # the next launch reads them from the ring slot, sync before a vLLM step
                    return

            vllm_post(self, idx_mapping, num_sampled, num_computed_tokens)

        # 【注】sample_tokens 补丁：自采样的 launch 步走 launched_sample_tokens，否则走 vLLM 原方法。标志用一次即清。
        def sample_tokens(self, grammar_output):
            if not cls.is_own_sample:
                return vllm_sample_tokens(self, grammar_output)

            cls.is_own_sample = False

            return cls.launched_sample_tokens(self, grammar_output)

        # 【注】统一替换：Worker.initialize_from_config、两处 compute_topk_scores（rejection_sampler 和 sampler 模块各 import 了一份）、
        # 【注】GPUModelRunner 的 execute_model / sample / sample_tokens、MambaHybridModelState.postprocess_state。
        gpu_worker.Worker.initialize_from_config = initialize_from_config
        vllm_rejection.compute_topk_scores = compute_topk_scores
        vllm_sampler.compute_topk_scores = compute_topk_scores
        GPUModelRunner.execute_model = execute_model
        GPUModelRunner.sample = sample
        GPUModelRunner.sample_tokens = sample_tokens
        MambaHybridModelState.postprocess_state = postprocess_state

    # 【注】request_to_launch：判断本步能否由 megakernel 执行。条件（任一不满足即回退到 vLLM 原生路径并给出原因）：
    # 【注】本步只有 1 个请求；不是新请求、没有多模态 encoder 输入；没有 KV 块拷贝、结构化输出、KV connector；
    # 【注】token 数 = 1 + draft 数 且 <= NT；请求是已缓存（运行中）的、不是被抢占后恢复的；已计算 token 数 >= prompt 长度（不在 prefill）。
    @classmethod
    def request_to_launch(
        cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput
    ) -> tuple[str | None, str | None]:
        """The request id of a verify step the megakernel runs (one request past its prompt), else None and why."""
        if len(scheduler_output.num_scheduled_tokens) != 1:
            return None, f"{len(scheduler_output.num_scheduled_tokens)} requests in the step"
        # 【注】scheduled_new_reqs：本步新加入的请求（要做 prefill）；scheduled_encoder_inputs：多模态 encoder 输入。
        if scheduler_output.scheduled_new_reqs or scheduler_output.scheduled_encoder_inputs:
            return None, "a new request or encoder inputs (prefill)"
        # 【注】kv_cache_block_copies：调度器要求的 KV 块拷贝；has_structured_output_requests：有语法约束（kernel 不应用 bitmask）；
        # 【注】kv_connector_metadata：KV 传输连接器（如 P/D 分离）。
        if (
            scheduler_output.kv_cache_block_copies
            or scheduler_output.has_structured_output_requests
            or scheduler_output.kv_connector_metadata is not None
        ):
            return None, "block copies, structured output or a KV connector"

        # 【注】num_scheduled_tokens 是 {请求 id: 本步 token 数}；scheduled_spec_decode_tokens 是 {请求 id: 本步要验证的 draft 列表}。
        ((req_id, n),) = scheduler_output.num_scheduled_tokens.items()
        if n != 1 + len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())) or n > NT:
            return (
                None,
                f"{n} tokens scheduled ({len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))} drafts)",
            )
        # 【注】scheduled_cached_reqs：本步继续运行的已有请求；resumed_req_ids：被抢占后重新调度的请求（需要重新 prefill）。
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if req_id not in cached_reqs.req_ids or req_id in cached_reqs.resumed_req_ids:
            return None, "a resumed or uncached request"
        # 【注】req_id_to_index：请求 id → req_states 行号。cached_reqs.num_computed_tokens 是调度器侧的已计算数；
        # 【注】prefill_len：该请求 prompt（需 prefill 的）长度。小于它说明还在分块 prefill。
        req_idx = runner.req_states.req_id_to_index[req_id]
        if (
            cached_reqs.num_computed_tokens[cached_reqs.req_ids.index(req_id)]
            < runner.req_states.prefill_len.np[req_idx]
        ):
            return None, "prompt tokens (prefill)"

        return req_id, None

    # 【注】launch：一个 megakernel 步的 host 侧全过程（不调用 vLLM 原 execute_model，而是手工复刻它需要的部分）。
    @classmethod
    def launch(cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput, req_id: str) -> None:
        """Run vLLM's bookkeeping of the step, then its launch, and leave the runner's state for sample_tokens."""
        # 【注】先处理上一个 pending launch：若其请求在本步结束，要在 finish_requests 释放请求行之前把它的 post_update 做掉。
        cls.retire_pending(runner, scheduler_output)
        # 【注】以下 6 行与 vLLM 原 execute_model 开头的请求记账完全相同：更新 PP 解码请求、结束请求、释放状态、加入新请求、
        # 【注】更新已有请求（含 num_computed、块表的暂存写入，以及新分配块的清零）、把暂存的块表写入应用到 GPU。
        runner.update_pp_decode_requests()
        runner.finish_requests(scheduler_output)
        runner.free_states(scheduler_output)
        runner.add_requests(scheduler_output)
        runner.update_requests(scheduler_output)  # also zeroes the newly allocated blocks
        runner.block_tables.apply_staged_writes()
        # 【注】gather_batch_req_state：从调度输出收集本步 batch 的每请求状态（token 数、idx_mapping 等）。T = 本步 token 数。
        batch_req_state, _ = runner.gather_batch_req_state(scheduler_output, False)
        T = batch_req_state.num_tokens
        # 【注】req_idx：请求在 req_states 中的行号（record 里用它算各种地址）。
        req_idx = runner.req_states.req_id_to_index[req_id]
        # 【注】can_book：本步输入能否由 kernel 的 OP_BOOK 写。take_pending：取出上一个 pending launch 要本次补做的工作。
        is_booked = cls.can_book(runner, batch_req_state)
        prev_launch = cls.take_pending(runner, req_idx, is_booked)
        # 【注】OP_BOOK 路径：只在 host 构造 InputBatch（指向 OP_BOOK 将写的缓冲区），不发任何 GPU kernel。
        if is_booked:  # the launch writes the step's inputs itself (OP_BOOK): prepare_inputs' host-side batch only
            input_batch = cls.own_inputs(runner, scheduler_output, batch_req_state, req_idx)
        # 【注】否则用 vLLM 的 prepare_inputs（会发 kernel 写 input_ids 等）和 gather_block_tables（把块表行拷到 input 块表）。
        # 【注】CUDAGraphMode.NONE：不走 CUDA graph（megakernel 本身就是一次 launch）。
        else:
            batch_desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=T, num_reqs=1)
            # the tokens: last sample, drafts
            input_batch = runner.prepare_inputs(scheduler_output, batch_req_state, batch_desc)
            runner.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=input_batch.num_reqs_after_padding
            )

        # 【注】英文注释：record 参数——host 侧的位置（异步调度下只是上界，kernel 读 GPU 上的）、M-RoPE 的 delta、GDN 记录份号、上一步的已提交数。
        # 【注】num_computed_tokens_np：host 侧的已计算数（按"全部 draft 都接受"乐观推进，推测，故为上界）。
        # the record: the host's position (an upper bound under asynchronous scheduling: the kernel reads the device's),
        # M-RoPE's delta, OP_GDNT's record parity and the committed count of the step before
        pos = int(runner.req_states.num_computed_tokens_np[req_idx])
        # 【注】rope_state.prefill_delta：多模态 M-RoPE 下，文本 token 的 M-RoPE 位置 = 普通位置 + delta（prefill 时算好的每请求常数）。
        rope_state = runner.model_state.rope_state
        delta = int(rope_state.prefill_delta.np[req_idx]) if rope_state is not None and rope_state.has_delta else 0
        # 【注】GDN 份号翻转：首次（None）写 0 份，之后每次在 0 / 1 之间交替。这在 launch 前就更新到字典里。
        parity = cls.gdnt_parities.get(req_id)
        cls.gdnt_parities[req_id] = 0 if parity is None else 1 - parity
        # 【注】num_accepted_tokens_gpu：vLLM postprocess_state 写的每请求已接受数（非混合模型可能没有这个属性）。
        num_accepted = getattr(runner.model_state, "num_accepted_tokens_gpu", None)
        # 【注】本次 launch 将使用的环槽（step.launch 内部会前移），提前记下给 ring_slot 等使用。
        slot = cls.step.slot  # the ring slot this launch's spec sampler writes (step.launch advances it)
        # 【注】上一块的已提交数从哪里读：上一步是 kernel 内采样的 launch → 它环槽里的 num_sampled（GPU 地址）；
        # 【注】否则 → vLLM 的 num_accepted_tokens_gpu[req_idx]（上一步 vLLM 的 postprocess_state 写的）；都没有则用 step 的默认值（1）。
        if cls.ring_slot is not None:  # the step before was a spec launch: its count in its ring slot
            committed_ptr = cls.step.ss_ring["num_sampled"][cls.ring_slot].data_ptr()
        else:
            committed_ptr = None if num_accepted is None else num_accepted.data_ptr() + INT32_BYTES * req_idx
        # 【注】本步 logits 视图 [T, vocab]；默认不在 kernel 内采样。
        logits = cls.step.logits[:T]
        spec_inputs = None  # without the spec sampler, vLLM's sampler or rejection sampler runs on the launch's logits
        # 【注】满足 SpecSampler 条件时收集采样输入，kernel 内完成拒绝采样。
        if cls.spec_sampler.is_applicable(runner, input_batch, logits):
            spec_inputs = cls.spec_sampler.inputs(runner, input_batch)

        # 【注】英文注释：draft 提议也放进本次 launch（基于 kernel 采样得到的 token），否则在本步之后由 draft 自己的 launch 或 vLLM 来提议。
        # 【注】条件：kernel 内采样 + ProposalLaunch.eligible_in_step（单请求、token 数 = draft 每轮查询数等）。
        # the proposal in the launch, on the spec sampler's tokens (else after the step, its own launch or vLLM's)
        draft_args = None
        if spec_inputs is not None and ProposalLaunch.eligible_in_step(runner, input_batch):
            step = cls.step

            # 【注】draft_args(slot)：返回该环槽对应的 draft 参数块 GPU 地址（参数块按环槽缓存，地址不变时不重建）。
            def draft_args(slot: int) -> int:
                return ProposalLaunch.hosted_args(runner, input_batch, step.aux, step.ss_ring, slot, step.tensors)

        # 【注】发起 megakernel。token_ptr 指向 vLLM 的 input_ids 缓冲区（OP_BOOK 或 prepare_inputs 已/将写入）；
        # 【注】mpos 三个分区都用 pos + delta（文本 token 的 t/h/w 位置相同）；committed_ptr 见上。
        launch_outputs = cls.step.launch(
            token_ptr=runner.input_buffers.input_ids.data_ptr(),
            pos=pos,
            mpos=[pos + delta] * MROPE_SECTIONS,
            n_tok=T,
            req_idx=req_idx,
            gdnt_first=parity is None,
            gdnt_parity=cls.gdnt_parities[req_id],
            committed_ptr=committed_ptr,
            spec_inputs=spec_inputs,
            book_req=req_idx if is_booked else None,
            prev_launch=prev_launch,
            draft_args=draft_args,
        )
        # 【注】告诉 draft 补丁：本次 launch 已经跑过提议，之后 propose 直接返回 speculator.draft_tokens。
        ProposalLaunch.is_fused = draft_args is not None
        cls.launches += 1
        launch_log.info(
            "decode megakernel launch %d: request %s, T %d, position %d, sampler %s, draft %s",
            cls.launches,
            req_id,
            T,
            pos,
            "in launch" if spec_inputs is not None else "vLLM's",
            "in launch" if draft_args else "vLLM's",
        )

        # 【注】记录本步输出供 sample 补丁取用；is_post_of_launch 让接下来的 postprocess_state 走 launch 分支。
        if spec_inputs is not None:
            cls.pending_spec_outputs = launch_outputs
        else:
            cls.pending_logits = logits
        cls.is_post_of_launch = True
        # 【注】英文注释：OP_BOOK 写输入的 kernel 内采样 launch，在 sample_tokens 中跳过 V2 的 draft 拷贝和已提交数写入，
        # 【注】下一次 launch 从 speculator 输出和本环槽读取它们。
        # 【注】ring_slot：用了 kernel 内采样就记下本槽；is_own_sample：kernel 内采样且 OP_BOOK；stale_row：自采样时记下需要在 vLLM 步前补的行。
        # a spec launch whose inputs OP_BOOK writes skips V2's draft copies and committed count in sample_tokens: the
        # next launch reads them from the speculator's output and this ring slot
        cls.ring_slot = slot if spec_inputs is not None else None
        cls.is_own_sample = spec_inputs is not None and is_booked
        cls.stale_row = (req_idx, slot) if cls.is_own_sample else None
        # 【注】伪造 V2 的 ExecuteModelState（vLLM execute_model 本来在末尾设置它，sample_tokens 读它）：
        # 【注】没有注意力元数据 / slot mapping（kernel 不需要）；hidden_states 用 step.hidden[:T]（只作识别标记）；
        # 【注】aux_hidden_states 是 draft 需要的 aux 残差（kernel 写出）。
        runner.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=cls.step.hidden[:T],
            aux_hidden_states=[residual[:T] for residual in cls.step.aux] or None,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=None,
            routed_experts=None,
        )

    # 【注】retire_pending：pending launch 的请求在本步结束时，立即用 V2 的 post_update 补做，防止它的请求行被复用后再写错行。
    @classmethod
    def retire_pending(cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput) -> None:
        """Apply the pending launched step's post_update now if its request ends, before its row is reused."""
        pending = cls.pending_launch
        # 【注】posted 标记已做过，之后 take_pending / sync 不再重复。
        if pending is not None and not pending.get("posted") and pending["req_id"] in scheduler_output.finished_req_ids:
            cls.post_update(runner, pending)
            pending["posted"] = True

    # 【注】can_book：OP_BOOK 只实现了"单请求、过了 prompt、每步一个新采样 token"的 prepare_inputs 逻辑，
    # 【注】所以排除：自适应验证、prefill、DCP（解码上下文并行）、PP、PCP（prefill 上下文并行）、model_config.rswa_window（某种滑动窗口注意力配置，推测）、每步多于一个新采样 token 的模型状态。
    @classmethod
    def can_book(cls, runner: GPUModelRunner, state: BatchReqState) -> bool:
        """Whether the launch writes the step's inputs itself (OP_BOOK), V2's prepare_inputs writing nothing else."""
        return (
            cls.step.has_book_op
            and runner.adaptive_verification is None
            and not state.has_prefill
            and not runner.use_dcp
            and not runner.use_pp
            and runner.pcp_manager is None
            and runner.model_config.rswa_window is None
            and runner.model_state.num_new_sampled_tokens_per_step == 1
        )

    # 【注】take_pending：把 pending_launch（上一个自采样 launch）交给本次 launch 收尾，返回给 step.launch 的 prev_launch 字典（或 None）。
    @classmethod
    def take_pending(cls, runner: GPUModelRunner, req_idx: int, is_booked: bool) -> dict | None:
        """The pending launched step's post_update and outputs that this launch applies (OP_PREV), else None."""
        if cls.pending_launch is None:
            return None

        # 【注】取出并清空 pending。
        pending, cls.pending_launch = cls.pending_launch, None
        # 【注】has_post：还没 post 过、本次走 OP_BOOK、且是同一请求行 → 由本次 launch 的 OP_BOOK（last_sampled、num_computed）
        # 【注】和 OP_PREV（all_token_ids、total_len、bin_counts）代做 post_update。
        has_post = not pending.get("posted") and is_booked and pending["req"] == req_idx
        # 【注】不能代做又还没做过 → 现在在 host 侧用 V2 的 post_update kernel 做（它在本次 megakernel 之前进入同一流）。
        if not (has_post or pending.get("posted")):
            cls.post_update(runner, pending)
        # 【注】has_output：get_output 还没有自己拷过 → 让 OP_PREV 把输出写进 host 环。
        has_output = not pending["output"].is_copied
        # 【注】两件事都不需要就不带 prev_launch。
        if not (has_post or has_output):
            return None

        # 【注】分配新的标志序号（int32 内回绕）；若要写输出，把序号告诉 LaunchedOutput，它的 get_output 就等这个值。
        cls.seq = (cls.seq + 1) & cls.SEQ_MASK
        if has_output:
            pending["output"].seq = cls.seq

        # 【注】字段含义见 step.py 的 BK_PREV 打包：slot / T / req / out / post / seq。
        return dict(
            slot=pending["slot"],
            T=pending["T"],
            req=pending["req"],
            out=int(has_output),
            post=int(has_post),
            seq=cls.seq,
        )

    # 【注】own_inputs：在不发 GPU kernel 的前提下构造 V2 的 InputBatch，其张量指向 OP_BOOK 将写入的 input_buffers。
    # 【注】vLLM 后续代码（采样、propose、prompt logprobs 等）只读这个 InputBatch 的字段，与 prepare_inputs 产出的等价。
    @classmethod
    def own_inputs(
        cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput, state: BatchReqState, req_idx: int
    ) -> InputBatch:
        """V2's InputBatch of the step over the buffers OP_BOOK writes, with no kernel launched."""
        # 【注】单请求 batch 的常量索引张量（只依赖 req_idx 和 T），按 (req_idx, T) 缓存，避免每步 H2D 拷贝：
        # 【注】idx_mapping（batch 行 → 请求行）、expanded_idx_mapping（每个 token → 请求行）、expanded_local_pos（token 在请求内的序号）、
        # 【注】query_start_loc（[0, T]）、logits_indices（0..T-1，每个 token 都出 logits）、cu_num_logits（[0, T]）。
        T = state.num_tokens
        constants = cls.const_inputs.get((req_idx, T))
        if constants is None:
            device = runner.device
            constants = dict(
                idx_mapping=torch.tensor([req_idx], dtype=torch.int64, device=device),
                expanded_idx_mapping=torch.full((T,), req_idx, dtype=torch.int64, device=device),
                expanded_local_pos=torch.arange(T, dtype=torch.int32, device=device),
                query_start_loc=torch.tensor([0, T], dtype=torch.int32, device=device),
                logits_indices=torch.arange(T, dtype=torch.int64, device=device),
                cu_num_logits=torch.tensor([0, T], dtype=torch.int32, device=device),
            )
            cls.const_inputs[(req_idx, T)] = constants

        # 【注】num_computed：host 侧已计算数（上界）；bounds：CPU 端的 [0, T]。
        input_buffers = runner.input_buffers
        num_computed = runner.req_states.num_computed_tokens_np[state.idx_mapping_np]
        bounds = np.array([0, T], dtype=np.int32)

        # 【注】InputBatch 字段：num_draft_tokens = T - 1；input_ids / positions / is_padding / seq_lens 都是 input_buffers 的切片
        # 【注】（数据由 OP_BOOK 在 kernel 里写）；seq_lens_cpu_upper_bound = 已计算数 + T；has_prefill = False 等。
        return InputBatch(
            req_ids=state.req_ids, num_reqs=1, num_reqs_after_padding=1, idx_mapping=constants["idx_mapping"],
            idx_mapping_np=state.idx_mapping_np, expanded_idx_mapping=constants["expanded_idx_mapping"],
            expanded_local_pos=constants["expanded_local_pos"], num_scheduled_tokens=state.num_scheduled_tokens,
            num_tokens=T, num_tokens_after_padding=T, num_draft_tokens=T - 1,
            num_draft_tokens_per_req=np.array([T - 1], dtype=np.int32), query_start_loc=constants["query_start_loc"],
            query_start_loc_np=bounds, seq_lens=input_buffers.seq_lens[:1],
            seq_lens_cpu_upper_bound=torch.from_numpy((num_computed + T).astype(np.int32)), dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed, prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np,
            has_prefill=False, max_seq_len_np=None, input_ids=input_buffers.input_ids[:T],
            positions=input_buffers.positions[:T], is_padding=input_buffers.is_padding[:T],
            logits_indices=constants["logits_indices"], cu_num_logits=constants["cu_num_logits"],
            cu_num_logits_np=bounds, has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=None, max_query_len=None,
        )  # fmt: skip

    # 【注】sync：回退到 vLLM 原生步之前调用，把 V2 的请求状态补到与最后一次 launch 一致。
    @classmethod
    def sync(cls, runner: GPUModelRunner) -> None:
        """Before a vLLM step, make V2's request states current with the last launched step."""
        # 【注】ring_slot 失效：vLLM 步之后不再从环槽读已提交数。
        cls.ring_slot = None
        # 【注】pending launch 的 post_update 在这里用 V2 kernel 补做；它的输出交给 get_output 自己拷（不会再有 OP_PREV 写它）。
        if cls.pending_launch is not None:  # its post_update here, its outputs copied by get_output
            pending, cls.pending_launch = cls.pending_launch, None
            if not pending.get("posted"):
                cls.post_update(runner, pending)
        if cls.stale_row is None:
            return

        # 【注】英文注释：补做自采样 launch 跳过的两份拷贝：
        # 【注】speculator 输出的 draft（第 0 行）→ req_states.draft_tokens[请求行]；环槽的 num_sampled（至少为 1，与 vLLM postprocess_state 一致）→ num_accepted_tokens_gpu。
        # the copies the own-sample launch skipped: the drafts and the accepted count of its request row
        (req_idx, slot), cls.stale_row = cls.stale_row, None
        runner.req_states.draft_tokens[req_idx] = runner.speculator.draft_tokens[0]
        runner.model_state.num_accepted_tokens_gpu[req_idx] = cls.step.ss_ring["num_sampled"][slot].clamp(min=1)

    # 【注】launched_sample_tokens：V2 sample_tokens 的精简版，用于自采样的 launch 步。
    # 【注】与原版的区别：不调用 postprocess_sampled 里的 post_update（推迟到下一次 launch 或 sync）；用 LaunchedOutput（不发 D2H 拷贝）；
    # 【注】不把 draft 拷进 req_states.draft_tokens（OP_BOOK 直接读 speculator 输出）。
    @classmethod
    def launched_sample_tokens(
        cls, runner: GPUModelRunner, grammar_output: GrammarOutput | None
    ) -> LaunchedOutput | None:
        """V2's sample_tokens for a launched spec step, without the drafts' copy into the request states."""
        # 【注】没有 execute 状态说明之前的 execute_model 失败了，与 V2 一致返回 None。
        execute_state = runner.execute_model_state
        if execute_state is None:
            return None

        input_batch, hidden_states, aux_hidden_states = (
            execute_state.input_batch,
            execute_state.hidden_states,
            execute_state.aux_hidden_states,
        )
        runner.execute_model_state = None
        # 【注】runner.sample（已补丁）返回 kernel 写在环槽里的采样结果。
        sampler_output, num_sampled, num_rejected = runner.sample(hidden_states, input_batch, grammar_output)
        # 【注】prompt logprobs：与 V2 相同（verify 步一般没有）。
        prompt_logprobs_dict = runner.prompt_logprobs_worker.compute_prompt_logprobs(
            runner.model.compute_logits,
            hidden_states,
            input_batch,
            runner.req_states.all_token_ids.gpu,
            runner.req_states.num_computed_tokens.gpu,
            runner.req_states.prompt_len.np,
        )
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            sampled_token_ids=None,
            prompt_logprobs_dict=prompt_logprobs_dict,
        )
        # 【注】构造 LaunchedOutput（指向 host 环的 cls.ring_slot 槽），并登记为 pending_launch，等下一次 launch 或 sync 收尾。
        async_output = LaunchedOutput(model_runner_output, sampler_output, cls.step, cls.ring_slot)
        cls.pending_launch = dict(
            slot=cls.ring_slot,
            T=input_batch.num_tokens,
            req=int(input_batch.idx_mapping_np[0]),
            req_id=input_batch.req_ids[0],
            output=async_output,
        )

        # 【注】多模态 draft 需要的 embedding（与 V2 相同）。
        mm_inputs = None
        if runner.speculator.supports_mm_inputs:
            mm_inputs = runner.model_state.gather_mm_embeddings(input_batch, draft_lookahead=1)
        # 【注】英文注释：V2 的 post_update 由下一次 launch 的 OP_PREV（或 vLLM 步前的 sync）做；下一次 launch 从环槽读已提交数。
        # 【注】这里仍调用 postprocess_state（已补丁），由于 is_post_of_launch 且 ring_slot 非 None，它直接返回、什么都不写。
        # V2's post_update is the next launch's OP_PREV (or a vLLM step's sync); the next launch reads the committed
        # counts from the ring slot
        runner.model_state.postprocess_state(
            input_batch.idx_mapping, num_sampled, runner.req_states.num_computed_tokens.gpu
        )
        # 【注】draft 提议：与 V2 相同的调用；若本次 launch 已融合 draft（ProposalLaunch.is_fused），propose 补丁直接返回 speculator.draft_tokens。
        states = runner.sampler.sampling_states
        spec_hidden_states = hidden_states  # as V2: a model may override the drafter's hidden states
        if hasattr(runner.model, "get_mtp_target_hidden_states"):
            spec_hidden_states = runner.model.get_mtp_target_hidden_states()[: hidden_states.shape[0]]
        with use_workspace_lane(runner._draft_workspace_lane):
            draft_tokens = runner.speculator.propose(
                input_batch,
                execute_state.attn_metadata,
                execute_state.slot_mappings_by_layer,
                spec_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                runner.req_states.last_sampled_tokens,
                runner.req_states.next_prefill_tokens,
                states.temperature.gpu,
                states.seeds.gpu,
                mm_inputs=mm_inputs,
            )
        # 【注】把 draft 交给 draft_tokens_handler（引擎下一步调度用）；V2 原版在这之前还会写 req_states.draft_tokens，这里省略（见 stale_row）。
        runner.draft_tokens_handler.set_draft_tokens(input_batch, draft_tokens)
        model_runner_output.kv_connector_output = runner.kv_connector.post_forward(execute_state.finished_req_ids)
        model_runner_output.ec_connector_output = execute_state.ec_connector_output

        return async_output

    # 【注】post_update：用 V2 自己的 post_update kernel 补做某个 launch 步的请求状态更新，输入取自其环槽：
    # 【注】更新 num_computed（+ T - 被拒数）、last_sampled、all_token_ids、total_len、bin_counts。
    # 【注】idx_mapping 和 query_start_loc 用临时构造的 GPU 张量（会有小的 H2D 拷贝，但这是非常规路径）。
    @classmethod
    def post_update(cls, runner: GPUModelRunner, pending: dict) -> None:
        """Apply V2's post_update of a launched step's request from its ring slot."""
        ring, slot, T, device = cls.step.ss_ring, pending["slot"], pending["T"], runner.device
        req_states, sampler = runner.req_states, getattr(runner, "sampler", None)
        bin_counts = (
            sampler.penalties_state.output_bin_counts if runner.is_last_pp_rank and sampler is not None else None
        )

        post_update(
            torch.tensor([pending["req"]], dtype=torch.int32, device=device),
            req_states.num_computed_tokens.gpu,
            req_states.last_sampled_tokens,
            bin_counts,
            ring["sampled"][slot : slot + 1, :T],
            ring["num_sampled"][slot : slot + 1],
            ring["num_rejected"][slot : slot + 1],
            torch.tensor([0, T], dtype=torch.int32, device=device),
            req_states.all_token_ids.gpu,
            req_states.total_len.gpu,
        )
