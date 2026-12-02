# 【注】本文件是 draft megakernel 与 vLLM 的接口：给 vLLM 的 DFlash2Speculator 打猴子补丁（monkey patch），让单请求 verify step 的提议
# 【注】改由 draft megakernel 完成，其余情况（prefill 分块、dummy run、多请求 batch）仍走 vLLM 原来的 propose。
# 【注】两种运行方式：
# 【注】  非融合（独立 launch）：vLLM 在 target 前向与采样之后调用 speculator.propose → 补丁里 launch()，在同一 CUDA stream 上
# 【注】    单独发起一次 draft kernel，读本步 target 的 aux hidden state 和采样结果，写出 draft token；
# 【注】  融合：nvfp4/runner.py 在发起 target 的 decode megakernel（DecodeStep）时，若 eligible_in_step 成立，就通过 hosted_args
# 【注】    提供 draft 的 DkArgs 地址，draft 的指令在同一次 launch 里、target 的 spec sampler 之后执行；随后 vLLM 照常调用 propose 时，
# 【注】    补丁看到 is_fused 就直接返回已写好的 draft_tokens，不再发 kernel。
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.proposal import DraftProposal
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.schedule import ARGS_WORDS, ArgBlocks
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.weights import DraftWeights
from pear.models.qwen3_5.deploy.blackwell.nvfp4.step import RING

if TYPE_CHECKING:  # annotations only
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


# 【注】ProposalLaunch：全部是类属性 / 类方法（每个进程一个 speculator，张量并行 = 1），没有实例。
class ProposalLaunch:
    """vLLM's DFlash 2 speculator patched to run a single request's verify-step proposal as one launch of the draft
    megakernel (DraftProposal), every other proposal (prefill chunks, dummy runs, batches) as vLLM's."""

    # One speculator per process (tensor parallel 1): its proposal, built once the draft's KV caches exist, and its own
    # launch's StepArgs block with the key of the tensors the block points to
    # 【注】proposal：DraftProposal（KV cache 分配好后才构建）；step_args：独立 launch 用的 StepArgs（CPU int64 [20]）；
    # 【注】step_args_key：生成 step_args 时各张量的地址，地址没变就复用，避免每步重建。
    proposal: DraftProposal | None = None
    step_args: torch.Tensor | None = None
    step_args_key: tuple | None = None
    # The proposal hosted in the verify step's launch (DecodeStep with the draft attached): its DkArgs blocks per ring
    # slot of the step's sampler outputs (device memory), each slot's key and block address, and whether the last
    # launch ran it (propose then returns its drafts)
    # 【注】hosted_blocks：device int64 [RING, 38]，每个 ring slot 一份完整 DkArgs（融合时 megakernel 通过指针读它）。
    # 【注】RING = 4（nvfp4/step.py）：spec sampler 的输出按 4 个 ring slot 轮转，多个 launch 可同时在途；每个 slot 的参数块指向该 slot 的采样输出。
    # 【注】hosted_keys / hosted_ptrs：每个 slot 的缓存键与参数块地址。is_fused：最近一次 target launch 是否已经跑了提议。
    hosted_blocks: torch.Tensor | None = None
    hosted_keys: list[tuple | None] = [None] * RING
    hosted_ptrs: list[int] = [0] * RING
    is_fused: bool = False

    # 【注】install：替换两个 vLLM 方法。原方法先保存下来，补丁内部再调用它们。
    @classmethod
    def install(cls) -> None:
        """Patch the worker's KV cache initialization (the proposal's build) and the speculator's propose."""
        vllm_initialize = gpu_worker.Worker.initialize_from_config
        vllm_propose = DFlash2Speculator.propose

        # 【注】KV cache 初始化完成后（draft 的 KV cache 此时才存在）立即构建提议。
        def initialize_from_config(self, kv_cache_config):
            vllm_initialize(self, kv_cache_config)
            cls.ensure(self.model_runner)

        # 【注】替换后的 propose，签名与 vLLM 的 DFlash2Speculator.propose 相同。三条路径按顺序判断：
        def propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            num_tokens_across_dp=None,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=None,
            is_profile=False,
        ):
            # 【注】(1) 融合：本步的 target launch 已经跑了提议，draft token 已在 self.draft_tokens 里；清掉标志，直接返回前 num_reqs 行。
            if cls.is_fused and not dummy_run:  # the step's launch ran the proposal: its drafts are in the buffers
                cls.is_fused = False
                return self.draft_tokens[: input_batch.num_reqs]
            # 【注】(2) 独立 launch：单请求 verify step（且不是 dummy run），发一次 draft megakernel，返回同一个输出缓冲。
            if cls.is_eligible(self, input_batch, aux_hidden_states, dummy_run):
                cls.launch(
                    self,
                    input_batch,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                )
                return self.draft_tokens[: input_batch.num_reqs]

            # 【注】(3) 其它情况：调用 vLLM 原来的 propose（此时 draft 权重已被 write_back 成 4-bit 值，两条路径用的是同一套权重）。
            return vllm_propose(
                self,
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                num_tokens_across_dp,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile,
            )

        # 【注】把补丁装到类上（影响本进程里所有实例）。
        gpu_worker.Worker.initialize_from_config = initialize_from_config
        DFlash2Speculator.propose = propose

    # 【注】ensure：若 runner 的 speculator 是 DFlash2Speculator 且尚未构建，就构建提议并分配 hosted_blocks；否则返回已有的（或 None）。
    # 【注】nvfp4/runner.py 的 initialize_from_config 也会调用它，确认 draft 的 nstep + 1 等于 megakernel 的 verify 行数 NT。
    @classmethod
    def ensure(cls, runner: GPUModelRunner) -> DraftProposal | None:
        """The process's proposal over the runner's speculator (built once its KV caches exist), or None."""
        if cls.proposal is None and isinstance(runner.speculator, DFlash2Speculator):
            cls.proposal = cls.build(runner.speculator, runner.model)
            cls.hosted_blocks = torch.zeros(RING, ARGS_WORDS, dtype=torch.int64, device=runner.speculator.device)

        return cls.proposal

    # 【注】build：从 vLLM 已加载的对象里取出构建 DraftProposal 需要的一切。
    @staticmethod
    def build(speculator: DFlash2Speculator, target_model: torch.nn.Module) -> DraftProposal:
        """The proposal over the speculator's draft model, the target's embedding and LM head, the draft's KV caches."""
        # 【注】draft 每层的 KV cache 张量：按 draft 模型给出的层名，从 vLLM 的 attention 层对象上取 kv_cache。
        layers = get_layers_from_vllm_config(speculator.vllm_config, AttentionLayerBase)
        caches = [layers[name].kv_cache for name in speculator.model.get_draft_kv_cache_layer_names()]
        # 【注】draft 所在 KV cache group 的规格：block_size（页大小）和 sliding_window（窗口大小）。
        kv_cache_spec = speculator.kv_cache_config.kv_cache_groups[speculator.draft_kv_cache_group_id].kv_cache_spec
        # 【注】draft 的 bf16 权重 + target 的 embedding 与 NVFP4 LM head。
        weights = DraftWeights.from_vllm(speculator.model, target_model.get_language_model())
        proposal = DraftProposal(
            weights,
            caches,
            vocab=speculator.vocab_size,
            mask_token=speculator.parallel_drafting_token_id,
            max_model_len=speculator.max_model_len,
            kv_block=kv_cache_spec.block_size,
            window=kv_cache_spec.sliding_window,
            device=speculator.device,
            nstep=speculator.num_speculative_steps,
        )

        # 【注】把 draft 投影在 vLLM 里的 bf16 权重原地替换成量化再反量化的值，使 vLLM 原生 draft 路径与 kernel 结果一致。
        # the 4-bit draft everywhere: vLLM's own draft paths (prefill, other shapes) run on the kernel's weights
        weights.write_back(proposal.fp4_weights)
        # 【注】vLLM 的 draft 模型另存了一份 K / V 融合权重（qkv 权重行的拷贝），权重被替换后必须重建，否则还是旧值。
        speculator.model.model._build_fused_kv_buffers()  # rebuilt: its fused K / V weight is a copy of the qkv rows

        return proposal

    # 【注】eligible_in_step：本次 target launch 能否顺带跑提议。条件：提议已构建、speculator 是 DFlash2、单请求、本步 token 数 =
    # 【注】num_query_per_req（即 verify step：anchor + 全部 draft），且 kernel 的 nstep + 1 与之相等。
    @classmethod
    def eligible_in_step(cls, runner: GPUModelRunner, input_batch: InputBatch) -> bool:
        """Whether a verify step's launch hosts the proposal (is_eligible's conditions, for the step's launch)."""
        speculator = runner.speculator

        return (
            cls.proposal is not None
            and isinstance(speculator, DFlash2Speculator)
            and input_batch.num_reqs == 1
            and input_batch.num_tokens == speculator.num_query_per_req
            and cls.proposal.nstep + 1 == speculator.num_query_per_req
        )

    # 【注】hosted_args：返回融合 launch 用的 DkArgs 的 device 地址。由 runner 里的 draft_args(slot) 回调在 DecodeStep.launch 时调用；
    # 【注】slot 是本次 launch 的 spec sampler 要写的 ring slot。
    @classmethod
    def hosted_args(
        cls,
        runner: GPUModelRunner,
        input_batch: InputBatch,
        aux: list[torch.Tensor],
        ring: dict[str, torch.Tensor],
        slot: int,
        step_tensors: dict[str, torch.Tensor],
    ) -> int:
        """The proposal's DkArgs block's device address in a step launch whose spec sampler writes ring slot `slot`."""
        # ring: the step's SS_RING outputs; step_tensors: the step's schedule, whose lists hold the draft's instructions
        # 【注】states：vLLM 采样器的状态（每个请求的 seed、temperature）；block_table：draft KV cache group 的 block table（[请求][block]）。
        speculator, states = runner.speculator, runner.sampler.sampling_states
        block_table = speculator.block_tables.input_block_tables[speculator.draft_kv_cache_group_id]
        # a slot's block is rewritten only when one of its tensors moved: the key is their base addresses, so that a
        # hit (the steady state) builds no views
        # 【注】键 = 本步 token 数、aux 的行步长，以及参数块里每个指针的基地址；缓存命中时直接返回旧地址，连切片视图都不用建。
        key = (
            input_batch.num_tokens,
            aux[0].stride(0),
            input_batch.positions.data_ptr(),
            input_batch.idx_mapping.data_ptr(),
            ring["sampled"].data_ptr(),
            ring["num_rejected"].data_ptr(),
            ring["num_sampled"].data_ptr(),
            runner.req_states.next_prefill_tokens.data_ptr(),
            states.seeds.gpu.data_ptr(),
            states.temperature.gpu.data_ptr(),
            block_table.data_ptr(),
            speculator.draft_tokens.data_ptr(),
            speculator.draft_logits.data_ptr(),
            speculator._cached_candidate_ids.data_ptr(),
            speculator._selector_scores.data_ptr(),
            step_tensors["instrs"].data_ptr(),
            *[hidden_states.data_ptr() for hidden_states in aux],
        )
        if cls.hosted_keys[slot] == key:
            return cls.hosted_ptrs[slot]

        # the anchor from the slot's sampled row (bonus_row), the rest as V2 passes them to propose
        # 【注】融合时的 StepArgs：num_rejected / num_sampled 取本 slot 的那个元素；last_sampled 取本 slot 的采样行 int64 [NT]，
        # 【注】bonus_row=True 让 kernel 用该行第 num_sampled - 1 个 token 作 anchor（即 target 本步最后接受 / 采样出的 token）。
        step_args = ArgBlocks.step(
            aux=aux, n_ctx=input_batch.num_tokens, positions=input_batch.positions,
            num_rejected=ring["num_rejected"][slot : slot + 1], num_sampled=ring["num_sampled"][slot : slot + 1],
            idx_mapping=input_batch.idx_mapping, last_sampled=ring["sampled"][slot],
            next_prefill=runner.req_states.next_prefill_tokens, seeds=states.seeds.gpu,
            temperature=states.temperature.gpu, block_table=block_table, draft_tokens=speculator.draft_tokens,
            draft_logits=speculator.draft_logits, cached_cand=speculator._cached_candidate_ids,
            sel_scores=speculator._selector_scores, bonus_row=True,
        )  # fmt: skip

        # the step's instruction lists with the proposal's own descriptors, counters and epoch (those of its own launch)
        # 【注】DkArgs 里的 instrs / sm_off 换成 target step 拼接后的总指令表（draft 指令已 relocated 并接在每个 SM 的 step 指令之后），
        # 【注】descs / counters / ctr_count / epoch / progress 仍是 draft 自己的（与独立 launch 共用同一套状态）。
        proposal = cls.proposal
        schedule = {**proposal.tensors, "instrs": step_tensors["instrs"], "sm_off": step_tensors["sm_off"]}
        # 【注】ArgBlocks.args 在 CPU 上拼出 38 个 int64，再拷进 device 上本 slot 的参数块。
        cls.hosted_blocks[slot].copy_(
            ArgBlocks.args(schedule=schedule, ssq=proposal.ssq, step=step_args, tab=proposal.tables)
        )
        cls.hosted_keys[slot], cls.hosted_ptrs[slot] = key, cls.hosted_blocks[slot].data_ptr()

        return cls.hosted_ptrs[slot]

    # 【注】is_eligible：能否独立 launch。条件：提议已构建、不是 dummy run、拿到了 target 的 aux hidden state、单请求、本步 token 数 = num_query_per_req。
    @classmethod
    def is_eligible(
        cls,
        speculator: DFlash2Speculator,
        input_batch: InputBatch,
        aux_hidden_states: list[torch.Tensor] | None,
        dummy_run: bool,
    ) -> bool:
        """Whether the proposal runs as its own launch: a verify step of one request, not a dummy run."""
        return (
            cls.proposal is not None
            and not dummy_run
            and aux_hidden_states is not None
            and input_batch.num_reqs == 1
            and input_batch.num_tokens == speculator.num_query_per_req
        )

    # 【注】launch：独立发起一次提议。参数都是 vLLM 传给 propose 的张量：aux（target 各 aux 层在本步 token 上的 hidden，bf16 [n_ctx, 5120]）、
    # 【注】num_sampled / num_rejected（本步接受情况）、last_sampled（各请求最后采样的 token）、next_prefill_tokens、temperature、seeds。
    @classmethod
    def launch(
        cls,
        speculator: DFlash2Speculator,
        input_batch: InputBatch,
        aux: list[torch.Tensor],
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
    ) -> None:
        """The proposal's own launch, its StepArgs block rebuilt only when one of its tensors moved."""
        # 【注】draft KV cache group 在 vLLM 输入 block table 里的那张表。
        block_table = speculator.block_tables.input_block_tables[speculator.draft_kv_cache_group_id]
        tensors = (
            *aux,
            input_batch.positions,
            num_rejected,
            num_sampled,
            input_batch.idx_mapping,
            last_sampled,
            next_prefill_tokens,
            seeds,
            temperature,
            block_table,
            speculator.draft_tokens,
            speculator.draft_logits,
            speculator._cached_candidate_ids,
            speculator._selector_scores,
        )
        # 【注】缓存键 = 所有张量地址 + aux 行步长 + token 数；vLLM 的缓冲通常是常驻的，所以稳态下不重建 StepArgs。
        key = tuple(tensor.data_ptr() for tensor in tensors) + (aux[0].stride(0), input_batch.num_tokens)
        if key != cls.step_args_key:
            # 【注】kernel 按固定 dtype 读这些指针（见 csrc StepArgs），dtype 不符直接报错，而不是让 kernel 读错数据。
            for tensor, dtype in (
                (input_batch.positions, torch.int64),
                (num_rejected, torch.int32),
                (num_sampled, torch.int32),
                (input_batch.idx_mapping, torch.int64),
                (last_sampled, torch.int64),
                (next_prefill_tokens, torch.int32),
                (seeds, torch.int64),
                (temperature, torch.float32),
            ):
                assert tensor.dtype == dtype, f"the kernel reads {dtype}, vLLM passed {tensor.dtype}"
            # 【注】独立 launch 的 StepArgs：bonus_row 默认 False，anchor 取 last_sampled[请求]（vLLM 的请求状态）。
            cls.step_args = ArgBlocks.step(
                aux=aux, n_ctx=input_batch.num_tokens, positions=input_batch.positions, num_rejected=num_rejected,
                num_sampled=num_sampled, idx_mapping=input_batch.idx_mapping, last_sampled=last_sampled,
                next_prefill=next_prefill_tokens, seeds=seeds, temperature=temperature, block_table=block_table,
                draft_tokens=speculator.draft_tokens, draft_logits=speculator.draft_logits,
                cached_cand=speculator._cached_candidate_ids, sel_scores=speculator._selector_scores,
            )  # fmt: skip
            cls.step_args_key = key

        # 【注】在当前 stream 上发 kernel，结果异步写进 speculator.draft_tokens / draft_logits 等缓冲。
        cls.proposal.launch(cls.step_args)
