# 【注】本文件把 DFlash 2 draft 的一次“提议”（proposal）组装成 draft megakernel 的一次 launch：
# 【注】  __init__ 时：量化权重 → 分配全部中间缓冲（buffers）→ 用 DraftSchedule 按执行顺序排出所有 op（build）→ finalize 成 device 张量；
# 【注】  每个 verify step：独立 launch 时调用 launch(step_args)；融合时不调用它，而是由 target megakernel 在同一次 launch 里执行这些指令
# 【注】  （指令列表由 DecodeStep 拼接，参数块由 speculator.py 的 hosted_args 准备）。
# 【注】一次提议的数据流：
# 【注】  fc(target 的 aux hidden) → ctx（本步提交 token 的 context 行）；
# 【注】  每层 decoder：a_kp → qkv → attention → o → m_kp → gate_up → down（a_kp / m_kp 产生 conv 的动态系数，见下）；
# 【注】  最后 final norm → sel_proj（selector 的低秩投影）和 LM head（每个 mask 位置的 top-16 候选）→ select（walk 出 draft token）。
# 【注】DFlash 2 的 conv：沿 query block 的 token 方向做 2-tap 因果卷积 y[t] = c0[t] * x[t] + c1[t] * x[t-1]，每 16 个通道一组（320 组），
# 【注】系数 c_tap = base_kernel[side][tap] + kernel_projection(x)[t][side][tap][group]；side 0 作用在 qkv / gate_up 的输入上，
# 【注】side 1 作用在 o / down 的输出上（加残差之前）（见 csrc dk_operand.cuh conv_values、common/csrc/dk_finish.cuh finish_resid）。
import math

import torch

from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.quant import Fp4Weight
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.schedule import (
    NB,
    NO_CTR,
    QB,
    QKV_SLOTS,
    ArgBlocks,
    BSrc,
    DraftSchedule,
    Epi,
    Resid,
)
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.weights import DraftWeights

# 【注】draft 的固定形状，必须与 csrc dk_layout.cuh 的编译期常量一致：hidden 5120、MLP 中间维 17408、32 个 query head、8 个 KV head、head dim 128。
HID, INTER, NQH, NKVH, HDIM = 5120, 17408, 32, 8, 128  # the DFlash 2 head's sizes (csrc dk_layout.cuh)
# 【注】NSTEP = 7：一次最多 7 个 draft token；TOPK = 16：LM head 给每个 mask 位置留 16 个候选；RANK = 256：selector 的低秩维（sel_proj 输出维、codebook 列数）。
NSTEP, TOPK, RANK = QB - 1, 16, 256  # drafts per proposal at most, candidates per position, the selector's rank
# 【注】GQA：一个 KV head 服务 4 个 query head，每个 head 有 8 个 token 行，所以每个 KV head 有 32 个 query 行（row = g * QB + t）。
ATT_ROWS = (NQH // NKVH) * QB  # query rows per KV head (4 heads x the block's tokens)
# 【注】attention 一个 item 最多 112 个 key（smem 容量），一个 KV head 最多分 32 片（common/csrc/dk_attention.cuh）。
ATT_MAXK, ATT_MAX_SPLITS = 112, 32  # an attention item's keys and a head's splits at most (dk_attention.cuh)
# 【注】attention 用 exp2 做 online softmax，所以 softmax scale 预先乘上 log2(e)。
LOG2E = 1.4426950408889634  # (the attention's softmax in base 2)
# 【注】以下三个常量用来复现 FlashInfer 的 radix top-k（多 CTA 版）如何把一行 logits 切块，从而复现它在并列值时的先后顺序：
# 【注】每个 CTA 1024 线程、每次 16 字节读 8 个 bf16；固定 smem = 直方图 256 + 后缀和 256 + 5 个标量（uint32）；cub 扫描的 smem 上界。
TOPK_THREADS, TOPK_VEC = 1024, 8  # FlashInfer's radix top-k: CTA threads, bf16 values per 16-byte load
TOPK_FIXED_WORDS = 256 + 256 + 5  # its histogram, suffix sums and scalars (uint32)
TOPK_SCAN_BYTES = 4 * (TOPK_THREADS + TOPK_THREADS // 32)  # cub's raking scan storage for 1024 threads (upper bound)


# 【注】DraftProposal：持有 draft 的量化权重、所有中间缓冲、调度表（schedule / tensors）和常量表（tables），
# 【注】对外只有 launch(step_args) 一个运行入口；speculator.py 负责每步拼 StepArgs 并决定是否走它。
class DraftProposal:
    """The DFlash 2 draft's proposal as one launch of the draft megakernel: the context update of the committed tokens,
    the block forward, the candidates, the selector's walk and the draft logits (csrc/)."""

    # 【注】NOGATE 里的 GEMV 不等本 SM 上一条 GEMV 的释放就开始流权重（F_NOGATE）。只有 LM head：它前面的 sel_proj 只把结果交给 selector，
    # 【注】LM head 的权重（vocab 行，最大的一个 op）可以尽早开始搬。
    # the GEMVs whose weights stream without waiting for the release of the SM's previous GEMV (add_gemv's is_gated),
    # by their names in build: the LM head (the selector projection before it releases only to the selector)
    NOGATE = frozenset({"lm_head"})
    # 【注】conv 的分组数 320 = 5120 / 16；kernel projection 每个 token 输出 2 side x 2 tap x 320 组 = 1280 个系数（a_kp / m_kp 的行数）。
    CONV_GROUPS = 320  # the kernel projections' groups per (side, tap) (csrc dk_layout.cuh CONV_GROUPS)
    # 【注】激活全局 scale 固定为 1：激活量化成 NVFP4 时只用每 16 个值一个的 e4m3 block scale。于是 GEMV 的 alpha = 1 / 权重全局 scale。
    # the projections run in 4-bit (NVFP4 weights quantized at load, NVFP4 activations): the activations' global scale
    # per projection (the e4m3 block scales alone at 1)
    ACT_GS = 1.0
    # 【注】down 的 K = 17408，即 68 个 chunk；限制每个 band 34 个 chunk，正好切成 2 个 band。
    # down's bands' chunks at most: its K chunks in 2 bands of 34, so that an SM's stages touch at most 2 M tiles of at
    # most 6 split-K parts each
    DOWN_BAND_CHUNKS = 34

    # 【注】每次 launch 的输入：target 在本步各 token 上的 aux hidden state、vLLM 本步的 device 张量（位置、拒绝数、anchor、采样状态、draft 的
    # 【注】block table 行）；输出：draft token 和它们的稀疏 logits（写进 vLLM speculator 的缓冲），以及提交 token 的 K / V（写进 draft KV cache）。
    # Inputs per launch: the target's aux hidden states of the step's tokens, vLLM's device tensors of the step
    # (positions, rejected count, the anchor, sampling state, the draft's block table row); outputs: the drafts and
    # their sparse logits in vLLM's speculator buffers, the committed tokens' K / V in the draft's KV cache
    # 【注】参数：weights：DraftWeights（bf16 原权重 + target 的 embedding 与 NVFP4 LM head）；caches：每层一个 draft KV cache，
    # 【注】bf16 [num_blocks, NKVH, kv_block, 2 * HDIM]（一行 = k | v）；vocab：词表大小；mask_token：并行 draft 用的 mask token id；
    # 【注】max_model_len；kv_block：KV cache 的 block（页）大小；window：滑动窗口大小；nstep：每次提议的 draft 数（vLLM 的 num_speculative_tokens）。
    def __init__(
        self,
        weights: DraftWeights,
        caches: list[torch.Tensor],
        *,
        vocab: int,
        mask_token: int,
        max_model_len: int,
        kv_block: int,
        window: int,
        device: torch.device,
        nstep: int,
    ) -> None:
        # 【注】query block = nstep + 1 个 token（anchor + nstep 个 mask），不足 8 的部分在 GEMV 里作为填充行。
        assert 1 <= nstep <= NSTEP, "drafts per proposal (the kernel's B rows: the block of nstep + 1 tokens, padded)"
        # 【注】每层一个 cache，且形状与 kernel 假设的布局一致。
        assert len(caches) == len(weights.layers)
        for cache in caches:
            assert cache.dtype == torch.bfloat16 and cache.is_contiguous()
            assert tuple(cache.shape[1:]) == (NKVH, kv_block, 2 * HDIM)

        self.weights, self.device, self.nstep = weights, device, nstep
        # 【注】SM 数 = persistent CTA 数，调度表按它切分。
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.n_layers = len(weights.layers)
        # (the attention: one item per SM, a KV head's keys split over n_splits)
        # 【注】attention：NKVH = 8 个 KV head，每个 head 的 key 分成 n_splits 片，共 8 * n_splits <= SM 数个 item，一个 SM 一个。
        self.n_splits = self.num_sms // NKVH
        # 【注】window_left = window - 1：kernel 从 cache 取位置 [last_pos + 1 - window_left, last_pos] 共 window_left 个 key，再加 block 自身的 nstep + 1 个 key。
        window_left = window - 1
        # 【注】每片的 key 数 = ceil((窗口内 cache key + 8 个 block key) / n_splits)，不能超过 item 的 smem 容量 112。
        assert self.n_splits <= ATT_MAX_SPLITS and math.ceil((window_left + QB) / self.n_splits) <= ATT_MAXK

        # 【注】所有投影在 load 时一次性量化成 NVFP4（gate_up 的行已重排成 kernel 的配对 tile 顺序）。
        self.fp4_weights = weights.quantized()  # the projections in NVFP4
        self.buffers()
        self.schedule = self.build(caches)
        self.tensors = self.schedule.finalize()
        # 【注】传给 kernel 的 tstamp 为空张量 → kernel 里 tstamp = null，关闭逐指令计时。
        self.empty_stamps = torch.empty(0, dtype=torch.int64, device=device)  # (the launch's tstamp: no role stamps)
        # 【注】Tables（CPU int64 [8]）：模型常量，构建一次，每次 launch 原样传入。topk_chunk 见下面 topk_chunk()。
        self.tables = ArgBlocks.tables(
            embed=weights.embed, cos_sin=weights.cos_sin, pred_cb=weights.pred_cb, succ_cb=weights.succ_cb, vocab=vocab,
            mask_token=mask_token, max_model_len=max_model_len, kv_block=kv_block, window_left=window_left,
            topk_chunk=self.topk_chunk(vocab), nstep=nstep,
        )  # fmt: skip

    # 【注】launch：独立发起一次 draft megakernel（在当前 CUDA stream 上，num_sms 个 CTA）。step_args 与 tables 是 CPU 张量，
    # 【注】dk_run 把它们 memcpy 进按值传递的 DkArgs 参数；其余都是 device 张量。函数立即返回，结果异步写进 vLLM 的缓冲。
    def launch(self, step_args: torch.Tensor) -> None:
        """One proposal on the step's StepArgs block (ArgBlocks.step)."""
        tensors = self.tensors

        torch.ops.pear_deploy_blackwell_nvfp4_draft.run(
            tensors["instrs"],
            tensors["sm_off"],
            tensors["descs"],
            tensors["counters"],
            tensors["ctr_count"],
            tensors["epoch"],
            self.ssq,
            step_args,
            self.tables,
            tensors["progress"],
            self.empty_stamps,
            self.num_sms,
        )

    # 【注】buffers：分配提议的全部中间张量。它们必须常驻（描述符里存的是裸地址），而且只分配一次。
    # 【注】很多缓冲带一个大小为 2 的 parity 维：第 epoch 次 launch 用 epoch & 1 那一半，并顺手把另一半清零给下一次用，所以 launch 间不用额外清零。
    def buffers(self) -> None:
        """The proposal's intermediate tensors (persistent: the kernel's descriptors point to them)."""

        def buffer(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=self.device)

        num_layers = self.n_layers
        # 【注】ctx：bf16 [8, 5120]，fc 的输出 = 本步提交 token 的 context 行（qkv 的 B 第 8..15 行由它经 hidden_norm 得到）。
        self.ctx = buffer(QB, HID)
        # sums of squares (int64 fixed point: csrc red_add_ssq): ctx, then x2 / x3 of each layer
        # 【注】形状 int64 [1 + 2L, 2(parity), 8(token)]，L = 层数；下标 0 = ctx，1 + 2i = 第 i 层的 x2，2 + 2i = 第 i 层的 x3。
        # 【注】定点数（乘 2^16 后取整做原子加），这样求和与顺序无关、结果确定；RMSNorm 用它算 1/rms。
        self.ssq = buffer(1 + 2 * num_layers, 2, QB, dtype=torch.int64)
        # the kernel projections' outputs [parity 2][side 2][tap 2][group 320][token] (the GEMV's rows): the fp32 sums
        # (csrc E_COEF), each launch's in its parity's half
        # 【注】形状 fp32 [parity 2][side 2][tap 2][group 320][token 8]，即 kernel projection 的 1280 个输出行 x 8 个 token。
        self.c_attn = [buffer(2, 2, 2, self.CONV_GROUPS, QB, dtype=torch.float32) for _ in range(num_layers)]
        self.c_mlp = [buffer(2, 2, 2, self.CONV_GROUPS, QB, dtype=torch.float32) for _ in range(num_layers)]
        # 【注】queries：bf16 [8, 32, 128]，q_norm 和 rope 之后的 query（attention 的 item 写出）。
        self.queries = [buffer(QB, NQH, HDIM) for _ in range(num_layers)]
        # qkv's sums [parity 2][slot][tile 48][column NB][row 128] (fp32, csrc E_QKV): the attention items sum the slots
        # 【注】即 fp32 [2, 2, 48, 16, 128]：48 个 tile = 32 个 q head + 8 个 k head + 8 个 v head（每个 head 正好 128 行 = 一个 M tile），16 列 = NB。
        self.qkv_sum = [
            buffer(2, QKV_SLOTS, (NQH + 2 * NKVH), NB, HDIM, dtype=torch.float32) for _ in range(num_layers)
        ]
        # the block's k | v rows (the cache's row layout)
        # 【注】kvq：bf16 [8, 8, 2, 128]，query block 8 个 token 的 k | v 行（与 cache 的行布局相同）。
        self.kvq = [buffer(QB, NKVH, 2, HDIM) for _ in range(num_layers)]
        # 【注】head_ctr：int32 [8]，每个 KV head 已完成的 item 数（按 epoch 缩放），最后一个完成的 item 负责合并。
        self.head_ctr = [buffer(NKVH, dtype=torch.int32) for _ in range(num_layers)]
        # 【注】part_o：fp32 [n_splits, 8, 32, 128] 每片未归一化的 O；part_ml：fp32 [n_splits, 8, 32, 2] 每行的 (max, sum)，用于 flash 式合并。
        self.part_o = [buffer(self.n_splits, NKVH, ATT_ROWS, HDIM, dtype=torch.float32) for _ in range(num_layers)]
        self.part_ml = [buffer(self.n_splits, NKVH, ATT_ROWS, 2, dtype=torch.float32) for _ in range(num_layers)]
        # 【注】attn_out：bf16 [8, 32, 128] = [8, 4096]，attention 输出，o 投影的 B（B_COPY）。
        self.attn_out = [buffer(QB, NQH, HDIM) for _ in range(num_layers)]
        # 【注】x2：fp32 [8, 5120]，attention 子层加残差后的 hidden；x3：fp32 [8, 5120]，MLP 子层加残差后的 hidden（本层输出、下一层输入）。
        self.x2 = [buffer(QB, HID, dtype=torch.float32) for _ in range(num_layers)]
        self.x3 = [buffer(QB, HID, dtype=torch.float32) for _ in range(num_layers)]
        # 【注】act：bf16 [8, 17408]，silu(gate) * up，down 的 B。
        self.act = [buffer(QB, INTER) for _ in range(num_layers)]
        # the kernel projections' normed rows (bf16(RMSNorm(x)), the convs' inputs): the two-phase GEMVs' first phases
        # 【注】xn_a / xn_m：bf16 [8, 5120]，a_kp / m_kp 顺带写出的 normed 行，qkv / gate_up 的第一阶段直接拷用。
        self.xn_a = [buffer(QB, HID) for _ in range(num_layers)]
        self.xn_m = [buffer(QB, HID) for _ in range(num_layers)]
        # 【注】hsel：bf16 [7, 256]，7 个 mask 位置经 sel_proj 投影的 selector 隐向量。
        self.hsel = buffer(NSTEP, RANK)
        # 【注】lm_weight 是 uint8 [vocab, K / 2]，所以 K = 2 * 列数（= 5120）。
        lm_k = 2 * self.weights.lm_weight.shape[1]
        self.fp4_image = buffer(DraftSchedule.fp4_image_bytes(lm_k), dtype=torch.uint8)  # the LM head's NVFP4 B operand
        # 【注】topk_part：int64 [nsm, 7, 16]，每个 SM 在它那段 vocab 上每个 mask 位置的有序 top-16 key（bf16 logit 的保序编码 << 32 | ~FlashInfer 的并列序号 tie rank）。
        # 【注】candidates：int64 [7, 16] 合并后的候选 token id；unary_scores：fp32 [7, 16]；scores：fp32 [7, 16, 16]，selector 的边分数 scores[s][p][c]（推测：s 为位置，p 为前一位置的候选，c 为本位置的候选）。
        self.topk_part = buffer(self.num_sms, NSTEP, TOPK, dtype=torch.int64)
        self.candidates = buffer(NSTEP, TOPK, dtype=torch.int64)
        self.unary_scores = buffer(NSTEP, TOPK, dtype=torch.float32)
        self.scores = buffer(NSTEP, TOPK, TOPK, dtype=torch.float32)

    # 【注】build：按执行顺序排出整个提议。每个 add_* 返回完成计数器，作为后续 op 的 dep，这就是 op 之间的依赖图。
    def build(self, caches: list[torch.Tensor]) -> DraftSchedule:
        """The schedule of the whole proposal: the fc, the draft's layers, the LM head's candidates and the selector."""
        weights, schedule = self.weights, DraftSchedule(self.num_sms, self.device)
        fp4 = self.fp4

        # 【注】is_gated(name)：name 是 build 内部给各 GEMV 起的标签（"kp_a0"、"qkv"、"lm_head" 等）；只有在 NOGATE 里的（lm_head）不等释放。
        def is_gated(name: str) -> bool:
            return name not in self.NOGATE

        ssq_ctx = self.ssq[0]
        # 【注】fc：W [5120, 25600] x B_AUX（target 5 层 aux hidden 拼接，8 行，行 t >= n_ctx 为零），E_FC → ctx 及其平方和 ssq[0]。
        fc_ctr = schedule.add_gemv(**fp4("fc"), n=QB, bsrc=BSrc.AUX, epi=Epi.FC, b=[], e=[self.ctx, ssq_ctx])
        # 【注】PREP 排在每个 SM 的 fc 指令之后（原注释：在 fc 的 B 操作数之后）；PREP 算出的 query token id 与 embedding 的 1/rms 供 layer 0 使用。
        schedule.add_prep()  # after the fc's B operand: layer 0 reads it

        # 【注】上一层 down 的完成计数器，下一层第一条 GEMV 等它（第 0 层前没有）。
        down_ctr = NO_CTR  # the previous layer's down projection
        for i, layer_weights in enumerate(weights.layers):
            is_first = i == 0  # (layer 0's B operands from the query block's embedding rows: xemb)
            # 【注】本层输入：layer 0 用 embedding（xemb，b[0] / b[1] 置 0），其它层用上一层的 x3 及其平方和。
            x_in, ssq_in = (0, 0) if is_first else (self.x3[i - 1], self.ssq[2 * i])
            ssq2, ssq3 = self.ssq[1 + 2 * i], self.ssq[2 + 2 * i]
            # 【注】a_kp：attention conv 的 kernel projection，W [1280, 5120] x RMSNorm(x)·in_norm（B_NORM），E_COEF → c_attn[i]；
            # 【注】同时（b[3] = xn_a）写出 normed 行给 qkv 用。
            a_kp_ctr = schedule.add_gemv(
                **fp4(f"L{i}.a_kp"),
                n=QB,
                bsrc=BSrc.NORM,
                epi=Epi.COEF,
                b=[x_in, ssq_in, layer_weights.in_norm, self.xn_a[i]],
                e=[self.c_attn[i]],
                dep=down_ctr,
                layer=i,
                xemb=is_first,
                is_gated=is_gated("kp_a0" if is_first else "kp_a"),
            )
            # 【注】qkv：W [6144, 5120]，n = 16：B 的 0..7 行 = conv side 0 作用于 normed 行（xn_a、系数 c_attn、base a_base），8..15 行 = hidden_norm(ctx)；
            # 【注】E_QKV → qkv_sum。等 a_kp（dep）和 fc（dep2）。
            qkv_ctr = schedule.add_gemv(
                **fp4(f"L{i}.qkv"),
                n=NB,
                bsrc=BSrc.QKV,
                epi=Epi.QKV,
                b=[
                    self.xn_a[i],
                    ssq_in,
                    layer_weights.in_norm,
                    self.c_attn[i],
                    layer_weights.a_base,
                    self.ctx,
                    weights.hidden_norm,
                    ssq_ctx,
                ],
                e=[self.qkv_sum[i]],
                dep=a_kp_ctr,
                dep2=fc_ctr,
                layer=i,
                xemb=is_first,
                is_gated=is_gated("qkv"),
                xn=True,
            )
            # 【注】attention：q / k norm、rope、把提交 token 的 K/V 写进 cache，然后 query block 对滑动窗口内的 key 做 attention。scale = 1 / sqrt(128)。
            attention_ctr = schedule.add_attention(
                q=self.queries[i],
                kvq=self.kvq[i],
                sums=self.qkv_sum[i],
                q_norm=layer_weights.q_norm,
                k_norm=layer_weights.k_norm,
                cache=caches[i],
                part_o=self.part_o[i],
                part_ml=self.part_ml[i],
                out=self.attn_out[i],
                head_ctr=self.head_ctr[i],
                n_splits=self.n_splits,
                layer=i,
                scale_log2=HDIM**-0.5 * LOG2E,
                dep=qkv_ctr,
            )
            # 【注】o：W [5120, 4096] x attn_out（B_COPY），E_RESID：x2 = conv side 1(o 输出) + 残差（layer 0 是 embedding，其它层是 bf16(x3[i-1])），并累加 ssq2。
            o_ctr = schedule.add_gemv(
                **fp4(f"L{i}.o"),
                n=QB,
                bsrc=BSrc.COPY,
                epi=Epi.RESID,
                b=[self.attn_out[i]],
                e=[self.x2[i], ssq2, 0 if is_first else self.x3[i - 1], self.c_attn[i], layer_weights.a_base],
                dep=attention_ctr,
                layer=i,
                resid=Resid.EMBED if is_first else Resid.BUF_BF16,
                is_gated=is_gated("o"),
            )
            # 【注】m_kp：MLP conv 的 kernel projection，B = RMSNorm(x2)·post_norm，E_COEF → c_mlp[i]，同时写出 normed 行 xn_m。
            m_kp_ctr = schedule.add_gemv(
                **fp4(f"L{i}.m_kp"),
                n=QB,
                bsrc=BSrc.NORM,
                epi=Epi.COEF,
                b=[self.x2[i], ssq2, layer_weights.post_norm, self.xn_m[i]],
                e=[self.c_mlp[i]],
                dep=o_ctr,
                layer=i,
                is_gated=is_gated("kp_m"),
            )
            # (gate_up's rows in paired tiles: quantized so, DraftWeights.row_order)
            # 【注】gate_up：W [34816, 5120]，B = conv side 0 作用于 xn_m（两阶段 NORM_CONV），E_SILU → act（每个 tile 前 64 行 gate、后 64 行 up）。
            gate_up_ctr = schedule.add_gemv(
                **fp4(f"L{i}.gate_up"),
                n=QB,
                bsrc=BSrc.NORM_CONV,
                epi=Epi.SILU,
                b=[self.xn_m[i], ssq2, layer_weights.post_norm, self.c_mlp[i], layer_weights.m_base],
                e=[self.act[i]],
                dep=m_kp_ctr,
                layer=i,
                is_gated=is_gated("gate_up"),
                xn=True,
            )
            # 【注】down：W [5120, 17408] x act（B_COPY），E_RESID：x3 = conv side 1(down 输出) + 残差 x2（fp32），并累加 ssq3；用 2 个 band 切 K。
            down_ctr = schedule.add_gemv(
                **fp4(f"L{i}.down"),
                n=QB,
                bsrc=BSrc.COPY,
                epi=Epi.RESID,
                b=[self.act[i]],
                e=[self.x3[i], ssq3, self.x2[i], self.c_mlp[i], layer_weights.m_base],
                dep=gate_up_ctr,
                layer=i,
                resid=Resid.BUF_FP32,
                conv_fma=True,
                is_gated=is_gated("down"),
                max_band=self.DOWN_BAND_CHUNKS,
            )

        # 【注】最后一层的输出 x3[-1] 及其平方和：final norm 的输入。
        x_last, ssq_last = self.x3[-1], self.ssq[2 * self.n_layers]
        lm_k = 2 * weights.lm_weight.shape[1]
        # 【注】QUANT：final norm 后量化成 LM head 的 NVFP4 B 镜像（全部 SM 分摊），用 target LM head 的输入全局 scale。
        quant_ctr = schedule.add_quant(
            K=lm_k,
            b=[x_last, ssq_last, weights.norm],
            image=self.fp4_image,
            gs=weights.lm_input_global_scale_inv,
            dep=down_ctr,
        )
        # 【注】sel_proj：W [256, 5120] x final norm(7 个 mask 位置)（B_FINAL），E_BF16 → hsel，只输出 nstep 行。
        hsel_ctr = schedule.add_gemv(
            **fp4("sel_proj"),
            n=QB,
            bsrc=BSrc.FINAL,
            epi=Epi.BF16,
            b=[x_last, ssq_last, weights.norm],
            e=[self.hsel],
            dep=down_ctr,
            n_out=self.nstep,
            is_gated=is_gated("hsel"),
        )
        # 【注】LM head：直接用 target 的 NVFP4 权重（不重新量化）和它的 alpha；B 是 QUANT 写好的镜像（dep2 = quant_ctr），
        # 【注】E_LOGITS → 每个 SM 的 top-16 列表 topk_part。
        lm_head_ctr = schedule.add_gemv(
            w=weights.lm_weight,
            K=lm_k,
            n=QB,
            bsrc=BSrc.FP4,
            epi=Epi.LOGITS,
            b=[x_last, ssq_last, weights.norm],
            e=[self.topk_part, self.fp4_image],
            dep=down_ctr,
            dep2=quant_ctr,
            sf=weights.lm_block_scales.view(torch.uint8),
            alpha=weights.lm_alpha,
            gs=weights.lm_input_global_scale_inv,
            is_gated=is_gated("lm_head"),
        )
        # 【注】select：SM 0 合并 nsm 个列表得到候选、算 selector 分数、walk 出 draft token，写进 StepArgs 指向的 vLLM 缓冲。
        schedule.add_select(
            part=self.topk_part,
            cand=self.candidates,
            unary=self.unary_scores,
            hsel=self.hsel,
            scores=self.scores,
            n_part=self.num_sms,
            dep=lm_head_ctr,
            dep2=hsel_ctr,
        )

        return schedule

    # 【注】fp4：把量化好的 Fp4Weight 转成 add_gemv 的权重参数。alpha = 1 / (权重全局 scale * 激活全局 scale)，把 fp4 点积还原成真实值。
    def fp4(self, name: str) -> dict:
        """add_gemv's weight arguments for projection `name` in NVFP4."""
        fp4_weight: Fp4Weight = self.fp4_weights[name]

        return dict(
            w=fp4_weight.codes,
            K=fp4_weight.shape[1],
            sf=fp4_weight.scales,
            alpha=1.0 / (fp4_weight.global_scale * self.ACT_GS),
            gs=self.ACT_GS,
        )

    # 【注】topk_chunk：复现 FlashInfer RadixTopKMultiCTA（确定性模式）把长度 n 的 bf16 行切给多个 CTA 的块大小。
    # 【注】selector 合并候选时用这个块大小算并列值的先后（csrc dk_select.cuh tie_rank），从而与 vLLM 路径选出完全相同的 top-16。
    def topk_chunk(self, n: int) -> int:
        """FlashInfer's per-CTA chunk of a bf16 row of n values (RadixTopKMultiCTA, deterministic): its ties order."""
        # the CTA's shared memory past its fixed words (16-byte aligned) and two scan buffers holds the chunk's values
        # 【注】每个 CTA 可用的 smem 减去固定字（16 字节对齐）和两份扫描缓冲，剩下的放块内的 bf16 值；块大小是 8 的倍数，且至少 8 * 1024。
        smem_bytes = torch.cuda.get_device_properties(self.device).shared_memory_per_block_optin
        fixed_bytes = (4 * TOPK_FIXED_WORDS + 15) // 16 * 16
        value_bytes = smem_bytes - fixed_bytes - 2 * TOPK_SCAN_BYTES
        max_chunk = max((value_bytes // 2) // TOPK_VEC * TOPK_VEC, TOPK_VEC * TOPK_THREADS)

        # 【注】CTA 数 = ceil(n / 最大块)，再把 n 均分并向上取整到 8 的倍数（不超过最大块）。
        ctas = math.ceil(n / max_chunk)
        chunk = math.ceil(n / ctas)

        return min((chunk + TOPK_VEC - 1) // TOPK_VEC * TOPK_VEC, max_chunk)
