# 【注】本文件是解码 megakernel 的"调度表生成器"（host 侧纯 Python，kernel 本体在 nvfp4/csrc/megakernel.cu）。
# 【注】megakernel 是一个常驻 kernel：每个 SM 一个 CTA，每个 CTA 从头到尾顺序执行"属于自己的指令列表"，一次 launch 跑完一个解码步。
# 【注】kernel 本身不写死模型流程，流程全由这里生成的三类数据决定，finalize() 把它们打包成 device 张量（对应 megakernel.cu 的 MKArgs）：
# 【注】1) instrs：每条 32 字节的 Instr（step.cuh），所有 SM 的列表首尾相接，sm_off[i]..sm_off[i+1] 是 SM i 的那一段；
# 【注】2) descs：每个"操作"（op，比如第 3 层的 gate_up 这个 GEMV）一个 256 字节描述符（OpDesc / AttnDesc / GdnTDesc / ...），
# 【注】记录权重、输入、输出的设备地址与形状。一个 op 通常在每个 SM 上各有一条 Instr，这些 Instr 的 desc 字段都指向同一个描述符；
# 【注】3) counters / ctr_count：完成计数器。Instr.dep = 开始前要等的计数器，Instr.done = 完成后要 +1 的计数器。
# 【注】计数器在 launch 之间不清零：第 epoch 次 launch 中，等待条件是 counters[c] >= (epoch + 1) * ctr_count[c]（megakernel.cu dep_target）。
# 【注】这样各 op 之间不需要全局 barrier：每个 SM 只等它真正依赖的那个计数器，前后 op 在不同 SM 上可以流水重叠。
# 【注】谁来调用：step.py 的 Step.build() 按模型结构依次调用这里的 add_*，排出整步的 op 序列（见 class Schedule 上方的说明）。
# 【注】后文反复出现的术语：
# 【注】stage：权重矩阵中"128 行 × K 方向 128 字节"的一块（一个 TMA box），是 GEMV 切分的最小单位，也是 smem 权重 ring 的一格；
# 【注】M tile：128 个输出行（tcgen05 MMA 的 M = 128）；spm（stages per M tile）= 每行权重字节数 / 128；
# 【注】一个 GEMV 共 mtiles * spm 个 stage，按 stream-K 切成 nsm 段连续区间 [r0, r1)，每个 SM 一段；
# 【注】part：一个 M tile 若被几条指令分着算，每条指令在该 tile 上的那一段叫一个 part，各 part 的部分和要跨 SM 合并；
# 【注】NT = 8：每个激活固定 8 个 token 行（MMA 的 N = 8），本步实际只有 T <= 8 行有效（1 个真实 token + 若干投机 draft token）。
import collections
import math
import struct
from enum import IntEnum

import torch

# the packed layouts of csrc/: Instr (step.cuh) and the 256-byte descriptors OpDesc (megakernel.cu), AttnDesc
# (attention.cuh)
# 【注】INSTR 对应 step.cuh 的 struct Instr（32 字节，"<" 表示小端、无对齐填充）：
# 【注】4 个 uint16（op, desc, dep, done）+ 6 个 uint32（r0, r1, tile, aux, pr0, pr1）= 8 + 24 = 32 字节；字段下标见下方 InstrField。
INSTR = struct.Struct("<4H6I")
# 【注】DESC 对应 megakernel.cu 的 struct OpDesc（256 字节），GEMV / OP_ZERO / OP_EMBED 用它。按 unpack 下标展开：
# 【注】14Q（0..13）：w, tmap, sf, in0, res_in, nw, x_out, r_out, acc, rec, p[0], p[1], p[2], p[3]（都是 64 位设备地址）；
# 【注】4f（14..17）：alpha, gs, eps, act_gs；
# 【注】20I（18..37）：K, n_out, kind, pro, src, acc_fmt, n_inst, paired, mtiles, acc_bytes, res_bf16, epi, val, xn, ll, gate_ll, qstash,
# 【注】twin, act_stride, fin；
# 【注】2Q（38, 39）：fslots, fparts；2I（40, 41）：shared_b_cons, shared_b_stride；3Q（42..44）：shared_b, shared_xn, shared_b_ext。
# 【注】合计 112 + 16 + 80 + 16 + 8 + 24 = 256 字节，与 kernel 里 static_assert(sizeof(OpDesc) == 256) 及各 offsetof 断言一致。
DESC = struct.Struct("<14Q4f20I2Q2I3Q")
# megakernel.cu SharedBExt: ssq, xs, rin, res_in, nw, aux, b, xn, gs, eps, kind, res_bf16, x_bf16, aux_ctr, b_stride,
# mtiles, outs, erstd, ssq_prev, cs, baw
# 【注】SHARED_B_EXT：8 个指针 + 2 个 float（gs, eps）+ 8 个 uint32 + 3 个指针 = 64 + 8 + 32 + 24 = 128 字节，字段顺序即上一行英文注释。
# 【注】它不在 descs 数组里，而是单独一小块 device 内存，由生产者 OpDesc.shared_b_ext 指向（见 link_shared_b）。
SHARED_B_EXT = struct.Struct("<8Q2f8I3Q")
# 【注】ATTN 对应 attention.cuh 的 AttnDesc（同样占一个 256 字节的描述符槽）：
# 【注】8Q：kv, tmap, qn_w, kn_w, cos_sin, po, act, rec；4f：scale_log2, eps, s_in, f3；6I：src, n_splits, kb_per_mb, sec1, sec2, group；
# 【注】然后 Q trace（恒 0）、Q ml、I kb_shift，最后 132 字节补 0（kernel 里的 pad[33]）。
ATTN = struct.Struct("<8Q4f6IQQI132x")  # AttnDesc (attention.cuh): ... trace (0), ml, kb_shift
# 【注】GDNT 对应 gdn_t.cuh 的 GdnTDesc：13Q（conv_w, a_log, dt_bias, run, ssm_state, conv_state, rec, qw, ll, out, step, ba, gate_src），
# 【注】2f（scale, q_alpha），12I（conv_slot_stride, ssm_slot_stride, conv_len, qw_part, qw_ch, group, in_mode, ba_mode, flags, ba_stride,
# 【注】gate_stride, qw_t），GT_GNORM 用的 4Q（zw, act, nw, ssx）、2f（eps, inv_s）、2I（zrs, act_stride），再补 48 字节（pad[12]）。
GDNT = struct.Struct("<13Q2f12I4Q2f2I48x")  # GdnTDesc (gdn_t.cuh)
# 【注】SSD 对应 spec_sample.cuh 的 SsDesc：12 个指针（logits、7 块 scratch、rec、3 个 ring 输出）+ 4 个 uint32（V, chunks, nt, slices）+ 填充。
SSD = struct.Struct("<12Q4I144x")  # SsDesc (spec_sample.cuh)
# 【注】BOOK 对应 step.cuh 的 BookDesc：15 个指针（rec、4 个输入缓冲、3 个请求状态、4 个 block-table 相关、3 个 ring）+ 4 个 uint32 + 填充。
BOOK = struct.Struct("<15Q4I120x")  # BookDesc (step.cuh)
# 【注】PREV 对应 spec_sample.cuh 的 PrevDesc：9 个指针 + 2 个 int64 步长（all_stride, bin_stride）+ 2 个 uint32（nt, pad0）+ 填充。
# 【注】所有描述符都是 256 字节：kernel 把 descs 当 OpDesc 数组按 Instr.desc 下标取出，再按 op 类型 reinterpret 成具体结构。
PREV = struct.Struct("<9Q2q2I160x")  # PrevDesc (spec_sample.cuh)
# 【注】下面两个元组规定 ring / host 张量按什么顺序填进 SsDesc / PrevDesc 的指针字段（顺序错了 kernel 就会读错缓冲）。
SS_RING = ("sampled", "num_sampled", "num_rejected")  # the spec sampler's outputs, in SsDesc's order
SS_HOST = ("sampled", "num_sampled")  # the host ring's (V2's async output), in PrevDesc's order
# 【注】SS_* / LP_* 只用于 add_spec_sample 分配 scratch 的大小和做断言，数值必须与 spec_sample.cuh / logprobs.cuh 中的同名常量一致。
# 【注】SS_STATE_BYTES = 2 * 16 * 32：SS_MAX_T（= 16，一步 logits 行数上限）个 SsFact 再接 16 个 SsRow，按此式每个按 32 字节计（推测）。
SS_SLICE_ELEMS = 2048  # spec_sample.cuh: a slice's elements of the resampled row at most
SS_PART_BYTES = 80  # spec_sample.cuh SsPart: a target chunk's max and sum of exp, its window's bins, micro logits
SS_HIST_WORDS = 2048  # spec_sample.cuh: a target chunk's histogram (two 16-bit counts a word)
SS_ROW_BINS = 35587  # spec_sample.cuh: a target row's histogram (a bin of every 16-bit order)
SS_STATE_BYTES = 2 * 16 * 32  # spec_sample.cuh: SS_MAX_T SsFact, then SS_MAX_T SsRow
SS_MAX_VOCAB = 1 << 18  # spec_sample.cuh SS_HIST_BINS: a chunk's histogram holds the nucleus' window below it
LP_CHUNK_ELEMS = 2048 * 8  # logprobs.cuh: a chunk's logits at most (LP_CHUNK_VECS 16-byte vectors)
LP_MAX_CHUNKS = 32  # logprobs.cuh: a row's chunks at most (a lane each in the merge)
# 【注】GdnTDesc 的模式常量，与 gdn_t.cuh 的枚举逐一对应：
# 【注】in_mode：GT_IN_LL = 轮询 in_proj_qkv 每个 part 写出的带标签字（不等计数器）；GT_IN_ACC = 等依赖计数器后读 fp32 累加器；
# 【注】ba_mode（GDN 的两个门控输入 b / a 从哪来）：GT_BA_DOT = core 自己做点积；GT_BA_SMEM = in_proj_qkv 的 prologue 已算好、留在本 SM 的
# 【注】smem；GT_BA_OP = 读 in_proj_ba 这个独立 op 的 bf16 输出。
# gdn_t.cuh GdnInMode, GdnBaMode and GdnTDesc::flags
GT_IN_LL, GT_IN_ACC = 0, 1
GT_BA_DOT, GT_BA_SMEM, GT_BA_OP = 0, 1, 2
# 【注】flags 位：GT_REPLAYED（2）= 状态回放已由前面插入的 OP_GDNT_PRE 指令做完；GT_GNORM（4）= 输出阶段顺带做 gated RMSNorm 并发布 out_proj 的
# 【注】FP8 B operand。
GT_REPLAYED = 2  # the core after OP_GDNT_PRE
GT_GNORM = 4  # the output phase writes out_proj's FP8 operand (the gated RMSNorm applied)
# 【注】0xFFFF = kernel 的 INSTR_NO_CTR：Instr.dep / done 是 uint16，全 1 表示"不等待 / 不计数"。
NO_CTR = 0xFFFF  # an instruction without a dependency / a completion counter
# 【注】done 的最高位（bit 15）兼作标志：置位时 kernel 用 relaxed 原子加计数（不带 release fence）。因此 done 用到的计数器下标必须 < 0x8000。
# 【注】两种情况会置它：验证式交接的 op（消费者逐字校验数据，不靠计数器保证可见性），以及没有任何指令等待的计数器（mark_dead）。
DONE_RELAXED = 0x8000  # Instr.done of a validated op's instructions: its counts are relaxed (megakernel.cu)
# 【注】注意单位：这里的 STAGE_BYTES = 128 是"一个 stage 在每个权重行上覆盖的 K 字节数"；kernel 里同名的 STAGE_BYTES 是一整格 ring
# 【注】（128 行 × 128 字节 = 16 KB 的 A，再加 NVFP4 的 2 KB 权重 scale），两者不是同一个量。
STAGE_BYTES = 128  # the K bytes of a weight row one ring stage carries
# 【注】一个 M tile = 128 个权重行 = 一次 tcgen05 MMA 的 M。gate_up 是 paired：一个 tile 取 64 行 gate + 同一批输出的 64 行 up，
# 【注】epilogue 就能在 tile 内直接算 silu(gate) * up。
TILE_ROWS = 128  # weight rows per M tile (MMA M); a paired tile holds 64 gate and 64 up rows
# 【注】kernel 每个 SM 的 prologue / core staging 缓冲（smem，40 KB）；check_prologue 用它检查一行残差放不放得下。
STG_BYTES = 40960  # the kernel's prologue staging buffer (bytes)
# 【注】hidden size = 5120。RMSNorm prologue 是按这个长度写死的（kernel rms_rsqrt5120），所以所有 NORM_* prologue 的 K 都必须等于它。
K_NORM = 5120  # the hidden size: the RMSNorm prologues' length (megakernel.cu K_NORM)
# 【注】NVFP4：每 16 个 e2m1 值共享一个 ue4m3 block scale（另有一个全局 scale）。
NVFP4_BLOCK = 16  # values per NVFP4 scale
NT = 8  # token rows of every activation (the MMA's N; megakernel.cu NT): the step's T <= NT tokens, then unused rows
# 【注】CHUNK_B = 8 行 × 128 字节 = 1024 字节：B operand（激活）的一个 K chunk，K 宽度与一个 stage 对齐。
# 【注】kernel 里它的布局是 no-swizzle 的 K-major core matrix：[16 字节组][行][16 字节]。
CHUNK_B = NT * STAGE_BYTES  # one 128-byte K chunk of the B operand (all rows)
# 【注】NVFP4 的 B 也需要 block scale：每个 K chunk 分两半，每半 [NT 行][16 字节]，共 2 * 8 * 16 = 256 字节（kernel SFB_CHUNK = 2 * SFB_HALF）。
# 【注】一个 128 字节 chunk = 256 个值 = 16 个 block，每行只用 16 字节中的一部分（kernel sfb_pos），多出的是为 tcgen05.cp 的布局留的空位。
SFB_CHUNK = 2 * NT * 16  # bytes of NVFP4 B scales per K chunk (megakernel.cu sfb_pos)
# 【注】每条指令的 B buffer（smem）最多 35 个 K chunk；NVFP4 的 scale 区最多 20 个 chunk（K = 5120 的 NVFP4 每行 2560 字节，正好 20 个）。
# 【注】FP8 且 K = 5120 时一个 tile 有 40 个 chunk，所以这种指令的区间最多只能碰到 35 个不同 chunk（check_prologue 断言）。
B_CHUNKS, SFB_CHUNKS = 35, 20  # an instruction's K chunks at most: its B buffer (megakernel.cu), NVFP4 scales
# 【注】ACC_CNT 的 64 位计数字中，低 8 位（kernel CNT_BITS）数 part 个数，所以一个 M tile 的 part 数必须 < 256。
MAX_PARTS = 256  # parts per M tile an ACC_CNT word counts (megakernel.cu CNT_BITS)
# 【注】模型形状（Qwen3.5 / 3.8-27B）：GDN 有 48 个 value head（每个 128 维）；全注意力 24 个 query head、4 个 kv head，head_dim = 256。
GDN_V_HEADS = 48  # the Gated DeltaNet's value heads
ATT_KV_HEADS = 4  # the full attention's kv heads
ATT_Q_HEADS = 24  # the full attention's query heads
# 【注】14336 = 24 个 q head × 256 × 2（query 与它的输出门）+ 4 × 256（k）+ 4 × 256（v）= 12288 + 1024 + 1024。
ATT_QKV_ROWS = 14336  # the attention's qkv projection: the queries and their gates, the keys, the values
ATT_PAGE = 64  # tokens per attention page (attention.cuh ATT_PAGE): one kernel block of the cache, or two of 32 tokens
# 【注】一个 token 在一个 kv head 上的 k|v = 256 + 256 个 bf16 = 1024 字节，即 KV cache 的一"行"。
ATT_ROW_BYTES = 1024  # one token's k | v of a kv head (bf16 256 + 256)
ATT_NT = 8  # tokens per step at most (attention.cuh ATT_NT)
# 【注】ATT_PO_BLOCK：一个 split 的部分输出块 = 8 token × 64 维（bf16）。ATT_MAX_SPLITS：每个 kv head 最多切 40 段。
# 【注】ATT_COMBINE_ITEMS = 96 = 24 个 q head × 4 个 64 维的四分之一。ATT_OUT = 24 × 256 = 6144，也就是 o_proj 的 K。
ATT_PO_BLOCK = ATT_NT * 64  # bf16 values per partial block: [tokens][64 dims] (attention.cuh ATT_PO_BLOCK)
ATT_MAX_SPLITS = 40  # splits per kv head at most (attention.cuh: the combine's blocks fill the staging buffer)
ATT_COMBINE_ITEMS = 96  # the combine's items: (query head, quarter of its dims)
ATT_OUT = ATT_Q_HEADS * 256  # the attention output (query heads x head dim)
# 【注】kernel 的 softmax 用 exp2 实现，所以 add_attn 把 softmax scale 预乘 log2(e)。
LOG2E = 1.4426950408889634  # log2(e): the softmax's exp2 scale
# 【注】Instr.aux 是每条指令 32 位的"附加开关"，绝大多数由 finalize() 中的 mark_* 在所有 op 加完后统一打上。位分布汇总：
# 【注】bit0 AUX_DRY（只用于 combine：预热空跑）、bit1 AUX_WARM、bit2 AUX_NOGATE、bit3 AUX_TWIN、bit4 AUX_SHARED_B / AUX_FAPRE（同一位，kernel 的
# 【注】不同角色按各自语境解读）、bit5 AUX_DRAFT_ROWS、bit6 AUX_FASTACT、bits 8..15 park 槽数、bits 16..19 pacing 上限、bit20 SPLIT、bit21 PERM、
# 【注】bit22 EPI_RELAXED、bit23 ZNEXT、bits 24..31 DEP_EARLY 提前量。另外 OP_ATTN 的 aux 另作他用：存"清零计数器下标 + 1"（见 add_attn）。
# Instr.aux bits of a GEMV instruction (megakernel.cu): bit 1 the prologue's warm-up dry run, bit 2 no producer gate,
# bits 8..15 its TMEM park slots, bits 16..19 its pacing limit; of an attention combine: bit 0 the dry copy
AUX_DRY, AUX_WARM, AUX_NOGATE, AUX_PARK_SHIFT, AUX_PACE_SHIFT = 1, 2, 4, 8, 16
# 【注】AUX_TWIN：in_proj_z 与 in_proj_qkv 吃同一个输入，前一条指令（in_proj_qkv）的 prologue 顺带把 in_proj_z 的 B 也写好，
# 【注】in_proj_z 自己的 prologue warps 就可以跳过它、直接去做下一条（GDN core）。见 mark_twin。
# bit 3 (mark_twin) on a PRO_COPY_B instruction whose B the previous instruction on its SM writes (its twin), with the
# same dependency: that prologue arms it, the prologue warps skip it
AUX_TWIN = 1 << 3
# 【注】AUX_SHARED_B：FIN 生产者（down / o_proj / out_proj）的 finisher 在 epilogue 里直接构造下一个 RMSNorm 消费者的 B operand（见 link_shared_b）。
AUX_SHARED_B = 1 << 4  # (mark_shared_b) on a shared-B producer's instructions: its finishers build the consumer's B
# 【注】AUX_FAPRE：GDN core 的空闲 warp 提前替紧随其后的 out_proj 把描述符拷进 prologue 的 smem 副本。
# bit 4 (mark_fastact) on the GDN core and its AUX_FASTACT out_proj: the core's idle warps stage out_proj's descriptor
AUX_FAPRE = 1 << 4
# 【注】AUX_DRAFT_ROWS：aux 层（draft 模型要读其残差的层）的 finisher 顺带写出给 draft 用的 bf16 残差行。
# bit 5 (mark_shared_b) on an aux layer's down finishers: their residual rows for the draft, released by warp 6
AUX_DRAFT_ROWS = 1 << 5
# 【注】AUX_FASTACT：紧跟在 GDN core 之后的 out_proj 走一条精简的、独立的 prologue 路径（kernel fast_act）。
# bit 6 (mark_fastact) on an out_proj instruction after the GDN core on its SM (AUX_ZNEXT; validated, no dependency):
# its prologue warps' path of its own
AUX_FASTACT = 1 << 6
# 【注】AUX_SPLIT：相邻两个 SM（2c, 2c + 1，kernel 中同一个 cluster）合作做 RMSNorm：各算一半 token 行，同时写进两边的 B buffer；
# 【注】pr0 / pr1 记录"对方那条指令"的 stage 区间。
# bit 20 (mark_split): its CTA pair builds the op's RMSNorm B operands together (Instr.pr0 / pr1: the other CTA's range)
AUX_SPLIT = 1 << 20
# 【注】AUX_PERM：stage 的加载顺序重排，让要 park 进 TMEM 的那一块先加载（kernel perm_stage）。
# bit 21 (mark_perm): its stages are loaded in a permuted order, the parked block first (megakernel.cu perm_stage)
AUX_PERM = 1 << 21
# 【注】AUX_EPI_RELAXED：epilogue 的计数用 relaxed（不带 release fence），因为消费者靠轮询带标签的字拿数据，而不是靠这个计数器保证可见性。
# bit 22 (mark_epi_relaxed): its epilogue's count is relaxed, the op's outputs being tagged words its consumer polls
# (only its prologue's count releases: the residual slices): no release fence, no producer gate for the next GEMV
AUX_EPI_RELAXED = 1 << 22
# 【注】AUX_ZNEXT：GDN core 的空闲 warp 替下一条 out_proj 指令把"下一次 launch 要用的累加器副本"中它那一份清零。
# bit 23 (mark_znext) on an OP_GDNT instruction followed on its SM by an active out_proj instruction, and on that one:
# the core's idle warps zero out_proj's next-parity accumulator slice
AUX_ZNEXT = 1 << 23
# 【注】AUX_DEP_EARLY：RMSNorm 消费者在依赖计数器还差 (aux >> 24) * T 时就提前开始；数据本身会被逐字校验，还是哨兵值的会重新轮询。
# bits 24..31 (mark_dep_early): an RMSNorm consumer of a validated op starts this many counts per token row short of its
# dependency's target (mark_shared_b: a shared-B consumer, its producer's finisher instructions)
AUX_DEP_EARLY_SHIFT = 24
# 【注】TMEM park 槽上限：TMEM 每 SM 512 列。FP8 每槽 32 列、从第 32 列开始 → (512 - 32) / 32 = 15；
# 【注】NVFP4 每槽 48 列（A 再接其权重 scale）、从第 96 列开始 → (512 - 96) / 48 = 8，再加一个塞在空隙里的额外槽 = 9（kernel MAX_PARK_NV）。
MAX_PARK, MAX_PARK_NV = 15, 9  # TMEM park slots of an FP8 / NVFP4 instruction at most (megakernel.cu MAX_PARK_F8 / _NV)


# 【注】Instr.op 的取值，与 megakernel.cu 的 enum Op 一一对应（6..8、15 未使用；draft 模型的 op 码从 kernel 的 DK_OP_BASE = 32 开始）。
# 【注】GEMV：所有线性层；GDN / GDN_QK：旧版 GDN core 的 op 码，本文件不生成（推测为遗留）；ATTN / ATTN_COMBINE：注意力的 split 与合并；
# 【注】EMBED：查 embedding；ZERO：清零新 KV block；GDNT / GDNT_PRE：GDN core 及其可拆出的状态回放；其余见各行注释。
class Op(IntEnum):
    GEMV = 0
    GDN = 1
    GDN_QK = 2
    ATTN = 3
    ATTN_COMBINE = 4
    EMBED = 5
    ZERO = 9
    GDNT = 10
    GDNT_PRE = 11
    SS_A = 12  # the spec sampler's phases (spec_sample.cuh)
    SS_B = 13
    SS_C = 14
    BOOK = 16  # the step's inputs into the V2 runner's buffers (step.cuh BookDesc)
    PREV = 17  # the previous launched step's outputs into the host ring, V2's post_update (spec_sample.cuh PrevDesc)


# 【注】权重 / 激活格式：NVFP4（e2m1，每字节 2 个值，每 16 值一个 ue4m3 scale）、FP8（e4m3，每字节 1 个值）、BF16（每值 2 字节）。
# 【注】它决定每行权重的字节数：K / 2、K、2K。
class Kind(IntEnum):
    NVFP4 = 0
    FP8 = 1
    BF16 = 2


# a shared-B consumer's published B (link_shared_b): its launch-parity stride by the consumer's kind (FP8: 40 chunks of
# 128 values; NVFP4: 20 chunks of 256 values, then their block scales)
# 【注】shared-B 消费者的 B 按 launch 奇偶存两份，这是两份之间的字节距离：
# 【注】FP8：5120 / 128 = 40 个 chunk × 1024 = 40960 字节；NVFP4：5120 / 256 = 20 个 chunk × (1024 + 256) = 25600 字节（codes 在前，scales 在后）。
SHARED_B_STRIDE = {Kind.FP8: K_NORM // 128 * CHUNK_B, Kind.NVFP4: K_NORM // 256 * (CHUNK_B + SFB_CHUNK)}


# 【注】prologue（每条 GEMV 指令开始时由 prologue warps 8..15 执行）负责把激活变成 MMA 的 B operand，取值对应 kernel 的 enum Pro：
# 【注】NORM_IN：对 embedding 行（bf16）做 RMSNorm 再量化；NORM_RESID：读生产者 op 的 bf16 输出 + 残差得到 x，RMSNorm 后量化，可顺带写回新残差；
# 【注】GDN_NORM：GDN core 输出的 gated RMSNorm（本文件不再生成，现在由 GDN core 的 GT_GNORM 输出阶段完成）；
# 【注】ACT：生产者已经按 B 布局发布好 operand，直接 bulk copy；COPY_B：B 已由本 SM 上一条指令的 prologue 写好，什么都不用做。
class Pro(IntEnum):
    NORM_IN = 0
    NORM_RESID = 1
    GDN_NORM = 2
    ACT = 3
    COPY_B = 4


# 【注】epilogue（epilogue warps 0..3 从 TMEM 取累加结果写出）：
# 【注】RED = 累加到 op 的输出（ACC_F32 原子加 / ACC_CNT 计数字 / FIN）；LOGITS = LM head，每条指令整 tile，直接写 bf16 logits；
# 【注】SILU = gate_up，算 silu(gate) * up 并量化成 down 的 NVFP4 B operand。
class Epi(IntEnum):
    RED = 0
    LOGITS = 1
    SILU = 2


# 【注】跨 SM 的部分和怎么合并：
# 【注】F32：fp32 原子加。浮点加法不满足结合律，但 0 + a + b == 0 + b + a，所以只要每 tile ≤ 2 个 part，结果与到达顺序无关（确定性）。
# 【注】CNT：64 位定点"计数字"，每个 part 原子加 (round(alpha * part * 2^28) << 8) + 1；整数加法与顺序无关，所以任意 part 数都确定；
# 【注】低 8 位数到 tile 的 part 数时，就是最后一个到达的 part，由它把精确和转成 bf16 写到 p[0]。
class AccFmt(IntEnum):
    F32 = 0
    CNT = 1


# 【注】INSTR.unpack 结果的下标，供 mark_* 读改 Instr 字段：
# 【注】OP = op 码；DESC_INDEX = descs 下标；DEP = 开始前要等的计数器；DONE = 完成后 +1 的计数器（可带 DONE_RELAXED）；
# 【注】R0 / R1 = GEMV 的 stage 区间 [r0, r1)（其他 op：item 编号）；TILE = 本指令在 op 的 n_inst 条里的序号（本文件里就是 SM 号）；
# 【注】AUX = 附加位；PR0 / PR1 = AUX_SPLIT 时 CTA 对中另一条指令的区间。
class InstrField(IntEnum):
    """An Instr field's index in INSTR.unpack (step.cuh Instr)."""

    OP = 0
    DESC_INDEX = 1  # Instr::desc (DESC names the OpDesc layout)
    DEP = 2
    DONE = 3
    R0 = 4
    R1 = 5
    TILE = 6
    AUX = 7
    PR0 = 8
    PR1 = 9


# 【注】DESC.unpack 结果中被按下标读写的那些字段（下标对应上面 DESC 的展开顺序）。几个不直观的：
# 【注】IN0 = 输入地址；RES_IN = 残差；NW = norm 权重（shared-B 消费者保留它作为标记）；X_OUT / R_OUT = prologue 写出的新残差（fp32 / bf16）；
# 【注】P0 / P2 = p[0]、p[2]（ACC_CNT：bf16 输出与两份副本的字节距离）；ALPHA = 反量化系数；GS = 输入量化 scale；SRC = 生产者 op 的 desc；
# 【注】ACT_STRIDE = 验证式输入两份副本的距离；FIN = FIN op 的 tag；SHARED_B_* = shared-B 生产者的回填字段。
class OpDescField(IntEnum):
    """An OpDesc field's index in DESC.unpack (megakernel.cu OpDesc), of the fields read or set by index."""

    IN0 = 3
    RES_IN = 4
    NW = 5
    X_OUT = 6
    R_OUT = 7
    P0 = 10  # p[0]
    P2 = 12  # p[2]
    ALPHA = 14
    GS = 15
    EPS = 16
    K_DIM = 18  # OpDesc::K (K names the GEMV's own)
    N_OUT = 19
    KIND = 20
    PRO = 21
    SRC = 22
    ACC_FMT = 23
    PAIRED = 25
    MTILES = 26
    RES_BF16 = 28
    EPI = 29
    ACT_STRIDE = 36
    FIN = 37
    SHARED_B_CONS = 40
    SHARED_B_PARITY_STRIDE = 41  # OpDesc::shared_b_stride (SHARED_B_STRIDE names the strides by kind)
    SHARED_B = 42
    SHARED_XN = 43
    SHARED_B_EXT_ADDR = 44  # OpDesc::shared_b_ext (SHARED_B_EXT names the SharedBExt layout)


# 【注】31 = OpDesc.xn，35 = OpDesc.twin：这两个字段要等后面的 op 加进来以后才知道，所以由 set_field 回填。
DESC_XN, DESC_TWIN = 31, 35  # OpDesc fields set after their op is added (DESC.unpack indices)


# 【注】—— 整步的 op 序列（由 step.py Step.build 依次调用本类的 add_* 排出）——
# 【注】1) （启用 BOOK 时）OP_PREV（最后一个 SM 的第一条）、OP_BOOK（SM 0 的第一条）：异步调度的输入 / 输出簿记；
# 【注】2) OP_ZERO（所有 SM，有新 block 时）：清零本步新分配的 KV block；OP_EMBED（SM 0）：查 embedding；
# 【注】3) 第 0 层输入投影（PRO_NORM_IN）：GDN 层是 in_proj_qkvz（FP8）+ in_proj_ba（BF16）两个 op；注意力层是 qkv（FP8）；
# 【注】4) 每一层：
# 【注】GDN 层：OP_GDNT（core，输出阶段发布 out_proj 的 FP8 operand）→ out_proj（FP8，PRO_ACT，无依赖，逐字校验）；
# 【注】注意力层：OP_ATTN（kv head × split）→ OP_ATTN_COMBINE → o_proj（FP8，PRO_ACT）；
# 【注】然后 MLP：gate_up（NVFP4 paired，EPI_SILU，B 由 o_proj / out_proj 的 finisher 构造）→ down（NVFP4，PRO_ACT，FIN）；
# 【注】下一层的输入投影（B 由 down 的 finisher 构造）：GDN 层是 in_proj_qkv（FP8，标签字输出）+ in_proj_z（PRO_COPY_B，与前者平衡）；
# 【注】注意力层是 qkv；
# 【注】5) 最后：lm_head（NVFP4，EPI_LOGITS）→ 投机采样器 SS_A → SS_B → SS_C；
# 【注】6) finalize：mark_* 打标记，再把 draft 模型的指令接在每个 SM 的列表后面。
# 【注】add_* 都是往相关 SM 的列表尾部追加指令（唯一例外：OP_GDNT_PRE 按 pre_at 插到更早的位置），所以同一 SM 上指令顺序 = op 添加顺序；op 之间只靠计数器 / 校验同步。
class Schedule:
    """The decode megakernel's instructions per SM and the operation descriptors they point to (csrc/megakernel.cu)."""

    # 【注】stream-K 切分：把一个 GEMV 看成 mtiles * spm 个 stage 的一维序列（tile 主序：tile 0 的全部 K chunk，再 tile 1 ……）。
    # 【注】每个 SM 拿一段连续区间 [r0, r1)，可以从某 tile 中间开始、跨过若干 tile 边界、在另一 tile 中间结束；
    # 【注】于是同一个 tile 可能被多个 SM 分着算（多个 part），部分和在 epilogue 里合并（见 AccFmt / FIN）。
    # 【注】相比"每个 SM 整数个 tile"，这样每个 SM 读的权重字节几乎相等——解码 batch 很小，GEMV 纯带宽受限，均分字节就是均分时间。
    # 【注】依赖：op 的每条指令等 dep 计数器；完成时 prologue 和 epilogue 各给 done 计数器 +1，所以 GEMV 的 ctr_count = 2 * n_inst。
    # A GEMV op's (M tile of 128 weight rows, 128-byte K chunk) stages are split stream-K over the SMs: of its T stages,
    # instruction s of P owns [T*s/P, T*(s+1)/P). Each instruction waits on the counter of the op it depends on (all of
    # its instructions complete) and bumps its own op's counter when done.

    # 【注】"producer gate"：kernel 的 TMA producer warp 在发下一个 GEMV 的权重加载前，默认先等本 SM 上一个 GEMV 的 epilogue 计数发出——
    # 【注】因为那次计数的 release fence 要等本 SM 所有在途的 TMA 加载，先发新加载只会拖慢上一个 op 的完成。down 不受此限，以便提前灌满 ring 和 park 槽。
    # the GEMV ops whose stream does not wait for the release of the SM's previous GEMV instruction (the producer gate):
    # down, so that its ring and park stages are loaded by the time its B is ready; not in_z behind in_qkv, as the GDN
    # core acquires in_qkv's counter before its own release
    NOGATE = {"down"}
    # 【注】这些 op 的 B（激活）就绪得很晚，那时 ring 和 park 槽早已装满；重排后 B 一就绪就先发 ring 里的 stage，ring 槽立刻腾空，权重流不断。
    # the GEMV ops whose stages are loaded in the permuted order (AUX_PERM): their B is ready long after their ring and
    # park slots are full, and at B-ready their first stages are issued first, their slots free at once; not o_proj or
    # out_proj, whose B is ready early (the parked block would delay the first MMAs)
    PERM = {"gate_up", "down", "lm_head", "qkv", "in_qkv"}
    # 【注】park：B 还没准备好时，MMA warp 把已经落到 smem ring 的权重 stage 用 tcgen05.cp 搬进 TMEM 暂存、释放 ring 槽，让 producer 继续拉权重；
    # 【注】相当于把 6 格的 ring 临时加长 park 格，等待 B 的时间里多预取一些权重。三个值是各类指令请求的槽数（mark_park 再与上限和 stage 数取 min）。
    # TMEM park slots while an instruction waits for its B operand: FP8 input and output projections, NVFP4 ops (with
    # their weight scales)
    PARK_IN, PARK_OUT, PARK_NV = 15, 15, 9
    # 【注】pacing：prologue 还没把自己的输入 staged 之前，最多允许多少个 ring stage 在途（kernel 默认 PACE = 3）；
    # 【注】否则大量权重 TMA 在 SM 的 TMA 单元里排队，会挡住 prologue 自己的 staging 拷贝。
    # the pacing limit of the other FP8 GEMVs (o_proj, in_z) until their prologue has staged its inputs: o_proj's
    # parked stream keeps few loads in flight during the attention, whose release fences then wait less
    PACE_ATT = 2
    PACE_GN = 3  # out_proj's pacing limit, its operand polled from the GDN core's output phase (AUX_FAPRE)
    # 【注】kernel 等待的目标是 (epoch + 1) * count - DEP_EARLY * T，即每个有效 token 行提前 12 个计数。
    DEP_EARLY = 12  # mark_dep_early's lead per token row: T * DEP_EARLY counts short of the dependency's target
    # 【注】—— 切分的代价模型 ——
    # 【注】把"一个 SM 在这个 op 上花的时间"近似为它负责的 stage 数（≈ 读的权重字节），再加上下列惩罚，然后让各 SM 的代价最大值最小：
    # 【注】SEG_PEN / SEG_PEN_FP8：ACC_CNT op 的一条指令每多跨一个 M tile，就多一轮 epilogue（一轮 L2 原子加），折合 2 个（NVFP4）/ 12 个（FP8）stage；
    # 【注】LAST_E：gate_up 的指令若跨多个 tile，最后一段 tile 的 stage 数不足 5 时，前一段的 epilogue（silu + 量化）藏不进最后一段的 MMA 底下，
    # 【注】差额 max(0, 5 - 最后一段 stage 数) 记入代价。这些常数是经验值（推测：实测调参得来）。
    # an ACC_CNT op's split evens out stages + this penalty per extra M tile an instruction crosses: every segment is an
    # epilogue round of atomic adds, whose L2 throughput sets the epilogue's time; NVFP4 (down)
    SEG_PEN = 2.0
    SEG_PEN_FP8 = 12.0  # FP8 (out_proj, o_proj, in_z): their M tiles split in thirds, no instruction over two segments
    # gate_up's split charges max(0, LAST_E - the last segment's stages) per instruction over more than one M tile: a
    # shorter last segment does not hide the previous segment's epilogue under its MMAs
    LAST_E = 5.0
    # 【注】二分次数：代价上界是几千个 stage 量级，二分 48 次后区间宽度远小于 1 个 stage，足够收敛。
    BISECT_ROUNDS = 48  # the uneven splits' bisection of their bound: halved far below one stage
    # 【注】FIN（finisher）：ACC_CNT 的一种不用原子操作的实现。tile 的"后续 part"把 alpha 后的 fp32 部分和写进共享工作区（fslots），
    # 【注】每 part 每行 FIN_W = 3 个 16 字节字，每个字 = 3 个 token 行的和 + 1 个标签（3 × 3 = 9 ≥ 8 行）；
    # 【注】tile 的"首 part"（从 tile 偏移 0 开始的那段）等它们到齐后按固定顺序相加，结果确定且无原子。FIN_MAXP = 8 是工作区每 tile 的 part 槽数，
    # 【注】FIN_MAX_TILE_PARTS = 5 是 kernel 实际支持的上限（首 part + 4 个后续 part）。
    # 【注】标签 = (launch 奇偶 << 8) | (op 序号)，共 9 位，所以 FIN op 的 tag（1 + 序号）必须 < 256。
    FIN_MAXP = 8  # parts per M tile of a FIN op (megakernel.cu FIN_MAXP)
    FIN_W = 3  # 16-byte words of a FIN part per channel (megakernel.cu FIN_W)
    FIN_TAG_LIMIT = 256  # FIN ops' tags (1 + the op's index) stay below it: the words' 9-bit tag of parity and op
    FIN_MAX_TILE_PARTS = 5  # a FIN op's parts per M tile at most: the first and 4 later parts (megakernel.cu)
    FIN_NO_PART = 0xFF  # a FIN tile's first-stage entry past its parts (megakernel.cu fparts)
    AUX_PARK_MASK = 0xFF  # Instr.aux bits 8..15 (AUX_PARK_SHIFT): the TMEM park slots
    AUX_DEP_EARLY_LIMIT = 256  # Instr.aux bits 24..31 (AUX_DEP_EARLY_SHIFT): a dependency's lead below it
    # 【注】shared-B 生产者最多 64 个 M tile（kernel 中 lane l 累加 tile l 与 l + 32）；hidden 5120 / 128 = 40 个 tile，满足。
    SHARED_B_MAX_TILES = 64  # a shared-B producer's M tiles at most (megakernel.cu: lane l sums tiles l, l + 32)
    # 【注】哨兵：已发布的 B 字节在被写之前保持 0xFF（0xFF 在 e4m3 中是 NaN，量化器不会产生；按 kernel 注释，生产者也不会写出 0xFF 的 NVFP4 scale 字节）。
    # 【注】NVFP4 codes 区用 0x88（两个 0x8 半字节 = -0，量化器会存成 +0 即 0x0，所以不会出现）。消费者看到哨兵就知道"还没写好"，重新轮询——
    # 【注】这就是"验证式交接"（validated hand-off）：不靠计数器的 acquire，靠数据自校验。
    B_SENTINEL = 0xFF  # a published B byte not yet written (no FP8 code; NVFP4: its scales')
    NVFP4_CODE_SENTINEL = 0x88  # a published NVFP4 code byte not yet written (two 0x8 nibbles: -0, stored as +0)
    # 【注】OP_ZERO 用 16 字节 store，每段长度单位是 4 字节，所以段长要是 4 的倍数。
    ZERO_STORE_UNITS = 4  # OP_ZERO's 16-byte stores in the segments' 4-byte units
    # 【注】eps 必须 ≥ 最小正规 fp32，否则 rsqrt.approx.ftz 会把非正规 eps 冲成 0。
    RMS_EPS_MIN = 2.0**-126  # the smallest normal fp32: rms_rsqrt5120's rsqrt.approx.ftz flushes a denormal eps
    # 【注】zero_next_acc（本次 launch 中把下一次 launch 要用的累加器副本清零）以 16 字节为单位，并用 32 位乘除算每条指令的份额，所以要检查不溢出。
    ACC_WORD_BYTES = 16  # megakernel.cu zero_next_acc's 16-byte words: an accumulator copy holds one at least
    U32_LIMIT = 2**32  # zero_next_acc's 32-bit word count (the copies' words times the instruction count)
    # 【注】SFB_COPY_BYTES：一次 NVFP4 scale 拷贝（tcgen05.cp，32 行 × 16 字节）会读到的范围；PRO_THREADS：prologue 线程数 256（warp 8..15）。
    # 【注】GDN_HEAD_ITEMS：GDN core 每个 value head 拆 3 个 item（48 × 3 = 144 个 item，一个 SM 一个）；ATT_HEAD_QUARTERS：注意力每个 q head 的 256 维分 4 块。
    SFB_COPY_BYTES = 512  # an NVFP4 scale copy's reach, 32 rows x 16 bytes (megakernel.cu SFB_BYTES)
    PRO_THREADS = 256  # the prologue warps' threads (megakernel.cu NPRO)
    GDN_HEAD_ITEMS = 3  # the Gated DeltaNet core's items per value head (gdn_t.cuh GT_ITEMS)
    GDN_V_DIM = 128  # a value head's dims (gdn_t.cuh GT_V)
    ATT_HEAD_QUARTERS = 4  # a query head's quarters of its dims: the partial o's blocks (and the combine's items)
    COST_SLACK = 1e-9  # split_last's float slack when it checks the last range's cost against the bound

    # 【注】nsm：参与的 SM 数 = CTA 数（每 SM 一个 CTA）；之后每个 GEMV 都切成 nsm 条指令。
    def __init__(self, nsm: int, device: torch.device) -> None:
        self.nsm, self.device = nsm, device
        # 【注】descs：按添加顺序排列的 256 字节描述符；下标就是 Instr.desc，也被当作 op 的"身份"在各函数间传递（src、balance、prod/cons 都是它）。
        # 【注】sm_instrs[sm]：SM sm 的指令列表（已打包的 32 字节），按执行顺序。ctr_count[c]：计数器 c 每次 launch 需要的到达次数。
        self.descs: list[bytes] = []
        self.sm_instrs: list[list[bytes]] = [[] for _ in range(nsm)]
        self.ctr_count: list[int] = []
        self.ctr_val: dict[int, bool] = {}  # a GEMV op's counter -> whether the op is validated (val)
        # 【注】keep：描述符里只存裸地址，必须持有这些张量的 Python 引用，否则会被回收，kernel 读到野指针。
        # 【注】acc[desc]：host 侧记录 GEMV 的累加器、格式、切分区间等，供后续 op（消费者、balance、GDN / attention core）查询。
        self.keep: list[torch.Tensor] = []  # the tensors the descriptors point to
        self.acc: dict[int, dict] = {}  # desc index -> the op's output (format, ranges, buffers)
        self.act_of_ctr: dict[int, torch.Tensor] = {}  # a combine's counter -> the o_proj operand it publishes
        # 【注】gn_out：out_proj 的 desc 集合（其 B 由 GDN core 的 GT_GNORM 输出阶段发布）；op_kind 和若干 mark_* 靠它识别 out_proj。
        self.gn_out: set[int] = set()  # out_proj's desc under GT_GNORM (PRO_ACT on the core's operand: still out_proj)
        self.polled_epi_descs: set[int] = set()  # the GEMVs whose epilogue writes only polled tagged words

        # 【注】fin_n：已加的 FIN op 个数（第 n 个的 tag 是 n）；fin_ws：所有 FIN op 共用的一块工作区，靠标签区分 op 与 launch 奇偶。
        # the FIN ops so far and the workspace of their tagged words (fin_tables)
        self.fin_n = 0
        self.fin_ws: torch.Tensor | None = None

        # 【注】shared_b_producer：消费者 desc → 生产者 desc；draft_row_stages：aux 层生产者 → 其 spm；draft_rows_ctr：aux 残差行释放的计数器；
        # 【注】shared_b_last_ssq：上一个边界的平方和缓冲，下一次 link 时作为 ssq_prev。
        # shared B (link_shared_b): each consumer's producer, the aux layers' producers (their stages per M tile), the
        # counter their residual rows release, the last boundary's sums of squares (the next one's ssq_prev)
        self.shared_b_producer: dict[int, int] = {}
        self.draft_row_stages: dict[int, int] = {}
        self.draft_rows_ctr: int | None = None
        self.shared_b_last_ssq: torch.Tensor | None = None

        # 【注】draft_instrs / draft_wait_ctrs：draft 模型的每 SM 指令列表与它等待的本步计数器（attach_draft 登记，finalize 时拼接）。
        # the draft's proposal as instructions of the step (attach_draft): its per-SM lists, appended after the marks,
        # and the step's counters its instructions wait on
        self.draft_instrs: list[list[bytes]] | None = None
        self.draft_wait_ctrs: set[int] = set()

    # 【注】OP_PREV：V2 runner 异步调度下，host 不同步等 GPU；上一次 launch 的采样结果由本次 launch 顺手从 device ring 拷到 pinned host ring，
    # 【注】并替 host 做 post_update（更新 total_len、all_token_ids、bin_counts）。放在最后一个 SM 的第一条指令，与 SM 0 上的 BOOK 错开。
    def add_prev(self, *, rec: int, ring: dict, host: dict, flags: torch.Tensor, post: dict) -> None:
        """OP_PREV, the last SM's first instruction: the previous launched step's ring slot into the host ring and its
        flag, and the rest of V2's post_update of its request."""
        # host: pinned, ring's layout; flags: int32 per slot, pinned; post: total_len, all_token_ids, bin_counts or None
        # (OP_BOOK writes the request's last sampled token and computed tokens)
        # 【注】host 端张量必须是 pinned 内存（kernel 直接写 host 内存，零拷贝可见），且形状 / dtype 与 device ring 一致；
        # 【注】flags 是每个 ring 槽一个 int32 的完成标志；post 里的状态张量要求最内维连续，kernel 按行步长直接索引。
        for k in SS_HOST:
            assert host[k].is_pinned() and host[k].shape == ring[k].shape and host[k].dtype == ring[k].dtype, k
        assert flags.is_pinned() and flags.dtype == torch.int32 and flags.numel() == ring["sampled"].shape[0]
        all_ids, bins = post["all_token_ids"], post["bin_counts"]
        assert post["total_len"].dtype == all_ids.dtype == torch.int32 and post["total_len"].stride(0) == 1
        assert all_ids.stride(1) == 1 and (bins is None or (bins.dtype == torch.int32 and bins.stride(1) == 1))

        # 【注】按 PrevDesc 的字段顺序收集：ring 2 个（sampled, num_sampled）、host 3 个（h_sampled, h_num_sampled, h_flags）、状态 2 个。
        ring_tensors = [ring[k] for k in SS_HOST]
        host_tensors = [host[k] for k in SS_HOST] + [flags]
        states = [post[k] for k in ("total_len", "all_token_ids")]
        self.keep += ring_tensors + host_tensors + states + ([] if bins is None else [bins])
        # 【注】打包 PrevDesc：rec + 7 个张量 + bin_counts（可为 0）= 9 个指针；然后 all_token_ids / bin_counts 的行步长（int64）；
        # 【注】nt = ring 每槽的行数（NT）；pad0 = 0。
        self.descs.append(
            PREV.pack(
                rec,
                *(tensor.data_ptr() for tensor in ring_tensors + host_tensors + states),
                0 if bins is None else bins.data_ptr(),
                all_ids.stride(0),
                0 if bins is None else bins.stride(0),
                ring["sampled"].shape[1],
                0,
            )
        )

        # 【注】PREV 必须是最后一个 SM 的第一条指令；dep / done 都是 NO_CTR：不等任何人，也没人等它（本次 launch 里没有指令读它写的东西）。
        last_sm = self.nsm - 1
        assert last_sm > 0 and not self.sm_instrs[last_sm], "OP_PREV is the last SM's first instruction"
        self.sm_instrs[last_sm].append(INSTR.pack(Op.PREV, len(self.descs) - 1, NO_CTR, NO_CTR, 0, 0, 0, 0, 0, 0))

    # 【注】OP_BOOK：把本步输入（input_ids、positions、seq_lens、is_padding、block table 行）写进 vLLM V2 runner 的缓冲，
    # 【注】相当于在 GPU 上替 host 做 prepare_inputs；若上一步的 post_update 还没做（PREV_POST），也顺带补上。SM 0 的第一条指令。
    def add_book(self, *, rec: int, inputs: dict, states: dict, tables: dict, ring: dict) -> None:
        """OP_BOOK, SM 0's first instruction: the step's inputs written into the V2 runner's buffers, its request from
        the step record, and with the record's PREV_POST the previous launched step's last sampled token and computed
        tokens from its ring slot."""
        # inputs: input_ids, positions, seq_lens, is_padding; states: last_sampled, draft_tokens, num_computed; tables:
        # src / dst (uint64 bases per KV cache group), stride, num_blocks; ring: sampled, num_sampled, num_rejected
        # 【注】dtype / stride 断言：kernel 按固定类型和"最内维连续"直接读写这些缓冲。
        draft_tokens, num_blocks = states["draft_tokens"], tables["num_blocks"]
        assert (
            draft_tokens.dtype == torch.int64
            and draft_tokens.stride(1) == 1
            and num_blocks.dtype == torch.int32
            and num_blocks.stride(1) == 1
        )
        assert inputs["input_ids"].dtype == torch.int32 and inputs["positions"].dtype == torch.int64
        assert states["last_sampled"].dtype == torch.int64 and states["num_computed"].dtype == torch.int32
        assert tables["src"].dtype == tables["dst"].dtype == torch.uint64 and tables["stride"].dtype == torch.int64
        assert ring["sampled"].dtype == torch.int64 and ring["sampled"].stride(1) == 1
        assert ring["num_sampled"].dtype == ring["num_rejected"].dtype == torch.int32

        # 【注】按 BookDesc 字段顺序收集 14 个张量（加上 rec 共 15 个指针）：输入 4 个、请求状态 3 个、block table 4 个、ring 3 个。
        tensors = [inputs[k] for k in ("input_ids", "positions", "seq_lens", "is_padding")]
        tensors += [states[k] for k in ("last_sampled", "draft_tokens", "num_computed")]
        tensors += [tables[k] for k in ("src", "dst", "stride", "num_blocks")]
        tensors += [ring[k] for k in ("sampled", "num_sampled", "num_rejected")]
        self.keep += tensors
        # 【注】末尾 4 个 uint32：draft_tokens 的行步长、KV cache 组数 G（src 的元素个数，每组一个 uint64 基址）、num_blocks 的行步长、
        # 【注】nt（ring 每槽的行数，即 sampled 的行步长）。
        self.descs.append(
            BOOK.pack(
                rec,
                *(tensor.data_ptr() for tensor in tensors),
                draft_tokens.stride(0),
                tables["src"].numel(),
                num_blocks.stride(0),
                ring["sampled"].stride(0),
            )
        )

        # 【注】OP_BOOK 无依赖、无计数：它写的是 runner 的缓冲，本次 launch 内无人等待它。
        assert not self.sm_instrs[0], "OP_BOOK is SM 0's first instruction (before the embedding and any mark())"
        self.sm_instrs[0].append(INSTR.pack(Op.BOOK, len(self.descs) - 1, NO_CTR, NO_CTR, 0, 0, 0, 0, 0, 0))

    # 【注】OP_ZERO：本步新分配的 KV block 需要清零（与 vLLM 的 KVBlockZeroer 行为一致），所有 SM 平分。
    # 【注】每个 KV cache "段" s 由（基址、block 步长、页长）描述，单位 4 字节；要清零的 block id 在 step record 里（SR_ZERO_IDS）。
    def add_zero(self, *, seg_addrs: torch.Tensor, seg_strides: torch.Tensor, seg_pages: torch.Tensor, rec: int) -> int:
        """Zero the step's newly allocated blocks (ids in the step record) in the attention layers' caches as vLLM's
        KVBlockZeroer does, every SM a share; returns its counter."""
        # segment s of block b: [addr[s] + b * stride[s] * 4, + page[s] * 4) bytes
        assert seg_addrs.dtype in (torch.uint64, torch.int64) and seg_strides.dtype == torch.int64
        assert bool((seg_pages % self.ZERO_STORE_UNITS == 0).all()), "16-byte stores"

        # 【注】复用 OpDesc 槽位（plain_desc）：w = 段地址数组、in0 = 段步长数组、res_in = 段长度数组、n_out = 段数、n_inst = nsm（kernel 按 tile / n_inst 分份）。
        self.keep += [seg_addrs, seg_strides, seg_pages]
        self.descs.append(
            self.plain_desc(
                w=seg_addrs.data_ptr(),
                in0=seg_strides.data_ptr(),
                res_in=seg_pages.data_ptr(),
                rec=rec,
                n_out=seg_addrs.numel(),
                n_inst=self.nsm,
            )
        )

        # 【注】计数器到达数 2 * nsm：非 GEMV 指令也由 prologue warps 和 epilogue warps 各数一次（kernel 中 release 的注释 "counts the instruction twice"）。
        # 【注】每个 SM 一条 OP_ZERO，tile = sm，kernel 据此取自己那一份；返回的计数器由 add_attn 作为"写 KV cache 前要等的清零"使用。
        desc = len(self.descs) - 1
        ctr = self.new_counter(2 * self.nsm)
        for sm in range(self.nsm):
            self.sm_instrs[sm].append(INSTR.pack(Op.ZERO, desc, NO_CTR, ctr, 0, 0, sm, 0, 0, 0))

        return ctr

    # 【注】OP_EMBED：只在 SM 0 上一条指令，从 step record 读 token id，把 bf16 embedding 行写到 out [NT, 5120]；计数器 2 次到达。
    def add_embed(self, *, table: torch.Tensor, out: torch.Tensor, rec: int) -> int:
        """The input token's embedding row (token from the step record) into out (bf16), on SM 0."""
        assert table.dtype == torch.bfloat16 and table.is_contiguous()

        self.keep += [table, out]
        # 【注】plain_desc：w = embedding 表，in0 = 输出，K = hidden（表的列数），n_inst = 1。
        self.descs.append(self.plain_desc(w=table.data_ptr(), in0=out.data_ptr(), rec=rec, K=table.shape[1], n_inst=1))
        desc = len(self.descs) - 1
        ctr = self.new_counter(2)
        self.sm_instrs[0].append(INSTR.pack(Op.EMBED, desc, NO_CTR, ctr, 0, 0, 0, 0, 0, 0))

        return ctr

    # 【注】add_gemv：调度一个 GEMV（线性层）op，是本文件最核心的函数。流程：
    # 【注】1) 由权重形状算 mtiles（M tile 数）、spm（每 tile 的 stage 数）、stages = mtiles * spm；
    # 【注】2) 按 op 类型选切分算法得到每 SM 的 [r0, r1)：paired（gate_up）→ split_last；LM head → 整 tile 的 split；
    # 【注】其他 → split / split_balanced，必要时改用 split_aligned（每 tile ≤ 2 part）或 split_seg（ACC_CNT 的跨 tile 惩罚）；
    # 【注】3) 决定累加格式（F32 / CNT / FIN），分配累加器、输出、标签字等缓冲；
    # 【注】4) 打包 OpDesc，每个 SM 追加一条 Instr(op = GEMV, desc, dep, done, r0, r1, tile = sm)。返回 (完成计数器, desc 下标)。
    # 【注】注意：w 是 uint8 视图 [rows, 每行字节数]；K 是输入"值"的个数，不是字节数。
    def add_gemv(
        self,
        *,
        # 【注】主要参数：kind 权重格式；dep 依赖计数器；pro prologue 类型；alpha 反量化系数（MMA 原始和 × alpha = 真实值）；
        # 【注】gs 输入量化 scale（NVFP4：全局 scale 的乘数；FP8：s_in，除数）；sf NVFP4 权重 block scale（vLLM 的 swizzled 布局）；eps RMSNorm 的 eps；
        # 【注】src 生产者 op 的 desc；in0 / res_in / nw / x_out / r_out 同 OpDesc 同名字段（张量或地址都行，ptr() 统一转成地址）。
        w: torch.Tensor,
        kind: Kind,
        K: int,
        dep: int,
        pro: Pro,
        alpha: float,
        gs: float,
        sf: torch.Tensor | None = None,
        eps: float = 0.0,
        src: int = NO_CTR,  # the producing op whose output the prologue reads (its desc)
        in0: torch.Tensor | int = 0,
        res_in: torch.Tensor | int = 0,
        nw: torch.Tensor | int = 0,
        x_out: torch.Tensor | int = 0,
        r_out: torch.Tensor | int = 0,
        res_bf16: bool = False,
        # 【注】以下是可选模式开关，决定切分与累加方式（每个的作用见函数正文对应分支）。
        logits: torch.Tensor | None = None,  # the LM head: whole M tiles per instruction, bf16 logits
        act_gs: float | None = None,  # gate||up: w is [gate; up], the epilogue publishes the down op's NVFP4 operand
        is_exact: bool = False,  # order-independent sums: ACC_CNT words when an M tile has more than two parts
        is_aligned: bool = False,  # order-independent sums: a split with at most two parts per M tile (0 + a + b)
        val: bool = False,  # ACC_CNT: the validated hand-off (its consumers are RMSNorm prologues)
        balance: int | None = None,  # exact ops: a split evening out each SM's stages of this op and of op balance
        has_ll_out: bool = False,  # ACC_CNT: each output also as a tagged word {bf16, launch token & 0xffff}
        has_ll_parts: bool = False,  # ACC_F32: each part's sums as tagged words {fp32, token} a GDN core polls
        act_stride: int = 0,  # PRO_ACT: the operand validated, 2 copies act_stride bytes apart (GT_GNORM), dep NO_CTR
        fin: bool = False,  # ACC_CNT (shared B): each M tile finished by its first part from the others' tagged words
    ) -> tuple[int, int]:
        """A GEMV op over all rows of w (uint8 [rows, K bytes]) whose activations and outputs have NT token rows each;
        returns its completion counter and desc index."""
        # (shared B: an RMSNorm consumer, nw set, waits for its producer's count, then validates its published B)
        # 【注】act_stride 非 0 表示"验证式"输入：生产者按 launch 奇偶写两份，消费者逐 16 字节校验哨兵，不 acquire 计数器。
        # 【注】这种情况下要么不设依赖（GDN 的 out_proj），要么是 shared-B 消费者（nw 非 0）。
        assert not act_stride or (
            pro == Pro.ACT and kind in (Kind.FP8, Kind.NVFP4) and (dep == NO_CTR or self.ptr(nw))
        ), "a validated operand"

        # 【注】paired（gate_up）：w = [gate; up] 竖着拼接，真正的输出数 n_out = rows / 2；每个 paired tile 取 64 行 gate + 64 行 up → 64 个输出，
        # 【注】所以 mtiles = n_out / 64。非 paired：mtiles = ceil(rows / 128)，最后一个 tile 越界的行由 TMA 填 0。
        rows = w.shape[0]
        is_paired = act_gs is not None
        n_out = rows // 2 if is_paired else rows
        mtiles = n_out // (TILE_ROWS // 2) if is_paired else -(-rows // TILE_ROWS)
        # 【注】paired 要求 n_out 是 128 的倍数（paired_scales 按 128 行的 scale atom 重排）；n_out 是 16 的倍数（NVFP4 block）。
        assert not is_paired or n_out % TILE_ROWS == 0
        assert n_out % NVFP4_BLOCK == 0
        # 【注】每行权重字节数：NVFP4 每字节 2 个值 → K / 2；FP8 → K；BF16 → 2K（与 kernel stages_per_mtile 相同）。必须是 128 的整数倍。
        row_bytes = K // 2 if kind == Kind.NVFP4 else K if kind == Kind.FP8 else 2 * K
        assert row_bytes % STAGE_BYTES == 0
        # 【注】spm = 每个 M tile 在 K 方向的 stage 数；stages = 整个 op 的 stage 总数，也就是 stream-K 切分的总长度。
        spm = row_bytes // STAGE_BYTES
        stages = mtiles * spm
        # 【注】默认：每个 SM 一条指令（n_inst = nsm；区间可以为空 r0 == r1，空指令照样发、照样计数）；epilogue 默认 RED；p 对应 OpDesc.p[0..3]。
        n_inst = self.nsm
        epi = Epi.RED
        p = [0, 0, 0, 0]
        act = output = llw = qw = None

        # 【注】gate_up（paired）：epilogue 直接算 silu(gate) * up 并量化成 down 的 NVFP4 B operand（EPI_SILU），不用通用累加器。
        if is_paired:  # the down op's operand from the epilogue: no accumulator
            assert kind == Kind.NVFP4 and pro in (Pro.NORM_RESID, Pro.ACT)
            epi = Epi.SILU
            # 【注】切分用 split_last（带 LAST_E 惩罚的代价模型）。EPI_SILU 要求每个 tile 最多 2 个 part：前缀 part（某指令的最后一段）+ 后缀 part（下一指令的第一段）。
            ranges = self.split_last(stages, spm, self.LAST_E, [0] * n_inst)
            # 【注】断言：不存在"非空、首尾都不在 tile 边界、且整段落在同一个 tile 内部"的指令——那样的 tile 会有 3 个 part。
            for r0, r1 in ranges:  # a tile has at most two parts: a prefix (ends an instruction), a suffix (starts one)
                assert r0 == r1 or r0 % spm == 0 or r1 % spm == 0 or r0 // spm != (r1 - 1) // spm, (
                    "EPI_SILU: an instruction inside one M tile"
                )
            # 【注】F32 只是占位：不用累加器（nbytes = 0）。
            fmt, nbytes = AccFmt.F32, 0
            # the down op's operand in its B layout by absolute K chunk: codes [n_out / 256][CHUNK_B], scales after
            # 【注】act：down 的 B operand，按"绝对 K chunk"排布。down 的 K = n_out，NVFP4 一个 128 字节 chunk = 256 个值，共 n_out / 256 个 chunk；
            # 【注】先放全部 codes [chunk][CHUNK_B]，后放全部 scales [chunk][SFB_CHUNK]（与 SHARED_B_STRIDE 的 NVFP4 布局同构）。
            act = torch.zeros(n_out // 256 * (CHUNK_B + SFB_CHUNK), dtype=torch.uint8, device=self.device)
            # 【注】sums：被两条指令分开的 tile 中，后缀 part 先把 fp32 部分和存这里 [mtiles][NT][128]，前缀 part 取来加上自己的（0 + a + b，确定性）。
            sums = torch.zeros(mtiles * NT * TILE_ROWS, dtype=torch.float32, device=self.device)
            # 【注】tile_flags：每 tile 一个 uint32；后缀 part 存完 sums 后 release + 1，前缀 part 等它到 epoch + 1。
            tile_flags = torch.zeros(mtiles, dtype=torch.int32, device=self.device)
            self.keep += [act, sums, tile_flags]
            # 【注】p[0] = act（发布的 operand）、p[1] = sums、p[2] = flags（与 kernel OpDesc.p 的 EPI_SILU 注释一致）。
            p = [act.data_ptr(), sums.data_ptr(), tile_flags.data_ptr(), 0]
        # 【注】LM head：每条指令拿整数个 M tile（按 tile 均分），epilogue 直接写 bf16 logits = alpha * sum 到 x_out[t * n_out + row]，不需要跨 SM 合并。
        elif logits is not None:  # the LM head
            assert logits.dtype == torch.bfloat16 and logits.numel() >= NT * rows
            epi = Epi.LOGITS
            # 【注】把 tile 区间换算成 stage 区间（× spm）。
            ranges = [(tile_start * spm, tile_end * spm) for tile_start, tile_end in self.split(mtiles, n_inst)]
            x_out, fmt, nbytes = logits, AccFmt.F32, 0
            self.keep.append(logits)
        else:
            # 【注】balance：另一个 op 的 desc。给出时，把那个 op 在每个 SM 上的 stage 数当作"已有负载"，让两个 op 合起来每 SM 的 stage 数尽量相等
            # 【注】（step.py 用它让 in_proj_z 去填 in_proj_qkv 留下的空缺）。
            load = None if balance is None else [r1 - r0 for r0, r1 in self.acc[balance]["ranges"]]
            # 【注】无 balance：均匀 stream-K；有 balance：split_balanced（不均匀切分）。
            ranges = self.split(stages, n_inst) if load is None else self.split_balanced(stages, load)
            # 【注】不均匀切分会让某些 tile 有 > 2 个 part，fp32 原子加就不再确定，所以要求 is_exact（走 ACC_CNT）。
            assert balance is None or is_exact, "balance: an uneven split needs order-independent sums"
            # 【注】parts：最"碎"的那个 tile 被几个 part 分。
            parts = max(self.parts_per_tile(ranges, spm, mtiles))
            # 【注】is_aligned（各层输入投影，F32 输出）：若均匀切分造成 > 2 part，改用 split_aligned 保证每 tile ≤ 2 part，fp32 原子加仍然确定。
            if is_aligned and parts > 2:
                ranges = self.split_aligned(spm, mtiles, n_inst)
                parts = max(self.parts_per_tile(ranges, spm, mtiles))
            # 【注】is_exact 且 > 2 part（且不是 aligned / ll_parts）：改用 split_seg，在均衡 stage 数的同时惩罚跨 tile（每多跨一个 tile 多一轮原子 epilogue）。
            if is_exact and not is_aligned and not has_ll_parts and parts > 2:  # (ACC_CNT)
                penalty = self.SEG_PEN if kind == Kind.NVFP4 else self.SEG_PEN_FP8
                ranges = self.split_seg(stages, spm, penalty, load or [0] * n_inst)
                parts = max(self.parts_per_tile(ranges, spm, mtiles))
                assert parts > 2
            # 【注】最终累加格式：只有 is_exact 且确实 > 2 part 才用 ACC_CNT；否则用 fp32 原子加（≤ 2 part 时它已经确定）。
            fmt = AccFmt.CNT if is_exact and parts > 2 else AccFmt.F32
            # 【注】fin 只对 ACC_CNT 有意义（FIN 是 ACC_CNT 的无原子实现）；退回 F32 时自动关掉。
            fin = fin and fmt == AccFmt.CNT
            # (FIN: no accumulator, nothing to zero; ACC_F32: 4-byte sums, ACC_CNT: 8-byte counted words)
            # 【注】累加器字节数 = NT 行 × mtiles * 128 列 × 每值 4 字节（F32）或 8 字节（CNT 计数字）；FIN 不需要累加器。
            nbytes = 0 if fin else NT * mtiles * TILE_ROWS * (4 if fmt == AccFmt.F32 else 8)
            # 【注】has_ll_parts（GDN 层的 in_proj_qkv）：每个 part 的 fp32 和不做原子加，而是写成带标签的 64 位字 {fp32, (epoch + 1) << 1 | 是否两 part 中的首 part}，
            # 【注】GDN core 直接轮询这些字，省一次"等计数器"。qw 形状 [2 个 part][NT][mtiles * 128]，地址放在 p[3]。
            if has_ll_parts:
                assert fmt == AccFmt.F32 and parts <= 2, "ll_parts: <= 2 parts per M tile, fp32 sums"
                qw = torch.zeros(2 * NT * mtiles * TILE_ROWS, dtype=torch.int64, device=self.device)
                self.keep.append(qw)
                p = [0, 0, 0, qw.data_ptr()]
            # 【注】ACC_CNT：tile_parts[mt] = 该 tile 的 part 数（uint8），kernel 用它判断"计数满了"，由完成计数的那个 part 写 bf16 输出 p[0]。
            if fmt == AccFmt.CNT:  # the bf16 output the completing parts store, the parts per M tile
                assert parts < MAX_PARTS
                tile_parts = torch.tensor(
                    self.parts_per_tile(ranges, spm, mtiles), dtype=torch.uint8, device=self.device
                )
                # 【注】val（验证式交接，用于被 RMSNorm prologue 消费的 op）：bf16 输出按 launch 奇偶两份，初值全 0xFFFF（一个 NaN 位型）作哨兵；
                # 【注】消费者逐值校验"不是哨兵"，而不是 acquire 计数器。验证式 op 的计数是 relaxed，无法顺带发布 prologue 写的残差切片，所以禁止 x_out / r_out。
                if val:  # two copies by launch parity, at the sentinel 0xFFFF until written
                    assert not x_out and not r_out, (
                        "a validated op: no prologue stores (its count does not release them)"
                    )
                    output = torch.full((2, NT * mtiles * TILE_ROWS), -1, dtype=torch.int16, device=self.device).view(
                        torch.bfloat16
                    )
                    # 【注】p[0] = 两份输出的基址，p[1] = 每 tile part 数，p[2] = 两份之间的字节距离（kernel cnt_out 用 epoch & 1 选份）。
                    p = [output.data_ptr(), tile_parts.data_ptr(), output.stride(0) * output.element_size(), 0]
                else:
                    # 【注】非 val：单份 bf16 输出，消费者等计数器后读。
                    output = torch.zeros(NT * mtiles * TILE_ROWS, dtype=torch.bfloat16, device=self.device)
                    p = [output.data_ptr(), tile_parts.data_ptr(), 0, 0]
                # 【注】has_ll_out（in_proj_z）：输出再写一份带标签的 32 位字 {bf16, (epoch + 1) 的低 16 位}，GDN core 的 gated norm 轮询它作为门控 z。
                if has_ll_out:
                    assert not val, "ll_out: not with the validated hand-off"
                    llw = torch.zeros(NT * mtiles * TILE_ROWS, dtype=torch.int32, device=self.device)
                    p[3] = llw.data_ptr()
                    self.keep.append(llw)
                self.keep += [output, tile_parts]
            else:
                # 【注】F32 分支不允许 val / ll_out：它们只在 ACC_CNT 的"完成 part 写 bf16"路径上实现。
                assert not val and not has_ll_out, "the validated hand-off and the tagged words are ACC_CNT's"

        # 【注】gate_up 的 NVFP4 权重 scale 要按 paired tile 的顺序重排，使每个 stage 的 scale 是连续 2 KB（一个 atom 组），producer 一次 bulk copy 拿到。
        if is_paired:  # the weight scales in the paired tiles' order (one 2 KB atom group per stage)
            sf = self.paired_scales(sf, n_out, K)
            self.keep.append(sf)
        # 【注】check_prologue：在 host 上静态检查这个 prologue + 切分落在 kernel 的 smem 预算与支持范围内。
        self.check_prologue(pro, K, kind, src, ranges, spm, res_bf16)
        # (megakernel.cu rms_rsqrt5120: rsqrt.approx.ftz of a mean + eps >= eps)
        if pro in (Pro.NORM_IN, Pro.NORM_RESID):
            assert math.isfinite(eps) and eps >= self.RMS_EPS_MIN, (
                f"RMSNorm eps {eps}: rms_rsqrt5120 needs a normal eps"
            )

        # 【注】累加器两份（[2, nbytes]，按 launch 奇偶 epoch & 1 交替使用）：本次 launch 期间把下一次要用的那份清零（kernel zero_next_acc），
        # 【注】省掉单独的清零 kernel；至少 16 字节，因为清零以 16 字节为单位。
        acc = torch.zeros(2, max(nbytes, self.ACC_WORD_BYTES), dtype=torch.uint8, device=self.device)
        self.keep.append(acc)
        # 【注】FIN op 需要的 tag、共享工作区地址、每 tile 各 part 起点表（EPI_SILU 与 LM head 不走 FIN）。
        fin_tag, fin_ws, fin_parts = 0, 0, 0
        if not is_paired and logits is None and fin:
            fin_tag, fin_ws, fin_parts = self.fin_tables(ranges, spm, mtiles)
        # (megakernel.cu zero_next_acc: the copies' 16-byte words times the instruction count in 32 bits)
        assert (
            max(nbytes, self.ACC_WORD_BYTES) // self.ACC_WORD_BYTES * n_inst < self.U32_LIMIT
            and NT * mtiles * TILE_ROWS * 2 // self.ACC_WORD_BYTES * n_inst < self.U32_LIMIT
        )
        # (xn and twin: set by the ops added after it; ll, gate_ll and qstash: 0)
        # 【注】打包 OpDesc（字段顺序见文件头 DESC 的注释）。
        self.descs.append(
            DESC.pack(
                # 【注】Q 字段：w；tmap（paired 时 box 只有 64 行：一个 tile 的 gate 半与 up 半各加载一次）；sf；in0；
                w.data_ptr(), self.tmap(w, TILE_ROWS // 2 if is_paired else TILE_ROWS), self.ptr(sf), self.ptr(in0),
                # 【注】res_in, nw, x_out, r_out；
                self.ptr(res_in), self.ptr(nw), self.ptr(x_out), self.ptr(r_out),
                # 【注】acc（只有 EPI_RED 才把累加器地址写进描述符）、rec = 0、p[0..3]；
                acc.data_ptr() if epi == Epi.RED else 0, 0, *p,
                # 【注】4 个 float：alpha, gs, eps, act_gs（gate_up：down 的输入全局 scale，silu 后量化用）；
                alpha, gs, eps, float(act_gs or 0.0),
                # 【注】uint32：K, n_out, kind, pro, src, acc_fmt, n_inst, paired, mtiles, acc_bytes；
                K, n_out, kind, pro, src, fmt, n_inst, int(is_paired), mtiles, nbytes,
                # 【注】res_bf16, epi, val，xn / ll / gate_ll / qstash / twin = 0，act_stride，fin（tag），然后两个 Q：fslots, fparts；
                int(res_bf16), epi, int(val), 0, 0, 0, 0, 0, act_stride, fin_tag, fin_ws, fin_parts,
                # 【注】shared_b_cons, shared_b_stride, shared_b, shared_xn, shared_b_ext 先填 0，由 link_shared_b 回填。
                0, 0, 0, 0, 0,
            )
        )  # fmt: skip

        # 【注】记录 host 侧元信息，后续 op 会查（GDN core 读 qkvz 的累加器、down 读 gate_up 的 act、balance 读 ranges 等）。
        desc = len(self.descs) - 1
        self.acc[desc] = dict(t=acc, fmt=fmt, rows=rows, spm=spm, ranges=ranges, act=act, val=val, llw=llw, qw=qw)
        if has_ll_parts:
            self.polled_epi_descs.add(desc)
        # 【注】PRO_COPY_B（in_proj_z）：B 由本 SM 上前一条指令（in_proj_qkv）的 prologue 写，所以把前一个 op 的 twin 置 1，让它的 prologue 多编码一份。
        # 【注】用 SM 0 最后一条指令找"前一个 op"——所有 SM 的上一条都是同一个 op。
        if pro == Pro.COPY_B:  # the previous op's prologue encodes this op's B (its twin)
            prev_op = INSTR.unpack(self.sm_instrs[0][-1])[InstrField.DESC_INDEX]
            self.set_field(prev_op, DESC_TWIN, 1)

        # 【注】完成计数器：每条指令 prologue + epilogue 各一次 → 2 * n_inst；val 的 op 的 done 带 DONE_RELAXED。
        # 【注】每个 SM 追加一条 Instr：tile = sm（kernel 的 zero_next_acc 等按 tile / n_inst 分份），aux / pr0 / pr1 先填 0，由 finalize 的 mark_* 补上。
        ctr = self.new_counter(2 * n_inst)  # every instruction's prologue and epilogue
        self.ctr_val[ctr] = val
        done_ctr = ctr | (DONE_RELAXED if val else 0)
        for sm, (r0, r1) in enumerate(ranges):
            self.sm_instrs[sm].append(INSTR.pack(Op.GEMV, desc, dep, done_ctr, r0, r1, sm, 0, 0, 0))

        return ctr, desc

    # 【注】add_gdn_t：Gated DeltaNet 层的 core（短卷积 + delta rule 状态递推 + 输出阶段的 gated RMSNorm），每个 SM 一条 OP_GDNT。
    # 【注】"replaySSM"：投机解码中被拒绝的 token 不能污染状态，下一步要按上一步实际接受的 token 数从记录（rec）回放出正确状态；
    # 【注】这一步回放可以拆成单独的 OP_GDNT_PRE 指令，插在 pre_at 处（step.py：前一层 gate_up 之后、down 之前），与前一层的 MLP 重叠（推测：为隐藏回放延迟）。
    def add_gdn_t(
        self,
        *,
        dep: int,
        conv_w: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        out: torch.Tensor,
        ll: torch.Tensor,
        scale: float,
        src_qkvz: int,
        run: torch.Tensor,  # the layer's running state
        rec: torch.Tensor,  # its replay record (2 copies)
        step: int,  # the device address of the step's OP_GDNT words
        group: int,  # the layer's mamba group among the step's block-table rows
        # out_proj's gated RMSNorm in the output phase (GT_GNORM), which writes out_proj's FP8 operand: dict(act=,
        # act_stride=, nw=, eps=, s_in=, ssx=, zw= (None: layer 0's qkvz sums), zrs=)
        gnorm: dict,
        src_ba: int = NO_CTR,
        ba_w: torch.Tensor | None = None,
        reads_src_words: bool = False,
        pre_at: list[int] | None = None,  # (mark()) the replay as OP_GDNT_PRE instructions there, the core GT_REPLAYED
    ) -> int:
        """The Gated DeltaNet core of a T-token block under replaySSM (OP_GDNT, gdn_t.cuh) on the qkvz projection
        src_qkvz; returns its completion counter."""
        # inputs: in_proj_qkv's tagged words (reads_src_words, Q_LL) or its fp32 accumulator after the dependency; b / a
        # from the dot products with the normed input its prologue left (ba_w) or the in_proj_ba op src_ba's bf16 output
        # 【注】GDN core 直接读 in_proj_qkv 的 fp32 和，所以那个 op 必须是 F32（≤ 2 part）。
        qkvz_acc = self.acc[src_qkvz]
        assert qkvz_acc["fmt"] == AccFmt.F32, "the GDN core reads the qkvz sums as fp32"
        # 【注】b / a 二选一来源：要么 in_proj_ba 是独立 op（第 0 层，src_ba），要么 core 用 ba_w 的点积（后续层，由 in_proj_qkv 的 prologue 预算）。
        assert (ba_w is None) != (src_ba == NO_CTR), "b / a from an op or from the core's dot products"
        qkvz_desc = DESC.unpack(self.descs[src_qkvz])
        # 【注】qw_t：累加器是 [NT][mtiles * 128]（token 主序），同一通道相邻 token 相隔一整行 = mtiles * 128 个元素。
        # (token-major: a channel's T tokens one row of the projection apart)
        qw_t = qkvz_desc[OpDescField.MTILES] * TILE_ROWS
        # 【注】输入模式：GT_IN_LL 轮询带标签字，qw_part = 两个 part 区之间的距离（元素数的一半）；
        # 【注】GT_IN_ACC 等计数器后读 fp32 累加器，qw_part = 两个奇偶副本之间的字节距离（acc 的 stride(0)）。
        if reads_src_words:
            assert qkvz_acc["qw"] is not None
            in_mode, qw, qw_part = GT_IN_LL, qkvz_acc["qw"].data_ptr(), qkvz_acc["qw"].numel() // 2
        else:
            in_mode, qw, qw_part = GT_IN_ACC, qkvz_acc["t"].data_ptr(), qkvz_acc["t"].stride(0)

        # 【注】GT_BA_SMEM：in_proj_qkv 的 prologue 把本 SM 那个 item 的 b / a 和留在 smem（下面回填 OpDesc.xn 触发）；ba 指向 in_proj_ba 权重 [96, 5120] bf16。
        # the dot products' sums, left in smem by in_proj_qkv's prologue (OpDesc::xn: ba is its rows)
        if ba_w is not None:
            assert ba_w.dtype == torch.bfloat16 and ba_w.is_contiguous() and ba_w.shape == (2 * GDN_V_HEADS, K_NORM)
            ba_mode, ba, ba_stride = GT_BA_SMEM, ba_w.data_ptr(), 0
        # 【注】GT_BA_OP：读 in_proj_ba op 的 bf16 输出（p[0]）及其奇偶步长（p[2]）；要求它是非验证式的 ACC_CNT。
        else:
            ba_acc = self.acc[src_ba]
            assert ba_acc["fmt"] == AccFmt.CNT and not ba_acc["val"]
            ba_desc = DESC.unpack(self.descs[src_ba])
            # the op's bf16 output and its parity stride (OpDesc p[0], p[2])
            ba_mode, ba, ba_stride = GT_BA_OP, ba_desc[OpDescField.P0], ba_desc[OpDescField.P2]

        # 【注】alpha：in_proj_qkv 的反量化系数，core 读原始和后自己乘。
        alpha = qkvz_desc[OpDescField.ALPHA]
        # 【注】形状检查与保活。gnorm.act 至少要放下 48 个 head × CHUNK_B 再加一个奇偶步长（两份副本）；ssx 是每 head 3 个 item × NT 的平方和交换区。
        assert conv_state.dim() == 3 and conv_state.stride(2) == 1 and ssm_state[0].is_contiguous()
        self.keep += [conv_state, ssm_state, out, ll, run, rec] + ([ba_w] if ba_w is not None else [])
        assert gnorm["act"].dtype == torch.uint8
        assert gnorm["act"].numel() >= GDN_V_HEADS * CHUNK_B + gnorm["act_stride"]
        assert gnorm["ssx"].dtype == torch.int64 and gnorm["ssx"].numel() >= GDN_V_HEADS * self.GDN_HEAD_ITEMS * NT
        self.keep += [gnorm["act"], gnorm["nw"], gnorm["ssx"]] + ([gnorm["zw"]] if gnorm["zw"] is not None else [])

        # 【注】打包 GdnTDesc（字段顺序见文件头 GDNT 的注释）。
        self.descs.append(
            GDNT.pack(
                # 【注】13 个 Q：conv_w, a_log, dt_bias, run（运行状态）, ssm_state, conv_state（vLLM 的状态缓存），
                conv_w.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), run.data_ptr(), ssm_state.data_ptr(),
                # 【注】rec（回放记录，两份）, qw（输入）, ll（输出标签字）, out（bf16 输出）, step（本步 GDNT 字的设备地址）, ba, gate_src = 0；
                conv_state.data_ptr(), rec.data_ptr(), qw, ll.data_ptr(), out.data_ptr(), step, ba, 0,
                # 【注】2 个 float：scale（K^-0.5）、q_alpha；
                scale, alpha,
                # 【注】12 个 uint32：conv / ssm 槽步长、conv_len（3 + 投机 token 数）、qw_part、qw_ch = 1、group（mamba 组）、in_mode、ba_mode、
                conv_state.stride(0), ssm_state.stride(0), conv_state.shape[1], qw_part, 1, group, in_mode, ba_mode,
                # 【注】flags（GT_GNORM 恒开；给了 pre_at 再加 GT_REPLAYED）、ba_stride、gate_stride = 0、qw_t；
                (GT_REPLAYED if pre_at is not None else 0) | GT_GNORM, ba_stride, 0, qw_t,
                # 【注】GT_GNORM 段：zw（in_proj_z 的标签字，第 0 层为 0）、act（out_proj 的 FP8 operand）、nw、ssx，以及 eps、1 / s_in、zrs、act_stride。
                self.ptr(gnorm["zw"]), self.ptr(gnorm["act"]), self.ptr(gnorm["nw"]), self.ptr(gnorm["ssx"]),
                float(gnorm["eps"]), 1.0 / gnorm["s_in"], int(gnorm["zrs"]), int(gnorm["act_stride"]),
            )
        )  # fmt: skip

        # 【注】GT_BA_SMEM 时回填 in_proj_qkv 的 OpDesc.xn = 1 + core 的 desc：告诉它的 prologue 顺带算出本 SM 那个 item 的 b / a。
        desc = len(self.descs) - 1
        if ba_w is not None:  # in_proj_qkv's prologue computes the b / a sums of this SM's item
            self.set_field(src_qkvz, DESC_XN, 1 + desc)

        # 【注】每个 SM 一条 OP_GDNT（tile = sm 就是 item 号；kernel 中 item < 144 才有活，其余指令没有 item 可做）；计数器 2 * nsm。
        # 【注】给了 pre_at 时，在每个 SM 事先记下的位置插一条 OP_GDNT_PRE（无依赖、不计数）：同一 item 落在同一 SM，回放出的状态和窗口留在本 SM 上。
        ctr = self.new_counter(2 * self.nsm)  # every instruction twice: prologue warps and epilogue warps
        for sm in range(self.nsm):
            self.sm_instrs[sm].append(INSTR.pack(Op.GDNT, desc, dep, ctr, 0, 0, sm, 0, 0, 0))
            if pre_at is not None:  # (the same item on the same SM: the replay's state and window stay on it)
                self.sm_instrs[sm].insert(pre_at[sm], INSTR.pack(Op.GDNT_PRE, desc, NO_CTR, NO_CTR, 0, 0, sm, 0, 0, 0))

        return ctr

    # 【注】记下每个 SM 当前的指令数，作为日后插入 OP_GDNT_PRE 的位置（step.py 在 gate_up 之后调用）。
    def mark(self) -> list[int]:
        """The SMs' current instruction counts (where add_gdn_t's pre_at inserts the replay instructions)."""
        return [len(sm_list) for sm_list in self.sm_instrs]

    # 【注】add_attn：全注意力层的 core，两阶段 split-KV（flash-decoding 式）：
    # 【注】OP_ATTN：4 个 kv head × n_splits 段，每段处理该 head 的一部分 KV 序列，产出部分输出 po 与每 split 的 (m, l)；
    # 【注】OP_ATTN_COMBINE：96 个 item（24 个 q head × 4 个 64 维块）合并各 split，再量化成 o_proj 的 FP8 B operand（act）。
    # 【注】q / k 的 RMSNorm、M-RoPE 和新 token 写 KV cache 也在 OP_ATTN 里做（依据 AttnDesc 的 qn_w / kn_w / cos_sin 字段与下方"cache write"注释）。
    def add_attn(
        self,
        *,
        dep: int,
        src: int,
        kv_cache: torch.Tensor,
        kb_per_mb: int,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        rec: int,
        scale: float,
        eps: float,
        sections: tuple[int, int, int],
        zero_ctr: int | None,
        o_s_in: float,
        att_group: int = 0,  # the layer's attention KV cache group among the step's (its block-table row in the record)
    ) -> int:
        """A full-attention core of T <= ATT_NT tokens on the qkv projection op src: OP_ATTN (kv heads x splits) then
        OP_ATTN_COMBINE, which publishes o_proj's FP8 operand (act_of_ctr); returns the combine's counter."""
        assert kv_cache.dtype == torch.bfloat16 and kv_cache.is_contiguous()
        # tokens per kernel block: 64, or 32 when 64 does not divide vLLM's block size (800 tokens at 3 drafts per step)
        # 【注】kv_cache 形状 [kernel blocks, 4 个 kv head, block_tokens, 512]（每行 k 256 | v 256，bf16）；block_tokens 为 64 或 32。
        block_tokens = kv_cache.shape[2]
        assert block_tokens in (ATT_PAGE // 2, ATT_PAGE), "kernel blocks"
        assert tuple(kv_cache.shape[1:]) == (ATT_KV_HEADS, block_tokens, ATT_ROW_BYTES // 2), "kernel blocks"
        # 【注】qkv 投影必须是 F32：注意力直接读它的 fp32 累加器（kernel acc_copy）。
        assert self.acc[src]["fmt"] == AccFmt.F32, "the attention core reads the qkv sums as fp32"
        assert cos_sin.dtype == torch.bfloat16 and cos_sin.is_contiguous()
        # 【注】n_splits = nsm / 4：每个 kv head 分到 nsm / 4 段，4 * n_splits ≤ nsm，正好每个 SM 至多一条 OP_ATTN。
        n_splits = max(1, self.nsm // ATT_KV_HEADS)
        assert n_splits <= ATT_MAX_SPLITS

        # 【注】TMA map 把 KV cache 看成 [blocks × 4 × block_tokens 行, 1024 字节] 的二维矩阵，box = 128 字节 × block_tokens 行。
        rows = kv_cache.shape[0] * ATT_KV_HEADS * block_tokens
        tmap = torch.ops.pear_deploy_blackwell_nvfp4.make_tmap(kv_cache, rows, ATT_ROW_BYTES, block_tokens).to(
            self.device
        )
        # the splits' partials: o, bf16 blocks [query head][quarter][split][tokens][64]; m, l [query head][split][T][2]
        # 【注】po：bf16 [24 q head][4][n_splits][8 token][64]；ml：fp32 [24][n_splits][8][2]（每 split 的 max 与 sum）；
        # 【注】act：o_proj 的 B，6144 / 128 = 48 个 chunk × CHUNK_B（FP8 每字节一个值）。
        po = torch.zeros(
            ATT_Q_HEADS * self.ATT_HEAD_QUARTERS * n_splits * ATT_PO_BLOCK, dtype=torch.bfloat16, device=self.device
        )
        ml = torch.zeros(ATT_Q_HEADS * n_splits * ATT_NT * 2, dtype=torch.float32, device=self.device)
        act = torch.zeros(ATT_OUT // STAGE_BYTES * CHUNK_B, dtype=torch.uint8, device=self.device)  # o_proj's B layout
        self.keep += [tmap, po, ml, act, kv_cache, q_norm_w, k_norm_w, cos_sin]

        # 【注】打包 AttnDesc。8 个 Q：kv, tmap, q_norm, k_norm, cos_sin, po, act, rec；4 个 float：scale * log2(e)、q / k norm 的 eps、
        # 【注】o_proj 的 FP8 输入 scale、0（f3）；6 个 uint32：src（qkv 的 desc）、n_splits、kb_per_mb（一个 block-table 项含几个 kernel block）、
        # 【注】M-RoPE 的 sec1 / sec2、group（本层 KV cache 组在 record 里的 block-table 行）；然后 trace = 0、ml、kb_shift = log2(block_tokens)（64 → 6，32 → 5）。
        self.descs.append(
            ATTN.pack(
                kv_cache.data_ptr(), tmap.data_ptr(), q_norm_w.data_ptr(), k_norm_w.data_ptr(), cos_sin.data_ptr(),
                po.data_ptr(), act.data_ptr(), rec, scale * LOG2E, eps, o_s_in, 0.0, src, n_splits, kb_per_mb,
                sections[1], sections[2], att_group, 0, ml.data_ptr(), block_tokens.bit_length() - 1,
            )
        )  # fmt: skip

        # 【注】split 计数器：n 条 OP_ATTN × 2。zero_aux：本步若有清零，aux = 清零计数器 + 1（0 表示不等），写 KV cache 前要等新 block 清零完。
        desc = len(self.descs) - 1
        n = ATT_KV_HEADS * n_splits
        c_split = self.new_counter(2 * n)
        zero_aux = zero_ctr + 1 if zero_ctr is not None else 0  # the cache write waits for the step's block zeroing

        # a dry copy of each combine item before the split on its SM (no dependency, no counter): the combine's code is
        # warmed while the prologue warps wait for the qkv projection
        # 【注】combine item i 放在 SM (nsm - 1 - i)，从最后一个 SM 倒着排，与从 SM 0 正着排的 OP_ATTN 错开。
        # 【注】先插一条 AUX_DRY 的空跑 combine（无依赖、不计数），预热指令缓存。
        for i in range(ATT_COMBINE_ITEMS):
            sm = (self.nsm - 1 - i) % self.nsm
            self.sm_instrs[sm].append(INSTR.pack(Op.ATTN_COMBINE, desc, NO_CTR, NO_CTR, i, 0, i, AUX_DRY, 0, 0))
        # 【注】OP_ATTN 指令 i 放在 SM i % nsm；r0 = tile = i，即 (kv head, split) 的编号；aux = zero_aux。
        for i in range(n):
            self.sm_instrs[i % self.nsm].append(INSTR.pack(Op.ATTN, desc, dep, c_split, i, 0, i, zero_aux, 0, 0))

        # 【注】真正的 combine：等所有 split（c_split），完成计 c_comb（96 × 2）；act_of_ctr 记下 c_comb → act，step.py 拿它当 o_proj 的 in0。
        c_comb = self.new_counter(2 * ATT_COMBINE_ITEMS)
        self.act_of_ctr[c_comb] = act
        for i in range(ATT_COMBINE_ITEMS):
            sm = (self.nsm - 1 - i) % self.nsm
            self.sm_instrs[sm].append(INSTR.pack(Op.ATTN_COMBINE, desc, c_split, c_comb, i, 0, i, 0, 0, 0))

        return c_comb

    # 【注】投机采样器（verify + 采样）的三个阶段，全部跑在 prologue warps 上：
    # 【注】A：每 SM 一个 item = (行, chunk)，算该块 logits 的 max / sum-exp 与直方图（top-p nucleus 用），一行的最后一块完成接受测试；
    # 【注】B：每 SM 负责词表的一个切片（重采样分布）；C：SM 0 上产出最终 token。依赖链：lm_head → A → B → C。
    def add_spec_sample(self, *, lm_ctr: int, logits: torch.Tensor, ring: dict, rec: int) -> int:
        """The spec sampler's phases A to C after the LM head (its counter lm_ctr, its logits [NT, V]) on the prologue
        warps of every SM, into ring's SS_RING outputs (RING slots of NT rows); returns the last phase's counter."""
        # A: item i (row, chunk) of the step's T rows (min(LP_MAX_CHUNKS, nsm // T) chunks each), a row's last chunk
        # done its nucleus and test; B: a slice of the vocabulary per SM; C: the resampled token on SM 0
        nt, V = logits.shape
        # 【注】断言：A 阶段每行能分到 nsm // T 个 chunk，乘以每 chunk 元素数要 ≥ V；B 阶段 nsm 个切片要覆盖 V；V < 2^18（直方图 bin 编码上限）。
        assert (self.nsm // nt) * LP_CHUNK_ELEMS >= V and self.nsm * SS_SLICE_ELEMS >= V and V < SS_MAX_VOCAB

        device = self.device
        # 【注】scratch 按 SsDesc 字段顺序：part, hist, rhist, done, dpart, amax, state；rhist / done 按英文注释要求在两步之间保持为 0。
        scratch = [
            torch.zeros(self.nsm * SS_PART_BYTES, dtype=torch.uint8, device=device),  # part (SsPart per item)
            torch.zeros(self.nsm * SS_HIST_WORDS, dtype=torch.int32, device=device),  # hist (per item)
            torch.zeros(nt * SS_ROW_BINS, dtype=torch.int32, device=device),  # rhist (per row; zero between steps)
            torch.zeros(nt, dtype=torch.int32, device=device),  # done (per row; zero between steps)
            torch.zeros(self.nsm * 2, dtype=torch.float32, device=device),  # dpart (float2 per item)
            torch.zeros(self.nsm, dtype=torch.int64, device=device),  # amax (a key per slice)
            torch.zeros(SS_STATE_BYTES, dtype=torch.uint8, device=device),  # state (SsFact, SsRow x SS_MAX_T)
        ]
        outs = [ring[k] for k in SS_RING]
        self.keep += scratch + outs
        # 【注】打包 SsDesc：logits、7 块 scratch、rec、3 个 ring 输出；V、每行最多 chunk 数、nt（logits 行数 = NT）、slices = nsm。
        self.descs.append(
            SSD.pack(
                logits.data_ptr(),
                *(tensor.data_ptr() for tensor in scratch),
                rec,
                *(tensor.data_ptr() for tensor in outs),
                V,
                LP_MAX_CHUNKS,
                nt,
                self.nsm,
            )
        )

        desc = len(self.descs) - 1
        # 【注】三个计数器：A、B 各 2 * nsm；C 只有 SM 0 一条 → 2。r0 和 tile 都填 sm（item / 切片号）。返回 C 的计数器（draft 等它拿 token）。
        c_a, c_b, c_c = self.new_counter(2 * self.nsm), self.new_counter(2 * self.nsm), self.new_counter(2)
        for sm in range(self.nsm):
            self.sm_instrs[sm].append(INSTR.pack(Op.SS_A, desc, lm_ctr, c_a, sm, 0, sm, 0, 0, 0))
        for sm in range(self.nsm):
            self.sm_instrs[sm].append(INSTR.pack(Op.SS_B, desc, c_a, c_b, sm, 0, sm, 0, 0, 0))
        self.sm_instrs[0].append(INSTR.pack(Op.SS_C, desc, c_b, c_c, 0, 0, 0, 0, 0, 0))

        return c_c

    # 【注】link_shared_b（shared B）：把"下一个 RMSNorm GEMV 的 prologue 工作"挪进"上一个 GEMV 的 epilogue"。
    # 【注】常规路径：生产者（如 down）所有 part 合并出 bf16 输出 → 计数器 → 消费者（下一层 in_proj）的 prologue 读输出 + 残差、做 RMSNorm、量化成 B。
    # 【注】shared-B 路径：生产者是 FIN op，每个 M tile（128 个通道）的 finisher 合并完就地算 x = out + 残差、本 tile 的平方和 ssq，
    # 【注】并直接把消费者的 B 写出来（hidden 5120 = 40 个 tile，一个 finisher 负责 128 个通道）。RMSNorm 的 rstd 依赖整行平方和，
    # 【注】finisher 不等别的 tile：先用由上一个边界平方和得到的 c_t 做缩放并量化（erstd = 1），再由消费者的 epilogue 乘修正因子 f_t = rstd_t / c_t。
    # 【注】效果：省掉一次"生产者完成 → 消费者 prologue"的串行等待。返回本次 finisher 写出的 x 副本（xs），作为下一个边界 finisher 的残差输入。
    def link_shared_b(
        self,
        prod: int,
        cons: int,
        *,
        rin: torch.Tensor | None = None,
        xn: bool = False,
        xs: bool = True,
        aux: torch.Tensor | None = None,
        ssq_prev: torch.Tensor | None = None,
        ba_w: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """The finishers of FIN op prod build the B operand of its RMSNorm consumer cons; returns their x copies (xs)
        for the next finisher's residual."""
        # 【注】前置检查：生产者必须是 FIN + ACC_CNT；消费者必须是 NORM_RESID、K = 5120、且 src 指向这个生产者。
        prod_desc, cons_desc = list(DESC.unpack(self.descs[prod])), DESC.unpack(self.descs[cons])
        assert prod_desc[OpDescField.FIN] and prod_desc[OpDescField.ACC_FMT] == AccFmt.CNT, "shared B: a FIN producer"
        assert (
            cons_desc[OpDescField.PRO] == Pro.NORM_RESID
            and cons_desc[OpDescField.K_DIM] == K_NORM
            and cons_desc[OpDescField.SRC] == prod
        ), "shared B: its RMSNorm consumer"
        # 【注】生产者的输出维必须正好是 hidden（40 个 tile × 128），且 tile 数 ≤ 64。
        mtiles, kind = prod_desc[OpDescField.MTILES], cons_desc[OpDescField.KIND]
        assert (
            mtiles * TILE_ROWS == K_NORM
            and prod_desc[OpDescField.N_OUT] == K_NORM
            and mtiles <= self.SHARED_B_MAX_TILES
        ), "shared B: a finisher per 128 channels"
        # 【注】消费者只能是 FP8 或 NVFP4；xn（下一层 in_proj_ba 的输入）只出现在 FP8 消费者（GDN 层的 in_proj_qkv）上。
        assert kind in (Kind.FP8, Kind.NVFP4) and not (xn and kind != Kind.FP8)

        # B by launch parity: the codes [chunks][CHUNK_B], an NVFP4 operand's scales [K / 256][SFB_CHUNK] after them,
        # each word at its sentinel until written
        # 【注】b：消费者的 B，按 launch 奇偶两份 [2, stride]，全部初始化成哨兵；NVFP4 的 codes 区改用 0x88，scales 区保持 0xFF。
        stride = SHARED_B_STRIDE[kind]
        b = torch.full((2, stride), self.B_SENTINEL, dtype=torch.uint8, device=self.device)
        if kind == Kind.NVFP4:
            # (the codes' sentinel nibble 0x8; the scales' byte 0xFF)
            b[:, : K_NORM // 256 * CHUNK_B] = self.NVFP4_CODE_SENTINEL

        # xn, in_proj_ba's input: the finishers' b / a partial dot products with its rows ba_w [2][mtiles][96][NT] fp32,
        # else bf16(x_n) [2][NT][K]
        # 【注】xn：给下一层 in_proj_ba 用。若给了 ba_w，finisher 直接算本 tile 对 b / a 共 96 行的部分点积 [2][mtiles][96][NT] fp32；
        # 【注】否则存 bf16(x_n) [2][NT][K]。初值 -1（全 1 位型）作哨兵。
        baw = ba_w if xn and ba_w is not None else None
        if baw is not None:
            assert baw.dtype == torch.bfloat16 and baw.is_contiguous() and baw.shape == (2 * GDN_V_HEADS, K_NORM)
            xnb = torch.full((2, mtiles, 2 * GDN_V_HEADS, NT), -1, dtype=torch.int32, device=self.device)
        else:
            xnb = torch.full((2, NT, K_NORM), -1, dtype=torch.int16, device=self.device) if xn else None

        # 【注】ssq：每 tile 每 token 的平方和 [2][mtiles][NT]（哨兵 ~0），消费者 epilogue 汇总得到真正的 rstd。
        ssq = torch.full((2, mtiles, NT), -1, dtype=torch.int32, device=self.device)
        # (r_out: bf16(x); x_out: fp32 x; the LM head: none)
        # 【注】x_bf16：消费者只需要 bf16 残差（设了 r_out、没设 x_out）时，xs 存 bf16，否则存 fp32。
        x_bf16 = bool(cons_desc[OpDescField.R_OUT]) and not cons_desc[OpDescField.X_OUT]
        cst = torch.full((2, NT), -1, dtype=torch.int32, device=self.device)  # c_t published (sentinel ~0u)
        # xs: this finisher's x copies for the next finisher's residual; rin: the previous finisher's (None: res_in)
        # 【注】xs：本次 finisher 写出的 x，供下一个边界的 finisher 当残差读（rin）；LM head 之后没有下一个边界，或调用方传 xs = False 时不分配。
        xsb = None
        if (
            xs
            and (cons_desc[OpDescField.X_OUT] or cons_desc[OpDescField.R_OUT])
            and cons_desc[OpDescField.EPI] != Epi.LOGITS
        ):
            xsb = torch.full((2, NT, K_NORM), -1, dtype=torch.int16 if x_bf16 else torch.int32, device=self.device)

        # aux (an aux layer, the consumers reading B): the draft's bf16 residual rows [NT][K], written by the finishers
        # with their x copies and released to draft_rows_ctr (one arrival per tile: mtiles per launch)
        # 【注】aux 层：draft 模型要读这一层之前的残差。finisher 顺带把 bf16 残差写到 aux，每个 tile 给 draft_rows_ctr + 1；
        # 【注】所有 aux 层共用这一个计数器，每层把 mtiles 累加进它的每 launch 到达数。
        aux_ctr = 0
        if aux is not None:
            assert xsb is not None and x_bf16 and aux.dtype == torch.bfloat16 and aux.numel() >= NT * K_NORM
            if self.draft_rows_ctr is None:
                self.draft_rows_ctr = self.new_counter(0)
            aux_ctr = self.draft_rows_ctr
            self.ctr_count[aux_ctr] += mtiles  # (one finisher per tile)
            # 【注】draft_row_stages[prod] = 生产者的 spm（K 字节 / 128），mark_shared_b 据此找 finisher 指令打 AUX_DRAFT_ROWS。
            self.draft_row_stages[prod] = (
                prod_desc[OpDescField.K_DIM] // (2 if prod_desc[OpDescField.KIND] == Kind.NVFP4 else 1) // STAGE_BYTES
            )

        # (outs 0: the finishers store no bf16 outputs, the consumers reading B; erstd 1: the consumer's epilogue
        # applies the rstd, the finishers quantizing with no exchange wait)
        # 【注】打包 SharedBExt：ssq, xs, rin, res_in, nw, aux, b, xn | gs, eps | kind, res_bf16, x_bf16, aux_ctr, b_stride, mtiles, outs = 0, erstd = 1 |
        # 【注】ssq_prev, cs, baw。res_in / nw / gs / eps / res_bf16 是从消费者的 OpDesc 抄来的——norm 参数原属消费者的 prologue，现在交给生产者的 finisher。
        # 【注】打包好的 128 字节拷到 device 上，地址写进生产者的 OpDesc.shared_b_ext。
        ext = torch.frombuffer(bytearray(SHARED_B_EXT.pack(
            ssq.data_ptr(), xsb.data_ptr() if xsb is not None else 0, rin.data_ptr() if rin is not None else 0,
            cons_desc[OpDescField.RES_IN], cons_desc[OpDescField.NW], aux.data_ptr() if aux is not None else 0,
            b.data_ptr(), xnb.data_ptr() if xnb is not None else 0,
            cons_desc[OpDescField.GS], cons_desc[OpDescField.EPS], kind, cons_desc[OpDescField.RES_BF16], int(x_bf16),
            aux_ctr, stride, mtiles,
            0, 1,
            ssq_prev.data_ptr() if ssq_prev is not None else 0, cst.data_ptr(),
            baw.data_ptr() if baw is not None else 0,
        )), dtype=torch.uint8).to(self.device)  # fmt: skip
        # 【注】rin（上一个 finisher 的 xs）的 dtype 必须与消费者声明的残差精度一致（bf16 → int16 视图，fp32 → int32 视图）。
        assert rin is None or rin.dtype == (torch.int16 if cons_desc[OpDescField.RES_BF16] else torch.int32), (
            "shared B: the residual's dtype"
        )
        # 【注】保活；记下本次的 ssq，下一次 link 时作为 ssq_prev（c_t 的来源）。
        self.keep += [tensor for tensor in (b, xnb, ssq, xsb, ext, cst, baw) if tensor is not None]
        self.shared_b_last_ssq = ssq

        # (shared_xn's bit 0 tells the consumer's pro_ba_pub that xn holds the finishers' b / a partials)
        # 【注】回填生产者 OpDesc：shared_b_cons = 1 + 消费者 desc、B 的奇偶步长、B 地址、xn 地址（bit 0 = 1 表示里面是 b / a 部分点积，
        # 【注】借用对齐地址空出的最低位）、SharedBExt 地址。
        (
            prod_desc[OpDescField.SHARED_B_CONS],
            prod_desc[OpDescField.SHARED_B_PARITY_STRIDE],
            prod_desc[OpDescField.SHARED_B],
            prod_desc[OpDescField.SHARED_XN],
            prod_desc[OpDescField.SHARED_B_EXT_ADDR],
        ) = (
            cons + 1,
            stride,
            b.data_ptr(),
            (xnb.data_ptr() | int(baw is not None)) if xnb is not None else 0,
            ext.data_ptr(),
        )
        self.descs[prod] = DESC.pack(*prod_desc)
        # 【注】登记 消费者 → 生产者，供 shared_b_consumer 与 mark_shared_b 使用。
        self.shared_b_producer[cons] = prod

        return xsb

    # 【注】把消费者改成"从生产者 finisher 拿 B"：prologue 改为 PRO_ACT（直接拷贝已发布的 B，逐 16 字节校验哨兵），
    # 【注】in0 = 生产者的 B 地址，act_stride = 奇偶步长，shared_b_ext 指向同一个 SharedBExt（epilogue 要用其中的 ssq 求 rstd 修正）。
    def shared_b_consumer(self, cons: int) -> None:
        """RMSNorm consumer cons takes its B operand from its producer's finishers (link_shared_b first): PRO_ACT on the
        published copies, each 16-byte word validated (megakernel.cu stage_pub)."""
        # the norm's fields stay (nw marks a shared-B consumer); its dependency stays the producer's count (a gate: no
        # polling of the copies through the producer's tail); in_proj_qkv's b / a from the producer's xn (pro_ba_pub)
        prod = self.shared_b_producer[cons]
        prod_desc, cons_desc = DESC.unpack(self.descs[prod]), DESC.unpack(self.descs[cons])
        # 【注】一致性检查：生产者确实链接到了这个消费者，且奇偶步长与消费者的格式相符。
        assert (
            cons_desc[OpDescField.PRO] == Pro.NORM_RESID
            and cons_desc[OpDescField.K_DIM] == K_NORM
            and cons_desc[OpDescField.SRC] == prod
            and prod_desc[OpDescField.SHARED_B_CONS] == cons + 1
        )
        assert prod_desc[OpDescField.SHARED_B_PARITY_STRIDE] == SHARED_B_STRIDE[Kind(cons_desc[OpDescField.KIND])], (
            "shared B: the format's parity stride"
        )

        # 【注】nw 保持不变：PRO_ACT + nw 非 0 正是 kernel / op_kind / mark_park 识别"shared-B 消费者"的方式。
        self.set_field(cons, OpDescField.PRO, Pro.ACT)
        self.set_field(cons, OpDescField.IN0, prod_desc[OpDescField.SHARED_B])
        self.set_field(cons, OpDescField.ACT_STRIDE, prod_desc[OpDescField.SHARED_B_PARITY_STRIDE])
        # (its shared_b_ext: the producer's SharedBExt, its ssq slots for the epilogue)
        self.set_field(cons, OpDescField.SHARED_B_EXT_ADDR, prod_desc[OpDescField.SHARED_B_EXT_ADDR])

    # 【注】GDN 层的 in_proj_z 与 in_proj_qkv 共用一个 B（PRO_COPY_B），它的 epilogue 也要乘同样的 rstd 修正，所以指向同一个 SharedBExt。
    def shared_b_twin(self, twin: int, cons: int) -> None:
        """Give in_proj_qkv's twin on the same B (in_proj_z) the shared_b_ext of consumer cons, its producer's
        SharedBExt."""
        # the twin's epilogue applies the same rstd_t / c_t
        self.set_field(
            twin, OpDescField.SHARED_B_EXT_ADDR, DESC.unpack(self.descs[cons])[OpDescField.SHARED_B_EXT_ADDR]
        )

    # 【注】draft 模型（投机解码的提案方）的指令由 draft/schedule.py 另行生成，这里只登记；finalize 时接在每个 SM 本步指令之后。
    # 【注】wait_ctrs：draft 要等的本步计数器（mark_dead 不能把它们改成 relaxed）。
    def attach_draft(self, lists: list[list[bytes]], wait_ctrs: set[int]) -> None:
        """The draft's proposal after the step's instructions on every SM: its per-SM instruction lists (its op codes
        from the kernel's DK_OP_BASE; its descriptors and counters its own), and the step's counters it waits for."""
        assert len(lists) == self.nsm and self.draft_instrs is None
        self.draft_instrs, self.draft_wait_ctrs = lists, set(wait_ctrs)

    # 【注】所有 op 加完后调用：先跑 12 个 mark_*，给 Instr.aux / done 打标记（它们需要看到完整的每 SM 序列，比如"前一条 / 后一条是谁"），
    # 【注】再把 draft 指令接在后面，打包成 device 张量。
    def finalize(self) -> dict:
        """The schedule's device tensors: its instructions marked, then the draft's lists after them."""
        self.mark_warm()
        self.mark_park()
        self.mark_perm()
        self.mark_gate()
        self.mark_epi_relaxed()
        self.mark_dead()
        self.mark_split()
        self.mark_dep_early()
        self.mark_znext()
        self.mark_twin()
        self.mark_fastact()
        self.mark_shared_b()

        # the draft's lists join after the marks, which read this kernel's instruction layout
        # 【注】拼接：所有 SM 的指令首尾相接成一个数组；offsets[sm]..offsets[sm + 1] 是 SM sm 的范围（含 draft 部分）；
        # 【注】draft_off[sm] 是该 SM 第一条 draft 指令的下标（kernel 的 sm_draft：本步指令到此为止）。
        instrs, offsets, draft_off = [], [0], []
        for sm, sm_list in enumerate(self.sm_instrs):
            instrs.extend(sm_list)
            draft_off.append(len(instrs))
            if self.draft_instrs is not None:
                instrs.extend(self.draft_instrs[sm])
            offsets.append(len(instrs))

        # 【注】返回值对应 megakernel.cu 的 MKArgs：instrs / sm_off / descs / counters / ctr_count / epoch / sm_draft。
        # 【注】counters 初值全 0、之后永不清零；epoch[0] 是 launch 序号，epoch[1] 是读过它的 CTA 数（kernel 末尾等全部 CTA 读过后把 epoch 加 1）。
        return {
            "sm_draft": torch.tensor(draft_off, dtype=torch.int32).to(self.device),  # each SM's first draft instruction
            "instrs": torch.frombuffer(bytearray(b"".join(instrs)), dtype=torch.uint8).to(self.device),
            "sm_off": torch.tensor(offsets, dtype=torch.int32).to(self.device),
            "descs": torch.frombuffer(bytearray(b"".join(self.descs)), dtype=torch.uint8).to(self.device),
            "counters": torch.zeros(max(1, len(self.ctr_count)), dtype=torch.int32, device=self.device),
            "ctr_count": torch.tensor(self.ctr_count or [0], dtype=torch.int32).to(self.device),
            "epoch": torch.zeros(2, dtype=torch.int32, device=self.device),
            "keep": self.keep,  # the buffers the descriptors point to live as long as the schedule
        }

    # 【注】host 端对 kernel 能力的静态检查（smem 布局容量、各 prologue 的前提），失败就断言，免得 kernel 里越界或读到错误格式。
    def check_prologue(
        self, pro: Pro, K: int, kind: Kind, src: int, ranges: list[tuple[int, int]], spm: int, res_bf16: bool
    ) -> None:
        """Assert that the kernel implements this prologue for this op and its producing op."""
        # 【注】一条指令需要的 B chunk 数 = min(区间长度, spm)：区间跨 tile 时同一 K chunk 会重复，B 里只存一份（按 chunk_slot 环形放）。
        # 【注】要 ≤ 35（B buffer），NVFP4 还要 ≤ 20（scale 区）。
        max_chunks = max(min(r1 - r0, spm) for r0, r1 in ranges)
        assert max_chunks <= B_CHUNKS and (kind != Kind.NVFP4 or max_chunks <= SFB_CHUNKS), (
            "B: an instruction's K chunks"
        )

        if pro in (Pro.NORM_IN, Pro.NORM_RESID):
            assert K == K_NORM, "the RMSNorm prologues are written for the hidden size"
        # 【注】NORM_RESID：生产者必须是验证式 ACC_CNT；FP8 投影的残差必须是 fp32（res_bf16 只给 NVFP4）；一个 token 行的残差要放进 40 KB staging。
        if pro == Pro.NORM_RESID:
            assert self.acc[src]["val"], "an RMSNorm prologue reads a validated ACC_CNT op's output"
            assert kind == Kind.NVFP4 or not res_bf16, "an FP8 projection's residual is the fp32 stream"
            assert K * (2 if res_bf16 else 4) <= STG_BYTES, "a token row's residual in the staging buffer"

            # 【注】pro_norm_rows 把残差切片暂存（stash）在 B buffer 之后：一个 CTA 对（AUX_SPLIT 时两个 SM）最多负责的 16 字节 quad 数 × NT 行 × 16 字节。
            # 【注】quads = K / 4：fp32 残差一行 K * 4 字节 = K / 4 个 16 字节 quad，各指令按 SM 号均分；pair_quads 是任意相邻两份之和的最大值。
            # pro_norm_rows' stash of the residual slices (a CTA pair's: 2 tiles' 16-byte quads, every row) past the B
            # operand
            quads, n_inst = K // 4, len(ranges)
            pair_quads = max(quads * (sm + 2) // n_inst - quads * sm // n_inst for sm in range(n_inst))
            # 【注】stash 起点：NVFP4 在 scale 区末尾（含最后一次 scale 拷贝的越界读范围）之后；FP8 在本 op 最多 chunk 之后。
            stash_off = (
                SFB_CHUNKS * (CHUNK_B + SFB_CHUNK) + self.SFB_COPY_BYTES - SFB_CHUNK // 2
                if kind == Kind.NVFP4
                else max_chunks * CHUNK_B
            )
            # (the CTA pair's per-row copy table past the stash: 8 bytes a prologue thread)
            table_bytes = self.PRO_THREADS * 8 if kind == Kind.NVFP4 else 0
            # 【注】stash + NVFP4 的每行拷贝表必须塞进一个 B 槽（35 × 1024 字节）。
            assert stash_off + pair_quads * NT * 16 + table_bytes <= B_CHUNKS * CHUNK_B, (
                "the residual slices' stash past the B operand"
            )
        elif pro == Pro.NORM_IN:
            assert kind in (Kind.FP8, Kind.BF16), "the embedding's norm feeds the first layer's projections"
        elif pro == Pro.ACT:
            assert kind in (Kind.NVFP4, Kind.FP8), "PRO_ACT: an EPI_SILU op's NVFP4 or the combine's FP8 operand"
        # 【注】COPY_B：每个非空指令的前一条必须是本 SM 上活跃的 GEMV、K 与 kind 相同且为 FP8，并且是 RMSNorm prologue（或 shared-B 消费者）——
        # 【注】只有这种 prologue 才会顺带编码本 op 的 B。
        elif pro == Pro.COPY_B:  # the previous GEMV instruction on every SM: active, same K and kind (the same input)
            for sm, (r0, r1) in enumerate(ranges):
                if r0 == r1:
                    continue
                prev_instr = INSTR.unpack(self.sm_instrs[sm][-1])
                assert prev_instr[InstrField.OP] == Op.GEMV and prev_instr[InstrField.R0] < prev_instr[InstrField.R1], (
                    "PRO_COPY_B: an active GEMV instruction right before"
                )
                prev_desc = DESC.unpack(self.descs[prev_instr[InstrField.DESC_INDEX]])
                assert (
                    prev_desc[OpDescField.K_DIM] == K
                    and prev_desc[OpDescField.KIND] == kind == Kind.FP8
                    and (
                        prev_desc[OpDescField.PRO] == Pro.NORM_RESID
                        or (prev_desc[OpDescField.PRO] == Pro.ACT and prev_desc[OpDescField.NW])
                    )
                ), "PRO_COPY_B: the twin of an FP8 RMSNorm prologue (shared B: of its consumer's staging)"

    # 【注】为 FIN op 生成：tag、共享工作区地址、每 tile 各 part 在 tile 内的起始 stage 表。
    def fin_tables(self, ranges: list[tuple[int, int]], spm: int, mtiles: int) -> tuple[int, int, int]:
        """A FIN op's tag (1 + its index among the step's FIN ops), the FIN ops' shared workspace of tagged words and
        its parts' first stages per M tile (a tile's first part finishes it: megakernel.cu epilogue_gemv)."""
        # the workspace: [mtiles][FIN_MAXP][FIN_W][128] 16-byte words, all ones (a tag never issued), the residual's
        # tiles at least; the first stages: [mtiles][FIN_MAXP] u8, 0xFF past the tile's parts
        self.fin_n += 1
        assert self.fin_n < self.FIN_TAG_LIMIT, "FIN: 255 ops at most (the words' 9-bit tag: launch parity, op)"
        # 【注】工作区 [tiles][FIN_MAXP = 8][FIN_W = 3][128 行][4 个 int32]，即每 16 字节一个字；初值全 1（-1，一个永远不会发出的 tag）。
        # 【注】只在出现更大的 op 时重新分配（所有 FIN op 共用），且至少按 hidden 的 40 个 tile 分配。
        if self.fin_ws is None or self.fin_ws.shape[0] < mtiles:
            self.fin_ws = torch.full(
                (max(mtiles, K_NORM // TILE_ROWS), self.FIN_MAXP, self.FIN_W, TILE_ROWS, 4),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self.keep.append(self.fin_ws)

        # 【注】对每条非空区间，枚举它覆盖的 tile，记下它在该 tile 内的起始偏移：第一个 tile 是 r0 - mt * spm，之后跨入的 tile 都是 0。
        starts = [[] for _ in range(mtiles)]
        for r0, r1 in ranges:
            for mt in range(r0 // spm, (r1 - 1) // spm + 1) if r1 > r0 else ():
                starts[mt].append(max(r0, mt * spm) - mt * spm)

        # 【注】排序后：第一个起点必须是 0（首 part 存在），且 part 数 ≤ 5；空槽填 0xFF。kernel 里后续 part 用自己的偏移查表得到"我是第几个 part"，
        # 【注】从而确定写入工作区的位置。
        start_table = torch.full((mtiles, self.FIN_MAXP), self.FIN_NO_PART, dtype=torch.uint8)
        for mt, tile_starts in enumerate(starts):
            tile_starts = sorted(tile_starts)
            assert tile_starts and tile_starts[0] == 0 and len(tile_starts) <= self.FIN_MAX_TILE_PARTS, (
                "FIN: a tile's parts (megakernel.cu: <= 4 later parts)"
            )
            start_table[mt, : len(tile_starts)] = torch.tensor(tile_starts, dtype=torch.uint8)
        start_table = start_table.to(self.device)
        self.keep.append(start_table)

        return self.fin_n, self.fin_ws.data_ptr(), start_table.data_ptr()

    # 【注】为权重建 TMA 描述符（kernel mk_make_tmap → cuTensorMapEncodeTiled）：二维 uint8 [rows, 每行字节]，box = 128 字节 × box_rows 行，128B swizzle，
    # 【注】正好是一个 stage（或 paired 的半个 stage）。128 字节的描述符本身放到 device 上，返回其地址（OpDesc.tmap）。
    def tmap(self, w: torch.Tensor, box_rows: int) -> int:
        """An SW128 TMA descriptor (box 128 B x box_rows) over a row-major weight matrix; returns its device address."""
        # 【注】make_tmap(w, 行数, 每行字节数, box 行数)：w.shape[1] * element_size 就是每行字节数（w 是 uint8 视图时就等于 shape[1]）。
        tma_desc = torch.ops.pear_deploy_blackwell_nvfp4.make_tmap(
            w, w.shape[0], w.shape[1] * w.element_size(), box_rows
        )
        tma_desc = tma_desc.to(self.device)
        self.keep.append(tma_desc)
        return tma_desc.data_ptr()

    # 【注】—— 以下 mark_* 都在 finalize 中按固定顺序调用，只改 Instr.aux / Instr.done，不增删指令 ——
    # 【注】mark_warm：SM 上前一条也是 GEMV、但依赖不同时，说明 prologue warps 要转去等一个新 op，而前一个 op 的权重还在流；
    # 【注】此时让 prologue 先在旧数据上空跑一遍（AUX_WARM），把代码拉进指令缓存（权重流会把它挤出去，连 L2 也是）。
    def mark_warm(self) -> None:
        """AUX_WARM, a dry run of the prologue code before the dependency wait, on the GEMV instructions whose prologue
        warps are a whole op ahead (the SM's previous GEMV instruction of another dependency, the op that SM is still
        streaming)."""
        # the dry run warms the instruction cache
        for sm_list in self.sm_instrs:
            for k in range(1, len(sm_list)):
                # 【注】j 是"前一条"的下标，跳过插入的 OP_GDNT_PRE（回放指令不算一个权重流）。
                fields, j = list(INSTR.unpack(sm_list[k])), k - 1
                # (the replay instructions: not a stream)
                while j > 0 and INSTR.unpack(sm_list[j])[InstrField.OP] == Op.GDNT_PRE:
                    j -= 1

                # 【注】条件：本条与前一条都是 GEMV、依赖不同、本条确有依赖、本条区间非空。
                prev_fields = INSTR.unpack(sm_list[j])
                if (
                    fields[InstrField.OP] == Op.GEMV
                    and prev_fields[InstrField.OP] == Op.GEMV
                    and fields[InstrField.DEP] != prev_fields[InstrField.DEP]
                    and fields[InstrField.DEP] != NO_CTR
                    and fields[InstrField.R0] < fields[InstrField.R1]
                ):
                    fields[InstrField.AUX] |= AUX_WARM
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_park：给每条非空 GEMV 指令设 park 槽数（bits 8..15）；FP8 的"输出投影"再设 pacing 上限（bits 16..19）。
    def mark_park(self) -> None:
        """The TMEM park slots of the GEMV instructions and the FP8 output projections' pacing limits."""
        # any instruction may park: the kernel's TMEM columns past the accumulators are written only by the MMA
        # issuer's copies, in order with its MMAs
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                # 【注】只处理非空的 GEMV 指令（空区间没有 stage 可 park）。
                if fields[InstrField.OP] != Op.GEMV or fields[InstrField.R0] >= fields[InstrField.R1]:
                    continue

                desc = DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]])
                # 【注】NVFP4：min(PARK_NV, MAX_PARK_NV, 本指令 stage 数)。
                if desc[OpDescField.KIND] == Kind.NVFP4:
                    n = min(self.PARK_NV, MAX_PARK_NV, fields[InstrField.R1] - fields[InstrField.R0])
                # 【注】FP8 分两类：输入投影（RMSNorm prologue 或 shared-B 消费者）与其他（o_proj、in_z、out_proj）。
                # 【注】后者设 pacing：out_proj（gn_out）用 PACE_GN，其余用 PACE_ATT；park 槽数同样与上限、stage 数取 min。
                elif desc[OpDescField.KIND] == Kind.FP8:
                    # (shared B: a consumer of its producer's published B is an input projection)
                    is_input = desc[OpDescField.PRO] in (Pro.NORM_RESID, Pro.NORM_IN) or (
                        desc[OpDescField.PRO] == Pro.ACT and desc[OpDescField.NW]
                    )
                    if not is_input:
                        pace = self.PACE_GN if fields[InstrField.DESC_INDEX] in self.gn_out else self.PACE_ATT
                        fields[InstrField.AUX] |= pace << AUX_PACE_SHIFT
                    n = min(
                        self.PARK_IN if is_input else self.PARK_OUT,
                        MAX_PARK,
                        fields[InstrField.R1] - fields[InstrField.R0],
                    )
                # 【注】BF16（in_proj_ba）不 park。
                else:
                    continue
                # 【注】park 槽数写进 aux 的 bits 8..15。
                fields[InstrField.AUX] |= n << AUX_PARK_SHIFT
                sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_perm：只对 PERM 集合里的 op，且 0 < park 槽数 < 本指令 stage 数 时才重排（stage 能全部 park 时重排没有意义）。
    def mark_perm(self) -> None:
        """AUX_PERM on the GEMV instructions of the PERM ops with more stages than park slots."""
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                if (
                    fields[InstrField.OP] != Op.GEMV
                    or fields[InstrField.R0] >= fields[InstrField.R1]
                    or self.op_kind(fields[InstrField.DESC_INDEX]) not in self.PERM
                ):
                    continue

                # 【注】park 槽数从 aux 的 bits 8..15 读回（mark_park 已先运行）。
                if (
                    0
                    < (fields[InstrField.AUX] >> AUX_PARK_SHIFT) & self.AUX_PARK_MASK
                    < fields[InstrField.R1] - fields[InstrField.R0]
                ):
                    fields[InstrField.AUX] |= AUX_PERM
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_gate：NOGATE 集合里的 op（down）不等上一 GEMV 的 epilogue 计数就开始拉权重。
    def mark_gate(self) -> None:
        """AUX_NOGATE on the GEMV instructions of the NOGATE ops."""
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                # 【注】GEMV 且角色名在 NOGATE 里（op_kind 由描述符推断）。
                if fields[InstrField.OP] == Op.GEMV and self.op_kind(fields[InstrField.DESC_INDEX]) in self.NOGATE:
                    fields[InstrField.AUX] |= AUX_NOGATE
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_epi_relaxed：只写"被轮询的带标签字"的 GEMV（has_ll_parts 的 in_proj_qkv），epilogue 计数改为 relaxed。
    def mark_epi_relaxed(self) -> None:
        """AUX_EPI_RELAXED on the instructions of the GEMVs whose epilogue writes only tagged words that their consumer
        polls (in_proj_qkv's sums per part, has_ll_parts)."""
        # the GDN core acquires the op's counter only for the residual slices its prologues wrote, released by their
        # counts
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                if fields[InstrField.OP] == Op.GEMV and fields[InstrField.DESC_INDEX] in self.polled_epi_descs:
                    fields[InstrField.AUX] |= AUX_EPI_RELAXED
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_dead：先收集所有"被等待"的计数器：任意 Instr.dep、draft 等待的、以及 OP_ATTN 通过 aux 等待的清零计数器；
    # 【注】其余计数器上的 done 全部加 DONE_RELAXED——release fence 要等本 SM 所有在途加载，没人等就白付这个代价。
    def mark_dead(self) -> None:
        """DONE_RELAXED on the instructions whose completion counter no instruction waits on."""
        # a relaxed count nobody acquires is as good as a release, whose fence waits for the SM's loads in flight (the
        # GDN cores of layers 1.., in_z, layer 0's in_qkvz and the LM head)
        # 【注】所有指令的 dep 集合，再并上 draft 等待的计数器。
        wait_ctrs = {
            INSTR.unpack(instr)[InstrField.DEP] for sm_list in self.sm_instrs for instr in sm_list
        } | self.draft_wait_ctrs

        # (the counters waited on through aux: OP_ATTN's zeroing counter + 1)
        for sm_list in self.sm_instrs:
            for instr in sm_list:
                fields = INSTR.unpack(instr)
                # 【注】OP_ATTN 的 aux 非 0 时存的是"清零计数器 + 1"。
                if fields[InstrField.OP] == Op.ATTN and fields[InstrField.AUX]:
                    wait_ctrs.add(fields[InstrField.AUX] - 1)

        # 【注】已经是 relaxed 或 NO_CTR 的跳过；只改无人等待的。
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                if (
                    fields[InstrField.DONE] != NO_CTR
                    and not fields[InstrField.DONE] & DONE_RELAXED
                    and fields[InstrField.DONE] not in wait_ctrs
                ):
                    fields[InstrField.DONE] |= DONE_RELAXED
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_split：CTA 对（SM 2c 与 2c + 1，kernel 中同一个 cluster）合作构造 RMSNorm 的 B。
    # 【注】因为每个 op 在每个 SM 恰好一条 GEMV 指令，两个 SM 的第 k 条 GEMV 必然属于同一个 op，天然一一对应。
    # 【注】注意：在当前 step.py 的构图里，所有 NORM_RESID 消费者都已被 shared_b_consumer 改成 PRO_ACT，所以这里可能不会命中（推测为保留的通用路径）。
    def mark_split(self) -> None:
        """AUX_SPLIT on the instructions of the residual RMSNorm prologues without in_proj_ba's dot products or a twin
        (gate_up, the attention's qkv, the LM head) whose CTA pair 2c, 2c + 1 (a cluster) builds their B together."""
        # each CTA builds half of the token rows into both B buffers, when both instructions are active (NVFP4: with
        # every K chunk, the rows copied from one B into the other); a pair's GEMV instructions match one to one (one
        # per op and CTA), so both take the same B buffer slot
        assert self.nsm % 2 == 0, "CTA pairs"

        # 【注】两两遍历 CTA 对，各自取出 GEMV 指令的下标列表，按顺序配对。
        for sm in range(0, self.nsm, 2):
            list_a, list_b = self.sm_instrs[sm], self.sm_instrs[sm + 1]
            gemvs_a = [k for k, instr in enumerate(list_a) if INSTR.unpack(instr)[InstrField.OP] == Op.GEMV]
            gemvs_b = [k for k, instr in enumerate(list_b) if INSTR.unpack(instr)[InstrField.OP] == Op.GEMV]
            assert len(gemvs_a) == len(gemvs_b), "a CTA pair's GEMV instructions"
            for index_a, index_b in zip(gemvs_a, gemvs_b, strict=True):
                fields_a, fields_b = list(INSTR.unpack(list_a[index_a])), list(INSTR.unpack(list_b[index_b]))
                # 【注】配对的两条必须属于同一个 op，且 tile 分别等于 sm 与 sm + 1（stream-K 第 sm 段在 SM sm 上）。
                assert (
                    fields_a[InstrField.DESC_INDEX] == fields_b[InstrField.DESC_INDEX]
                    and fields_a[InstrField.TILE] == sm
                    and fields_b[InstrField.TILE] == sm + 1
                ), "a CTA pair's GEMV instructions"
                # 【注】条件：NORM_RESID、没有 xn（in_proj_qkv 要在 prologue 里算 b / a 点积）、没有 twin、两边都非空。
                desc = DESC.unpack(self.descs[fields_a[InstrField.DESC_INDEX]])
                if (
                    desc[OpDescField.PRO] != Pro.NORM_RESID
                    or desc[DESC_XN]
                    or desc[DESC_TWIN]
                    or fields_a[InstrField.R0] >= fields_a[InstrField.R1]
                    or fields_b[InstrField.R0] >= fields_b[InstrField.R1]
                ):
                    continue

                # 【注】NVFP4 还要求两边都覆盖整行 K（≥ spm 个 stage）：一个 CTA 构造的 chunk 要拷给另一边，所以两边需要全部 chunk。
                spm = desc[OpDescField.K_DIM] // 2 // STAGE_BYTES if desc[OpDescField.KIND] == Kind.NVFP4 else 0
                # NVFP4: every chunk in both B operands (the copy)
                if (
                    spm
                    and min(
                        fields_a[InstrField.R1] - fields_a[InstrField.R0],
                        fields_b[InstrField.R1] - fields_b[InstrField.R0],
                    )
                    < spm
                ):
                    continue

                # 【注】AUX_SPLIT 的指令必须有依赖（两边在等同一个生产者时一起构造 B）。
                assert fields_a[InstrField.DEP] != NO_CTR and fields_b[InstrField.DEP] != NO_CTR, (
                    "AUX_SPLIT: the dependency wait"
                )
                # 【注】两边都打 AUX_SPLIT，并把对方的区间写进自己的 pr0 / pr1。
                fields_a[InstrField.AUX] |= AUX_SPLIT
                fields_b[InstrField.AUX] |= AUX_SPLIT
                (
                    fields_a[InstrField.PR0],
                    fields_a[InstrField.PR1],
                    fields_b[InstrField.PR0],
                    fields_b[InstrField.PR1],
                ) = (
                    fields_b[InstrField.R0],
                    fields_b[InstrField.R1],
                    fields_a[InstrField.R0],
                    fields_a[InstrField.R1],
                )
                list_a[index_a], list_b[index_b] = INSTR.pack(*fields_a), INSTR.pack(*fields_b)

    # 【注】mark_dep_early：依赖是验证式 op 计数器的 NORM_RESID 指令，可提前 DEP_EARLY * T 个计数开始（数据逐字校验，没到的会重轮询）。
    # 【注】与 mark_split 一样，当前构图里可能没有剩下的 NORM_RESID 指令（推测）。
    def mark_dep_early(self) -> None:
        """AUX_DEP_EARLY (DEP_EARLY counts) on the RMSNorm GEMV instructions whose dependency is a validated op's
        count."""
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                # 【注】只看"依赖是验证式 op（ctr_val 为真）"的 GEMV。
                if (
                    fields[InstrField.OP] != Op.GEMV
                    or fields[InstrField.DEP] == NO_CTR
                    or not self.ctr_val.get(fields[InstrField.DEP])
                ):
                    continue
                # 【注】且 prologue 是 NORM_RESID。
                if DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]])[OpDescField.PRO] != Pro.NORM_RESID:
                    continue

                # 【注】提前量写进 aux 的 bits 24..31。
                fields[InstrField.AUX] |= self.DEP_EARLY << AUX_DEP_EARLY_SHIFT
                sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_znext：OP_GDNT 后面紧跟一条活跃的 out_proj 时，两条都打 AUX_ZNEXT：core 的空闲 warp 替 out_proj 清零下一次 launch 的累加器 / 输出副本，
    # 【注】out_proj 自己就跳过这一步，缩短"core 释放 → out_proj 拿到 B"的关键路径。
    def mark_znext(self) -> None:
        """AUX_ZNEXT on each OP_GDNT instruction whose next instruction on the SM is an active out_proj GEMV
        instruction, and on that one (megakernel.cu: the core's warps 2-7 zero its next-parity accumulator slice)."""
        for sm_list in self.sm_instrs:
            # 【注】逐对检查相邻两条：本条是 OP_GDNT，下一条是 gn_out 中的 out_proj 且区间非空。
            for k in range(len(sm_list) - 1):
                fields, next_fields = list(INSTR.unpack(sm_list[k])), list(INSTR.unpack(sm_list[k + 1]))
                if (
                    fields[InstrField.OP] != Op.GDNT
                    or next_fields[InstrField.OP] != Op.GEMV
                    or next_fields[InstrField.DESC_INDEX] not in self.gn_out
                    or next_fields[InstrField.R0] >= next_fields[InstrField.R1]
                ):
                    continue

                fields[InstrField.AUX] |= AUX_ZNEXT
                next_fields[InstrField.AUX] |= AUX_ZNEXT
                sm_list[k], sm_list[k + 1] = INSTR.pack(*fields), INSTR.pack(*next_fields)

    # 【注】mark_twin：前一条是带 twin 的活跃 GEMV（in_proj_qkv），本条是活跃的 PRO_COPY_B（in_proj_z），依赖相同或无依赖，且本条没有 AUX_WARM，
    # 【注】则打 AUX_TWIN：由前一条的 prologue 代为完成本条的 B 和相关计数，本条的 prologue warps 直接跳过。
    def mark_twin(self) -> None:
        """AUX_TWIN on each active PRO_COPY_B GEMV instruction whose previous instruction on the SM is an active GEMV
        instruction with that twin (OpDesc.twin) and the same dependency."""
        for sm_list in self.sm_instrs:
            for k in range(1, len(sm_list)):
                prev_fields, fields = list(INSTR.unpack(sm_list[k - 1])), list(INSTR.unpack(sm_list[k]))
                # 【注】相邻两条都必须是非空的 GEMV。
                if (
                    prev_fields[InstrField.OP] != Op.GEMV
                    or fields[InstrField.OP] != Op.GEMV
                    or prev_fields[InstrField.R0] >= prev_fields[InstrField.R1]
                    or fields[InstrField.R0] >= fields[InstrField.R1]
                ):
                    continue

                prev_desc, desc = (
                    DESC.unpack(self.descs[prev_fields[InstrField.DESC_INDEX]]),
                    DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]]),
                )
                # 【注】跳过条件：前一个 op 没有 twin、本条不是 COPY_B、依赖既非空又与前一条不同、或本条要做 warm-up 空跑。
                if (
                    not prev_desc[DESC_TWIN]
                    or desc[OpDescField.PRO] != Pro.COPY_B
                    or (fields[InstrField.DEP] != NO_CTR and fields[InstrField.DEP] != prev_fields[InstrField.DEP])
                    or (fields[InstrField.AUX] & AUX_WARM)
                ):
                    continue

                fields[InstrField.AUX] |= AUX_TWIN
                sm_list[k] = INSTR.pack(*fields)

    # 【注】mark_fastact：被 mark_znext 标过的 out_proj 指令，走专用的精简 prologue（AUX_FASTACT），并与前面的 GDN core 一起打 AUX_FAPRE
    # 【注】（core 的空闲 warp 预先把 out_proj 的描述符拷进 smem）。断言其前提：PRO_ACT、FP8、无依赖、没有 TWIN / SPLIT / WARM。
    def mark_fastact(self) -> None:
        """AUX_FASTACT and AUX_FAPRE on the active out_proj instructions marked AUX_ZNEXT (after the GDN core on their
        SM: validated FP8, no dependency, twin, split or warm-up; megakernel.cu stage_val), AUX_FAPRE on that core."""
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                # 【注】只处理非空、已带 AUX_ZNEXT、属于 gn_out 的 GEMV（即紧跟 GDN core 的 out_proj）。
                if (
                    fields[InstrField.OP] != Op.GEMV
                    or fields[InstrField.R0] >= fields[InstrField.R1]
                    or not fields[InstrField.AUX] & AUX_ZNEXT
                    or fields[InstrField.DESC_INDEX] not in self.gn_out
                ):
                    continue

                desc = DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]])
                assert (
                    desc[OpDescField.PRO] == Pro.ACT
                    and desc[OpDescField.KIND] == Kind.FP8
                    and fields[InstrField.DEP] == NO_CTR
                    and not fields[InstrField.AUX] & (AUX_TWIN | AUX_SPLIT | AUX_WARM)
                )
                # 【注】本条（out_proj）打 AUX_FASTACT | AUX_FAPRE。
                fields[InstrField.AUX] |= AUX_FASTACT | AUX_FAPRE
                sm_list[k] = INSTR.pack(*fields)

                # 【注】前一条一定是同一 SM 上打了 AUX_ZNEXT 的 OP_GDNT（mark_znext 保证），给它也加 AUX_FAPRE。
                prev_fields = list(INSTR.unpack(sm_list[k - 1]))
                assert prev_fields[InstrField.OP] == Op.GDNT and prev_fields[InstrField.AUX] & AUX_ZNEXT
                prev_fields[InstrField.AUX] |= AUX_FAPRE
                sm_list[k - 1] = INSTR.pack(*prev_fields)

    # 【注】mark_shared_b：三件事。
    # 【注】1) shared-B 生产者的每条指令打 AUX_SHARED_B（epilogue 由此知道要构造消费者的 B）；
    # 【注】2) aux 层生产者中，"最后一段是某 tile 首 part"的指令（即 finisher 指令）打 AUX_DRAFT_ROWS（顺带写 draft 的残差行）；
    # 【注】3) 统计每个生产者的 finisher 指令数，写进其 shared-B 消费者指令 aux 的 bits 24..31。
    # 【注】（当前 kernel 只在 PRO_NORM_RESID 分支读这几位；shared-B 消费者的 prologue 不等计数器、直接校验 B，所以 3) 写入的值可能未被使用——推测。）
    def mark_shared_b(self) -> None:
        """AUX_SHARED_B on the instructions of the ops whose finishers build a consumer's B (link_shared_b),
        AUX_DRAFT_ROWS on an aux layer's finisher instructions, and in each shared-B consumer instruction's
        AUX_DEP_EARLY bits its producer's finisher instructions."""
        # a finisher instruction ends in an M tile's first part and counts after the finisher's tail: the consumer's
        # gate is the producer's count less them, then it polls the B words
        # 【注】producers：所有 shared-B 生产者 desc；aux_stages：aux 层生产者 → spm；finisher_counts：生产者 desc → finisher 指令数。
        producers, aux_stages = set(self.shared_b_producer.values()), self.draft_row_stages
        finisher_counts = collections.Counter()

        # 【注】第一遍：标记生产者指令并数 finisher。
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                if fields[InstrField.OP] == Op.GEMV and fields[InstrField.DESC_INDEX] in producers:
                    fields[InstrField.AUX] |= AUX_SHARED_B
                    spm = aux_stages.get(fields[InstrField.DESC_INDEX])
                    # 【注】(r1 - 1) // spm * spm 是本指令最后一个 tile 的起点；它 ≥ r0 说明最后一段从 tile 偏移 0 开始，即该 tile 的首 part（finisher）。
                    # (its last segment: a tile's first part)
                    if (
                        spm
                        and fields[InstrField.R1] > fields[InstrField.R0]
                        and (fields[InstrField.R1] - 1) // spm * spm >= fields[InstrField.R0]
                    ):
                        fields[InstrField.AUX] |= AUX_DRAFT_ROWS
                    sm_list[k] = INSTR.pack(*fields)
                    desc = DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]])
                    # 【注】重新从描述符算 spm（对所有生产者，不只 aux 层），统计 finisher 指令数。
                    row_bytes = (
                        desc[OpDescField.K_DIM] // 2
                        if desc[OpDescField.KIND] == Kind.NVFP4
                        else desc[OpDescField.K_DIM]
                        if desc[OpDescField.KIND] == Kind.FP8
                        else 2 * desc[OpDescField.K_DIM]
                    )
                    spm = row_bytes // STAGE_BYTES
                    if (
                        fields[InstrField.R0] < fields[InstrField.R1]
                        and (fields[InstrField.R1] - 1) // spm * spm >= fields[InstrField.R0]
                    ):
                        finisher_counts[fields[InstrField.DESC_INDEX]] += 1

        # 【注】第二遍：找 shared-B 消费者（PRO_ACT + nw + act_stride，且 src 是生产者），写入其生产者的 finisher 数。
        for sm_list in self.sm_instrs:
            for k, instr in enumerate(sm_list):
                fields = list(INSTR.unpack(instr))
                # 【注】只看有依赖的 GEMV。
                if fields[InstrField.OP] != Op.GEMV or fields[InstrField.DEP] == NO_CTR:
                    continue

                desc = DESC.unpack(self.descs[fields[InstrField.DESC_INDEX]])
                if (
                    desc[OpDescField.PRO] == Pro.ACT
                    and desc[OpDescField.NW]
                    and desc[OpDescField.ACT_STRIDE]
                    and desc[OpDescField.SRC] in producers
                ):
                    # 【注】断言：dep-early 位此前未被占用，finisher 数在 (0, 256) 内（8 位能装下）。
                    assert (
                        not fields[InstrField.AUX] >> AUX_DEP_EARLY_SHIFT
                        and 0 < finisher_counts[desc[OpDescField.SRC]] < self.AUX_DEP_EARLY_LIMIT
                    )
                    fields[InstrField.AUX] |= finisher_counts[desc[OpDescField.SRC]] << AUX_DEP_EARLY_SHIFT
                    sm_list[k] = INSTR.pack(*fields)

    # 【注】从 OpDesc 反推 GEMV 在层内的角色名（NOGATE / PERM 两个集合按名字匹配）：
    # 【注】NVFP4 → gate_up（paired）/ lm_head（EPI_LOGITS）/ down；BF16 → in_ba；out_proj 由 gn_out 记录；
    # 【注】FP8 其余按 prologue 和 n_out 区分：6144 = 48 × 128 是 in_z 的输出数，14336 是注意力 qkv，其余是 in_qkv；PRO_ACT 无 nw 是 o_proj。
    def op_kind(self, desc: int) -> str:
        """A GEMV op's role in the step, from its descriptor."""
        fields = DESC.unpack(self.descs[desc])
        # 【注】取出判别所需的字段：n_out, kind, pro, paired, epi。
        n_out, kind, pro, is_paired, epi = (
            fields[OpDescField.N_OUT],
            fields[OpDescField.KIND],
            fields[OpDescField.PRO],
            fields[OpDescField.PAIRED],
            fields[OpDescField.EPI],
        )

        if kind == Kind.NVFP4:
            return "gate_up" if is_paired else "lm_head" if epi == Epi.LOGITS else "down"
        if kind == Kind.BF16:
            return "in_ba"
        if desc in self.gn_out:
            return "out_proj"
        # (shared B: an RMSNorm consumer taking its B from the producer: the norm's weights kept)
        if pro == Pro.ACT and fields[OpDescField.NW]:
            return "in_z" if n_out == GDN_V_HEADS * self.GDN_V_DIM else "qkv" if n_out == ATT_QKV_ROWS else "in_qkv"
        return {Pro.ACT: "o_proj", Pro.COPY_B: "in_z"}.get(pro, "qkv" if n_out == ATT_QKV_ROWS else "in_qkv")

    # 【注】读出、改一个字段、重新打包；DESC 是定长结构，所以可以原地替换 descs[desc]。
    def set_field(self, desc: int, field: int, value: int) -> None:
        """Set an OpDesc field (DESC.unpack index) of an op already added."""
        fields = list(DESC.unpack(self.descs[desc]))
        fields[field] = value
        self.descs[desc] = DESC.pack(*fields)

    # 【注】新建计数器：下标 = 列表长度，count 是每次 launch 需要的到达次数（kernel 等 (epoch + 1) * count）。
    def new_counter(self, count: int) -> int:
        """A completion counter that count arrivals complete per launch."""
        self.ctr_count.append(count)
        return len(self.ctr_count) - 1

    # 【注】无权重、无 prologue 的 op（OP_ZERO、OP_EMBED）的 OpDesc：只填 w、in0、res_in、rec、K、n_out、n_inst，alpha = gs = 1，其余全 0。
    @staticmethod
    def plain_desc(*, w: int, in0: int, rec: int, n_inst: int, res_in: int = 0, K: int = 0, n_out: int = 0) -> bytes:
        """An OpDesc of an op without weights or prologue (OP_ZERO, OP_EMBED)."""
        return DESC.pack(
            w, 0, 0, in0, res_in, 0, 0, 0, 0, rec, 0, 0, 0, 0,
            1.0, 1.0, 0.0, 0.0,
            # 【注】uint32 段：K, n_out, kind = pro = src = acc_fmt = 0, n_inst，然后 13 个 0（paired .. fin），最后 7 个 0（fslots .. shared_b_ext）。
            K, n_out, 0, 0, 0, 0, n_inst, *([0] * 13), 0, 0, 0, 0, 0, 0, 0,  # (13: paired .. fin)
        )  # fmt: skip

    # 【注】张量 → data_ptr()；整数地址原样返回；None / 0 → 0（描述符里 0 表示"没有这个缓冲"）。
    @staticmethod
    def ptr(tensor_or_address: torch.Tensor | int | None) -> int:
        """A tensor's device address, or the address given."""
        return (
            tensor_or_address.data_ptr() if isinstance(tensor_or_address, torch.Tensor) else int(tensor_or_address or 0)
        )

    # 【注】gate_up 的 scale 重排。vLLM 的 swizzled 布局里，每 128 行一个 atom：[K / 64][32 lane][4 个 32 行组][4 字节]，即行 r = 组 × 32 + lane。
    # 【注】paired tile t 需要 gate 的 64 行 + up 的同 64 行，对应 atom t // 2 中的行组 2 (t % 2) 与 2 (t % 2) + 1。
    @staticmethod
    def paired_scales(sf: torch.Tensor, n_out: int, K: int) -> torch.Tensor:
        """gate||up's NVFP4 weight scales (vLLM's swizzled layout [2 n_out / 128][K / 64][32][4][4] bytes) in the
        paired M tiles' order: paired tile t (outputs 64 t ..) takes row groups 2 (t % 2), 2 (t % 2) + 1 of gate atom
        t / 2, then the same of the up atom, as one [K / 64][32][4][4] atom row (megakernel.cu sf_atoms; datapath q
        reads row group q)."""
        assert n_out % 128 == 0 and K % 64 == 0
        # 【注】view：[g/u 2][atom][K / 64][lane 32][m 2][q 2][b 4]，其中行组 = 2m + q。
        # [g/u][atom][k][lane][m][q][b]
        atoms = sf.contiguous().view(torch.uint8).view(2, n_out // 128, K // 64, 32, 2, 2, 4)
        # 【注】permute 成 [atom][m][K / 64][lane][g/u][q][b]：atom * 2 + m 正好是 paired tile 号 t；每个 tile 内仍是 [K / 64][32][4][4] 的 atom 行，
        # 【注】其 4 个"行组"依次为 gate q0、gate q1、up q0、up q1，与 tile 内"前 64 行 gate、后 64 行 up"一致（kernel sf_atoms 按 tile 直接索引）。
        return atoms.permute(1, 4, 2, 3, 0, 5, 6).contiguous().view(-1)

    # 【注】最基本的均匀 stream-K：第 i 段 = [stages * i / n, stages * (i + 1) / n)，各段长度相差至多 1。
    @staticmethod
    def split(stages: int, n_ranges: int) -> list[tuple[int, int]]:
        """Stream-K ranges: [stages * i / n_ranges, stages * (i + 1) / n_ranges) for i in [0, n_ranges)."""
        return [(stages * i // n_ranges, stages * (i + 1) // n_ranges) for i in range(n_ranges)]

    # 【注】split_balanced：已知各 SM 的已有负载 load[i]，用"注水"法分配本 op 的 stage：目标水位 level = (总负载 + stages) / n，
    # 【注】每个 SM 的份额 = max(0, level - load[i])；份额归一化到 stages 后按累计值取整成连续区间边界。
    @staticmethod
    def split_balanced(stages: int, load: list[int]) -> list[tuple[int, int]]:
        """Contiguous ranges over the stages, one per SM, sized so that load[i] + the range of SM i is as even as
        possible."""
        n_ranges = len(load)
        # 【注】level：如果所有 SM 的总负载（已有 + 本 op）能完全均摊，每个 SM 的水位。
        level = (sum(load) + stages) / n_ranges
        shares = [max(0.0, level - x) for x in load]
        total = sum(shares)

        # 【注】bounds：累计份额换算成 stage 边界（四舍五入），最后一个边界强制等于 stages，保证覆盖完整。
        bounds = [0]
        cumulative = 0.0
        for share in shares:
            cumulative += share
            bounds.append(min(stages, round(cumulative / total * stages)))
        bounds[-1] = stages

        return [(bounds[i], bounds[i + 1]) for i in range(n_ranges)]

    # 【注】split_seg：带"跨 tile 惩罚"的最小化最大代价切分。一个区间的代价 = load[i] + stage 数 + penalty × (跨过的 tile 边界数)。
    # 【注】做法：对上界 bound 二分；给定 bound 时从左到右贪心，每个 SM 拿代价不超过 bound 的最长区间，能覆盖全部 stage 即可行。
    @staticmethod
    def split_seg(stages: int, spm: int, penalty: float, load: list[int]) -> list[tuple[int, int]]:
        """Contiguous ranges over the stages, one per SM (len(load) of them), keeping load[i] + a range's stages +
        penalty * (the M tiles it crosses - 1) under the smallest bound a greedy left-to-right fill can meet
        (bisection)."""
        n_ranges = len(load)

        # 【注】longest_end：从 r0 出发、代价不超过 cap 的最长区间终点。逐个 tile 尝试：进入第 k 个 tile 要付 k 次惩罚，
        # 【注】所以在该 tile 内能到达的最远位置是 floor(r0 + cap - penalty * k)；到不了 tile 末尾就停。
        def longest_end(r0: int, cap: float) -> int:
            """The end of the longest range from r0 within cap: in its k-th M tile (k boundaries crossed) a range
            ending at range_end costs range_end - r0 + penalty * k."""
            # 【注】best_end：迄今可达的最远终点；k：已跨过的 tile 边界数；base：r0 所在 tile 号。
            best_end, k, base = r0, 0, r0 // spm
            while True:
                # 【注】第 k 个 tile 内可用的区间：[start, end)，k = 0 时从 r0 开始，否则从该 tile 起点开始。
                start, end = (r0 if k == 0 else (base + k) * spm), min(stages, (base + k + 1) * spm)
                if start >= stages:
                    break
                range_end = min(end, math.floor(r0 + cap - penalty * k))
                if range_end <= start:
                    break
                best_end = range_end
                if range_end < end:
                    break
                k += 1
            return best_end

        # 【注】fill：给定上界的贪心切分；不能覆盖全部 stage 时返回 None（不可行）。后面的 SM 可能拿到空区间。
        def fill(bound: float) -> list[tuple[int, int]] | None:
            ranges, r0 = [], 0
            # 【注】每个 SM 从上一个的终点接着切；已覆盖完的 SM 拿空区间 (stages, stages)。
            for sm in range(n_ranges):
                r1 = longest_end(r0, bound - load[sm]) if r0 < stages else stages
                ranges.append((r0, r1))
                r0 = r1
            return ranges if r0 >= stages else None

        # 【注】二分：下界 0（不可行），上界 max(load) + stages（单个 SM 包揽一切，一定可行）。
        lower_bound, upper_bound = 0.0, float(max(load) + stages)
        for _ in range(Schedule.BISECT_ROUNDS):
            midpoint = (lower_bound + upper_bound) / 2
            if fill(midpoint) is None:
                lower_bound = midpoint
            else:
                upper_bound = midpoint

        # 【注】用收敛后的可行上界做最终切分。
        ranges = fill(upper_bound)
        assert ranges is not None and len(ranges) == n_ranges and ranges[-1][1] == stages

        return ranges

    # 【注】split_last：gate_up（EPI_SILU）的切分。代价 = load + stage 数 + （跨 tile 时）max(0, E - 最后一段的 stage 数)。
    # 【注】三步：1) 二分 + 贪心求最小可行上界 bound；2) 从右往左算 earliest_starts（每个 SM 最早可以从哪开始，后面的 SM 仍能在 bound 内覆盖剩余）；
    # 【注】3) 从左往右，每个 SM 在可行范围内选最接近"剩余平均份额"的终点——避免贪心把活全堆给前面的 SM、后面的 SM 空闲。
    @staticmethod
    def split_last(stages: int, spm: int, epilogue_stages: float, load: list[int]) -> list[tuple[int, int]]:
        """Contiguous ranges over the stages, one per SM (len(load) of them), keeping load[i] + a range's stages +
        max(0, epilogue_stages - its last segment's stages) (ranges over more than one M tile) under the smallest bound
        any split meets (bisection on a greedy fill of the longest ranges), then within the bound each range as close
        to an even share of the stages left as the SMs after it allow."""
        n_ranges = len(load)

        # 【注】cost：last_stages 是最后一个 tile 内的 stage 数；只有跨 tile 的区间才付 epilogue 惩罚。
        def cost(r0: int, r1: int) -> float:
            last_stages = r1 - ((r1 - 1) // spm) * spm
            return r1 - r0 + (max(0.0, epilogue_stages - last_stages) if (r1 - 1) // spm != r0 // spm else 0.0)

        # 【注】longest_end：代价对终点不是单调的（刚跨进新 tile 时惩罚最大，再往后走惩罚反而减小），所以逐 tile 判断：
        # 【注】只要"跨进下一个 tile 后至少走满 E 个 stage"的代价仍在 cap 内，就可以继续往后。
        def longest_end(r0: int, cap: float) -> int:
            """The end of the longest range from r0 within cap: its cost is flat (tile_boundary + epilogue_stages - r0)
            over a later tile's first epilogue_stages stages, then r1 - r0, so each tile's feasible ends run up to r0 +
            cap."""
            # 【注】先只在 r0 所在的 tile 内走：终点不超过 tile 末尾、总 stage 数也不超过 cap。
            tile_boundary = (r0 // spm + 1) * spm
            best_end = min(stages, tile_boundary, r0 + math.floor(cap))
            if best_end <= r0:
                return r0
            # 【注】若恰好走到 tile 末尾、还有下一个 tile、且跨进去后的最低代价（tile 边界 + E - r0）仍 ≤ cap，就再往后扩一个 tile。
            while best_end == tile_boundary and tile_boundary < stages and tile_boundary + epilogue_stages - r0 <= cap:
                best_end, tile_boundary = min(stages, tile_boundary + spm, r0 + math.floor(cap)), tile_boundary + spm
            return best_end

        # 【注】fill：只判断给定上界下贪心能否覆盖全部 stage。
        def fill(bound: float) -> bool:
            r0 = 0
            for sm in range(n_ranges):
                r0 = longest_end(r0, bound - load[sm]) if r0 < stages else stages
            return r0 >= stages

        # 【注】二分上界初值 max(load) + stages + E（一定可行）。
        lower_bound, upper_bound = 0.0, float(max(load) + stages + epilogue_stages)
        for _ in range(Schedule.BISECT_ROUNDS):
            # 【注】fill 可行就收紧上界，否则抬高下界。
            midpoint = (lower_bound + upper_bound) / 2
            lower_bound, upper_bound = (lower_bound, midpoint) if fill(midpoint) else (midpoint, upper_bound)
        bound = upper_bound

        # 【注】从最后一个 SM 往前：对候选终点 r1（从下一个 SM 的最早起点开始，往后最多 ceil(E) 个，覆盖惩罚非单调的情况），
        # 【注】把起点 r0 往左推到代价仍在 bound 内的最远处，取所有候选中最小的起点。
        # earliest_starts[sm]: the earliest start from which SMs sm.. cover the rest within the bound (their ends at
        # earliest_starts[sm + 1] or past it by less than a penalty's reach)
        earliest_starts = [stages] * (n_ranges + 1)
        for sm in range(n_ranges - 1, -1, -1):
            best_start = earliest_starts[sm + 1]
            # 【注】候选终点 r1 的范围：[下一个 SM 的最早起点, 再往后 ceil(E) 个]（不超过 stages）。
            for r1 in range(
                earliest_starts[sm + 1], min(stages, earliest_starts[sm + 1] + math.ceil(epilogue_stages)) + 1
            ):
                r0 = r1
                # 【注】起点向左扩，直到再多一个 stage 就会超出 bound - load[sm]。
                while r0 > 0 and cost(r0 - 1, r1) <= bound - load[sm]:
                    r0 -= 1
                best_start = min(best_start, r0)
            earliest_starts[sm] = best_start
        # 【注】最早起点必须是 0：所有 SM 合起来能在 bound 内覆盖全部 stage。
        assert earliest_starts[0] == 0, "split_last: the bound's split"

        # 【注】从左往右：share 是"剩余 stage 平均分给剩余 SM"时本 SM 的理想终点；候选终点要 ≥ 下一个 SM 的最早起点（保证后面仍可行）、
        # 【注】≤ 贪心最远点且代价不超 bound，取离 share 最近的（相同则取较小者）。最后一个 SM 收尾到 stages。
        ranges, r0 = [], 0
        for sm in range(n_ranges):
            if sm == n_ranges - 1:
                ranges.append((r0, stages))
                break
            share = r0 + (stages - r0) / (n_ranges - sm)
            # 【注】候选终点：r1 == r0（空区间）总是允许，否则要求代价在 bound - load[sm] 之内。
            candidates = [
                r1
                for r1 in range(max(r0, earliest_starts[sm + 1]), longest_end(r0, bound - load[sm]) + 1)
                if r1 == r0 or cost(r0, r1) <= bound - load[sm]
            ]
            r1 = min(candidates, key=lambda end: (abs(end - share), end))
            ranges.append((r0, r1))
            r0 = r1
        # 【注】收尾检查：段数正确、覆盖到 stages、最后一段代价在上界内（加一点浮点余量）。
        assert (
            len(ranges) == n_ranges
            and ranges[-1][1] == stages
            and cost(*ranges[-1]) <= bound - load[-1] + Schedule.COST_SLACK
        )

        return ranges

    # 【注】统计每个 M tile 被几个非空区间覆盖（即 part 数）。
    @staticmethod
    def parts_per_tile(ranges: list[tuple[int, int]], spm: int, mtiles: int) -> list[int]:
        """Number of (non-empty) ranges covering each M tile of spm stages."""
        counts = [0] * mtiles
        for r0, r1 in ranges:
            # 【注】每个非空区间覆盖从 r0 // spm 到 (r1 - 1) // spm 的所有 tile，各计一次。
            if r0 < r1:
                for mt in range(r0 // spm, (r1 - 1) // spm + 1):
                    counts[mt] += 1
        return counts

    # 【注】split_aligned：构造"每个 tile 至多 2 个 part"的 n_ranges 段切分。思路：把 tile 分成若干块，
    # 【注】x 个"g 个 tile 的块"各均分成 g + 1 段，y 个"g - 1 个 tile 的块"各均分成 g 段。每段长 g * spm / (g + 1) < spm，
    # 【注】g + 1 段的 g 个内部边界恰好各落在不同 tile 内，所以每个 tile 正好 2 个 part。
    @classmethod
    def split_aligned(cls, spm: int, mtiles: int, n_ranges: int) -> list[tuple[int, int]]:
        """n_ranges stream-K ranges over mtiles M tiles of spm stages with at most two ranges per M tile."""
        # x blocks of g tiles split evenly into g + 1 ranges and y blocks of g - 1 tiles into g ranges
        # (g x + (g - 1) y = mtiles, (g + 1) x + g y = n_ranges), g chosen for the shortest longest range, the block
        # sizes interleaved evenly
        # 【注】解方程 g x + (g - 1) y = mtiles、(g + 1) x + g y = n_ranges 得 x、y；要求非负；在所有可行的 g 里选"最长一段"最短的。
        best_split = None
        for g in range(2, mtiles + 1):
            x, y = g * mtiles - (g - 1) * n_ranges, g * n_ranges - (g + 1) * mtiles
            if x < 0 or y < 0:
                continue
            # 【注】最长一段：大块是 ceil(g * spm / (g + 1))，小块是 ceil((g - 1) * spm / g)；只计实际存在（x 或 y 非 0）的那种。
            longest_len = max(-(-g * spm // (g + 1)) if x else 0, -(-(g - 1) * spm // g) if y else 0)
            if best_split is None or longest_len < best_split[0]:
                best_split = (longest_len, g, x, y)
        assert best_split is not None, f"no split of {mtiles} M tiles over {n_ranges} SMs with <= 2 parts per tile"

        # 【注】两种块按 Bresenham 方式均匀交错（第 i 块是否为大块由 (i + 1) x / n 与 i x / n 是否不同决定），再把每块的均匀切分平移到它的 tile 偏移处。
        _, g, x, y = best_split
        n = x + y
        sizes = [g if (i + 1) * x // n > i * x // n else g - 1 for i in range(n)]
        ranges, tile_offset = [], 0
        for block_size in sizes:
            # 【注】每块 block_size 个 tile 均分成 block_size + 1 段（用 split），再平移 tile_offset * spm 个 stage。
            ranges += [
                (tile_offset * spm + r0, tile_offset * spm + r1)
                for r0, r1 in cls.split(block_size * spm, block_size + 1)
            ]
            tile_offset += block_size
        # 【注】自检：段数、tile 数正确，且每 tile 至多 2 个 part。
        assert len(ranges) == n_ranges and tile_offset == mtiles and max(cls.parts_per_tile(ranges, spm, mtiles)) <= 2

        return ranges
