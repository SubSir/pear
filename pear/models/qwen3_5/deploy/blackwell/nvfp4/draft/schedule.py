# 【注】本文件是 draft megakernel 的“汇编器”：在 CPU 上把一次 draft 提议要做的全部运算编成
# 【注】  (1) 每个 SM 一段的指令流（Instr，每条 32 字节），
# 【注】  (2) 一组 256 字节的描述符（GemvDesc / AttnDesc / SelectDesc，指令用下标 desc 引用），
# 【注】  (3) 每次 launch 的参数块（Tables / StepArgs / DkArgs，见文件末尾 ArgBlocks）。
# 【注】kernel（csrc/dk_kernel.cu 的 dk_main）是 persistent kernel：每个 SM 一个 CTA，按 sm_off 取出自己那段指令顺序执行，
# 【注】CTA 内各 warp role（TMA 生产者 / MMA / epilogue / worker）各自重放同一段指令，跨 SM 的依赖靠全局计数器（counter）同步。
# 【注】这里的所有二进制布局都必须与 csrc/dk_layout.cuh 等文件里的 C struct 逐字节一致；finalize() 会用 kernel 导出的 sizes() 核对。
# 【注】几个贯穿全文件的术语：
# 【注】  op：一种运算（PREP / GEMV / ATTN / SELECT / QUANT），一个 op 拆成若干条 Instr 分到各 SM；
# 【注】  GEMV：权重 W [rows=M][K]（NVFP4，矩阵的 A 操作数）乘激活 B [n][K]（n = 8 或 16 个 token 行），输出 [M][n]；
# 【注】  stage：一个 (M tile = 128 行, K chunk = 128 字节 = 256 个 fp4 值) 对，是 TMA 一次搬进 smem 环形缓冲（ring）的单位；
# 【注】  split-K：同一 M tile 的 K 被几个 SM 分着算，每段结果叫一个 part，用 fp32 原子加到 accumulator，最后到的 part 做收尾（finisher）。
import struct
from enum import IntEnum

import torch

# 【注】下面四个 struct.Struct 是 C struct 的打包格式（'<' = 小端、无自动对齐；Q=8 字节, I=4, H=2, f=float32, x=填充字节）。
# the packed layouts of csrc/: Instr, GemvDesc, StepArgs, Tables (dk_layout.cuh), the attention's and the selector's
# descriptors
# 【注】INSTR = csrc Instr（32 字节）：4H = op, desc, dep, done；2I = r0, r1；4H = kb0, kbw, tile, aux；I = flags；HH = xn, slot。
# 【注】dep / done：等待的 / 完成时要加一的计数器下标（0xFFFF 表示无）；r0, r1：GEMV 的 stage 区间（其它 op：item 区间）；
# 【注】kb0, kbw：GEMV 所属 band 的 K chunk 范围 [kb0, kb0 + kbw)；tile：本指令在 op 内的序号（这里都填 SM 号）；
# 【注】aux：第二个依赖（计数器下标 + 1，0 表示无）；xn：F_XN 写者的计数器 + 1；slot：split-K 槽（或 band 编码，见 BAND_SLOT）。
INSTR = struct.Struct("<4H2I4HIHH")  # (csrc Instr: ..., flags, xn, slot)
# 【注】GEMV = csrc GemvDesc（256 字节）：21Q = tmap, sf, acc, tile_ctr, tile_parts 共 5 个地址 + b[8] + e[8] 共 16 个地址；
# 【注】12I = K, rows, mtiles, kchunks, kind, n, paired, bsrc, epi, layer, n_out, resid；2f = alpha, gs；
# 【注】8I = xemb, conv_fma, b_off, b_slot0, sfb_off, stg_off, sfb_plane, ist。合计 8*21 + 4*12 + 4*2 + 4*8 = 256 字节。
GEMV = struct.Struct("<21Q12I2f8I")
# 【注】ATTN = common/csrc/dk_attention.cuh 的 AttnDesc：8Q = q, kvq, sums, cache, part_o, part_ml, out, head_ctr；
# 【注】2I = n_splits, layer；f = scale_log2；I = mtiles（qkv op 的 M tile 数，即 sums 的 parity 步长）；2Q = q_norm, k_norm；
# 【注】160x = pad[40] 补齐到 256 字节。
ATTN = struct.Struct("<8Q2IfI2Q160x")
# 【注】SELECT = csrc/dk_select.cuh 的 SelectDesc：5Q = part, cand, unary, hsel, scores；I = n_part；212x = pad[53] 补齐到 256 字节。
SELECT = struct.Struct("<5QI212x")
# 【注】所有描述符统一占 256 字节一格，放在同一个数组里，kernel 按 descs[in.desc] 寻址（不同 op 的描述符混排）。
DESC_SIZE = 256
# 【注】StepArgs = 5 个 aux 指针 + 1 个 (aux_stride | n_ctx << 32) + 13 个指针 + 1 个 (bonus_row | pad) = 20 个 8 字节字。
STEP_WORDS = 20  # StepArgs as int64 words
# 【注】Tables = 4 个指针 (embed, cos_sin, pred_cb, succ_cb) + 4 个各打包两个 uint32 的字 = 8 字。
TABLE_WORDS = 8  # Tables as int64 words
# 【注】DkArgs 头部 10 字：instrs, sm_off, descs, counters, ctr_count, epoch, ssq_zero, n_ssq（uint32 + 4 字节填充）,
# 【注】progress, tstamp；后面按值嵌入 StepArgs（20 字）和 Tables（8 字），共 38 个 int64。
ARGS_WORDS = 10 + STEP_WORDS + TABLE_WORDS  # DkArgs: its tables' and buffers' pointers, then StepArgs and Tables
# 【注】本 kernel 只服务单请求（batch = 1）的提议；多请求的 batch 走 vLLM 原生路径（见 speculator.py）。
MAX_REQS = 1  # Tables.max_reqs: the proposal serves one request
# 【注】“无计数器”哨兵：Instr 的 dep / done 是 uint16，0xFFFF 表示不等待 / 不计数（csrc NO_CTR）。
NO_CTR = 0xFFFF
# 【注】GemvDesc.kind：1 = NVFP4（e2m1 4-bit 值 + 每 16 个值一个 e4m3 scale），csrc 里 0 = bf16，本文件只用 NVFP4。
KIND_NVFP4 = 1  # csrc Kind: the GEMVs' weights and B operands are NVFP4
# 【注】Instr.flags 第 0 位。默认 TMA 生产者 warp 要等本 SM 上一条 GEMV 的 epilogue “释放”（smem 的 epi_rel 门）才开始搬
# 【注】下一条 GEMV 的权重；置此位则不等，权重可以提前流入 ring（proposal.py 只给 LM head 置位）。
F_NOGATE = 1  # a GEMV whose weights stream without waiting for the SM's previous GEMV's release
# 【注】Instr.flags 第 1 位，两种用法：B_NORM 型 kernel projection 的部分 SM 顺带把 bf16(RMSNorm(x)) 写到 b[3]（并给计数器多加一次）；
# 【注】或两阶段 GEMV 在第一阶段把这些 normed 行从 b[0] 拷进自己的 staging，省得重算 RMSNorm。
F_XN = 2  # a kernel projection writing its normed rows (bf16) / a two-phase GEMV whose first phase copies them
# 【注】一个 M tile = 128 个权重行（tcgen05.mma 的 M = 128）；每个 GEMV 的行数必须是它的整数倍。
TILE_M = 128
# 【注】split-K 收尾者每行最多持有 64 个 fp32 槽值，故每个 tile 的 accumulator 槽数上限 = 64 / n（n = 8 时 8 槽，n = 16 时 4 槽）。
ACC_FLOATS = 64  # csrc acc_slots: a split-K finisher's slot values per row at most (its slots x n)
# 【注】pieces 模式下一个 tile 最多用 5 个槽；每槽最多 2 个 part，所以一个 tile 最多被 10 个 SM 分 K。
PIECE_SLOTS = 5  # a pieced tile's accumulator slots at most (its parts: twice as many)
# 【注】qkv 的 E_QKV 没有归约轮：各 part 直接原子加到 2 个槽里，由 attention 读时把两槽相加，所以 qkv 一个 tile 最多 4 个 part。
QKV_SLOTS = 2  # csrc QKV_SLOTS: the qkv op's slots (its tiles' parts at most twice as many)
# 【注】Instr.slot 的第 15 位：置位表示这是 band 模式的 op，slot 字段不再是槽号，而是 BAND_SLOT | n_bands << 8 | band；
# 【注】kernel 再用 (tile, band, 是否从 tile 中间开始) 到 tile_parts 后面的 slot_table 里查真正的槽号（csrc dk_gemv.cuh part_slot）。
BAND_SLOT = 1 << 15  # csrc part_slot: the instruction's slot field holds its band and the band count (a table lookup)
# 【注】一个 ring stage 在 K 方向的长度：每行 128 字节；一个 stage = 128 行 x 128 字节 = 16 KB 权重（后面再跟它的 scale）。
CHUNK = 128  # K bytes per ring stage
# 【注】NVFP4 一个字节装两个值，所以一个 chunk 覆盖 K 方向 256 个元素。
CHUNK_K = 2 * CHUNK  # NVFP4: K values per chunk
# 【注】NVFP4 的 block：每 16 个值共享一个 e4m3 scale，一个 chunk 每行有 256 / 16 = 16 个 scale 字节。
FP4_BLK = 16  # NVFP4: values per e4m3 scale
# 【注】B（激活）的 scale 在 smem 里分两个 plane 存（k-step 0、1 一个，2、3 一个），每个 (chunk, B 行) 在每个 plane 占 16 字节；
# 【注】SFB_SLACK = 512 = 32 行 x 16 字节：tcgen05.cp 一次拷 32 行，plane 末尾留出它可能越界读到的余量。
SFB_ROW, SFB_SLACK = 16, 512  # the B scales' planes (csrc dk_layout.cuh sfb_plane): a row's bytes, a copy's reach
# 【注】两阶段 B 的 staging：一个 chunk 的一行 = 256 个 bf16 = 512 字节。
STG_ROW = 2 * CHUNK_K  # a two-phase operand's staged bf16 row of a chunk (bytes)
# 【注】query block：anchor（上一步最后一个已确定的 token）+ 7 个 mask token = 8 行，是除 qkv 外所有 GEMV 的 N。
QB = 8  # the query block (B rows of every op but qkv)
# 【注】qkv 的 B 有 16 行：0..7 是 query block，8..15 是本次 verify step 提交的 context token（它们的 K/V 要写进 draft KV cache）。
NB = 16  # B rows of qkv (8 query + 8 committed tokens)
# a B build's input staging per (chunk, row) (csrc dk_operand.cuh in_row): copies, normed rows; the conv's coefficients
# per chunk (CONV_REC)
# 【注】单位字节，都是“每个 (chunk, 行)”：IN_COPY = 512 = 256 个 bf16（B_AUX / B_COPY 原样拷入）；
# 【注】IN_NORM = 1024 + 512 = 256 个 fp32 的 x + 256 个 bf16 的 norm 权重（B_NORM / B_FINAL 先要做 RMSNorm）；
# 【注】CONV_REC = 512 = 每 chunk 16 个 conv group x 2 tap x 8 token x 2 字节（bf16 系数），两阶段 op 每个 chunk 一条记录。
IN_COPY, IN_NORM, CONV_REC = 32 * 16, 32 * 32 + 32 * 16, 16 * 2 * QB * 2
# 【注】progress 数组每 SM 5 个字：各 warp role 当前执行到的指令号（+1），kernel 挂死时用来定位卡在哪。
NROLE = 5  # the warp roles' progress words per SM (producer, MMA, scales, epilogue, workers)
# 【注】每个 SM 的 B 缓冲最多 64 个 chunk tile，每个对应一个 mbarrier（B slot），所以一个 op 用的 B slot 不能超过 64。
BSLOTS = 64  # B slot barriers per SM (dk_layout.cuh BBUF_CHUNKS)
# a two-phase B operand's offset (bytes) and first B slot: the previous op's B fits below
# 【注】两阶段 B（NORM_CONV / QKV）在前一个 op 还在跑时就开始构建，所以从 B 缓冲的 4096 字节、第 8 个 slot 往后放，
# 【注】前一个 op 的 B 必须落在这之下（add_gemv 里有断言）。
PREP_OFF, PREP_SLOT0 = 4096, 8
# 【注】qkv 的 context 行（B 的 8..15 行）在 TMEM 里缓存，容量 2 x 6 = 12 个 chunk，所以 qkv 每个 SM 的 band 最多 12 个 chunk。
CTX_STEPS = 6  # csrc dk_layout.cuh CTX_STEPS: qkv's context rows' TMEM cache holds 2 x CTX_STEPS chunks
# 【注】selector 在 smem B 缓冲里的 scratch 从 32768 字节处开始；各 SM 的 top-16 列表从 ring 起点往后铺，不能越过这里。
SEL_SS_OFF = 32768  # csrc dk_select.cuh SEL_SS_OFF: the selector's scratch in the B buffer (the lists below it)
# 【注】merge 时 32 个 lane 每个负责 5 个 SM 的列表头，所以参与合并的 SM 列表最多 160 个。
HEADS_PER_LANE = 5  # csrc dk_select.cuh HEADS_PER_LANE: the SMs' list heads a lane takes in the merge (32 lanes)


# 【注】Instr.op 的取值，与 csrc enum Op 一致（独立 launch 时 DK_OP_BASE = 0；融合进 target megakernel 时整体加偏移，见 relocated）。
# 【注】PREP：每个 SM 算本步 query block 的 token id 和 layer 0 输入 RMSNorm 的 1/rms；SM 0 另外把下一次 launch 要用的平方和清零。
# 【注】GEMV：NVFP4 权重 x 激活。ATTN：滑动窗口 attention，一个 (KV head, key 分片) 占一个 SM。
# 【注】SELECT：只在 SM 0 上，合并各 SM 的候选、算 selector 分数、walk 出 draft token。QUANT：把 LM head 的输入量化成 NVFP4 镜像。
class Op(IntEnum):
    PREP = 0
    GEMV = 1
    ATTN = 2
    SELECT = 3
    QUANT = 4


# 【注】GemvDesc.bsrc：GEMV 的 B 操作数（激活）从哪来、怎么构建；worker warp 每个 op 为本 SM 的 band 构建一次，统一量化成 NVFP4。
# 【注】AUX：fc 的输入，target 若干层（NAUX = 5）的 aux hidden state 拼成 5 x 5120 = 25600 维；
# 【注】NORM：RMSNorm(x)，layer 0 时 x 是 query block 的 embedding 行；NORM_CONV：RMSNorm(x) 再做 conv 的 side 0（两阶段）；
# 【注】QKV：0..7 行同 NORM_CONV，8..15 行是 hidden_norm(fc 输出)（两阶段）；COPY：bf16 激活原样（attention 输出、silu * up）；
# 【注】FINAL：7 个 mask 位置的 final norm（给 selector 投影）；FP4：同样的输入，但直接整块拷 OP_QUANT 预先量化好的镜像（给 LM head）。
class BSrc(IntEnum):
    AUX = 0
    NORM = 1
    NORM_CONV = 2
    QKV = 3
    COPY = 4
    FINAL = 5
    FP4 = 6


# 【注】GemvDesc.epi：一个 tile 的最后一个 split-K part（finisher）怎么处理求和结果：
# 【注】BF16：写 bf16 输出；FC：写 fc 输出（bf16）并累加每 token 的平方和；QKV：加进 [parity][slot] 的 fp32 和，不收尾；
# 【注】RESID：对输出做 conv 的 side 1 再加残差（fp32），并累加平方和；SILU：配对 tile（前 64 行 gate、后 64 行 up）算 silu(gate) * up；
# 【注】LOGITS：bf16 logits 并入本 SM 每个 mask 位置的 running top-16；COEF：kernel projection 的和写进系数缓冲（fp32，本 launch 的 parity）。
class Epi(IntEnum):
    BF16 = 0
    FC = 1
    QKV = 2
    RESID = 3
    SILU = 4
    LOGITS = 5
    COEF = 6


# 【注】E_RESID 的残差来源（GemvDesc.resid），对应 csrc FinIn::resid 的三种模式。
class Resid(IntEnum):
    """GemvDesc.resid: the residual an E_RESID finisher adds."""

    EMBED = 0  # the query block's embedding rows (layer 0)
    BUF_BF16 = 1  # the fp32 buffer's rows rounded to bf16
    BUF_FP32 = 2  # the fp32 buffer's rows


# 【注】torch.ops.<ns>.sizes() 返回列表的下标；kernel 编译期常量的真实值从这里拿，Python 端据此核对布局 / 计算 B 缓冲余量。
class SizesField(IntEnum):
    """The entries of the extension's sizes() (csrc dk_kernel.cu dk_sizes), in bytes."""

    INSTR_BYTES = 0
    GEMV_DESC_BYTES = 1
    STEP_ARGS_BYTES = 2
    TABLES_BYTES = 3
    SMEM_BYTES = 4
    BBUF_BYTES = 5  # an SM's B buffer
    RING_BYTES = 6  # the stage ring (NSTAGE x STAGE_STRIDE)
    DK_ARGS_BYTES = 7


# 【注】DraftSchedule：一次提议的完整调度表。用法（见 proposal.py 的 build）：按执行顺序依次调用 add_gemv / add_prep /
# 【注】add_attention / add_quant / add_select；每个 add_* 往 descs 追加一个描述符、往每个 SM 的 sm_instrs 追加指令，
# 【注】并返回本 op 的“完成计数器”下标，后面的 op 把它当 dep 等待。最后 finalize() 打包成 device 张量。
class DraftSchedule:
    """The proposal's instructions per SM and the descriptors they point to (csrc/dk_kernel.cu)."""

    # 【注】GEMV 的两种切分方式：
    # 【注】  pieces（小 op，tile 数 <= SM 数）：每个 SM 只拿一个 tile 的一段连续 K chunk，一个 tile 最多分给 max_parts 个 SM；
    # 【注】  bands（大 op）：先把 K chunk 切成若干 band（band 数是 SM 数的约数），每个 band 分一部分 SM；band 内把
    # 【注】    (tile, chunk) 拉平成 stage 序列（chunk 变化最快：stage = tile * kbw + chunk 偏移），按 stream-K 均分给这些 SM。
    # 【注】同一 tile 的多个 part 用 fp32 原子加到 accumulator，最后到达的 part 收尾。
    # A GEMV's stages are its (M tile of 128 weight rows, 128-byte K chunk) pairs: a small op (no more tiles than SMs)
    # gives each SM one K range of one tile, a big op splits its chunks into bands whose stages stream-K over a share of
    # the SMs. The parts of a split tile are added by fp32 atomics; the last part finishes the tile.
    # 【注】一个 SM 在一个 op 里最多构建 13 个 K chunk 的 B（= 3328 个 K 值）。fc 的 K = 25600（100 个 chunk），B 的加载是它的主要开销。
    MAX_BAND_CHUNKS = 13  # K chunks of an SM's B build at most (the fc's 3328 values per row: its loads are its cost)
    # 【注】stream-K 切点离 tile 边界不超过 2 个 stage 时就吸附到边界上，避免出现极短的 part（每个 part 都要付一次归约）。
    SNAP = 2  # stages: a stream-K boundary that close to a tile boundary moves onto it
    # 【注】GemvDesc.b / e 各 8 个地址槽，没用到的填 0。
    DESC_PTRS = 8  # tensor addresses in GemvDesc.b and in GemvDesc.e (those not given: null)
    # 【注】add_quant 只用 e[0]（空）和 e[1]（镜像），剩下 6 个填 0。
    IMAGE_E_PAD = 6  # null GemvDesc.e addresses past the image op's two (e[0] none, e[1] its image)
    # 【注】GemvDesc.ist：低 20 位 = 输入 staging 在 B 缓冲里的字节偏移，第 20 位起 = 每批 staging 的 chunk 数（csrc ist_off / ist_n）。
    IST_N_SHIFT = 20  # GemvDesc.ist: the chunks per batch above the staging's offset (csrc ist_n)
    # 【注】tile_parts 每个 tile 一个 uint16：低 8 位 = 该 tile 的 part 数，高 8 位 = 用到的 accumulator 槽数。
    TILE_SLOTS_SHIFT = 8  # GemvDesc.tile_parts: a tile's accumulator slots in use above its parts
    # 【注】part 数必须 < 256，才能放进低 8 位。
    TILE_PARTS_BOUND = 256  # a tile's parts are fewer: they fit below TILE_SLOTS_SHIFT
    # 【注】band op 的 Instr.slot：BAND_SLOT | band 数 << 8 | 本 band 号（与 csrc part_slot 的解码一致）。
    N_BANDS_SHIFT = 8  # Instr.slot of a band op: BAND_SLOT, the band count from this bit, its band (csrc part_slot)

    # 【注】nsm：SM 数（= persistent CTA 数）。bbuf_bytes：每个 SM smem 里 B 缓冲的字节数，从 kernel 的 sizes() 读，避免两边常量不一致。
    # 【注】last_b：上一个 GEMV 在 B 缓冲里的占用（结束字节, B slot 数），用于检查两阶段 B 不和它重叠。
    # 【注】descs：已打包的描述符；sm_instrs[sm]：该 SM 的指令（bytes）列表；ctr_count[c]：计数器 c 每次 launch 要收到的到达次数。
    # 【注】keep：描述符里只存了裸地址，这里持有这些张量的引用，防止被 Python 回收。
    def __init__(self, nsm: int, device: torch.device) -> None:
        self.nsm, self.device = nsm, device
        self.bbuf_bytes = torch.ops.pear_deploy_blackwell_nvfp4_draft.sizes()[SizesField.BBUF_BYTES]
        self.last_b = (0, 0)  # the previous GEMV's B footprint (bytes, B slots) at most
        self.descs: list[bytes] = []
        self.sm_instrs: list[list[bytes]] = [[] for _ in range(nsm)]
        self.ctr_count: list[int] = []
        self.keep: list[torch.Tensor] = []  # the tensors the descriptors point to

    # 【注】add_gemv：加一个 NVFP4 GEMV op，out[rows][n] = W[rows][K] · B[n][K]^T，返回它的完成计数器下标。参数：
    # 【注】  w：uint8 [rows, K / 2] 打包的 e2m1 权重（Fp4Weight.codes）；K：输入维（元素数）；n：B 行数（token 数，8 或 16）；
    # 【注】  bsrc / epi：B 的来源与收尾方式；b / e：填进 GemvDesc.b[] / e[] 的张量或地址（0 = 空），各位置含义见 csrc BT_* / ET_* 与各 finisher；
    # 【注】  sf：权重 block scale（vLLM swizzle 布局的 e4m3 字节）；alpha = 1 / (权重全局 scale * 激活全局 scale)；gs：激活全局 scale（乘子）；
    # 【注】  dep：主依赖计数器；dep2：B 操作数的第二个依赖（写进 Instr.aux）；layer：层号；n_out：E_BF16 输出的 token 行数；
    # 【注】  resid：E_RESID 的残差模式；xemb：layer 0 的 B 取 embedding 行；conv_fma：E_RESID 的 conv 用 FMA 融合（MLP 的）还是先舍入（attention 的）；
    # 【注】  is_gated：权重是否等本 SM 上一条 GEMV 的释放；xn：两阶段 op 是否从 b[0] 拷 normed 行；max_band：本 op 自己的 band chunk 上限。
    def add_gemv(
        self,
        *,
        w: torch.Tensor,
        K: int,
        n: int,
        bsrc: BSrc,
        epi: Epi,
        b: list,
        e: list,
        sf: torch.Tensor,
        alpha: float,
        gs: float,
        dep: int = NO_CTR,
        dep2: int = NO_CTR,
        layer: int = 0,
        n_out: int = QB,
        resid: int = Resid.EMBED,
        xemb: bool = False,
        conv_fma: bool = False,
        is_gated: bool = True,
        xn: bool = False,
        max_band: int | None = None,
    ) -> int:
        """A GEMV op over all rows of the NVFP4 weights w (uint8 [rows, K / 2]); returns its completion counter."""
        # 【注】row_bytes = K / 2：NVFP4 每行字节数。
        rows, row_bytes = w.shape[0], K // 2
        assert w.dtype == torch.uint8 and w.is_contiguous() and w.shape[1] == row_bytes and row_bytes % CHUNK == 0
        assert rows % TILE_M == 0, "whole M tiles"
        # 【注】mtiles：M 方向 128 行的 tile 数；kchunks：K 方向 128 字节 chunk 数（= K / 256）。
        mtiles, kchunks = rows // TILE_M, row_bytes // CHUNK

        # a two-phase B operand (built mostly during the previous op) keeps clear of that op's tiles and B slots; per
        # chunk position its codes tile, its scales and (two-phase) its staged rows; B_FP4's image is the whole operand
        # 【注】is_two_phase：NORM_CONV / QKV 两种 B 要先做 conv，B 在前一个 op 期间就开始准备；is_image：LM head 的 B 是 OP_QUANT 写好的整块镜像。
        is_two_phase, is_image = bsrc in (BSrc.NORM_CONV, BSrc.QKV), bsrc == BSrc.FP4
        # 【注】两阶段 B 从 PREP_OFF 字节 / 第 PREP_SLOT0 个 slot 开始放，避开前一个 op 还在用的 B；其它 op 从 0 开始。
        b_off, b_slot0 = (PREP_OFF, PREP_SLOT0) if is_two_phase else (0, 0)
        # 【注】每个 chunk 位置的 B 字节数：n 行 x (128 字节 e2m1 码 + 两个 plane 各 16 字节 scale)，两阶段再加 8 行 x 512 字节的 bf16 staging。
        per_chunk = n * (CHUNK + 2 * SFB_ROW) + (QB * STG_ROW if is_two_phase else 0)
        # 【注】镜像要整块放下所有 chunk；其它 op 的 band 宽度上限取 max_band（若给了）否则 MAX_BAND_CHUNKS。
        band_chunks = kchunks if is_image else (max_band or self.MAX_BAND_CHUNKS)  # (max_band: the op's own bound)
        # 【注】一个 SM 一次能放下的 chunk 数：受 B 缓冲剩余字节（扣掉两个 plane 的 slack）、剩余 B slot 数、band 上限三者约束。
        max_chunks = min((self.bbuf_bytes - b_off - 2 * SFB_SLACK) // per_chunk, BSLOTS - b_slot0, band_chunks)
        # 【注】pieces 模式一个 tile 最多几个 part：qkv 为 2 x 2 = 4；其它为 2 x min(5, 64 / n)，n = 8 时是 10。
        max_parts = 2 * (QKV_SLOTS if epi == Epi.QKV else min(PIECE_SLOTS, ACC_FLOATS // n))
        # 【注】先试 pieces（返回 None 表示不适用），不行就用 bands。ranges[sm] = (kb0, kbw, r0, r1)。
        piece_ranges = self.pieces(mtiles, kchunks, max_chunks, max_parts)
        is_pieced = piece_ranges is not None
        ranges = piece_ranges if is_pieced else self.bands(mtiles, kchunks, max_chunks)
        # 【注】B 缓冲要按“最忙的 SM”分配：一个 SM 构建的不同 chunk 数 = min(kbw, 它的 stage 数)（stage 序列里 chunk 变化最快）；镜像则是全部 chunk。
        b_chunks = kchunks if is_image else max(min(kbw, r1 - r0) for _, kbw, r0, r1 in ranges)
        # 【注】B 缓冲内布局：[b_off, sfb_off) 放 b_chunks x n 行 x 128 字节 e2m1 码；之后是两个 scale plane，每个 plane 步长 sfb_plane；
        sfb_off, sfb_plane = b_off + b_chunks * n * CHUNK, b_chunks * n * SFB_ROW + SFB_SLACK
        # 【注】两个 plane 之后是两阶段 op 的 bf16 staging（stg_off），再之后（end 起）是输入 staging。
        stg_off = sfb_off + 2 * sfb_plane
        end = stg_off + (b_chunks * QB * STG_ROW if is_two_phase else 0)
        assert end <= self.bbuf_bytes, "the B operand fits the B buffer"
        # 【注】qkv 的 context 行缓存在 TMEM，只放得下 2 x CTX_STEPS 个 chunk。
        assert bsrc != BSrc.QKV or b_chunks <= 2 * CTX_STEPS, "qkv's context rows' TMEM cache"

        # the build's input staging after it: batches of chunks (two-phase: every chunk's coefficients at once), its
        # offset in bits 0..19 of GemvDesc.ist and its chunks per batch above
        # 【注】per_in：每个 chunk 的输入 staging 字节数。镜像不用 staging；两阶段每 chunk 一条 CONV_REC 的系数记录；
        # 【注】单阶段 B_AUX / B_COPY 每行 IN_COPY 字节，其余（要做 RMSNorm 的）每行 IN_NORM 字节，乘 QB 行。
        if is_image:
            per_in = 0
        elif is_two_phase:
            per_in = CONV_REC
        else:
            per_in = QB * (IN_COPY if bsrc in (BSrc.AUX, BSrc.COPY) else IN_NORM)
        # 【注】ist_n：B 缓冲剩下的空间一批能 stage 多少个 chunk（不超过 b_chunks）；两阶段必须一次放下全部 chunk，单阶段至少 1 个。
        ist_n = min(b_chunks, (self.bbuf_bytes - end) // per_in) if per_in else 0
        assert not per_in or (ist_n == b_chunks if is_two_phase else ist_n >= 1), "the B build's input staging"
        # 【注】打包成 GemvDesc.ist：低 20 位 = staging 偏移 end，高位 = 每批 chunk 数。
        ist = end | (ist_n << self.IST_N_SHIFT)
        # 【注】两阶段 B 与前一个 op 的 B 同时存在于 B 缓冲，所以前一个 op 必须完全落在 PREP_OFF / PREP_SLOT0 以下。
        if is_two_phase:
            assert self.last_b[0] <= PREP_OFF and self.last_b[1] <= PREP_SLOT0, "the previous op's B overlaps"
        # 【注】记下本 op 的 B 占用，供下一个 add_gemv 检查。
        self.last_b = (end, b_slot0 + b_chunks)

        # each part's accumulator slot (csrc reduce_part: two parts at most add into a slot, so that its fp32 sum does
        # not depend on their order; the last part sums the slots in order): pieces put a tile's two consecutive parts
        # in a slot, bands a tile's parts in band order two per slot (csrc: slot_table [tile][band][starts mid-tile])
        # 【注】下面给每个 part 分配 accumulator 槽。规则：一个槽最多两个 part 相加（fp32 里 0 + a + b 与先后顺序无关），收尾者再按槽号
        # 【注】顺序把各槽相加 → 无论哪个 part 最后到达，结果都逐位相同（确定性 split-K）。
        # 【注】band_index：把各 range 的 kb0（band 起始 chunk）去重排序后编号，得到 kb0 → band 号。
        band_index = {kb0: i for i, kb0 in enumerate(sorted({sm_range[0] for sm_range in ranges}))}
        n_bands = len(band_index)
        # 【注】band_parts[(tile, band)]：该 band 里有几个 SM 的 range 触及这个 tile（即该 tile 在该 band 内被分成几个 part）。
        band_parts = {}
        for kb0, kbw, r0, r1 in ranges:
            # 【注】range [r0, r1) 的 stage 编号为 tile * kbw + chunk 偏移，所以触及的 tile 是 r0 // kbw 到 (r1 - 1) // kbw；空 range 不触及任何 tile。
            for mt in range(r0 // kbw, (r1 - 1) // kbw + 1) if r0 < r1 else ():
                band_parts[mt, band_index[kb0]] = band_parts.get((mt, band_index[kb0]), 0) + 1

        # 【注】parts[mt]：tile mt 的 part 总数；slots[mt]：用到的槽数；slot_of[sm]：写进 Instr.slot 的值；per_slot：每个 (tile, 槽) 的 part 数（用于断言 <= 2）。
        parts, slots, slot_of, per_slot = [0] * mtiles, [0] * mtiles, [], {}
        # 【注】band 模式的 slot_table：uint8 [mtiles][n_bands][2]，下标 j = 0 是从 tile 起点开始的 part，j = 1 是从 tile 中间开始的 part。
        slot_table = [0] * (mtiles * n_bands * 2)
        # 【注】band 模式：每个 tile 按 band 顺序、band 内按 part 顺序依次编号 k，槽号 = k // 2（相邻两个 part 共用一槽），槽数 = ceil(k / 2)。
        # 【注】（这里每个 (tile, band) 只有 2 个表项，隐含每个 band 内一个 tile 最多 2 个 part；超出会被下面 per_slot 的断言等拦住，推测）
        if not is_pieced:
            for mt in range(mtiles):
                k = 0
                for band in range(n_bands):
                    for j in range(band_parts.get((mt, band), 0)):
                        slot_table[(mt * n_bands + band) * 2 + j] = k // 2
                        k += 1
                slots[mt] = -(-k // 2)

        # 【注】逐 SM 定 Instr.slot：pieces 模式下 = 该 tile 已分配的 part 数 // 2（连续两个 part 配一槽，一个 SM 只碰一个 tile）；
        # 【注】band 模式下写 band 编码，让 kernel 自己查表。
        for kb0, kbw, r0, r1 in ranges:
            slot = parts[r0 // kbw] // 2 if is_pieced else BAND_SLOT | (n_bands << self.N_BANDS_SHIFT) | band_index[kb0]
            slot_of.append(slot)
            for mt in range(r0 // kbw, (r1 - 1) // kbw + 1) if r0 < r1 else ():
                if is_pieced:
                    part_slot = slot
                else:
                    # 【注】band 模式下本 part 实际用的槽：按 (tile, band, 是否从 tile 中间开始) 查 slot_table，与 csrc part_slot 的查法完全一致。
                    part_slot = slot_table[(mt * n_bands + band_index[kb0]) * 2 + (max(r0, mt * kbw) > mt * kbw)]
                parts[mt] += 1
                if is_pieced:
                    slots[mt] = max(slots[mt], slot + 1)
                per_slot[mt, part_slot] = per_slot.get((mt, part_slot), 0) + 1
        # 【注】三个约束：part 数能放进 8 位；每槽最多两个 part；槽数不超过 64 / n。
        assert max(parts) < self.TILE_PARTS_BOUND and max(per_slot.values()) <= 2 and max(slots) <= ACC_FLOATS // n, (
            "split-K slots"
        )
        assert epi != Epi.QKV or max(slots) <= QKV_SLOTS, "the qkv sums' slots (csrc qkv_part)"

        # the descriptor: the weights' TMA map, the split-K accumulator and tile counts, the B and finisher tensors
        # 【注】make_tmap 在 CPU 上编码 128 字节的 CUtensorMap：权重视作 [rows][row_bytes] 的 uint8 矩阵，box = 128 字节 x 128 行，128B swizzle；
        # 【注】返回 CPU uint8[128]，拷到 device 后其地址写进描述符，供 TMA 生产者 warp 搬权重 tile。
        tmap = torch.ops.pear_deploy_blackwell_nvfp4_draft.make_tmap(w, rows, row_bytes, TILE_M).to(self.device)
        # 【注】acc：fp32 [mtiles][64 / n 个槽][128 行][n]，split-K 部分和；收尾者读完会清零，所以只需初始化一次。
        acc = torch.zeros(mtiles * (ACC_FLOATS // n) * TILE_M * n, dtype=torch.float32, device=self.device)
        # 【注】tile_ctr：int32 [mtiles]，每个 tile 已到达的 part 数；最后一个 part 把它清零。
        tile_ctr = torch.zeros(mtiles, dtype=torch.int32, device=self.device)
        # 【注】每 tile 一个 uint16：part 数 | 槽数 << 8；用 int16 存再 view 成 uint8 得到小端字节序列。
        tile_words = [
            part_count | (slot_count << self.TILE_SLOTS_SHIFT)
            for part_count, slot_count in zip(parts, slots, strict=True)
        ]
        tile_tab = torch.tensor(tile_words, dtype=torch.int16).view(torch.uint8)
        # 【注】tile_parts 的字节布局：[mtiles 个 uint16] 后接 slot_table（uint8），kernel 从字节偏移 2 * mtiles 处读 slot_table。
        tile_parts = torch.cat([tile_tab, torch.tensor(slot_table, dtype=torch.uint8)]).to(self.device)
        self.keep += [w, tmap, acc, tile_ctr, tile_parts, sf] + [
            tensor for tensor in (*b, *e) if isinstance(tensor, torch.Tensor)
        ]
        # 【注】b / e 列表补 0 到 8 个地址；元素可以是张量、整数地址或 0。
        b_ptrs = [self.ptr(tensor) for tensor in b] + [0] * (self.DESC_PTRS - len(b))
        e_ptrs = [self.ptr(tensor) for tensor in e] + [0] * (self.DESC_PTRS - len(e))
        # 【注】按 GEMV 格式逐字段打包：5 个地址、b[8]、e[8]，然后 K, rows, mtiles, kchunks, kind, n, paired(=0), bsrc, epi, layer, n_out, resid，
        # 【注】alpha, gs，最后 xemb, conv_fma, b_off, b_slot0, sfb_off, stg_off, sfb_plane, ist。
        self.descs.append(
            GEMV.pack(
                tmap.data_ptr(), sf.data_ptr(), acc.data_ptr(), tile_ctr.data_ptr(), tile_parts.data_ptr(),
                *b_ptrs, *e_ptrs,
                K, rows, mtiles, kchunks, KIND_NVFP4, n, 0, bsrc, epi, layer, n_out, resid,
                alpha, gs, int(xemb), int(conv_fma), b_off, b_slot0, sfb_off, stg_off, sfb_plane, ist,
            )
        )  # fmt: skip
        # 【注】desc：本描述符在 descs 中的下标，写进每条指令的 desc 字段。
        desc = len(self.descs) - 1

        # is_gated: the weights wait for the release of the SM's previous GEMV (a release waits for its loads in flight)
        # 【注】Instr.aux 存 dep2 + 1（0 表示无第二依赖）。
        aux = 0 if dep2 == NO_CTR else dep2 + 1
        flags = 0 if is_gated else F_NOGATE

        # the normed rows from a kernel projection to the next two-phase GEMV: a B_NORM op given b[3] (bf16 [QB][K])
        # writes them from its first tile's SMs, a two-phase op given xn copies them from b[0] in its conv phase
        # 【注】F_XN 写者：bsrc == NORM 且给了 b[3]（normed 行的输出缓冲）时，range 落在 tile 0 的那些 SM。tile 0 的 K chunk 恰好被它们
        # 【注】不重不漏地覆盖，于是每个 chunk 的 normed 行被写且只写一次。
        writers = [
            sm
            for sm, (_, kbw, r0, r1) in enumerate(ranges)
            if bsrc == BSrc.NORM and len(b) > 3 and r0 < r1 and r0 // kbw == 0
        ]  # (the first tile's SMs: every chunk once)
        # 【注】核对：写者们覆盖的 chunk 恰好是 0..kchunks-1。
        writer_chunks = sorted({chunk for sm in writers for chunk in range(ranges[sm][2], ranges[sm][3])})
        assert not writers or writer_chunks == list(range(kchunks)), "the normed rows' writers: every chunk once"

        # 【注】完成计数器的到达数 = nsm（每个 SM 的 epilogue 各到一次，空 range 的 SM 也有一条指令）+ 写者数（写完 normed 行再各到一次）。
        ctr = self.new_counter(self.nsm + len(writers))  # every SM's epilogue, and the normed rows' writers
        for sm, (kb0, kbw, r0, r1) in enumerate(ranges):
            if sm in writers:
                # 【注】写者：置 F_XN，xn = ctr + 1（编码 +1，即写完 normed 行后给 ctr 加一）。下一个两阶段 op 等 ctr 完成时 normed 行必然已写好。
                instr_flags, xn_ctr = flags | F_XN, ctr + 1  # (its workers count on ctr once its rows are written)
            elif is_two_phase and xn:
                # 【注】两阶段 op 且 xn=True：置 F_XN 表示第一阶段从 b[0] 拷 normed 行；xn 字段填 0。
                instr_flags, xn_ctr = flags | F_XN, 0
            else:
                instr_flags, xn_ctr = flags, 0
            # 【注】字段顺序：op, desc, dep, done=ctr, r0, r1, kb0, kbw, tile=sm, aux, flags, xn, slot。
            instr = INSTR.pack(Op.GEMV, desc, dep, ctr, r0, r1, kb0, kbw, sm, aux, instr_flags, xn_ctr, slot_of[sm])
            self.sm_instrs[sm].append(instr)

        return ctr

    # 【注】add_prep：每个 SM 一条 OP_PREP（tile = sm，kernel 里 tile == 0 的 SM 负责清零平方和的下一 parity 半区）；无依赖、不计数。
    def add_prep(self) -> None:
        """OP_PREP on every SM: the step's ids and layer 0's input norm (SM 0 also zeroes the next launch's sums)."""
        for sm in range(self.nsm):
            self.sm_instrs[sm].append(INSTR.pack(Op.PREP, 0, NO_CTR, NO_CTR, 0, 0, 0, 0, sm, 0, 0, 0, 0))

    # 【注】add_attention：一层的滑动窗口 attention。item 数 = NKVH x n_splits（part_o.shape[1] = NKVH），第 i 个 item 放在 SM i 上，
    # 【注】每个 item 处理一个 KV head 的 32 个 query 行对其中一段 key 的 attention，输出未归一化的 (O, m, l)，
    # 【注】同一 head 最后完成的 item 把各段合并写到 out。参数：q / kvq 输出（rope 后的 q 与 k|v 行）、sums（qkv op 的 fp32 和）、
    # 【注】q_norm / k_norm 权重、cache（本层 draft KV cache）、part_o / part_ml / head_ctr（分片中间结果与计数）、scale_log2 = softmax scale * log2(e)。
    def add_attention(
        self,
        *,
        q: torch.Tensor,
        kvq: torch.Tensor,
        sums: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        cache: torch.Tensor,
        part_o: torch.Tensor,
        part_ml: torch.Tensor,
        out: torch.Tensor,
        head_ctr: torch.Tensor,
        n_splits: int,
        layer: int,
        scale_log2: float,
        dep: int,
    ) -> int:
        """OP_ATTN: KV heads x n_splits items, one per SM, on the qkv op's sums [2][QKV_SLOTS][tiles][NB][128] (E_QKV);
        returns the counter of the items' merges."""
        # 【注】需要 n_items <= nsm（proposal.py 里 n_splits = nsm // NKVH 保证）。
        n_items = part_o.shape[1] * n_splits
        self.keep += [q, kvq, sums, q_norm, k_norm, cache, part_o, part_ml, out, head_ctr]
        done_ctr = self.new_counter(n_items)  # (a head's items wait for each other: they merge its rows)
        self.descs.append(
            # 【注】按 ATTN 格式打包；sums.shape[2] 是 qkv 的 M tile 数（48 = 32 个 q head + 8 个 k head + 8 个 v head）。
            ATTN.pack(
                q.data_ptr(), kvq.data_ptr(), sums.data_ptr(), cache.data_ptr(), part_o.data_ptr(), part_ml.data_ptr(),
                out.data_ptr(), head_ctr.data_ptr(), n_splits, layer, scale_log2, sums.shape[2],
                q_norm.data_ptr(), k_norm.data_ptr(),
            )
        )  # fmt: skip

        desc = len(self.descs) - 1
        for i in range(n_items):
            # 【注】item i：r0 = i, r1 = i + 1，tile = i；等 qkv 完成（dep），完成时给 done_ctr 加一。
            self.sm_instrs[i].append(INSTR.pack(Op.ATTN, desc, dep, done_ctr, i, i + 1, 0, 0, i, 0, 0, 0, 0))

        return done_ctr

    # 【注】add_quant：LM head 的 B 要整块量化成 NVFP4。B 有 QB 行 x K / 16 个 block，共 QB * K / 16 个 (行, block) 对，平均分给所有 SM；
    # 【注】b = [x, 平方和, final norm 权重]（同 B_FINAL 的输入），e[1] = 镜像（全局内存，布局与 smem B 缓冲一致，LM head 的 B_FP4 直接整块拷）。
    def add_quant(self, *, K: int, b: list, image: torch.Tensor, gs: float, dep: int) -> int:
        """OP_QUANT on every SM: a share of the (row, 16-value block) pairs of the LM head's NVFP4 B operand into its
        image (the B buffer's layout, global memory); returns the counter of the shares."""
        self.keep += [image] + [tensor for tensor in b if isinstance(tensor, torch.Tensor)]
        b_ptrs = [self.ptr(tensor) for tensor in b] + [0] * (self.DESC_PTRS - len(b))
        e_ptrs = [0, image.data_ptr()] + [0] * self.IMAGE_E_PAD
        # 【注】复用 GEMV 描述符格式，但没有权重：tmap / sf / acc / tile_ctr / tile_parts 都是 0，rows / mtiles / kchunks = 0，bsrc = FP4。
        self.descs.append(
            GEMV.pack(
                0, 0, 0, 0, 0, *b_ptrs, *e_ptrs,
                K, 0, 0, 0, KIND_NVFP4, QB, 0, BSrc.FP4, Epi.BF16, 0, QB, 0,
                1.0, gs, 0, 0, 0, 0, 0, 0, 0, 0,
            )
        )  # fmt: skip
        desc = len(self.descs) - 1

        blocks = QB * (K // FP4_BLK)
        done_ctr = self.new_counter(self.nsm)
        for sm in range(self.nsm):
            # 【注】SM sm 的份额 [blocks * sm / nsm, blocks * (sm + 1) / nsm)。
            r0, r1 = blocks * sm // self.nsm, blocks * (sm + 1) // self.nsm
            self.sm_instrs[sm].append(INSTR.pack(Op.QUANT, desc, dep, done_ctr, r0, r1, 0, 0, sm, 0, 0, 0, 0))

        return done_ctr

    # 【注】add_select：只在 SM 0 上的最后一条指令。依赖 LM head（dep：各 SM 的 top-16 列表齐了）和 sel_proj（dep2：hsel 齐了）。
    # 【注】输入 part = 各 SM 的列表 int64 [nsm][NSTEP][TOPK]；输出候选 cand、unary 分数、scores[s][p][c]，以及 StepArgs 指向的 draft token / logits。
    def add_select(
        self,
        *,
        part: torch.Tensor,
        cand: torch.Tensor,
        unary: torch.Tensor,
        hsel: torch.Tensor,
        scores: torch.Tensor,
        n_part: int,
        dep: int,
        dep2: int,
    ) -> None:
        """OP_SELECT on SM 0: the candidates' merge, the selector's scores, the walk and the proposal's outputs."""
        # the SMs' lists from the ring's start, reaching into the B buffer below the selector's scratch
        # 【注】各 SM 的列表要整体读进 smem：从 ring 起点开始，可以一直铺到 B 缓冲里 selector scratch 之前，所以总字节 <= ring + SEL_SS_OFF。
        ring_bytes = torch.ops.pear_deploy_blackwell_nvfp4_draft.sizes()[SizesField.RING_BYTES]
        assert part.numel() * part.element_size() <= ring_bytes + SEL_SS_OFF, "the lists' smem"
        assert n_part <= 32 * HEADS_PER_LANE, "the merge's list heads per lane"

        self.keep += [part, cand, unary, hsel, scores]
        self.descs.append(
            SELECT.pack(part.data_ptr(), cand.data_ptr(), unary.data_ptr(), hsel.data_ptr(), scores.data_ptr(), n_part)
        )
        desc = len(self.descs) - 1
        # 【注】aux = dep2 + 1；done = NO_CTR（没有后续 op 等它）。
        self.sm_instrs[0].append(INSTR.pack(Op.SELECT, desc, dep, NO_CTR, 0, 0, 0, 0, 0, dep2 + 1, 0, 0, 0))

    # 【注】finalize：先用 sizes() 核对四个 struct 的字节大小，然后把各 SM 的指令按 SM 顺序拼接成一个大数组，sm_off[sm] .. sm_off[sm + 1] 是 SM sm 的范围。
    # 【注】counters 只在这里清零一次：kernel 的等待目标是 (epoch + 1) * ctr_count，epoch 每次 launch 加一，所以计数器无需在 launch 间重置。
    # 【注】epoch：[0] = 当前 epoch，[1] = 已读取它的 CTA 数（CTA 0 等所有 CTA 读完后推进 epoch）。progress：[nsm][NROLE] 诊断用。
    def finalize(self) -> dict:
        """The schedule's device tensors."""
        sizes = torch.ops.pear_deploy_blackwell_nvfp4_draft.sizes()
        assert sizes[:2] == [INSTR.size, DESC_SIZE] and sizes[SizesField.DK_ARGS_BYTES] == 8 * ARGS_WORDS, sizes
        assert (
            sizes[SizesField.STEP_ARGS_BYTES] == 8 * STEP_WORDS and sizes[SizesField.TABLES_BYTES] == 8 * TABLE_WORDS
        ), sizes

        instrs, offsets = [], [0]
        for sm_list in self.sm_instrs:
            instrs.extend(sm_list)
            offsets.append(len(instrs))

        return {
            "instrs": torch.frombuffer(bytearray(b"".join(instrs)), dtype=torch.uint8).to(self.device),
            "sm_off": torch.tensor(offsets, dtype=torch.int32).to(self.device),
            "descs": torch.frombuffer(bytearray(b"".join(self.descs)), dtype=torch.uint8).to(self.device),
            "counters": torch.zeros(len(self.ctr_count), dtype=torch.int32, device=self.device),
            "ctr_count": torch.tensor(self.ctr_count, dtype=torch.int32).to(self.device),
            "epoch": torch.zeros(2, dtype=torch.int32, device=self.device),
            "progress": torch.zeros(self.nsm, NROLE, dtype=torch.int32, device=self.device),
        }

    # 【注】relocated：融合模式用。target megakernel 的指令列表里 draft 的 op 码占一个独立区间（DecodeStep.DRAFT_OP_BASE = 32，
    # 【注】对应 megakernel.cu 的 DK_OP_BASE），这里把每条指令的 op 加上 op_base，其余字段不变（desc / 计数器仍是 draft 自己的）。
    def relocated(self, op_base: int) -> list[list[bytes]]:
        """The per-SM instruction lists with their op codes from op_base (the draft's range in a host step's lists)."""
        lists = []
        for sm_list in self.sm_instrs:
            fields = [INSTR.unpack(instr) for instr in sm_list]
            lists.append([INSTR.pack(instr_fields[0] + op_base, *instr_fields[1:]) for instr_fields in fields])
        return lists

    # 【注】pieces：小 op 的切分。divmod：每个 tile 分 tile_sms 个 SM，前 extra_tiles 个 tile 多一个；若每 tile 的 SM 数已达 max_parts，
    # 【注】就固定为 max_parts、不再多分。返回的 range 统一用 kb0 = 0、kbw = kchunks，stage 编号 = tile * kchunks + chunk。
    def pieces(
        self, mtiles: int, kchunks: int, max_chunks: int, max_parts: int
    ) -> list[tuple[int, int, int, int]] | None:
        """Per SM (0, kchunks, r0, r1): one K range of one tile, a tile's chunks over at most max_parts SMs (the SMs
        left: empty ranges); None when the tiles outnumber the SMs or a range's B tiles do not fit."""
        tile_sms, extra_tiles = divmod(self.nsm, mtiles)
        if tile_sms >= max_parts:
            tile_sms, extra_tiles = max_parts, 0
        # 【注】tile 比 SM 多（tile_sms == 0），或每段的 chunk 数超过 max_chunks（B 缓冲放不下），pieces 不适用。
        if tile_sms == 0 or -(-kchunks // tile_sms) > max_chunks:
            return None

        ranges = []
        for mt in range(mtiles):
            # 【注】tile mt 分给 k 个 SM，第 i 个 SM 拿 chunk [kchunks * i / k, kchunks * (i + 1) / k)，加上 tile 偏移 mt * kchunks。
            k = tile_sms + (mt < extra_tiles)
            ranges += [
                (0, kchunks, mt * kchunks + kchunks * i // k, mt * kchunks + kchunks * (i + 1) // k) for i in range(k)
            ]
        # 【注】剩下的 SM 给空 range（r0 = r1 = 0）：它们也有一条指令，只为给完成计数器计一次数。
        return ranges + [(0, kchunks, 0, 0)] * (self.nsm - len(ranges))

    # 【注】bands：大 op 的切分。band 数取 SM 数的最小约数，使每个 band 的 chunk 数 <= max_chunks；各 band 的 chunk 范围由 edges 等分。
    def bands(self, mtiles: int, kchunks: int, max_chunks: int) -> list[tuple[int, int, int, int]]:
        """Per SM (kb0, kbw, r0, r1): its band's chunks [kb0, kb0 + kbw) and its range of the band's (M tile, chunk)
        stages, in the fewest bands (a divisor of the SM count) of at most max_chunks chunks."""
        n_bands = next(
            divisor
            for divisor in range(1, self.nsm + 1)
            if self.nsm % divisor == 0 and -(-kchunks // divisor) <= max_chunks
        )
        edges = [kchunks * band // n_bands for band in range(n_bands + 1)]

        # each band's SMs in proportion to its chunks, by largest remainders, so that the SMs of wide and narrow bands
        # stream about as many stages each
        # 【注】按 chunk 数比例给每个 band 分 SM：先取整，剩下的 SM 按小数部分从大到小补（最大余数法），保证总数正好是 nsm。
        ideal_sms = [self.nsm * (edges[band + 1] - edges[band]) / kchunks for band in range(n_bands)]
        sms = [int(x) for x in ideal_sms]
        for band in sorted(range(n_bands), key=lambda i: ideal_sms[i] - sms[i], reverse=True)[: self.nsm - sum(sms)]:
            sms[band] += 1

        ranges = []
        for band in range(n_bands):
            kb0, kbw, band_sms = edges[band], edges[band + 1] - edges[band], sms[band]
            # 【注】band 内共 mtiles * kbw 个 stage，第 sm 个 SM 的起点 = total * sm / band_sms（再吸附），最后一个切点是 total。
            total = mtiles * kbw
            # a boundary within SNAP stages of a tile's moves onto it: a segment that short costs a whole reduction
            cuts = [self.snap(total * sm // band_sms, kbw) for sm in range(band_sms)] + [total]
            ranges += [(kb0, kbw, cuts[sm], cuts[sm + 1]) for sm in range(band_sms)]
        assert len(ranges) == self.nsm

        return ranges

    # 【注】snap：stage 离所在 tile 起点 <= SNAP 就挪到起点，离下一个 tile 起点 <= SNAP 就挪到那里，否则不动。
    @classmethod
    def snap(cls, stage: int, kbw: int) -> int:
        """A stream-K boundary moved onto the nearest tile boundary when within SNAP stages of it."""
        tile_start = stage - stage % kbw
        if stage - tile_start <= cls.SNAP:
            return tile_start
        return tile_start + kbw if tile_start + kbw - stage <= cls.SNAP else stage

    # 【注】new_counter：分配一个计数器，每次 launch 需要 count 次到达才算完成；返回其下标（写进 Instr.dep / done）。
    def new_counter(self, count: int) -> int:
        """A counter that `count` arrivals complete per launch."""
        self.ctr_count.append(count)
        return len(self.ctr_count) - 1

    # 【注】LM head 的 NVFP4 B 镜像字节数：QB 行 x K / 2 字节的 e2m1 码 + 两个 scale plane（每个 = K / 256 个 chunk x QB 行 x 16 + 512 字节 slack）。
    @staticmethod
    def fp4_image_bytes(K: int) -> int:
        """The LM head's NVFP4 B operand image (csrc fp4_image_bytes): its codes, its scales' two planes."""
        return QB * (K // 2) + 2 * ((K // CHUNK_K) * QB * SFB_ROW + SFB_SLACK)

    # 【注】ptr：张量取 data_ptr()，整数原样返回，None / 0 记为 0（kernel 里的空指针）。
    @staticmethod
    def ptr(tensor_or_address: torch.Tensor | int | None) -> int:
        """A tensor's device address, or the address given (0 for none)."""
        return (
            tensor_or_address.data_ptr() if isinstance(tensor_or_address, torch.Tensor) else int(tensor_or_address or 0)
        )


# 【注】ArgBlocks：拼出每次 launch 的参数块。它们都是 CPU int64 张量：独立 launch 时由 dk_run 把 StepArgs / Tables memcpy 进按值传递的
# 【注】kernel 参数 DkArgs；融合时 speculator.py 把整个 DkArgs 拷进一块 device 内存，target megakernel 通过指针读取。
class ArgBlocks:
    """The argument blocks of csrc/dk_layout.cuh (Tables, StepArgs, DkArgs) as CPU int64 tensors."""

    # 【注】tables：模型常量。embed：bf16 [vocab][5120]；cos_sin：bf16 [max_pos][128]（cos | sin，attention 做 rope 时查）；
    # 【注】pred_cb / succ_cb：selector 的前驱 / 后继 codebook bf16 [vocab][256]。
    @staticmethod
    def tables(
        *,
        embed: torch.Tensor,
        cos_sin: torch.Tensor,
        pred_cb: torch.Tensor,
        succ_cb: torch.Tensor,
        vocab: int,
        mask_token: int,
        max_model_len: int,
        kv_block: int,
        window_left: int,
        topk_chunk: int,
        nstep: int,
    ) -> torch.Tensor:
        """Tables: the model's constant tensors the kernel addresses directly, and its sizes."""
        ptr = DraftSchedule.ptr
        # 【注】小端：两个 uint32 打包成一个 int64 时，前一个字段在低 32 位。依次是 (vocab, mask_token), (max_model_len, kv_block),
        # 【注】(window_left, topk_chunk), (max_reqs, nstep)，与 csrc Tables 的字段顺序一致。
        words = [
            ptr(embed), ptr(cos_sin), ptr(pred_cb), ptr(succ_cb), vocab | (mask_token << 32),
            max_model_len | (kv_block << 32), window_left | (topk_chunk << 32), MAX_REQS | (nstep << 32),
        ]  # fmt: skip
        return torch.tensor(words, dtype=torch.int64)

    # 【注】step：每次提议的 StepArgs。aux：target 的 5 层 aux hidden state，各为 bf16 [n_ctx][5120]（行步长 aux_stride，按 bf16 元素计）；
    # 【注】n_ctx：本步 target 处理的 token 数（verify step 时通常 = nstep + 1）；positions 等是 vLLM 的 device 张量；
    # 【注】draft_tokens / draft_logits / cached_cand / sel_scores 是提议的输出（vLLM speculator 的缓冲）；
    # 【注】bonus_row：0 = anchor 取 last_sampled[req]（vLLM 的请求状态）；1 = last_sampled 是本步采样输出的那一行，anchor 是其第 num_sampled - 1 个（融合模式）。
    @staticmethod
    def step(
        *,
        aux: list[torch.Tensor],
        n_ctx: int,
        positions: torch.Tensor,
        num_rejected: torch.Tensor,
        num_sampled: torch.Tensor,
        idx_mapping: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill: torch.Tensor,
        seeds: torch.Tensor,
        temperature: torch.Tensor,
        block_table: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: torch.Tensor,
        cached_cand: torch.Tensor,
        sel_scores: torch.Tensor,
        bonus_row: bool = False,
    ) -> torch.Tensor:
        """StepArgs: the step's vLLM device tensors and the proposal's outputs (aux: the target's aux hidden states)."""
        ptr = DraftSchedule.ptr
        tensors = (positions, num_rejected, num_sampled, idx_mapping, last_sampled, next_prefill, seeds, temperature,
                   block_table, draft_tokens, draft_logits, cached_cand, sel_scores)  # fmt: skip
        # 【注】前 5 字：aux 指针；第 6 字：低 32 位 = aux[0] 的行步长，高 32 位 = n_ctx。
        words = [ptr(tensor) for tensor in aux] + [(aux[0].stride(0) & 0xFFFFFFFF) | (n_ctx << 32)]
        words += [ptr(tensor) for tensor in tensors]
        # 【注】最后一字：bonus_row（低 32 位），pad = 0。
        words.append(int(bonus_row))
        return ArgBlocks.signed(words)

    # 【注】args：DkArgs 整体（38 个 int64）。schedule 是 finalize() 的结果（融合时 instrs / sm_off 换成 target step 的拼接列表）。
    @staticmethod
    def args(*, schedule: dict, ssq: torch.Tensor, step: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        """DkArgs: the schedule's lists, descriptors, counters, epoch and progress words, the sums of squares, then the
        StepArgs and Tables blocks."""
        ptr = DraftSchedule.ptr
        words = [ptr(schedule[k]) for k in ("instrs", "sm_off", "descs", "counters", "ctr_count", "epoch")]
        # n_ssq (and its padding), then the role stamps' tstamp: null
        # 【注】ssq：平方和缓冲 int64 [n][2][QB]，n_ssq = n（kernel 的 PREP 把每个缓冲下一 parity 的半区清零）；tstamp = 0 关闭计时。
        words += [ptr(ssq), ssq.numel() // (2 * QB), ptr(schedule["progress"]), 0]
        return torch.cat([ArgBlocks.signed(words), step, tab])

    # 【注】signed：Python 整数 >= 2^63（高位为 1 的地址）换成对应的负数，才能装进 torch.int64。
    @staticmethod
    def signed(words: list[int]) -> torch.Tensor:
        """Unsigned 64-bit words as an int64 tensor."""
        return torch.tensor([word - (1 << 64) if word >= 1 << 63 else word for word in words], dtype=torch.int64)
