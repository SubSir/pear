# PEAR 解码 megakernel 中文导读

本分支（`megakernel-zh`）只给 upstream 代码加了中文注释，没有改任何代码。
- 所有新注释都以 `【注】` 开头（C/CUDA 是 `// 【注】`，Python 是 `# 【注】`）；没有前缀的英文注释是原作者写的。
- 去掉注释后，每个文件和 upstream/main 逐 token 一致，这一点用脚本检查过。

这篇导读先讲整体，再给阅读顺序。建议先读完本文，再按"阅读顺序"一节去读代码和注释。

---

## 1. 这是什么，为什么要 megakernel

PEAR 部署时，一张 Blackwell GPU（GB300 / B300）一次只服务一个请求，模型是 NVFP4/FP8 量化的 Qwen3.5/3.8-27B，并用投机解码加速。

**普通做法的问题。** 解码一步要依次跑几十层，每层有 norm、若干矩阵乘、注意力或线性注意力、激活等，总共几百个小 kernel。单请求时每个 kernel 的工作量很小，主要时间花在两处：kernel 启动开销和 kernel 之间的空档；每个 kernel 内部的流水还没铺满就结束了。

**megakernel 的做法。** 把整步塞进**一个** kernel：
- 每个 SM 只放一个线程块（CTA），这个 CTA 一直驻留到整步结束，称为 *persistent kernel*（常驻 kernel）。
- 每个 CTA 按一张**事先排好的指令表**，一条条执行"某个 op 在本 SM 上的那一片工作"。
- SM 之间的先后依赖（比如"这一层的矩阵乘全部做完，下一层才能开始"）不靠 kernel 边界，而靠**全局内存里的计数器**：生产者做完就加一，消费者轮询到目标值才开工。

这样整步只启动一次 kernel，权重的读取可以跨层连续流水，GPU 几乎不空闲。

## 2. 背景知识

| 概念 | 在这里的含义 |
|---|---|
| Qwen3.5/3.8 混合结构 | 大部分层是 **Gated DeltaNet（GDN）线性注意力**，用一个固定大小的状态矩阵做递推；其余是普通全注意力（GQA，paged KV cache）。两类层按模型配置交替排列。 |
| NVFP4 | 4 bit 浮点权重，每 16 个值共享一个 FP8 缩放（block scale），外加一个全局缩放。Blackwell 的 tensor core（`tcgen05.mma`）能直接吃这种格式。部分层是 FP8。 |
| 投机解码（DFlash 2） | 小的 draft 模型一次为一个块（8 个位置）提议 7 个 token；target 模型一步把"上一步的最后一个 token 加这 7 个 draft"共 8 行一起算完（verify），再按规则决定接受到第几个。 |
| verify 宽度 T | 一步同时算的 token 行数，upstream 是 `T <= 8`（`NT = 8`）。所以矩阵乘的形状是"权重 × 8 列"，介于 GEMV 和 GEMM 之间，代码里仍叫 GEMV。 |
| vLLM V2 model runner | megakernel 嵌在 vLLM 里运行，替换掉 vLLM 自己的"准备输入、forward、采样、更新状态"这一套流程。vLLM 用异步调度：host 规划下一步时，还不知道上一步的结果。 |

## 3. 一步解码的完整时序

host 侧代码：`nvfp4/runner.py`、`nvfp4/step.py`。设备侧代码：`nvfp4/csrc/megakernel.cu` 及其 include 的文件。

1. vLLM 调 `execute_model`。`runner.py` 先判断这一步能不能交给 megakernel：只有 1 个请求、形状和采样设置都支持。不能的话就退回 vLLM 原生路径，退回前先同步。
2. 能的话，`step.py` 填写这一步的 **step record**：一个 int32 数组，字段名形如 `SR_*`，下标定义在 `common/csrc/step.cuh`，包含位置、token、块表、GDN 状态槽、采样参数等。record 头作为 launch 参数传进 kernel。
3. **一次 launch** 依次做这些事：
   1. `OP_BOOK`（SM 0，最先执行）：在 GPU 上补做上一步的 vLLM 记账（`post_update`：接受了几个 token、最后一个 token 是什么），并直接生成本步的输入。这样 host 不必等上一步的结果。
   2. `OP_EMBED`：查词表，得到嵌入。
   3. 每一层：
      - RMSNorm 并量化成 B 操作数 → `in_proj` 的 GEMV；
      - GDN 层走 `OP_GDNT`；全注意力层走 `OP_ATTN`，再经 `OP_ATTN_COMBINE` 合并；
      - `out_proj` / `o_proj` GEMV 加残差 → `gate_up` GEMV 和 SiLU → `down` GEMV 加残差。
   4. `lm_head` GEMV，得到 T 行 logits。
   5. 投机采样 `SS_A / SS_B / SS_C`：按 vLLM 的拒绝采样规则决定接受到哪个 draft，再重采样或采一个 bonus token。只在 T=1（top-p）时由 kernel 内采样；T=0 交给 vLLM。
   6. （可选）**draft 融合**：在同一次 launch 里接着跑 DFlash 2 draft 模型，提议下一步的 7 个 token。代码在 `nvfp4/draft/csrc/dk_roles.cuh`，op 码从 32 开始（`DK_OP_BASE`）。
   7. `OP_PREV`（最后一个 SM）：把**上一步**的输出写进 host 可见的 pinned 环形缓冲，并置一个 flag。
4. vLLM 的 `get_output` 只需要等这个 flag，不做同步拷贝。

**为什么记账要推迟到下一次 launch 做？** 异步调度下，host 准备第 N+1 步时，第 N 步接受了几个 token 还只在 GPU 上。如果每步自己收尾，要么 host 每步都同步等待，要么另外起几个小 kernel，两者都会让 GPU 出现空档。放进下一次 launch，由 GPU 自己完成，就省掉了这些开销。

**GDN 状态的"推迟提交"。** verify 时 GDN 会把 8 行全吃进状态，但只有被接受的那部分该保留。kernel 的处理方式是：下一步开始时，按上一步接受的 token 数**重放（replay）**一遍，得到正确的起始状态。record 里的 GDN parity 和 committed 指针就是为这件事准备的。详见 `gdn_t.cuh` 文件头的公式和注释。

## 4. kernel 内部的结构

### 4.1 指令表与计数器

- `nvfp4/schedule.py` 在 host 侧把整步"编译"成：
  - 每个 SM 一段 `Instr` 列表，每条 32 字节，格式见 `step.cuh`；
  - 一组 256 字节的**描述符**：`OpDesc`、`AttnDesc`、`GdnTDesc` 等，里面是权重地址、形状、切分范围、依赖的计数器等；
  - 计数器和它们的目标值。
- 计数器**跨 launch 不清零**。等待条件是 `counters[c] >= (epoch + 1) * ctr_count[c]`，每个 launch 结束时 epoch 加一。
- 小量数据的交接还有一种"**验证式**"做法：生产者把数据写成两份，或用哨兵值标记"尚未写入"；消费者轮询数据本身，看到合法值就开工，不必等计数器。

### 4.2 warp 分工（warp specialization）

每个 CTA 有 16 个 warp（512 线程），不同 warp 担任不同角色，并行流水：

| warp | 角色 | 做什么 |
|---|---|---|
| 0–3 | epilogue | 从 TMEM 读出矩阵乘的累加结果，做 split-K 归约、加残差、激活等后处理，写回 |
| 4 | producer | 用 **TMA** 把权重从显存搬进共享内存的**权重环**（6 级，每级 18432 字节） |
| 5 | MMA 发射者 | 发 `tcgen05.mma`，权重作 A（M=128 行），激活作 B（N=8 列），结果累加进 TMEM |
| 6、7 | 辅助 | 各用一个 lane 代发计数器的 release 等 |
| 8–15 | prologue | RMSNorm、把激活量化成 B 操作数、GDN 和注意力的核心计算、采样器 |

`setmaxnreg` 让各 warpgroup 在运行时重新分配寄存器：producer/MMA 几乎不需要寄存器，就把寄存器让给计算重的 prologue。

### 4.3 Blackwell 硬件原语

这些原语的封装都在 `nvfp4/csrc/common.cuh`，注释里逐个讲了。

| 原语 | 作用 |
|---|---|
| TMA（Tensor Memory Accelerator） | 一条指令搬一整块张量，从全局内存到共享内存，由硬件按描述符计算地址 |
| mbarrier | 共享内存里的屏障对象。TMA 搬完会自动"到达"，等待方按**相位奇偶（parity）**等待。权重环的每一级都有"满 / 空"两个 mbarrier |
| tcgen05.mma 与 TMEM | Blackwell 第 5 代 tensor core 指令，累加器放在专用的 Tensor Memory 里，不占寄存器。epilogue 用 `tcgen05.ld` 读出；每个 warp 只能访问 TMEM 的一个 32-lane 象限 |
| SW128 swizzle | 共享内存的地址打乱方式，避免 bank 冲突。TMA 和 MMA 描述符必须对得上 |
| 跨 SM 计数器 | 先 relaxed 轮询，满足后做一次 acquire；生产者 release 加一 |

### 4.4 GEMV 的切分（split-K / stream-K）

- 权重按 128 行一个 **M tile**，K 方向按 128 字节一个 **stage**。
- 一个 tile 的 K 可以切给几个 SM 一起算，每段叫一个 **part**。schedule.py 用代价模型平衡每个 SM 的负载。
- 各 part 的部分和怎么合并有几种方式：有的直接原子加；有的由最后到达的 **finisher** 按固定顺序相加，这样不管哪个 SM 先到，结果都逐位确定。
- **shared B**：一个 GEMV 的 finisher 在收尾时，顺手把下一个 GEMV 要用的 B 操作数（norm 加量化后的激活）准备好，省掉一个阶段。
- **park**：等 B 的时候，先把已经搬到的权重暂存进 TMEM，腾出权重环继续预取。

## 5. 文件地图

下面的路径都相对于 `pear/models/qwen3_5/deploy/blackwell/`。

| 文件 | 内容 |
|---|---|
| `nvfp4/csrc/megakernel.cu` | 主文件：常量、描述符、warp 角色、主循环、各 op 的分派、host 入口 `run` |
| `nvfp4/csrc/common.cuh` | 硬件原语封装（PTX）、计数器、与 Triton 逐位一致的数值函数 |
| `common/csrc/step.cuh` | `Instr` 格式、step record 字段（`SR_*`）、`OP_BOOK` 的输入生成 |
| `nvfp4/csrc/attention.cuh` | 全注意力：paged KV、split-KV、online softmax、combine、gate |
| `nvfp4/csrc/gdn_t.cuh`、`common/csrc/gdn.cuh` | Gated DeltaNet：delta rule 递推、短卷积、重放、gated RMSNorm |
| `common/csrc/spec_sample.cuh` | kernel 内的拒绝采样、top-p、Gumbel 重采样、`OP_PREV` |
| `common/csrc/logprobs.cuh` | top-32 logprobs，采样也复用其中的工具函数 |
| `nvfp4/schedule.py` | 指令表 / 描述符生成器（host 侧的"汇编器"） |
| `nvfp4/step.py` | `DecodeStep`：缓冲区、record 填写、launch |
| `nvfp4/runner.py` | 接入 vLLM V2 runner：何时用 megakernel、异步输出、推迟的记账 |
| `gpu_backend.py`、`nvfp4/extension.py` | 选择后端、JIT 编译 csrc |
| `nvfp4/draft/csrc/*`、`common/csrc/dk_*.cuh` | DFlash 2 draft 的 kernel（GEMV、attention、selector），可独立运行，也可融合进 target 的 launch |
| `nvfp4/draft/*.py` | draft 的 host 侧：权重量化、调度表、提议、接入 vLLM speculator |
| `common/gdn.py`、`common/rope.py` | vLLM 侧 prefill 路径的补丁（不在 megakernel 里） |

## 6. 推荐阅读顺序

1. 本文，然后 `megakernel.cu` 开头约 250 行：常量、warp 角色、描述符。
2. `common.cuh`：先认识 mbarrier、TMA、tcgen05 这些原语。
3. `step.cuh`：`Instr` 和 step record。
4. `schedule.py`：看一步是怎么排成指令表的，可以只看 `add_*` 和 `finalize`。
5. `megakernel.cu` 的主循环和 GEMV 三个角色：producer、MMA、epilogue。
6. 按兴趣选读 `attention.cuh` / `gdn_t.cuh` / `spec_sample.cuh`。
7. host 侧 `step.py` → `runner.py`，把一步的完整时序串起来。
8. 最后读 draft（`nvfp4/draft/`）。

## 7. 术语表

| 术语 | 含义 |
|---|---|
| CTA | 线程块，这里每个 SM 一个 |
| warpgroup | 4 个连续的 warp（128 线程），是 `setmaxnreg` 和 TMEM 访问的单位 |
| stage | 权重环的一级，等于 128 行 × 128 字节的权重加它的缩放（18432 字节） |
| A / B 操作数 | MMA 的两个输入：A 是权重（128 行），B 是激活（8 列） |
| part / finisher | split-K 的一段 / 负责合并部分和的最后一个 part |
| epoch | launch 的序号，计数器目标按它递增，因此不用清零 |
| parity | 双缓冲或 mbarrier 相位的奇偶，用来区分"这一轮"和"上一轮" |
| step record | 每步的 int32 参数数组（`SR_*` 字段） |
| host ring | pinned host 内存里的环形缓冲，用来把输出交给 vLLM |
| replay | GDN 在下一步开头按已接受的 token 重算状态 |
| bonus token | draft 全部被接受时，target 额外采样的那一个 token |

## 8. 注释里指出的"代码现状"

下面这些都在源码里核实过。它们只是代码现状，不影响正确性，读的时候不必纠结：
- step record 的 `SR_RNG` / `SR_SEED`：host 每步都写，kernel 不读。
- `SR_SEQ_LEN` / `SR_NMB` / `SR_MAMBA`：只有枚举定义，没有读写。
- `SR_NZERO`：kernel 会读，但 nvfp4 的 host 端从不写，所以清零 op 实际不清任何块（新块由 vLLM 自己清零）。
- `OP_GDN` / `OP_GDN_QK`：只有枚举，nvfp4 kernel 里没有对应分支（GDN 走 `OP_GDNT`）。
- kernel 内采样只支持 T=1 加 top-p；T=0 由 vLLM 采样。
