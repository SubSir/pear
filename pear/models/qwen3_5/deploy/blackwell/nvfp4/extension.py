# 【注】本文件只做一件事：把 nvfp4/csrc/ 下的 CUDA 源码（megakernel.cu 及其 include 的 .cuh）编译成 PyTorch 扩展，
# 【注】注册为 torch.ops.pear_deploy_blackwell_nvfp4.* 这组算子。真正的编译 / 加载逻辑在父类 CudaExtension
# 【注】（pear/models/qwen3_5/cuda_extension.py）：它在第一次 load() 时用 torch.utils.cpp_extension.load 现场编译，
# 【注】目标架构取当前 GPU 的 "major.minor"+"a"（如 GB300 上是 10.3a），编译结果缓存在 TORCH_EXTENSIONS_DIR。
from pear.models.qwen3_5.cuda_extension import CudaExtension


# 【注】BlackwellNvfp4Extension：NVFP4/FP8 checkpoint 那一版解码 megakernel 的扩展描述。
# 【注】它没有任何方法，只用类属性告诉父类：算子命名空间叫什么、nvcc / 链接器用什么参数。
# 【注】加载后可用的算子（见 megakernel.cu 末尾的 TORCH_LIBRARY）：
# 【注】run（启动一次 megakernel，即一步 verify/decode）、make_tmap（为权重矩阵造 TMA 描述符）、
# 【注】topk_logprobs（runner.py 里 TopKLogProbs 用的 top-k 对数概率 kernel）、wait_flag（host 侧轮询 pinned 标志位）。
# 【注】runner.py 在 vLLM worker 初始化 KV cache 之后调用 BlackwellNvfp4Extension.load()。
class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    # 【注】算子命名空间：Python 侧通过 torch.ops.pear_deploy_blackwell_nvfp4.run(...) 等调用，
    # 【注】必须与 megakernel.cu 里 TORCH_LIBRARY(pear_deploy_blackwell_nvfp4, m) 的名字一致。
    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    # 【注】下面英文注释的意思：故意不加 --use_fast_math。megakernel 要与它替换掉的 vLLM 各个 kernel 在数值上逐位一致，
    # 【注】那些 kernel 用的是特定的 PTX 指令（精确除法 div.full、近似 ex2.approx、近似 rsqrt.approx），
    # 【注】fast math 会把除法等换成别的近似指令，导致结果和 vLLM 的不同。
    # 【注】也不写 -std=c++XX：PyTorch 的 cpp_extension 会自动加上它头文件所需的 C++ 标准。
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    # 【注】nvcc 参数：-O3 优化；-lineinfo 保留源码行号信息（便于 Nsight Compute 等工具把指令映射回源码，不影响性能）。
    CUDA_FLAGS = ("-O3", "-lineinfo")
    # 【注】没有额外的链接参数。
    LINK_FLAGS = ()
