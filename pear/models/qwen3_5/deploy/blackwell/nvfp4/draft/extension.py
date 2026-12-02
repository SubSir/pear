# 【注】本文件声明 draft megakernel 的 CUDA 扩展：首次使用时用 torch.utils.cpp_extension.load 即时编译 draft/csrc/ 下的 .cu / .cpp，
# 【注】注册成 torch.ops.pear_deploy_blackwell_nvfp4_draft，提供 run（发起一次提议）、make_tmap（编码 TMA 描述符）、sizes（结构体大小）三个 op。
# 【注】编译与加载逻辑在 pear/models/qwen3_5/cuda_extension.py 的 CudaExtension 里；gpu_backend.py 在安装时调用 load()。
from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4DraftExtension(CudaExtension):
    """The DFlash 2 draft's proposal megakernel of blackwell/nvfp4/draft/csrc/ as
    torch.ops.pear_deploy_blackwell_nvfp4_draft, built at first use."""

    # 【注】op 命名空间，也是编译产物的名字。
    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4_draft"
    # no fast math: the kernel reproduces the lowerings of vLLM's kernels (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    # 【注】nvcc 选项：-O3 优化，-lineinfo 保留源码行号（便于 profiler / 调试定位），不加 --use_fast_math。
    CUDA_FLAGS = ("-O3", "-lineinfo")
    # 【注】没有额外的链接选项。
    LINK_FLAGS = ()
