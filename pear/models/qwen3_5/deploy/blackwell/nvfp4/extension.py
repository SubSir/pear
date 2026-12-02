import os

from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    BUILD_NAME = OP_NAMESPACE + (
        "_b16" if os.environ.get("PEAR_DRAFT_B16") == "1" else ""
    )  # the b16 draft's build apart
    is_loaded = False
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo") + (("-DMK_DRAFT_B16",) if os.environ.get("PEAR_DRAFT_B16") == "1" else ())
    LINK_FLAGS = ()


class BlackwellNvfp4T16Extension(CudaExtension):
    """T = 16 tree-specialized decode megakernel as torch.ops.pear_deploy_blackwell_nvfp4_t16, built at first use.

    Shares all DecodeStep buffers, schedule tensors, and TreeBuf with BlackwellNvfp4Extension while compiling out T <= 8
    paths and enabling 7-layout-verified, bit-exact T = 16 tree optimizations.
    """

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4_t16"
    BUILD_NAME = OP_NAMESPACE + ("_b16" if os.environ.get("PEAR_DRAFT_B16") == "1" else "")
    is_loaded = False
    CUDA_FLAGS = BlackwellNvfp4Extension.CUDA_FLAGS + ("-DMK_OP_NS=pear_deploy_blackwell_nvfp4_t16", "-DMK_T16_ONLY")
    LINK_FLAGS = ()
