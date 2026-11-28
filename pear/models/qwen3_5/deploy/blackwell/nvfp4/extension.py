import os

from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    is_loaded = False
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    # PEAR_MK_DEBUG_BSENT=1 (debug): the MMA issuer traps on a sentinel in a landed B stage of a validated operand
    CUDA_FLAGS = ("-O3", "-lineinfo", "-DMK_PARK9") + (
        ("-DMK_DEBUG_BSENT",) if os.environ.get("PEAR_MK_DEBUG_BSENT") == "1" else ()
    )
    LINK_FLAGS = ()


class BlackwellNvfp4T16Extension(CudaExtension):
    """T = 16 tree-specialized decode megakernel as torch.ops.pear_deploy_blackwell_nvfp4_t16, built at first use.

    Shares all DecodeStep buffers, schedule tensors, and TreeBuf with BlackwellNvfp4Extension while compiling out T <= 8
    paths and enabling 7-layout-verified, bit-exact T = 16 tree optimizations.
    """

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4_t16"
    is_loaded = False
    CUDA_FLAGS = BlackwellNvfp4Extension.CUDA_FLAGS + (
        "-DMK_OP_NS=pear_deploy_blackwell_nvfp4_t16",
        "-DMK_T16_ONLY",
        "-DMK_FP8_HEAD",
        "-DMK_GDN_OPT",
        "-DMK_GDN_KH",
        "-DMK_OUTLINE",
        "-DMK_NV_BATCH=8",
        "-DMK_ZERO_SKIP",
        "-DMK_GDN_FAST",
        "-DMK_BI_SKIP_FENCE",
        "-DMK_SILU_XCHG",
        "-DMK_GDN_NOSPILL",
        "-DMK_FACTORS_W0",
        "-DMK_KH_V2",
    )
    LINK_FLAGS = ()
