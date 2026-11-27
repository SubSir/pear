import os

from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    # PEAR_MK_DEBUG_BSENT=1 (debug): the MMA issuer traps on a sentinel in a landed B stage of a validated operand
    CUDA_FLAGS = ("-O3", "-lineinfo") + (("-DMK_DEBUG_BSENT",) if os.environ.get("PEAR_MK_DEBUG_BSENT") == "1" else ())
    LINK_FLAGS = ()
