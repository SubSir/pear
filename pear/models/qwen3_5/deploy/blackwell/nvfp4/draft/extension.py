import os

from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4DraftExtension(CudaExtension):
    """The DFlash 2 draft's proposal megakernel of blackwell/nvfp4/draft/csrc/ as
    torch.ops.pear_deploy_blackwell_nvfp4_draft, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4_draft"
    BUILD_NAME = OP_NAMESPACE + (
        "_b16" if os.environ.get("PEAR_DRAFT_B16") == "1" else ""
    )  # the b16 draft's build apart
    # no fast math: the kernel reproduces the lowerings of vLLM's kernels (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo") + (("-DMK_DRAFT_B16",) if os.environ.get("PEAR_DRAFT_B16") == "1" else ())
    LINK_FLAGS = ()
