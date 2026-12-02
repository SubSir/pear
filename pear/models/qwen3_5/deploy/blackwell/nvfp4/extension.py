import os

from pear.models.qwen3_5.cuda_extension import CudaExtension

DRAFT_B16 = os.environ.get("PEAR_DRAFT_B16") == "1"  # the draft's block: 16 tokens (else 8)
# the GEMV width (common.cuh B_NT, schedule.py): 16 rows for the tree's and the b16 draft's steps, else the 8 of the b8
# draft's chain, whose build the 16-row one would slow down
B_NT = 16 if DRAFT_B16 or int(os.environ.get("PEAR_TREE", "0")) else 8
B16_FLAGS = ("-DMK_DRAFT_B16",) if DRAFT_B16 else ()


class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    BUILD_NAME = OP_NAMESPACE + ("_b16" if DRAFT_B16 else "_nt8" if B_NT == 8 else "")  # each build apart
    is_loaded = False
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo", *B16_FLAGS) + (("-DMK_B_NT=8",) if B_NT == 8 else ())
    LINK_FLAGS = ()


class BlackwellNvfp4T16Extension(CudaExtension):
    """T = 16 tree-specialized decode megakernel as torch.ops.pear_deploy_blackwell_nvfp4_t16, built at first use.

    Shares all DecodeStep buffers, schedule tensors, and TreeBuf with BlackwellNvfp4Extension while compiling out T <= 8
    paths and enabling 7-layout-verified, bit-exact T = 16 tree optimizations.
    """

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4_t16"
    BUILD_NAME = OP_NAMESPACE + ("_b16" if DRAFT_B16 else "")
    is_loaded = False
    CUDA_FLAGS = (
        "-O3",
        "-lineinfo",
        *B16_FLAGS,
        "-DMK_OP_NS=pear_deploy_blackwell_nvfp4_t16",
        "-DMK_T16_ONLY",
    )  # 16 rows
    LINK_FLAGS = ()
