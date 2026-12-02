import os

from pear.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of blackwell/nvfp4/csrc/ as torch.ops.pear_deploy_blackwell_nvfp4, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_nvfp4"
    is_loaded = False
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    # PEAR_MK_DEBUG_BSENT=1 (debug): the MMA issuer traps on a sentinel in a landed B stage of a validated operand
    CUDA_FLAGS = (
        ("-O3", "-lineinfo", "-DMK_PARK9")
        + (("-DMK_DEBUG_BSENT",) if os.environ.get("PEAR_MK_DEBUG_BSENT") == "1" else ())
        + (("-DMK_DRAFT_B16",) if os.environ.get("PEAR_DRAFT_B16") == "1" else ())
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
        "-DMK_PURE_RES",
        "-DMK_PRO_RING1",
        "-DMK_RES_FASTLOAD",
        "-DMK_SPLIT_TWIN",
        "-DMK_ATTN_CONTIG_EXACT",
        "-DMK_ATTN_KVW_EARLY",
        "-DMK_ATTN_SINGLE_S",
        "-DMK_ATTN_O_TMA",
        "-DMK_ATTN_COMB_FAST",
        "-DMK_ATTN_QBF16",
        "-DMK_ICACHE_STRIP",
        "-DMK_KV_INIT",
        "-DMK_DRAFT_RING7",
        "-DMK_DRAFT_NOOUT",
        "-DMK_DRAFT_NOOUT_ALL",
        "-DFIN_PC16_VAL=2",
        "-DREG_LO_VAL=64",
        "-DREG_EPI_VAL=144",
        "-DREG_HI_VAL=152",
        "-DSHARED_B_REPOLL_NS_VAL=384",
        "-DMK_GDN_OPT",
        "-DMK_GDN_KH",
        "-DMK_OUTLINE",
        "-DMK_ZERO_SKIP",
        "-DMK_GDN_FAST",
        "-DMK_SILU_XCHG",
        "-DMK_GDN_NOSPILL",
        "-DMK_FACTORS_W0",
        "-DMK_KH_V2",
    )
    LINK_FLAGS = ()
