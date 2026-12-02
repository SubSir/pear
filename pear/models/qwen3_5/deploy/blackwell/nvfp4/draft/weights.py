# 【注】本文件从 vLLM 已加载的模型里收集 draft 提议要读的全部权重（DraftWeights），并负责：
# 【注】  quantized()：把 draft 的各个投影量化成 NVFP4（与 target 相同的格式），gate_up 的行按 kernel 需要的顺序重排；
# 【注】  write_back()：把量化后的值反量化写回 vLLM 的 bf16 权重，让 vLLM 原生 draft 路径与 kernel 用同一套 4-bit 权重。
# 【注】形状注释里的数字是 Qwen3.8-27B 的 DFlash 2 head（与 csrc dk_layout.cuh 一致）。
from dataclasses import dataclass

import torch

from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.quant import Fp4Weight
from pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.schedule import TILE_M


# 【注】DraftLayer：一层 draft decoder 的张量引用（直接指向 vLLM 的参数，不拷贝）。
@dataclass
class DraftLayer:
    """One draft decoder layer's tensors as vLLM holds them (qkv and gate_up stacked)."""

    # 【注】qkv：[(32 + 8 + 8) x 128, 5120] = [6144, 5120]，q 行、k 行、v 行堆叠。
    qkv: torch.Tensor  # bf16 [6144, 5120]
    # 【注】o：[5120, 32 x 128 = 4096]。q_norm / k_norm：每个 head 128 维的 RMSNorm 权重。
    o: torch.Tensor  # bf16 [5120, 4096]
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    # 【注】gate_up：[2 x 17408, 5120]；kernel 需要“配对 tile”顺序，见 row_order。down：[5120, 17408]。in_norm / post_norm：两个子层前的 RMSNorm 权重。
    gate_up: torch.Tensor  # bf16 [34816, 5120]: gate rows, then up rows
    down: torch.Tensor  # bf16 [5120, 17408]
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    # 【注】a_base / m_base：attention / MLP conv 的固定卷积核 bf16 [side 2, tap 2, 5120]；
    # 【注】a_kp / m_kp：kernel projection [2 side x 2 tap x 320 组 = 1280, 5120]，按 token 产生动态的每组系数（加到 base 上）。
    a_base: torch.Tensor  # attention_conv.base_kernel bf16 [2 sides, 2 taps, 5120]
    a_kp: torch.Tensor  # attention_conv.kernel_projection bf16 [1280, 5120]
    m_base: torch.Tensor
    m_kp: torch.Tensor


# 【注】DraftWeights：提议读到的所有张量。
@dataclass
class DraftWeights:
    """Every tensor the proposal reads: the draft's, the target's embedding and NVFP4 LM head, the rotary cache."""

    # 【注】fc：[5120, 5 x 5120]，把 target 5 层的 aux hidden 拼接后投影成 context 行；hidden_norm：fc 输出的 RMSNorm；norm：最后的 final norm。
    fc: torch.Tensor  # bf16 [5120, 25600]
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    # 【注】selector：sel_proj 把 hidden 投到 256 维；pred_cb / succ_cb 是每个 token 的前驱 / 后继 codebook 向量（用于候选之间的打分）。
    sel_proj: torch.Tensor  # bf16 [256, 5120]
    pred_cb: torch.Tensor  # bf16 [vocab, 256]
    succ_cb: torch.Tensor
    # 【注】embed：query block 的输入 embedding（layer 0）；cos_sin：rope 表，每个位置 64 个 cos 后接 64 个 sin（bf16）。
    embed: torch.Tensor  # bf16 [vocab, 5120]
    cos_sin: torch.Tensor  # bf16 [max_pos, 128]
    layers: list[DraftLayer]
    # 【注】target 的 NVFP4 LM head（与 target 共用，不重新量化）：lm_weight 每字节两个 e2m1，K = 5120；
    # 【注】lm_block_scales：每 16 个值一个 e4m3，[vocab, 5120 / 16 = 320]，vLLM 的 swizzle 布局；
    # 【注】lm_alpha：GEMM 的输出缩放；lm_input_global_scale_inv：输入激活的全局 scale（kernel 当乘子用）。
    lm_weight: torch.Tensor  # uint8 [vocab, 2560]: packed e2m1
    lm_block_scales: torch.Tensor  # e4m3 [vocab, 320] in vLLM's swizzled layout
    lm_alpha: float
    lm_input_global_scale_inv: float  # the input global scale (a multiplier)

    # 【注】from_vllm：从 vLLM 的 DFlash2Qwen3ForCausalLM（draft）和 target 语言模型里取张量引用。rope 表取第 0 层的（各层共用）。
    @classmethod
    def from_vllm(cls, draft_model: torch.nn.Module, target_language_model: torch.nn.Module) -> "DraftWeights":
        """The tensors of vLLM's loaded DFlash2Qwen3ForCausalLM and of its target (shared embedding and LM head)."""
        draft = draft_model.model
        lm_head = target_language_model.lm_head

        return cls(
            fc=draft.fc.weight, hidden_norm=draft.hidden_norm.weight, norm=draft.norm.weight,
            sel_proj=draft.candidate_selector.hidden_projection.weight,
            pred_cb=draft.candidate_selector.predecessor_codebook,
            succ_cb=draft.candidate_selector.successor_codebook,
            embed=draft.embed_tokens.weight, cos_sin=draft.layers[0].self_attn.rotary_emb.cos_sin_cache,
            layers=[
                DraftLayer(
                    qkv=layer.self_attn.qkv_proj.weight, o=layer.self_attn.o_proj.weight,
                    q_norm=layer.self_attn.q_norm.weight, k_norm=layer.self_attn.k_norm.weight,
                    gate_up=layer.mlp.gate_up_proj.weight, down=layer.mlp.down_proj.weight,
                    in_norm=layer.input_layernorm.weight, post_norm=layer.post_attention_layernorm.weight,
                    a_base=layer.attention_conv.base_kernel, a_kp=layer.attention_conv.kernel_projection.weight,
                    m_base=layer.mlp_conv.base_kernel, m_kp=layer.mlp_conv.kernel_projection.weight,
                )
                for layer in draft.layers
            ],
            lm_weight=lm_head.weight, lm_block_scales=lm_head.weight_scale, lm_alpha=float(lm_head.alpha),
            lm_input_global_scale_inv=float(lm_head.input_global_scale_inv),
        )  # fmt: skip

    # 【注】quantized：每个投影（按 row_order 重排后）量化一次，返回 {名字: Fp4Weight}；名字形如 "fc"、"sel_proj"、"L{i}.qkv"。
    def quantized(self) -> dict[str, Fp4Weight]:
        """Every projection in NVFP4 (the target's format), quantized once, rows in the kernel's order."""
        fp4_weights = {}
        for name, weight in self.projections().items():
            order = self.row_order(name, weight)
            fp4_weights[name] = Fp4Weight.quantize(weight if order is None else weight[order])

        return fp4_weights

    # 【注】write_back：原地把 vLLM 的 bf16 权重换成 4-bit 值的精确 bf16 表示；gate_up 先按 row_order 把行放回 vLLM 的顺序。
    def write_back(self, fp4_weights: dict[str, Fp4Weight]) -> None:
        """The projections replaced in place by their 4-bit values (vLLM's own draft paths run the same weights)."""
        for name, weight in self.projections().items():
            values = fp4_weights[name].dequantize()
            order = self.row_order(name, weight)
            if order is None:
                weight.copy_(values)
            else:
                weight[order] = values

    # 【注】projections：需要量化的投影（bf16 [rows, K]）。LM head 不在其中：它本来就是 target 的 NVFP4。
    def projections(self) -> dict[str, torch.Tensor]:
        """The draft's projections by name (bf16 [rows, K]): the ones its 4-bit form quantizes."""
        projections = {"fc": self.fc, "sel_proj": self.sel_proj}
        for i, layer in enumerate(self.layers):
            projections |= {
                f"L{i}.{name}": getattr(layer, name) for name in ("a_kp", "qkv", "o", "m_kp", "gate_up", "down")
            }

        return projections

    # 【注】row_order：返回一个下标张量 order，使 weight[order] 的第 j 行 = kernel 第 j 行要的 vLLM 行；只有 gate_up 需要重排。
    @staticmethod
    def row_order(name: str, weight: torch.Tensor) -> torch.Tensor | None:
        """The kernel's row order of a projection (gate_up: the paired tiles of draft/csrc's E_SILU), None for
        vLLM's."""
        if not name.endswith("gate_up"):
            return None

        # each M tile holds TILE_M / 2 gate rows, then the up rows of the same outputs
        # 【注】vLLM 的 gate_up 是前 17408 行 gate、后 17408 行 up。kernel 第 j 行所在 tile = j // 128，tile 内行号 row = j % 128。
        num_gate_rows = weight.shape[0] // 2
        j = torch.arange(weight.shape[0], device=weight.device)
        tile, row = j // TILE_M, j % TILE_M
        # 【注】该 tile 对应的输出通道 = tile * 64 + row % 64：tile 内前 64 行取这些通道的 gate，后 64 行取同样通道的 up（vLLM 行号 + 17408）。
        # 【注】例：tile 0 = gate 0..63 + up 0..63，tile 1 = gate 64..127 + up 64..127。E_SILU 的收尾者因此能在一个 tile 内直接算 silu(gate) * up。
        gate_row = tile * (TILE_M // 2) + row % (TILE_M // 2)

        return torch.where(row < TILE_M // 2, gate_row, num_gate_rows + gate_row)
