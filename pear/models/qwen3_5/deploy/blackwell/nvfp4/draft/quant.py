# 【注】本文件在 PyTorch 里实现 draft 投影的 NVFP4 量化 / 反量化（CPU 或 GPU 均可，加载时只跑一次），输出与 target 相同的格式：
# 【注】  每个权重 = e2m1 码对应的值 * e4m3 block scale / 全局 scale；
# 【注】  e2m1：4 位浮点（1 符号 + 2 指数 + 1 尾数），可表示 ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}；
# 【注】  e4m3：8 位浮点（float8_e4m3fn），最大 448，每 16 个权重一个；全局 scale：每个矩阵一个 fp32 标量。
import math
from dataclasses import dataclass

import torch

# 【注】e2m1 最大值 6、e4m3 最大值 448：全局 scale 的选取让最大的 block scale 不超过 448。
E2M1_MAX, E4M3_MAX = 6.0, 448.0  # the largest e2m1 and e4m3 magnitudes
# 【注】NVFP4 的 block 大小：每 16 个权重共享一个 e4m3 scale。
BLOCK = 16  # weights per e4m3 scale
# 【注】vLLM / CUTLASS 的 scale swizzle：一个 atom 覆盖 128 行 x 4 个 block（= 64 个 K 元素），共 512 字节，内部排成 [32][4][4]。
ATOM_ROWS, ATOM_BLOCKS = 128, 4  # vLLM's swizzled scale atom: 128 rows x 4 blocks (512 bytes, [32][4][4])
# e2m1's magnitudes (code = index | sign << 3) and the bounds between neighbours (ties to the even code)
# 【注】E2M1_VALUES[i] 是码 i（低 3 位）的绝对值；第 3 位是符号。E2M1_BOUNDS 是相邻两值的中点，用来做四舍五入。
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# 【注】Fp4Weight：一个投影 [rows, K] 的 NVFP4 形式，kernel 直接读 codes（经 TMA）和 scales。
@dataclass
class Fp4Weight:
    """A projection [rows, K] in NVFP4 (the target's format): weight = e2m1 * scale / global_scale."""

    # 【注】codes：uint8 [rows, K / 2]，字节 = 码[2i] | 码[2i + 1] << 4。scales：swizzle 后的扁平字节，共 rows * K / 16 个。
    # 【注】global_scale：2 的幂，这样反量化 e2m1 * e4m3 / global_scale 在 bf16 里是精确的。
    codes: torch.Tensor  # uint8 [rows, K / 2]: two e2m1 codes per byte, the even K index in the low nibble
    scales: torch.Tensor  # uint8 (e4m3) [rows / 128 * K / 64 * 512]: vLLM's swizzled atoms
    global_scale: float  # a power of two (the dequantized weights are exact in bf16)

    # 【注】quantize：把 bf16 [rows, K] 量化。步骤：全局 scale → 每 block 的 e4m3 scale → 每个值的 e2m1 码 → 打包与 swizzle。
    @classmethod
    def quantize(cls, weight: torch.Tensor) -> "Fp4Weight":
        """The NVFP4 form of weight (bf16 [rows, K]): an e4m3 scale per 16 of amax / 6 (times the global scale), e2m1
        codes of weight * global scale / scale."""
        rows, K = weight.shape
        # 【注】行数要整除 128、K 要整除 64，才能整块放进 swizzle atom。
        assert rows % ATOM_ROWS == 0 and K % (BLOCK * ATOM_BLOCKS) == 0

        # 【注】blocks：fp32 [rows, K / 16, 16]，每 16 个连续 K 元素一组。amax：整个矩阵的最大绝对值。
        blocks = weight.float().view(rows, K // BLOCK, BLOCK)
        amax = float(blocks.abs().amax())
        # 【注】全局 scale = 2^floor(log2(448 * 6 / amax))：不超过 448 * 6 / amax 的最大 2 的幂，保证 block scale = block_amax * gs / 6 <= 448。
        global_scale = 2.0 ** math.floor(math.log2(E4M3_MAX * E2M1_MAX / amax)) if amax > 0 else 1.0
        # 【注】每个 block 的 scale = block 最大绝对值 * gs / 6（让 block 的最大值落在 e2m1 的 6 上），截到 448 后转成 e4m3（有舍入）。
        scales_e4m3 = (blocks.abs().amax(-1) * (global_scale / E2M1_MAX)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        # 【注】取舍入后的 e4m3 实际值，用它（而不是舍入前的值）去缩放权重，保证反量化与量化一致。
        scales_fp32 = scales_e4m3.float()
        # 【注】每个值乘 gs / scale 后落在 [-6, 6] 附近，再取最近的 e2m1 码；scale 为 0（全零 block）时乘 0，码全为 0。
        codes = cls.e2m1_codes(
            blocks * torch.where(scales_fp32 > 0, global_scale / scales_fp32, 0.0).unsqueeze(-1)
        ).view(rows, K)

        # 【注】两个 4 位码装一个字节：偶数 K 下标在低 4 位，奇数在高 4 位。
        code_bytes = codes[:, 0::2] | (codes[:, 1::2] << 4)

        return cls(code_bytes.contiguous(), cls.swizzle(scales_e4m3.view(torch.uint8)), global_scale)

    @property
    def shape(self) -> tuple[int, int]:
        """The weight's [rows, K]."""
        return self.codes.shape[0], 2 * self.codes.shape[1]

    # 【注】dequantize：quantize 的逆，返回 bf16 [rows, K]，在 bf16 里精确（见 global_scale 的说明）。
    def dequantize(self) -> torch.Tensor:
        """The weights in bf16 (exact)."""
        rows, K = self.shape
        # 【注】拆出每个字节的低 / 高 4 位码，转成值后交错拼回 [rows, K / 16, 16]。
        even_codes, odd_codes = self.codes & 15, self.codes >> 4
        values = torch.stack((self.e2m1_values(even_codes), self.e2m1_values(odd_codes)), -1).view(
            rows, K // BLOCK, BLOCK
        )
        # 【注】scales 先还原成 [rows, K / 16] 的行主序，再按 e4m3 解释成 fp32。
        scales = self.unswizzle(self.scales, rows, K // BLOCK).view(torch.float8_e4m3fn).float()

        return (values * (scales / self.global_scale).unsqueeze(-1)).view(rows, K).to(torch.bfloat16)

    # 【注】e2m1_codes：fp32 → e2m1 码（0..15）。bucketize(right=False) 返回落在哪两个边界之间：恰好等于边界时归入较小的值。
    @staticmethod
    def e2m1_codes(x: torch.Tensor) -> torch.Tensor:
        """The e2m1 codes (uint8, 0..15) of fp32 x: nearest value, ties to the even code, saturating at 6."""
        magnitude = x.abs()
        bounds = torch.tensor(E2M1_BOUNDS, device=x.device)
        magnitude_index = torch.bucketize(magnitude, bounds, right=False)  # magnitude <= bound: the lower neighbour
        # 【注】四舍五入到偶数：恰好落在边界上且得到奇数码（尾数位为 1）时改成上面那个偶数码；例如 0.75 → 码 1（0.5）→ 改为码 2（1.0）。
        # a tie that landed on an odd code: the even one above
        odd_tie = (magnitude_index % 2 == 1) & torch.isin(magnitude, bounds)
        magnitude_index = magnitude_index + odd_tie.to(magnitude_index.dtype)

        # 【注】符号放在第 3 位；超过 5.0 的值都落到码 7（6.0），即饱和。
        return (magnitude_index | (torch.signbit(x).to(magnitude_index.dtype) << 3)).to(torch.uint8)

    # 【注】swizzle：[rows, K / 16] 的 scale 排成 vLLM 的 atom 布局。
    @staticmethod
    def swizzle(block_scales: torch.Tensor) -> torch.Tensor:
        """Scales [rows, K / 16] in vLLM's swizzled atoms [rows / 128][K / 64][32][4][4] (flat)."""
        rows, row_blocks = block_scales.shape
        # row = 128a + 32b + c, block = 4d + e
        # 【注】view 成 [a = rows / 128][b = 4][c = 32][d = K / 64][e = 4]，permute 成 [a][d][c][b][e]：
        # 【注】每个 atom（固定 a、d）内是 [32][4][4]，第 c 行、第 b 个 32 行组、第 e 个 block。
        atoms = block_scales.view(rows // ATOM_ROWS, 4, 32, row_blocks // ATOM_BLOCKS, ATOM_BLOCKS)

        return atoms.permute(0, 3, 2, 1, 4).contiguous().view(-1)

    # 【注】e2m1_values：码 → fp32 值（低 3 位查表，第 3 位为符号）。
    @staticmethod
    def e2m1_values(codes: torch.Tensor) -> torch.Tensor:
        """fp32 values of e2m1 codes."""
        magnitude = torch.tensor(E2M1_VALUES, device=codes.device)[(codes & 7).long()]

        return torch.where((codes & 8) != 0, -magnitude, magnitude)

    # 【注】unswizzle：swizzle 的逆，permute(0, 3, 2, 1, 4) 交换的是同两个轴，所以和 swizzle 用同一个 permute。
    @staticmethod
    def unswizzle(swizzled_scales: torch.Tensor, rows: int, row_blocks: int) -> torch.Tensor:
        """swizzle's inverse: [rows, K / 16]."""
        atoms = swizzled_scales.view(rows // ATOM_ROWS, row_blocks // ATOM_BLOCKS, 32, 4, ATOM_BLOCKS)

        return atoms.permute(0, 3, 2, 1, 4).contiguous().view(rows, row_blocks)
