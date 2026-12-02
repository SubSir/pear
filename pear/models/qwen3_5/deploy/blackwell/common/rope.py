# 【注】注意：本文件不计算 rope 的 cos / sin，也不做旋转。它只替换 vLLM 准备 M-RoPE prefill 位置的方式（性能补丁）。
# 【注】draft 自己的 rope 在 kernel 的 attention 里做：查 Tables.cos_sin（bf16 [max_pos][128]，每行 64 个 cos 后接 64 个 sin），
# 【注】按 neox 方式旋转维度对 (d, d + 64)（csrc dk_layout.cuh ROPE_HALF）。
# 【注】背景：Qwen3.5 / 3.8 用 M-RoPE（多维位置：文本时各维相同）。vLLM 的 RopeState 为每个新请求算出 [num_dims, prompt 长度] 的位置，
# 【注】原实现把每个位置变成 Python int 列表再拼回张量，长 prompt 时很慢；这里改用 int32 numpy 数组，
# 【注】再调用 vLLM 自己的 staged-write Triton kernel 写进同一个缓冲，写入的行和内容与原实现相同。
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.mm.rope import RopeState

if TYPE_CHECKING:  # annotations only
    import torch
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor


# 【注】RopeStaging：只有 install() 和 write() 两个类级函数，不实例化。
class RopeStaging:
    """vLLM's M-RoPE prefill positions of a new request (RopeState) staged as int32 arrays and written by vLLM's own
    staged-write kernel with the same rows and contents."""

    # 【注】vLLM 的 _apply_write_kernel 每个 program 一次处理的元素数（与 StagedWriteTensor.apply_write 用的一致）。
    WRITE_BLOCK = 1024  # vLLM's StagedWriteTensor.apply_write: _apply_write_kernel's BLOCK_SIZE

    # 【注】install：保存 RopeState 原来的 __init__ 和 apply_staged_writes，换成下面三个函数。
    @classmethod
    def install(cls) -> None:
        """Replace RopeState's prefill-position staging and its apply."""
        vllm_init = RopeState.__init__
        vllm_apply = RopeState.apply_staged_writes

        # 【注】原 __init__ 之后，加一个自己的待写列表：每项 (prefill_positions 的行号, int32 数组)。
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            vllm_init(self, *args, **kwargs)
            self.pear_staged_writes = []  # the staged (row, int32 positions) writes

        # 【注】替换 init_prefill_positions：调模型的接口算出位置（M-RoPE 还会得到 delta，写进 prefill_delta），与 vLLM 原逻辑相同；
        # 【注】差别只在暂存方式。
        def init_prefill_positions(
            self, req_idx: int, model: torch.nn.Module, prefill_token_ids: list[int], mm_features: list
        ) -> None:
            if self.has_delta:
                positions, delta = model.get_mrope_input_positions(prefill_token_ids, mm_features)
                self.prefill_delta.np[req_idx] = delta
            else:
                positions = model.get_xdrope_input_positions(prefill_token_ids, mm_features)

            # one int32 array per row (vLLM's path makes every position a Python int, num_dims per prompt token, and
            # converts them back into a tensor)
            rows = np.asarray(positions).astype(np.int32)  # [num_dims, length]
            # 【注】prefill_positions 的形状是 [max_num_reqs * num_dims, max_model_len]：请求 req_idx 的第 i 维占第 num_dims * req_idx + i 行。
            for i in range(self.num_dims):
                self.pear_staged_writes.append((self.num_dims * req_idx + i, rows[i]))

        # 【注】替换 apply_staged_writes：先让 vLLM 已用列表暂存的写入生效（保持暂存顺序），再写自己的数组，最后照常调用原函数
        # 【注】（原函数会再调一次 apply_write（已无待写则直接返回）并在有 delta 时同步 prefill_delta）。
        def apply_staged_writes(self) -> None:
            if self.pear_staged_writes:
                self.prefill_positions.apply_write()  # any list-staged writes first, in staging order
                cls.write(self.prefill_positions, self.pear_staged_writes)
                self.pear_staged_writes.clear()
            vllm_apply(self)

        RopeState.__init__ = __init__
        RopeState.init_prefill_positions = init_prefill_positions
        RopeState.apply_staged_writes = apply_staged_writes

    # 【注】write：一次性提交多行写入。每行一个 program：write_indices = 目标行号，write_starts = 起始列（都从 0 开始），
    # 【注】write_cu_lens = 各行内容长度的前缀和（kernel 用它在拼接后的 contents 里切出每行），contents = 所有行拼接后拷到 device 的张量。
    @staticmethod
    def write(staged_tensor: StagedWriteTensor, staged_writes: list[tuple[int, np.ndarray]]) -> None:
        """StagedWriteTensor.apply_write of the staged rows (each from column 0), their contents one array."""
        num_writes = len(staged_writes)
        # 【注】copy_to_uva：把小数组写进 vLLM 的 UVA 缓冲（GPU 可直接访问的锁页主机内存），返回可传给 kernel 的张量。
        indices = staged_tensor.write_indices.copy_to_uva(np.array([row for row, _ in staged_writes], dtype=np.int32))
        starts = staged_tensor.write_starts.copy_to_uva(np.zeros(num_writes, dtype=np.int32))
        cu_lens = staged_tensor.write_cu_lens.copy_to_uva(
            np.cumsum([len(positions) for _, positions in staged_writes]).astype(np.int32)
        )
        # 【注】async_tensor_h2d：把拼接后的位置数组异步拷到 device，dtype 与目标张量一致（int32）。
        contents = async_tensor_h2d(
            np.concatenate([positions for _, positions in staged_writes]),
            device=staged_tensor.device,
            dtype=staged_tensor.dtype,
        )

        # 【注】发起 vLLM 的 Triton kernel：grid = (行数,)，参数顺序同 StagedWriteTensor.apply_write；MULTI_GROUP=False 表示只写这一个张量。
        buffer_utils._apply_write_kernel[(num_writes,)](
            staged_tensor.gpu,
            staged_tensor.gpu.stride(0),
            indices,
            starts,
            contents,
            cu_lens,
            None,
            BLOCK_SIZE=RopeStaging.WRITE_BLOCK,
            MULTI_GROUP=False,
        )
