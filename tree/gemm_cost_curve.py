"""Cost curve of the target's linear layers vs verify width T (tokens per step) on one GPU, bs1.

Proxy for "what does a wider megakernel GEMV cost": times library GEMMs (FP8 via torch._scaled_mm, NVFP4 via
flashinfer.mm_fp4) at M = T for every linear weight of Qwen3.8-27B as the PEAR NVFP4 checkpoint quantizes it, and
prints the per-step sum next to the HBM floor (weight bytes / measured copy bandwidth).

  python tree/gemm_cost_curve.py --model <Qwen3.8-27B-PEAR-NVFP4 dir> --tokens 8 16 32 64 128
"""

import argparse
import json
import os
from collections import Counter

import torch


def linear_shapes(model_dir):
    """(name kind, N_out, K, format) -> count, from the safetensors index and the quant config."""
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    t = cfg.get("text_config", cfg)
    H, I = t["hidden_size"], t["intermediate_size"]
    kq, vq = t["linear_num_key_heads"] * t["linear_key_head_dim"], t["linear_num_value_heads"] * t["linear_value_head_dim"]
    nq, nkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    fp8 = set()
    for g in cfg["quantization_config"]["config_groups"].values():
        if g["weights"]["num_bits"] == 8:
            fp8.update(x.split("layers.")[1].split(".", 1)[1] for x in g["targets"] if "layers." in x)
    shapes = Counter()
    for lt in t["layer_types"]:
        if lt == "linear_attention":
            mods = {"linear_attn.in_proj_qkv": (2 * kq + vq, H), "linear_attn.in_proj_z": (vq, H),
                    "linear_attn.out_proj": (H, vq)}
        else:
            mods = {"self_attn.q_proj": (2 * nq * hd, H), "self_attn.k_proj": (nkv * hd, H),
                    "self_attn.v_proj": (nkv * hd, H), "self_attn.o_proj": (H, nq * hd)}
        mods.update({"mlp.gate_proj": (I, H), "mlp.up_proj": (I, H), "mlp.down_proj": (H, I)})
        for m, (n, k) in mods.items():
            shapes[(m, n, k, "fp8" if m in fp8 else "nvfp4")] += 1
    shapes[("lm_head", t["vocab_size"], H, "bf16")] += 1
    return shapes


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1e3  # us


def make_op(fmt, M, N, K):
    dev = "cuda"
    if fmt == "bf16":
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        return (lambda: a @ w.t()), N * K * 2
    if fmt == "fp8":
        a = torch.randn(M, K, device=dev).to(torch.float8_e4m3fn)
        w = torch.randn(N, K, device=dev).to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        return (lambda: torch._scaled_mm(a, w.t(), one, one, out_dtype=torch.bfloat16)), N * K
    import flashinfer

    a16 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w16 = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    gs = torch.tensor(1.0, device=dev)
    a4, asf = flashinfer.nvfp4_quantize(a16, gs)
    w4, wsf = flashinfer.nvfp4_quantize(w16, gs)
    alpha = torch.tensor(1.0, device=dev)
    return (lambda: flashinfer.mm_fp4(a4, w4.T, asf, wsf.T, alpha, torch.bfloat16)), N * K // 2 + N * K // 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128])
    a = ap.parse_args()
    shapes = linear_shapes(a.model)
    for k, c in sorted(shapes.items()):
        print("shape", k, "x", c)
    buf = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
    buf2 = torch.empty_like(buf)
    bw = 2 * buf.numel() / (bench(lambda: buf2.copy_(buf), iters=5) * 1e-6)  # bytes/s (read + write)
    del buf, buf2
    print(f"copy bandwidth {bw / 1e12:.2f} TB/s")
    for M in a.tokens:
        total_us, total_bytes, per = 0.0, 0, {}
        for (m, n, k, fmt), cnt in shapes.items():
            fn, nbytes = make_op(fmt, M, n, k)
            us = bench(fn)
            total_us += us * cnt
            total_bytes += nbytes * cnt
            per[f"{m}:{fmt}"] = round(us, 1)
        floor = total_bytes / bw * 1e6
        print(json.dumps({"T": M, "linear_us": round(total_us), "hbm_floor_us": round(floor),
                          "frac_of_floor": round(floor / total_us, 3), "weights_GB": round(total_bytes / 1e9, 2),
                          "per_op_us": per}), flush=True)


if __name__ == "__main__":
    main()
