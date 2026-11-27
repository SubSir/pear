"""Debug-only: the Blackwell NVFP4 megakernel's verify step without vLLM, for edit-measure cycles.

A synthetic model of Qwen3.8-27B's shapes (seeded random NVFP4 / FP8 / bf16 weights in sane ranges, random caches and
states) built through the deploy classes (step.DecodeStep on a stand-in ModelView, no draft), a fixed sequence of
T-token steps at a fixed position from the process's start (the first without a replay record, then replaying the
previous one's): the first launches' logits are compared with a reference another build saved (bit-exact), every
launch is timed with CUDA events (the steady state: from the third).

  PYTHONPATH=<checkout> TORCH_EXTENSIONS_DIR=<own dir> python tree/debug/mk_bench.py --save ref.pt     # the reference
  PYTHONPATH=<checkout> TORCH_EXTENSIONS_DIR=<own dir> python tree/debug/mk_bench.py --compare ref.pt  # a build
(tree/debug/bench.sh on the node: the environment, a JIT cache per build tag)
"""

import argparse
import time
import types

import torch

from pear.models.qwen3_5.deploy.blackwell.nvfp4 import step as S
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension

HIDDEN, INTER, VOCAB, LAYERS = 5120, 17408, 248320, 64
ATT_EVERY = 4  # full attention at layers 3, 7, ..
GDN_KH, GDN_VH, GDN_D = 16, 48, 128
ATT_QH, ATT_KVH, ATT_D = 24, 4, 256
BLOCK = 832  # vLLM's attention block size for this model (mamba page alignment)
AUX = (2, 33, 61)  # the draft's aux layers (any valid ones: only their rows' counter)
POS, MAX_POS = 600, 4096
TAPS = 3 + 7  # the conv state's entries (window + the draft's tokens)


def fp8(g, n, k, dev):
    """Random e4m3 codes of magnitude 2^-3 .. 2^1 (no NaN), as bytes [n, k]."""
    b = torch.randint(0, 256, (n, k), dtype=torch.int32, device=dev, generator=g)
    return ((b & 0x87) | ((4 + (b >> 3) % 5) << 3)).to(torch.uint8)


def nvfp4(g, n, k, dev):
    """Random e2m1 codes [n, k / 2] and e4m3 block scales 0.25 .. 1.75 (vLLM's swizzled layout: any bytes)."""
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.int32, device=dev, generator=g).to(torch.uint8)
    s = torch.randint(0, 256, (n * k // 16,), dtype=torch.int32, device=dev, generator=g)
    s = ((s & 0x07) | ((5 + s % 3) << 3)).to(torch.uint8)
    return w, s


def bf16(g, shape, dev, scale=1.0, offset=0.0):
    return (torch.randn(shape, device=dev, generator=g) * scale + offset).to(torch.bfloat16)


def model_view(dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    lin8 = lambda n, k: S.Fp8Linear(weight=fp8(g, n, k, dev), input_scale=0.05, alpha=0.05 * 0.02)  # noqa: E731

    def lin4(n, k):
        w, s = nvfp4(g, n, k, dev)
        return S.Nvfp4Linear(weight=w, block_scales=s, alpha=1.0 / (672.0 * 70.0), input_global_scale_inv=672.0)

    norm = lambda n: S.Norm(bf16(g, (n,), dev, 0.1), 1e-6)  # noqa: E731
    conv_dim = 2 * GDN_KH * GDN_D + GDN_VH * GDN_D
    n_att = LAYERS // ATT_EVERY
    n_blocks = 16  # vLLM blocks of the request (block table entries 0..15): its kernel blocks, its state slots
    mamba_blocks, kernel_blocks = n_blocks, n_blocks * (BLOCK // S.ATT_PAGE)
    layers = []
    for i in range(LAYERS):
        if i % ATT_EVERY == ATT_EVERY - 1:
            core = S.AttentionCore(
                qkv=lin8(ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D, HIDDEN),
                o_proj=lin8(HIDDEN, ATT_QH * ATT_D),
                q_norm=bf16(g, (ATT_D,), dev, 0.1),
                k_norm=bf16(g, (ATT_D,), dev, 0.1),
                eps=1e-6,
                cos_sin=bf16(g, (MAX_POS, S.ROTARY_DIM), dev, 0.5),
                scale=ATT_D**-0.5,
                kv_cache=bf16(g, (kernel_blocks, ATT_KVH, S.ATT_PAGE, S.ATT_ROW_BYTES // 2), dev, 0.5),
                group=0,
            )
        else:
            core = S.GDNCore(
                in_proj=lin8(conv_dim + GDN_VH * GDN_D, HIDDEN),
                ba_weight=bf16(g, (2 * GDN_VH, HIDDEN), dev, 0.01),
                conv_weight=bf16(g, (conv_dim, 4), dev, 0.3),
                a_log=torch.rand(GDN_VH, device=dev, generator=g) * 2.0,
                dt_bias=bf16(g, (GDN_VH,), dev, 0.5),
                norm=S.Norm(bf16(g, (GDN_D,), dev, 0.1, 1.0), 1e-6),
                out_proj=lin8(HIDDEN, GDN_VH * GDN_D),
                conv_state=bf16(g, (mamba_blocks, TAPS, conv_dim), dev, 0.5),
                ssm_state=(torch.randn(mamba_blocks, GDN_VH, GDN_D, GDN_D, device=dev, generator=g) * 0.05),
                group=1,
                scale=GDN_D**-0.5,
            )
        layers.append(
            S.Layer(
                core=core,
                in_norm=norm(HIDDEN),
                post_norm=norm(HIDDEN),
                gate_up=lin4(2 * INTER, HIDDEN),
                down=lin4(HIDDEN, INTER),
            )
        )
    assert sum(isinstance(layer.core, S.AttentionCore) for layer in layers) == n_att
    block_tables = [torch.arange(n_blocks, dtype=torch.int32, device=dev).view(1, -1) for _ in range(2)]
    return S.ModelView(
        layers=layers,
        embed=bf16(g, (VOCAB, HIDDEN), dev, 0.02),
        final_norm=norm(HIDDEN),
        lm_head=lin4(VOCAB, HIDDEN),
        block_size=BLOCK,
        block_tables=block_tables,
        num_computed=torch.full((1,), POS, dtype=torch.int32, device=dev),
        aux_layers=AUX,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--compare")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    # a tree step of T nodes (a binary tree, node i's parent (i - 1) / 2: depth <= 4 at 16) instead of a chain step
    ap.add_argument("--tree", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    BlackwellNvfp4Extension.load()
    t1 = time.time()
    dev = torch.device("cuda", 0)
    view = model_view(dev)
    draft = types.SimpleNamespace(schedule=types.SimpleNamespace(relocated=lambda base: [[] for _ in range(n_sm)]))
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    step = S.DecodeStep(view, dev, draft)
    t2 = time.time()
    tokens = torch.randint(
        0, VOCAB, (a.T,), dtype=torch.int32, device=dev, generator=torch.Generator(device=dev).manual_seed(1)
    )
    committed = torch.ones(1, dtype=torch.int32, device=dev)  # (the previous block's committed tokens: 1)
    if a.tree:  # (common/csrc/tree.cuh TreeBuf: budget, shape, n, pad, then TreeNode [16] of 12 bytes)
        import numpy as np

        buf = np.zeros(S.TREE_BYTES, dtype=np.uint8)
        buf[:16].view(np.int32)[:] = [a.T, 0, a.T, 0]
        tok = tokens.cpu().numpy()
        mask, depth = [0] * a.T, [0] * a.T
        for i in range(a.T):
            par = (i - 1) // 2 if i else -1
            depth[i] = depth[par] + 1 if i else 0
            mask[i] = (mask[par] if i else 0) | 1 << i
            kids = [c for c in (2 * i + 1, 2 * i + 2) if c < a.T]
            node = buf[16 + 12 * i : 28 + 12 * i]
            node[:4].view(np.int32)[0] = tok[i]
            node[4] = np.uint8(par & 0xFF)
            node[5], node[6], node[7] = depth[i], (i - 1) % 2 if i else 0, len(kids)
            node[8] = kids[0] if kids else 0
            node[10:12].view(np.uint16)[0] = mask[i]
        step.tree.copy_(torch.from_numpy(buf).to(dev))

    # a tree step without OP_BOOK / the in-launch sampler's inputs (step.launch requires them for tree_n): the chain
    # launch's header with the tree words set (SR_TREE = T, SR_TREE_PTR) right before the kernel runs
    if a.tree:
        run_op = torch.ops.pear_deploy_blackwell_nvfp4.run

        def run_tree(*args):
            header = args[10]
            header[S.SR_TREE], header[S.SR_TREE_FLAGS] = a.T, 0
            header[S.SR_TREE_PTR : S.SR_TREE_PTR + 2].view(torch.int64)[0] = step.tree.data_ptr()
            return run_op(*args)

        S.torch.ops.pear_deploy_blackwell_nvfp4.run = run_tree

    def launch(k):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        step.launch(
            token_ptr=tokens.data_ptr(),
            pos=POS,
            mpos=[POS] * 3,
            n_tok=a.T,
            gdnt_first=k == 0,
            gdnt_parity=k & 1,
            committed_ptr=committed.data_ptr(),
        )
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3, step.logits[: a.T].clone()

    # every launch's logits as a 64-bit hash of their bits (the first 4 kept whole)
    mix = torch.randint(
        1, 2**62, (a.T * VOCAB,), dtype=torch.int64, device=dev, generator=torch.Generator(device=dev).manual_seed(2)
    )
    logits, times, hashes = [], [], []
    for k in range(a.iters):
        us, lg = launch(k)
        times.append(us)
        hashes.append(int((lg.view(torch.int16).reshape(-1).to(torch.int64) * mix).sum()))
        if k < 4:
            logits.append(lg)
    t3 = time.time()
    finite = all(bool(torch.isfinite(lg.float()).all()) for lg in logits)
    steady = sorted(times[2:])
    print(
        f"load {t1 - t0:.0f} s, build {t2 - t1:.0f} s, run {t3 - t2:.0f} s; T = {a.T}: step median "
        f"{steady[len(steady) // 2]:.1f} us (min {steady[0]:.1f}), logits finite: {finite}"
    )
    if a.save:
        torch.save({"logits": [lg.cpu() for lg in logits], "hashes": hashes, "T": a.T}, a.save)
        print("saved", a.save)
    if a.compare:
        ref = torch.load(a.compare)
        eq = [torch.equal(lg.cpu().view(torch.int16), r.view(torch.int16)) for lg, r in zip(logits, ref["logits"])]
        n = min(len(hashes), len(ref.get("hashes", [])))
        same = sum(h == r for h, r in zip(hashes[:n], ref.get("hashes", [])[:n], strict=True))
        print(f"identical: {sum(eq)}/{len(eq)}, launches {same}/{n}")


if __name__ == "__main__":
    main()
