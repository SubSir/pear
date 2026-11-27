"""Test of the N = 16 tree GDN core (nvfp4/csrc/gdn_tree.cuh) through its standalone harness (tree/gdn_tree_test.cu).

Outputs of every node and the state after a committed root path against an fp64 reference that runs the delta rule's
recurrence along each node's root path; chains T = 1..16, random 16-node trees; the chain at T <= 8 bitwise against
gdn_t.cuh's T <= 8 core; per-item timings (clock64 in the CTA) and the kernel's time (CUDA events, 144 CTAs).

  python tree/test_gdn_tree.py            # on a GPU (sm_100a / sm_103a)
"""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

H, HV, K, V, N = 16, 48, 128, 128, 16
ROOT = Path(__file__).resolve().parent
CSRC = ROOT.parent / "pear/models/qwen3_5/deploy/blackwell/nvfp4/csrc"


def build():
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a"
    return load(
        name="gdn_tree_test",
        sources=[str(ROOT / "gdn_tree_test.cu")],
        extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )


def inputs(gen, T):
    dev = "cuda"
    nrm = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
    k = nrm(torch.randn(N, H, K, generator=gen, device=dev)).bfloat16()
    q = nrm(torch.randn(N, H, K, generator=gen, device=dev)).bfloat16()
    v = torch.randn(N, HV, V, generator=gen, device=dev).bfloat16()
    g = -5 * torch.rand(N, HV, generator=gen, device=dev)
    beta = torch.rand(N, HV, generator=gen, device=dev).clamp_min(1e-3)
    h0 = 0.3 * torch.randn(HV, V, K, generator=gen, device=dev)
    return h0, k, q, v, g, beta


def reference(h0, k, q, v, g, beta, parent, T, path, scale):
    """fp64 delta rule along each node's root path: h <- exp(g) h; h += b (v - h k^) k^; o = h q^ (vLLM's order)."""
    d = torch.float64
    kn = k.to(d) * torch.rsqrt((k.to(d) ** 2).sum(-1, keepdim=True) + 1e-6)
    qn = q.to(d) * torch.rsqrt((q.to(d) ** 2).sum(-1, keepdim=True) + 1e-6) * scale
    rep = HV // H
    states, o = [], torch.zeros(T, HV, V, dtype=d, device=h0.device)
    for t in range(T):
        h = h0.to(d) if parent[t] < 0 else states[parent[t]]
        kt, qt = kn[t].repeat_interleave(rep, 0), qn[t].repeat_interleave(rep, 0)  # [HV][K]
        h = h * torch.exp(g[t].to(d))[:, None, None]
        u = beta[t].to(d)[:, None] * (v[t].to(d) - torch.einsum("hvk,hk->hv", h, kt))
        h = h + u[:, :, None] * kt[:, None, :]
        states.append(h)
        o[t] = torch.einsum("hvk,hk->hv", h, qt)
    last = max(i for i in range(T) if (path >> i) & 1) if path else -1
    return o, (states[last] if last >= 0 else h0.to(d))


def random_tree(gen, T):
    parent = [-1] + [int(torch.randint(0, t, (1,), generator=gen)) for t in range(1, T)]
    leaf = int(torch.randint(0, T, (1,), generator=gen))
    path, n = 0, leaf
    while n >= 0:
        path |= 1 << n
        n = parent[n]
    return parent, path


def run(ext, h0, k, q, v, g, beta, parent, path, T, scale, mode=0, tt=0, iters=1):
    o = torch.zeros(N, HV, V, device="cuda")
    h_out = torch.zeros_like(h0)
    tim = torch.zeros(HV * 3, 2, dtype=torch.int64, device="cuda")
    par = torch.tensor(parent + [-1] * (N - len(parent)), dtype=torch.int8, device="cuda")
    ext.run(h0, k, q, v, g, beta, par, path, T, scale, mode, tt, o, h_out, tim, iters)
    return o, h_out, tim


def err(x, ref):
    a = (x.double() - ref).abs().max().item()
    return a, a / ref.abs().max().item()


def main():
    torch.manual_seed(0)
    ext = build()
    gen = torch.Generator(device="cuda").manual_seed(1234)
    tgen = torch.Generator().manual_seed(4321)  # the trees' shapes
    scale = K**-0.5
    worst = {"o": 0.0, "h": 0.0}

    def check(name, parent, path, T, tt=0):
        h0, k, q, v, g, beta = inputs(gen, T)
        o, h_out, _ = run(ext, h0, k, q, v, g, beta, parent, path, T, scale, tt=tt)
        torch.cuda.synchronize()
        o_ref, h_ref = reference(h0, k, q, v, g, beta, parent, T, path, scale)
        eo, eh = err(o[:T], o_ref), err(h_out, h_ref)
        worst["o"], worst["h"] = max(worst["o"], eo[1]), max(worst["h"], eh[1])
        line = f"{name:>14}: o max abs {eo[0]:.2e} rel {eo[1]:.2e} | state max abs {eh[0]:.2e} rel {eh[1]:.2e}"
        if T <= 8 and parent == [-1] + list(range(T - 1)):  # gdn_t.cuh's T <= 8 core, bitwise
            o8, _, _ = run(ext, h0, k, q, v, g, beta, parent, path, T, scale, mode=1)
            same = torch.equal(o8[:T], o[:T])
            line += f" | vs gdn_t.cuh: {'bit-exact' if same else 'DIFF max %.2e' % (o8[:T] - o[:T]).abs().max().item()}"
            assert same, line
        print(line)
        assert eo[1] < 1e-4 and eh[1] < 1e-4, line

    for T in range(1, N + 1):  # chains, the whole path committed (and half of it)
        chain = [-1] + list(range(T - 1))
        check(f"chain T={T}", chain, (1 << T) - 1, T)
        check(f"chain T={T} c/2", chain, (1 << (T // 2)) - 1, T)
    for i in range(32):
        parent, path = random_tree(tgen, N)
        check(f"tree {i}", parent, path, N, tt=16 if i % 2 else 0)
    for T in (8, 16):  # the compiled-T instances on a chain
        check(f"chain T={T} tt", [-1] + list(range(T - 1)), (1 << T) - 1, T, tt=T)
    print(f"worst rel error: outputs {worst['o']:.2e}, state {worst['h']:.2e}")

    # timings: clock64 per item (verify core; commit replay), CUDA events over the 144-CTA launch
    khz = ext.clock_khz()
    print(f"timing (SM clock {khz / 1e6:.2f} GHz from the device attribute; 144 CTAs, one item each)")
    cases = [
        ("gdn_t.cuh chain T=8", [-1] + list(range(7)), 0xFF, 8, 1, 8),
        ("tree core chain T=8", [-1] + list(range(7)), 0xFF, 8, 0, 8),
        ("tree core chain T=16", [-1] + list(range(15)), 0xFFFF, 16, 0, 16),
    ]
    parent, path = random_tree(tgen, N)
    cases.append(("tree core tree 16", parent, path, 16, 0, 16))
    for name, parent, path, T, mode, tt in cases:
        h0, k, q, v, g, beta = inputs(gen, T)
        run(ext, h0, k, q, v, g, beta, parent, path, T, scale, mode, tt, iters=20)
        it = 200
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        _, _, tim = run(ext, h0, k, q, v, g, beta, parent, path, T, scale, mode, tt, iters=it)
        e.record()
        torch.cuda.synchronize()
        us = lambda c: c / khz * 1e3  # noqa: E731
        cyc = tim.double()
        print(
            f"{name:>22}: verify core mean {us(cyc[:, 0].mean().item()):.2f} us max {us(cyc[:, 0].max().item()):.2f} us"
            f" | commit replay (c={bin(path).count('1')}) mean {us(cyc[:, 1].mean().item()):.2f} us"
            f" | kernel {s.elapsed_time(e) / it * 1e3:.2f} us (incl. staging from global)"
        )


if __name__ == "__main__":
    main()
