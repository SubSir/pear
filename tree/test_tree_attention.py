"""Debug-only: the NVFP4 megakernel's attention instructions (attention.cuh) on random inputs, against a torch reference.

tree/attn_harness.cu runs the real OP_ATTN items (producer, MMA, prologue roles: q/k norm + RoPE, the cache write, the
split flash attention), OP_ATTN_COMBINE and OP_KVC one item per CTA. Checked, at Qwen3.5's shapes (24 query heads, 4 kv
heads of 256, paged bf16 cache of 64- or 32-token kernel blocks, 832-token manager blocks):
  - the step's k, v cache rows (node t's at P + t, rotated at P + depth[t]) against a torch norm + RoPE;
  - the splits' merged output (from po / ml) against a masked softmax attention in float64 (prefix + ancestors);
  - the combine's FP8 o_proj operand against the merge of the kernel's own partials;
  - chain mode (SR_TREE = 0) == a chain-shaped tree, bit for bit; with --base <dir>, == an older checkout's kernel too;
  - OP_KVC: the accepted path's rows moved to P + j, every other row untouched.

  PYTHONPATH=<checkout> python tree/test_tree_attention.py [--base <older checkout's pear/models/qwen3_5/deploy/blackwell>]
"""

import argparse
import math
import os
import random
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HQ, HKV, D, G = 24, 4, 256, 6
KOFF, VOFF, QKV = HQ * 2 * D, HQ * 2 * D + HKV * D, HQ * 2 * D + 2 * HKV * D
MB = 832  # vLLM's attention block (manager block) tokens
SR_FLAGS, SR_POS, SR_MPOS, SR_SEQ_LEN, SR_NMB, SR_NTOK = 0, 4, 5, 8, 9, 15
SR_TREE, SR_TREE_PTR, SR_SS, SS_SLOT = 92, 94, 96, 10
EPS, S_IN = 1e-6, 0.37
MAX_POS = 8192
ROOT = Path(__file__).resolve().parent.parent
BLACKWELL = ROOT / "pear/models/qwen3_5/deploy/blackwell"


def build(name, inc, base=False):
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a"
    return load(
        name=name,
        sources=[str(ROOT / "tree/attn_harness.cu")],
        extra_include_paths=[str(inc)],
        extra_cuda_cflags=["-O3", "-lineinfo"] + (["-DHARNESS_BASE"] if base else []),
        verbose=False,
    )


def tree_random(n, rng, chain=False):
    """Parents of n nodes in BFS order (parents nondecreasing, parent < child)."""
    par = [-1]
    for i in range(1, n):
        lo = max(par[-1], 0)
        par.append(i - 1 if chain else rng.randint(lo, min(i - 1, lo + 2)))
    return par


def tree_arrays(par):
    depth, mask = [], []
    for i, p in enumerate(par):
        depth.append(0 if p < 0 else depth[p] + 1)
        mask.append((1 << i) | (0 if p < 0 else mask[p]))
    return depth, mask


def tree_buf(par, dev):
    depth, mask = tree_arrays(par)
    b = bytearray(2256)
    b[8:12] = len(par).to_bytes(4, "little")
    for i, p in enumerate(par):
        o = 16 + 12 * i
        b[o + 4] = p & 0xFF
        b[o + 5] = depth[i]
        b[o + 10 : o + 12] = mask[i].to_bytes(2, "little")
    return torch.frombuffer(b, dtype=torch.uint8).clone().to(dev)


def cos_sin_table(dev):
    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    f = torch.arange(MAX_POS, dtype=torch.float64)[:, None] * inv[None]
    return torch.cat([f.cos(), f.sin()], 1).to(torch.bfloat16).to(dev)


def norm_rope(x, w, cs):
    """x bf16-valued fp32 [..., 256], w bf16 [256], cs bf16 [..., 64]: as attention.cuh qk_norm_rope (bf16 out)."""
    y = x * torch.rsqrt((x * x).sum(-1, keepdim=True) / 256 + EPS) * (w.float() + 1)
    c, s = cs[..., :32].float(), cs[..., 32:].float()
    a, b = y[..., :32].clone(), y[..., 32:64].clone()
    y[..., :32] = a * c - b * s
    y[..., 32:64] = b * c + a * s
    return y.to(torch.bfloat16)


class Case:
    def __init__(self, ext, P, T, par, ns, kbs, seed, dev, nt, b_nt, b_gs):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.P, self.T, self.par, self.ns, self.kbs, self.nt, self.seed = P, T, par, ns, kbs, nt, seed
        bt, kbm = 1 << kbs, MB >> kbs
        L = P + T
        nmb = (L + MB - 1) // MB
        pool = nmb + 3
        self.bt_mb = torch.randperm(pool, generator=torch.Generator().manual_seed(seed))[:nmb].tolist()
        self.kv = (torch.randn(pool * kbm, HKV, bt, 2 * D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
        # stale rows past L (to the end of its page): NaN, which the kernel must never let through
        for p in range(L, (L + 63) // 64 * 64):
            self.kv[self.slot(p)[0], :, self.slot(p)[1]] = float("nan")
        self.kv0 = self.kv.clone()
        self.qkv = (torch.randn(T, QKV, generator=g, device=dev) * 2).to(torch.bfloat16).float()
        self.qn = (torch.randn(D, generator=g, device=dev) * 0.1).to(torch.bfloat16)
        self.kn = (torch.randn(D, generator=g, device=dev) * 0.1).to(torch.bfloat16)
        self.cs = cos_sin_table(dev)
        rec = torch.zeros(112 + nmb, dtype=torch.int32)
        rec[SR_POS] = P
        rec[SR_MPOS : SR_MPOS + 3] = P
        rec[SR_SEQ_LEN], rec[SR_NMB], rec[SR_NTOK] = L, nmb, T
        rec[112:] = torch.tensor(self.bt_mb, dtype=torch.int32)
        self.tree = None
        if par is not None:
            self.tree = tree_buf(par, dev)
            rec[SR_TREE] = T
            rec[SR_TREE_PTR : SR_TREE_PTR + 2] = torch.tensor([self.tree.data_ptr()], dtype=torch.int64).view(torch.int32)
        self.rec = rec.to(dev)
        self.po = torch.zeros(HQ * 4 * ns * nt * 64, dtype=torch.bfloat16, device=dev)
        self.ml = torch.zeros(HQ * ns * nt * 2, dtype=torch.float32, device=dev)
        self.act = torch.zeros(HQ * D // 128 * b_nt * 128, dtype=torch.uint8, device=dev)
        self.tmap = ext.make_tmap(self.kv, self.kv.shape[0] * HKV * bt, 1024, bt).to(dev)
        self.zero = torch.zeros(4, dtype=torch.int32, device=dev)
        ptr = lambda t: t.data_ptr()  # noqa: E731
        self.d = [ptr(self.kv), ptr(self.tmap), ptr(self.qn), ptr(self.kn), ptr(self.cs), ptr(self.po), ptr(self.act),
                  ptr(self.rec), ptr(self.ml), ns, kbm, kbs, 0, 0]  # fmt: skip
        self.f = [1.0 / 16 * math.log2(math.e), EPS, S_IN]
        self.b_nt, self.b_gs = b_nt, b_gs

    def slot(self, p):
        """(physical kernel block, row) of sequence position p."""
        kbm = MB >> self.kbs
        kb = p >> self.kbs
        return self.bt_mb[kb // kbm] * kbm + kb % kbm, p & ((1 << self.kbs) - 1)

    def rows(self, kv, ps, h):
        return torch.stack([kv[self.slot(p)[0], h, self.slot(p)[1]] for p in ps])

    def run(self, ext):
        ext.run_split(self.d, self.f, self.qkv, 1.0)
        ext.run_combine(self.d, self.f, self.qkv, 1.0, self.zero, self.T)
        torch.cuda.synchronize()

    def depth(self):
        return tree_arrays(self.par)[0] if self.par is not None else list(range(self.T))

    def mask(self):
        return tree_arrays(self.par)[1] if self.par is not None else [(2 << t) - 1 for t in range(self.T)]

    def check_kv(self):
        """The step's cache rows: k normed + rotated at P + depth, v copied; every other row untouched."""
        P, T = self.P, self.T
        pos = torch.tensor([P + d for d in self.depth()], device=self.qkv.device)
        err = 0.0
        for h in range(HKV):
            k = norm_rope(self.qkv[:, KOFF + h * D : KOFF + (h + 1) * D], self.kn, self.cs[pos])
            v = self.qkv[:, VOFF + h * D : VOFF + (h + 1) * D].to(torch.bfloat16)
            got = self.rows(self.kv, range(P, P + T), h)
            assert torch.equal(got[:, D:], v), "v rows"
            err = max(err, ((got[:, :D].float() - k.float()).abs().max() / k.float().abs().max()).item())
        assert err < 1e-2, f"k rows: rel err {err}"
        other = torch.ones(self.kv.shape[0], HKV, self.kv.shape[2], dtype=torch.bool, device=self.kv.device)
        for p in range(P, P + T):
            other[self.slot(p)[0], :, self.slot(p)[1]] = False
        assert torch.equal(self.kv[other].view(torch.int16), self.kv0[other].view(torch.int16)), "rows outside the step's"
        return err

    def merged(self):
        """The splits' output O [T][HQ][D] from the kernel's po / ml (fp64)."""
        nt, ns, T = self.nt, self.ns, self.T
        po = self.po.view(HQ, 4, ns, nt, 8, 8).double()
        t_idx = torch.arange(nt, device=po.device)[:, None]
        p_idx = torch.arange(8, device=po.device)[None, :]
        po = po[:, :, :, t_idx, p_idx ^ (t_idx & 7)]  # logical piece p of token t at (p ^ t) % 8
        po = po.reshape(HQ, 4, ns, nt, 64).permute(3, 0, 2, 1, 4).reshape(nt, HQ, ns, D)[:T]
        ml = self.ml.view(HQ, ns, nt, 2).double().permute(2, 0, 1, 3)[:T]
        m, l = ml[..., 0], ml[..., 1]
        M = m.max(-1, keepdim=True).values
        w = torch.where(m == -math.inf, torch.zeros_like(m), torch.exp2(m - M))
        o = (torch.where(w[..., None] > 0, po, torch.zeros_like(po)) * w[..., None]).sum(2)
        return o / (w * l).sum(-1)[..., None]

    def reference(self):
        """Masked softmax attention in fp64: q normed + rotated at P + depth; keys: the prefix, then the step's rows
        (the kernel's, checked by check_kv) visible by the ancestor mask."""
        P, T = self.P, self.T
        dev = self.qkv.device
        pos = torch.tensor([P + d for d in self.depth()], device=dev)
        msk = self.mask()
        out = torch.zeros(T, HQ, D, dtype=torch.float64, device=dev)
        for h in range(HKV):
            kv = self.rows(self.kv, range(P + T), h).double()
            for j in range(G):
                qh = h * G + j
                q = norm_rope(self.qkv[:, qh * 2 * D : qh * 2 * D + D], self.qn, self.cs[pos]).double()
                s = q @ kv[:, :D].T / 16
                vis = torch.zeros(T, P + T, dtype=torch.bool, device=dev)
                vis[:, :P] = True
                for t in range(T):
                    for jj in range(T):
                        vis[t, P + jj] = bool(msk[t] >> jj & 1)
                s = s.masked_fill(~vis, -math.inf)
                out[:, qh] = torch.softmax(s, -1) @ kv[:, D:]
        return out

    def check_attn(self):
        o, ref = self.merged(), self.reference()
        err = ((o - ref).abs().max() / ref.abs().max()).item()
        assert err < 2e-2, f"attention output: rel err {err}"
        return err

    def act_codes(self):
        """The FP8 operand's codes [T][HQ * D] (from the B layout of B_NT rows)."""
        Dn = torch.arange(HQ * D, device=self.act.device)
        t = torch.arange(self.T, device=self.act.device)[:, None]
        return self.act[(Dn // 128) * (self.b_nt * 128) + ((Dn % 128) // 16) * self.b_gs + t * 16 + Dn % 16]

    def check_combine(self):
        """The FP8 operand against the kernel's own partials merged (bf16, the gate, 1 / s_in, e4m3)."""
        T = self.T
        o = self.merged().to(torch.bfloat16).float()  # [T][HQ][D]
        gate = torch.stack([self.qkv[:, qh * 2 * D + D : qh * 2 * D + 2 * D] for qh in range(HQ)], 1)
        ref = (o * torch.sigmoid(gate) / S_IN).clamp(-448, 448).reshape(T, HQ * D)
        got = self.act_codes().view(torch.float8_e4m3fn).float()
        exp = ref.to(torch.float8_e4m3fn)
        # (one e4m3 step either way: the gate's sigmoid and the division round differently; near 0 a sign flip)
        bad = (got - ref).abs() > torch.maximum(ref.abs() * 0.13, torch.full_like(ref, 2.0**-8))
        assert not bad.any(), f"combine: off by more than one e4m3 step: got {got[bad][:8]} ref {ref[bad][:8]}"
        return (got != exp.float()).float().mean().item()


def check_kvc(ext, c, rng):
    """OP_KVC on a random accepted path of c's tree (after c.run): rows P + path[j] -> P + j, nothing else."""
    kids = {}
    for i, p in enumerate(c.par):
        kids.setdefault(p, []).append(i)
    path = [0]
    while path[-1] in kids and rng.random() < 0.85:
        path.append(rng.choice(kids[path[-1]]))
    slot, ring = 2, 4
    paths = torch.full((ring, 16), -7, dtype=torch.int32)
    paths[slot, : len(path)] = torch.tensor(path, dtype=torch.int32)
    nsam = torch.zeros(ring, dtype=torch.int32)
    nsam[slot] = len(path)
    paths, nsam = paths.to(c.kv.device), nsam.to(c.kv.device)
    before = c.kv.clone()
    d = list(c.d)
    d[12], d[13] = paths.data_ptr(), nsam.data_ptr()
    ext.run_kvc(d, c.f, c.zero, slot)
    torch.cuda.synchronize()
    exp = before.clone()
    for j, n in enumerate(path):
        sj, sn = c.slot(c.P + j), c.slot(c.P + n)
        exp[sj[0], :, sj[1]] = before[sn[0], :, sn[1]]
    assert torch.equal(c.kv.view(torch.int16), exp.view(torch.int16)), f"OP_KVC path {path}"
    return path


def same(a, b):
    return all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))


def outputs(c):
    return [c.kv, c.po, c.ml, c.act[: c.act.numel()]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="an older checkout's pear/models/qwen3_5/deploy/blackwell: chain mode bit-exact vs it")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--nt16", action="store_true", help="the headers at ATT_NT = B_NT = 16 (a patched copy)")
    ap.add_argument("--random", type=int, default=0, help="random (P, T, splits, kernel block) cases after the fixed ones")
    ap.add_argument("--inc", default=str(BLACKWELL), help="(debug) the checkout tested")
    args = ap.parse_args()
    dev = torch.device("cuda")
    if args.nt16:  # (until the megakernel's N = 16: a copy of the checkout's headers at B_NT = 16)
        import shutil
        import tempfile

        inc = Path(tempfile.mkdtemp(prefix="attn16_")) / "blackwell"
        shutil.copytree(BLACKWELL, inc, ignore=shutil.ignore_patterns("__pycache__", "draft"))
        for f, a, b in (("nvfp4/csrc/common.cuh", "B_NT = 8;", "B_NT = 16;"),):  # (attention.cuh: ATT_NT = B_NT)
            text = (inc / f).read_text()
            assert text.count(a) == 1, (f, a)
            (inc / f).write_text(text.replace(a, b))
        ext = build("attn_tree_harness16", inc)
    else:
        ext = build("attn_tree_harness" if args.inc == str(BLACKWELL) else "attn_tree_harness_inc", args.inc,
                    base=args.inc != str(BLACKWELL))
    nt, b_nt, b_gs, _, _ = ext.consts()
    print(f"ATT_NT={nt} B_NT={b_nt}")
    rng = random.Random(0)
    base = build("attn_tree_harness_base", args.base, base=True) if args.base else None
    # --nt16: steps of T <= 8 also by the ATT_NT = 8 build, the same kv rows and o_proj operand bit for bit
    e8 = build("attn_tree_harness", BLACKWELL) if args.nt16 else None

    def vs8(c):
        if e8 is None or c.T > 8:
            return ""
        c8 = Case(e8, c.P, c.T, c.par, c.ns, c.kbs, c.seed, dev, 8, 8, 128)
        c8.run(e8)
        assert torch.equal(c.kv.view(torch.int16), c8.kv.view(torch.int16)), "kv rows != the ATT_NT = 8 build's"
        assert torch.equal(c.act_codes(), c8.act_codes()), "o_proj operand != the ATT_NT = 8 build's"
        return " ==nt8"

    cases = []  # (P, T, ns, kbs)
    for T in sorted({1, 3, min(5, nt), 8, nt}):
        for P, ns, kbs in ((0, 1, 6), (17, 2, 6), (120, 4, 5), (900, 8, 6), (5000, 37, 5), (2000, 40, 6), (63, 3, 6)):
            cases.append((P, T, ns, kbs))
    if args.quick:
        cases = cases[:6]
    for _ in range(args.random):  # random shapes: positions up to 8000, the split counts of 148 SMs and fewer
        cases.append((rng.randrange(0, 8000 - nt), rng.randint(1, nt), rng.choice([1, 5, 16, 37, 40]), rng.choice([5, 6])))
    for i, (P, T, ns, kbs) in enumerate(cases):
        seed = 1000 + i
        # chain mode, and the same chain as a tree: bit-exact
        c0 = Case(ext, P, T, None, ns, kbs, seed, dev, nt, b_nt, b_gs)
        c0.run(ext)
        e_kv, e_at, f_cb = c0.check_kv(), c0.check_attn(), c0.check_combine()
        msg = f"P={P:5d} T={T:2d} ns={ns:2d} kb={1 << kbs}: chain kv {e_kv:.1e} attn {e_at:.1e} fp8-diff {f_cb:.3f}"
        msg += vs8(c0)
        if base is not None:
            cb = Case(base, P, T, None, ns, kbs, seed, dev, nt, b_nt, b_gs)
            cb.run(base)
            assert same(outputs(c0), outputs(cb)), "chain mode != the base checkout's kernel"
            msg += " ==base"
        if T > 1 and hasattr(ext, "has_tree"):
            cc = Case(ext, P, T, tree_random(T, rng, chain=True), ns, kbs, seed, dev, nt, b_nt, b_gs)
            cc.run(ext)
            assert same(outputs(c0), outputs(cc)), "chain-shaped tree != chain mode"
            msg += " ==chain-tree"
            for k in range(3):
                ct = Case(ext, P, T, tree_random(T, rng), ns, kbs, seed + 7 * k, dev, nt, b_nt, b_gs)
                ct.run(ext)
                e_kv, e_at, f_cb = ct.check_kv(), ct.check_attn(), ct.check_combine()
                msg += vs8(ct)
                path = check_kvc(ext, ct, rng)
                msg += f" | tree{ct.par} kv {e_kv:.1e} attn {e_at:.1e} kvc{path}"
        print(msg, flush=True)
    print("OK")


if __name__ == "__main__":
    sys.exit(main())
