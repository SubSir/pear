"""Debug-only: the GDN tree core inside the NVFP4 megakernel (tree/debug/mk_bench.py's synthetic model, no vLLM).

Three launches per scenario: a chain prefix (8 tokens, first step), then the step under test, then a chain step whose
replay commits the accepted part (ns tokens) of the step under test. Checks:
  - a chain-shaped tree step (SR_TREE = 8) vs the chain step: every launch's logits bit-identical;
  - a branching tree step, then the replay of one root path (GS_PATH_PTR) vs a chain step of that path's tokens: the
    running states of the GDN layers before the first attention layer (0..2: attention is not tree-masked here)
    bit-identical, and their record windows (the conv windows after the path).

  PYTHONPATH=<checkout> TORCH_EXTENSIONS_DIR=<own dir> python tree/debug/gdn_tree_e2e.py [--T 16]  (T <= B_NT)
"""

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mk_bench as B  # noqa: E402

from pear.models.qwen3_5.deploy.blackwell.nvfp4 import schedule as SC  # noqa: E402
from pear.models.qwen3_5.deploy.blackwell.nvfp4 import step as S  # noqa: E402
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension  # noqa: E402

GDN_PRE_ATT = (0, 1, 2)  # the GDN layers before the first attention layer (mk_bench.ATT_EVERY)


def tree_buf(parent, dev):
    """A TreeBuf (common/csrc/tree.cuh) of the given parents: depth, mask (ancestor-or-self); tokens unused here."""
    buf = np.zeros(S.TREE_BYTES, dtype=np.uint8)
    hdr = buf[:16].view(np.int32)
    hdr[0] = hdr[2] = len(parent)
    depth, mask = [], []
    for i, p in enumerate(parent):
        depth.append(0 if p < 0 else depth[p] + 1)
        mask.append((1 << i) | (0 if p < 0 else mask[p]))
    for i, p in enumerate(parent):
        o = 16 + 12 * i
        buf[o + 4] = np.uint8(p & 0xFF)
        buf[o + 5] = depth[i]
        buf[o + 10 : o + 12] = np.frombuffer(np.uint16(mask[i]).tobytes(), dtype=np.uint8)
    return torch.from_numpy(buf).to(dev)


TREES = {  # (parents, an accepted root path), BFS order, depth <= 7
    8: [([-1, 0, 0, 1, 1, 2, 3, 5], [0, 2, 5, 7]), ([-1, 0, 0, 1, 1, 2, 3, 5], [0, 1, 3, 6]),
        ([-1, 0, 0, 0, 1, 2, 3, 4], [0, 3, 6]), ([-1, 0, 1, 1, 2, 3, 4, 6], [0, 1, 2, 4, 6, 7]),
        ([-1, 0, 1, 1, 2, 3, 4, 6], [0, 1, 3, 5])],
    16: [([-1, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 1, 4, 8, 12]),
         ([-1, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 3, 7, 11, 15]),
         ([-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13], [0, 2, 6, 10]),
         ([-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13], [0, 1, 4, 8, 12]),
         ([-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13], [0, 2, 5, 9, 13, 15]),
         ([-1, 0, 1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1, 0, 14], [0, 1, 2, 3, 4, 5, 6, 7]),
         ([-1, 0, 1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1, 0, 14], [0, 1, 2, 3, 4, 5, 9]),
         ([-1, 0, 1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1, 0, 14], [0, 14, 15])],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0, help="only time this many steady steps (CUDA events)")
    ap.add_argument("--tree", action="store_true", help="--steps: tree steps (TREES[T][0], its path committed)")
    ap.add_argument("--save", help="save every scenario's logits / states / windows (a reference build)")
    ap.add_argument("--compare", help="compare them bit-exact with a --save of another build")
    args = ap.parse_args()
    T = args.T
    C0 = min(T, 8)  # the prefix's committed tokens (a path has <= 8 nodes: TREE_FRAME)
    BlackwellNvfp4Extension.load()
    dev = torch.device("cuda", 0)
    # the GDN layers' running states and records, in build order
    gdn = []
    cls = next(c for c in vars(SC).values() if isinstance(c, type) and hasattr(c, "add_gdn_t"))
    add = cls.add_gdn_t

    def add_gdn_t(self, **kw):
        gdn.append((kw["run"], kw["rec"]))
        return add(self, **kw)

    cls.add_gdn_t = add_gdn_t
    view = B.model_view(dev)
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    draft = types.SimpleNamespace(schedule=types.SimpleNamespace(relocated=lambda base: [[] for _ in range(n_sm)]))
    step = S.DecodeStep(view, dev, draft)

    # extra header words per launch (SR_TREE, SR_TREE_PTR, GS_PATH_PTR), set on the header the launch passes
    ops = torch.ops.pear_deploy_blackwell_nvfp4
    run_op = ops.run
    extra = {}

    def run(*args):
        words = args[10].numpy()
        for w, v in extra.items():
            words[w] = v
        return run_op(*args)

    ops.run = run

    def set64(w, v):
        i32 = lambda x: x - (1 << 32) if x >= 1 << 31 else x  # noqa: E731
        extra[w], extra[w + 1] = i32(v & 0xFFFFFFFF), i32(v >> 32)

    g = torch.Generator(device=dev).manual_seed(5)
    rand_tok = lambda n: torch.randint(0, B.VOCAB, (n,), dtype=torch.int32, device=dev, generator=g)  # noqa: E731
    prefix = rand_tok(T)

    def scenario(tokens1, parent, path, ns):
        """prefix; the step under test (a tree step when parent is given); the chain step committing ns of it."""
        for r, rec in gdn:
            r.zero_()
            rec.zero_()
        committed = torch.tensor([C0], dtype=torch.int32, device=dev)
        path_t = torch.tensor(path + [0] * (16 - len(path)), dtype=torch.int32, device=dev)
        tb = tree_buf(parent, dev) if parent else None
        out = []
        for k, toks in enumerate((prefix, tokens1, rand_tok_fixed)):
            extra.clear()
            if k == 1 and parent:
                extra[S.SR_TREE] = len(parent)
                set64(S.SR_TREE_PTR, tb.data_ptr())
            if k == 2:
                committed.fill_(ns)
                if parent:
                    set64(S.SR_GDNT + S.GS_PATH_PTR, path_t.data_ptr())
            step.launch(token_ptr=toks.data_ptr(), pos=B.POS, mpos=[B.POS] * 3, n_tok=T, gdnt_first=k == 0,
                        gdnt_parity=k & 1, committed_ptr=committed.data_ptr())
            torch.cuda.synchronize()
            out.append(step.logits[:T].clone())
        states = [gdn[i][0].clone() for i in GDN_PRE_ATT]
        # the last launch's record copy (parity 0): its window entries 0..2, bf16 [3][conv channels] at byte 256
        windows = [gdn[i][1][0, 256 : 256 + 3 * 10240 * 2].clone() for i in GDN_PRE_ATT]
        dump.append([t.cpu() for t in out + states + windows] + [gdn[i][1].clone().cpu() for i in GDN_PRE_ATT])
        return out, states, windows

    rand_tok_fixed = rand_tok(T)
    dump = []
    if args.steps:  # steady steps: each replays the previous one's accepted path (tree) or C0 tokens (chain)
        parent, path = TREES[T][0] if args.tree else (None, list(range(C0)))
        tb = tree_buf(parent, dev) if parent else None
        path_t = torch.tensor(path + [0] * (16 - len(path)), dtype=torch.int32, device=dev)
        committed = torch.tensor([len(path)], dtype=torch.int32, device=dev)
        times = []
        for k in range(args.steps):
            extra.clear()
            if parent:
                extra[S.SR_TREE] = T
                set64(S.SR_TREE_PTR, tb.data_ptr())
                if k:
                    set64(S.SR_GDNT + S.GS_PATH_PTR, path_t.data_ptr())
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            step.launch(token_ptr=rand_tok_fixed.data_ptr(), pos=B.POS, mpos=[B.POS] * 3, n_tok=T, gdnt_first=k == 0,
                        gdnt_parity=k & 1, committed_ptr=committed.data_ptr())
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) * 1e3)
        st = sorted(times[2:])
        print(f"{'tree' if parent else 'chain'} T={T}: step median {st[len(st) // 2]:.1f} us (min {st[0]:.1f})")
        return
    ok = True

    # 1. the chain-shaped tree: the whole step bit-identical to the chain step
    toks = rand_tok(T)
    chain = list(range(-1, T - 1))
    lc, sc, wc = scenario(toks, None, list(range(C0)), C0)
    lt, st, wt = scenario(toks, chain, list(range(C0)), C0)
    same = [torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(lc, lt)]
    print(f"chain-shaped tree vs chain: logits identical per launch {same}, "
          f"states {[torch.equal(a, b) for a, b in zip(sc, st)]}")
    ok &= all(same)

    # 2. branching trees: the committed path's states vs a chain of its tokens
    for parent, path in TREES[T]:
        assert path[0] == 0 and all(parent[path[j]] == path[j - 1] for j in range(1, len(path))), path
        toks = rand_tok(T)
        ptoks = torch.cat([toks[path], rand_tok(T - len(path))])
        _, sc, wc = scenario(ptoks, None, list(range(T)), len(path))
        _, st, wt = scenario(toks, parent, path, len(path))
        s_same = [torch.equal(a, b) for a, b in zip(sc, st)]
        w_same = [torch.equal(a, b) for a, b in zip(wc, wt)]
        diff = max((a - b).abs().max().item() for a, b in zip(sc, st))
        print(f"tree {parent} path {path}: states identical {s_same} (max diff {diff:.2e}), windows identical {w_same}")
        ok &= all(s_same) and all(w_same)
    if args.save:
        torch.save(dump, args.save)
    if args.compare:
        ref = torch.load(args.compare)
        same = [all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(x, y)) for x, y in zip(dump, ref)]
        print(f"vs {args.compare}: scenarios identical {sum(same)}/{len(ref)} {same}")
        ok &= len(dump) == len(ref) and all(same)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
