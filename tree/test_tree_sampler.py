"""Tests and timing of the draft tree's build (common/csrc/tree_build.cuh) and of the spec sampler's tree phases
(common/csrc/tree_sample.cuh) through the standalone harness tree/tree_sampler_ext.cu, against torch ports of sglang's
build_selector_tree_sampled / dflash_tree_rrs / target-only greedy verify and against the target distribution.

  PYTHONPATH=<checkout> python tree/test_tree_sampler.py [--only build,greedy,chain,rrs,dist,time] [--draws 200000]
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BW = HERE.parent / "pear/models/qwen3_5/deploy/blackwell"
K, NS, POS0 = 16, 7, 600  # candidates, selector steps, the root's position
TREEBUF = 2256
NODE_DT = np.dtype([("token", "<i4"), ("parent", "i1"), ("depth", "u1"), ("rank", "u1"), ("nchild", "u1"),
                    ("first", "u1"), ("pad", "u1"), ("mask", "<u2")])  # fmt: skip
CHILD_DT = np.dtype([("cand", "<i4", (16,)), ("q", "<f4", (16,))])


def load_ext():
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a"
    return load(name="tree_sampler_ext", sources=[str(HERE / "tree_sampler_ext.cu")],
                extra_include_paths=[str(BW / "nvfp4/csrc")], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)


def parse(tb):
    """A TreeBuf's (n, nodes, child rows) as numpy records."""
    b = tb.cpu().numpy().tobytes()
    n = int(np.frombuffer(b[8:12], "<i4")[0])
    return n, np.frombuffer(b[16:208], NODE_DT)[:n], np.frombuffer(b[208:TREEBUF], CHILD_DT)[:n]


def new_tb(n, budget, shape=0, dev="cuda"):
    tb = torch.zeros(n, TREEBUF, dtype=torch.uint8, device=dev)
    tb.view(torch.int32)[:, 0], tb.view(torch.int32)[:, 1] = budget, shape
    return tb


def rank_paths(nodes):
    """(depth, rank path) of each node."""
    out = []
    for i in range(len(nodes)):
        p, j = [], i
        while j > 0:
            p.append(int(nodes[j]["rank"]))
            j = int(nodes[j]["parent"])
        out.append((len(p), tuple(reversed(p))))
    return out


# ---- sglang's build_selector_tree_sampled (torch path), the Gumbel noise given, the nodes' rank paths tracked ----
def ref_build(cand, scores, anchor, n, temp, gumbel):
    bs, S, Kc = cand.shape
    t = temp if temp > 0 else 1.0
    logq = torch.log_softmax(scores.float() / t, dim=-1)
    probs = logq.exp()
    order = (logq + (gumbel if temp > 0 else 0.0)).argsort(dim=-1, descending=True)
    q_rank = probs.gather(-1, order)
    shape_p, shape_idx = scores.float().softmax(dim=-1).sort(dim=-1, descending=True)

    def rows_at(x, e, row):
        return x[:, e].gather(1, row[:, :, None].expand(-1, -1, Kc))

    topk = Kc
    beam_score, row_u, row_s = shape_p[:, 0, 0, :topk], shape_idx[:, 0, 0, :topk], order[:, 0, 0, :topk]
    path = torch.arange(topk, device=cand.device).expand(bs, topk)
    score_blocks, row_blocks, depth_blocks, path_blocks = [beam_score], [row_s], [torch.ones_like(row_s)], [path]
    for e in range(1, S):
        child_p = rows_at(shape_p, e, row_u)[:, :, :topk]
        cand_u = rows_at(shape_idx, e, row_u)[:, :, :topk].flatten(1)
        cand_s = rows_at(order, e, row_s)[:, :, :topk].flatten(1)
        path_e = (path[:, :, None] * 16 + torch.arange(topk, device=cand.device)).flatten(1)
        expand = (beam_score[:, :, None] * child_p).flatten(1)
        score_blocks.append(expand), row_blocks.append(cand_s), path_blocks.append(path_e)
        depth_blocks.append(torch.full_like(cand_s, e + 1))
        beam_score, keep = expand.topk(topk, dim=-1)
        row_u, row_s, path = cand_u.gather(1, keep), cand_s.gather(1, keep), path_e.gather(1, keep)
    selected = torch.cat(score_blocks, 1).topk(n - 1, dim=-1).indices.sort(dim=-1).values
    rows = torch.cat(row_blocks, 1).gather(1, selected)
    depths = torch.cat(depth_blocks, 1).gather(1, selected)
    paths = torch.cat(path_blocks, 1).gather(1, selected)
    b_idx = torch.arange(bs, device=cand.device)[:, None]
    tokens = cand[b_idx, (depths - 1).clamp(max=S - 1), rows]
    node_row = torch.cat([torch.zeros_like(rows[:, :1]), rows], 1)
    child_slot = torch.cat([torch.zeros_like(depths[:, :1]), depths], 1)
    slot = child_slot.clamp(max=S - 1)
    node_order = order[b_idx, slot, node_row]
    node_q = q_rank[b_idx, slot, node_row]
    node_cand = cand[b_idx[:, :, None], slot[:, :, None], node_order]
    out = []
    for b in range(bs):
        d = {(0, ()): (int(anchor[b]), node_cand[b, 0].tolist(), node_q[b, 0].tolist())}
        for i in range(n - 1):
            dep, p = int(depths[b, i]), int(paths[b, i])
            rp = tuple((p >> (4 * (dep - 1 - k))) & 15 for k in range(dep))
            has = dep < S
            d[(dep, rp)] = (int(tokens[b, i]), node_cand[b, i + 1].tolist() if has else None,
                            node_q[b, i + 1].tolist() if has else None)
        out.append(d)
    return out


def lattice(bs, scale, dev, V=248320, g=None):
    """Random selector lattices: scores [bs, NS, K, K] (step 0's rows all one row), candidates [bs, NS, K]."""
    scores = torch.randn(bs, NS, K, K, device=dev, generator=g) * scale
    scores[:, 0] = scores[:, 0, :1]
    cand = torch.stack([torch.randperm(V, device=dev, generator=g)[: NS * K] for _ in range(bs)]).view(bs, NS, K)
    anchor = torch.randint(0, V, (bs,), device=dev, generator=g)
    return scores, cand, anchor


def test_build(ext, dev):
    g = torch.Generator(device=dev).manual_seed(1)
    bad = total = 0
    for budget in (8, 12, 16):
        for temp in (1.0, 0.7, 0.0):
            for scale in (1.0, 3.0):
                bs = 64
                scores, cand, anchor = lattice(bs, scale, dev, g=g)
                seeds = torch.randint(0, 2**62, (bs,), device=dev, generator=g)
                tb = new_tb(bs, budget)
                noise = ext.build(scores, cand, anchor, seeds, POS0 + 1, temp, tb)
                ref = ref_build(cand, scores, anchor, budget, temp, noise[:, :, None, :].expand(-1, -1, K, -1))
                for b in range(bs):
                    n, nodes, rows = parse(tb[b])
                    assert n == budget
                    total += 1
                    mine = {}
                    for i, key in enumerate(rank_paths(nodes)):
                        has = key[0] < NS
                        mine[key] = (int(nodes[i]["token"]), rows[i]["cand"].tolist() if has else None,
                                     rows[i]["q"].tolist() if has else None)
                        # invariants
                        p = int(nodes[i]["parent"])
                        assert i == 0 or (0 <= p < i and nodes[i]["token"] == rows[p]["cand"][nodes[i]["rank"]])
                        assert int(nodes[i]["mask"]) == ((int(nodes[p]["mask"]) if i else 0) | 1 << i)
                        if nodes[i]["nchild"]:
                            f = int(nodes[i]["first"])
                            for r in range(int(nodes[i]["nchild"])):
                                assert nodes[f + r]["parent"] == i and nodes[f + r]["rank"] == r
                    assert all(nodes["depth"][1:] >= nodes["depth"][:-1])
                    r = ref[b]
                    same = mine.keys() == r.keys() and all(
                        mine[k][0] == r[k][0] and mine[k][1] == r[k][1]
                        and (temp == 0 or mine[k][2] is None or np.allclose(mine[k][2], r[k][2], rtol=1e-4, atol=1e-6))
                        for k in mine
                    )
                    bad += not same
                # the rank-0 path is the chain walk's draw (dk_select.cuh: argmax(scores / temp + noise), first index)
                for b in range(bs):
                    n, nodes, rows = parse(tb[b])
                    prev, u = 0, 0
                    for s in range(NS):
                        x = scores[b, s, prev]
                        key = x / temp + noise[b, s] if temp > 0 else x
                        pick = int(torch.argmax(key))
                        f = int(nodes[u]["first"]) if nodes[u]["nchild"] else -1
                        if f < 0:
                            break
                        assert int(nodes[f]["token"]) == int(cand[b, s, pick]), (b, s)
                        u, prev = f, pick
    print(f"build: {total - bad}/{total} trees identical to sglang's build_selector_tree_sampled")
    assert bad <= total // 200, bad
    # the chain shape
    scores, cand, anchor = lattice(8, 1.0, dev, g=g)
    tb = new_tb(8, 8, shape=1)
    ext.build(scores, cand, anchor, torch.arange(8, device=dev), POS0 + 1, 1.0, tb)
    for b in range(8):
        n, nodes, rows = parse(tb[b])
        assert list(nodes["parent"]) == [-1] + list(range(7)) and list(nodes["depth"]) == list(range(8))
        assert list(nodes["nchild"]) == [1] * 7 + [0] and list(nodes["mask"]) == [(2 << i) - 1 for i in range(8)]
    print("build: chain shape ok")


# ---- the step harness ----
_COUNTER = []


def grid_counter(dev):
    """The launches' grid-barrier counter: one per process (the harness' base grows with every launch)."""
    if not _COUNTER:
        _COUNTER.append(torch.zeros(1, dtype=torch.int32, device=dev))
    return _COUNTER[0]


class Step:
    def __init__(self, ext, B, V, dev, chunks=None):
        self.ext, self.B, self.V, self.dev = ext, B, V, dev
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        passes = math.ceil(B * math.ceil(V / 32768) / self.nsm)  # (tree_sampler_ext.cu SS_CHUNK_VECS: 32768 logits)
        self.chunks = chunks or min(32, passes * self.nsm // B)
        items = B * self.chunks
        z = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        self.scratch = [z(items * 80, dt=torch.uint8), z(items * 2048), z(B * 35587), z(B), z(items * 2, dt=torch.float32),
                        z(self.nsm, dt=torch.int64), z(1024, dt=torch.uint8), z(16, dt=torch.int64), z(1), z(1),
                        z(16 * 16, dt=torch.float32), z(16), z(16, dt=torch.int64), grid_counter(dev),
                        z(4, dt=torch.int64)]  # fmt: skip
        self.positions = POS0 + torch.arange(16, device=dev)
        self.lidx = torch.arange(16, device=dev)
        self.input_ids = z(16)
        self.empty = torch.empty(0, device=dev)

    def run(self, mode, logits, tb, seed, top_p=1.0, draft=None, iters=1):
        s = torch.tensor([seed], dtype=torch.int64, device=self.dev)
        self.ext.run(mode, logits, self.empty if draft is None else draft, self.input_ids, self.positions, self.lidx, s,
                     top_p, logits.shape[0], self.chunks, self.scratch, tb, self.nsm, iters)
        ns = int(self.scratch[8][0])
        return self.scratch[7][:ns].tolist(), self.scratch[11][:ns].tolist(), int(self.scratch[9][0])


def ref_greedy(nodes, logits):
    """sglang's target-only tree verify at T = 0 (target probs one-hot at the argmax): from the root, the first child
    holding the node's argmax, else the argmax is the bonus."""
    am = logits.float().argmax(-1).tolist()
    u, path = 0, [0]
    while True:
        kids = [i for i in range(len(nodes)) if i > 0 and nodes[i]["parent"] == u and nodes[i]["token"] == am[u]]
        if not kids:
            break
        u = kids[0]
        path.append(u)
    return [int(nodes[p]["token"]) for p in path[1:]] + [am[u]], path


def test_greedy(ext, dev, V=248320):
    g = torch.Generator(device=dev).manual_seed(2)
    for budget, shape in ((16, 0), (12, 0), (8, 0), (8, 1)):
        st = Step(ext, budget, V, dev)
        lens = []
        for trial in range(100):
            scores, cand, anchor = lattice(1, 1.5, dev, V, g=g)
            tb = new_tb(1, budget, shape)
            ext.build(scores, cand, anchor, torch.tensor([trial], device=dev), POS0 + 1, 0.0, tb)
            n, nodes, rows = parse(tb[0])
            logits = (torch.randn(budget, V, device=dev, generator=g) * 2).to(torch.bfloat16)
            for i in range(budget):  # plant the argmax on a child (70%), ties of the max now and then
                kids = [j for j in range(budget) if j > 0 and nodes[j]["parent"] == i]
                if kids and torch.rand(1, generator=g, device=dev).item() < 0.7:
                    c = kids[torch.randint(len(kids), (1,), generator=g, device=dev).item()]
                    logits[i, int(nodes[c]["token"])] = 12.0
                    if trial % 4 == 0:
                        logits[i, int(nodes[c]["token"]) + 1 if int(nodes[c]["token"]) + 1 < V else 0] = 12.0
            sampled, path, rej = st.run(2, logits, tb[0], 0)
            want, wpath = ref_greedy(nodes, logits)
            assert sampled == want and path == wpath, (trial, sampled, want, path, wpath)
            assert rej == 8 - len(sampled)
            lens.append(len(sampled))
        print(f"greedy B={budget} shape={'chain' if shape else 'best'}: 100/100 identical to the target-only "
              f"reference (mean tokens {np.mean(lens):.2f})")


def make_tb(parents, tokens, cands, qs):
    """A TreeBuf (uint8 [TREEBUF], cuda) of a tree given by parents (BFS order, siblings by rank), node tokens and
    child rows."""
    n = len(parents)
    nodes = np.zeros(16, NODE_DT)
    kids = {i: [j for j in range(n) if parents[j] == i] for i in range(n)}
    for i in range(n):
        p = parents[i]
        nodes[i] = (tokens[i], p, 0 if p < 0 else nodes[p]["depth"] + 1, 0 if p < 0 else kids[p].index(i),
                    len(kids[i]), kids[i][0] if kids[i] else 0, 0, (0 if p < 0 else int(nodes[p]["mask"])) | 1 << i)
    rows = np.zeros(16, CHILD_DT)
    for i in range(n):
        rows[i] = (cands[i], qs[i])
    b = np.array([n, 0, n, 0], "<i4").tobytes() + nodes.tobytes() + rows.tobytes()
    return torch.frombuffer(bytearray(b), dtype=torch.uint8).cuda()


def chain_case(V, dev, g, boost=13.0):
    """A chain of 8 nodes: target logits [8, V] (row d leaning towards row d's candidates), draft scores per row,
    candidates (draw order: the draft token first), the chain sampler's draft logits [7, V] and input ids."""
    cands = torch.stack([torch.randperm(V, device=dev, generator=g)[:K] for _ in range(8)])
    x = torch.randn(8, K, device=dev, generator=g) * 1.5
    q = torch.softmax(x, -1)
    logits = torch.randn(8, V, device=dev, generator=g)
    logits.scatter_add_(1, cands, torch.randn(8, K, device=dev, generator=g) + boost)
    logits = logits.to(torch.bfloat16)
    tokens = [7] + [int(cands[d - 1, 0]) for d in range(1, 8)]
    tb = make_tb([-1] + list(range(7)), tokens, cands.int().cpu().numpy(), q.cpu().numpy())
    draft = torch.full((7, V), -math.inf, device=dev)
    draft.scatter_(1, cands[:7], x[:7])
    ids = torch.tensor(tokens + [0] * 8, dtype=torch.int32, device=dev)
    return logits, tb, draft, ids


def test_chain(ext, dev, V=248320, seeds=400):
    """A chain-shaped tree through the tree phases vs the chain sampler (spec_sample.cuh) on the same inputs/seeds."""
    g = torch.Generator(device=dev).manual_seed(3)
    for top_p in (1.0, 0.95):
        st = Step(ext, 8, V, dev)
        same = lens = tot = 0
        for case in range(seeds // 50):
            logits, tb, draft, ids = chain_case(V, dev, g)
            st.input_ids.copy_(ids)
            for seed in range(50):
                sd = 1000 * case + seed
                a = st.run(0, logits, tb, sd, top_p, draft)
                b = st.run(1, logits, tb, sd, top_p)
                same += a[0] == b[0] and a[2] == b[2]
                assert b[1] == list(range(len(b[0]))), b
                lens += len(b[0])
                tot += 1
        print(f"chain T=1 top_p={top_p}: tree phases == chain sampler on {same}/{tot} (seed, input) pairs "
              f"(mean tokens {lens / tot:.2f})")
        assert same >= 0.98 * tot


M32 = 0xFFFFFFFF


def philox_randint(seed, off):
    c0, c1, c2, c3 = off & M32, (off >> 32) & M32, 0, 0
    k0, k1 = seed & M32, (seed >> 32) & M32
    for _ in range(10):
        pb, pa = 0xCD9E8D57 * c2, 0xD2511F53 * c0
        c0, c2, c1, c3 = (pb >> 32) ^ c1 ^ k0, (pa >> 32) ^ c3 ^ k1, pb & M32, pa & M32
        k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
    return c0


def tl_rand32(seed, off):
    x = philox_randint(seed, off)
    x = x - (1 << 32) if x >> 31 else x
    y = x ^ (x >> 31)
    return max(np.float32(y) * np.float32(4.6566127342e-10), np.float32(4.6566127342e-10))


def nucleus_probs(row, top_p):
    """p of a logits row over its top-p nucleus (spec_sample.cuh: by logit desc, of equal logits the higher index
    first, kept while the mass above is below top_p), float64 numpy."""
    x = row.double()
    order = torch.sort(x.flip(0), descending=True, stable=True).indices  # (equal logits: the higher index first)
    order = x.numel() - 1 - order
    e = torch.exp(x - x.max())
    above = torch.cumsum(e[order], 0) - e[order]
    keep = torch.zeros_like(x, dtype=torch.bool)
    keep[order] = above < top_p * e.sum() if top_p < 1 else True
    p = torch.where(keep, e, 0.0)
    return (p / p.sum()).cpu().numpy()


def sgl_walk(nodes, rows, probs, coins):
    """sglang's _dflash_tree_rrs_kernel walk (accepted nodes), float32, with the given coins [depth][rank]."""
    u, path = 0, [0]
    while True:
        nd = nodes[u]
        if nd["nchild"] == 0:
            return path
        R = probs[u][rows[u]["cand"]].astype(np.float32)
        mnc, qv, nm, qused = max(np.float32(1) - R.sum(), 0), rows[u]["q"], np.float32(1), np.float32(0)
        acc = -1
        for i in range(int(nd["nchild"])):
            s = max(R.sum() + nm * mnc, np.float32(1e-20))
            q_rem = np.where(np.arange(K) >= i, qv / max(np.float32(1) - qused, np.float32(1e-20)), 0).astype(np.float32)
            if q_rem[i] > 0 and coins[nd["depth"]][i] * q_rem[i] < R[i] / s:
                acc = int(nd["first"]) + i
                break
            R, nm, qused = np.maximum(R / s - q_rem, 0).astype(np.float32), nm / s, qused + qv[i]
        if acc < 0:
            return path
        path.append(acc)
        u = acc


def test_rrs(ext, dev, V=248320, n=60):
    """The walk vs sglang's RRS walk on the same tree, target, q and coins (the kernel's Philox coins)."""
    g = torch.Generator(device=dev).manual_seed(4)
    for budget in (16, 12):
        st = Step(ext, budget, V, dev)
        same = tot = 0
        lens = []
        for trial in range(n):
            scores, cand, anchor = lattice(1, 0.8, dev, V, g=g)
            tb = new_tb(1, budget)
            ext.build(scores, cand, anchor, torch.tensor([trial + 77], device=dev), POS0 + 1, 1.0, tb)
            _, nodes, rows = parse(tb[0])
            logits = torch.randn(budget, V, device=dev, generator=g)
            for i in range(budget):  # lean towards the node's candidates
                c = torch.tensor(rows[i]["cand"].astype(np.int64), device=dev)
                logits[i, c] += 13.0 + torch.randn(K, device=dev, generator=g)
            logits = logits.to(torch.bfloat16)
            seed = 12345 + trial
            t0 = time.time()
            sampled, path, _ = st.run(1, logits, tb[0], seed, 0.95)
            if os.environ.get("SAMP_DEBUG"):
                print("trial", trial, f"{time.time() - t0:.3f}s", sampled, path, flush=True)
            coins = [[tl_rand32(seed, (POS0 + d) | (k << 32)) for k in range(K)] for d in range(8)]
            probs = [nucleus_probs(logits[i].float(), 0.95) for i in range(budget)]
            want = sgl_walk(nodes, rows, probs, coins)
            same += path == want
            tot += 1
            lens.append(len(sampled))
        print(f"rrs B={budget}: accepted path == sglang's walk on {same}/{tot} (mean tokens {np.mean(lens):.2f})")
        assert same >= 0.98 * tot


def chi2(counts, p, min_expected=20):
    """(chi-square, dof) of counts against p, bins of small expectation merged."""
    n = counts.sum()
    e = p * n
    big = e >= min_expected
    obs = np.append(counts[big], counts[~big].sum())
    exp = np.append(e[big], e[~big].sum())
    keep = exp > 0
    stat = (((obs - exp) ** 2)[keep] / exp[keep]).sum()
    return stat, keep.sum() - 1


def test_dist(ext, dev, draws, V=4096):
    """Lossless: over draws of the whole step (tree from fresh noise, verify), the first token ~ p_root and the token
    after an accepted node c ~ p_c (target: a table row per (depth, last token))."""
    g = torch.Generator(device=dev).manual_seed(5)
    for budget, shape, top_p, scale in ((8, 1, 1.0, 1.0), (16, 0, 1.0, 0.6), (16, 0, 0.95, 0.6), (12, 0, 0.95, 1.0), (16, 0, 0.95, 2.0),
                                          (16, 0, 1.0, 1.5)):
        st = Step(ext, budget, V, dev)
        scores, cand, anchor = lattice(1, scale, dev, V, g=g)
        table = torch.randn(1 + NS * K, V, device=dev, generator=g) * 1.5
        table[0, cand[0, 0]] += 6.0 + torch.randn(K, device=dev, generator=g)
        for d in range(1, NS):
            for c in range(K):
                table[1 + (d - 1) * K + c, cand[0, d]] += 6.0 + torch.randn(K, device=dev, generator=g)
        table = table.to(torch.bfloat16)
        tb = new_tb(1, budget, shape)[0]
        ext.build(scores, cand, anchor, torch.tensor([0], device=dev), POS0 + 1, 1.0, tb[None])
        _, nodes, _ = parse(tb)
        shape_s = "children per inner node %s, depth %d" % ([int(x["nchild"]) for x in nodes if x["nchild"]],
                                                          int(nodes["depth"].max()))
        seeds = torch.randint(0, 2**62, (draws,), device=dev, generator=g)
        t0 = time.time()
        out_s, out_n, _ = ext.draws(1, scores, cand, anchor, table, seeds, POS0 + 1, 1.0, top_p, tb, st.chunks,
                                    st.scratch, st.positions, st.lidx, st.input_ids, st.nsm)
        out_s, out_n = out_s.cpu().numpy(), out_n.cpu().numpy()
        dt = time.time() - t0
        cidx = {int(t): c for c, t in enumerate(cand[0, 0].tolist())}
        res = []
        # depth 1
        stat, dof = chi2(np.bincount(out_s[:, 0], minlength=V), nucleus_probs(table[0].float(), top_p))
        res.append(("d1", draws, stat, dof))
        # depth 2: after the root's most frequent accepted children; depth 3 after the most frequent depth-2 pair
        acc1 = out_n >= 2
        firsts = collections_top(out_s[acc1, 0], 3)
        for t in firsts:
            sel = acc1 & (out_s[:, 0] == t)
            row = 1 + cidx[t]
            stat, dof = chi2(np.bincount(out_s[sel, 1], minlength=V), nucleus_probs(table[row].float(), top_p))
            res.append((f"d2|{t}", int(sel.sum()), stat, dof))
        acc2 = out_n >= 3
        if acc2.sum() > 2000:
            pairs = out_s[acc2, 0].astype(np.int64) * V + out_s[acc2, 1]
            pr = collections_top(pairs, 1)[0]
            t1, t2 = divmod(int(pr), V)
            sel = acc2 & (out_s[:, 0] == t1) & (out_s[:, 1] == t2)
            row = 1 + K + cand[0, 1].tolist().index(t2)
            stat, dof = chi2(np.bincount(out_s[sel, 2], minlength=V), nucleus_probs(table[row].float(), top_p))
            res.append((f"d3|{t1},{t2}", int(sel.sum()), stat, dof))
        ok = all((s - d) / math.sqrt(2 * d) < 5 for _, _, s, d in res)
        print(f"dist B={budget} {'chain' if shape else 'best'} ({shape_s}) top_p={top_p}: {draws} draws in "
              f"{dt:.0f}s, mean tokens {out_n.mean():.2f}; " +
              ", ".join(f"{name} n={m} chi2/dof={s:.0f}/{d}" for name, m, s, d in res) + (" OK" if ok else " FAIL"))
        assert ok


def collections_top(x, k):
    v, c = np.unique(x, return_counts=True)
    return v[np.argsort(-c)[:k]].tolist()


def test_time(ext, dev, V=248320, iters=300, kind="lm"):
    """CUDA-event time per step launch (phases A, B, C with their grid barriers) on every SM."""
    g = torch.Generator(device=dev).manual_seed(6)
    if kind == "normal":  # (every token within the nucleus' window: the histograms' worst case)
        logits16 = (torch.randn(16, V, device=dev, generator=g) * 2).to(torch.bfloat16)
    else:  # an LM-like row: a bulk N(0, 2.5) and a head of 64 tokens 8..18 above it
        logits16 = torch.randn(16, V, device=dev, generator=g) * 2.5
        head = torch.randint(0, V, (16, 64), device=dev, generator=g)
        logits16.scatter_add_(1, head, 8 + 10 * torch.rand(16, 64, device=dev, generator=g))
        logits16 = logits16.to(torch.bfloat16)
    scores, cand, anchor = lattice(1, 0.8, dev, V, g=g)
    tbs = {}
    for b in (8, 16):
        tbs[b] = new_tb(1, b)
        ext.build(scores, cand, anchor, torch.tensor([1], device=dev), POS0 + 1, 1.0, tbs[b])
    lc, tbc, draft, ids = chain_case(V, dev, g)
    lc = logits16[:8].clone()  # (the chain's draft logits as chain_case's, the target's as the tree's)

    def bench(st, mode, logits, tb, top_p, draft=None):
        st.run(mode, logits, tb, 1, top_p, draft, iters=20)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        st.run(mode, logits, tb, 1, top_p, draft, iters=iters)
        e1.record()
        torch.cuda.synchronize()
        phases = []  # (CTA 0's view: A with the launch's start, B, C; inside B: loads, walk, slice) median
        for _ in range(50):
            st.run(mode, logits, tb, 1, top_p, draft, iters=1)
            s = st.scratch[14].tolist()
            t = ext.tree_stamps()
            inner = [(t[4] - s[1]) / 1000, (t[5] - t[4]) / 1000, (t[6] - t[5]) / 1000] if mode == 1 else [0, 0, 0]
            phases.append([(s[i + 1] - s[i]) / 1000 for i in range(3)] + inner)
        return e0.elapsed_time(e1) / iters * 1000, np.median(np.array(phases), 0)

    rows = []
    for top_p in (0.95, 1.0):
        st8 = Step(ext, 8, V, dev)
        st8.input_ids.copy_(ids)
        rows.append((f"chain sampler T=8 (today), chunks {st8.chunks}", top_p, bench(st8, 0, lc, tbc, top_p, draft)))
        rows.append((f"tree B=8, chunks {st8.chunks}", top_p, bench(st8, 1, logits16[:8], tbs[8][0], top_p)))
        for ch in (None, 18):
            st = Step(ext, 16, V, dev, chunks=ch)
            rows.append((f"tree B=16, chunks {st.chunks} ({math.ceil(16 * st.chunks / st.nsm)} items/SM)", top_p,
                         bench(st, 1, logits16, tbs[16][0], top_p)))
    st16 = Step(ext, 16, V, dev)
    rows.append(("greedy tree B=16", None, bench(st16, 2, logits16, tbs[16][0], 1.0)))
    rows.append(("greedy tree B=8", None, bench(st8, 2, logits16[:8], tbs[8][0], 1.0)))
    for name, tp, (us, ph) in rows:
        print(f"time[{kind}] {name:45s} top_p={tp}: {us:6.1f} us/launch (A {ph[0]:5.1f}, B {ph[1]:5.1f} [loads {ph[3]:.1f} "
              f"walk {ph[4]:.1f} slice {ph[5]:.1f}], C {ph[2]:4.1f})")


def test_time_normal(ext, dev):
    test_time(ext, dev, kind="normal")


TESTS = {"time_normal": test_time_normal, "build": test_build, "greedy": test_greedy, "chain": test_chain, "rrs": test_rrs, "dist": test_dist,
         "time": test_time}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(TESTS))
    ap.add_argument("--draws", type=int, default=200000)
    args = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    ext = load_ext()
    print(f"built in {time.time() - t0:.0f}s, smem {ext.smem_bytes()} B")
    for name in args.only.split(","):
        TESTS[name](ext, dev) if name not in ("dist",) else TESTS[name](ext, dev, args.draws)


if __name__ == "__main__":
    main()
