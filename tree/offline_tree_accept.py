"""Offline accept length of DFlash2 draft trees vs verify budget, exact for target-only tree verify.

Target-only verify samples the target's token at each tree node and goes on iff it is a child there, so matching the
draft tree against one trajectory sampled from the target gives the exact accept distribution (greedy at T=0). Per
committed position s the draft proposes a block (anchor ids[s] + 7 masks), the selector lattice (top-16 per depth,
pairwise transitions) is searched best-first by path probability, and for each budget B (B-1 draft nodes + the root)
the accept is the deepest node of the true continuation among the first B-1 nodes popped. Walks per budget then give
the mean tokens per verify step.

Needs the DFlash2 reference (dflash/model.py) on PYTHONPATH.

  python tree/offline_tree_accept.py --target <bf16 ckpt> --draft <DFlash2 ckpt> --n 8 --max-new 1024 \
      --budgets 8 16 32 64 128 --temperature 1.0 --top-p 0.95 --out acc.json
"""

import argparse
import collections
import heapq
import json
import math

import numpy as np

import torch
from dflash.model import (
    DFlash2DraftModel,
    _sampling_probs,
    _output_head,
    _raw_input_embeddings,
    _draft_value,
    dflash_generate,
    extract_context_feature,
)
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

PROMPTS = [
    "A robot arm must stack three blocks (red on green on blue) that start scattered on a table. Think through the "
    "sequence of grasps and placements step by step, then give the plan as a numbered list.",
    "Write a Python function that computes inverse kinematics for a 2-link planar arm with link lengths l1, l2, "
    "returning both elbow-up and elbow-down solutions. Explain the math first.",
    "The gripper is at (12.0, -3.5, 20.0) cm and the target mug handle is at (18.2, 4.1, 9.7) cm. Plan a collision-free "
    "approach in at most four moves, reasoning about clearance above the table at z=0.",
    "Solve: a box slides down a 30 degree incline with friction coefficient 0.2 from rest over 3 m. Find its speed at "
    "the bottom, showing every step.",
    "Explain how a PID controller for a robot joint should be tuned, and what goes wrong with too much integral gain.",
    "A camera sees a drawer handle 40 px left of image center at 0.6 m depth with a 60 degree horizontal FOV over 640 "
    "px. Compute the lateral offset in cm, then describe how to open the drawer.",
    "List the steps to fold a towel with two robot arms, and for each step say which arm moves and why.",
    "Prove that the sum of the first n odd numbers is n^2, then give an intuition a robot planner could use.",
]


def prompt_messages(prompt_set, i):
    """The chat messages of prompt i of the set."""
    if prompt_set == "generic":
        return [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]
    from bench_prompts import messages

    return messages(prompt_set, i)


@torch.inference_mode()
def lattice(draft, target, feats, ids, s, temperature):
    """The selector lattice at committed position s: depth-0 log-probs [K] from the anchor, transitions [D-1, K, K]
    (row j: from candidate j of the previous depth), and the candidates [D, K]."""
    D = draft.block_size - 1
    block = torch.full((1, D + 1), draft.mask_token_id, dtype=torch.long, device=ids.device)
    block[0, 0] = ids[s]
    noise = _raw_input_embeddings(target, block, float(_draft_value(draft.config, "input_embedding_scale", 1.0)))
    pos = torch.arange(s + D + 1, device=ids.device)[None]
    h = draft(target_hidden=feats[None, :s], noise_embedding=noise, position_ids=pos)[0, 1:]  # [D, H]
    logits = draft.compute_logits(h, _output_head(target)).float()
    sel = draft.candidate_selector
    unary, cand = torch.topk(logits, sel.top_k, dim=-1, sorted=False)  # [D, K]
    hp = sel.hidden_projection(h).float()  # [D, R]
    succ = sel.successor_codebook(cand).float()  # [D, K, R]
    pred_anchor = sel.predecessor_codebook(ids[s]).float()  # [R]
    s0 = unary[0] + succ[0] @ (pred_anchor * hp[0])
    pred = sel.predecessor_codebook(cand[:-1]).float()  # [D-1, K, R]
    trans = unary[1:, None, :] + torch.einsum("djr,dkr->djk", pred * hp[1:, None, :], succ[1:])
    t = max(temperature, 1e-6) if temperature > 0 else 1.0
    lp0 = torch.log_softmax(s0 / t, -1)
    lpt = torch.log_softmax(trans / t, -1)
    return lp0.cpu(), lpt.cpu(), cand.cpu()


def pop_index_of_true_path(lp0, lpt, cand, truth, max_nodes, greedy_chain=False):
    """Best-first over the lattice (children of a node never beat it, so the first n pops are the top-n prefix-closed
    tree). Returns, for each depth of the true continuation, the pop index of its node (inf once it falls out)."""
    D, K = cand.shape
    lp0, lpt, cand = lp0.tolist(), lpt.tolist(), cand.tolist()
    true_k = [cand[d].index(truth[d]) if truth[d] in cand[d] else -1 for d in range(D)]
    out = [math.inf] * D
    if greedy_chain:  # the selector's argmax path, one node per depth
        j = max(range(K), key=lambda k: lp0[k])
        for d in range(D):
            if d > 0:
                j = max(range(K), key=lambda k: lpt[d - 1][jprev][k])
            if j != true_k[d]:
                break
            out[d] = d
            jprev = j
        return out
    # lazily: a node's children in score order, each pushed once its previous sibling is popped
    orders = {}

    def order(d, k):  # the children of candidate k at depth d (d = -1: the root's), best first
        if (d, k) not in orders:
            row = lp0 if d < 0 else lpt[d][k]
            orders[d, k] = sorted(range(K), key=lambda c: -row[c])
        return orders[d, k]

    def child_lp(d, k, c):
        return lp0[c] if d < 0 else lpt[d][k][c]

    # (-logp of the parent's next child, parent depth, parent cand, parent logp, rank, parent on the true path)
    heap = [(-child_lp(-1, 0, order(-1, 0)[0]), -1, 0, 0.0, 0, True)]
    for n in range(max_nodes):
        if not heap:
            break
        neg, pd, pk, plp, rank, p_true = heapq.heappop(heap)
        d, c = pd + 1, order(pd, pk)[rank]
        on_true = p_true and c == true_k[d]
        if on_true:
            out[d] = n
        if rank + 1 < K:
            heapq.heappush(heap, (-(plp + child_lp(pd, pk, order(pd, pk)[rank + 1])), pd, pk, plp, rank + 1, p_true))
        if d + 1 < D:
            heapq.heappush(heap, (-(-neg + child_lp(d, c, order(d, c)[0])), d, c, -neg, 0, on_true))
    return out


@torch.inference_mode()
def lattice_scored(draft, target, feats, ids, s, temperature, score, tau, k_marg):
    """The tree builder's scores (draft-only, so any is lossless under target-only verify): 'selector' the selector's
    transitions softened by tau; 'marginal' DDTree's per-position marginals of the draft logits over their top k_marg
    (a child's score independent of its parent)."""
    if score == "selector":
        lp0, lpt, cand = lattice(draft, target, feats, ids, s, temperature * tau if temperature > 0 else tau)
        return lp0, lpt, cand
    D = draft.block_size - 1
    block = torch.full((1, D + 1), draft.mask_token_id, dtype=torch.long, device=ids.device)
    block[0, 0] = ids[s]
    noise = _raw_input_embeddings(target, block, float(_draft_value(draft.config, "input_embedding_scale", 1.0)))
    pos = torch.arange(s + D + 1, device=ids.device)[None]
    h = draft(target_hidden=feats[None, :s], noise_embedding=noise, position_ids=pos)[0, 1:]
    logits = draft.compute_logits(h, _output_head(target)).float()
    lm = torch.log_softmax(logits / (max(temperature, 1e-6) if temperature > 0 else 1.0) / tau, -1)
    top, cand = torch.topk(lm, k_marg, dim=-1)  # [D, K]
    lpt = top[1:, None, :].expand(D - 1, k_marg, k_marg)
    return top[0].cpu(), lpt.cpu(), cand.cpu()


WIDTHS = (1, 2, 4, 8, 16)


def rrs_accept(prow, cand_d, lq, y, mc):
    """Sampled trees, lossless by recursive rejection sampling without replacement (children: Gumbel-top-w of the
    selector's q; reject c: p <- norm(max(p - q, 0)), c out of q). For each width w in WIDTHS, the probability that
    the target's token y (a sample of p) is emitted by accepting a child, over p(y): the step's continue probability
    on a trajectory sampled from p. q lives on the 16 candidates, so only they and the mass outside move."""
    K = cand_d.shape[0]
    hit = (cand_d == y).nonzero()
    py = float(prow[y])
    if hit.numel() == 0 or py <= 0:
        return [0.0] * len(WIDTHS)
    iy = int(hit[0])
    q = lq.float().exp().to(prow.device)
    order = torch.argsort(lq.to(prow.device)[None] - torch.log(-torch.log(torch.rand(mc, K, device=prow.device))),
                          dim=-1, descending=True)
    pc = prow[cand_d.to(prow.device)].float()[None].expand(mc, K).clone()
    out = (1.0 - pc.sum(-1)).clamp_min(0.0)
    z = torch.ones(mc, device=prow.device)
    qrem = q[None].expand(mc, K).clone()
    reach = torch.ones(mc, device=prow.device)
    contrib = torch.zeros(mc, device=prow.device)
    cum = []
    for i in range(max(WIDTHS)):
        c = order[:, i : i + 1]
        qn = qrem / qrem.sum(-1, keepdim=True)
        pn = pc / z.clamp_min(1e-12)[:, None]
        acc = (pn.gather(1, c) / qn.gather(1, c)).clamp(max=1.0)[:, 0]
        contrib += reach * acc * (c[:, 0] == iy)
        cum.append(float(contrib.mean()))
        reach *= 1.0 - acc
        pc = (pn - qn).clamp_min(0.0)
        out = out / z.clamp_min(1e-12)
        z = pc.sum(-1) + out
        qrem.scatter_(1, c, 0.0)
    return [min(1.0, cum[w - 1] / py) for w in WIDTHS]


def rank_tree(lp0, lpt, K, D, max_nodes):
    """The deterministic best-first tree as rank paths: [(ranks from the root, pop index)], a node's children popped
    in score order (rank 0 first)."""
    lp0, lpt = lp0.tolist(), lpt.tolist()
    orders = {}

    def order(d, k):
        if (d, k) not in orders:
            row = lp0 if d < 0 else lpt[d][k]
            orders[d, k] = sorted(range(K), key=lambda c: -row[c])
        return orders[d, k]

    def child_lp(d, k, c):
        return lp0[c] if d < 0 else lpt[d][k][c]

    nodes = []
    heap = [(-child_lp(-1, 0, order(-1, 0)[0]), -1, 0, 0.0, 0, ())]
    for n in range(max_nodes):
        if not heap:
            break
        neg, pd, pk, plp, rank, path = heapq.heappop(heap)
        d, c = pd + 1, order(pd, pk)[rank]
        nodes.append((path + (rank,), n))
        if rank + 1 < K:
            heapq.heappush(heap, (-(plp + child_lp(pd, pk, order(pd, pk)[rank + 1])), pd, pk, plp, rank + 1, path))
        if d + 1 < D:
            heapq.heappush(heap, (-(-neg + child_lp(d, c, order(d, c)[0])), d, c, -neg, 0, path + (rank,)))
    return nodes


def ranked_rrs_tables(lp0, lpt, cand, truth, pcs, outs, pys, budgets, n_samples, rng):
    """sglang's sampled tree (dflash2-tree-verify build_selector_tree_sampled): the shape, how many children each node
    keeps by rank, from the unperturbed best-first tree; a node's children are the first draws without replacement
    (Gumbel-top-k) of its own q, verified by recursive rejection sampling in draw order. Per budget, P(reach depth
    d + 1 | trajectory) = E_draws[prod emit_j] / prod p(y_j)."""
    D, K = cand.shape
    lq0, lqt = lp0.numpy().astype(np.float64), lpt.numpy().astype(np.float64)
    true_k = [int((cand[d] == truth[d]).nonzero()[0]) if truth[d] in cand[d].tolist() else -1 for d in range(D)]
    nodes = rank_tree(lp0, lpt, K, D, max(budgets) - 1)
    out = []
    for b in budgets:
        kids = collections.Counter(path[:-1] for path, pop in nodes if pop < b - 1)  # rank path -> children
        num = np.zeros(D)
        for _ in range(n_samples):
            path, prod = (), 1.0
            for d in range(D):
                k = kids.get(path, 0)
                if k == 0 or truth[d] < 0 or true_k[d] < 0 or d >= len(pys) or pys[d] <= 0:
                    break
                lq = lq0 if d == 0 else lqt[d - 1][true_k[d - 1]]
                drawn = list(np.argsort(-(lq + rng.gumbel(size=K)))[:k])
                if true_k[d] not in drawn:
                    break
                prod *= rrs_emit(drawn, np.exp(lq), pcs[d], outs[d], true_k[d])
                num[d] += prod
                path += (drawn.index(true_k[d]),)
        reach, denom = [], 1.0
        for d in range(D):
            if d >= len(pys) or pys[d] <= 0:
                break
            denom *= pys[d]
            val = min(1.0, num[d] / n_samples / denom)
            reach.append(min(val, reach[-1]) if reach else val)
        out.append(reach)
    return out


def budget(shape):
    """Verify tokens of a tree with shape[d] children per node at depth d: the root and every node."""
    n, width = 1, 1
    for w in shape:
        width *= w
        n += width
    return n


def rrs_emit(order, q, pc, out, iy):
    """P(y = candidate iy is emitted by accepting one of the children `order` (candidate indices, the draw order) under
    recursive rejection sampling without replacement; q: the draft's probs on the candidates, pc / out: the target's
    probs on them and the mass outside."""
    qrem, pc, z, reach, contrib = q.copy(), pc.copy(), 1.0, 1.0, 0.0
    for c in order:
        qn = qrem / qrem.sum()
        pn = pc / max(z, 1e-12)
        acc = min(1.0, pn[c] / qn[c])
        if c == iy:
            contrib += reach * acc
        reach *= 1.0 - acc
        out = out / max(z, 1e-12)
        pc = np.clip(pn - qn, 0.0, None)
        z = pc.sum() + out
        qrem[c] = 0.0
    return contrib


def sbs_tables(lp0, lpt, cand, truth, pcs, outs, pys, budgets, n_samples, rng):
    """Confidence trees with sampled children: best-first top-(B-1) nodes by path probability, a node's children made
    available in a Gumbel-top order of its q (draws without replacement; the next one only once the previous is in),
    verified by RRS in that order. Per tree sample and budget, the continue probability at each depth of the
    trajectory: per budget, P(reach depth d + 1) for each d."""
    D, K = cand.shape
    lq0, lqt = lp0.numpy().astype(np.float64), lpt.numpy().astype(np.float64)
    true_k = [int((cand[d] == truth[d]).nonzero()[0]) if truth[d] in cand[d].tolist() else -1 for d in range(D)]
    maxb = max(budgets)
    out = []
    for _ in range(n_samples):
        # node: (depth, cand idx, log path prob, children order, next child rank); root: depth -1
        nodes = [(-1, -1, 0.0, np.argsort(-(lq0 + rng.gumbel(size=K))), 0)]
        heap = [(-(lq0[nodes[0][3][0]]), 0)]  # (-score of the parent's next child, parent node id)
        true_node = {-1: 0}  # depth -> node id on the trajectory path
        children = {0: []}  # trajectory node id -> [(cand idx, pop index)]
        for pop in range(maxb - 1):
            if not heap:
                break
            neg, pid = heapq.heappop(heap)
            pd, pk, plp, porder, prank = nodes[pid]
            k = int(porder[prank])
            d = pd + 1
            nid = len(nodes)
            corder = np.argsort(-(lqt[d][k] + rng.gumbel(size=K))) if d + 1 < D else None
            nodes.append((d, k, -neg, corder, 0))
            if pid in children:
                children[pid].append((k, pop))
                if true_node.get(pd) == pid and k == true_k[d]:
                    true_node[d] = nid
                    children[nid] = []
            # the parent's next child, then this node's first child
            if prank + 1 < K:
                nodes[pid] = (pd, pk, plp, porder, prank + 1)
                parent_lq = lq0 if pd < 0 else lqt[pd][pk]
                heapq.heappush(heap, (-(plp + parent_lq[porder[prank + 1]]), pid))
            if corder is not None:
                heapq.heappush(heap, (-(-neg + lqt[d][k][corder[0]]), nid))
        per_b = []
        for b in budgets:
            emits = []  # P(y_d emitted by accepting a child | this tree), along the trajectory
            for d in range(D):
                if truth[d] < 0 or true_node.get(d - 1) is None:
                    break
                kids = [k for k, p in children[true_node[d - 1]] if p < b - 1]
                if not kids or true_k[d] < 0 or pys[d] <= 0:  # (p(y) = 0: y outside the re-forwarded nucleus)
                    break
                q = np.exp(lq0 if d == 0 else lqt[d - 1][true_k[d - 1]])
                emits.append(rrs_emit(kids, q, pcs[d], outs[d], true_k[d]))
            per_b.append(emits)
        out.append(per_b)
    # one tree shapes every depth: P(reach depth d + 1 | trajectory) = E_tree[prod_{j<=d} emit_j] / prod_{j<=d} p(y_j)
    reach = []
    for bi in range(len(budgets)):
        r, num = [], np.zeros(D)
        for per_b in out:
            prod = 1.0
            for d, e in enumerate(per_b[bi]):
                prod *= e
                num[d] += prod
        denom = 1.0
        for d in range(D):
            if d >= len(pys) or pys[d] <= 0:
                break
            denom *= pys[d]
            val = min(1.0, num[d] / len(out) / denom)
            r.append(min(val, r[-1]) if r else val)
        reach.append(r)
    return reach


def walk(accept_at, start, end):
    """Tokens per verify step following the accept table from start to end."""
    s, steps, toks = start, 0, 0
    while s < end:
        a = accept_at.get(s)
        if a is None:
            break
        steps += 1
        toks += a + 1
        s += a + 1
    return toks / max(steps, 1), steps


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--offset", type=int, default=0, help="first prompt index (split a run over processes)")
    ap.add_argument("--prompt-set", default="robot",
                    help="robot | gsm8k | math500 | mt-bench (tree/bench_prompts.py) | generic (PROMPTS)")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shapes", nargs="+", default=["1,1,1,1,1,1,1", "2,1,1,1,1,1,1", "4,1,1,1,1,1,1", "2,2,1,1,1,1,1",
                    "2,2,2,1,1,1,1", "4,2,1,1,1,1,1", "8,1,1,1,1,1,1", "4,2,2,1,1,1,1", "4,4,1,1,1,1,1",
                    "16,1,1,1,1,1,1"], help="sampled trees (T > 0): children per node at each depth")
    ap.add_argument("--mc", type=int, default=256, help="sampled children sets per node")
    ap.add_argument("--walks", type=int, default=16, help="random walks per prompt for the sampled trees")
    ap.add_argument("--sbs-budgets", type=int, nargs="+", default=[8, 16, 32, 64, 128],
                    help="confidence trees with sampled children (T > 0): verify budgets")
    ap.add_argument("--sbs-samples", type=int, default=32, help="tree samples per position")
    ap.add_argument("--rank-budgets", type=int, nargs="*", default=[],
                    help="sglang's sampled trees (T > 0): deterministic shape by rank, sampled children, RRS")
    ap.add_argument("--rank-samples", type=int, default=64, help="draw sets per position for --rank-budgets")
    ap.add_argument("--score", choices=["selector", "marginal"], default="selector",
                    help="the deterministic tree's node scores: selector transitions or DDTree's per-position marginals")
    ap.add_argument("--score-tau", type=float, default=1.0, help="softening of the tree's scores (temperature)")
    ap.add_argument("--marginal-k", type=int, default=64, help="candidates per depth for --score marginal")
    ap.add_argument("--skip-sampled", action="store_true", help="only the deterministic trees")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    target = AutoModelForImageTextToText.from_pretrained(a.target, dtype=torch.bfloat16).to(dev).eval()
    draft = DFlash2DraftModel.from_pretrained(a.draft, config=AutoConfig.from_pretrained(a.draft),
                                              dtype=torch.bfloat16).to(dev).eval()
    # the PEAR checkpoint stores the selector's codebooks as bare tensors, the reference as nn.Embedding weights
    import glob
    from safetensors import safe_open
    for f in glob.glob(f"{a.draft}/*.safetensors"):
        with safe_open(f, "pt") as h:
            for name in ("predecessor_codebook", "successor_codebook"):
                if f"candidate_selector.{name}" in h.keys():
                    getattr(draft.candidate_selector, name).weight.data.copy_(h.get_tensor(f"candidate_selector.{name}"))
    tok = AutoTokenizer.from_pretrained(a.target)
    stop = [tok.eos_token_id] if tok.eos_token_id is not None else None
    maxb = max(a.budgets)
    per_b = {b: [] for b in a.budgets}
    per_b["chain_greedy8"] = []
    per_b["ceiling_top16"] = []  # every path through the selector's 16 candidates per depth (unlimited budget)
    per_b["ceiling_top64"] = []  # every path through the draft logits' top 64 per depth
    real_chain = []
    shapes = [tuple(int(x) for x in sh.split(",")) for sh in a.shapes] if a.temperature > 0 and not a.skip_sampled else []
    per_shape = {sh: [] for sh in shapes}
    sbs_budgets = a.sbs_budgets if a.temperature > 0 and not a.skip_sampled else []
    per_sbs = {b: [] for b in sbs_budgets}
    rank_budgets = a.rank_budgets if a.temperature > 0 else []
    per_rank = {b: [] for b in rank_budgets}
    rng = np.random.default_rng(a.seed)
    for i in range(a.n):
        text = tok.apply_chat_template(prompt_messages(a.prompt_set, a.offset + i), tokenize=False,
                                       add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").input_ids.to(dev)
        n_in = inp.shape[1]
        # the draft's context features exactly as the run feeds them (each step's newly committed tokens, from the
        # incremental verify forwards): a teacher-forced re-forward of the whole sequence drifts from them (GDN state)
        recorded = []
        draft_forward = draft.forward

        def spy(*args, **kwargs):
            if kwargs.get("target_hidden") is not None:
                recorded.append(kwargs["target_hidden"])
            return draft_forward(*args, **kwargs)

        # and the target's logits as the run's own forwards produce them (prefill: its last row; each verify: its rows)
        target_logits = []
        target_forward = target.forward

        def spy_target(*args, **kwargs):
            out = target_forward(*args, **kwargs)
            target_logits.append(out.logits[0].to(torch.bfloat16))
            return out

        draft.forward = spy
        if shapes or sbs_budgets or rank_budgets:
            target.forward = spy_target
        res = dflash_generate(draft, target, inp, a.max_new, stop, temperature=a.temperature, top_p=a.top_p,
                              return_stats=True)
        draft.forward = draft_forward
        target.forward = target_forward
        ids = res.output_ids[0]
        real_chain.append(sum(res.acceptance_lengths) / len(res.acceptance_lengths))
        feats = torch.cat(recorded, dim=1)[0]  # context features of tokens 0..len-1
        prows = None
        if shapes or sbs_budgets or rank_budgets:  # the target's sampling distribution after each position (row j: of token j + 1)
            rows = [target_logits[0][-1:]]  # prefill: position n_in - 1
            for k, produced in enumerate(res.acceptance_lengths):  # verify k: positions start .. start + produced - 1
                rows.append(target_logits[1 + k][:produced])
            committed = torch.cat(rows).float()
            prows = torch.zeros(n_in - 1 + committed.shape[0], committed.shape[1], device=committed.device)
            prows[n_in - 1:] = _sampling_probs(committed, a.temperature, a.top_p)
            del target_logits, rows, committed
        rrs, sbs, rk = {}, {}, {}
        L = ids.shape[0]
        D = draft.block_size - 1
        tables = {b: {} for b in per_b}
        for s in range(n_in, min(L - 1, feats.shape[0] + 1)):
            lp0, lpt, cand = lattice(draft, target, feats, ids, s, a.temperature)
            truth = ids[s + 1 : s + 1 + D].tolist()
            truth += [-1] * (D - len(truth))
            if a.score == "selector" and a.score_tau == 1.0:
                pops = pop_index_of_true_path(lp0, lpt, cand, truth, maxb - 1)
            else:
                pops = pop_index_of_true_path(*lattice_scored(draft, target, feats, ids, s, a.temperature, a.score,
                                                              a.score_tau, a.marginal_k), truth, maxb - 1)
            for b in a.budgets:
                m = 0
                while m < D and pops[m] < b - 1:
                    m += 1
                tables[b][s] = m
            g = pop_index_of_true_path(lp0, lpt, cand, truth, 0, greedy_chain=True)
            m = 0
            while m < D and g[m] < math.inf:
                m += 1
            tables["chain_greedy8"][s] = m
            for key, cands in (("ceiling_top16", cand), ("ceiling_top64", None)):
                if cands is None:
                    cands = lattice_scored(draft, target, feats, ids, s, a.temperature, "marginal", 1.0, 64)[2]
                m = 0
                while m < D and truth[m] >= 0 and truth[m] in cands[m].tolist():
                    m += 1
                tables[key][s] = m
            if shapes:  # per depth on the trajectory path: continue probabilities by width
                rows = []
                for d in range(D):
                    if truth[d] < 0:
                        break
                    if d == 0:
                        lq = lp0
                    else:
                        prev = (cand[d - 1] == truth[d - 1]).nonzero()
                        if prev.numel() == 0:
                            break
                        lq = lpt[d - 1][int(prev[0])]
                    if s + d >= prows.shape[0]:
                        break
                    acc = rrs_accept(prows[s + d], cand[d], lq, truth[d], a.mc)
                    rows.append(acc)
                    if acc[-1] == 0.0:
                        break
                rrs[s] = rows
            if sbs_budgets or rank_budgets:
                pcs, outs, pys = [], [], []
                for d in range(D):
                    if truth[d] < 0:
                        break
                    if s + d >= prows.shape[0]:
                        break
                    pr = prows[s + d]
                    pcs.append(pr[cand[d].to(pr.device)].double().cpu().numpy())
                    outs.append(max(0.0, 1.0 - float(pcs[-1].sum())))
                    pys.append(float(pr[truth[d]]))
                tr = truth[: len(pys)] + [-1] * (D - len(pys))
                if sbs_budgets:
                    sbs[s] = sbs_tables(lp0, lpt, cand, tr, pcs, outs, pys, sbs_budgets, a.sbs_samples, rng)
                if rank_budgets:
                    rk[s] = ranked_rrs_tables(lp0, lpt, cand, tr, pcs, outs, pys, rank_budgets, a.rank_samples, rng)
        for sh in shapes:
            tot_tok = tot_steps = 0
            for _ in range(a.walks):
                s, end = n_in, L - 1
                while s < end:
                    rows, m = rrs.get(s, []), 0
                    while m < len(rows) and m < len(sh) and torch.rand(()) < rows[m][WIDTHS.index(sh[m])]:
                        m += 1
                    tot_tok += m + 1
                    tot_steps += 1
                    s += m + 1
            per_shape[sh].append((tot_tok / tot_steps, tot_steps / a.walks))
        for bi, b in enumerate(rank_budgets):
            tot_tok = tot_steps = 0
            for _ in range(a.walks):
                s, end = n_in, L - 1
                while s < end:
                    reach, m = rk.get(s), 0
                    if reach:
                        u = rng.random()
                        while m < len(reach[bi]) and u < reach[bi][m]:
                            m += 1
                    tot_tok += m + 1
                    tot_steps += 1
                    s += m + 1
            per_rank[b].append((tot_tok / tot_steps, tot_steps / a.walks))
        for bi, b in enumerate(sbs_budgets):
            tot_tok = tot_steps = 0
            for _ in range(a.walks):
                s, end = n_in, L - 1
                while s < end:
                    reach, m = sbs.get(s), 0
                    if reach:
                        u = rng.random()  # P(m >= d + 1) = reach[d], non-increasing
                        while m < len(reach[bi]) and u < reach[bi][m]:
                            m += 1
                    tot_tok += m + 1
                    tot_steps += 1
                    s += m + 1
            per_sbs[b].append((tot_tok / tot_steps, tot_steps / a.walks))
        row = {}
        for b in per_b:
            tps, steps = walk(tables[b], n_in, L - 1)
            per_b[b].append((tps, steps))
            row[str(b)] = round(tps, 3)
        srow = {f"{budget(sh)}:{','.join(map(str, sh))}": round(per_shape[sh][-1][0], 3) for sh in shapes}
        srow.update({f"conf{b}": round(per_sbs[b][-1][0], 3) for b in sbs_budgets})
        srow.update({f"sglang{b}": round(per_rank[b][-1][0], 3) for b in rank_budgets})
        print(json.dumps({"prompt": i, "gen_tokens": L - n_in, "real_chain_accept": round(real_chain[-1], 3),
                          "tokens_per_step": row, "sampled_trees": srow}), flush=True)
    summary = {str(b): round(sum(t * s for t, s in v) / max(sum(s for _, s in v), 1), 3) for b, v in per_b.items()}
    summary["real_chain_reference"] = round(sum(real_chain) / len(real_chain), 3)
    for b, v in per_rank.items():
        summary[f"sglang sampled tree B{b}"] = round(sum(t * n for t, n in v) / max(sum(n for _, n in v), 1), 3)
    for b, v in per_sbs.items():
        summary[f"sampled confidence tree B{b}"] = round(sum(t * n for t, n in v) / max(sum(n for _, n in v), 1), 3)
    for sh, v in per_shape.items():
        summary[f"sampled B{budget(sh)} {','.join(map(str, sh))}"] = round(
            sum(t * n for t, n in v) / max(sum(n for _, n in v), 1), 3)
    print("SUMMARY", json.dumps({"temperature": a.temperature, "top_p": a.top_p, "tokens_per_step": summary}),
          flush=True)
    if a.out:
        json.dump({"args": vars(a), "summary": summary}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
