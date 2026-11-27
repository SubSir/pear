"""Debug-only: a branching tree step's logits against chain steps over its root paths (mk_bench's synthetic model).

Each scenario starts from the same state (a chain prefix of 8 tokens, the first step), then runs either the tree step
(SR_TREE = 16, row i = node i) or a chain step over one root path's tokens; node i's logits row must match the chain
row of its depth up to the numerics of the tree cores (masked attention, the GDN tree core): a wrong mask, position,
conv window or state gives unrelated rows. Per node: max |diff| / max |logit| and the argmax agreement.

  PYTHONPATH=<checkout> TORCH_EXTENSIONS_DIR=<own dir> python tree/debug/tree_logits_check.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gdn_tree_e2e as E  # noqa: E402
import mk_bench as B  # noqa: E402

from pear.models.qwen3_5.deploy.blackwell.nvfp4 import step as S  # noqa: E402
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension  # noqa: E402

# a 16-node BFS tree of depth <= 7 (best-first-like: a wide root, a long rank-0 chain)
PARENT = [-1, 0, 0, 0, 1, 1, 2, 4, 4, 5, 7, 7, 10, 10, 12, 14]


def main():
    import os

    B.POS = int(os.environ.get("INT_POS", B.POS))  # (a position whose step rows cross a KV page / block boundary)
    if os.environ.get("INT_CHAIN16"):  # (a 16-node chain: depth 15, the T = 16 chain's rows)
        PARENT[:] = list(range(-1, 15))
    import types

    BlackwellNvfp4Extension.load()
    dev = torch.device("cuda", 0)
    view = B.model_view(dev)
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    draft = types.SimpleNamespace(schedule=types.SimpleNamespace(relocated=lambda base: [[] for _ in range(n_sm)]))
    step = S.DecodeStep(view, dev, draft)
    gdn = [(c.ssm_state, c.conv_state) for c in (layer.core for layer in view.layers) if isinstance(c, S.GDNCore)]
    snap = [(s.clone(), c.clone()) for s, c in gdn]
    kv = [layer.core.kv_cache for layer in view.layers if isinstance(layer.core, S.AttentionCore)]
    kv_snap = [k.clone() for k in kv]

    ops = torch.ops.pear_deploy_blackwell_nvfp4
    run_op, extra = ops.run, {}

    def run(*args):
        words = args[10].numpy()
        for w, v in extra.items():
            words[w] = v
        return run_op(*args)

    ops.run = run

    def set64(w, v):
        i32 = lambda x: x - (1 << 32) if x >= 1 << 31 else x  # noqa: E731
        extra[w], extra[w + 1] = i32(v & 0xFFFFFFFF), i32(v >> 32)

    g = torch.Generator(device=dev).manual_seed(7)
    prefix = torch.randint(0, B.VOCAB, (8,), dtype=torch.int32, device=dev, generator=g)
    toks = torch.randint(0, B.VOCAB, (16,), dtype=torch.int32, device=dev, generator=g)
    tb = E.tree_buf(PARENT, dev)
    committed = torch.tensor([8], dtype=torch.int32, device=dev)

    def scenario(step_toks, tree):
        for (s, c), (s0, c0) in zip(gdn, snap):
            s.copy_(s0), c.copy_(c0)
        for k, k0 in zip(kv, kv_snap):
            k.copy_(k0)
        out = None
        for k, t in enumerate((prefix, step_toks)):
            extra.clear()
            if k == 1 and tree:
                extra[S.SR_TREE] = len(PARENT)
                set64(S.SR_TREE_PTR, tb.data_ptr())
            step.launch(token_ptr=t.data_ptr(), pos=B.POS, mpos=[B.POS] * 3, n_tok=t.numel(), gdnt_first=k == 0,
                        gdnt_parity=k & 1, committed_ptr=committed.data_ptr())
            torch.cuda.synchronize()
            out = step.logits[: t.numel()].float().clone()
        return out

    lt = scenario(toks, True)
    leaves = [i for i in range(len(PARENT)) if i not in PARENT]
    worst = 0.0
    for leaf in leaves:
        path, n = [], leaf
        while n >= 0:
            path.append(n)
            n = PARENT[n]
        path.reverse()
        lc = scenario(toks[path].contiguous(), False)
        for d, node in enumerate(path):
            a, b = lt[node], lc[d]
            rel = ((a - b).abs().max() / b.abs().max()).item()
            worst = max(worst, rel)
            print(f"leaf {leaf} node {node} depth {d}: rel diff {rel:.2e}, argmax tree {a.argmax().item()} "
                  f"chain {b.argmax().item()}")
    print(f"worst rel diff {worst:.2e}")


if __name__ == "__main__":
    main()
