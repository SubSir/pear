"""Debug-only: a branching tree step's commit across steps (mk_bench's synthetic model, no sampler).

Scenario A: prefix (8) -> a 16-node tree step whose accepted path is forced (the ring slot's path / num_sampled, which
OP_KVC reads) -> the next step, replaying the path (GS_PATH_PTR). Scenario B: prefix (8) -> a chain step of 8 rows, the
path's tokens first, ns of them committed -> the same next step. Positions advance by the committed tokens. The next step's logits must be
bit-identical (OP_KVC's moved rows, the GDN path replay and windows), both for a chain next step and a tree one.

  PYTHONPATH=<checkout> TORCH_EXTENSIONS_DIR=<own dir> python tree/debug/tree_commit_check.py
"""

import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gdn_tree_e2e as E  # noqa: E402
import mk_bench as B  # noqa: E402
from tree_logits_check import PARENT  # noqa: E402

from pear.models.qwen3_5.deploy.blackwell.nvfp4 import step as S  # noqa: E402
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension  # noqa: E402

PATHS = ([0, 2, 6], [0, 1, 4, 7, 10, 12, 14], [0, 3], [0, 1, 5, 9], [0])


def main():
    import os

    B.POS = int(os.environ.get("INT_POS", B.POS))  # (a position whose step rows cross a KV page / block boundary)
    BlackwellNvfp4Extension.load()
    dev = torch.device("cuda", 0)
    view = B.model_view(dev)
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    draft = types.SimpleNamespace(schedule=types.SimpleNamespace(relocated=lambda base: [[] for _ in range(n_sm)]))
    step = S.DecodeStep(view, dev, draft)
    gdn = [(c.ssm_state, c.conv_state) for c in (layer.core for layer in view.layers) if isinstance(c, S.GDNCore)]
    kv = [layer.core.kv_cache for layer in view.layers if isinstance(layer.core, S.AttentionCore)]
    snap = [t.clone() for pair in gdn for t in pair] + [k.clone() for k in kv]
    live = [t for pair in gdn for t in pair] + kv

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

    g = torch.Generator(device=dev).manual_seed(11)
    rt = lambda n: torch.randint(0, B.VOCAB, (n,), dtype=torch.int32, device=dev, generator=g)  # noqa: E731
    prefix, toks, nxt8, nxt16, pad = rt(8), rt(16), rt(8), rt(16), rt(8)
    tb = E.tree_buf(PARENT, dev)
    committed = torch.zeros(1, dtype=torch.int32, device=dev)
    ring = step.ss_ring

    def launch(t, k, tree=False, path_ptr=0):
        extra.clear()
        if tree:
            extra[S.SR_TREE] = t.numel()
            set64(S.SR_TREE_PTR, tb.data_ptr())
        if path_ptr:
            set64(S.SR_GDNT + S.GS_PATH_PTR, path_ptr)
        step.launch(token_ptr=t.data_ptr(), pos=int(view.num_computed[0]), mpos=[int(view.num_computed[0])] * 3,
                    n_tok=t.numel(), gdnt_first=k == 0, gdnt_parity=k & 1, committed_ptr=committed.data_ptr())
        torch.cuda.synchronize()
        return step.logits[: t.numel()].clone()

    def scenario(path, is_tree, next_tree):
        for t, t0 in zip(live, snap):
            t.copy_(t0)
        view.num_computed.fill_(B.POS)
        launch(prefix, 0)
        view.num_computed += 8
        committed.fill_(8)
        path_t = torch.full((S.TREE_MAX,), -1, dtype=torch.int32, device=dev)
        path_t[: len(path)] = torch.tensor(path, dtype=torch.int32)
        if is_tree:  # (OP_KVC reads ring slot 0: no sampler words in these launches)
            ring["path"][0].copy_(path_t)
            ring["num_sampled"][0] = len(path)
            launch(toks, 1, tree=True)
        else:
            # (a verify step of 8 rows, as the chain runs it: the path's tokens, then rejected ones)
            launch(torch.cat([toks[path], pad[: 8 - len(path)]]), 1)
        view.num_computed += len(path)
        committed.fill_(len(path))
        return launch(nxt16 if next_tree else nxt8, 2, tree=next_tree, path_ptr=path_t.data_ptr() if is_tree else 0)

    ok = True
    for path in PATHS:
        assert all(PARENT[path[j]] == path[j - 1] for j in range(1, len(path)))
        for next_tree in (False, True):
            la, lb = scenario(path, True, next_tree), scenario(path, False, next_tree)
            same = torch.equal(la.view(torch.int16), lb.view(torch.int16))
            rel = ((la.float() - lb.float()).abs().max() / lb.float().abs().max()).item()
            print(f"path {path} next {'tree' if next_tree else 'chain'}: next step logits identical {same} "
                  f"(rel diff {rel:.2e})")
            ok &= same
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
