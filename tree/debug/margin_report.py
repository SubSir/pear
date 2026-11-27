"""Debug-only: at each T = 0 first difference between a tree run (PEAR_TREE_CHECK's "tree margins" log lines) and a
chain reference, the chain kernel's top-1 - top-2 log-prob margin (a run recorded with --top-logprobs 2) and the tree
step's own logit margin at that position (None: a chain step emitted it).

  python tree/debug/margin_report.py --model <ckpt> --ref ref.jsonl --run tree.jsonl --chain chain_top2.jsonl \
      --log srv_tree.log
"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench_decode import PROMPTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = lambda f: [r for r in map(json.loads, open(f)) if r["T"] == 0.0]  # noqa: E731
    ref, run, chain = t0(a.ref), t0(a.run), t0(a.chain)
    # the tree steps of each request in order: P drops when the next request starts
    steps, cur, last = [], [], -1
    for line in open(a.log):
        m = re.search(r"tree margins: P (\d+) tokens (\[.*?\]) margins (\[.*?\])", line)
        if not m:
            continue
        P = int(m.group(1))
        if P < last:
            steps.append(cur)
            cur = []
        cur.append((P, ast.literal_eval(m.group(2)), ast.literal_eval(m.group(3))))
        last = P
    steps.append(cur)
    steps = steps[-len(run):]  # (the warm-up requests before the T = 0 ones: dropped from the front)
    for i, (x, y, c) in enumerate(zip(ref, run, chain)):
        if x["ids"] == y["ids"]:
            print(f"prompt {i}: identical")
            continue
        n = next(k for k, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q)
        text = tok.apply_chat_template([{"role": "user", "content": PROMPTS[x["prompt"]]}], add_generation_prompt=True,
                                       tokenize=False)
        plen = len(tok(text, add_special_tokens=False)["input_ids"])
        pos = plen + n  # the token's position (the prompt's tokens before it)
        tree = next(((P, t, m) for P, t, m in steps[i] if P + 1 <= pos <= P + len(t)), None)
        tm = None if tree is None else tree[2][pos - tree[0] - 1]
        top = c["top"][n] if n < len(c.get("top") or []) else []
        cm = top[0][1] - top[1][1] if len(top) >= 2 else None
        print(f"prompt {i}: first difference at {n} (pos {pos}, pos % 64 = {pos % 64}): ref {tok.decode([x['ids'][n]])!r} "
              f"run {tok.decode([y['ids'][n]])!r}; chain margin {cm}, chain top {top}; tree step {tree and tree[0]} "
              f"margin {tm}")


if __name__ == "__main__":
    main()
