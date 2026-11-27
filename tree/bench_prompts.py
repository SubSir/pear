"""Prompt sets for the accept measurements, as chat messages: 'robot' (tree/robot_prompts.py) or a DFlash benchmark set
(gsm8k, math500, mt-bench: DFlash's own formats and its seed-42 order, first turn), read from tree/data/<set>.jsonl.

  python tree/bench_prompts.py --materialize gsm8k math500 mt-bench --n 32   # once, needs `datasets`
"""

import argparse
import json
import pathlib
import random

DATA = pathlib.Path(__file__).resolve().parent / "data"
FORMATS = {  # dflash/benchmark.py DATASETS
    "gsm8k": (("openai/gsm8k", "main"), {"split": "test"},
              lambda x: "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.".format(**x)),
    "math500": (("HuggingFaceH4/MATH-500",), {"split": "test"},
                lambda x: "{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.".format(**x)),
    "mt-bench": (("HuggingFaceH4/mt_bench_prompts",), {"split": "train"}, lambda x: x["prompt"][0]),
}


def messages(prompt_set, i):
    if prompt_set == "robot":
        from robot_prompts import episodes

        eps = episodes()
        return eps[i % len(eps)]
    rows = [json.loads(line) for line in open(DATA / f"{prompt_set}.jsonl")]
    return [{"role": "user", "content": rows[i % len(rows)]["prompt"]}]


def materialize(name, n):
    from datasets import load_dataset

    args, kwargs, fmt = FORMATS[name]
    ds = load_dataset(*args, **kwargs)
    order = list(range(len(ds)))
    random.Random(42).shuffle(order)  # dflash/benchmark.py _select_dataset
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.jsonl", "w") as f:
        for k in order[:n]:
            f.write(json.dumps({"index": k, "prompt": fmt(ds[k])}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--materialize", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    for name in a.materialize:
        materialize(name, a.n)
        print(name, len(open(DATA / f"{name}.jsonl").readlines()), "prompts")
