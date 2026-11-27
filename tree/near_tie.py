"""For each T = 0 mismatch between two record_outputs runs (token ids, --no-logprobs), the server's top log-probs at the
first differing position: a near tie (both tokens within a small gap at the top) is a tolerated greedy flip.

  python tree/near_tie.py --url http://localhost:8007 ref.jsonl run.jsonl
"""

import argparse
import json
import sys
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_decode import PROMPTS, model_name  # noqa: E402


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8007")
    ap.add_argument("ref")
    ap.add_argument("run")
    a = ap.parse_args()
    model = model_name(a.url)
    ra = [json.loads(x) for x in open(a.ref)]
    rb = [json.loads(x) for x in open(a.run)]
    for x, y in zip(ra, rb):
        if x["T"] != 0.0 or x["ids"] == y["ids"]:
            continue
        n = next((k for k, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q), min(len(x["ids"]), len(y["ids"])))
        msgs = [{"role": "user", "content": PROMPTS[x["prompt"]]}]
        ids = post(a.url, "/tokenize", {"model": model, "messages": msgs, "add_generation_prompt": True})["tokens"]
        out = post(a.url, "/v1/completions", {"model": model, "prompt": ids + x["ids"][:n], "max_tokens": 1,
                                              "temperature": 0, "logprobs": 5})["choices"][0]
        top = out["logprobs"]["top_logprobs"][0]
        print(f"prompt {x['prompt']}: first difference at token {n} (ref {x['ids'][n] if n < len(x['ids']) else None}, "
              f"run {y['ids'][n] if n < len(y['ids']) else None}); top log-probs there {top}")


if __name__ == "__main__":
    main()
