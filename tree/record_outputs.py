"""Record the deploy server's outputs with fixed seeds, as the bit-exactness reference for megakernel changes.

Each prompt is sent with a per-request seed; the token ids (logprobs on, so vLLM returns them) and text go to a JSONL.
Two runs of the same build must match exactly; a modified kernel must then match the recorded reference.

  python tree/record_outputs.py --url http://localhost:8000 --out ref_a.jsonl
  python tree/record_outputs.py --compare ref_a.jsonl ref_b.jsonl
"""

import argparse
import json
import sys
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_decode import PROMPTS, model_name  # noqa: E402


def record(url, out, max_tokens, temperatures, logprobs=True, top=0):
    model = model_name(url)
    with open(out, "w") as f:
        for temperature in temperatures:
            for i, prompt in enumerate(PROMPTS):
                body = json.dumps({
                    "model": model, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95,
                    "seed": 1000 + i, **({"logprobs": True, "top_logprobs": top} if logprobs else {"return_token_ids": True}),
                    "messages": [{"role": "user", "content": prompt}],
                }).encode()
                req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
                ch = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]
                content = (ch.get("logprobs") or {}).get("content") or []
                toks = [t["token"] for t in content]
                tops = [[[c["token"], c["logprob"]] for c in t.get("top_logprobs") or []] for t in content] if top else []
                ids = ch.get("token_ids") or []  # (return_token_ids: the ids, compared with the reference's tokens' text)
                msg = ch["message"]
                text = (msg.get("reasoning_content") or msg.get("reasoning") or "") + (msg.get("content") or "")
                f.write(json.dumps({"T": temperature, "prompt": i, "tokens": toks, "ids": ids, "text": text, "top": tops}) + "\n")
                print(f"T={temperature} prompt {i}: {len(toks) or len(ids)} tokens", flush=True)


def compare(a, b):
    ra = [json.loads(x) for x in open(a)]
    rb = [json.loads(x) for x in open(b)]
    same = 0
    for x, y in zip(ra, rb):
        if x.get("ids") and y.get("ids"):  # (runs without logprobs: their token ids)
            x, y = dict(x, tokens=x["ids"]), dict(y, tokens=y["ids"])
        elif not (x["tokens"] and y["tokens"]):  # (one without logprobs against one with: the text only)
            x, y = dict(x, tokens=list(x["text"])), dict(y, tokens=list(y["text"]))
        n = next((k for k, (p, q) in enumerate(zip(x["tokens"], y["tokens"])) if p != q), None)
        if n is None and len(x["tokens"]) == len(y["tokens"]) and x["text"] == y["text"]:
            same += 1
        else:
            print(f"T={x['T']} prompt {x['prompt']}: first difference at token {n} (lengths {len(x['tokens'])}, "
                  f"{len(y['tokens'])})")
    print(f"identical: {same}/{len(ra)}")
    return same == len(ra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.0])
    ap.add_argument("--compare", nargs=2)
    # without logprobs the spec sampler (and so a tree step) runs in the launch; the comparison is then of the text
    ap.add_argument("--no-logprobs", action="store_true")
    ap.add_argument("--top-logprobs", type=int, default=0, help="save each token's top log-probs (with logprobs)")
    a = ap.parse_args()
    if a.compare:
        sys.exit(0 if compare(*a.compare) else 1)
    record(a.url, a.out, a.max_tokens, a.temperatures, not a.no_logprobs, a.top_logprobs)


if __name__ == "__main__":
    main()
