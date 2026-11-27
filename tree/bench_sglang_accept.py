"""Accept length of an sglang DFLASH server (chain or tree verify) on the offline tool's prompts.

Sends a prompt set (tree/bench_prompts.py) one at a time to /generate (chat template applied here) and reads meta_info: accept length =
completion_tokens / spec_verify_ct (tokens per verify step, the bonus token included).

  python tree/bench_sglang_accept.py --url http://127.0.0.1:30000 --tokenizer <target dir> --temperature 1.0
"""

import argparse
import json
import sys
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_prompts import messages  # noqa: E402  (the same prompt sets as the offline estimate)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prompt-set", default="gsm8k", help="robot | gsm8k | math500 | mt-bench")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    toks = steps = 0
    rows = []
    for i in range(a.n):
        msgs = messages(a.prompt_set, i)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        body = json.dumps({"text": text, "sampling_params": {"max_new_tokens": a.max_new, "temperature": a.temperature,
                                                             "top_p": a.top_p, "ignore_eos": False}}).encode()
        req = urllib.request.Request(f"{a.url}/generate", body, {"Content-Type": "application/json"})
        meta = json.load(urllib.request.urlopen(req, timeout=3600))["meta_info"]
        n, v = meta["completion_tokens"], meta.get("spec_verify_ct") or 0
        rows.append({"prompt": i, "tokens": n, "verify_steps": v, "accept": n / max(v, 1)})
        toks, steps = toks + n, steps + v
        print(json.dumps(rows[-1]), flush=True)
    summary = {"tag": a.tag, "prompt_set": a.prompt_set, "temperature": a.temperature, "accept_len": toks / max(steps, 1), "tokens": toks}
    print("SUMMARY", json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({"summary": summary, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
