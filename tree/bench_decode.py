"""Single-session decode benchmark for the PEAR deploy server: decode tok/s and DFlash accept length.

Streams one request at a time (the server serves max_num_seqs=1), times decode from the first token, and reads vLLM's
spec-decode counters from /metrics before and after to get the accept length of the run.

  python tree/bench_decode.py --url http://localhost:8000 --n 8 --max-tokens 1024 --out run.jsonl
"""

import argparse
import json
import re
import time
import urllib.request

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

COUNTERS = {
    "accepted": r"^vllm:spec_decode_num_accepted_tokens_total\{[^}]*\}\s+([0-9.e+]+)",
    "drafts": r"^vllm:spec_decode_num_drafts_total\{[^}]*\}\s+([0-9.e+]+)",
    "draft_tokens": r"^vllm:spec_decode_num_draft_tokens_total\{[^}]*\}\s+([0-9.e+]+)",
}


def counters(url):
    text = urllib.request.urlopen(f"{url}/metrics", timeout=30).read().decode()
    out = {}
    for k, pat in COUNTERS.items():
        m = re.findall(pat, text, re.M)
        out[k] = sum(float(x) for x in m) if m else 0.0
    return out


def model_name(url):
    return json.load(urllib.request.urlopen(f"{url}/v1/models", timeout=30))["data"][0]["id"]


def run_one(url, model, prompt, max_tokens, temperature):
    body = json.dumps({
        "model": model, "stream": True, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95,
        "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}], "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if t_first is None and d.get("choices") and (d["choices"][0].get("delta") or {}):
                t_first = time.perf_counter()
    t_end = time.perf_counter()
    n = usage["completion_tokens"]
    return {"ttft_s": t_first - t0, "decode_s": t_end - t_first, "tokens": n,
            "decode_tok_s": (n - 1) / (t_end - t_first)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", default=None, help="a bench_prompts.py set (robot, gsm8k, ...) instead of PROMPTS")
    a = ap.parse_args()
    model = model_name(a.url)
    if a.set:
        from bench_prompts import messages

        PROMPTS[:] = [messages(a.set, i) for i in range(a.n)]
    for i in range(a.warmup):
        run_one(a.url, model, PROMPTS[i % len(PROMPTS)], 128, a.temperature)
    c0 = counters(a.url)
    rows = []
    for i in range(a.n):
        r = run_one(a.url, model, PROMPTS[i % len(PROMPTS)], a.max_tokens, a.temperature)
        rows.append(r)
        print(json.dumps(r), flush=True)
    c1 = counters(a.url)
    d = {k: c1[k] - c0[k] for k in c0}
    tok = sum(r["tokens"] - 1 for r in rows)
    sec = sum(r["decode_s"] for r in rows)
    summary = {"decode_tok_s": tok / sec, "accept_len": 1 + d["accepted"] / max(d["drafts"], 1),
               "drafts": d["drafts"], "set": a.set, "n": a.n, "max_tokens": a.max_tokens, "temperature": a.temperature}
    print("SUMMARY", json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({"summary": summary, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
