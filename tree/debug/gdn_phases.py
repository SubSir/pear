"""Debug-only: phase stamps inside the GDN core on top of tree/debug/timeline.py (run that first, then this, in the same
patched checkout). Thread 0 of the core stamps %globaltimer into the instruction's timeline row at the slots of warps
9..15 (unused by timeline_report.py: the prologue role is warp 8):
  9 replay done, 10 inputs polled, 11 conv done (barrier), 12 coefficients / rows' MMAs (barrier), 13 solve done,
  14 GNORM sums published (bar2), 15 GNORM exchange polled and codes stored.
Then: python tree/debug/gdn_phases.py --report <pid> --T 16 (per-phase averages over the GDN core instructions).
"""

import argparse
import glob
import pathlib
import pickle

ROOT = pathlib.Path("pear/models/qwen3_5/deploy/blackwell/nvfp4/csrc")
PH = {
    "  if constexpr (!REP) state_rows();\n": 9,
    "  // the conv over [window, inputs]": 10,
    "  if constexpr (REP) state_rows();\n  named_sync(bar, GT_NT);\n": 11,
    "      named_sync(bar2, GT_PAIR_THREADS);  // (warps 0-1; the coefficient warps are past their use of this barrier)\n": 14,
    "      if (act_stride && has_row && !(row & 1)) {": 15,
}


def patch():
    p = ROOT / "common.cuh"
    s = p.read_text()
    assert "tl_stamp" in s, "run tree/debug/timeline.py first"
    s = s.replace("__device__ __forceinline__ void tl_stamp(uint32_t ii) {",
                  "__shared__ uint32_t tl_ii_sh;\n__device__ __forceinline__ void tl_phase(int k) {\n"
                  "  if (g_tl && threadIdx.x == 256) g_tl[(uint64_t)tl_ii_sh * 16 + k] = tl_now();\n}\n"
                  "__device__ __forceinline__ void tl_stamp(uint32_t ii) {\n  if (threadIdx.x == 256) tl_ii_sh = ii;", 1)
    p.write_text(s)
    p = ROOT / "gdn_t.cuh"
    s = p.read_text()
    for anchor, k in PH.items():
        assert s.count(anchor) == 1, anchor
        if k in (9, 14):
            s = s.replace(anchor, anchor + f"  if (pt == 0) tl_phase({k});\n")
        else:
            s = s.replace(anchor, f"  if (pt == 0) tl_phase({k});\n" + anchor)
    # 12: after the rows' MMAs / coefficients barrier; 13: after the solve (the first GNORM line)
    a = "  named_sync(bar, GT_NT);\n  // per row (thread r < 48, warps 0-1)"
    assert s.count(a) == 1
    s = s.replace(a, "  named_sync(bar, GT_NT);\n  if (pt == 0) tl_phase(12);\n  // per row (thread r < 48, warps 0-1)")
    a = "    if (REP || (g.flags & GT_GNORM)) {\n"
    assert s.count(a) == 1
    s = s.replace(a, "    if (pt == 0) tl_phase(13);\n" + a)
    p.write_text(s)
    print("patched: GDN phases (prologue thread 0 = threadIdx 256: check the role layout)")


def report(pid, T):
    import numpy as np
    import torch

    from timeline_report import op_name

    sched = pickle.load(open(f"/tmp/pear_tl_sched_{pid}.pkl", "rb"))
    nsm, sm_off = sched["nsm"], sched["sm_off"]
    n = sm_off[-1]
    gdn = [sm_off[b] + k for b in range(nsm) for k, ins in enumerate(sched["sm_instrs"][b])
           if op_name(ins, sched["descs"]) == "GDN_CORE"]
    dumps = [torch.load(f) for f in sorted(glob.glob(f"/tmp/pear_tl_{pid}_*.pt"))]
    dumps = [d for d in dumps if d["T"] == T][1:]  # (not the first launch)
    names = ["start->replay", "replay->inputs", "inputs->conv", "conv->coef+MMA", "MMA->solve", "solve->GNORM sums",
             "GNORM exchange+codes"]
    acc = np.zeros(len(names))
    cnt = 0
    for d in dumps:
        tl = d["tl"].view(-1, 16).numpy().astype(np.int64)
        for g in gdn:
            st = tl[g]
            seq = [st[8]] + [st[k] for k in range(9, 16)]
            if min(seq) <= 0:
                continue
            acc += np.diff(np.array(seq, dtype=np.float64)) / 1e3
            cnt += 1
    print(f"T = {T}: {cnt} GDN core instructions ({len(dumps)} launches); mean us per phase:")
    for nm, v in zip(names, acc / max(cnt, 1)):
        print(f"  {nm:24s} {v:8.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=int)
    ap.add_argument("--T", type=int, default=16)
    a = ap.parse_args()
    report(a.report, a.T) if a.report else patch()
