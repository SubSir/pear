"""Per-op time of the megakernel's step from tree/debug/timeline.py dumps.

  python tree/debug/timeline_report.py <engine pid> [--T 8]

For each role warp (0 epilogue, 4 producer, 5 MMA, 8 prologue) an instruction lasts from its stamp to the warp's next
one (the last: the kernel's end stamp); the table sums that per op kind and SM, averaged over SMs and launches with
the given T, next to the launch's wall time (first stamp to last end stamp).
"""

import argparse
import collections
import glob
import pickle
import struct

import numpy as np
import torch

INSTR = struct.Struct("<4H6I")
DESC = struct.Struct("<14Q4f20I2Q2I3Q")
OPS = {0: "GEMV", 3: "ATTN", 4: "ATTN_COMBINE", 5: "EMBED", 9: "ZERO", 10: "GDN_CORE", 11: "GDN_REPLAY", 12: "SAMPLE_A",
       13: "SAMPLE_B", 14: "SAMPLE_C", 16: "BOOK", 17: "PREV"}
GEMV_NAMES = {(5120, 10240): "in_proj_qkv", (5120, 6144): "in_proj_z", (6144, 5120): "out_proj|o_proj",
              (5120, 14336): "attn_qkv", (5120, 17408): "gate_up", (17408, 5120): "down", (5120, 248320): "lm_head"}
ROLES = {0: "epilogue", 4: "producer", 5: "mma", 8: "prologue"}


def op_name(instr_bytes, descs):
    f = INSTR.unpack(instr_bytes)
    if f[0] == 0:
        d = DESC.unpack(descs[f[1]])
        return "GEMV " + GEMV_NAMES.get((d[18], d[19]), f"K{d[18]} N{d[19]}")
    return OPS.get(f[0], f"op{f[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("--T", type=int, default=8)
    a = ap.parse_args()
    sched = pickle.load(open(f"/tmp/pear_tl_sched_{a.pid}.pkl", "rb"))
    nsm, sm_off, sm_draft = sched["nsm"], sched["sm_off"], sched["sm_draft"]
    n = sm_off[-1]
    names = [None] * n
    for b in range(nsm):
        for k, ins in enumerate(sched["sm_instrs"][b]):
            names[sm_off[b] + k] = op_name(ins, sched["descs"])
        for g in range(sm_draft[b], sm_off[b + 1]):
            names[g] = "DRAFT"
    dumps = [torch.load(f) for f in sorted(glob.glob(f"/tmp/pear_tl_{a.pid}_*.pt"))]
    dumps = [d for d in dumps if d["T"] == a.T]
    assert dumps, f"no dump with T = {a.T}"
    per = {r: collections.defaultdict(float) for r in ROLES}
    walls = []
    for dmp in dumps:
        tl = dmp["tl"].view(-1, 16).numpy().astype(np.int64)
        stamps, ends = tl[:n], tl[n : n + nsm]
        t0 = stamps[stamps > 0].min()
        walls.append((ends.max() - t0) / 1e3)
        for b in range(nsm):
            for w in ROLES:
                seq = [(int(stamps[g, w]), g) for g in range(sm_off[b], sm_off[b + 1]) if stamps[g, w] >= t0]
                seq.sort()
                seq.append((int(ends[b, w]), None))
                for (t, g), (t_next, _) in zip(seq, seq[1:]):
                    per[w][names[g]] += (t_next - t) / 1e3 / nsm / len(dumps)
    print(f"T = {a.T}: {len(dumps)} launches, wall {np.mean(walls):.1f} us (min {np.min(walls):.1f})")
    ops = sorted(set().union(*[set(v) for v in per.values()]), key=lambda o: -per[8].get(o, 0) - per[0].get(o, 0))
    print(f"{'op':24s}" + "".join(f"{ROLES[w]:>12s}" for w in ROLES) + "   (us per SM per step)")
    for o in ops:
        print(f"{o:24s}" + "".join(f"{per[w].get(o, 0):12.1f}" for w in ROLES))


if __name__ == "__main__":
    main()
