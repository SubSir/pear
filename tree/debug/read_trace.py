"""Read a hung megakernel's progress records (tree/debug/progress_trace.py) from outside its process.

  python tree/debug/read_trace.py <engine pid>

Reads the pinned buffer through /proc/<pid>/mem, maps each waiting (block, warp) to the counter it waits for, and
names the instructions on that SM that wait for it and those, on every SM, that complete it (from the schedule dumps).
"""

import glob
import json
import pickle
import struct
import sys

KIND = {1: "mk wait_counter", 2: "mk wait_counter_relaxed", 3: "mk mbar_wait", 4: "dk wait_counter", 6: "dk mbar_wait"}
MK_INSTR, DK_INSTR = struct.Struct("<4H6I"), struct.Struct("<4H2I4HIHH")
NO_CTR, RELAX = 0xFFFF, 0x8000


def main():
    pid = int(sys.argv[1])
    info = json.load(open(f"/tmp/pear_mk_dbg_{pid}.json"))
    nsm = info["nsm"]
    with open(f"/proc/{pid}/mem", "rb") as f:
        f.seek(info["buf"])
        raw = f.read(nsm * 16 * 5 * 8)
    words = struct.unpack(f"<{nsm * 16 * 5}Q", raw)
    mk = pickle.load(open(sorted(glob.glob(f"/tmp/pear_mk_sched_{pid}_*.pkl"))[-1], "rb"))
    dk = pickle.load(open(f"/tmp/pear_dk_sched_{pid}.pkl", "rb"))
    mk_lists = [[MK_INSTR.unpack(x) for x in l] for l in mk["sm_instrs"]]
    dk_lists = [[DK_INSTR.unpack(x) for x in l] for l in dk["sm_instrs"]]
    n_mk, n_dk = len(mk["ctr_count"]), len(dk["ctr_count"])
    seen = set()
    # region 2: each (block, warp)'s current instruction (tag 1: the step's list, 2: the draft's), as (op, desc) there
    starts, k = [], 0
    for sm in range(nsm):
        starts.append(k)
        k += len(mk_lists[sm]) + len(mk["draft_instrs"][sm] if mk["draft_instrs"] else [])
    cur = {}
    for b in range(nsm):
        row = []
        for w in range(16):
            x = words[nsm * 64 + b * 16 + w]
            tag, ii = x >> 32, x & 0xFFFFFFFF
            if not tag:
                row.append("-")
                continue
            local = ii - starts[b]
            if tag == 1:
                f = mk_lists[b][local] if local < len(mk_lists[b]) else None
                row.append(f"T{local}" + (f"(op{f[0]},d{f[1]},{f[4]}-{f[5]})" if f else "?"))
            else:
                row.append(f"D{local - len(mk_lists[b])}")
        cur[b] = row
    groups = {}
    for b, row in cur.items():
        groups.setdefault(tuple(row), []).append(b)
    for row, blocks in sorted(groups.items(), key=lambda x: len(x[1])):
        print(f"{len(blocks)} blocks {blocks[:16]}: " + " ".join(f"w{w}:{r}" for w, r in enumerate(row) if r != "-"))
    for b in range(nsm):
        for w in range(16):
            kind_lane, addr, target, value = words[(b * 16 + w) * 4 : (b * 16 + w) * 4 + 4]
            kind = kind_lane >> 32
            if not kind:
                continue
            line = f"block {b:3d} warp {w:2d} lane {kind_lane & 31:2d} {KIND.get(kind, kind)}: "
            if kind in (1, 2, 4):
                ctr = (addr - info["mk_counters"]) // 4 if kind < 4 else (addr - dk["counters"]) // 4
                space, lists, counts = ("mk", mk_lists, mk["ctr_count"]) if kind < 4 else ("dk", dk_lists, dk["ctr_count"])
                ok = 0 <= ctr < (n_mk if kind < 4 else n_dk)
                line += f"{space} counter {ctr} value {value} target {target} (count {counts[ctr] if ok else '?'})"
                print(line)
                if ok and (space, ctr) not in seen:
                    seen.add((space, ctr))
                    waiters = [(i, f[0]) for i, f in enumerate(lists[b]) if f[2] == ctr]
                    doers = [(s, i, f[0]) for s, l in enumerate(lists) for i, f in enumerate(l)
                             if f[3] != NO_CTR and (f[3] & ~RELAX) == ctr]
                    print(f"    SM {b} instructions waiting on it (index, op): {waiters}")
                    print(f"    its {len(doers)} completers (sm, index, op): {doers[:12]}{' ...' if len(doers) > 12 else ''}")
            else:
                print(line + f"smem 0x{addr:x} parity {target}")


if __name__ == "__main__":
    main()
