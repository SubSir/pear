"""Debug-only: one NVFP4 / FP8 GEMV of the Blackwell NVFP4 megakernel at every B row, against a B_NT = 8 build.

The kernel's GEMV path alone (a PRO_ACT op on a published B operand, EPI_LOGITS: bf16(alpha * sum) per row, whole M
tiles per instruction): seeded random weights and B rows (canonical [rows][K bytes] codes, [rows][K / 16] NVFP4 block
scales) written into the build's B layout (B_NT rows a chunk). A B_NT = 8 build saves the reference for every row in
8-row blocks; a wider build (B_NT = 16 / 32 / 64) runs all rows at once and must match bit for bit (each output column
depends only on its B row): the B layout, the scale copies into TMEM (N > 32), the MMA's N, the epilogue's sub-blocks.

  PYTHONPATH=<B_NT=8 checkout> python tree/debug/mk_gemv_test.py --rows 64 --save ref.pt
  PYTHONPATH=<wide checkout>   python tree/debug/mk_gemv_test.py --rows 64 --compare ref.pt
"""

import argparse

import torch

from pear.models.qwen3_5.deploy.blackwell.nvfp4 import schedule as SC
from pear.models.qwen3_5.deploy.blackwell.nvfp4 import step as S
from pear.models.qwen3_5.deploy.blackwell.nvfp4.extension import BlackwellNvfp4Extension

K, N_OUT = 5120, 2048


def b_layout(codes, scales, rows, kind, dev):
    """B rows [rows][K bytes] (+ NVFP4 scales [rows][K / 16]) in the B layout of rows 0..rows-1 (B_NT rows)."""
    bnt, chunk_b, sfb_chunk = SC.B_NT, SC.CHUNK_B, SC.SFB_CHUNK
    kb = codes.shape[1]  # K bytes
    nck = kb // 128
    buf = torch.zeros(nck * chunk_b + (nck * sfb_chunk if kind == SC.Kind.NVFP4 else 0), dtype=torch.uint8)
    c = codes[:rows].cpu().view(rows, nck, 8, 16)  # [row][chunk][group][16]
    lay = torch.zeros(nck, 8, bnt, 16, dtype=torch.uint8)
    lay[:, :, :rows] = c.permute(1, 2, 0, 3)
    buf[: nck * chunk_b] = lay.reshape(-1)
    if kind == SC.Kind.NVFP4:  # sfb_pos: chunk c, block b (16 per chunk), row n: c SFB_CHUNK + (b >> 3 & 1) SFB_HALF +
        sc = scales[:rows].cpu().view(rows, nck, 2, 2, 4)  # n 16 + (b >> 2 & 1) 8 + (b & 3); [row][chunk][half][q][4]
        sl = torch.zeros(nck, 2, bnt, 2, 8, dtype=torch.uint8)  # [chunk][half][row][q][8: 4 used]
        sl[:, :, :rows, :, :4] = sc.permute(1, 2, 0, 3, 4)
        buf[nck * chunk_b :] = sl.reshape(-1)
    return buf.to(dev)


def run(kind, codes, scales, rows, dev, w, sf):
    """The GEMV of B rows 0..rows-1 (rows <= B_NT) as one launch; returns the bf16 outputs [rows][N_OUT]."""
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    sch = SC.Schedule(nsm, dev)
    done = sch.new_counter(0)  # (a dependency already met)
    logits = torch.zeros(SC.NT, N_OUT, dtype=torch.bfloat16, device=dev)
    act = b_layout(codes, scales, rows, kind, dev)
    sch.keep.append(act)
    sch.add_gemv(
        w=w, kind=kind, K=K, dep=done, pro=SC.Pro.ACT, alpha=1.0 / 4096.0, gs=1.0, sf=sf, in0=act, logits=logits
    )
    sch.attach_draft([[] for _ in range(nsm)], set())
    t = sch.finalize()
    rec = torch.zeros(S.REC_HDR + 64, dtype=torch.int32, device=dev)
    header = torch.zeros(S.REC_HDR, dtype=torch.int32).pin_memory()
    header[S.SR_NTOK] = rows
    torch.ops.pear_deploy_blackwell_nvfp4.run(
        t["instrs"],
        t["sm_off"],
        t["descs"],
        t["counters"],
        t["ctr_count"],
        t["epoch"],
        nsm,
        rec,
        0,
        0,
        header,
        0,
        t["sm_draft"].data_ptr(),
        0,
        0,
    )
    torch.cuda.synchronize()
    return logits[:rows].clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()
    BlackwellNvfp4Extension.load()
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(0)
    out = {}
    for kind in (SC.Kind.NVFP4, SC.Kind.FP8):
        kbytes = K // 2 if kind == SC.Kind.NVFP4 else K
        if kind == SC.Kind.NVFP4:
            w = torch.randint(0, 256, (N_OUT, kbytes), dtype=torch.int32, device=dev, generator=g).to(torch.uint8)
            s = torch.randint(0, 256, (N_OUT * K // 16,), dtype=torch.int32, device=dev, generator=g)
            sf = ((s & 0x07) | ((5 + s % 3) << 3)).to(torch.uint8)
        else:
            b = torch.randint(0, 256, (N_OUT, kbytes), dtype=torch.int32, device=dev, generator=g)
            w, sf = ((b & 0x87) | ((4 + (b >> 3) % 5) << 3)).to(torch.uint8), None
        cb = torch.randint(0, 256, (a.rows, kbytes), dtype=torch.int32, device=dev, generator=g)
        codes = (
            cb.to(torch.uint8) if kind == SC.Kind.NVFP4 else ((cb & 0x87) | ((4 + (cb >> 3) % 5) << 3)).to(torch.uint8)
        )
        cs = torch.randint(0, 256, (a.rows, K // 16), dtype=torch.int32, device=dev, generator=g)
        scales = ((cs & 0x07) | ((5 + cs % 3) << 3)).to(torch.uint8)
        if SC.B_NT >= a.rows:
            res = run(kind, codes, scales, a.rows, dev, w, sf)
        else:  # (the rows in blocks of B_NT)
            res = torch.cat(
                [
                    run(kind, codes[r:], scales[r:], min(SC.B_NT, a.rows - r), dev, w, sf)
                    for r in range(0, a.rows, SC.B_NT)
                ]
            )
        out[int(kind)] = res.cpu()
        print(f"kind {kind.name}: rows {a.rows} at B_NT {SC.B_NT}, finite {bool(torch.isfinite(res.float()).all())}")
    if a.save:
        torch.save(out, a.save)
        print("saved", a.save)
    if a.compare:
        ref = torch.load(a.compare)
        for k, r in ref.items():
            o = out[k].view(torch.int16)
            bad = (o != r.view(torch.int16)).any(dim=1).nonzero().flatten().tolist()
            print(
                f"kind {SC.Kind(k).name}: rows identical {a.rows - len(bad)}/{a.rows}"
                + (f", first bad rows {bad[:8]}" if bad else "")
            )


if __name__ == "__main__":
    main()
