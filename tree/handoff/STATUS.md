# mk-perf-handoff status (paused for the usage limit)
- Committed: adc6b6f PEAR_SCHED_OVERRIDES hook; 09a8c21 SHARED_B_LOADS 12 -> 8 (-71 us 4P x3, twice; exact). LEDGER rows updated.
- Results land in ~/pear_work/pear_hx/lay_<name>.out (summary via hx_laysum.py; per-run logs in pear_hx/runs/).
- res-02a695b4 (GPU 7): lay_ov.out = b3 vs LAST_E=10 / SEG_PEN=4 / SEG_PEN=1 / SEG_PEN_FP8=6 (x2; rep 1 in runs/ov_rep1/),
  then lay_nvb.out = b2 vs nvb5 / nvb10 (NVFP4 batched validation) / eh8 (early head, FP8) / pt (next full test hoisted).
- res-5540cbcd (b300-10 GPU 1): lay_c1_7l.out = 7L check of 09a8c21 (b2 vs c1, x2), then lay_s8r.out = SL8 x repoll 512 / 2048.
- res-a136f8c7 (b300-10 GPU 4): lay_pt.out = b2 vs pt / pt2 (+ next B-ring slot test), then lay_bp.out = b2 vs bp
  (B-ring slots released in pairs: one UTCBAR per two stages). After lay_bp: release this GPU.
- Busy loops: hx_busy.sh (kills its child on pear_hx/runs/exp.lock.<host>); per-run locks in hx_lay / hx_tll / hx_tl2.
- Findings: catch-up slowness is the issuer's own execution (MMA completion lag = M0's, waits ~1 us/instr); in_qkv's
  slow SMs follow the 26-27-stage ranges (3-part in_qkv handed to the GDN agent); rejected e1, sl14/16, tw1/2, pf12/24, zb.
- Next: read the A/B outputs; commit winners (pt/pt2/bp if exact and < -20 us 7L); non-exact override winners need
  the bf16-level checks; continue the lean per-stage path (uniform B descriptor, one commit, no head/ring branch).
