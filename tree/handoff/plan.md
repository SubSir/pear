# T=16 hand-off / prefetch-window work (mk-perf-handoff): task contract and plan

## Contract
- Objective: lower the T=16 tree step of the Blackwell NVFP4 megakernel (B300, N=16 build); only T=16 tree us counts.
- Correctness: bit-exact vs g2_runs/ref16_base.pt (mk_bench --compare, identical 4/4) for exact candidates. Split
  changes (fp32 partial-sum order) allowed if: T=16 logits within bf16-level error of the current build (new labeled
  reference), chain-shaped tree == chain, vLLM T=0 compare vs ref_m0ids divergences at near-ties only (before merge).
- Evaluation: hx_lay.sh <reps> <tags> = dead padding 0/64/192/448 x interleaved reps, T=16 tree, 100 iters, median per
  run; decide on the distribution (mean over paddings, every padding). Spills per region (hx_cc.sh) next to every row.
- Promotion: mean over paddings better than the same-run base by more than the padding spread, no padding worse, exact
  (or the split rules above), no new spills in epilogue/prologue/WG1 regions.

## Evidence so far (hypothesis test, M0 T=8 vs N16 T=16, per-SM per-instruction stamps)
- Window full at B-ready in both builds; stream stalls during the B wait 392 -> 2091 us/step (critical SMs).
- Not the limiter: B-ready -> last MMA ("post") is slower also for stages resident at B-ready (1.8x); SMSP contention
  refuted (ncu not_selected 1.7% both); mma_gemv2's extra instructions are mostly try_wait spins (+24.5/stage FP8),
  B-ring bookkeeping +17/stage.
- Stragglers: in_qkv's aligned split (<= 2 parts per M tile) has 36 SMs at 26-27 stages (window 21), 27 is optimal under
  that constraint (b + a merges >= 2 (40 - L) <= L); in_z falls back to an even split (split_seg leaves empty ranges),
  so those SMs' in_z ends 6-8 us late.

## Ranked candidates
1. L2 prefetch of the next stages while ring + parks are full (pf12/pf24) [prior art: CUTLASS PR-2881 TMA prefetch for
   DRAM-latency-bound sm100 GEMMs; KernelWiki techniques/cache-policy (B200 L2 126 MB)].
2. in_z split balanced against in_qkv (zb, exact: ACC_CNT) [KernelWiki techniques/tile-scheduling: tail effect].
3. Cost-model constants for N=16 (PEAR_SCHED_OVERRIDES sweep: SEG_PEN, SEG_PEN_FP8, LAST_E, FIN_PEN) - non-exact.
4. 9th NVFP4 park slot (p9): -8 us, marginal; re-test.
Rejected: e1 (counter-gated validation), SHARED_B_LOADS 14/16, twin validation after B-ready (tw1/tw2): see candidates.jsonl.
