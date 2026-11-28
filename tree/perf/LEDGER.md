# N=16 megakernel performance: experiment ledger (B300, draft-tree verify)

Scope: every experiment on the N=16 (B_NT=16) build of the NVFP4 decode megakernel, from the widening night (11-26/27)
through 11-27 17:15 PST. Kernel structure is in `tree/perf/KERNEL_MAP.md`. **Read "Established facts" and "Protocol"
before you design or measure anything.** Add a row for every experiment you run, including the ones that fail.

Reference points (mk_bench synthetic, `tree/debug/mk_bench.py`, us per step):

| build | T=8 chain | T=16 tree | notes |
|---|---|---|---|
| M0 (original N=8 kernel, ad02499 / gw_src_m0x) | 3640-3664 | - | vLLM timeline 3653-3695 |
| a9ee7bc (first N=16 build) | 5047 | - | +39% at T=8 before any tuning |
| e8b91a5 / f423673 (end of night) | 4985-5068 | 6080-6100 (6521 before the GDN fixes) | |
| 107c37e (int2 after the morning merges) | 4418 | 5490-5517 | sat on a lucky register allocation (see facts) |
| **28c9855 (int2 HEAD)** | ~4417 | **5412-5456** (4P mean, GPU dependent) | internal-layout mean ~5517-5539 (5 of 7 layouts) |
| target | | <= 4400 | tree tok/s > chain on all four e2e sets |

End to end (vLLM, `tree/bench_decode.py`, 8 prompts x 1024 tokens, tok/s / accept):

| run | robot T0 | gsm8k T0 | robot T1 | gsm8k T1 |
|---|---|---|---|---|
| chain, original kernel | 975 / 4.23 | 549 / 2.38 | 933 / 4.00 | 546 / 2.37 |
| int16 (aba296b) | 800 / 5.36 | 523 / 3.49 | 702 / 4.74 | 454 / 3.06 |
| int17 (f423673) | 809 / 5.36 | 528 / 3.49 | 710 / 4.74 | 459 / 3.06 |
| int18 (94cc85e) | 849 | 555 | 746 | 484 |
| 22b66c9 (mk-perf-rows), 16/16 identical to int18 | 845 | 553 | 742 | 481 |

Break-even: at the same accept ratio, a T=16 step must cost about 3.65 ms x (tree accept / chain accept). Robot T1
(4.74 / 4.00) needs about 4.3 ms. That is where the 4.4 ms target comes from.

---

## Established facts (every agent must know these)

1. **The layout lottery is bigger than most effects you will try to measure.** Logically neutral edits move T=16 by
   +-30..190 us.
   - Dead padding at mk_main's start (64..960 never-executed instructions) cost the int2 base +70..+90 us. Its
     4-padding spread was 83-106 us (gw2, 39771ae message).
   - Part of it was register allocation: `epoch` and `sm.tmem` were spilled once before the role split and reloaded
     ~74x by every role, at some layouts only. 55dcbd4 fixed that: allocation is now identical at all 4 paddings.
   - **The rest is internal code layout, and dead padding at mk_main's start does not sample it.** Padding at the
     role boundaries (`g2_pad3.py` E/P/W) moves 28c9855 (e2) from 5468 (as-is) to 5527-5583 (GPU b), and from 5437 to
     5501-5557 (GPU a). The as-is HEAD binary is itself a lucky layout.
   - Probes (gw2): padding inside callees -8..+12; at the start of WG1 +2; just before the prologue +4; just before
     the epilogue branch +52. ~480 never-taken instructions in the MMA role +45 (gw). About 100 extra instructions in
     `stage_pub` / `zstagepub` cost +200 us, all in the B-ready wait (~+1 us per instance on gate_up, in_qkv,
     attn_qkv).
   - ncu (sp, kv vs e2): the delta is stall_no_inst (+3639 samples) spread over every role, including code nobody
     touched. It is instruction fetch, not spills.
2. **Hot code does not fit the instruction cache.** ncu on e2: 471 KB of code executed, of which 260 KB covers 99% of
   executions (PRO 163 KB, EPI 75 KB, WG1 16 KB). no_inst is 14.7% of samples, 25% on mma_gemv2's lines (M0 16%).
   mk_main grew from 76.5K SASS instructions (M0) to 114-116K (N=16). gdn_t_core went from 10.7K to 22.5K (two T
   instances). Expect icache and layout effects from any code-size change, in either direction.
3. **Catch-up per stage is the core loss, not the prefetch window.** Critical SM, ns per stage after B-ready,
   M0 -> N16: in_qkv 170 -> 331, gate_up 224 -> 405, down 233 -> 305, attn_qkv 192 -> 216, out_proj 198 -> 235.
   - HBM delivers one stage in ~300-370 ns (steady stream ~300 ns/stage, about 8.9 TB/s aggregate). Above ~330
     ns/stage the MMA is no faster than HBM, so resident stages buy nothing and every hand-off us lands on the
     critical path.
   - Resident stages (already in smem/TMEM at B-ready) are also 1.8x slower, so no window enlargement can fix this.
   - mma_gemv2 dynamic instructions per stage: FP8 69 -> 111, NVFP4 102 -> 160. Of FP8's +42, +24.5 is mbarrier
     try_wait spin iterations (waiting that shows up as instructions; AUX_PERM's in-loop B-ready wait is the largest
     source), and about +17 is real B-ring bookkeeping (R2UR for the slot descriptor, the bempty commit, the
     head-vs-ring branch). The earlier "2x instructions" figure was a span-detection error.
   - in_qkv's critical post-B-ready time is 9.2 us with only ~1.0 us in barrier waits, so ~300 ns/stage is
     non-waiting execution (M0 ~150).
4. **Stream stall is real but is not the critical path.** The producer is blocked with ring and parks full during the
   B wait for 392 -> 2091 us/step (critical SMs; gate_up 1.5 -> 20.7 us per instance). The window is full at B-ready
   in both builds. A bigger window only removes late stages: about 0.45 us per gate_up instance per extra park slot,
   so ~30 us per step for a 9th NVFP4 slot.
5. **Issue contention is refuted.** ncu on the MMA warp's code: not_selected 1.7% in both M0 and N16, dispatch
   0.3-1.0%, selected 12-14%. The skeleton's M1 ("quiet catch-up", SMSP remap) was dropped on this evidence.
6. **The MMA issue and tensor pipe are not the bottleneck; data movement is.** Diagnostics on int2 (gw2):
   - Issue side: +64 dependent ALU ops per ring stage +0 us; per parked stage +32; N=8 MMAs instead of N=16 -4; every
     ring MMA issued twice +78; every parked MMA twice +38; 4 extra tcgen05.cp per stage +35; one extra commit +6.
   - Data side: every B ring copy issued twice +131; weight-scale bulk copies twice +20; park slots capped at 4 +65,
     at 0 +177; pacing removed +18..+21 (**pacing helps**).
7. **in_qkv cannot drop below 27 stages per SM under Q_LL.** Q_LL allows at most 2 parts per M tile of 40 stages. A
   range that spans a tile boundary holds b_k + a_{k+1} >= 2(40 - L) stages, which must be <= L, so L >= 27. Today 112 SMs have 20 stages
   and 36 have 26-27, while the window is 21, so those 36 SMs straggle (post 7-9 us vs 3.9). Going lower needs 3+
   parts per tile (the GDN core summing 3 `ll_parts`, or ACC_CNT). in_z's `split_seg` leaves empty ranges, so it
   falls back to an even 12-13 split. The 26-27-stage SMs then end in_z 6-8 us late (hx).
8. **Straggler chain.** The SMs that hold down's finisher tiles run FIN + tail (17-19 us down instructions), then a late
   in_qkv, a late in_z, then the GDN core straggles. It is the same SMs every layer (12, 36, 47, 62, 121, 135...).
   GDN_CORE's +212 us at T=16 is per-layer stragglers: the median item ends 2.5 us before in_z ends, the last item
   ~10 us after. z words land up to ~7 us after in_z's recorded end. The core starts 4.6 us after the SM's in_qkv
   B-ready (pro_ba_pub 2.5, twin 0.9, hand-off 1.2).
9. **Where the time goes** (crit_attr.py, M0 T=8 3653 -> N16 T=16 5556 us, +1903): B-ready +524, MMA +1003, EPI
   +377. By op: in_qkv +439, gate_up +347, down +290, out_proj +251, GDN_CORE +212, in_z +143, ATTN +106, attn_qkv
   +76. An older split (rw_attribution.md, f423673): widening ~1420 us, rows 8 -> 16 ~1000 us.
10. **L2 polling traffic matters.** The shared-B re-poll backoff 64 -> 1024 ns gave -90 us (b52a469). Smaller
    validation batches gave -71 us (SHARED_B_LOADS 8). Things that add L2 requests lose: sentinel-word polling +375,
    M4's early polls +354, L2 prefetch +393. Backoff in latency-critical polls also loses: FIN parts +385..+695.
11. **Epilogue roles mostly wait.** ncu on epilogue_gemv16: ~12K of 46K samples are mbar_wait(dfull) and ~20K are
    shared_b_wait_tag. Their own 16-row work is small, and ~24% of tail16's samples are no_inst.
12. **Resident B (M0's design) is slower at N=16.** One SM's B for an op exceeds a 35 KB slot (in_qkv ~45 KB, gate_up
    ~94 KB). Pieces wait on the previous op's slot, and the prologue blocks: v2 +505, of which B-ready is +443. Every
    resident or big-head variant tried was slower (see B path).
13. **Moving FIN + tail onto the prologue warps has not paid off yet.** M2a +410, M2b +161, M2b2 +94. FIN + tail
    itself shrinks (2.03 + 5.45 -> 1.07 + 3.20 us), but the prologue reaches `fin_full` ~2.7 us after the dump, and
    the SM's own validation starts only after the tail.
14. **"Fewer spills" is not "faster", and "slower" may be layout luck.** Re-scored on internal layouts, the
    prologue-pressure cuts first rejected as +57..+116 come out -21..-33 (see registers/spills). Score spill work only
    under 7L.
15. **Tooling traps.**
    - torch JIT hashes only the listed .cu/.cpp files. A .cuh-only edit reuses the stale .so when the extensions dir is
      reused. Use a fresh dir per csrc hash, as the `jdir` in hx_lay.sh does.
    - `gw_runs/ref_t16.pt` does not match int2 (0/4). Use `~/pear_work/g2_runs/ref16_base.pt` and `ref8_base.pt`.
    - res-5540cbcd and res-6f9ed0f1 share a hostname, so name locks by hostname plus GPU UUID.
    - tmux -t is a prefix match; use `-t =name`.
    - Timeline instrumentation inflates the wall (M0 4.25 ms vs 3.65 real). Use its deltas, not its absolute times.
    - The synthetic model is chaotic: an attention split count of 37 vs 36 gives rel ~1.0 logits. Compare tree vs
      chain per layer, or bit-exact against a reference of the same build.
16. **Correctness baseline.** T=0 tree vs chain differs only at bf16 ties (0-5 ULP margins, 0.125 steps). The
    page-crossing "bug" was rounding order (PEAR_TREE_PAGE_SAFE off, ef9777d). A chain-shaped tree is bit-identical
    to the chain.

## Protocol

- **Bit-exactness:** `mk_bench.py --T 16 --tree --compare ~/pear_work/g2_runs/ref16_base.pt` ("identical: 4/4"), and
  `--T 8 --compare ref8_base.pt`. GDN changes also need `tree/debug/gdn_tree_e2e.py --compare` (18/18 at T=16, 12/12
  at T=8). A non-exact change, such as a split change that reorders fp32 sums, needs these:
  - bf16-level agreement per layer;
  - chain-shaped tree == chain;
  - vLLM T=0 vs `~/pear_work/runs/ref_m0ids.jsonl`, with divergences at near-ties only (`tree/debug/margin_report.py`).
- **Timing tiers.** Tag every number with one of these:
  - `1B`: single binary, interleaved A/B (`g2_ab.sh`). Not acceptable as evidence for changes under ~100 us.
  - `4P`: 4 dead paddings 0/64/192/448 at mk_main's start x N interleaved reps (`g2_lay.sh`, `hx_lay.sh`,
    `sp_lay.sh`). This catches register-allocation luck but **not** internal layout.
  - **`7L` (required from now on):** `sp_ilay.sh <reps> <tags>`. Each tag is built at 7 layouts: as-is, plus
    `g2_pad3.py` E/P/W x 64/192. E is the end of WG1's branch, P the end of the epilogue's branch, W the start of
    WG1's branch. Runs are interleaved by sp_ab.sh, and `sp_ilaysum.py` prints per-layout medians, mean, min, max.
  - `TL`: timeline-instrumented (`g2_tl.sh`, `hx_tll.sh` lite). Use it for attribution only.
- **Promotion rule:** exact; 7L mean below the same-run base by more than max(spread, 20 us); no layout clearly worse;
  spills reported per role (`sp_cc.sh` + `sp_spills.py`, or `hx_cc.sh`). Measure on 2 GPUs when possible. The base
  must be re-measured in the same run, because GPUs differ by 20-35 us.
- **Shared GPUs:** take `exp.lock.<host>_<gpu-uuid>` only around the timed run. Busy loops (`*_busy`) pause on it.
  Release it before CPU post-processing.

---

## Ledger

Columns: **where** (commit or patch) | **idea** | **T=16 tree us** (vs same-run base) [tier] | **exact** | **spills** (LDL/STL
or bytes) | **verdict**: reason. Patches without a commit are in the session scratchpad
`/private/tmp/claude-501/-Users-subsir-Studio-Python-sglang-v2-tree/aaf3a15b-e2ec-48f1-ac12-d876f857766c/scratchpad/`
(written `SP/` below). "R!" marks a result that was later reinterpreted.

### B path / residency

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| 45aa2da, 4fdee57, 9ff2268, 9052099 | M1: streamed B (OP_PUB first-layer B, B ring + B issuer, BSENT debug, one ring counter); N=8 | T=8 harness ~4050 vs M0 3612; vLLM TL 4179 vs 3695 (+13%) | yes (vLLM 16/16) | 72 -> 60 B (9052099) | merged: the base of widening |
| b6f76f2 -> fd3820b | validated operand's head stages: first in the ring, then in two parity head buffers | TL 4.85 -> 4.19 ms (N=8) | yes | | merged (fd3820b) |
| E2 (no commit) | head 16 + ring 8 (N=8) | T=8 3995 vs 4050 (-55) [1B] | yes | | superseded by M2 |
| 645901b, reverted 3052ebd | E3: in_z head stages stored by its AUX_TWIN pair's prologue | T=8 4066 vs 4050 | yes | | rejected: no gain |
| SP/sab_e5.patch (MK_SAB) | SAB: B rides A's stage | T=8 4775 | no (0/4, quick-version bug) | | rejected: loses the weight prefetch |
| SP/sab_e5.patch | E5: pacing released by the B issuer after B's copy | T=8 4143 vs M0 3620 | yes | | rejected: same cause as SAB |
| SP/e6.patch | E6: prologue fills the first 20 B chunks by LSU, the rest by TMA (65 KB) | - | - | | dropped (time cap) |
| a9ee7bc | M2: B_NT=NT=16, 8-row sub-blocks, ring 8 + head 8 in 71,680 B | T=8 5047 vs M0 3640 | yes (vLLM 16/16) | 80/140 -> 308/480 B | merged |
| 10996f2 | tail residual per 8-row sub-block | T=8 5047 -> 4948 | yes | | merged |
| 750f550 | prologue reductions in 8-row groups; ring/head sized by B_NT | T=8 4948 -> 4899 | yes | 308 -> 180 B; static 9216 -> 8192 | merged |
| SP/mkwiden/xb.patch | X-B / LSU head prefill for acquired ops | hangs at T=16 | - | | rejected: deadlock (not debugged) |
| (mk-widen, no commit) | ring 16 / head 4 | 6531 vs 6547 [1B] | yes | | rejected: noise |
| (mk-perf-gemv) | one big head buffer (24 FP8 / 19 NV chunks); prologue waits for previous MMAs | 6648 vs ~6030 [1B] | yes | | rejected: in_qkv's B is ready before this SM's previous MMAs finish, so one slot serializes |
| SP/gw_th1.patch, SP/gw_rh1.patch | two half-size heads (12 / 9 chunks), + bulk-copied heads for acquired ops | 6459 / 6500 [1B] | yes | | rejected; R! probably layout or codegen |
| SP/gw_rb1.patch | fully resident B (A ring 6 -> 4, B region 108.5 KB) | 6681 [1B] | yes | | rejected |
| SP/gw_rb2v.patch | resident B + M0-style loop for resident instructions | 6581 [1B] | yes | | rejected; R! gw: re-measure on a smaller (T=16-only) kernel before writing it off |
| (mk-perf-gemv) | tight head-stage loop (~120 more issuer instructions) | 6225 (+190) [1B] | yes | | rejected: layout |
| SP/gw_r16.patch | 16-slot B ring, packed 2560 B slots, head 6 | 6052 [1B] | yes | | rejected: no gain |
| SP/gw_lsb1.patch | B ring filled by a full warp's cp.async (bypassing the TMA queue) | 6049 [1B] | yes | | rejected: copy spacing got worse |
| SP/gw_hf8.patch | FP8 head packed to 11 chunks | 6032 [1B]; T=8 4436 | yes | | rejected: neutral |
| (mk-perf-gemv2) | head reused across M tiles + 12-chunk FP8 head | +104..+300 [1B] | yes | | rejected: validation codegen sensitivity |
| (mk-perf-gemv2) | 4-slot B ring, bigger head | +300 | yes | | rejected |
| SP/g2/sh.diff | one 21-chunk head, 4-slot ring, `hempty` barrier | +8 / -0.5 (2 GPUs) [4P] | yes | | rejected: neutral |
| SP/g2/sh2.diff | sh + B issuer copies non-validated heads behind `hfull` | deadlock at T=16 | - | | rejected (not debugged) |
| 8df127f (mk-perf-halfchunk) | v1: B in two resident 35 KB slots, filled by the B issuer | 5490 -> 5628 (+140); T=8 4418 -> 4559 [1B, 3 reps] | yes (100/100 hashes) | | rejected |
| c0ce41b (mk-perf-halfchunk) | v2: M0's resident-B pieces (17 FP8 / 13 NV stages) filled by the prologue | 5995 (+505) [1B] | yes | | rejected: B-ready +443 (the prologue blocks on slots), MMA -35 net |
| SP/hx/p9.patch | 9th NVFP4 park slot (scale slots 24 columns) | 5422 vs 5430 (-8) [4P] | yes | same | parked: within spread; re-test under 7L (expected 10-30 us) |

### MMA issue

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| (mk-perf-gemv) | N=8 MMAs on T<=8 steps; no per-stage fence on head stages | no change | yes | | rejected |
| (mk-perf-gemv2) | each WG1 role in its own `__noinline__` function | +45..+164 (depends where the MMA role lands) | yes | MMA role 0 | rejected: the rest of mk_main is re-allocated |
| (mk-perf-gemv2) | warp-uniform issue loop | - | | | dropped: ptxas kept the values in vector registers, added reconvergence |
| SP/g2/r3.diff | MMA barriers from one base register (110 -> 102 instructions per stage) | +77 (noinline form only) | yes | new spills | rejected |
| sp m3 | mma_gemv2 ring slot/phase from counts | +11 vs e2 [4P] | yes | no change at REG_LO 64 | rejected: neutral |
| skeleton M1 | quiet catch-up, sleep backoff, SMSP remap of the MMA warp | not built | | | dropped: issue contention refuted (fact 5) |

### Hand-off / validation / polling

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| b52a469 (mk-perf-val; merged in 107c37e) | SHARED_B_REPOLL_NS 64 -> 1024 | 5625 -> 5537 [1B, 2 rounds]; sweep 256: 5608, 640: 5584, 1024: 5535, 1536: 5531, 2048: 5594, 4096: 6027 | yes | | merged: in_qkv B-ready p50 3.0 -> 1.3 us after down |
| 9444267 + 7fff286 | T=8 validation over all prologue threads (`sbw_off<TT>`), as its own noinline `zstagepub` laid out last | T=8 4988 -> 4456; T=16 6034 vs 6027-6042 [1B] | yes | | merged (a T=8 win; without 7fff286, T=16 ~+60) |
| SP/gk/val_ab.patch | same spread validation at T=16 too | T=8 -570, T=16 +125 [1B] | yes | | rejected; R? re-score under 7L (codegen) |
| SP/gk/val_spread_twin.patch | twin (in_z) validation after in_qkv's B-ready | T=8 -235, T=16 +75 [1B] | yes | | rejected |
| hx tw1 / tw2 | in_z validation after in_qkv's B-ready, after / before pro_ba_pub | +90 / +198 [4P] | yes | same | rejected: in_z's B-ready is on the GDN critical path |
| (mk-perf-gdn) | sentinel-word polling for shared B | +375 [1B] | yes | | rejected: more L2 requests than full re-polls |
| (mk-perf-gdn) | GDN input-poll backoff 256 / 512 / 1024 ns (on top of b52a469) | 0 / +7 / +23 | yes | | rejected |
| (mk-perf-gdn) | backoff in the FIN parts polls, +128 / +512 ns | +385 / +695 | yes | | rejected: latency-critical poll |
| SP/hx/e1.patch | counter-gated validation (spin on the relaxed count, then validate once) | 5469 vs 5428 (+40) [4P] | yes | same | rejected: the count lands after the finisher's whole tail, later than the words |
| hx sl14 / sl16 | SHARED_B_LOADS 12 -> 14 / 16 | +52 / +64 [4P] | yes | same | rejected |
| hx sl10 / **sl8** -> 09a8c21 | SHARED_B_LOADS 12 -> 10 / 8 (sweep 4 / 6 / 8 on the same GPU: 5372 / 5359 / 5342 vs 5413) | -33 / **-71** (5342 vs 5413; every padding better: -94/-69/-61/-60; repeated: -70.5) [4P x3] | yes (12/12) | same | **committed 09a8c21** (mk-perf-handoff): earlier chunks are validated and stored while finishers still write later ones; 7L check queued |
| f5285ed | ACC_CNT for T>8 rows in one atomic round trip (in_z) | 6095 -> 6037 (-57) [1B] | yes | | merged |
| d516662 | tail publishes B words + ssq before in_proj_ba partials; **fix**: T<=8 FIN later part tags its rows 8.. too | 5853 -> 5837 (-15) | yes | | merged (the fix matters: vLLM interleaves chain and tree steps) |
| dc0ba84 | pro_ba_part: every load of a thread in flight | 5845 -> 5837; T=8 5030 -> 5018 [1B] | yes | | merged |
| SP/gk/ba_defer.patch | in_proj_ba's b/a summed in the GDN core's input wait, not before B-ready | +28 [1B] | yes | | rejected |
| M2a (mk-perf-m2) | FIN + tail16 on prologue warps 8-11 before the next GEMV's validation | ~5885 vs 5478 (+410) [4P, 2 pads] | yes | 204 | rejected: tail serial before this SM's validation |
| M2a2 | + in_proj_ba partials deferred past B-ready | 5920 vs 5472 (+448) [4P] | yes | 204 | rejected: F_wait 4.6 us |
| c92b1fa (M2b) | two 8-row groups on warps 8-15 (rs_sum8 == rs_sum16 tested), residual by cp.async | 5631 vs 5470 (+161) [4P] | yes | 264 -> 204 | rejected: FIN + tail 1.07 + 3.20 us (base 2.03 + 5.45), but F_wait 2.66 us |
| b1f7833 (M2b2/b3) | + no dry run behind a finisher; finisher params stashed in smem | 5565 vs ~5471 (+94) [4P] | yes | | measuring, not promoted |
| 200ca22 (mk-perf-m3) | M3: grouped B-ready, BG = 4 (group 0 = head; B issuer streams a group once validated) | A/B discarded (collided with int21) | | | **open** |
| 3d4e332 (mk-perf-m4) | M4: gate_up -> down validated (2 parity copies, sentinels 0x88 / 0xFF), down polls from the start | 5825 vs ~5471 (+354) [4P] | yes | | rejected as specced (hypothesis: 148 SMs re-poll ~46 KB every 1 us through gate_up's stream, not confirmed); sweep of polls starting E = 16/40/100 counts early is **open** |

### Finisher / epilogue

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| a691d25 | one-pass 16-column epilogues (FIN + tail16, gemv16: SILU, Q_LL, red, CNT, logits; tc_ld x16; rs_sum16 / rs_max16) | 6070 -> 5854; T=8 5102 -> 5033 [1B] | yes | | merged |
| a8842f2 | tail16: x copies and ssq before v; FIN polls one later part at a time | 5835 -> 5790 [1B] | yes | | merged |
| 2a66f9e | FIN later part reads its parts table in one 8-byte load | 5746 -> 5721 [1B] | yes | | merged. R! The same idea measured +30 in an earlier attempt (rw_attribution.md): codegen noise |
| (mk-perf-rows) | noinline 16-row functions | +200 | yes | 736 B stack frame | rejected |
| (mk-perf-rows) | FIN's first poll round before the accumulator wait | +300..+500 | yes | spills | rejected |
| (mk-perf-rows) | tail residual prefetch on the T<=8 path | +20 | yes | | rejected |
| (mk-perf-rows) | factors16 combined with pro_ba | +80 | yes | | rejected |
| (mk-perf-rows) | tail16 as one runtime-kind instance (-950 SASS) | +35 [1B] | yes | | rejected; R? re-score under 7L (code size) |
| (mk-perf-rows) | in_proj_ba W loads at the tail's start | +200 | yes | | rejected |
| (mk-perf-rows) | ob packed bf16x2 (k12) | neutral | yes | | rejected |
| sp f0 / e6 | FIN16 bf16 outputs packed 2 per register (ob2[8]), at e1 / at 64/144/152 | +25 vs e1 / +82 vs e2 [4P] | yes | EPI 0/0 | rejected; **R? to re-score under 7L** (same signature as kv) |
| sp d1 | one shared_b_tail16 instance for both kinds | compiled, not scored | | EPI 0/0 at 144; mk_main -1869 SASS (-29 KB) | **open**: 7L queued |
| sp t1 / t2 | tail16 hi rows re-polled in place / i0 re-read at the count | compile only | | no change | dropped |

### GDN

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| 8a8f975 | GDN tree core out of line, polls 8 tokens at a time | | yes | mk_main 916/596 -> 76/120 B | merged |
| 1d2814c | conv taps from smem, split-mode instance, compile-time T | GDN_CORE 1663 -> 1300 us/SM/step [TL] | yes | 192/332 B | merged |
| f423673 | conv taps as branch-free smem loads; replay on the T=8 instance | GDN_CORE 1276, replay 549 (= chain) [TL] | yes | | merged |
| ce81f5f | conv taps from a per-node offset table; v (node, row) pairs over all 8 warps | conv 7.5 -> 3.7 us/instr; GDN_CORE 1280 -> 1122; 6045 -> 5931 (-114) [1B] | yes | | merged |
| 2abb504 | GNORM exchange: one polled word per thread, 16 tokens in one round trip | 5932 -> 5906 (-26) [1B, 4 reps] | yes | | merged |
| SP/gk/v2_solve_split.patch | solve over all 8 warps | ~neutral | yes | | rejected |
| SP/gk/v3_mma_merge.patch | rows MMA merged into 3 warps | slower phase | yes | | rejected |
| (mk-perf-gdn) | prefetch the next instruction in the role loops | neutral | yes | | rejected |
| (mk-perf-gdn) | drop the T=8 / T=4 GDN instances from the N=16 build (SASS 115.9K -> 89.4K) | +71 [1B] | yes | | rejected; **R? to re-score under 7L** (icache: smaller code should help) |
| (gdn agent, night) | per-key-head conv op (each key head's 9 items recompute 256 channels x 16 nodes) | not built | | | **open**: removes ~8/9 of the conv; needs a schedule op |

### Registers / spills

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| 22b66c9 | REG_EPI 120 -> 136 / REG_HI 168 -> 160 (an .inc for the epilogue) | 5790 -> 5750; T=8 5030 -> 5000 [1B] | yes (e2e 16/16) | 312/544 -> 204/292 B | merged |
| 39771ae | REG_EPI 136 -> 152, REG_HI 160 -> 152 (+ DREG) | -27 / -29 / -32 on 3 GPUs [4P]; pad spread 83-106 -> 14-21 | yes | | merged. R! On the single int2 binary it is +22..+35: int2 sat on a lucky allocation |
| 55dcbd4 | epoch + TMEM base re-read from smem per role, not held across the role split | 5526 -> 5474 (-52) [4P x3] | yes | EPI 0/0 at every pad (was 26/0 padded); PRO 48/36; WG1 34/21 | merged: the lottery's register-allocation part |
| 28c9855 | REG_LO 56 -> 64, REG_EPI 144, REG_HI 152 (DREG 144/152) | -20 / -22 (2 GPUs) [4P x3-4]; T=8 +19 vs e1 | yes | WG1 0/0 (was 34/21; mma_gemv2 19 LDL); EPI 2/1; PRO 48/36 | merged (HEAD) |
| sp e3 / e4 / e5 / g1c | REG 72/136/152, 64/160/144, 56/136/160, 64/128/160 | compile only | | EPI 14/7; EPI 40/20 + PRO 154/76; EPI 18/9; EPI 21/10 | rejected: EPI spills |
| sp k2b | xs_repoll forceinline at 64/144/152 | compile only | | EPI 61/29 | rejected |
| sp g1 / g1b / p2 | PRO: %tid re-read per instruction (no hoisted decompositions), at e1 / e2 | +86 vs e1 / +135, +57 vs e2 [4P] | yes | PRO 27/25 | rejected; **R? re-score under 7L** |
| sp k1 / r2 / r3 | PRO ring slot/phase from counts (+ %tid; + mma ring) | +54 / +108 / +80 [4P] | yes | PRO 14/13 .. 37/29 | rejected. **R! r3 under internal layouts: -21 vs e2** (GPU a: e2 5437 / 5542 / 5546 / 5501 / 5557, mean 5517; r3 5513 / 5492 / 5511 / 5465 / 5498, mean 5496) |
| sp kv | attn_kv_compact: v[] defined on every path | +116 [4P] | yes | KVC 10/8 -> 2/0 | rejected. **R! under internal layouts: -33 vs e2** (GPU b: e2 5468 / 5555 / 5563 / 5527 / 5583, mean 5539; kv 5565 / 5450 / 5503 / 5553 / 5459, mean 5506). ncu: the +116 was all no_inst. Full 7L re-score of base / int / e1 / e2 / d1 / kv / r3 is running (W layouts pending) |

### Code layout / icache

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| (gw / gw2 probes) | never-taken padding at mk_main start, callees, WG1 start, before prologue, before epilogue | +70..+90 / -8..+12 / +2 / +4 / +52 | yes | start pad: 256 -> 572 B on int2 | diagnostic (fact 1) |
| (gw) | ~480 never-taken instructions in the MMA role | +45 | yes | | diagnostic |
| (gw2) | ~100 extra instructions in stage_pub / zstagepub | +200 (all in the B-ready wait) | yes | | diagnostic |
| (mk-perf-rows) c1 | compile out every T<=8 path (-4.5K SASS) | -19; T=8 +280 [1B] | yes | | parked: needs a dual kernel (each DecodeStep owns its GDN record, ring, TreeBuf and counters, so these must be shared; the 16-row functions' `static_assert(NSB==2)` is in non-template code) |
| sp footprint (ncu, e2) | hot-code measurement | 471 KB executed, 260 KB = 99% | | | fact 2 |
| sp 7L of e2 | role-boundary pads E/P x 64/192 | +59..+115 over as-is | yes | identical allocation | fact 1: as-is HEAD is lucky |

### Schedule / cost model

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| 4c6f871 | 148-SM splits (draft attention 19 splits, GEMV bands, in_z even split when the balanced one leaves SMs empty) | - | | | merged (correctness: a hang at 148 SMs) |
| fec1bfb | `lighten`: SMs holding down's finisher tiles get the short in_qkv / attn_qkv ranges; in_z's balanced split counts FIN_PEN = 12 | 6034 -> 6026-6028; second GPU 6003-6011 -> 5993-5997 [1B] | yes | | merged (~-10) |
| adc6b6f (mk-perf-handoff) | PEAR_SCHED_OVERRIDES="SEG_PEN=4,FIN_PEN=24" hook; hx_lay.sh reads `src_<tag>/.sched_env` | tool | | | committed (not on int2) |
| hx (hx_spread.py) | FIN_PEN 6 / 24 | no change in any op's stage spread | | | rejected: lighten only permutes in_qkv's ranges; in_z stays even |
| hx | SEG_PEN_FP8 6 (out/o_proj 0:8 9:20 12:20 15:100); SEG_PEN 4 (down 16:20 20:120, in_z then balanced); SEG_PEN 1; LAST_E 10 (gate_up 30..39) | running vs b3 [4P x3] | no (split order) | | **open**; bf16-level checks on winners |
| hx zb | in_z balanced split (5..18 stages) when it has no empty range | ~+50 (5466-5481 vs 5405-5434) [4P, partial] | **no** (0/4) | same | rejected: ACC_CNT rounds each part's sum to fixed point, so the split changes the bits; the in_z stragglers are not critical |
| SP/cpmodel/ | critical-path what-if model (`cp_model.py`: sig / R / M / E per op; ALPHA 0.85; W0 ring + parks) fitted on lite timelines (M0 pid 209801, N16 183743) | in progress | | | **open** |

### Prefetch / L2

| where | idea | T=16 us | exact | spills | verdict |
|---|---|---|---|---|---|
| hx e1 | shared-B consumers wait_counter_relaxed on the producer's relaxed count before validating | +40 (5469 vs 5428) [4P x3] | yes | same | rejected: the count lands after the finisher's whole tail (ba partials) |
| hx p9 | N=16 scale slots 24 cols at T_SC 32: 9 regular NVFP4 park slots (schedule.py mirror) | -8 (5422 vs 5430; pads -28/-3/+2/-3) [4P x3, 55dcbd4] | yes | same | marginal: within spread |
| hx fp0 / rev (TL) | FIN_PEN=0; in_qkv ranges in reverse SM order (PEAR_HX_REV debug) | lite wall 5503 = 5503 base; rev 5579 | yes | | diagnostic: the slow in_qkv instructions follow the 26-27-stage ranges (B-ready +1 us: 2 validation batches; post +2 us: 5-6 late stages), not the SMs |
| hx lite2 (TL) | MMA completion (xempty lands) - last MMA issue, per instruction, M0 vs N16 | ~200-300 ns both (in_qkv 316 -> 265, gate_up 219 -> 245, down 239 -> 217 mean) | | | the tensor pipe does not lag at N16: the catch-up is the issuer's own execution (post ns/stage in_qkv 121 -> 224, out_proj 159 -> 290, down 188 -> 333) |
| hx pf12 / pf24 | producer: cp.async.bulk.prefetch.tensor.L2 of the next 12 / 24 stages when ring + parks are full | 5838 / 6086 vs 5445 (+393 / +641) [4P], every padding worse | yes | WG1 0 | rejected: it also fires during the catch-up (a full ring is normal then), and lines are evicted under evict_first before use, so HBM traffic doubles |
| (mk-perf-rows) | L1 prefetch of in_proj_ba's W | +55 | yes | | rejected |
| (mk-perf-gemv2) | pacing removed | +18..+21 (2 GPUs) | yes | | rejected: pacing helps |

### Other (attention, sampler, correctness)

| where | idea | T=16 us | exact | verdict |
|---|---|---|---|---|
| 1984278 | attention query-row norms two at a time (shuffle chains interleave) | 6103 -> 6043; T=8 5071 -> 5022 [1B] | yes | merged |
| (attention agent) | four tweaks of the N=16 attention split (+5 us/layer, ~80 us/step: q norm, RoPE, k/v writes) | none measurable | yes | reverted |
| 2937a2b | tree sampler at B=16: 57.6 -> 41 us/launch (chain 31) | | yes (parity tests) | merged |
| 7384deb | spec sampler scratch may reach into stg (64 KB chunk > B region) | build fix | | merged |
| 31aca46 -> ef9777d | PEAR_TREE_PAGE_SAFE (chain step at page crossings) | ~1/3 of steps fell back | | off by default: rounding, not a bug |

---

## Open questions

1. **Why is the per-stage catch-up 1.8x slower even for resident stages?** Candidates: B-ring bookkeeping (+17
   instructions per stage), icache (no_inst 25% vs 16% on mma_gemv2), L2 contention from validation polling during the
   tail (gate_up's late stages at 455 vs 380 ns, ~5.9 vs 7.0 TB/s). Nobody has isolated it yet.
2. **Can the hot code fit?** 260 KB is hot. Options: a T=16-only kernel (c1 was -19 / T=8 +280 under 1B), dropping
   GDN instances (+71 under 1B), d1 (-29 KB). All of these must be re-scored under 7L before any conclusion.
3. **Which single-binary or 4P rejections were really layout luck?** Re-score under 7L, in this priority: g1 / g1b / p2 /
   k1 / r2 (PRO pressure), f0 / e6 (FIN16 packing), gk val_ab, the GDN-instance drop, tail16 one-instance, p9, gw_rb2v.
4. **in_qkv's 27-stage floor:** can the GDN core sum 3 `ll_parts` (Q_LL > 2 parts per tile) without breaking
   bit-exactness, or with a documented bf16-level rule?
5. **Hand-off chain:** M3 grouped B-ready (unmeasured); M4 with early-count gating; M2b2's 2.7 us `fin_full` lag (where
   is the prologue when the dump lands?).
6. **SHARED_B_LOADS:** where is the optimum (4/6/8), and does the same batching help the NVFP4 validation (gate_up)?
7. **Cost model:** do the cpmodel predictions rank candidates correctly? Calibrate against the 7L numbers above.
8. **GDN:** the per-key-head conv op (needs a new schedule op), and the z-word lateness from in_z's CNT path.
