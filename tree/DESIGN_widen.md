# Widening the Blackwell NVFP4 megakernel's verify width (N = 8 -> 16/32/64/128)

Base for draft-tree verification (tree budget = N verify tokens). Paths are under
`pear/models/qwen3_5/deploy/blackwell/`: MK = `nvfp4/csrc/megakernel.cu`, AT = `nvfp4/csrc/attention.cuh`,
GT = `nvfp4/csrc/gdn_t.cuh`, SS = `common/csrc/spec_sample.cuh`, SC = `nvfp4/schedule.py`. Line numbers are as of
commit 3d7806f (they drift as the code changes).

## Decision

Stream B (the step's activations, MMA N) per stage through a B ring next to A (weights, MMA M=128), from the copy of
the activation already published in global memory (PRO_ACT / shared B), instead of building the instruction's whole B
in a resident smem slot. Resident B with shorter K bands breaks the <=2-parts-per-M-tile invariants (Q_LL, EPI_SILU) at
N>=16 and cannot handle the LM head. Every GEMV in production except layer 0's two in_proj ops is already fed from
global (shared B for gate_up / in_qkv / attn qkv / lm_head; stage_inputs after a counter for down / o_proj; GT_GNORM act
for out_proj; PRO_COPY_B twin for in_proj_z).

## Where N=8 is baked in

Tags: [C] constant/size only, [L] layout/algorithm change, [8] keep per-8 code, wrap in a loop over 8-token sub-blocks.

- MMA/TMEM/B layout: NT=8 and the static_assert (MK:47-48) [C]; IDESC_* N field (MK:146-148, must be (N>>3)<<17,
  N a multiple of 16) [C]; B descriptor LBO 128 -> N*16, SBO 1024 -> 128 (MK:426) [C]; B_KSTEP (MK:429) [C];
  accumulators at tmem + slot*NT (MK:439, 1061, 1258) [C]; T_SC / park maps (MK:129-141) [C, shifts TMEM map];
  CHUNK_B / SFB_* / B_CHUNKS / B_SLOT_BYTES / SMEM_BYTES (MK:100-126) [L: replaced by the B ring]; SFB tcgen05.cp
  32x128b.warpx4 replicates rows 0..31 into each lane quadrant (MK:206-211, 477-480): correct for N<=32, N=64/128 needs
  the block-scale SFB TMEM layout for N>32 [L, unverified: prototype with a unit GEMV].
- Literal 128-byte group strides in the B layout (-> N*16) [C]: b_addr MK:1361, b_off MK:1730, silu_quant_tile codes
  MK:550, shared_b_reset MK:716/721, shared_b_tail_kind MK:899/933, GT:1061 and GT_CHUNK_B GT:125, attention combine
  act layout AT:887 (uses ATT_NT; must use the GEMV's N).
- Epilogue (REG_EPI=120): epilogue_gemv MK:1203-1335 [8] (v/part/tot/inc[NT]: loop sub-blocks with tc_ld_x8(t_d+8*sb));
  epilogue_fin MK:1006-1137 [8] (fslots need a sub-block dim [L]); shared_b_tail_kind MK:833-993 [8] (xchg holds T<=8,
  rs_sum8/rs_max8 MK:619/644, ssq lanes MK:981-990); shared_b_centre MK:665-705, shared_b_factors MK:1145-1184,
  shared_b_ba_part MK:779-825 (mma m16n8k16 n=8 tokens) [8]; silu_quant_tile MK:534-579 [8]; static smem epi_x
  MK:2439, RED_FLOATS MK:315 must not grow (dynamic 223,232 of 232,448 B; ~2 KB spare).
- Prologue: pro_norm_rows MK:1757-2010 / AUX_SPLIT / mark_dep_early only serve layer 0's PRO_NORM_IN -> give layer 0 a
  publisher [L]; repoll/stage_pub MK:1378-1600 assume NPRO%NT==0 [C]; pro_ba_pub/pro_ba_part MK:2018-2147 [8].
- schedule.py: NT, CHUNK_B, SFB_CHUNK (SC:42-44), ATT_NT, ATT_PO_BLOCK, ATT_COMBINE_ITEMS (SC:53-56) [C];
  PARK_IN/OUT/NV (SC:202) clamp to the new park maxima; SEG_PEN / SEG_PEN_FP8 / LAST_E (SC:209-215) retune;
  check_prologue B_CHUNKS/SFB_CHUNKS assert (SC:930-937) [L]; split helpers unchanged under streamed B.
- Attention: ATT_NT=8, ATT_ROWS=6*NT, QUAD_ROWS (AT:11, 494): one M=128 tile holds N<=21; Q staging (AT:40-41, 521);
  KV write pairs (AT:507-570) [8]; po/ml and combine per 8-token chunk [L]; causal lim (AT:530) -> tree mask later.
- GDN: GT_MAXT=8 sizes the record (GT:14, 40-41) [C] and the smem V/VV/RS slots, GtMisc M/N[8][8], gt_coeffs,
  register arrays, the sequential replay over committed c (GT:575-660) [L]; chain: loop the T<=8 core over 8-token
  chunks carrying H via the replay recurrence (bit-exact vs two T=8 steps); performance path C=16 tensor-core WY.
- Spec sampler: SS_MAX_T=16 [C]; phase A needs T*chunks <= nsm (SC:712 assert, fails at T>=10 on 148 SMs) [L].
- BOOK/PREV: PREV_T_MASK=15 (4 bits) step.cuh:49 (+ uses) [C: widen]; runner.py ties verify width to NT-1 drafts [L].

## Streamed-B change set (M1, at N=8 first, bit-exact)

1. smem/barriers: B ring replaces xb/sfb (MK:2449-2451) with bfull[NB]/bempty[NB] + a per-instruction bready barrier;
   xfull/xempty go.
2. B issuer on a free lane (warp 6 lane 0 or warp 7 lane 1): per GEMV wait bready, then per stage in MMA order wait
   bempty, expect_tx, bulk-copy chunk kc(k)'s codes + scales from in0 + (epoch&1)*act_stride.
3. MMA (mma_gemv2 MK:413-525): B from the ring slot, wait bfull per stage, commit bempty next to empty.
4. Prologue B validity: acquired ops (down, o_proj) wait_counter + fence.proxy.async.global + arrive bready; validated
   ops one read-only validation pass (shared_b_words / repoll without smem stores) then arrive; in_proj_z becomes
   PRO_ACT on in_qkv's published copy. Debug build: scan landed B stages for 0xFF sentinels and trap.
5. Layer 0: an op that publishes RMSNorm(embedding) as the FP8 (qkvz) and BF16 (ba) operands; pro_norm_rows leaves.
6. schedule.py: drop B_CHUNKS/SFB_CHUNKS asserts for streamed B; mark_split / mark_twin / mark_dep_early become no-ops.

Sizes: B per stage NVFP4/FP8 1.3/1 KB at N=8, 10/8 KB at N=64, 20/16 KB at N=128; ring slots in 71,680 B: 16/7/3;
extra L2 bytes per stage vs A ~0.56x at N=64 (gate_up ~56 MB from L2 vs ~100 MB weights from HBM).

## Milestones

| # | Scope | Check | Risk |
|---|---|---|---|
| M0 | split NT into the GEMV width (B_NT) and per-8 code; fix 128-literals, LBO/SBO, B_KSTEP, IDESC from B_NT; widen PREV_T; build at N=8 | bit-exact vs tree/record_outputs.py reference (16/16 identical on the unmodified kernel) | none |
| M1 | streamed B at N=8 (above) | bit-exact + sentinel-trap debug build | low-medium (+7% L2, TMA queueing) |
| M2 | N=16 chain: sub-block loops (epilogue/FIN/tail/SILU), attention single tile, GDN 2 chunks, sampler item loop | N=16 build at T<=8 bit-exact; T=16 rows 0-7 vs a T=8 step | medium |
| M3 | N=32/64: SFB TMEM copy for N>32 (unit GEMV first), attention row tiles, GDN 8 chunks, ring 7 slots | prefix checks vs M2 | high (B traffic, finisher tails, GDN chunks) |
| M4 | N=128 | prefix checks | high |
| M5 | trees: attention ancestor mask + depth positions, GDN masked solve, ancestor conv windows, KV compaction, path replay, tree sampler (target-only verify: sample p per node, continue iff a child) | chain-shaped tree == M3/M4 | - |

## Revised order (2026-11-27)

Accept measurements (sglang real runs, gsm8k T=1: chain 5.47, sampled tree + RRS B16 5.82, B32 6.16, B64 6.25,
B128 6.42; deterministic tree + target-only is 9-17% lower at B16-64) say the sampled tree + RRS (sglang's
`build_selector_tree_sampled` + `dflash_tree_rrs`) is the T=1 design, and that it pays most where the budget is small.
So the tree comes right after N=16:

1. M1 streamed B at N=8 (bit-exact).
2. M2 N=16 chain (bit-exact prefix checks).
3. **M2-tree at N=16**: tree build in the draft phase (deterministic shape by rank from the selector lattice, Gumbel
   draws per node at T>0, per-node q stored), attention ancestor mask + depth positions, GDN ancestor solve (fits stg
   at N=16), ancestor conv windows, KV compaction of the accepted path, path replay, sampler: per-node RRS over the
   drawn children (q on 16 candidates: residual updates touch 16 entries) and greedy tree verify at T=0.
4. M3 widen to 32/64 only if the N=16 step-time measurement says the extra budget pays.
