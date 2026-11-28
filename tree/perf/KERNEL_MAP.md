# KERNEL_MAP: PEAR NVFP4 decode megakernel at verify width N = 16 (B300, sm_100)

Branch mk-tree-int2, HEAD 28c9855. Line numbers are at that commit and drift with edits; re-grep before you trust one.
Paths are relative to `pear/models/qwen3_5/deploy/blackwell/`:

| tag | file | | tag | file |
|---|---|---|---|---|
| MK | nvfp4/csrc/megakernel.cu | | SC | nvfp4/schedule.py |
| CM | nvfp4/csrc/common.cuh | | SP | nvfp4/step.py |
| GT | nvfp4/csrc/gdn_t.cuh | | ST | common/csrc/step.cuh |
| GR | nvfp4/csrc/gdn_tree.cuh | | TR | common/csrc/tree.cuh (+ tree_build.cuh TB, tree_sample.cuh TS) |
| AT | nvfp4/csrc/attention.cuh | | SS | common/csrc/spec_sample.cuh |

Widths: `B_NT = 16` (CM:15) is the MMA N and the B rows. `NT = B_NT`, `SB = 8`, `NSB = 2` (MK:57-58). The per-token
code runs on 8-row sub-blocks, and has 16-row variants (`*16`) for T > 8. `B_GS = B_NT*16 = 256` (CM:16).
`TREE_MAX = 16`, `TREE_FRAME = 8` (TR:7-8). `GT_MAXT = 8` is the chain core's limit; `GTT_N = 16` is the tree core's (GT:14, GR:15).

## 1. Warp roles, warpgroups, registers

Kernel `mk_main` (MK:3034): `__cluster_dims__(2,1,1)`, 512 threads (`NW = 16`, MK:29), one CTA per SM, persistent.
Warp ids: `W_EPI0 = 0`, `W_PROD = 4`, `W_MMA = 5`, `W_PRO0 = 8`, `NPRO = 256` (MK:34-35).

| WG | warps | role (MK line) | setmaxnreg (step / draft) |
|---|---|---|---|
| 1 | 4 | TMA producer (3146): A ring loads, attention KV loads | `REG_LO = 64` (dec at 3144) / same |
| 1 | 5 | MMA issuer (3175): TMEM parking, `mma_gemv2`, `attn_mma`; allocates and frees TMEM (3116, 3775) | 64 |
| 1 | 6 lane 0 | B issuer (3271): streams each GEMV's B into the B ring | 64 |
| 1 | 6 lane 1 | aux rows: shared-B finishers' draft rows -> `red.release` on `SharedBExt::aux_ctr` (3253) | 64 |
| 1 | 7 lane 0 | `pro_cnt` releaser (3302): each non-relaxed GEMV prologue's `red.release.gpu` | 64 |
| 0 | 0-3 | epilogue (3350): TMEM lane quadrant `q = warp & 3`, one accumulator row per thread | `REG_EPI = 144` (inc at 3351) / `DREG_EPI = 144` |
| 2-3 | 8-15 | prologue warps (3415): B validation, the GDN core, attention softmax/combine, sampler, PUB/EMBED/BOOK/PREV/ZERO/KVC | `REG_HI = 152` (inc at 3416) / `DREG_HI = 152` |

- `REG_LAUNCH = 128`. Budget: 128*64 + 128*144 + 256*152 = 65,536 = 512*128 exactly (static_assert MK:45). The draft
  split is identical at HEAD, so the `if constexpr` setmaxnreg at 3389 and 3738 compile to nothing. The comments at
  MK:36-43 give the history: 136/160 -> 152/152 -> 64/144/152 (this HEAD).
- Draft phase (`a_param.draft`, MK:3320): `dk::ProdRole` (warp 4), `dk::MmaRole` (5), `dk::EpiRole` + `dk::BaseRole`
  (0-3), `dk::WrkRole` (8-15). Warps 6-7 idle. `BAR_DRAFT = 15`. The ring positions are handed off via `DraftHandoff` (MK:3022).
- Named barriers: `BAR_PRO = 1` (256 prologue threads), `BAR_EPI = 2` (128), `BAR_GDNT = 5` (GDN coefficient warps
  6-7 of the prologue), `BAR_DRAFT = 15` (MK:190-191, 2943).
- Values re-read from smem inside each role, so they are not live across the role split: `MK_EPOCH`, `MK_TMEM`,
  `MK_ROLE_RANGE`, `MK_ROWS` (T from `irange_sh[2]`) (MK:3126-3133).

Per-instruction loops (every role walks the same per-SM list `[i0, i1)` and replays the same `RingPos`s: `cc` (A stages),
`seg` (accumulator buffers), `xg` (GEMV parity), `bn` (B ring)):
- **Producer**: for a GEMV it first applies the gate: unless the previous GEMV was relaxed or the instruction has `AUX_NOGATE`, it waits
  `epi_count >= last_gemv` (3159). Then `produce_gemv` (424): per stage it waits `empty`, applies PACE (sec. 3), and issues
  `tma_load_2d_pol` of A (paired: two 64-row boxes) plus `bulk_g2s` of the SFA atoms with an evict-first policy, then publishes `prod_n`.
  For ATTN: the same gate, `produce_attn`, then a wait on `att_rel`.
- **MMA**: for a GEMV with park slots (`pmax`), it parks landed stages into TMEM while B is not ready (3203-3228, `tcgen05.cp
  128x256b` A plus `32x128b.x4` SFA, then commit `empty`). Otherwise it waits `xfull[xg]`. Then `mma_gemv2<KIND>` and a commit to `xempty[xg]` (3247).
- **B issuer**: waits `xfull[xg]`, `fence.proxy.async.global` (3283), then for each stage `k >= head_stages`: waits `bempty`,
  `expect_tx(CHUNK_B [+ SFB_CHUNK])`, and bulk-copies the codes (+ NVFP4 scales) from `in0 + (epoch&1)*act_stride`.
- **Epilogue**: stores `done|op<<16` and `aux` to smem (3363). For a GEMV, `epilogue_gemv`. Then `named_sync(BAR_EPI)`.
  `ept 0` counts: `red_relaxed_add` if `DONE_RELAXED` or `AUX_EPI_RELAXED`, else `red_release_add` +
  `__threadfence_block`. Then `epi_count = ii - i0 + 1` (3385). It counts every op with `done`, not only GEMVs.
- **Prologue**: an op switch (3439-3596), then the GEMV B-ready path (3597-3735, sec. 3/4).

## 2. Instruction / op model

`Instr` (ST:9, 32 B): `op, desc` (u16), `dep, done` (u16 counter ids, `0xffff` = none), `r0, r1` (GEMV stage range; other ops: the item),
`tile` (index among `n_inst`), `aux`, `pr0, pr1` (the AUX_SPLIT peer's range). `OpDesc` (MK:240, 256 B, SC `DESC`):
`w, tmap, sf, in0, res_in, nw, x_out, r_out, acc, rec, p[4], alpha, gs, eps, act_gs, K, n_out, kind, pro, src, acc_fmt,
n_inst, paired, mtiles, acc_bytes, res_bf16, epi, val, xn, ll, gate_ll, qstash, twin, act_stride, fin, fslots, fparts,
shared_b_cons, shared_b_stride, shared_b, shared_xn, shared_b_ext`. Other descriptors reuse the same 256 bytes: `GdnTDesc` (GT:93), `AttnDesc`
(AT), `SsDesc`, `BookDesc`, `PrevDesc`. `SharedBExt` (MK:291, 128 B) holds the finisher parameters.

| code | Op | role / where |
|---|---|---|
| 0 | OP_GEMV | all of WG0/1 + prologue B-ready |
| 1, 2 | OP_GDN, OP_GDN_QK | legacy codes; not dispatched by mk_main |
| 3 | OP_ATTN | producer `produce_attn`, MMA `attn_mma`, prologue `attn_split` (AT:506) |
| 4 | OP_ATTN_COMBINE | prologue `attn_combine` (AT:830); `aux & 1` = AUX_DRY copy |
| 5 | OP_EMBED | prologue (3484) |
| 9 | OP_ZERO | prologue: KV block zeroing |
| 10 | OP_GDNT | prologue `gdn_t_core_any` + `gdn_t_finish` (3502) |
| 11 | OP_GDNT_PRE | prologue `gdn_t_replay_any`, split-mode replay; no counter |
| 12-14 | OP_SS_A/B/C | prologue `ss_phase` (MK:2902) |
| 16 | OP_BOOK | prologue `book_inputs` (SM 0, first) |
| 17 | OP_PREV | prologue `prev_outputs` (last SM) |
| 18 | OP_PUB | prologue `op_pub` (MK:2858): RMSNorm(embedding) into layer 0's B layout |
| 19 | OP_KVC | prologue `attn_kv_compact` (AT:955) |
| >= 32 | draft ops | `DK_OP_BASE = 32` (MK:22), run by the dk roles after `sm_draft[sm]` |

Enums (MK:216-238): `Epi` RED/LOGITS/SILU; `Kind` NVFP4/FP8/BF16; `Pro` NORM_IN/NORM_RESID/GDN_NORM/ACT/COPY_B;
`AccFmt` F32/CNT. At HEAD every GEMV B is streamed from global memory (SC `finalize` assert, SC:987). `pro_norm_rows` is
called only by `op_pub`. Every RMSNorm consumer is turned into `PRO_ACT` with `nw != 0` (shared B, SC `shared_b_consumer`).

Lists: `sm_off[sm] .. sm_off[sm+1]` per CTA, with draft instructions from `sm_draft[sm]` (MK:3108-3112). Order is the SC append order,
plus `insert` for `OP_GDNT_PRE` at `pre_at`.

**Counters and epochs**
- `epoch` = `ld_acquire(a.epoch)` at launch. CTA 0 advances it once all CTAs have read it (`a.epoch[1]` arrivals, MK:3761).
  Counters are never reset. A wait target is `(epoch + 1) * ctr_count[dep]` (`dep_target`, MK:3434). `ctr_before` uses a
  signed difference that is wrap-safe (CM:298).
- `ctr_count` = 2 x instructions for every op: GEMV prologue + epilogue (SC `add_gemv` `new_counter(2*n_inst)`). For prologue-warp ops,
  `release()` (MK:3424) plus the epilogue loop's count.
- `wait_counter` (CM:302) spins with relaxed loads, then does one `ld.acquire`. It does not use `fence.acq_rel`, because that would wait for the SM's TMA loads.
  `wait_counter_relaxed` exists for validated data.
- GEMV prologue count: non-relaxed -> `st.release.cta` of `pro_cnt` -> warp 7 lane 0 `red.release.gpu`, in order. Relaxed ->
  pt 0 `red.relaxed` directly (3671-3678).
- `DONE_RELAXED = 0x8000` in `done` (MK:108): validated ops (`val`), plus `mark_dead` for counters nobody waits on.
- Parity copies keyed by `epoch & 1` (acc, validated outputs, B copies, ssq, xs, act): the current launch writes copy e and resets copy e^1
  (`zero_next_acc` MK:2882, `shared_b_reset` MK:829, the GDN `act` reset GT:1267).

## 3. GEMV pipeline

**A ring.** `NSTAGE = 6` (even for attention), `A_BYTES = 16384` (128 rows x 128 B, SW128), `SFA_BYTES = 2048`,
`STAGE_BYTES = 18432` (MK:99-111). Stage = (M tile, 128-byte K chunk); `spm = stages_per_mtile` (MK:368): NVFP4 K/256,
FP8 K/128, BF16 K/64. Barriers: `full[6]` (TMA tx), `empty[6]` (MMA commit).

**PACE.** `PACE = 3` (MK:105). `aux` bits 16-19 override it: SC `PACE_ATT = 2` (o_proj, in_z), `PACE_GN = 3` (out_proj).
While `stg_count < ii-i0+1` (this instruction's prologue has not reached its real run), the producer keeps at most `pace` stages
beyond the landed ones (MK:441-446). The prologue sets `stg_count` just before validation (3652, fast_act 3718).

**TMEM (512 columns, N = 16).**

| cols | use |
|---|---|
| 0-31 | accumulators: 2 segment buffers `seg.slot * B_NT` (`dfull[2]`, MMA commit; `dempty[2]`, count 4 epilogue warps) |
| 32 + 32p, p < 15 | FP8 park slots (`T_PARK_F8 = 32`, `MAX_PARK_F8 = 15`) |
| 64-127 | NVFP4 scale slots (`T_SC = 64`, `N_SC = 2`, `SC_COLS = 32`): SFA k-steps at +0..15, SFB at +16/+18/+20/+22 |
| 128 + 48p, p < 8 | NVFP4 park slots (`T_PARK_NV = 128`): A 32 cols, then SFA 16 cols at +32 (`MAX_PARK_NV = 8`) |

`HAS_PARK_NV9` is false at N = 16 (MK:176), so SC `PARK_NV = 9` is clamped to 8. `IDESC_N = (16>>3)<<17`; `IDESC_NVF4/F8/BF16` are at MK:186-189.

**B path at N = 16** (computed from the MK:114-160 formulas)

| item | value |
|---|---|
| `CHUNK_B` | 2048 (16 rows x 128 B, K-major core matrices `[group][row][16 B]`, LBO `B_GS = 256`, SBO 128) |
| `SFB_HALF` / `SFB_CHUNK` | 256 / 512 (row n's 16 B per half; `sfb_pos` MK:182) |
| `BR_SLOT` | 2816 = CHUNK_B + SFB_HALF + 512 (the reach of the 32-row scale copy), rounded to 128 |
| `NB` (ring slots) | 8 -> ring 22,528 B at `sm.bring = sm.xb` |
| `NB_HEAD` | 8; head buffers `[2 parity][8][BR_SLOT]` at `BH_OFF = 22528`, 45,056 B -> ends at 67,584 (4,096 B spare in `B_REGION`) |
| `B_CHUNKS`, `SFB_CHUNKS` | 35, 20 (max K chunks per instruction; SC `check_prologue` SC:1029) |

- `bfull[8]` (B-issuer tx), `bempty[8]` (MMA commit per non-head stage). Position `bn`: slot `bn % NB`, phase `(bn/NB)&1`.
- `xfull[2]`/`xempty[2]` by GEMV parity `xg`: the prologue arrives on `xfull` when B is valid/acquired. The MMA issuer and the B issuer both wait on it.
  The MMA commits `xempty` when its MMAs are done, and the next same-parity prologue waits for that commit (3611).
- **Head**: `head_stages` (MK:2287) = `min(NB_HEAD, nck)` for a validated PRO_ACT operand (`act_stride != 0`), else 0.
  The prologue's validation stores those chunks from registers into the head buffer (`head_store` MK:2147), then
  `fence_async_smem` (3660). The B issuer starts at stage `hs`. The MMA reads head stages without waiting on a barrier (`b_get`, MK:516).
- **Validation** `stage_pub` (MK:2292 -> noinline 2269; T = 8 on the 16-row build -> `zstagepub` 2279): one token row per
  prologue thread (`pt % 16`, rows >= T return). `shared_b_words` (2157) / `shared_b_words_nv` (2203): every 16-byte word of rows < T
  loaded `ld.relaxed`, `SHARED_B_LOADS = 12` in flight (NV: `KC = 10` code + `KS = 3` scale words per thread). Stale words
  (`shared_b_stale` 2138: FP8 any 0xFF byte; NVFP4 code nibble 0x8; NVFP4 scale 0xFF in `.x`/`.z`) are re-polled in rounds
  with `__nanosleep(SHARED_B_REPOLL_NS = 1024)` (MK:198). A dry run (`AUX_WARM`, `is_dry`) runs the same code with 1 row and no polling.
- Debug: `MK_DEBUG_BSENT` makes `b_sentinel_check` (MK:465) trap on a sentinel inside a landed B slot.

**mma_gemv2** (MK:496), one elected lane; descriptors are carried in uniform registers:
1. `r.advance(np)` past the parked stages. Per M-tile segment, wait `dempty[sg]` when `sg.n >= 2`; `t_d = tmem + sg.slot*16`.
2. Parked stages `[pk0, pk0+np)`: wait `bbar` (= `xfull`, only when the MMA waits for B: AUX_PERM) before the first MMA.
   `b_get` (a head slot, or a wait on `bfull`). NVFP4: 2 x `tcgen05.cp 32x128b.x4` SFB into the scale slot, then 4 x `tc_mma_nvf4_ts` (A from TMEM);
   FP8: `tc_mma_f8_ts`. `b_done` commits `bempty`.
3. Ring stages: wait `full[r.slot]`, then `bbar` once. Then a burst (do-while `mbar_test` on the next `full`): `b_get`; NVFP4 does
   2 SFB + 4 SFA `tcgen05.cp` into scale slot `sc` (`sc ^= 1` per stage); 4 k-step MMAs (`B_KSTEP = 32` desc units);
   commit `empty[r.slot]`; `b_done`.
4. At the end of a segment, commit `dfull[sg]`. Afterwards all lanes advance `cc` by nst, `seg` by nseg, and `bn` by `nst - min(H, nst)`.

**AUX_PERM** (`perm_pl`/`perm_stage` MK:411-420): the park block of P = `pmax` stages starting at stage L = `min(6, nst-P)` is
loaded first. The MMAs still run in stage order. SC `PERM = {gate_up, down, lm_head, qkv, in_qkv}` (SC:213).

**Epilogues** (`epilogue_gemv` MK:1944 dispatches: `d.fin` -> `epilogue_fin`, `T > 8` -> `epilogue_gemv16` MK:1836, else
the 8-row loop). Per segment: wait `dfull`, `tc_ld_x16` (16 columns), arrive `dempty`, then by format:
- `has_factors` (shared-B consumer, `erstd`): first waits for the prologue's B-ready tag (`shared_b_wait_tag`, 1848), then
  `shared_b_factors` (1719) polls the producer's `ssq` and `cs` slots (sentinel ~0u, 64 ns backoff) -> `f_t = rstd_t / c_t`
  into smem. `v *= f_t`. Warp 0 sets the factors tag, which `pro_ba_pub` waits on. A twin (in_z) reuses the factors.
- `EPI_SILU` (gate_up, paired gate||up tile): `silu_quant_tile16` (1790) does the even/odd exchange through `sm.xchg`, bf16
  silu * up, NVFP4 quantization with `act_gs`, and writes codes and e4m3 scales into down's B layout at `p[0]` (one copy, plain stores).
  A tile split across two instructions: the **suffix** stores fp32 partials `p[1]` and does `red_release_add(p[2]+mt)`; the
  **prefix** does `wait_counter(p[2]+mt, epoch+1)` and adds them.
- `EPI_LOGITS` (LM head): `bf16(alpha*v)` into `x_out[t][n_out]`.
- **Q_LL** (`ACC_F32 && p[3]`, in_qkv): tagged 64-bit `{fp32 sum, (epoch+1)<<1 | first-of-two}` in part rows
  `p[3] [2][NT][rs]` (one row per part), relaxed stores.
- `ACC_F32`: `red_add_f32_global` (qkv).
- **ACC_CNT** (`CNT_BITS = 8`, `CNT_SCALE = 2^28`): per output a 64-bit `atom.add` of `round(alpha*v*2^28)<<8 | 1`. All
  16 rows are issued before any result is read. The part whose add brings the count to `p[1][mt]` stores bf16 into `cnt_out`. With
  `p[3]`, it also stores a tagged `{bf16, (epoch+1)<<16}` word (in_z, Z_LL).
- **FIN** (`epilogue_fin` MK:1561 -> `epilogue_fin16` MK:1443 at T > 8; ACC_CNT ops with `fin`: down, o_proj, out_proj):
  a later part (`off != 0`; part index from `fparts`) stores `FIN_W = 6` 16-byte words per row `{3 rows' fp32 (alpha
  applied), tag32 = (epoch&1)<<8 | (fin-1)}` into `fslots` with relaxed stores. The **first part** (`off == 0`) loads the later parts'
  words, last part first, `FIN_PC16 = 1` part in flight at T > 8 (`FIN_PC = 4` at T <= 8), re-polls until every tag matches, and sums in a
  fixed order (deterministic). `FIN_MAXP = 8` (MK:703); the schedule caps parts at 5.
- **Finisher** = first part + `AUX_SHARED_B` + row < n_out; it must be the instruction's last segment. Preamble while the
  MMAs run (1572-1597): cp.async the `SharedBExt` copy per warp; `shared_b_centre` (c_t = 2^(floor(log2 rstd_prev)) * 0.5,
  tile 0 publishes `cs`); prefetch of `baw` rows; `shared_b_reset` of the next parity; cp.async of residual rows < 8 into `xchg`, plus
  the norm weight. Rows 8-15 of the residual come from L2 into registers (`shared_b_res_hi`) during the accumulator wait.
- **shared_b_tail16** (MK:1255): validates/re-polls the residual (`xs_repoll` for rows < 8). `x = bf16(out) + res`.
  It writes `xs` (the next finisher's residual) and `aux` rows (bf16, 0xFFFF -> 0x7FFF). It computes per-tile `ssq` (`rs_sum16`) and
  `v = x * (1+w) * c_t`. FP8: e4m3 (0xFF -> 0x7F). NVFP4: bf16 round, block amax (`rs_max16`), e4m3 scale (0xFF -> 0x7F), e2m1 codes with
  -0 -> +0 so that the 0x8 nibble stays the sentinel. The B words are staged in `xchg`, then 16-byte stores to `e.b + par*b_stride`. Then
  `named_sync(BAR_EPI)`, the aux-row release, and the `ssq` slot (`st.relaxed.v4`). If `xn && baw`, the in_proj_ba partials are computed
  (`shared_b_ba_part16`, mma over bf16(v)).

## 4. Hand-offs

**Kinds**
- **C**: plain counter. Consumer pt 0 `wait_counter` (acquire), then `named_sync(BAR_PRO)`. For a GEMV, the B issuer adds
  `fence.proxy.async.global` and bulk-copies.
- **V**: validated words. The consumer has no counter wait (`!(d.pro == PRO_ACT && d.nw)` at 3645, or `dep = NO_CTR`); it polls
  sentinel-tagged data in parity copies. The producer's counter is `DONE_RELAXED`.
- **T**: tagged words with an epoch token in-word, polled.
- **B**: bulk/PRO_ACT on a plain published operand after a C wait (o_proj, down).

| producer -> consumer | kind | data / mechanism |
|---|---|---|
| OP_EMBED -> OP_PUB -> layer-0 in_qkvz (FP8), in_ba (BF16) | C | PRO_NORM_IN; operand by absolute chunk |
| down / out_proj / o_proj finishers -> next RMSNorm consumer (in_qkv + twin in_z, qkv, gate_up, lm_head) | V | shared B: `shared_b` x2 parity, sentinel FP8 0xFF / NVFP4 0x88 codes + 0xFF scales; `stage_pub` + head |
| finishers -> consumer epilogue | V | `ssq [2][mtiles][NT]`, `cs [2][NT]` (~0u) -> `shared_b_factors` |
| finisher -> next finisher | V | `xs [2][NT][K]` (fp32 or bf16, all-ones sentinel) via `rin`; `xs_repoll` |
| down finishers -> in_qkv prologue (b, a) | V | `xn`/`baw` partials `[2][mtiles][96][NT]` fp32 (~0u); `pro_ba_pub` -> `sm.ba` (`shared_xn & 1`) |
| in_qkv epilogue -> OP_GDNT | T | Q_LL part words (`GT_IN_LL`); in_qkv is `AUX_EPI_RELAXED`. Core idle pt 64 then `wait_counter(in_qkv)` (3520) for the residual-slice ordering |
| in_z epilogue -> OP_GDNT gate | T | `has_ll_out` `{bf16, (epoch+1)<<16}` -> `GdnTDesc::zw` |
| OP_GDNT items of a head <-> each other | T | `ssx` `{fp32, token32}` [HV][3][16] (GT:1164-1236) |
| OP_GDNT -> out_proj | V | `GT_GNORM` FP8 `act` x2 (`act_stride = 48*CHUNK_B`), 0xFF sentinel, other copy reset; out_proj `dep = NO_CTR`, AUX_FASTACT |
| gate_up -> down | C + B | down `dep = gate_up_ctr`; EPI_SILU `act` single copy. Inside gate_up, split-tile prefix/suffix flags `p[2]` (C, per tile) |
| FIN later parts -> first part | T | `fslots`, tag32 |
| qkv -> OP_ATTN -> OP_ATTN_COMBINE -> o_proj | C, C, C + B | qkv ACC_F32 sums; `c_split`; `act_of_ctr` FP8 operand |
| lm_head -> SS_A -> SS_B -> SS_C -> OP_KVC | C | `lm_ctr`, `c_a`, `c_b`, `c_c` (sampler ring outputs) |
| OP_ZERO -> OP_ATTN cache writes | C | `Instr::aux = zero_ctr + 1` |

**Instr::aux bits** (MK:62-98, 709, 722; SC:66-90)

| bit(s) | name | set by (SC) | effect in MK |
|---|---|---|---|
| 0 | AUX_DRY (AT:846) | add_attn | OP_ATTN_COMBINE dry copy that warms the code. On OP_ATTN the whole aux word is zero_ctr+1 |
| 1 | AUX_WARM | mark_warm | the prologue runs `stage_pub`/`pro_ba_pub` dry before the dependency wait to warm the icache (3640) |
| 2 | AUX_NOGATE | mark_gate (`NOGATE = {down}`) | the producer skips the `epi_count` gate (3159) |
| 3 | AUX_TWIN | mark_twin | PRO_COPY_B in_z: its prologue is skipped (3597); in_qkv's prologue arms its xfull/stg_count/count/zero (3684) |
| 4 | AUX_SHARED_B (GEMV epilogue) = AUX_FAPRE (OP_GDNT + fast_act out_proj) | mark_shared_b / mark_fastact | builds_b in `epilogue_fin` (1572). With FAPRE, the core's idle warps copy out_proj's desc to `pdesc_sh` (3524). Same bit: out_proj carries both |
| 5 | AUX_DRAFT_ROWS | mark_shared_b | an aux layer's down finisher; warp 6 lane 1 releases `aux_ctr` |
| 6 | AUX_FASTACT | mark_fastact | out_proj prologue takes the `fast_act` path (3705) |
| 8-15 | park slots | mark_park (`PARK_IN/OUT/NV = 15/15/9`) | `park_max` (MK:402) |
| 16-19 | pace | mark_park | `produce_gemv` pace |
| 20 | AUX_SPLIT | mark_split | **dead at HEAD**: needs PRO_NORM_RESID, which `shared_b_consumer` removes before `finalize`. MK only initializes `pfull/pfree` |
| 21 | AUX_PERM | mark_perm | permuted load order + MMA-side B wait |
| 22 | AUX_EPI_RELAXED | mark_epi_relaxed (in_qkv) | relaxed epilogue count; no producer gate after it |
| 23 | AUX_ZNEXT | mark_znext | GDNT warps 2-7 run out_proj's `zero_next_acc`; out_proj skips it (3612) |
| 24-31 | AUX_DEP_EARLY | mark_dep_early (no-op at HEAD), mark_shared_b (finisher counts) | **not read by MK at HEAD**: shared-B consumers do not wait on the counter at all |

**Layer op sequences** (SP:543 `build`, SP:686 `in_proj`, SP:754 `attention`, SP:798 `gdn`; per-SM order = append order)

GDN layer i >= 1 (prev = layer i-1's down):
```
prev.down [NVFP4, PRO_ACT on gate_up act, C dep, FIN, finishers build in_qkv B (FP8) + b/a partials]
 -V-> in_qkv  [FP8, shared B, is_aligned (split_aligned <=2 parts), Q_LL T-words, AUX_EPI_RELAXED, AUX_PERM, prologue: pro_ba_pub]
      in_z    [FP8, PRO_COPY_B twin (AUX_TWIN), ACC_CNT is_exact, balance=in_qkv, Z_LL words, factors from in_qkv]
 -T-> OP_GDNT [dep in_qkv ctr; GT_IN_LL + GT_BA_SMEM + GT_GNORM + zw; GT_REPLAYED (replay = OP_GDNT_PRE placed
               after layer i-1's gate_up on the same SM, `pre_at`)]
 -V-> out_proj [FP8, PRO_ACT act_stride, dep NO_CTR, FIN; AUX_ZNEXT/FASTACT/FAPRE; finishers build gate_up B (NVFP4)]
 -V-> gate_up [NVFP4 paired, shared B, EPI_SILU, split_last LAST_E] -C-> down (FIN, NOGATE, PERM) -> next layer
```
Attention layer:
```
prev.down -V-> qkv [FP8, shared B, is_aligned, ACC_F32 red.add, lighten=down]
 -C-> OP_ATTN x (4 kv heads x nsm/4 splits; item i on SM i % nsm) -C-> OP_ATTN_COMBINE x 96 (SM nsm-1-i; dry copies first)
 -C-> o_proj [FP8, PRO_ACT on act_of_ctr, FIN] -V-> gate_up -C-> down
```
Layer 0: OP_BOOK, OP_PREV, OP_ZERO, OP_EMBED -> OP_PUB (SMs 1..) -> in_qkvz (FP8) + in_ba (BF16 ACC_CNT) -> OP_GDNT (`GT_IN_ACC`,
`GT_BA_OP`). Tail: the last down -V-> lm_head (NVFP4, EPI_LOGITS, whole M tiles `split(mtiles, nsm)`) -> SS_A/B/C -> OP_KVC.

## 5. Shared memory

Dynamic `SMEM_BYTES = 6*18432 + 71680 + 40960 = 223,232` (MK:146).

| offset | size | region | users |
|---|---|---|---|
| 0 | 110,592 | A ring `sm.stages` (6 x 18,432) | GEMV A + SFA; attention KV stages (16 KB) |
| 110,592 | 71,680 | `B_REGION` `sm.xb` | GEMV: B ring (0..22,527), head buffers (22,528..67,583). Otherwise: attention query slots/extension stages, combine partials, spec sampler `SsArgs`+`SsSmem`, `DraftShared`/`DkArgs` (never while B is in flight) |
| 182,272 | 40,960 | `STG_BYTES` `sm.stg` | GEMV: in_proj_ba rows at `BA_OFF = 20480` (only for the non-partials xn path); `sm.ba` = `GT_BA_OFF = 40832` (b/a sums [2][16]). GDN tree core: H 0..22,527, `GtMisc16` at 22,528 (3,072), V 25,600, VV 33,792, RS 35,200..40,831 (GR:43-49). Attention rope/norm/softmax scratch (`ATT_*_OFF`); sampler dry runs; OP_PUB staging |

Static `__shared__` (named, my sum): `MKArgs a_sh` ~104, `bars[48]` 384 (full 6, empty 6, 6 unbound, dfull 2, dempty 2,
xfull 2, xempty 2, stg_full, stg2_full, pfull 2, pfree 2, bfull 8, bempty 8; MK:2957-2966), `pdesc_sh` 256, `red` 576
(`RED_FLOATS = 144`), `epi_x` 5,712 (`XCHG_FLOATS 1024` + `SHARED_B_SM_BYTES/4 = 324` + 64 factors + 16 tags), `rec_sh` 448 (ST:63),
`att_bar[22]` 176 + `att_cnt` 48 + 8 (AT:100-118), `DraftHandoff` 32, scalars ~36. Total ~7.8 KB, not ptxas-verified.
The sm_100 per-block max is 232,448, which leaves 9,216 B for static.
`epi_x` layout: `xchg [2][64][8]` floats (EPI_SILU) = 4 x `XCHG_WARP` (1 KB/warp, finisher residual rows and B staging), then
`shared_b_sm`: SharedBExt x4 (512), ssq [4][16] (`SHARED_B_SSQ_OFF`), nw [4][32] bf16 (`SHARED_B_NW_OFF`), aux count + epilogue
words (`SHARED_B_DRAFT_ROWS_OFF`), c_t [4][16] (`SHARED_B_CT_OFF`), then factors [4][16], then the tag slots (8 ready + 8 factors, MK:1764-1774).

## 6. Schedule cost model (SC)

- Stream-K: every GEMV gets one range per SM (`n_inst = nsm`). `split` (SC:1512) is even: `[S*i/P, S*(i+1)/P)`.
- `add_gemv` (SC:424) chooses the split by op class:
  - paired (gate_up, EPI_SILU): `split_last(stages, spm, LAST_E, 0)` (SC:480). Assert: <= 2 parts per M tile (prefix + suffix).
  - LM head: whole tiles `split(mtiles, nsm)`.
  - else: `split` or `split_balanced(load)` (`balance=` and/or `lighten=`) -> `is_aligned` with > 2 parts -> `split_aligned`.
    Otherwise `is_exact` + > 2 parts (not ll) -> `split_seg(stages, spm, SEG_PEN | SEG_PEN_FP8, load)`. Then `lighter_on` if `lighten` was
    given without `balance`. fmt = ACC_CNT iff exact and parts > 2.
- `split_seg` (SC:1557): cost = load + stages + `penalty` x (M tiles crossed - 1). Bisection (`BISECT_ROUNDS = 48`) on a greedy fill.
  `SEG_PEN = 2.0` (NVFP4: down), `SEG_PEN_FP8 = 12.0` (out_proj, o_proj, in_z) (SC:224-225).
- `split_last` (SC:1602): cost = load + stages + `max(0, LAST_E - last segment's stages)` for multi-tile ranges, then
  even shares within the bound. `LAST_E = 5.0` (SC:228).
- `split_balanced` (SC:1539): levels `load[i] + range`. With `balance=op`, load = that op's range lengths (in_z balanced on
  in_qkv, so the twins sum evenly). Only allowed for exact ops.
- `lighten=FIN op` -> `fin_load` (SC:1518) = `FIN_PEN` (= 12, SC:1516) x finisher tiles that SM holds (the tiles whose first stage is in its
  range). With `balance` it is added to the load; otherwise `lighter_on` (SC:1525) gives the shortest ranges to the most loaded SMs. Used by in_qkv,
  in_z, qkv (`lighten=pro["src"]` = the previous down).
- Parts-per-M-tile invariants: Q_LL (`has_ll_parts`) requires ACC_F32 with <= 2 parts (SC:529; `split_aligned`). EPI_SILU <= 2 (SC:481).
  FIN `FIN_MAX_TILE_PARTS = 5` (SC:233, asserted in `fin_tables` SC:1101), first part at stage 0. ACC_CNT < `MAX_PARTS = 256`.
  `FIN_TAG_LIMIT = 256` ops.
- Other constants: `PARK_IN/OUT/NV = 15/15/9`, `PACE_ATT = 2`, `PACE_GN = 3`, `DEP_EARLY = 12` (unused at HEAD),
  `NOGATE`, `PERM` (SC:209-229). `finalize` order (SC:991): warm, park, perm, gate, epi_relaxed, dead, split, dep_early, znext,
  twin, fastact, shared_b.
- **`PEAR_SCHED_OVERRIDES`**: **not on mk-tree-int2**. It lives on branch `mk-perf-handoff` commit `adc6b6f` (repo
  ~/Studio/Python/pear; worktree ~/Studio/Python/pear-hx). It adds 5 lines to `Schedule.__init__`: for each `NAME=val` in the
  comma-separated env var, `setattr(self, NAME, type(getattr(Schedule, NAME))(float(val)))`. Example:
  `PEAR_SCHED_OVERRIDES="SEG_PEN=4,FIN_PEN=24"`. It reaches what is read through `self.`: SEG_PEN, SEG_PEN_FP8, LAST_E, FIN_PEN,
  PARK_*, PACE_*, DEP_EARLY. `BISECT_ROUNDS` is read through `Schedule.` in staticmethods, so it is not reached. Set-valued constants (NOGATE, PERM) cannot be overridden.

## 7. Tree specifics (N <= 16)

- **Record** (ST:22-46): `SR_NTOK = 15` (T rows), `SR_TREE = 92` (nodes N, 0 = chain), `SR_TREE_FLAGS = 93`
  (`TREE_GREEDY`), `SR_TREE_PTR = 94` (TreeBuf address). SP: `PEAR_TREE=N` (8..16), `PEAR_TREE_SHAPE` best|chain (SP:54-55);
  `SS_ROWS = max(8, TREE_N)`.
- **TreeBuf** (TR:29, `TREE_BYTES = 2256`): `budget, shape, n, pad`, then `TreeNode node[16]` at 16 (12 B: `token, parent
  (-1 root), depth (<= 7), rank, nchild, first_child, pad, mask`), then `ChildRow child[16]` at 208 (128 B: `cand[16], q[16]`).
  `mask` = ancestor-or-self bits; nodes are BFS/topological (`parent < t`). The launch's draft phase writes it (`tree_build` TB:58, called
  from draft dk_select.cuh:420; mask built at TB:120). The next launch reads it (OP_BOOK tokens ST:138, attention, GDN, sampler).
- **Attention**: row t = node t, RoPE position `P + depth[t]`, k/v at cache row `P + t`. Key visibility = keys `< P` plus
  `attn_anc` bits (`attn_tree`/`attn_depth`/`attn_anc` AT:155-159; mask applied at AT:496, 559). `ATT_NT = 16`, `ATT_ROWS = 96 <= 128`.
- **GDN tree core**: `gdn_t_core_any` (GT:1317) dispatches `SR_TREE != 0 || T > 8` -> `gdn_t_core_tree<16|8|0, REP>` (GT:1309)
  = `gdn_t_core<..., TREE=1>`. Item = (value head, row third: 42/42/44 rows), 144 items, one OP_GDNT per SM (items >= 144 idle).
  Threads: warps 0-5 state rows/row MMAs (`GT_ROW_WARPS`), warps 6-7 coefficients (`GT_COEF_PT0 = 192`, BAR_GDNT); q channels pt < 128,
  k channels pt >= 128.
  Phases: before the dependency (state copy, record, gates, GT:409); tree ancestors + conv taps `ms->anc`/`cidx` (GT:584-590);
  replay (GT:663, `gtt_replay_rows` GR:223); inputs (GT:727, Q_LL poll); conv (GT:838); outputs (GT:978): `gtt_rows_mma`
  (GR:153), `gtt_coeffs` ancestor-masked M/N (GR:76), `gtt_solve` forward substitution over ancestors (GR:185). Then GT_GNORM:
  `ssx` exchange among the head's 3 items (GT:1164-1236), `act` e4m3 + next-copy 0xFF reset (GT:1267). The release comes after the output phase;
  `gdn_t_finish` (GT:1372) writes the record header + b/a and the boundary/direct state.
  `GtMisc16` (GR:21) holds MN shared, `anc[16]`, `cidx[16][4]`. A chain (`anc = 2^(t+1)-1`) is bit-exact with the T <= 8 core.
- **Replay / commit**: the record stores conv inputs by node index (`GT_REC_T = 16`, `GT_SEQ = 19`, GT:16-17). The next step replays
  the accepted path (`GS_PATH_PTR`, `rnode`: entry 3+path[j], b/a row path[j]). In split mode the replay is OP_GDNT_PRE
  (`gdn_t_replay_any` GT:1355; a tree step's T > 8 uses the T = 8 replay instance).
- **KV compaction** OP_KVC (`attn_kv_compact` AT:955; SC `add_kv_compact` SC:767): per attention layer x kv head, 1 item,
  SMs from the last one down, dep = sampler `c_c`, no counter. Moves cache row `P + path[j]` -> `P + j` for `1 <= j < num_sampled`,
  loading every source before any store. K is moved as-is (already rotated at `P + depth = P + j`). Returns at once in chain mode.
- **Tree sampler** (`ss_phase` MK:2902 -> TS): a tree step skips dry runs. T > 0: `tree_phase_a` (rows' nucleus + `p` at node candidates
  -> `pc`), `tree_phase_b` (`tree_walk` by warp 0: RRS without replacement over children in draw order; then a bonus slice),
  `tree_phase_c` (bonus). T = 0: `tree_phase_ga` (argmax per row -> `gmax`), `tree_phase_gw` (walk). Outputs: `sampled`,
  `num_sampled = na+1`, `num_rejected = 8-na-1`, `path[0..na]` (TS:5-6). SC `add_spec_sample` (SC:782): `a_items = nsm *
  ceil(nt * ceil(V / SS_CHUNK_ELEMS) / nsm)`, `SS_CHUNK_ELEMS = 32768` at B_NT = 16.

## Known performance facts at N=16

Details, sources and protocol are in `tree/perf/LEDGER.md` ("Established facts"). The step time in us is from mk_bench synthetic.
- **Step times:** M0 (N=8) T=8 3640-3664. HEAD T=16 tree 5412-5456 (4 dead paddings), ~5517-5539 averaged over internal layouts.
  The target is <= 4400. Attribution, M0 -> T=16: +1903 = B-ready +524, MMA +1003, EPI +377. By op: in_qkv +439, gate_up +347,
  down +290, out_proj +251, GDN_CORE +212, in_z +143.
- **Layout lottery:** neutral edits move T=16 by +-30..190 us.
  - Role-boundary padding (E/P/W x 64/192) moves HEAD by +59..+120 over as-is. Dead padding at mk_main's start does not sample this.
  - Hot code is ~260 KB (PRO 163, EPI 75, WG1 16) of 471 KB executed. no_inst is 14.7% of samples (25% on mma_gemv2).
  - mk_main is 114-116K SASS instructions (M0: 76.5K).
  - ~100 extra instructions in `stage_pub` cost +200 us. Time only with the 7-layout protocol.
- **Catch-up:** ns per stage after B-ready, M0 -> N16:
  - in_qkv 170 -> 331, gate_up 224 -> 405, down 233 -> 305. HBM delivers one stage in ~300-370 ns.
  - Resident stages are 1.8x slower too, so a bigger window or parks cannot fix it.
  - mma_gemv2 dynamic instructions per stage: FP8 69 -> 111 (+24.5 try_wait spins, +17 B-ring bookkeeping); NVFP4 102 -> 160.
- **What is not the limiter:**
  - Issue contention: not_selected is 1.7% in both builds.
  - Tensor pipe: doubling the ring MMAs costs only +78.
  - The stream stall during the B wait: 392 -> 2091 us/step on critical SMs, but not on the critical path.
  - The PACE limit: removing it costs +18..21.
- **What is the limiter:**
  - Data movement: doubling the B copies costs +131; parks capped at 0 cost +177.
  - L2 polling: `SHARED_B_REPOLL_NS` 64 -> 1024 gave -90. `SHARED_B_LOADS` (MK:2136) 12 -> 8 gave -71 (pending).
  - Anything that adds L2 requests loses: sentinel polling +375, M4's early polls +354, L2 prefetch +393.
- **Stragglers:**
  - Q_LL's <= 2 parts per M tile force in_qkv to >= 27 stages on 36 SMs (window 21), which run 7-9 us late.
  - in_z's `split_seg` falls back to an even split, so those SMs end 6-8 us late.
  - The finisher SMs (down FIN + tail16, 17-19 us instructions) are late on in_qkv -> in_z -> GDN core every layer.
  - GDN_CORE's last item ends ~10 us after in_z.
- **Finisher:** at T=16, FIN 2.2-3.0 us + tail16 ~7 us on the epilogue.
  - Moving it to the prologue warps (M2) shrinks it to 1.07 + 3.20, but is net +94..+410 so far: the `fin_full` lag is 2.7 us, and the tail runs before the SM's own validation.
  - Epilogue roles mostly wait (dfull, B-ready tag).
- **Resident B (M0 design) is slower at N=16:** +140 (B-issuer filled) / +505 (prologue filled). One op's B per SM exceeds a 35 KB slot.
- **Registers:** at HEAD (64/144/152) WG1 has 0 spills, EPI 2/1, PRO 48/36 LDL/STL.
  - Spill counts do not predict time. kv and r3 looked +80..+116 at 4 paddings but are -33 / -21 over internal layouts.
