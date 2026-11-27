# Draft-tree verify at N <= 16: the per-step data contract

The shared interface for the M2-tree work (DESIGN_widen.md "Revised order", step 3). Branches build against it:
A `mk-widen` (N=16 chain), B `mk-gdn-tree` (GDN), C `mk-tree-sampler` (draft tree build + sampler),
D `mk-tree-attn` (attention + KV compaction), INT `mk-tree-int` (runner, OP_BOOK, record words, draft context, merge).
Paths as in DESIGN_widen.md (MK, AT, GT, SS, SC; ST = `common/csrc/step.cuh`, DL = `nvfp4/draft/csrc/dk_layout.cuh`,
DS = `nvfp4/draft/csrc/dk_select.cuh`, PY = `nvfp4/step.py`, RN = `nvfp4/runner.py`). Change requests to this file go
through INT.

## 0. The one idea: vLLM sees a chain frame of 8 rows, the kernel verifies N nodes

- vLLM's scheduler, InputBatch, post_update, BOOK/PREV and the host ring keep today's chain step of **F = 8 rows**
  (1 token + 7 drafts, `num_speculative_tokens = 7`). Nothing vLLM-side learns about the tree.
- The launch runs **T = N rows** (SR_NTOK = N, N <= B_NT = 16): one row per tree node, row index = node index.
- The outputs are chain-shaped in the frame: `sampled[0..ns)` = accepted drafts then the bonus,
  `num_sampled = ns` (1..8), `num_rejected = F - ns`. So `nc += F - rej = ns` everywhere (BOOK, V2 post_update, the
  draft's `n_valid = n_ctx - rej` with `n_ctx = F`) without change. PREV_T stays the frame (8).
- Everything the step leaves behind (target KV, GDN record + committed count, draft KV, ring slot) is **in committed
  order** (position `nc + j` for path entry j) once the launch ends, so the next step (chain or tree) and a vLLM step
  see a chain-equivalent state.

## 1. Mode words in the step record (ST StepRecWord; INT owns ST/PY)

| word | name | meaning |
|---|---|---|
| 92 | `SR_TREE` | N, the tree's nodes = this step's rows (== SR_NTOK); **0: chain mode, today's code paths exactly** |
| 93 | `SR_TREE_FLAGS` | bit 0 `TREE_GREEDY`: temperature 0 (greedy verify); other bits 0 |
| 94-95 | `SR_TREE_PTR` | uint64: the TreeBuf (section 2) |

(Taken from the tail of SR_ATT_BT: `MAX_ATT_GROUPS` becomes 5; the model has 1 attention group.)
**Definitions are committed (INT, on mk-tree-int): `common/csrc/tree.cuh` (TreeNode, ChildRow, TreeBuf, TREE_MAX,
TREE_FRAME, TREE_BYTES, TREE_SHAPE_*) and the words above + `TREE_GREEDY` in `common/csrc/step.cuh` (which includes
tree.cuh). Merge that commit; do not define them again.** Read with `rec_i32(rec, SR_TREE)` / `rec_u64(SR_TREE_PTR)` (header words: launch parameter, in `rec_sh`).
Every tree code path is guarded by `SR_TREE != 0`; with 0 the kernel must be bit-identical to today.

## 2. TreeBuf: the tree of the step (device, global, one copy; C writes, everyone reads)

Allocated once by INT in `DecodeStep` (PY `self.tree`, uint8 [TREE_BYTES], 16-byte aligned), address in SR_TREE_PTR and
in the draft's StepArgs (`tree`, section 6). Written by the draft phase of launch k (DS select_op), read by launch k+1
(BOOK, attention, GDN, sampler). One copy is race-free: every reader in launch k+1 runs before its sampler counter, and
the draft phase of launch k+1 waits for that counter before it overwrites the buffer.

```c++
constexpr int TREE_MAX = 16;          // nodes at most (B_NT)
constexpr int TREE_FRAME = 8;         // vLLM's rows (F) = max depth + 1 = QB
struct TreeNode {                     // 12 bytes, offsets: token 0, parent 4, depth 5, rank 6, nchild 7, first_child 8,
  int32_t token;                      //   (pad 9), mask 10
  int8_t  parent;                     // node index of the parent; -1 for the root
  uint8_t depth;                      // 0 for the root, <= 7 (NSTEP)
  uint8_t rank;                       // this node's draw rank among its siblings (its index in the parent's ChildRow)
  uint8_t nchild;                     // children in the tree (0: leaf)
  uint8_t first_child;                // node index of the rank-0 child (siblings consecutive, by rank)
  uint16_t mask;                      // ancestor-or-self bits: bit j set iff node j is on the root..self path
};
struct ChildRow {                     // 128 bytes: the node's 16 selector candidates for its children, in draw order
  int32_t cand[16];                   //   (Gumbel order at T > 0, score order at T = 0); children are cand[0..nchild)
  float q[16];                        //   the draft's q over them: softmax(scores[depth][cidx][.] / temp) (T > 0)
};
struct TreeBuf {                      // TREE_BYTES = 16 + 16 * 12 + 16 * 128 = 2256
  int32_t budget;                     // host-written at init: N (PEAR_TREE)
  int32_t shape;                      // host-written at init: 0 best-first (default), 1 chain (PEAR_TREE_SHAPE=chain)
  int32_t n;                          // draft-written: nodes built (== budget)
  int32_t pad;
  TreeNode node[TREE_MAX];            // at 16
  ChildRow child[TREE_MAX];           // at 208
};
```

Invariants (C guarantees, others may assume): BFS order (depth nondecreasing), `parent[i] < i`, siblings consecutive
by rank, node 0 = root = the anchor (the step's last sampled token, position `nc`), `node[i].token ==
child[parent[i]].cand[rank[i]]`, `n == budget`, depth <= 7 (so an accepted path has <= 8 nodes incl. the root and
fits the frame), `mask[i] = mask[parent[i]] | 1 << i`. The rank-0 path from the root is the chain the draft would have
drawn (C also writes `draft_tokens` = that path's 7 tokens and the chain's draft logits, as today, for chain steps).

**Chain-shaped tree** (PEAR_TREE_SHAPE=chain, budget 8): `parent[i] = i - 1`, `depth[i] = i`,
`nchild = 1` (0 for node 7), `first_child = i + 1`, `rank = 0`, `mask[i] = (2 << i) - 1`, `child[i].cand[0] =
node[i+1].token`. Every tree path must then reproduce the chain step (T = 0: bit-exact tokens; the first integration
test).

Positions: node i's RoPE / M-RoPE position = `rec_pos(rec) + depth[i]` (all three M-RoPE sections + depth). Its KV
row before compaction: position-slot `nc + i` (`nc = rec_pos(rec)`), i.e. the cache row of token index `nc + i`.

## 3. Per-op contract inside the launch (tree mode)

| op | owner | reads | writes |
|---|---|---|---|
| OP_BOOK (ST book_inputs) | INT | TreeBuf.node[i].token, ring (root) | `input_ids[0]` = root (as today), `input_ids[i]` = node[i].token for 1 <= i < N; `positions[0..F)` = `nc + i` (**the chain frame**, as today: the draft's context positions read them), `seq_lens[0] = nc + N`, `is_padding[0..N)` = false |
| embed | (unchanged) | `rec_token(t)`, t < N | rows 0..N-1 |
| GEMVs / LM head | A | - | N rows (B_NT = 16); logits[N][V], aux rows [N] |
| attention | D | TreeBuf mask/depth, rec_pos | RoPE at `nc + depth[i]`; KV of node i at slot `nc + i`; node i attends prefix `[0, nc)` + tree rows j with `mask[i] >> j & 1` |
| GDN core (OP_GDNT) | B | TreeBuf parent/depth/mask; GS_PATH_PTR, GS_C_PTR (replay) | node i's output = delta rule along root..i from the block's start state (ancestor-masked solve); conv of node i over its 3 nearest ancestors' inputs (ancestor at depth < 0 -> the window entry `3 + depth`, i.e. window[2] = position nc-1); record: inputs and b/a **by node index** (GT_SEQ = 3 + 16, GT_MAXT = 16) |
| spec sampler | C | logits[N], TreeBuf, SR_TREE_FLAGS, top_p | ring slot (section 4) |
| OP_KVC (new) | D | ring slot path/ns, rec_pos, attention block tables | KV compaction (section 5); waits for the sampler's counter |
| draft phase | C (select_op), INT (context) | ring slot sampled/ns/rej/path, aux rows | TreeBuf for the next step, draft_tokens/draft_logits (rank-0 chain), draft KV |

## 4. Sampler outputs: the ring slot (PY `spec_ring`, SC SS_RING; C writes, INT allocates)

`ss_ring` gains `path`: int32 [RING][TREE_MAX] (SS_RING order: sampled, num_sampled, num_rejected, path; SS_HOST
unchanged: the host never sees the path).

- `path[0] = 0` (root), `path[j]` = the accepted node at depth j, `j < ns`; `path[j] > path[j-1]`.
- `sampled[j] = node[path[j+1]].token` for `j < ns - 1`, `sampled[ns-1]` = bonus; `num_sampled = ns` (1..8),
  `num_rejected = F - ns` (**frame-relative**, F = 8, not N - ns).
- T = 0 (TREE_GREEDY): at node n, `a = argmax p_n` (lowest index of equal maxima, as vLLM's argmax); if a child of n
  has token a move to it, else bonus = a and stop; a leaf stops with bonus = argmax.
- T > 0: per-node RRS over the drawn children in rank order with `child[n].q` (residual updates on the 16 entries),
  target over the top-p nucleus as today.
- Write order: path, sampled, counts, then the sampler's last counter (the draft and OP_KVC wait on it).
- A chain launch (SR_TREE = 0) need not write `path` (consumers then get GS_PATH_PTR / StepArgs.path = 0).

## 5. Commit: what the next step sees

**Target KV (D, OP_KVC, same launch, after the sampler).** For every attention layer, KV head and `1 <= j < ns` with
`path[j] != j`: row `nc + path[j]` -> row `nc + j`. A copy may read a row another copy writes (path = [0, 2, 3]: row 2 is
the source of j = 1 and the destination of j = 2): load all source rows of a (layer, head, column chunk) item first,
then store (or copy in increasing j, one thread per column). K was rotated at `nc + depth = nc + j`: no re-rotation.
Rows `nc + ns ..` hold stale nodes; they are past the next step's `nc` and get overwritten by it.
SR_TREE = 0: the op returns at once.

**GDN (B, next launch's replay).** New GdnStepWord `GS_PATH_PTR = 12` ([12, 13] uint64): the previous block's path
(int32, the previous ring slot's `path`), **0: identity** (the previous step was a chain step). Replay token j (j < c,
c from GS_C_PTR = previous `num_sampled`, as today) uses record entry `3 + path[j]` (input) and b/a row `path[j]`. The
conv window after the replay = the inputs of `path[c-3..c-1]` (window entries when c < 3), which the replay's shift
gives. Mamba block-boundary writes (ssm / conv slot at `cy.bnd`) are along the committed path at positions `P + j`:
unchanged once the replay gathers by path. INT sets GS_PATH_PTR (runner tracks whether the previous launch was tree).

**Draft context (INT, DS/DL/dk_operand).** StepArgs gains `const int32_t* path; uint8_t* tree;` (after `bonus_row,
pad`; STEP_WORDS += 2). Context row t (t < n_valid) reads aux row `path ? path[t] : t`; positions stay
`positions[t]` (the chain frame: `nc + t`). Hosted launches pass the ring slot's `path` when the step is a tree step,
else 0; the draft's own launch passes 0.

**Draft tree (C).** select_op builds the next TreeBuf from the anchor (bonus) and the selector lattice: node at depth d
holds candidate `cidx` of step `d - 1`; its children come from step d's 16 candidates scored by
`scores[d][cidx][.]` (the root uses predecessor row 0 of step 0). Budget and shape from TreeBuf.budget / .shape.

**PREV / BOOK / host.** Unchanged in meaning: PREV_T = F = 8, `nc += F - rej`, last sampled = `sampled[ns-1]`.
`num_accepted_tokens_gpu` (sync before a vLLM step) = `ns` as today.

## 6. Runner / schedule (INT)

- `PEAR_TREE=N` (unset/0: off = today exactly; 8..16), `PEAR_TREE_SHAPE=chain|best`. Off: SR_TREE = 0, no TreeBuf
  reads, OP_KVC returns, no path words.
- A launch is a **tree step** iff tree mode is on, the in-launch spec sampler applies (temperature 1 + top-p, or
  temperature 0 in tree mode), OP_BOOK writes the inputs, the proposal is hosted in the launch, and the last proposal
  was the kernel's (so TreeBuf matches the anchor). Otherwise a chain step (SR_TREE = 0, T = F, drafts from
  `draft_tokens`): e.g. the first step after prefill (vLLM's propose).
- Tree step: `n_tok = SR_TREE = N`, vLLM frame T = F for InputBatch / outputs / PREV.
- Mamba block ends: a tree step writes no block-boundary state, so the runner runs a chain step when a block's last
  token may be committed this step (a block end in `[pos - 7, pos + 8)`, pos the host's upper bound of P).
- KV slots: vLLM allocates `nc + F + lookahead` with DFlash's lookahead `num_speculative_tokens + 1 = F`, i.e.
  `nc + 16` slots: N <= 16 fits without a scheduler patch.
- Schedule: each owner adds its ops in its own function in SC (`add_kv_compact` D, sampler changes C, GDN B); INT wires
  them in PY `DecodeStep.build`. OP_KVC goes after `add_spec_sample` with dep = the sampler's counter.
- A vLLM (non-launch) step of the request right after a tree step: KV, ring and committed counts are chain-equivalent;
  GDN resumes from vLLM's slots as after a chain launch.

## 7. Chain mode = special case

`parent[i] = i - 1` everywhere reduces each op to today's: mask = causal, depth = row, path = identity
(`path[j] = j`, KVC moves nothing, replay gathers entry 3 + j), RRS over one drawn child = vLLM's rule. SR_TREE = 0
skips all of it; the chain-shaped tree (SR_TREE = 8, shape chain) runs the tree code and must match it.
