// The draft tree of a verify step (tree/TREE_IFACE.md section 2): written by the draft phase of one launch (select_op),
// read by the next launch's OP_BOOK, attention, Gated DeltaNet core and spec sampler. Row t of a tree step is node t.
#pragma once
#include <cstddef>
#include <cstdint>

constexpr int TREE_MAX = 16;   // nodes at most (the GEMVs' B_NT)
#ifdef MK_DRAFT_B16
constexpr int TREE_FRAME = 16;  // vLLM's rows of a step (the token and 15 drafts) = the tree's depth at most + 1
#else
constexpr int TREE_FRAME = 8;   // vLLM's rows of a step (the token and 7 drafts) = the tree's depth at most + 1
#endif
constexpr int TREE_SHAPE_BEST = 0, TREE_SHAPE_CHAIN = 1;  // TreeBuf::shape

struct TreeNode {       // 12 bytes
  int32_t token;
  int8_t parent;        // -1: the root (node 0, the step's last sampled token)
  uint8_t depth;        // 0: the root; <= TREE_FRAME - 1
  uint8_t rank;         // its draw rank among its siblings: its entry of the parent's ChildRow
  uint8_t nchild;       // its children in the tree (0: a leaf)
  uint8_t first_child;  // its rank-0 child (siblings consecutive by rank)
  uint8_t pad;
  uint16_t mask;        // ancestor-or-self bits
};
static_assert(sizeof(TreeNode) == 12, "TreeNode layout");

struct ChildRow {       // 128 bytes: a node's 16 selector candidates in draw order (its children: the first nchild)
  int32_t cand[16];
  float q[16];          // the draft's distribution over them (temperature > 0)
};
static_assert(sizeof(ChildRow) == 128, "ChildRow layout");

struct TreeBuf {        // TREE_BYTES
  int32_t budget;       // the host's (at init): nodes per tree
  int32_t shape;        // the host's (at init): TREE_SHAPE_*
  int32_t n;            // the draft's: nodes built
  int32_t pad;
  TreeNode node[TREE_MAX];
  ChildRow child[TREE_MAX];
};
constexpr int TREE_BYTES = 2256;
static_assert(sizeof(TreeBuf) == TREE_BYTES && offsetof(TreeBuf, node) == 16 && offsetof(TreeBuf, child) == 208,
              "TreeBuf layout (step.py TREE_*)");
