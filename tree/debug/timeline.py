"""Debug-only: a per-instruction timeline of the Blackwell NVFP4 megakernel (what each role spends on each op).

Patches a checkout in place (run from the repo root; `git checkout -- pear/` undoes it; independent of
progress_trace.py, whose polling waits would distort the timing):
  - every role warp's lane 0 stamps %globaltimer at the start of each instruction it runs, at [ii][warp] of a device
    buffer passed as MKArgs::strace (unused upstream), and once more before the kernel's final barrier, past them;
  - step.py allocates the buffer and, every PEAR_TL_EVERY launches (default 100), saves it with the launch's T to
    /tmp/pear_tl_<pid>_<launch>.pt; the schedule (lists, descriptors) to /tmp/pear_tl_sched_<pid>.pkl.

  python tree/debug/timeline.py   # then run the server, send requests, and analyse with timeline_report.py
"""

import pathlib

ROOT = pathlib.Path("pear/models/qwen3_5/deploy/blackwell/nvfp4")
LOOPS = (
    "for (uint32_t ii = i0; ii < i1; ii++) {",
    "for (uint32_t ii = i0; ii < *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1]); ii++) {",
    "for (uint32_t ii = d1; ii < d_end; ii++) {",
)
STAMP = """__device__ uint64_t* g_tl = nullptr;  // PEAR_TL (tree/debug/timeline.py): [instructions][16 warps], then [nsm][16]
__device__ uint32_t g_tl_n = 0;        // the instructions (the end stamps' offset)
__device__ __forceinline__ uint64_t tl_now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void tl_stamp(uint32_t ii) {
  uint64_t* g = g_tl;
  if (g && (threadIdx.x & 31) == 0) g[(uint64_t)ii * 16 + (threadIdx.x >> 5)] = tl_now();
}
__device__ __forceinline__ void tl_end() {
  uint64_t* g = g_tl;
  if (g && (threadIdx.x & 31) == 0) g[((uint64_t)g_tl_n + blockIdx.x) * 16 + (threadIdx.x >> 5)] = tl_now();
}
"""


def sub(path, old, new, count=1):
    p = ROOT / path
    s = p.read_text()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    p.write_text(s.replace(old, new))


def main():
    sub("csrc/common.cuh", "namespace mk {\n", "namespace mk {\n" + STAMP)
    p = ROOT / "csrc/megakernel.cu"
    t = p.read_text()
    for loop in LOOPS:
        assert loop in t, loop
        t = t.replace(loop, loop + " tl_stamp(ii);")
    p.write_text(t)
    sub("csrc/megakernel.cu", "  const MKArgs& a = a_sh;\n",
        "  const MKArgs& a = a_sh;\n"
        "  if (threadIdx.x == 0) g_tl = a_param.strace, g_tl_n = a_param.sm_off[gridDim.x];\n")
    sub("csrc/megakernel.cu", "  tc_fence_before();\n  __syncthreads();\n  if (threadIdx.x == 0 && a.draft && a.draft->tstamp) {",
        "  tl_end();\n  tc_fence_before();\n  __syncthreads();\n  if (threadIdx.x == 0 && a.draft && a.draft->tstamp) {")
    sub("step.py", "            0,\n            header,\n", "            self.tl_buffer(n_tok),  # PEAR_TL: the timeline (tree/debug/timeline.py)\n            header,\n")
    sub("step.py", "    def draft_launch(self,", '''    def tl_buffer(self, n_tok: int) -> int:
        import os, pickle
        if not hasattr(self, "_tl"):
            n = self.tensors["sm_off"][-1].item()
            self._tl = torch.zeros((n + self.num_sms) * 16, dtype=torch.int64, device=self.tensors["instrs"].device)
            self._tl_k, self._tl_every = 0, int(os.environ.get("PEAR_TL_EVERY", "100"))
            pickle.dump({"sm_instrs": self.schedule.tl_lists, "descs": self.schedule.tl_descs, "sm_off": self.tensors["sm_off"].tolist(),
                         "sm_draft": self.tensors["sm_draft"].tolist(), "nsm": self.num_sms},
                        open(f"/tmp/pear_tl_sched_{os.getpid()}.pkl", "wb"))
        self._tl_k += 1
        if self._tl_k > 1 and (self._tl_k % self._tl_every == 0 or self._tl_prev_T != 8):  # the previous launch's
            # stamps (this one has not run yet); every launch of another T (T = 1 after a prefill)
            torch.save({"tl": self._tl.cpu(), "T": self._tl_prev_T, "launch": self._tl_k - 1},
                       f"/tmp/pear_tl_{os.getpid()}_{self._tl_k - 1}.pt")
        self._tl_prev_T = n_tok
        return self._tl.data_ptr()

    def draft_launch(self,''')
    # the schedule's own lists and descriptors (the instruction layout the stamps index), kept for the dump
    sub("schedule.py", "        # the draft's lists join after the marks, which read this kernel's instruction layout\n",
        "        self.tl_lists, self.tl_descs = [list(l) for l in self.sm_instrs], list(self.descs)\n"
        "        # the draft's lists join after the marks, which read this kernel's instruction layout\n")
    print("patched: timeline")


if __name__ == "__main__":
    main()
