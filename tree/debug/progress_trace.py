"""Debug-only: make the Blackwell NVFP4 megakernel report where it waits, readable while it hangs.

Patches a checkout in place (run from the repo root; `git checkout -- pear/` undoes it):
  - mk:: and dk:: wait_counter / wait_counter_relaxed / mbar_wait record, once a wait has spun 2^20 polls, a slot
    [kind, address, target or parity, value] per (block, warp) into a buffer the launch passes as MKArgs::trace
    (unused upstream); a finished wait clears its slot.
  - step.py passes a pinned host buffer as trace (UVA: the device writes host memory) and writes
    /tmp/pear_mk_dbg_<pid>.json with the buffer's address and the counters' base addresses.
  - both schedules dump their instruction lists and counter counts next to it (pickles), for tree/debug/read_trace.py.

  python tree/debug/progress_trace.py            # then start the server and read with read_trace.py <pid>
"""

import pathlib

ROOT = pathlib.Path("pear/models/qwen3_5/deploy/blackwell/nvfp4")
KINDS = "1 mk wait_counter, 2 mk wait_counter_relaxed, 3 mk mbar_wait, 4 dk wait_counter, 6 dk mbar_wait"


def sub(path, old, new, count=1):
    p = ROOT / path
    s = p.read_text()
    assert s.count(old) == count, (path, old[:60], s.count(old))
    p.write_text(s.replace(old, new))


DBG_REC = """__device__ uint64_t* g_dbg = nullptr;  // PEAR_DBG (tree/debug/progress_trace.py)
__device__ __forceinline__ void dbg_ii(uint32_t tag, uint32_t ii) {  // a role's current instruction (region 2)
  uint64_t* g = *(uint64_t* volatile*)&g_dbg;
  if (g) *(volatile uint64_t*)(g + (uint64_t)gridDim.x * 64 + blockIdx.x * 16 + (threadIdx.x >> 5)) = ((uint64_t)tag << 32) | ii;
}
__device__ __forceinline__ void dbg_rec(uint32_t kind, uint64_t addr, uint32_t target, uint32_t value) {
  uint64_t* g = *(uint64_t* volatile*)&g_dbg;
  if (!g) return;
  volatile uint64_t* s = g + ((uint64_t)blockIdx.x * 16 + (threadIdx.x >> 5)) * 4;
  s[1] = addr, s[2] = target, s[3] = value, s[0] = ((uint64_t)kind << 32) | (threadIdx.x & 31);
  __threadfence_system();
}
"""


def wait_counter(kind, relaxed=False):
    tail = "" if relaxed else "\n  (void)ld_acquire(p);"
    return f"""  uint32_t n = 0, v;
  bool rec = false;
  while (ctr_before(v = ld_relaxed(p), target)) {{
    if (++n == (1u << 20)) n = 0, rec = true, dbg_rec({kind}, (uint64_t)p, target, v);
  }}
  if (rec) dbg_rec(0, 0, 0, 0);{tail}
}}"""


def mbar_wait(kind):
    return f"""__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {{
  uint32_t n = 0;
  bool rec = false;
  while (!mbar_test(bar, parity)) {{
    if (++n == (1u << 20)) n = 0, rec = true, dbg_rec({kind}, smem_u32(bar), parity, 0);
  }}
  if (rec) dbg_rec(0, 0, 0, 0);
}}"""


MBAR_ASM = """__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}"""
WC_BODY = """  while (ctr_before(ld_relaxed(p), target)) {
  }
  (void)ld_acquire(p);
}"""
WCR_BODY = """__device__ __forceinline__ void wait_counter_relaxed(const uint32_t* p, uint32_t target) {
  while (ctr_before(ld_relaxed(p), target)) {
  }
}"""


def patch_header(path, k_counter, k_mbar, relaxed_kind=None):
    p = ROOT / path
    s = p.read_text()
    # the recorder after namespace's opening, mbar_wait moved below mbar_test (it polls with it)
    s = s.replace("namespace mk {\n", "namespace mk {\n" + DBG_REC, 1) if "namespace mk {" in s else s
    s = s.replace("namespace dk {\n", "namespace dk {\n" + DBG_REC, 1) if "namespace dk {" in s else s
    assert s.count(MBAR_ASM) == 1, path
    s = s.replace(MBAR_ASM, "")
    anchor = "// non-blocking: has the phase with this parity completed?"
    i = s.index(anchor)
    j = s.index("\n}\n", i) + 3
    s = s[:j] + mbar_wait(k_mbar) + "\n" + s[j:]
    assert s.count(WC_BODY) == 1, path
    s = s.replace(WC_BODY, wait_counter(k_counter))
    if relaxed_kind is not None:
        assert s.count(WCR_BODY) == 1, path
        s = s.replace(WCR_BODY, "__device__ __forceinline__ void wait_counter_relaxed(const uint32_t* p, uint32_t target) {\n"
                      + wait_counter(relaxed_kind, relaxed=True))
    p.write_text(s)


def main():
    patch_header("csrc/common.cuh", 1, 3, relaxed_kind=2)
    patch_header("draft/csrc/dk_common.cuh", 4, 6)
    sub("csrc/megakernel.cu", "  const MKArgs& a = a_sh;\n",
        "  const MKArgs& a = a_sh;\n  if (threadIdx.x == 0 && a_param.trace) g_dbg = a_param.trace, dk::g_dbg = a_param.trace;\n")
    p = ROOT / "csrc/megakernel.cu"
    t = p.read_text()
    for loop, tag in (("for (uint32_t ii = i0; ii < i1; ii++) {", 1),
                      ("for (uint32_t ii = i0; ii < *reinterpret_cast<const volatile uint32_t*>(&irange_sh[1]); ii++) {", 1),
                      ("for (uint32_t ii = d1; ii < d_end; ii++) {", 2)):
        assert loop in t, loop
        t = t.replace(loop, loop + f" dbg_ii({tag}, ii);")
    p.write_text(t)
    sub("step.py", "            0,  # (no trace buffers: the op's trace and strace)\n",
        "            self.dbg_buffer(),  # PEAR_DBG: progress records (tree/debug/progress_trace.py)\n")
    sub("step.py", "    def draft_launch(self,", '''    def dbg_buffer(self) -> int:
        import json, os
        if not hasattr(self, "_dbg"):
            self._dbg = torch.zeros(self.num_sms * 16 * 5, dtype=torch.int64, pin_memory=True)
            info = {"pid": os.getpid(), "buf": self._dbg.data_ptr(), "nsm": self.num_sms,
                    "mk_counters": self.tensors["counters"].data_ptr()}
            json.dump(info, open(f"/tmp/pear_mk_dbg_{os.getpid()}.json", "w"))
        return self._dbg.data_ptr()

    def draft_launch(self,''')
    # the schedules' dumps (pid-tagged), the draft's counters' base address
    sub("schedule.py", "        # the draft's lists join after the marks, which read this kernel's instruction layout\n",
        '''        import os, pickle
        pickle.dump({"sm_instrs": self.sm_instrs, "draft_instrs": self.draft_instrs, "ctr_count": self.ctr_count,
                     "draft_wait_ctrs": getattr(self, "draft_wait_ctrs", None)},
                    open(f"/tmp/pear_mk_sched_{os.getpid()}_{len(self.sm_instrs[0])}.pkl", "wb"))
        # the draft's lists join after the marks, which read this kernel's instruction layout
''')
    sub("draft/proposal.py", "        self.tensors = self.schedule.finalize()\n", '''        self.tensors = self.schedule.finalize()
        import json, os, pickle
        pickle.dump({"sm_instrs": self.schedule.sm_instrs, "ctr_count": self.schedule.ctr_count,
                     "counters": self.tensors["counters"].data_ptr()}, open(f"/tmp/pear_dk_sched_{os.getpid()}.pkl", "wb"))
''')
    print("patched;", KINDS)


if __name__ == "__main__":
    main()
