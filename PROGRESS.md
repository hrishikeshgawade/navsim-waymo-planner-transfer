# PROGRESS

## 2026-11-30 (Day 0)
- **Session environment check:** this cloud container has **no GPU**, 4 CPU, 15 GB RAM, ~61 GB free disk.
  Its network policy blocks `huggingface.co` and `arxiv.org`. GitHub over git works. => It can be used for
  code development only. Downloads, inference and PDM scoring must run on the compute machine (A3).
- Cloned navsim (v1.1 tag fetched), FPD-Drive, CLOVER, waymo-open-dataset; commits in METHODS_NOTES.md.
- Planner availability (from repo READMEs; **not yet downloaded or loaded**, because HF is blocked here):
  - FPD-Drive: inference code released; weights at HF `countnemochan/FPD-Drive-ckpt` (`base_v1.pt`, `pro_v1.pt`, ...).
  - CLOVER: README says inference code + ckpt released at GitHub Releases. GitHub API is blocked from this
    session, so the asset list is unverified.
  - => No fallback swap yet. Decision is final only once each loads (Gate 0).
- Wrote: `src/interface.py`, `src/planners/const_vel.py`, `src/metrics/ade_fde.py` (smoke-tested on CPU),
  `src/planners/navsim_tf.py` + `configs/agent/{ltf,tf_zero}_agent.yaml` (**not yet run**: needs the navsim env).
- Downloads: **NOT started** (no credentials/compute yet). Blocked on A1–A3.

### Day 0 summary
1. Code scaffold, baseline, ADE/FDE and LTF/TF-zero wrapper written; the baseline and ADE/FDE are smoke-tested.
2. FPD-Drive and CLOVER both advertise public weights → no fallback yet; loading is unverified.
3. This session has no GPU and too little disk, and it can't reach HF → the compute machine is needed for everything heavy.
4. Gate 0 is **not met**: downloads are not running and checkpoints are not loaded.
5. Waiting on the human for A1–A4 + how I reach the compute machine.
