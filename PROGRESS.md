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

## 2026-12-03 (Day 3, compressed plan)
- No GPU and no Waymo access in this session; user declined sharing a GCS token (fine). Waymo work runs on the user's laptop via `tools/wod_extract`.
- Checkpoints downloaded + SHA256 recorded (METHODS_NOTES). FPD-Drive sums match upstream.
- WOD-E2E facts taken from official protos/code (METHODS_NOTES): origin already rear axle, RFS code public (vendored verbatim in `vendor/`).
- Built: TFRecord reader, WOD adapter, RFS wrapper, inspector tool, streaming fetch/extract tool. Tested on a SYNTHETIC WOD-format file only:
  oracle path = top rater traj → RFS 9.5 (its rating); const-vel straight → RFS 6.0 (matches straight rater traj).
- NAVSIM env rebuilt on Python 3.11 (`env/README_navsim_env.md`); LTF + TF-zero load all weights and run on a converted
  synthetic frame: finite 8x3 output, ~0.16 s/sample on 4 CPU cores. GO_LEFT command → both bend left.
- Not yet: any real data. NAVSIM navtest data download needs a decision (asked user). FPD-Drive / CLOVER wrappers not started.
- `scripts/run_e1.py`: one command, extracted WOD folder -> predictions parquet + ADE/FDE + RFS + per-intent table, for const_vel/LTF/TF-zero.
  Tested end to end on the 1 synthetic frame only (those numbers mean nothing). LTF/TF-zero ~0.25 s/frame on CPU -> ~2 min for 479 frames.

## 2026-12-04
- Great Lakes: setup OK (after a sympy reinstall); extraction jobs 273245/273246 running (~1.75 min/file), E1 job 273247 queued.
- Added: straight-line baseline, seeds 1-2 support, make_tables.py (tables + figures, bootstrap CIs), greatlakes/extra.sh.
- User decision: E0, FPD-Drive and CLOVER run on Great Lakes. Added greatlakes/download_e0.sh (navtest metadata, maps,
  N camera parts, no LiDAR) and greatlakes/download_planners.sh (pinned repos, FPD/DINOv2 hash-checked, CLOVER release
  assets hashed locally since no hash is published). CLOVER release files could not be listed from this session (GitHub
  release pages blocked here); the script lists them on Great Lakes.
- E0 prep: navtest_cam split (navtest restricted to logs with downloaded cameras; generated on GL by
  scripts/make_navtest_subset.py), greatlakes/e0_cache.sbatch (metric cache, 8 CPU). Hydra composition of
  metric caching + run_pdm_score with our agent configs verified here on an empty fake dataset (0 scenes, runs clean).
  Found and fixed: psutil missing from the env (nuplan worker pool needs it).
- E0 cache job 281627 running on GL (~1,450 navtest scenes in 14 logs with cameras). Earlier attempts: missing
  scene_filter dir (empty dirs not zipped) and nested navsim_logs/test/test (metadata tgz layout); both fixed.
- E0 scoring: greatlakes/e0_score.sbatch = official run_pdm_score.py for NAVSIM CV agent, our CTRV agent
  (src/planners/navsim_ctrv_agent.py), LTF, TF-zero; then scripts/run_e0_ade.py (ADE/FDE + driving-command index
  check) and scripts/summarize_e0.py. Tested here: all four agents instantiate from the same Hydra configs and give the
  same outputs as the WOD bridge on the synthetic frame; PDM-eval config composes. Not testable here: real navtest.

## 2026-12-04 — E0 PDMS done (Great Lakes job 286155)
- navtest camera subset: 844 tokens, 14 logs; 0 failed for all 4 agents. Source: results/e0/pdms_*.csv on Great Lakes (summarize_e0.py).
- PDMS: constant_velocity 0.1842, ctrv 0.4056, ltf 0.9070, tf_zero 0.7556.
- ADE step crashed (old run_e0_ade.py loaded LiDAR blobs); user patched in place, rerun as job 289038 (ADE + command check only).
- Sanity check 1 (job 287208): oracle ADE 0.0000; RFS mean 8.248, median 9, 9.8% at floor 4.0 (not yet investigated).
- Published navtest values for sanity check 2 still need a cited source (not yet checked against the paper).
- CLOVER wrapper + job ready (src/planners/clover.py, scripts/clover_launch.py, greatlakes/clover.sbatch); tested locally with
  random weights (see METHODS_NOTES). Not yet run on Great Lakes. navtest ADE for FPD/CLOVER: scripts/e0_ade_from_traj.py (added to fpd.sbatch and clover.sbatch).
- FPD job 288258 FAILED: CUDA OOM at batch 8 on a 16 GB V100 (ViT attention, 11.2 GiB). Batch default now 2 in fpd/clover sbatch. e0_ade 289038 FAILED: ran the unpatched run_e0_ade.py (sed did not apply); fixed file now on Great Lakes via zip 7fcd453.
- make_tables.py takes several per_frame.csv (adds fpd_base/fpd_pro/clover); new scripts/make_transfer_table.py -> tables/e2_transfer.md (navtest vs WOD, ranks, LiDAR ablation in both domains). Tested on synthetic data only.
- E0 ADE job 290984 COMPLETED (844 tokens each). navtest ADE@4s: const_vel 3.194, ctrv 2.705, ltf 0.664, tf_zero 0.893.
- command_check.md: idx0 n=145 mean end y +10.1 m, 90.3% >2 m left -> GO_LEFT; idx1 n=658 mean +0.3 -> STRAIGHT;
  idx2 n=41 mean -4.6, 56.1% >2 m right -> GO_RIGHT. Matches NAVSIM_CMD_INDEX (0 L, 1 S, 2 R) -> no E1 rerun. idx3 absent.
- FPD job 290998 running on GPU (gl1021). CLOVER 291120 pending AssocGrpGRES (account GPU limit), est. start 16:53.
- Failure gallery: scripts/make_gallery.py (5 cases by fixed rules from per_frame.csv; front camera + top-down with human, rater trajectories, all planners). Output results/figures/gallery/ (gitignored, WOD images). Tested on synthetic frames only.
- FPD job 290998: E0 navtest_cam PDMS (FPD's own summary.json, 844 scenes): base 0.9660, pro 0.9653 (published full navtest: 94.88 / 95.57).
  E1 WOD fpd_base (479): ADE 1/2/3/4 s 0.586/1.638/3.131/4.909, FDE4 11.307, RFS 5.618. pro E1 running.
- FPD base on WOD under-speeds: 4 s plan/human distance median 0.46 (plan 9.5 m vs human 17.4 m mean); const_vel 1.00, ltf 1.06.
  Lateral end error mean: const_vel +0.11, ltf +0.98, fpd_base +0.50 m. By intent fpd_base ADE4: L 2.912 (23), R 5.408 (29), S 4.982 (427).
  Input check: current pose fed to planners is exactly (0,0,0) for all 479 frames (as in NAVSIM) -> not a pose-conversion bug.
  Remaining caveat: WOD camera aspect/FOV differs from nuPlan; all camera planners see the same resized images.
- FPD pro E1 WOD (479): ADE 1/2/3/4 s 0.514/1.402/2.668/4.226, FDE4 9.897, RFS 5.731; distance ratio median 0.65 (plan 12.4 m vs human 17.4 m). Job 290998 COMPLETED. CLOVER 291120 started on GPU, 467 params loaded, 0 missing.
- CLOVER 291120 COMPLETED: navtest_cam PDMS 0.9588 (844/844 valid, CLOVER's official eval), 844 trajectories dumped + matched for ADE; WOD E1 0.894 s/frame. RFS by intent: L 6.043, R 5.09, S 5.358. All GPU jobs done.
- Final tables built on Great Lakes (make_tables, make_transfer_table, make_gallery; zip e99afd5).
  navtest PDMS: CV-straight 18.4, CTRV 40.6, LTF 90.7, TF-zero 75.6, FPD base 96.6, pro 96.5, CLOVER 95.9.
  navtest ADE4: 3.194, 2.705, 0.664, 0.893, 1.638, 1.669, 2.564. WOD ADE4: CTRV 2.726, LTF 2.837, TFz 3.199, FPDb 4.909, FPDp 4.226, CLOVER 5.209.
  WOD RFS: 7.143, 6.010, 4.857, 5.618, 5.731, 5.374.
- 4 s distance plan/human median (WOD): const_vel 1.00, ltf 1.06, tf_zero 1.20, fpd_base 0.46, fpd_pro 0.65, clover 0.58.
  (My earlier guess that CLOVER over-plans because of long_trajectory_additional_poses is NOT supported on WOD: it under-plans.)
- By ego speed (WOD frames: 0-2: 155, 2-8: 183, 8-15: 84, 15-25: 14, >25 m/s: 5). >25 m/s: every learned planner ADE4 21.6-25.4, RFS 4.0;
  const_vel 2.31 / 7.81. Below 15 m/s LTF has lower ADE4 than const_vel in every bin (1.68 vs 1.77, 2.84 vs 3.11, 3.77 vs 4.21);
  const_vel has higher RFS than LTF in every bin. Gallery cases 1-2 are 27.1 and 28.8 m/s (human 108 m / 100 m in 4 s).
- navtest_cam ego speed (844 scenes): mean 6.81, median 6.81, 75% 9.74, max 15.23 m/s; 0.8% >15, 0% >25. WOD val: 19/479 >15 m/s, 5 >25 m/s (max ~28.8). Subset only, not full navtrain.
- Gallery analysis (make_gallery 1caf4a3 on Great Lakes): on the 19 WOD frames >15 m/s, longest 4 s plan: LTF 62.4, TF-zero 62.2,
  FPD base 68.0, pro 68.5, CLOVER 67.0 m (implied 15.5-17.1 m/s) vs human max 108.2, const_vel 115.4; navtest_cam max speed 15.2 m/s.
  Cases: 1-2 highway 27.1/28.8 m/s (learned 0.50-0.69x distance); 3 start from 0 m/s; 4 GO_LEFT 1.2 m/s; 5 GO_RIGHT 4.6 m/s (all under-turn).
  Poster brief doc updated with a Failure cases section.
- explain_gap.py (0b8e81c) on Great Lakes, all 479 WOD frames, threshold = navtest max 15.2 m/s (18 WOD frames above; 19 above 15.0):
  slope planned-vs-ego speed in/above range: LTF 0.79/0.00, TF-zero 0.77/-0.08 (hard cap ~15.5 m/s); FPD base 0.46/0.53, pro 0.60/0.45,
  CLOVER 0.47/0.53 (short at all speeds, plan/human 0.39-0.63 in range). RFS gap to const_vel in range: LTF -1.08 [-1.34,-0.84],
  TF-zero -2.30, FPD base -1.48, pro -1.36, CLOVER -1.73 (all CIs exclude 0); fast frames give 3-8% of each overall gap.
  Endpoint error 85-100% along-track. Turn fraction (58 frames, human >3 m sideways): CV 0.48, LTF 0.23, FPD pro 0.11, TF-zero 0.10
  (34% wrong way), CLOVER 0.04, FPD base 0.03. Brief: new section "Why it does not transfer".
