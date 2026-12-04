# Checkpoint — 2026-12-04 (submission deadline: 2026-12-05)

Latest code: commit `f26d3dd` (rob535_greatlakes.zip). On Great Lakes: zip `43413a7` is unzipped;
`f26d3dd` (adds make_gallery.py) has been sent but is NOT unzipped yet.

## Done (results on Great Lakes, `~/rob535-transfer/results/`)

| what | job | output |
|---|---|---|
| WOD-E2E extraction, 93/93 files, 479 rated frames | 273246 | `$SCRATCH/wod/extracted` |
| E1: const_vel, LTF, TF-zero on WOD (seed 0) | 273247 | `results/e1/` |
| Sanity check 1 (oracle ADE 0.000; RFS 8.248, 9.8% at floor) + E1 CIs + WOD LiDAR ablation | 287208 | `results/e1_oracle/`, `results/tables/` |
| navtest metric cache (844 scenes, 14 camera logs) | 281627 | `$NAVSIM_EXP_ROOT/metric_cache` |
| E0 PDMS: const_vel 18.4, CTRV 40.6, LTF 90.7, TF-zero 75.6 (844/844 valid each) | 286155 | `results/e0/pdms_*.csv` |
| E0 ADE/FDE + driving-command check | 290984 | `results/e0/ade_per_token.csv`, `command_check.md`, `e0_summary.md` |
| Command mapping verified (0 = left, 1 = straight, 2 = right): no E1 rerun needed | — | `results/e0/command_check.md` |

## Running / queued

| job | what | status at checkpoint |
|---|---|---|
| 290998 | FPD-Drive base + pro: navtest PDMS + ADE, WOD E1 (GPU, batch 2) | running (base inference 277/422) |
| 291120 | CLOVER stage2: navtest PDMS + ADE, WOD E1 (GPU, batch 2) | queued; starts after FPD (1-GPU account limit) |

Check: `squeue -u $USER`; `tail -n 3 fpd_290998.log`; later `tail -n 20 clover_291120.log`.
If CLOVER fails, it will most likely be in its E0 step (the only part not tested on real data): paste the log tail.

## Left to do, in order

1. Upload + unzip the latest zip (`f26d3dd`): `cd ~/rob535-transfer && unzip -o ~/rob535_greatlakes.zip`
2. Wait for 290998 and 291120 to finish (COMPLETED in `sacct`).
3. Tables + figures (login node, seconds):
   - `python scripts/make_tables.py --csv results/e1/per_frame.csv results/e1_fpd_*/per_frame.csv results/e1_clover/per_frame.csv --out results`
   - `python scripts/make_transfer_table.py --e0 results/e0 --e1 results/e1/per_frame.csv results/e1_fpd_*/per_frame.csv results/e1_clover/per_frame.csv --out results/tables`
4. Failure gallery (login node, seconds; images stay private, WOD licence):
   - `python scripts/make_gallery.py --data /scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod/extracted --runs results/e1 results/e1_fpd_base results/e1_fpd_pro results/e1_clover --out results/figures/gallery`
5. Send back to Claude (numbers only): `results/tables/*.md`, `results/e0/e0_summary.md`, `results/figures/gallery/gallery.md`.
6. Sanity check 2: look up the published navtest PDMS of LTF (NAVSIM paper) and cite it next to our 90.7
   (our value is on an 844-scene, 14-log camera subset, not the full navtest).
7. Write the report.

## Optional (not started)
- Seeds 1–2 for LTF / TF-zero (`greatlakes/extra.sh`).
- Why 9.8% of logged human paths get RFS 4.0 (floor).
- Why only 844 scenes were cached (estimate was ~1,450).
