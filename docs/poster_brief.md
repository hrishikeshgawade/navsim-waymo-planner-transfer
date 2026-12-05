# ROB 535 Team 11 poster brief

Public copy of the team's poster brief (Dec 5, 2026). The Waymo camera images from the failure gallery are left out on purpose: they fall under the Waymo Open Dataset non-commercial licence and may not be posted in a public repo.

Planners that score 96 on NAVSIM navtest lose their lead zero-shot on Waymo WOD-E2E: the simplest baseline ranks first on WOD, and every learned planner fails at highway speed.

## Setup

We ran NAVSIM-trained planners unchanged (no retraining) on the WOD-E2E validation set, and compared that with their scores on NAVSIM navtest.

- **E0, navtest:** official NAVSIM v1.1 PDMS (0-100) plus ADE/FDE against the logged human path, on 844 scenes from the 14 navtest logs whose camera data we downloaded.
- **E1, WOD-E2E val:** all 479 rated frames from the 93 validation files. Metrics: ADE/FDE at 1-4 s and RFS, the official Waymo rater feedback score (0-10).
- **E2:** navtest vs WOD comparison, LiDAR ablation, speed analysis, failure gallery.

| Planner | Type | Sensors | Checkpoint |
| --- | --- | --- | --- |
| Const. vel. + yaw rate | hand-written baseline | none | none |
| Const. vel. (straight) | NAVSIM's baseline (navtest only) | none | none |
| LTF | TransFuser trained without LiDAR | 3 cameras | NAVSIM seed 0 |
| TF-zero | TransFuser trained with LiDAR; LiDAR input zeroed on WOD and in E0 | cameras (+ empty LiDAR) | NAVSIM seed 0 |
| FPD-Drive base / pro | recent navtest leader | 4 cameras | release v1 |
| CLOVER | recent navtest leader | 4 cameras | release stage2 |

WOD-E2E has no LiDAR. LTF, FPD-Drive and CLOVER are camera-only, so only TF-zero loses a sensor. Every number below comes from per-scene or per-frame result files; confidence intervals are 95% bootstrap over scenes or frames (2,000 resamples).

## Main result: navtest vs WOD-E2E

The navtest ranking does not carry over: the constant-velocity baseline ranks 6th of 7 on navtest PDMS and 1st on WOD RFS, and the three navtest leaders rank 3rd to 5th on WOD.

| Planner | navtest PDMS | navtest ADE@4s (m) | WOD ADE@4s (m) | WOD RFS | navtest rank | WOD rank (RFS) |
| --- | --- | --- | --- | --- | --- | --- |
| FPD-Drive base | 96.6 [96.1, 97.1] | 1.638 | 4.909 [4.53, 5.31] | 5.618 [5.42, 5.83] | 1 | 4 |
| FPD-Drive pro | 96.5 [95.8, 97.2] | 1.669 | 4.226 [3.90, 4.58] | 5.731 [5.53, 5.93] | 2 | 3 |
| CLOVER | 95.9 [95.0, 96.7] | 2.564 | 5.209 [4.80, 5.63] | 5.374 [5.19, 5.56] | 3 | 5 |
| LTF | 90.7 [89.2, 92.0] | 0.664 | 2.837 [2.56, 3.13] | 6.010 [5.81, 6.21] | 4 | 2 |
| TF-zero | 75.6 [73.1, 78.1] | 0.893 | 3.199 [2.90, 3.53] | 4.857 [4.72, 5.00] | 5 | 6 |
| Const. vel. + yaw rate | 40.6 [37.9, 43.4] | 2.705 | 2.726 [2.48, 2.98] | **7.143** [6.93, 7.36] | 6 | **1** |
| Const. vel. (straight) | 18.4 [16.5, 20.3] | 3.194 | not run | not run | 7 | - |

n = 844 navtest scenes and 479 WOD frames for every planner. Brackets are 95% CIs. Source: `results/tables/e2_transfer.md`.

![WOD-E2E RFS per planner, mean and 95% CI](figures/e1_rfs.png)

*Main result figure. WOD-E2E val, 479 rated frames: mean RFS (0-10, higher is better) with 95% bootstrap CI. The constant-velocity baseline's interval lies above every learned planner's.*

ADE@4s grows from navtest to WOD by 1.0x for the baseline, 3.6x for TF-zero and 4.3x for LTF; FPD-Drive (3.0x / 2.5x) and CLOVER (2.0x) start from higher navtest ADE.

Per-horizon WOD numbers (ADE at 1, 2, 3, 4 s and FDE@4s) are in `results/tables/e1_main.md`.

![WOD-E2E ADE vs prediction horizon, one line per planner](figures/e1_ade_horizon.png)

*WOD-E2E val, 479 frames: ADE at 1-4 s per planner.*

## Findings for the poster

1. **The ranking reverses.** The best navtest planners (PDMS 95.9-96.6) rank 3rd-5th of 6 on WOD RFS; the constant-velocity baseline (navtest 40.6) ranks 1st on WOD with RFS 7.14.
2. **Learned planners degrade, the baseline does not.** ADE@4s from navtest to WOD: baseline 2.705 to 2.726 m (1.0x), LTF 0.664 to 2.837 m (4.3x).
3. **LiDAR matters in both domains.** LTF (trained without LiDAR) beats TF-zero (LiDAR zeroed) by 15.1 PDMS on navtest and 1.15 RFS on WOD; every CI excludes 0.
4. **Highway speed breaks every learned planner.** Our navtest scenes top out at 15.2 m/s; WOD has 19 frames above 15 m/s. Above 25 m/s (5 frames) every learned planner has ADE@4s 21.6-25.4 m and the lowest possible RFS (4.0); the baseline has 2.31 m and RFS 7.81. Their longest 4 s plan on any frame above 15 m/s is 62-69 m, an implied 15.5-17.1 m/s.
5. **The navtest leaders plan too slowly on WOD.** Median 4 s plan length / human length: FPD-Drive base 0.46, CLOVER 0.58, FPD-Drive pro 0.65, against 1.00-1.20 for the baseline, LTF and TF-zero.

A sixth, smaller point: below 15 m/s LTF has lower ADE than the baseline in every speed bin, but the baseline still has higher RFS in every bin. ADE and RFS disagree on which is better.

## LiDAR ablation in both domains

LTF beats TF-zero on every metric in both domains, paired on the same scenes or frames.

| Domain | Metric | n | LTF | TF-zero | LTF - TF-zero [95% CI] |
| --- | --- | --- | --- | --- | --- |
| navtest | PDMS | 844 | 90.7 | 75.6 | +15.1 [12.7, 17.6] |
| navtest | ADE@4s (m) | 844 | 0.664 | 0.893 | -0.228 [-0.267, -0.190] |
| WOD-E2E | ADE@4s (m) | 479 | 2.837 | 3.199 | -0.362 [-0.437, -0.288] |
| WOD-E2E | RFS | 479 | 6.010 | 4.857 | +1.153 [0.961, 1.368] |

On WOD, LTF has lower ADE@4s than TF-zero on 67% of frames. A model trained to use LiDAR does worse with it removed than a model trained without it, on both datasets. Source: `results/tables/e2_transfer.md`, `results/tables/e2_lidar_ablation.md`.

## Speed analysis

Learned planners fall apart above the speeds in our navtest scenes, while the constant-velocity baseline stays accurate at every speed.

**Speeds seen.** navtest (844 scenes): median 6.8 m/s, max 15.2 m/s, 0.8% above 15 m/s, none above 25. WOD val (479 frames): 155 at 0-2 m/s, 183 at 2-8, 84 at 8-15, 14 at 15-25, 5 above 25 m/s.

**WOD ADE@4s (m) by ego speed**

| Ego speed | Frames | Const. vel. | LTF | TF-zero | FPD base | FPD pro | CLOVER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0-2 m/s | 155 | 1.77 | 1.68 | 2.00 | 2.20 | 2.16 | 3.20 |
| 2-8 m/s | 183 | 3.11 | 2.84 | 3.20 | 5.87 | 4.97 | 4.83 |
| 8-15 m/s | 84 | 4.21 | 3.77 | 4.06 | 6.98 | 5.29 | 7.66 |
| 15-25 m/s | 14 | 2.32 | 6.97 | 7.92 | 12.70 | 10.85 | 15.92 |
| > 25 m/s | 5 | 2.31 | 22.34 | 25.44 | 21.58 | 23.25 | 25.15 |

**WOD RFS by ego speed**

| Ego speed | Const. vel. | LTF | TF-zero | FPD base | FPD pro | CLOVER |
| --- | --- | --- | --- | --- | --- | --- |
| 0-2 m/s | 7.64 | 6.33 | 4.98 | 6.44 | 6.12 | 5.32 |
| 2-8 m/s | 6.48 | 5.72 | 4.33 | 5.06 | 5.35 | 5.71 |
| 8-15 m/s | 7.65 | 6.09 | 5.77 | 4.95 | 5.65 | 4.69 |
| 15-25 m/s | 6.17 | 4.49 | 5.22 | 4.00 | 4.20 | 4.17 |
| > 25 m/s | 7.81 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |

**Plan length.** Median ratio of the 4 s plan's distance to the human's: const. vel. 1.00, LTF 1.06, TF-zero 1.20, FPD-Drive base 0.46, CLOVER 0.58, FPD-Drive pro 0.65. We checked that the pose input is exactly (0, 0, 0) on every frame, as in NAVSIM, so the short plans are not a conversion error.

The two highest-speed gallery frames run at 27.1 and 28.8 m/s, where the human covers about 100 m in 4 s and every learned planner's 4 s endpoint is 31-54 m from the human's.

## Why it does not transfer

Speed explains the worst failures but not the average gap: the learned planners already lose to the constant-velocity baseline at speeds navtest covers. Tests over all 479 WOD frames, not causal proof (nothing was retrained). Generated by `scripts/explain_gap.py`.

**1. Few WOD frames are outside navtest's speed range.** WOD is slower than navtest overall (median 3.2 vs 6.8 m/s); only 18 frames (3.8%) are above the navtest max of 15.2 m/s.

**2. Two different speed failures.** Planned speed vs ego speed (slope 1.0 = keeps the current speed):

| Planner | Slope, up to 15.2 m/s | Slope, above | Max planned speed (m/s) | Plan / human distance, up to 15.2 m/s |
| --- | --- | --- | --- | --- |
| Human (logged) | 0.73 | 1.05 | 27.1 | 1.00 |
| Const. vel. + yaw rate | 1.00 | 1.00 | 28.8 | 0.98 |
| LTF | 0.79 | 0.00 | 15.6 | 1.09 |
| TF-zero | 0.77 | -0.08 | 15.5 | 1.24 |
| FPD-Drive base | 0.46 | 0.53 | 17.0 | 0.39 |
| FPD-Drive pro | 0.60 | 0.45 | 17.1 | 0.63 |
| CLOVER | 0.47 | 0.53 | 16.7 | 0.55 |

LTF and TF-zero follow ego speed like the human inside navtest's range, then flatten above it (capped at 15.5 m/s). FPD-Drive and CLOVER are short at every speed: theirs is not an out-of-range problem.

**3. The gap exists inside navtest's speed range.** RFS minus the baseline's, paired on the same frames, 95% CI:

| Planner | Up to 15.2 m/s (461 frames) | Above 15.2 m/s (18 frames) | Share of overall RFS gap from fast frames |
| --- | --- | --- | --- |
| LTF | -1.08 [-1.34, -0.84] | -2.37 [-3.67, -1.14] | 8% |
| TF-zero | -2.30 [-2.54, -2.07] | -1.80 [-3.34, -0.13] | 3% |
| FPD-Drive base | -1.48 [-1.76, -1.21] | -2.74 [-3.86, -1.66] | 7% |
| FPD-Drive pro | -1.36 [-1.65, -1.07] | -2.74 [-3.83, -1.66] | 7% |
| CLOVER | -1.73 [-2.02, -1.45] | -2.70 [-3.81, -1.63] | 6% |

Every in-range CI excludes 0. Something besides speed also shifts: camera geometry, scene types, or the metric itself (untested).

**4. ADE and RFS disagree in range.** Up to 15.2 m/s, LTF is closer to the human than the baseline (ADE@4s 0.24 m better, CI [0.11, 0.38]) yet scores 1.08 lower RFS.

**5. The error is mostly how far, not which way.** 85-100% of every planner's squared 4 s endpoint error lies along the human's path. Median along-track error: FPD-Drive base -7.2 m, pro -5.9 m, CLOVER -5.1 m (stop short); LTF -0.1 m; TF-zero +1.3 m.

**6. Everyone under-turns.** On the 58 frames where the human ends more than 3 m sideways, median turn made: baseline 0.48 of the human's, LTF 0.23, FPD-Drive pro 0.11, TF-zero 0.10, CLOVER 0.04, FPD-Drive base 0.03. TF-zero turns the wrong way on 34% of them.

## Failure cases

The learned planners never plan faster than about 17 m/s: on all 19 WOD frames above 15 m/s, their longest 4 s plan is 62-69 m, while the human drives up to 108 m and our fastest navtest scene is 15.2 m/s.

| Planner | Median 4 s distance (m) | Longest 4 s plan (m) | Fastest implied speed (m/s) |
| --- | --- | --- | --- |
| Human (logged) | 81.3 | 108.2 | 27.1 |
| Const. vel. + yaw rate | 80.0 | 115.4 | 28.8 |
| LTF | 60.2 | 62.4 | 15.6 |
| TF-zero | 59.0 | 62.2 | 15.5 |
| FPD-Drive pro | 50.9 | 68.5 | 17.1 |
| FPD-Drive base | 47.0 | 68.0 | 17.0 |
| CLOVER | 42.7 | 67.0 | 16.7 |

Five cases were picked by fixed rules from the per-frame results. Diagnoses come from fixed thresholds in `scripts/make_gallery.py`; the per-case numbers are in `results/figures/gallery/gallery.md`. The images (front camera + top-down plans) are not in this repo because they contain Waymo camera images.

1. **Highway, 27.1 m/s (case 1).** The human drives 108 m straight. Const. vel. matches it (ADE 0.58 m, RFS 7.38). Every learned planner heads straight but stops at 54-66 m (0.50-0.61x the human's distance): RFS 4.0, ADE 22.6-29.6 m.
2. **Highway, 28.8 m/s (case 2).** Same pattern: human 99.5 m, learned plans 54-69 m, all RFS 4.0. Const. vel. gets RFS 10.0.
3. **Pulling away from a stop (case 3).** Ego at 0 m/s; the human moves 7.3 m. Const. vel. cannot start (0 m). FPD-Drive base stays almost still (1.0 m). TF-zero follows the human closely (ADE 0.26 m) yet scores RFS 3.46: the rater trajectories for this frame include one scored 3 of 10, and a plan close to the human lands near it. Rater scores and the logged human can disagree (9.8% of logged human paths score the floor of 4.0).
4. **Left turn from walking speed, 1.2 m/s (case 4).** The human turns 47 degrees and ends 7.6 m left. LTF and TF-zero turn partly (3.7-4.3 m left) but plan only 0.70-0.74x the distance. FPD-Drive and CLOVER do not turn at all (within 0.3 m of straight). All learned planners score RFS 4.0.
5. **Right turn at 4.6 m/s (case 5).** The human turns 36 degrees and ends 17.3 m right. Every planner under-turns: const. vel. reaches 8.3 m right, LTF and TF-zero 3-4 m, FPD-Drive and CLOVER under 3 m, and FPD-Drive base barely moves (0.7 m). All score RFS 4.0.

Pattern: at speed, the learned planners point the right way but cap their distance; in turns, every planner under-turns, and the navtest leaders (FPD-Drive, CLOVER) also barely move.

## Caveats

- **navtest subset.** E0 uses 844 scenes from 14 of the 136 navtest logs (those with downloaded cameras). Our scores sit above the published full-navtest ones (FPD-Drive base 96.6 vs 94.88 published), so compare rankings, not absolute PDMS.
- **One seed.** LTF and TF-zero use seed 0 only; seed-to-seed spread is not measured.
- **Camera mismatch.** WOD cameras differ from nuPlan's in shape and field of view; every camera planner gets the same converted images. This is part of the domain shift we measure, not separated from it.
- **Few high-speed frames.** The speed finding rests on 19 WOD frames above 15 m/s (5 above 25).
- **Human paths are not perfect scores.** Scoring the logged human path as a plan gives RFS 8.25 on average, and 9.8% of human paths get the floor score of 4.0.
- **CLOVER's early error.** CLOVER's WOD ADE@1s is 1.75 m (others 0.32-0.59 m); we have not found why.

## Figures and files

| File | What it shows |
| --- | --- |
| `docs/figures/e1_rfs.png` | WOD RFS per planner, mean and 95% CI (main result figure) |
| `docs/figures/e1_ade_horizon.png` | WOD ADE vs horizon (1-4 s), one line per planner |
| `results/tables/e2_transfer.md` | navtest vs WOD table and LiDAR ablation |
| `results/tables/e1_main.md`, `e1_by_intent.md` | WOD metrics per horizon and per turn intent |
| `results/figures/gallery/gallery.md` | per-case numbers for the 5 failure cases (images not public) |
| `results/e0/e0_summary.md` | navtest PDMS sub-scores and ADE |

Gallery cases (chosen by fixed rules, not by hand): 1 and 2 are the 27-29 m/s highway frames; 3 is the frame with the lowest learned-planner RFS; 4 and 5 are the worst GO_LEFT and GO_RIGHT frames.
