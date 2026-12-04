# E2 failure gallery (WOD-E2E val)

Sources: `results/e1/per_frame.csv`, `results/e1_fpd_base/per_frame.csv`, `results/e1_fpd_pro/per_frame.csv`, `results/e1_clover/per_frame.csv`. Frames chosen by the fixed rules in scripts/make_gallery.py (first unused frame per rule).

## Case 1: `fc9aa7a016420317dae6d3fc3903f401-149` (GO_STRAIGHT)

Selection rule: Largest LTF ADE@4s gap over the const.-vel. baseline among frames where the baseline is within 1 m of the human.

- Ego speed 27.1 m/s (97 km/h); fastest navtest scene in our E0 subset: 15.2 m/s.
- Human, 4 s: 108.2 m travelled, ends -0.3 m sideways (+ = left), heading change -0 deg.
- Rater trajectories: 3, scores 8, 6, 10.

| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |
|---|---|---|---|---|---|---|---|
| Const. vel. + yaw rate | 108.3 | 1.00 | 27.1 | +0.9 | 0.58 | 7.38 | close to the human |
| LTF | 60.2 | 0.56 | 15.0 | -2.1 | 25.13 | 4.00 | too short (0.56x human distance) |
| TF-zero | 54.4 | 0.50 | 13.6 | -1.4 | 29.59 | 4.00 | too short (0.50x human distance) |
| FPD-Drive base | 65.5 | 0.61 | 16.4 | +1.2 | 22.61 | 4.00 | too short (0.61x human distance) |
| FPD-Drive pro | 65.0 | 0.60 | 16.3 | +2.3 | 23.47 | 4.00 | too short (0.60x human distance) |
| CLOVER | 57.9 | 0.54 | 14.5 | +1.7 | 28.01 | 4.00 | too short (0.54x human distance) |

## Case 2: `6567b0c95aae8192daea6207ca30f5bd-147` (GO_STRAIGHT)

Selection rule: Largest TF-zero minus LTF ADE@4s (LiDAR zeroed vs no-LiDAR-trained).

- Ego speed 28.8 m/s (104 km/h); fastest navtest scene in our E0 subset: 15.2 m/s.
- Human, 4 s: 99.5 m travelled, ends -0.2 m sideways (+ = left), heading change +0 deg.
- Rater trajectories: 3, scores 10, 7, 6.

| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |
|---|---|---|---|---|---|---|---|
| Const. vel. + yaw rate | 115.4 | 1.16 | 28.8 | -0.0 | 6.56 | 10.00 | right length and direction, but off the human path |
| LTF | 58.4 | 0.59 | 14.6 | -1.5 | 23.52 | 4.00 | too short (0.59x human distance) |
| TF-zero | 53.7 | 0.54 | 13.4 | -1.4 | 27.69 | 4.00 | too short (0.54x human distance) |
| FPD-Drive base | 62.3 | 0.63 | 15.6 | +1.5 | 20.05 | 4.00 | too short (0.63x human distance) |
| FPD-Drive pro | 68.5 | 0.69 | 17.1 | +2.4 | 18.71 | 4.00 | too short (0.69x human distance) |
| CLOVER | 56.7 | 0.57 | 14.2 | +1.9 | 26.03 | 4.00 | too short (0.57x human distance) |

## Case 3: `e9bc10d535da62710806f50d8c21b1ee-148` (GO_STRAIGHT)

Selection rule: Lowest RFS averaged over the learned planners (LTF, TF-zero, FPD-Drive base, FPD-Drive pro, CLOVER).

- Ego speed 0.0 m/s (0 km/h); fastest navtest scene in our E0 subset: 15.2 m/s.
- Human, 4 s: 7.3 m travelled, ends +0.3 m sideways (+ = left), heading change +4 deg.
- Rater trajectories: 3, scores 3, 8, 6.

| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |
|---|---|---|---|---|---|---|---|
| Const. vel. + yaw rate | 0.0 | 0.00 | 0.0 | +0.0 | 2.41 | 4.00 | too short (0.00x human distance) |
| LTF | 5.1 | 0.70 | 1.3 | -0.0 | 0.69 | 3.00 | too short (0.70x human distance) |
| TF-zero | 7.7 | 1.05 | 1.9 | +0.1 | 0.26 | 3.46 | close to the human |
| FPD-Drive base | 1.0 | 0.14 | 0.3 | -0.2 | 2.95 | 4.00 | too short (0.14x human distance) |
| FPD-Drive pro | 3.3 | 0.45 | 0.8 | -3.3 | 2.08 | 4.00 | too short (0.45x human distance); turns (-3.3 m) where the human goes straight |
| CLOVER | 3.8 | 0.52 | 0.9 | +0.2 | 2.75 | 4.00 | too short (0.52x human distance) |

## Case 4: `6996d41c17c2fa5e910d121ee9782c17-149` (GO_LEFT)

Selection rule: Lowest learned-planner mean RFS among GO_LEFT frames.

- Ego speed 1.2 m/s (4 km/h); fastest navtest scene in our E0 subset: 15.2 m/s.
- Human, 4 s: 19.9 m travelled, ends +7.6 m sideways (+ = left), heading change +47 deg.
- Rater trajectories: 3, scores 8, 6, 5.

| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |
|---|---|---|---|---|---|---|---|
| Const. vel. + yaw rate | 4.6 | 0.23 | 1.2 | -0.1 | 7.04 | 5.00 | too short (0.23x human distance); under-turns (-0.1 m vs human +7.6 m sideways) |
| LTF | 14.7 | 0.74 | 3.7 | +4.3 | 3.13 | 4.00 | too short (0.74x human distance) |
| TF-zero | 14.0 | 0.70 | 3.5 | +3.7 | 3.49 | 4.00 | too short (0.70x human distance); under-turns (+3.7 m vs human +7.6 m sideways) |
| FPD-Drive base | 0.5 | 0.02 | 0.1 | -0.1 | 8.94 | 4.00 | too short (0.02x human distance); under-turns (-0.1 m vs human +7.6 m sideways) |
| FPD-Drive pro | 12.4 | 0.62 | 3.1 | -0.3 | 4.29 | 4.00 | too short (0.62x human distance); under-turns (-0.3 m vs human +7.6 m sideways) |
| CLOVER | 13.3 | 0.67 | 3.3 | -0.1 | 3.86 | 4.00 | too short (0.67x human distance); under-turns (-0.1 m vs human +7.6 m sideways) |

## Case 5: `0593b8a202e06059ec96f3d5941900d6-148` (GO_RIGHT)

Selection rule: Lowest learned-planner mean RFS among GO_RIGHT frames.

- Ego speed 4.6 m/s (17 km/h); fastest navtest scene in our E0 subset: 15.2 m/s.
- Human, 4 s: 32.2 m travelled, ends -17.3 m sideways (+ = left), heading change -36 deg.
- Rater trajectories: 3, scores 8, 6, 10.

| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |
|---|---|---|---|---|---|---|---|
| Const. vel. + yaw rate | 17.8 | 0.55 | 4.5 | -8.3 | 6.24 | 4.00 | too short (0.55x human distance); under-turns (-8.3 m vs human -17.3 m sideways) |
| LTF | 19.7 | 0.61 | 4.9 | -3.8 | 6.91 | 4.00 | too short (0.61x human distance); under-turns (-3.8 m vs human -17.3 m sideways) |
| TF-zero | 21.2 | 0.66 | 5.3 | -3.1 | 7.08 | 4.00 | too short (0.66x human distance); under-turns (-3.1 m vs human -17.3 m sideways) |
| FPD-Drive base | 0.7 | 0.02 | 0.2 | +0.1 | 13.87 | 4.00 | too short (0.02x human distance); under-turns (+0.1 m vs human -17.3 m sideways) |
| FPD-Drive pro | 10.2 | 0.32 | 2.6 | -2.9 | 9.31 | 4.00 | too short (0.32x human distance); under-turns (-2.9 m vs human -17.3 m sideways) |
| CLOVER | 6.2 | 0.19 | 1.6 | -0.8 | 11.21 | 4.00 | too short (0.19x human distance); under-turns (-0.8 m vs human -17.3 m sideways) |

## High-speed check: 4 s plan distance on the 19 frames above 15 m/s

| planner | median (m) | max (m) | max implied speed (m/s) |
|---|---|---|---|
| human (logged) | 81.3 | 108.2 | 27.1 |
| Const. vel. + yaw rate | 80.0 | 115.4 | 28.8 |
| LTF | 60.2 | 62.4 | 15.6 |
| TF-zero | 59.0 | 62.2 | 15.5 |
| FPD-Drive base | 47.0 | 68.0 | 17.0 |
| FPD-Drive pro | 50.9 | 68.5 | 17.1 |
| CLOVER | 42.7 | 67.0 | 16.7 |

Diagnosis rules (fixed): too short/long = 4 s distance < 0.75x / > 1.25x the human's; when the human ends > 3 m
sideways, under-turns = plan's sideways end < half the human's, over-turns > 1.5x, wrong way = opposite side by > 1 m;
when the human ends within 3 m sideways, a plan ending > 3 m sideways 'turns where the human goes straight'.
