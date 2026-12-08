# Zero-Shot Transfer of Driving Planners from NAVSIM to Waymo

Do the planners that score highest on NAVSIM also produce the best trajectories on Waymo? In our evaluation, the three NAVSIM leaders ranked third through fifth on Waymo. A baseline that simply held the vehicle's speed and yaw rate ranked first.

University of Michigan · ROB 535 Self-Driving Cars · Fall 2026 · Team 11. This fork preserves the [team repository](https://github.com/infinity-void6/rob535-transfer) and its commit history.

## Experiment

We evaluated five learned planner configurations with their released weights. We matched Waymo cameras to NAVSIM views by direction, converted vehicle motion and driving commands to the planner input format, and predicted four seconds of motion at 2 Hz.

| Evaluation | Sample | What was measured |
| --- | --- | --- |
| NAVSIM v1.1 navtest | 844 scenes from 14 logs with camera data | PDM Score (PDMS, 0–100) and displacement from the logged human trajectory |
| Waymo Open Dataset, end-to-end driving validation | 479 rated frames from 93 files | Rater Feedback Score (RFS, 0–10) and displacement error at 1–4 seconds |

Each benchmark ranks planners using its own scoring rule. Average displacement error (ADE) provides a common measure in meters across the two datasets.

## Results

Rows are ordered by Waymo RFS. Lower ADE and higher PDMS and RFS are better.

| Planner | NAVSIM PDMS | NAVSIM 4 s ADE (m) | Waymo 4 s ADE (m) | Waymo RFS |
| --- | ---: | ---: | ---: | ---: |
| Constant speed + yaw rate | 40.6 | 2.705 | **2.726** | **7.143** |
| Camera-only TransFuser (LTF) | 90.7 | **0.664** | 2.837 | 6.010 |
| FPD-Drive Pro | 96.5 | 1.669 | 4.226 | 5.731 |
| FPD-Drive Base | **96.6** | 1.638 | 4.909 | 5.618 |
| CLOVER | 95.9 | 2.564 | 5.209 | 5.374 |
| TransFuser with LiDAR input zeroed (TF-zero) | 75.6 | 0.893 | 3.199 | 4.857 |
| Straight-line constant velocity | 18.4 | 3.194 | — | — |

The straight-line baseline ran on NAVSIM only. The [public project brief](docs/poster_brief.md) includes uncertainty estimates from 2,000 bootstrap resamples.

- **LiDAR dependence.** On Waymo, camera-only TransFuser scored 1.15 RFS points above the TransFuser checkpoint trained with LiDAR and evaluated with empty LiDAR input (paired 95% CI, 0.96–1.37).
- **High-speed failures.** On the five Waymo frames above 25 m/s, learned planners averaged 21.6–25.4 m of displacement error over four seconds. The constant-speed, constant-yaw-rate baseline averaged 2.31 m.
- **The gap persisted at familiar speeds.** On the 461 Waymo frames within the evaluated NAVSIM speed range, every learned planner scored below the baseline on RFS. Camera geometry, scene mix, and scoring differences remain possible explanations. This experiment did not isolate their individual effects.

## Explore the code

| Where to start | What it contains |
| --- | --- |
| [Planner wrappers](src/planners) | Interfaces for running the pretrained planners on converted inputs |
| [Methods and checkpoint details](METHODS_NOTES.md) | Camera mapping, coordinate conventions, model versions, and integration checks |
| [Great Lakes jobs](greatlakes) | Environment setup and Slurm jobs for extraction and evaluation |
| [Transfer table](scripts/make_transfer_table.py) | Aggregation of per-scene NAVSIM and per-frame Waymo outputs |
| [Failure analysis](scripts/explain_gap.py) | Speed coverage, plan length, endpoint error, and turning behavior |

To rebuild the comparison after running inference, use the following from the repository root with the experiment CSVs in place:

```bash
python scripts/make_transfer_table.py --e0 results/e0 \
  --e1 results/e1/per_frame.csv results/e1_fpd_base/per_frame.csv \
       results/e1_fpd_pro/per_frame.csv results/e1_clover/per_frame.csv \
  --out results/tables
```

Full inference requires separate access to the datasets and model checkpoints. The NAVSIM scores cover a 14-log subset, and both TransFuser variants use seed 0. Rankings and effects reported here apply to those runs.
