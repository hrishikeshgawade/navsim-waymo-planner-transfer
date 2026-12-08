# Do Driving Planners Transfer from NAVSIM to Waymo?

A driving planner predicts where a vehicle should go over the next few seconds. We tested whether planners that ranked highly on NAVSIM could make good four-second plans on Waymo driving scenes using the same trained weights.

**The ranking changed.** A baseline that kept the vehicle's current speed and turning rate ranked **6th of 7 on NAVSIM** and **1st of 6 on Waymo**. FPD-Drive Base, the best planner on our NAVSIM subset, ranked fourth on Waymo.

University of Michigan · ROB 535 Self-Driving Cars · Team 11 · Fall 2026  
Vikraman · Tzu-Chieh Tai · Hrishikesh Gawade · David

[View the team poster (PDF)](docs/ROB535_Team11_Poster.pdf) · [Read the full results](docs/poster_brief.md) · [Original team repository](https://github.com/infinity-void6/rob535-transfer)

## How we tested transfer

We tested three planner families across five configurations: TransFuser with two LiDAR settings, FPD-Drive Base and Pro, and CLOVER. A hand-written constant-speed, constant-yaw-rate planner provided the baseline.

1. **Establish the NAVSIM ranking.** We evaluated 844 scenes from 14 navtest logs using NAVSIM's PDM Score (PDMS, 0–100).
2. **Run the same weights on Waymo.** We matched cameras by viewing direction and converted vehicle speed, acceleration, and driving commands to the input format each planner expected. Each planner predicted eight poses over four seconds for each of the 479 rated validation frames.
3. **Compare the plans.** Waymo's Rater Feedback Score (RFS, 0–10) compares a plan with trajectories scored by human raters. On both datasets we also measured average displacement error (ADE), the average distance in meters between predicted and logged human positions. This gives a common measure across datasets with different ranking rules.

## Which planners transferred best?

![Waymo rater feedback scores for six planners. The constant-speed baseline leads at 7.14, followed by camera-only TransFuser at 6.01.](docs/figures/e1_rfs.png)

Mean Waymo RFS across 479 rated frames. Error bars show 95% bootstrap confidence intervals. The baseline's interval sits above those of all five learned configurations.

| Planner | NAVSIM rank → Waymo rank | NAVSIM PDMS ↑ | Waymo RFS ↑ | 4 s ADE in meters, NAVSIM → Waymo ↓ |
| --- | :---: | ---: | ---: | :---: |
| Constant speed + yaw rate | **6 → 1** | 40.6 | **7.14** | 2.71 → 2.73 |
| Camera-only TransFuser (LTF) | 4 → 2 | 90.7 | 6.01 | 0.66 → 2.84 |
| FPD-Drive Pro | 2 → 3 | 96.5 | 5.73 | 1.67 → 4.23 |
| FPD-Drive Base | **1 → 4** | **96.6** | 5.62 | 1.64 → 4.91 |
| CLOVER | 3 → 5 | 95.9 | 5.37 | 2.56 → 5.21 |
| TransFuser with LiDAR input zeroed (TF-zero) | 5 → 6 | 75.6 | 4.86 | 0.89 → 3.20 |

NAVSIM also included a straight-line constant-velocity baseline. It ranked seventh (18.4 PDMS) and was evaluated only on NAVSIM.

## Where the planners struggled

**Distance.** On Waymo, FPD-Drive Base planned a median of **46%** of the distance the human drove over four seconds. CLOVER reached **58%** and FPD-Drive Pro **65%**. TransFuser showed a different pattern. Both variants tracked vehicle speed within the evaluated NAVSIM range, then leveled off at a planned speed of about 15.5 m/s.

**Highway speeds.** On the five Waymo frames above 25 m/s, the learned planners averaged **21.6–25.4 m** of error over four seconds. The baseline averaged **2.31 m**. Those extreme cases explain only part of the result. Across the **461 frames** within the NAVSIM subset's speed range, every learned planner still trailed the baseline by **1.1–2.3 RFS points**.

**Missing LiDAR.** Waymo's end-to-end dataset provides camera inputs. On the same Waymo frames, camera-only TransFuser scored **1.15 RFS points higher** than the LiDAR-trained checkpoint evaluated with empty LiDAR input (paired 95% CI, 0.96–1.37).

### A left turn at 1.2 m/s

![Top-down plot from the team poster. The logged human path bends left, while the five learned trajectories remain closer to straight ahead.](docs/figures/poster-left-turn.jpg)

The driver turned **47°** and finished **7.6 m left** of the starting heading. The two TransFuser variants moved 3.7–4.3 m left. FPD-Drive and CLOVER stayed within 0.3 m of straight ahead. All five learned configurations scored **4.0 RFS** on this frame. The [poster](docs/ROB535_Team11_Poster.pdf) also shows a highway example and a case where the vehicle starts from rest.

## What remains open

Camera geometry, the mix of driving scenes, and the scoring rule all change between benchmarks. Their individual contributions to the ranking change remain open. The NAVSIM results cover 14 of 136 logs, the TransFuser results use one seed, and only five Waymo frames exceeded 25 m/s.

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

Full inference requires separate access to the datasets and released model checkpoints.
