# METHODS_NOTES

## Upstream commits (cloned 2026-11-30)
| Repo | Ref | Commit |
|---|---|---|
| autonomousvision/navsim | **tag v1.1** (NAVSIM v1, PDMS) — `main` is v2-era | 0811876c274e8b058ab2be9b3dcd4d37bd23f177 (main HEAD: 0a380a9063d7162ec93d0f51e9990ebac585f720) |
| CountNemoChan/FPD-Drive | main | 79bfad7c77c936138d14f8ecea0b3a55f6d563ff |
| WilliamXuanYu/CLOVER | main | 6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3 |
| waymo-research/waymo-open-dataset | master | 99a4cb3ff07e2fe06c2ce73da001f850f628e45a |
| valeoai/DrivoR (fallback; also the NAVSIM-v1 fork FPD-Drive requires) | main | fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a |
| hustvl/DiffusionDrive (fallback) | main | 9b52ed0ec06b073d82d6f392ab084c7b301c8681 |

Checkpoint SHA256: _pending (downloads not started, see PROGRESS.md)_.

## Deviations from the proposal / brief
1. One target dataset (WOD-E2E val), per the GSI's feedback.
2. LiDAR: LTF + TF-zero, per the GSI's feedback. No LiDAR downloaded.
3. **TF-zero implementation detail** (`src/planners/navsim_tf.py`): instead of computing the LiDAR
   BEV and then zeroing it, the wrapper never reads LiDAR (`SensorConfig.lidar_pc=False`) and
   `ZeroLidarFeatureBuilder._get_lidar_feature` returns `torch.zeros((1,256,256), float32)`, the
   same shape and dtype upstream produces with the default config. Key zeroed: `features["lidar_feature"]`.
   The model input is identical to "zero after the builder". The same wrapper is **required for LTF**
   too, because NAVSIM v1.1 loads LiDAR and calls `_get_lidar_feature` even when `latent=True`;
   LTF's backbone discards that tensor (`transfuser_backbone.py`, `if self.config.latent`).
4. FPD-Drive inference expects the **DrivoR NAVSIM-v1 fork** as `NAVSIM_V1_ROOT`, plus DINOv2
   ViT-S/14-reg4 weights from HF (`timm/vit_small_patch14_reg4_dinov2.lvd142m`). CLOVER needs the same backbone.

## Open items to verify (do not assume)
- NAVSIM driving-command index order: the docs say left/straight/right/unknown, but the code only
  passes through the OpenScene log value. Verify empirically on navtest (command vs. sign of the logged
  future lateral displacement) before mapping WOD-E2E commands.
- WOD camera → NAVSIM camera mapping by extrinsic yaw (Day 1).
- Waymo vehicle-frame origin → NAVSIM rear axle offset (Day 1).

## WOD-E2E facts from the official code (waymo-open-dataset @ 99a4cb3, read 2026-12-03)
Source: `src/waymo_open_dataset/protos/end_to_end_driving_data.proto`, `metrics/python/rater_feedback_utils.py`,
`tutorial/tutorial_vision_based_e2e_driving.ipynb`.
- **Frame origin is already the rear axle** ("origin (0,0,0) is at the middle of the ego vehicle's rear axle",
  +x forward, +y left). **This contradicts the brief**, which assumed vehicle centre → **no longitudinal offset is applied.**
- `past_states`: t in (-4 s, 0] at 4 Hz (pos, vel, accel). NAVSIM v1 uses 4 frames at 2 Hz → take t = -1.5, -1.0, -0.5, 0 s.
- `future_states`: t in (0, 5 s] at 4 Hz, position only. ADE/FDE uses t = 0.5..4.0 s (every 2nd sample).
- `intent`: UNKNOWN=0, GO_STRAIGHT=1, GO_LEFT=2, GO_RIGHT=3. The mapping to NAVSIM's one-hot order is still to be verified on navtest data.
- Cameras (`CameraName.Name`): FRONT=1, FRONT_LEFT=2, FRONT_RIGHT=3, SIDE_LEFT=4, SIDE_RIGHT=5, REAR_LEFT=6, REAR=7, REAR_RIGHT=8.
  The NAVSIM mapping is still to be confirmed by extrinsic yaw.
- `preference_trajectories`: up to 3 rated trajectories (scores 0–10) are valid for **only one frame per run** (score -1 otherwise).
  That frame is the evaluation frame: one prediction per segment.
- **RFS code is public**: `rater_feedback_utils.get_rater_feedback_score(...)`, defaults `frequency=4`, `length_seconds=5`,
  `lat_lng_threshold_multipliers=(1.0, 4.0)`, `decay_factor=0.1`; it needs `init_speed`. (The tutorial text says the code
  "won't be released"; the repo now contains it. We use the repo version.)
- Tutorial glob for validation: `validation.tfrecord*`. Bucket naming differs (`test_2025...tfrecord-XXXXX-of-00266`), so check the val prefix in the bucket.

## Checkpoints (downloaded 2026-12-03, SHA256)
- navsim_baselines `ltf/ltf_seed_0.ckpt`: d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d
- navsim_baselines `transfuser/transfuser_seed_0.ckpt`: cfe7e2410a3409b3291e20b6b765e6b1a53cccd7ba5471f17dd0acb00e38faf3
- FPD-Drive `base_v1.pt`: 110d173f55ac20a9e274ce344e39a7a1b7fa1b1a2fe15d0531698e0ceed03761 (matches upstream SHA256SUMS)
- FPD-Drive `pro_v1.pt`: dfbcb3d447da98bcd501bbce00251d33d58c9c689d96e95370e5db0275b90fd1 (matches upstream SHA256SUMS)
- DINOv2 ViT-S/14 reg4 `model.safetensors`: dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d

## Seeds and baselines (2026-12-04)
- NAVSIM publishes 3 seeds per model. Hugging Face SHA256 (LFS oid) for all six, which also confirms our seed-0 files:
  ltf seed0 d08e97ba…, seed1 4802deb7…, seed2 47c82b97…; transfuser seed0 cfe7e241…, seed1 cea40f12…, seed2 ac39bc3c….
- `const_vel_straight` = NAVSIM v1.1 ConstantVelocityAgent rule (straight at |v|), reimplemented 1:1 for WOD input.
  `const_vel` = our CTRV (constant speed + constant yaw rate) baseline from the brief.
- Tables: `scripts/make_tables.py`. Seeds averaged per frame before aggregation; 95% percentile bootstrap over frames
  (2000 resamples, seed 0). E2 ablation is paired per frame (LTF − TF-zero).

## FPD-Drive / CLOVER (downloaded on Great Lakes, 2026-12-04)
- CLOVER GitHub release tag `ckpt` (published 2026-05-15T04:07:25Z). No upstream hashes published; SHA256 computed by us:
  - `stage1.ckpt` (305,587,672 B): e94b139ec918e7d83ea34518b81f62bd97ecfe56cb1e7dd8db714ee32855f75a
  - `stage2.ckpt` (420,452,435 B): eb9469d4f615dee15075790d98c4a57883dc0799f4163a8800d19dd79e076b0a
  - We report `stage2` (final CLOVER after closed-loop refinement); `stage1` = intermediate multi-expert model.
- FPD-Drive `base_v1.pt`, `pro_v1.pt` and DINOv2 `model.safetensors` re-verified on Great Lakes against the same hashes.
- LiDAR: both codebases have an optional DrivoR LiDAR branch, but released configs set `lidar_pc: []`
  (FPD-Drive configs/inference/*_v1.yaml, CLOVER agent/clover.yaml). FPD-Drive checkpoints contain 0 tensors with
  "lidar" in the name (728 tensors each). => camera-only by training, like LTF; only TF-zero loses a sensor on WOD.
  CLOVER `stage1.ckpt` (467 tensors) and `stage2.ckpt` (934 tensors) also contain 0 "lidar" tensors (checked on Great Lakes).

## FPD-Drive wrapper (2026-12-04)
- `src/planners/fpd_drive.py`: release `FPDDriveModel` + `load_checkpoint` + DrivoR `DrivoRFeatureBuilder`, unchanged.
  DrivoR fork (fc6e5aa1) goes first on sys.path, so FPD-Drive runs in its own process.
- Cameras: exactly the config's sensor set at frame 3 (F0, B0, L0, R0); other mapped WOD cameras are left empty, as
  NAVSIM's SceneLoader would.
- Camera geometry: the model reads only features["image"] and features["ego_status"]
  (diffsynth/planning/fpd_planner/model.py, fpd_drive/model.py). cam_K/world_2_cam are built but unused, so the wrapper
  passes placeholder geometry. Verified: changing the placeholder values changes the output by exactly 0.0.
- Precision: CPU = FP32 (the release's own CPU path); CUDA = BF16 autocast as released. Proposal noise is seeded per
  scenario token (release behaviour); WOD frame_name is the token. Repeat runs: max diff 4e-6.
- Speed here: ~7.7 s/frame on CPU (base). E0 uses the release's own run_inference.py with SCENE_FILTER_PATH = our
  navtest_cam filter, evaluation.device override and our metric cache (config validation passes with these overrides).

## CLOVER integration (2026-12-04)
- Code: CLOVER @ 6aba8b7b, unchanged. Weights: release `ckpt`, stage2.ckpt (sha256 eb9469d4…). Backbone: DINOv2 ViT-S/14 reg4 (same file as FPD-Drive).
- Config: agent/clover.yaml (DrivoRAgent) + the exact overrides of CLOVER's scripts/eval_multi_expert_navtest.sh. That script
  uses `agent=clover`, not the stage2 agent class; DrivoRAgent.initialize() loads only `agent._drivor_model.*`
  (467 of the 934 tensors in stage2.ckpt; the other 467 are the EMA teacher copy), as the official evaluation does.
- Inputs: features["image"] (F0, B0, L0, R0, frame 3) + features["ego_status"]. cam_K / world_2_cam built but unused
  (placeholder geometry: output change 0.0). No LiDAR tensors, lidar_pc: []. Deterministic (repeat diff 0.0; no proposal noise).
- Precision: FP32 (official eval: Lightning precision 32), on CPU and GPU.
- Compatibility shim (wrapper, not a patch): timm 1.0.31 rejects "timm/<name>" model ids, so patch_timm() strips the
  prefix before timm.create_model (FPD-Drive's copy of the same encoder does removeprefix('timm/') itself).
- E0: CLOVER's run_pdm_score_multi_gpu.py via scripts/clover_launch.py (applies the shim, then runs the script unchanged),
  navtest_cam filter, our v1.1 metric cache, worker=sequential (ray not installed). CLOVER's navsim/evaluate/pdm_score.py,
  pdm_scorer.py and default_scoring_parameters.yaml are byte-identical to NAVSIM v1.1; pdm_score reads only MetricCache
  fields that exist in v1.1 caches.
- Local test (random weights saved in the release key layout): all 467 weights identical after load, 0 missing/unexpected;
  batch vs single max diff 5e-7; ~5.6 s/frame on the dev CPU.
- navtest ADE/FDE for FPD-Drive and CLOVER: computed from the exact trajectories each official evaluation scored (no
  re-inference): FPD-Drive's own trajectories.pkl; CLOVER via CLOVER_DUMP_TRAJ in clover_launch.py (read-only wrap of
  predict_step_drivor, return value unchanged). scripts/e0_ade_from_traj.py: same GT (scene.get_future_trajectory(8),
  NAVSIM v1.1, no sensors loaded) and same metric code as run_e0_ade.py; reports matched/missing token counts.
