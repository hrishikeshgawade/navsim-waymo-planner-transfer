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
