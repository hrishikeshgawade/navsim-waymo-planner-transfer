"""LTF and TF-zero wrappers around NAVSIM v1.1's TransfuserAgent (no upstream edits).

Why a wrapper is needed for BOTH variants: at v1.1 `TransfuserAgent.get_sensor_config()` loads
all sensors incl. `lidar_pc` at frame 3 (fails with no LiDAR on disk), and
`TransfuserFeatureBuilder.compute_features()` always calls `_get_lidar_feature()` (crashes on an
empty Lidar), even when `config.latent=True`.

What we do:
  * sensor config: same cameras as upstream (frame 3 only), `lidar_pc=False` -> no LiDAR file read.
  * feature builder: upstream builder for camera + status; `features["lidar_feature"]` is replaced
    by an all-zero float32 tensor with exactly the shape upstream would produce:
    (2 if use_ground_plane else 1) x n_x_bins x n_y_bins  (256 x 256 with default config).
    This is equivalent to "zero the LiDAR BEV after the feature builder, before the model".
  * TF-zero  = latent=False + transfuser_seed_0.ckpt  -> model consumes the zeros.
  * LTF      = latent=True  + ltf_seed_0.ckpt         -> backbone ignores lidar_feature and uses its
                                                         learned latent (transfuser_backbone.py L150-154).
"""
from __future__ import annotations

from typing import Dict, List

import torch

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder
from navsim.common.dataclasses import AgentInput, SensorConfig

ZEROED_TENSOR_KEY = "lidar_feature"


def zero_lidar_shape(cfg) -> tuple:
    c = (2 if cfg.use_ground_plane else 1) * cfg.lidar_seq_len
    nx = int((cfg.lidar_max_x - cfg.lidar_min_x) * int(cfg.pixels_per_meter))
    ny = int((cfg.lidar_max_y - cfg.lidar_min_y) * int(cfg.pixels_per_meter))
    return (c, nx, ny)


class ZeroLidarFeatureBuilder(TransfuserFeatureBuilder):
    def get_unique_name(self) -> str:
        return "transfuser_feature_zero_lidar"

    def _get_lidar_feature(self, agent_input: AgentInput) -> torch.Tensor:  # noqa: ARG002
        return torch.zeros(zero_lidar_shape(self._config), dtype=torch.float32)


class TransfuserNoLidarAgent(TransfuserAgent):
    """Use with config.latent=False (TF-zero) or config.latent=True (LTF)."""

    def name(self) -> str:
        return "LTF" if self._config.latent else "TF_zero"

    def get_sensor_config(self) -> SensorConfig:
        sc = SensorConfig.build_all_sensors(include=[3])
        sc.lidar_pc = False
        return sc

    def get_feature_builders(self) -> List[TransfuserFeatureBuilder]:
        return [ZeroLidarFeatureBuilder(config=self._config)]

    @torch.no_grad()
    def forward_batch(self, features: Dict[str, torch.Tensor], amp: bool = True) -> torch.Tensor:
        """Batched inference for the WOD-E2E path. Returns (B, 8, 3) poses."""
        dev = next(self.parameters()).device
        features = {k: v.to(dev) for k, v in features.items()}
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            out = self.forward(features)
        return out["trajectory"].float().cpu()
