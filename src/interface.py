"""Common planner interface shared by all datasets and planners.

PlannerInput mirrors NAVSIM v1.1 `AgentInput` (navsim/common/dataclasses.py) so that
NAVSIM-native wrappers can convert it 1:1, and the WOD-E2E adapter only has to fill it.
No LiDAR field on purpose: this project never loads LiDAR.

Conventions (NAVSIM): ego frame, origin at rear axle, x forward, y left, heading in rad,
counter-clockwise positive. Output trajectory = 8 poses at 0.5 s over 4 s.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

NAVSIM_CAMERAS = ["CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2", "CAM_B0"]
NUM_POSES = 8
DT = 0.5  # s between output poses
HORIZON_S = NUM_POSES * DT
HISTORY_DT = 0.5  # NAVSIM v1 history step (2 Hz); 4 frames incl. current


@dataclass
class Camera:
    image: Optional[np.ndarray] = None  # HxWx3 uint8 RGB
    intrinsics: Optional[np.ndarray] = None  # 3x3
    sensor2lidar_rotation: Optional[np.ndarray] = None  # 3x3 (NAVSIM naming)
    sensor2lidar_translation: Optional[np.ndarray] = None  # 3


@dataclass
class EgoState:
    pose: np.ndarray  # (3,) x, y, heading in the CURRENT ego frame
    velocity: np.ndarray  # (2,) vx, vy in own ego frame [m/s]
    acceleration: np.ndarray  # (2,) ax, ay in own ego frame [m/s^2]
    driving_command: np.ndarray  # (4,) one-hot, NAVSIM index order (verify, see METHODS_NOTES)


@dataclass
class PlannerInput:
    dataset: str
    sample_id: str
    ego_history: List[EgoState]  # oldest -> current, HISTORY_DT apart; last = current
    cameras: Dict[str, Camera] = field(default_factory=dict)  # keyed by NAVSIM_CAMERAS (current frame)
    meta: Dict = field(default_factory=dict)  # free-form (scenario cluster, speed, ...)

    @property
    def current(self) -> EgoState:
        return self.ego_history[-1]


@dataclass
class Trajectory:
    poses: np.ndarray  # (8, 3) x, y, heading at t = 0.5 .. 4.0 s

    def __post_init__(self):
        self.poses = np.asarray(self.poses, dtype=np.float64)
        assert self.poses.shape == (NUM_POSES, 3), self.poses.shape


class Planner:
    name: str = "base"

    def plan(self, inp: PlannerInput) -> Trajectory:
        raise NotImplementedError

    def plan_batch(self, inps: List[PlannerInput]) -> List[Trajectory]:
        return [self.plan(i) for i in inps]


def predictions_to_frame(dataset: str, planner: str, ids: List[str], trajs: List[Trajectory]):
    """Rows for the predictions parquet: dataset, sample_id, planner, poses[8x3] (flattened list)."""
    import pandas as pd

    return pd.DataFrame(
        {
            "dataset": dataset,
            "sample_id": ids,
            "planner": planner,
            "poses": [t.poses.reshape(-1).tolist() for t in trajs],
        }
    )


def poses_from_row(flat) -> np.ndarray:
    return np.asarray(flat, dtype=np.float64).reshape(NUM_POSES, 3)
