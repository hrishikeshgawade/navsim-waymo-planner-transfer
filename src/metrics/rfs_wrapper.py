"""RFS via the official Waymo implementation (waymo_open_dataset/metrics/python/rater_feedback_utils.py, numpy-only).

Our planners output 8 poses at 0.5 s (4 s). RFS needs 20 points at 4 Hz (5 s), checked at 3 s and 5 s.
We (1) linearly interpolate to 4 Hz over (0, 4] s with the origin as t=0, and (2) extrapolate 4-5 s with
constant velocity + constant yaw rate estimated from the last two predicted poses. Limitation logged in METHODS_NOTES.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

WOD_SRC = os.environ.get("WOD_SRC", "/home/user/upstream/waymo-open-dataset/src")
if WOD_SRC not in sys.path:
    sys.path.insert(0, WOD_SRC)
from waymo_open_dataset.metrics.python import rater_feedback_utils  # noqa: E402

from src.planners.const_vel import ctrv_rollout, wrap  # noqa: E402


def to_wod_5s(poses: np.ndarray) -> np.ndarray:
    """(8,3) at 0.5 s -> (20,2) at 0.25 s over (0, 5] s."""
    t_src = np.concatenate([[0.0], np.arange(1, 9) * 0.5])
    xy = np.vstack([[0.0, 0.0], poses[:, :2]])
    t4 = np.arange(1, 17) * 0.25
    first = np.stack([np.interp(t4, t_src, xy[:, 0]), np.interp(t4, t_src, xy[:, 1])], -1)
    d = poses[-1, :2] - poses[-2, :2]
    speed = float(np.linalg.norm(d) / 0.5)
    yaw_rate = float(wrap(poses[-1, 2] - poses[-2, 2]) / 0.5)
    ext = ctrv_rollout(speed, yaw_rate, n=4, dt=0.25, x0=poses[-1, 0], y0=poses[-1, 1], h0=poses[-1, 2])
    return np.vstack([first, ext[:, :2]])


def rfs_batch(pred_poses: List[np.ndarray], pref_trajs: List[List[np.ndarray]],
              pref_scores: List[np.ndarray], init_speed: np.ndarray) -> Dict[str, np.ndarray]:
    inf = np.stack([to_wod_5s(p) for p in pred_poses])[:, None]  # [B,1,20,2]
    probs = np.ones((len(pred_poses), 1))
    out = rater_feedback_utils.get_rater_feedback_score(
        inf, probs, [list(t) for t in pref_trajs], [np.asarray(s, float) for s in pref_scores],
        np.asarray(init_speed, float))
    return out
