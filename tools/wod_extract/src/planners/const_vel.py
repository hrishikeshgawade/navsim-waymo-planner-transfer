"""Baseline: constant velocity + constant yaw rate, extrapolated from the ego state.

Speed = |current velocity|. Yaw rate = heading change between the last two history poses
divided by their time step (0 if only one history frame). Integrated at 0.05 s, sampled at
0.5 s. Pure function of PlannerInput, so it runs identically on NAVSIM and WOD-E2E.
"""
from __future__ import annotations

import numpy as np

from src.interface import DT, HISTORY_DT, NUM_POSES, Planner, PlannerInput, Trajectory


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ctrv_rollout(speed: float, yaw_rate: float, n: int = NUM_POSES, dt: float = DT,
                 x0=0.0, y0=0.0, h0=0.0, substeps: int = 10) -> np.ndarray:
    out = np.zeros((n, 3))
    x, y, h = x0, y0, h0
    sdt = dt / substeps
    for i in range(n):
        for _ in range(substeps):
            x += speed * np.cos(h) * sdt
            y += speed * np.sin(h) * sdt
            h += yaw_rate * sdt
        out[i] = (x, y, wrap(h))
    return out


class ConstVelPlanner(Planner):
    name = "const_vel"

    def __init__(self, history_dt: float = HISTORY_DT):
        self.history_dt = history_dt

    def plan(self, inp: PlannerInput) -> Trajectory:
        cur = inp.current
        speed = float(np.linalg.norm(cur.velocity))
        yaw_rate = 0.0
        if len(inp.ego_history) >= 2:
            dh = wrap(cur.pose[2] - inp.ego_history[-2].pose[2])
            yaw_rate = float(dh / self.history_dt)
        return Trajectory(ctrv_rollout(speed, yaw_rate))
