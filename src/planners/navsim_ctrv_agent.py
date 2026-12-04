"""Our CTRV baseline (src/planners/const_vel.py) as a NAVSIM v1.1 agent, so navtest PDMS uses the same rule as WOD."""
from __future__ import annotations

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory

from src.planners.const_vel import ctrv_rollout, wrap


class CTRVAgent(AbstractAgent):
    requires_scene = False

    def __init__(self, trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)):
        super().__init__()
        self._ts = trajectory_sampling

    def name(self) -> str:
        return "ctrv_agent"

    def initialize(self) -> None:
        pass

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig.build_no_sensors()

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        cur, prev = agent_input.ego_statuses[-1], agent_input.ego_statuses[-2]
        speed = float(np.linalg.norm(cur.ego_velocity))
        yaw_rate = float(wrap(cur.ego_pose[2] - prev.ego_pose[2]) / 0.5)  # NAVSIM history is 2 Hz
        poses = ctrv_rollout(speed, yaw_rate, n=self._ts.num_poses, dt=self._ts.interval_length)
        return Trajectory(poses.astype(np.float32), self._ts)
