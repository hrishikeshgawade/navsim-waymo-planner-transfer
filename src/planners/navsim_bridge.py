"""PlannerInput (our common format) -> NAVSIM v1.1 AgentInput, plus a generic Planner wrapper around NAVSIM agents."""
from __future__ import annotations

from typing import List

import numpy as np
import torch

from navsim.common.dataclasses import AgentInput, Camera as NCamera, Cameras, EgoStatus, Lidar

from src.interface import NAVSIM_CAMERAS, Planner, PlannerInput, Trajectory


def to_agent_input(inp: PlannerInput, use_cams=None, placeholder_geometry: bool = False) -> AgentInput:
    """use_cams: NAVSIM camera names the agent's sensor config loads at the current frame (others left empty, as
    NAVSIM's SceneLoader would). placeholder_geometry: fill intrinsics = I3 and sensor2lidar = identity for agents whose
    feature builder computes camera geometry but whose model never reads it (DrivoR/FPD-Drive; see METHODS_NOTES)."""
    statuses = [
        EgoStatus(ego_pose=np.asarray(e.pose, np.float64), ego_velocity=np.asarray(e.velocity, np.float32),
                  ego_acceleration=np.asarray(e.acceleration, np.float32),
                  driving_command=np.asarray(e.driving_command, np.int64), in_global_frame=False)
        for e in inp.ego_history
    ]
    cams = {}
    for name in NAVSIM_CAMERAS:
        c = inp.cameras.get(name)
        if c is None or (use_cams is not None and name.lower() not in use_cams):
            cams[name.lower()] = NCamera()
            continue
        if placeholder_geometry:
            cams[name.lower()] = NCamera(image=c.image, intrinsics=np.eye(3), sensor2lidar_rotation=np.eye(3),
                                         sensor2lidar_translation=np.zeros(3))
        else:
            cams[name.lower()] = NCamera(image=c.image, intrinsics=c.intrinsics)
    cameras = Cameras(**cams)
    # Only the current frame carries images (TransFuser/LTF read cameras[-1] only); earlier frames are empty.
    empty = Cameras(**{n.lower(): NCamera() for n in NAVSIM_CAMERAS})
    cam_list = [empty] * (len(statuses) - 1) + [cameras]
    return AgentInput(ego_statuses=statuses, cameras=cam_list, lidars=[Lidar() for _ in statuses])


class NavsimAgentPlanner(Planner):
    """Runs any initialized NAVSIM agent through its own feature builders (no reimplementation)."""

    def __init__(self, agent, name: str):
        self.agent = agent
        self.name = name

    @torch.no_grad()
    def plan_batch(self, inps: List[PlannerInput]) -> List[Trajectory]:
        feats = []
        for inp in inps:
            ai = to_agent_input(inp)
            f = {}
            for b in self.agent.get_feature_builders():
                f.update(b.compute_features(ai))
            feats.append(f)
        batch = {k: torch.stack([f[k] for f in feats]) for k in feats[0]}
        out = self.agent.forward_batch(batch) if hasattr(self.agent, "forward_batch") else self.agent.forward(batch)["trajectory"]
        return [Trajectory(p.numpy()) for p in out]

    def plan(self, inp: PlannerInput) -> Trajectory:
        return self.plan_batch([inp])[0]
