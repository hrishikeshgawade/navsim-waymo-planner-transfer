"""CLOVER (release inference code, unchanged, commit 6aba8b7b) as a Planner for WOD-E2E input.

Import side effect: puts CLOVER's own NAVSIM-v1 copy (and its nuplan-devkit copy) first on sys.path, so `navsim`
resolves to CLOVER in this process. Run CLOVER in its own process (run_e1.py: one --planners group per job).

Config = agent/clover.yaml + the exact overrides of CLOVER's scripts/eval_multi_expert_navtest.sh (EVAL_OVERRIDES).
Weights: DrivoRAgent.initialize() loads only `agent._drivor_model.*` from the checkpoint (for stage2.ckpt this is the
student; the EMA teacher copy is ignored), exactly as the official evaluation does.
Inputs read by the model: features["image"] (cams F0, B0, L0, R0 at frame 3) and features["ego_status"]; cam_K and
world_2_cam are built but unused, so placeholder geometry is passed. FP32 (official eval: Lightning precision 32).
timm >= 1.0.20 rejects CLOVER's "timm/<name>" model ids; patch_timm() strips that prefix (FPD-Drive's copy of the
same encoder does model_name.removeprefix('timm/') itself). Same architecture, same weights file.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

import torch

from src.interface import Planner, PlannerInput, Trajectory

EVAL_OVERRIDES = dict(proposal_num=64, refiner_ls_values=0.0, one_token_per_traj=True, refiner_num_heads=1,
                      tf_d_model=256, tf_d_ffn=1024, area_pred=False, agent_pred=False, ref_num=4, noc=1, dac=1,
                      ddc=0.0, ttc=5, ep=5, comfort=2, pseudo_expert_pkl="", long_trajectory_additional_poses=2)
CAMS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0")


def patch_timm():
    import timm
    if getattr(timm.create_model, "_rob535", False):
        return
    orig = timm.create_model

    def create_model(name, *a, **k):
        return orig(name.removeprefix("timm/") if isinstance(name, str) else name, *a, **k)
    create_model._rob535 = True
    timm.create_model = create_model


def setup_paths(clover_root: Path):
    for p in (str(clover_root / "nuplan-devkit"), str(clover_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    assert "navsim" not in sys.modules or str(clover_root) in sys.modules["navsim"].__file__, \
        "navsim (v1.1) already imported in this process; run CLOVER in a separate process"


def build_cfg(clover_root: Path, checkpoint: Path):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(clover_root / "navsim/planning/script/config/common/agent/clover.yaml")
    for k, v in EVAL_OVERRIDES.items():
        cfg.config[k] = v
    cfg.config.image_backbone.focus_front_cam = False
    cfg.checkpoint_path = str(checkpoint)
    return cfg


class CloverPlanner(Planner):
    def __init__(self, upstream: Path, ckpt_root: Path, stage: str = "stage2", device: str | None = None):
        root = upstream / "CLOVER"
        setup_paths(root)
        patch_timm()
        os.environ.setdefault("CLOVER_IMAGE_BACKBONE_WEIGHTS", str(ckpt_root / "dinov2_vits14_reg4/model.safetensors"))
        os.environ.setdefault("NAVSIM_EXP_ROOT", str(Path.cwd()))
        if device:
            os.environ["DRIVOR_EVAL_DEVICE"] = device
        from hydra.utils import instantiate
        cfg = build_cfg(root, ckpt_root / f"clover/{stage}.ckpt")
        self.name = "clover" if stage == "stage2" else f"clover_{stage}"
        self.agent = instantiate(cfg)
        self.agent.initialize()  # logs loaded / skipped parameter counts
        self.agent.eval()
        self.device = self.agent._inference_device
        self.builder = self.agent.get_feature_builders()[0]
        self.cams = {n for n in CAMS if 3 in list(cfg.config[n])}

    @torch.inference_mode()
    def plan_batch(self, inps: List[PlannerInput]) -> List[Trajectory]:
        from src.planners.navsim_bridge import to_agent_input
        feats = [self.builder.compute_features(to_agent_input(i, use_cams=self.cams, placeholder_geometry=True))
                 for i in inps]
        batch = {k: torch.stack([f[k] for f in feats]).float().to(self.device) for k in feats[0]}
        poses = self.agent.forward(batch)["trajectory"]
        return [Trajectory(p.float().cpu().numpy()) for p in poses]

    def plan(self, inp: PlannerInput) -> Trajectory:
        return self.plan_batch([inp])[0]
