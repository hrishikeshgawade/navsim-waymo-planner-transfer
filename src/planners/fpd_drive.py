"""FPD-Drive (release inference code, unchanged) as a Planner for WOD-E2E input.

Import side effect: puts the DrivoR NAVSIM-v1 fork (which FPD-Drive requires) first on sys.path, so `navsim` resolves to
DrivoR in this process. Run FPD-Drive in its own process (run_e1.py does: one --planners group per job).
Model reads only features["image"] (4 cams: F0, B0, L0, R0 at the current frame) and features["ego_status"];
cam_K / world_2_cam are computed by DrivoR's builder but unused, so placeholder geometry is passed (checked: output
unchanged under different placeholder values, see tests in PROGRESS.md).
On CPU it runs FP32 (the release's own CPU path, fpd_drive/inference.py); on CUDA BF16 autocast as released.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

import torch

from src.interface import Planner, PlannerInput, Trajectory


def _setup_paths(fpd_root: Path, drivor_root: Path):
    for p in (str(drivor_root), str(fpd_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    assert "navsim" not in sys.modules or str(drivor_root) in sys.modules["navsim"].__file__, \
        "navsim (v1.1) already imported in this process; run FPD-Drive in a separate process"


class FPDDrivePlanner(Planner):
    def __init__(self, variant: str, upstream: Path, ckpt_root: Path, device: str | None = None):
        fpd_root, drivor_root = upstream / "FPD-Drive", upstream / "DrivoR"
        _setup_paths(fpd_root, drivor_root)
        from omegaconf import OmegaConf
        os.environ.setdefault("BACKBONE_WEIGHTS", str(ckpt_root / "dinov2_vits14_reg4/model.safetensors"))
        os.environ["CHECKPOINT_PATH"] = str(ckpt_root / f"fpd_drive/{variant}_v1.pt")
        cfg = OmegaConf.load(fpd_root / f"configs/inference/{variant}_v1.yaml")
        OmegaConf.resolve(cfg)
        from fpd_drive.model import FPDDriveModel, load_checkpoint
        from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
        self.name = f"fpd_{variant}"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = FPDDriveModel(cfg)
        load_checkpoint(self.model, cfg.evaluation.checkpoint_path)
        self.model.to(device=self.device, dtype=self.dtype).eval()
        self.builder = DrivoRFeatureBuilder(cfg.model.config)
        mc = cfg.model.config
        self.cams = {n for n in ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0")
                     if 3 in list(mc[n])}

    @torch.inference_mode()
    def plan_batch(self, inps: List[PlannerInput]) -> List[Trajectory]:
        from src.planners.navsim_bridge import to_agent_input
        feats = [self.builder.compute_features(to_agent_input(i, use_cams=self.cams, placeholder_geometry=True))
                 for i in inps]
        batch = {k: torch.stack([f[k] for f in feats]).to(self.device) for k in feats[0]}
        batch = {k: (v.to(self.dtype) if v.is_floating_point() else v) for k, v in batch.items()}
        with torch.amp.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            poses = self.model(batch, scenario_tokens=[i.sample_id for i in inps])
        return [Trajectory(p.float().cpu().numpy()) for p in poses]

    def plan(self, inp: PlannerInput) -> Trajectory:
        return self.plan_batch([inp])[0]
