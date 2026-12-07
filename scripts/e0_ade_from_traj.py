"""navtest ADE/FDE for planners whose navtest trajectories were saved by their own official evaluation
(FPD-Drive: trajectories.pkl from run_inference.py; CLOVER: dump from scripts/clover_launch.py). No re-inference.
Ground truth and metric code are the same as scripts/run_e0_ade.py (scene.get_future_trajectory(8), src/metrics/ade_fde).
    python scripts/e0_ade_from_traj.py --pred fpd_base=results/e0/fpd_base_trajectories.pkl --out results/e0
Writes results/e0/ade_per_token_<name>.csv. Runs in the NAVSIM v1.1 env (greatlakes/navsim_env.sh); loads no sensors.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.ade_fde import ade_fde  # noqa: E402

from navsim.common.dataloader import SceneLoader  # noqa: E402
from navsim.common.dataclasses import SensorConfig  # noqa: E402


def load_poses(path: Path) -> dict:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "predictions" in obj:  # FPD-Drive: {'predictions': [{token: Trajectory}]}
        merged = {}
        for d in obj["predictions"]:
            merged.update(d)
        obj = merged
    return {str(t): np.asarray(getattr(v, "poses", v), dtype=np.float64) for t, v in obj.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, help="name=path.pkl (repeatable)")
    ap.add_argument("--out", default="results/e0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(os.environ["OPENSCENE_DATA_ROOT"])
    sf = instantiate(OmegaConf.load(ROOT / "configs/navsim/train_test_split/scene_filter/navtest_cam.yaml"))
    loader = SceneLoader(data / "navsim_logs/test", data / "sensor_blobs/test", sf, SensorConfig.build_no_sensors())
    gt, spd = {}, {}
    for tok in loader.tokens:
        sc = loader.get_scene_from_token(tok)
        gt[tok] = np.asarray(sc.get_future_trajectory(8).poses)
        spd[tok] = float(np.linalg.norm(sc.frames[sc.scene_metadata.num_history_frames - 1].ego_status.ego_velocity))
    print(f"{len(gt)} navtest_cam tokens")
    for spec in a.pred:
        name, path = spec.split("=", 1)
        pred = load_poses(Path(path))
        common = [t for t in gt if t in pred]
        print(f"{name}: {len(pred)} predictions, {len(common)} matched, {len(gt) - len(common)} navtest_cam tokens missing")
        # plan_dist / gt_dist: 4 s endpoint distance, same definition as the WOD distance ratio (explain_gap.py)
        rows = [{"token": t, "planner": name, "speed_mps": spd[t], **ade_fde(pred[t], gt[t]),
                 "plan_dist": float(np.linalg.norm(pred[t][-1, :2])), "gt_dist": float(np.linalg.norm(gt[t][-1, :2]))}
                for t in common]
        df = pd.DataFrame(rows)
        df["ratio"] = df.plan_dist / df.gt_dist.clip(lower=1.0)
        df.to_csv(out / f"ade_per_token_{name}.csv", index=False)
        print(df[["ade_1s", "ade_2s", "ade_3s", "ade_4s", "fde_4s"]].mean().round(3).to_string())
        slope = np.polyfit(df.speed_mps, df.plan_dist / 4.0, 1)[0]
        print(f"navtest plan/human 4 s distance: median {df.ratio.median():.2f}; "
              f"slope planned speed on ego speed {slope:.2f}; max planned speed {df.plan_dist.max() / 4:.1f} m/s")


if __name__ == "__main__":
    main()
