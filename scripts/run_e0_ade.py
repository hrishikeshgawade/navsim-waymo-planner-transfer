"""E0 ADE/FDE on navtest (camera subset) + driving-command sanity check. Same metric code as E1.

Runs inside the NAVSIM env (greatlakes/navsim_env.sh). Agents are built from the same Hydra agent configs used for PDMS.
    python scripts/run_e0_ade.py --agents constant_velocity_agent,ctrv_agent,ltf_agent,tf_zero_agent --out results/e0
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.ade_fde import ade_fde  # noqa: E402

import navsim  # noqa: E402
from navsim.common.dataloader import SceneLoader  # noqa: E402
from navsim.common.dataclasses import SensorConfig  # noqa: E402

NAVSIM_CFG = Path(navsim.__file__).parent / "planning/script/config/common/agent"
OURS = ROOT / "configs/navsim/agent"


def load_agent(name):
    f = OURS / f"{name}.yaml" if (OURS / f"{name}.yaml").exists() else NAVSIM_CFG / f"{name}.yaml"
    agent = instantiate(OmegaConf.load(f))
    agent.initialize()
    return agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="constant_velocity_agent,ctrv_agent,ltf_agent,tf_zero_agent")
    ap.add_argument("--out", default="results/e0")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(os.environ["OPENSCENE_DATA_ROOT"])
    sf = instantiate(OmegaConf.load(ROOT / "configs/navsim/train_test_split/scene_filter/navtest_cam.yaml"))
    agents = {n: load_agent(n) for n in a.agents.split(",")}
    sc = SensorConfig.build_all_sensors(include=[3])
    sc.lidar_pc = False  # LiDAR blobs are not downloaded (camera-only subset); no agent here reads LiDAR from disk
    loader = SceneLoader(data / "navsim_logs/test", data / "sensor_blobs/test", sf, sc)
    tokens = loader.tokens[: a.limit]
    print(f"{len(tokens)} navtest tokens with cameras", flush=True)
    rows, t0 = [], time.time()
    for i, tok in enumerate(tokens):
        scene = loader.get_scene_from_token(tok)
        ai = scene.get_agent_input()
        gt = scene.get_future_trajectory(8).poses
        cmd = int(np.argmax(ai.ego_statuses[-1].driving_command))
        base = {"token": tok, "log": scene.scene_metadata.log_name, "command_idx": cmd,
                "human_end_x": float(gt[-1, 0]), "human_end_y": float(gt[-1, 1]),
                "speed_mps": float(np.linalg.norm(ai.ego_statuses[-1].ego_velocity))}
        for n, ag in agents.items():
            pred = ag.compute_trajectory(ai).poses
            rows.append({**base, "planner": n, **ade_fde(np.asarray(pred), np.asarray(gt))})
        if i % 100 == 0:
            print(f"[{i}/{len(tokens)}] {(time.time()-t0)/(i+1):.2f} s/token", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "ade_per_token.csv", index=False)
    one = df.drop_duplicates("token")
    chk = one.groupby("command_idx").agg(n=("token", "size"), mean_end_y=("human_end_y", "mean"),
                                         left=("human_end_y", lambda y: (y > 2).mean()),
                                         right=("human_end_y", lambda y: (y < -2).mean())).round(3)
    (out / "command_check.md").write_text(
        "# Driving-command index check (navtest, human future end point; y>0 = left)\n\n"
        "Fraction of scenes whose 4 s human end point is >2 m left / right, per command index.\n\n"
        + chk.to_markdown() + "\n")
    print(chk)
    print(df.groupby("planner")[["ade_1s", "ade_2s", "ade_3s", "ade_4s", "fde_4s"]].mean().round(3))


if __name__ == "__main__":
    main()
