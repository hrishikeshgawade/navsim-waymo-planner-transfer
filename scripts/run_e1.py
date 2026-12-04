"""E1: run planners on extracted WOD-E2E frames (output of tools/wod_extract) and score them.

    python scripts/run_e1.py --data wod_extracted --ckpt-root <checkpoints> --planners const_vel,ltf,tf_zero --out results/e1

Writes (numbers only, no images):
  <out>/predictions_<planner>.parquet   predicted 8x3 poses per frame
  <out>/per_frame.csv                   ADE/FDE@1-4s + RFS per (planner, frame)
  <out>/e1_summary.md                   means/medians per planner, plus per-intent breakdown
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapters.wod_e2e import load_meta, load_planner_input  # noqa: E402
from src.interface import Trajectory, predictions_to_frame  # noqa: E402
from src.metrics.ade_fde import ade_fde  # noqa: E402
from src.metrics.rfs_wrapper import rfs_batch  # noqa: E402

# name -> (checkpoint, latent). Seed 0 has no suffix; ltf_s1 / tf_zero_s2 etc. use seed_1 / seed_2 checkpoints.
CKPT = {"ltf": ("ltf/ltf_seed_{s}.ckpt", True), "tf_zero": ("transfuser/transfuser_seed_{s}.ckpt", False)}



class OracleLogPlanner:
    """Sanity check only: returns the logged human future (WOD 4 Hz -> 0.5 s), heading from motion. Expected: ADE 0 and
    RFS near the best rater score. Never a reported planner."""
    name = "oracle_log"

    def plan_batch(self, inps):
        out = []
        for inp in inps:
            xy = np.asarray(inp.meta["future_pos"])[1::2][:8]
            d = np.diff(np.vstack([[0.0, 0.0], xy]), axis=0)
            h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            out.append(Trajectory(np.column_stack([xy, h])))
        return out


def build_planner(name: str, ckpt_root: Path):
    if name == "oracle_log":
        return OracleLogPlanner(), False
    if name == "const_vel":
        from src.planners.const_vel import ConstVelPlanner
        return ConstVelPlanner(), False
    if name == "const_vel_straight":
        from src.planners.const_vel import StraightConstVelPlanner
        return StraightConstVelPlanner(), False
    if name in ("fpd_base", "fpd_pro"):
        from src.planners.fpd_drive import FPDDrivePlanner
        up = Path(os.environ.get("UPSTREAM_ROOT", Path.home() / "rob535/upstream"))
        return FPDDrivePlanner(name.split("_")[1], up, ckpt_root.parent if ckpt_root.name == "navsim_baselines" else ckpt_root), True
    if name in ("clover", "clover_stage1"):
        from src.planners.clover import CloverPlanner
        up = Path(os.environ.get("UPSTREAM_ROOT", Path.home() / "rob535/upstream"))
        root = ckpt_root.parent if ckpt_root.name == "navsim_baselines" else ckpt_root
        return CloverPlanner(up, root, stage="stage1" if name == "clover_stage1" else "stage2"), True
    import torch
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from src.planners.navsim_bridge import NavsimAgentPlanner
    from src.planners.navsim_tf import TransfuserNoLidarAgent
    import re
    m = re.fullmatch(r"(ltf|tf_zero)(?:_s(\d+))?", name)
    rel, latent = CKPT[m.group(1)]
    rel = rel.format(s=m.group(2) or 0)
    cfg = TransfuserConfig(trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5), latent=latent)
    agent = TransfuserNoLidarAgent(config=cfg, lr=1e-4, checkpoint_path=str(ckpt_root / rel))
    agent.initialize()
    agent.eval()
    if torch.cuda.is_available():
        agent.cuda()
    return NavsimAgentPlanner(agent, name), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-root", default="checkpoints")
    ap.add_argument("--planners", default="const_vel,ltf,tf_zero")
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p for p in Path(a.data).iterdir() if (p / "meta.npz").exists())[: a.limit]
    metas = [load_meta(d) for d in dirs]
    print(f"{len(dirs)} rated frames")
    rows = []
    for pname in a.planners.split(","):
        planner, needs_img = build_planner(pname, Path(a.ckpt_root))
        t0, preds = time.time(), []
        for i in range(0, len(dirs), a.batch):
            inps = [load_planner_input(d, with_images=needs_img) for d in dirs[i:i + a.batch]]
            preds += [t.poses for t in planner.plan_batch(inps)]
        dt = (time.time() - t0) / max(len(dirs), 1)
        ids = [str(m["frame_name"]) for m in metas]
        predictions_to_frame("wod_e2e_val", pname, ids, [Trajectory(p) for p in preds]).to_parquet(out / f"predictions_{pname}.parquet")
        speeds = np.array([float(np.linalg.norm(m["past_vel"][-1])) for m in metas])
        rfs = rfs_batch(preds, [[np.asarray(t, float) for t in m["pref_trajs"]] for m in metas],
                        [np.asarray(m["pref_scores"], float) for m in metas], speeds)["rater_feedback_score"]
        for m, p, r in zip(metas, preds, np.asarray(rfs, float)):
            row = {"planner": pname, "frame_name": str(m["frame_name"]), "intent": str(m["intent"]), "rfs": r}
            if len(m["future_pos"]) >= 16:
                row.update(ade_fde(p, m["future_pos"][1::2][:8]))
            rows.append(row)
        print(f"{pname}: {dt:.3f} s/frame", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_frame.csv", index=False)
    cols = [c for c in ["ade_1s", "ade_2s", "ade_3s", "ade_4s", "fde_4s", "rfs"] if c in df]
    g = df.groupby("planner")[cols]
    lines = ["# E1 on WOD-E2E val (rated frames extracted so far)", "", f"Frames: {len(dirs)}. Source: per_frame.csv", "",
             "## Mean", "", g.mean().round(3).to_markdown(), "", "## Median", "", g.median().round(3).to_markdown(), "",
             "## RFS by intent (mean, n)", "",
             df.groupby(["intent", "planner"])["rfs"].agg(["mean", "count"]).round(3).unstack("planner").to_markdown()]
    (out / "e1_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
