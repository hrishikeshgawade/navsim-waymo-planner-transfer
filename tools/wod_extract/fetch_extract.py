"""Download WOD-E2E validation files one at a time, keep only the rater-scored frame of each run, delete the file.

Disk needed: ~3 GB free while running (one file at a time) + ~1-2 GB for what is kept.
Safe to stop and restart: finished files are remembered in <out>/_done/.

Setup (once):
    pip install -U numpy protobuf pillow pandas
    Install the Google Cloud CLI, then:  gcloud auth login   (the Google account with Waymo access)
Run:
    python fetch_extract.py --n-files 20          # first 20 validation files (a first result tonight)
    python fetch_extract.py --n-files 94          # later: all of them (resumes where it stopped)
At the end it scores the constant-velocity baseline on everything extracted so far and writes
<out>/baseline_summary.md and <out>/baseline_per_frame.csv (numbers only, safe to share with the team).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.adapters.wod_e2e import extract  # noqa: E402

BUCKET_GLOB = "gs://waymo_open_dataset_end_to_end_camera_v_1_0_0/val*"


def gcloud(*args) -> str:
    exe = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not exe:
        sys.exit("gcloud not found. Install the Google Cloud CLI and run: gcloud auth login")
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"gcloud {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r.stdout


def score_baseline(out: Path) -> None:
    import numpy as np
    import pandas as pd

    from src.adapters.wod_e2e import load_meta, load_planner_input
    from src.metrics.ade_fde import ade_fde
    from src.metrics.rfs_wrapper import rfs_batch
    from src.planners.const_vel import ConstVelPlanner

    rows, preds, prefs, scores, speeds = [], [], [], [], []
    planner = ConstVelPlanner()
    for d in sorted(p for p in out.iterdir() if (p / "meta.npz").exists()):
        m = load_meta(d)
        inp = load_planner_input(d, with_images=False)
        pred = planner.plan(inp).poses
        fut = m["future_pos"]
        row = {"frame_name": str(m["frame_name"]), "shard": str(m["shard"]), "intent": str(m["intent"]),
               "speed_mps": inp.meta["speed"]}
        if len(fut) >= 16:
            row.update(ade_fde(pred, fut[1::2][:8]))
        rows.append(row)
        preds.append(pred)
        prefs.append([np.asarray(t, float) for t in m["pref_trajs"]])
        scores.append(np.asarray(m["pref_scores"], float))
        speeds.append(inp.meta["speed"])
    if not rows:
        print("Nothing extracted yet.")
        return
    rfs = rfs_batch(preds, prefs, scores, np.array(speeds))["rater_feedback_score"]
    df = pd.DataFrame(rows)
    df["rfs"] = np.asarray(rfs, float)
    df.to_csv(out / "baseline_per_frame.csv", index=False)
    cols = [c for c in ["ade_1s", "fde_1s", "ade_2s", "fde_2s", "ade_3s", "fde_3s", "ade_4s", "fde_4s", "rfs"] if c in df]
    lines = ["# Constant-velocity baseline on WOD-E2E val (extracted so far)", "",
             f"Frames scored: {len(df)} from {df['shard'].nunique()} files. Source: baseline_per_frame.csv", "",
             "| metric | mean | median |", "|---|---|---|"]
    lines += [f"| {c} | {df[c].mean():.3f} | {df[c].median():.3f} |" for c in cols]
    lines += ["", "Intent counts: " + json.dumps(df["intent"].value_counts().to_dict())]
    (out / "baseline_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-files", type=int, default=20)
    ap.add_argument("--out", default="wod_extracted")
    ap.add_argument("--tmp", default="wod_tmp_download")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="skip the baseline scoring at the end")
    ap.add_argument("--shard", default="0/1", help="i/n: process only files with index %% n == i (for parallel jobs)")
    a = ap.parse_args()
    out, tmp = Path(a.out), Path(a.tmp)
    done_dir = out / "_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(exist_ok=True)
    if not a.score_only:
        files = sorted(x.strip() for x in gcloud("storage", "ls", BUCKET_GLOB).splitlines() if x.strip())
        si, sn = (int(x) for x in a.shard.split("/"))
        mine = [u for k, u in enumerate(files[: a.n_files]) if k % sn == si]
        print(f"{len(files)} validation files in the bucket; this job (shard {a.shard}) does {len(mine)} of the first {a.n_files}.")
        for i, url in enumerate(mine, 1):
            name = url.rsplit("/", 1)[-1]
            if (done_dir / name).exists():
                continue
            t0 = time.time()
            local = tmp / name
            gcloud("storage", "cp", url, str(local))
            n = extract(str(local), str(out))
            local.unlink()
            (done_dir / name).write_text(str(n))
            print(f"[{i}/{len(mine)}] {name}: {n} scored frames kept, {time.time()-t0:.0f} s", flush=True)
    if not a.no_score:
        score_baseline(out)


if __name__ == "__main__":
    main()
