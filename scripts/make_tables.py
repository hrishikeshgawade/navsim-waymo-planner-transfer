"""per_frame.csv (from run_e1.py) -> final tables + figures. Every number comes from that CSV.

    python scripts/make_tables.py --csv results/e1/per_frame.csv results/e1_fpd_*/per_frame.csv results/e1_clover/per_frame.csv --out results

Planner names: const_vel, const_vel_straight, ltf, tf_zero, fpd_base, fpd_pro, clover; extra seeds as ltf_s1, tf_zero_s2, ...
(seed 0 has no suffix). Seeds of one model are averaged per frame first, then aggregated.
CIs: 95% percentile bootstrap over frames (2000 resamples, fixed seed 0).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["const_vel_straight", "const_vel", "ltf", "tf_zero", "fpd_base", "fpd_pro", "clover"]
LABEL = {"const_vel_straight": "Const. vel. (straight)", "const_vel": "Const. vel. + yaw rate",
         "ltf": "LTF", "tf_zero": "TF-zero", "fpd_base": "FPD-Drive base", "fpd_pro": "FPD-Drive pro",
         "clover": "CLOVER"}
COLOR = {"const_vel_straight": "#257de0", "const_vel": "#f47230", "ltf": "#00b894", "tf_zero": "#f2a600",
         "fpd_base": "#ee7fac", "fpd_pro": "#6a4ce2", "clover": "#008a17"}  # validated categorical slots, fixed per planner
METRICS = ["ade_1s", "ade_2s", "ade_3s", "ade_4s", "fde_4s", "rfs"]
RNG = np.random.default_rng(0)


def base(p):
    return re.sub(r"_s\d+$", "", p)


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(m, lo, hi):
    return f"{m:.3f}" if not np.isfinite(lo) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, nargs="+", help="one or more per_frame.csv (e1, e1_fpd_*, e1_clover)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    tdir, fdir = Path(a.out) / "tables", Path(a.out) / "figures"
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    parts = [pd.read_csv(c) for c in a.csv]
    raw = pd.concat(parts, ignore_index=True).drop_duplicates(["planner", "frame_name"], keep="first")
    a.csv = ", ".join(a.csv)
    raw = raw[raw["planner"] != "oracle_log"]  # sanity check only, reported separately (sanity_checks.md)
    raw["model"] = raw["planner"].map(base)
    mets = [m for m in METRICS if m in raw]
    seeds = raw.groupby("model")["planner"].nunique().to_dict()
    # seed-averaged per frame
    df = raw.groupby(["model", "frame_name", "intent"], as_index=False)[mets].mean()
    models = [m for m in ORDER if m in set(df["model"])] + sorted(set(df["model"]) - set(ORDER))
    src = f"Source: `{a.csv}` ({len(raw)} rows, {df['frame_name'].nunique()} frames)."

    # E1 main table
    L = ["# E1: NAVSIM-trained planners on WOD-E2E val (zero-shot)", "", src,
         "Mean [95% bootstrap CI over frames]. ADE/FDE in metres (lower is better); RFS 0-10 (higher is better).", "",
         "| planner | seeds | n | " + " | ".join(mets) + " |", "|---|---|---|" + "---|" * len(mets)]
    for m in models:
        d = df[df.model == m]
        L.append(f"| {LABEL.get(m, m)} | {seeds[m]} | {len(d)} | " +
                 " | ".join(fmt(d[c].mean(), *boot_ci(d[c])) for c in mets) + " |")
    if any(seeds[m] > 1 for m in models):
        L += ["", "## Seed spread (mean over frames, per seed)", "", "| planner | " + " | ".join(mets) + " |",
              "|---|" + "---|" * len(mets)]
        for p in sorted(raw.planner.unique(), key=lambda p: (ORDER.index(base(p)) if base(p) in ORDER else 99, p)):
            d = raw[raw.planner == p]
            L.append(f"| {p} | " + " | ".join(f"{d[c].mean():.3f}" for c in mets) + " |")
    (tdir / "e1_main.md").write_text("\n".join(L) + "\n")

    # By intent
    L = ["# E1 by driving intent (RFS mean, ADE@4s mean, n)", "", src, "",
         "| intent | " + " | ".join(LABEL.get(m, m) for m in models) + " |", "|---|" + "---|" * len(models)]
    for it, g in df.groupby("intent"):
        cells = []
        for m in models:
            d = g[g.model == m]
            ade = f"{d['ade_4s'].mean():.2f}" if "ade_4s" in d else "-"
            cells.append(f"RFS {d['rfs'].mean():.2f} / ADE4 {ade} (n={len(d)})")
        L.append(f"| {it} | " + " | ".join(cells) + " |")
    (tdir / "e1_by_intent.md").write_text("\n".join(L) + "\n")

    # E2 LiDAR ablation: paired LTF vs TF-zero
    if {"ltf", "tf_zero"} <= set(models):
        w = df.pivot_table(index="frame_name", columns="model", values=mets)
        L = ["# E2: LiDAR ablation, LTF vs TF-zero (paired, same frames)", "", src,
             "LTF = TransFuser trained without LiDAR (learned latent). TF-zero = TransFuser trained WITH LiDAR, "
             "LiDAR BEV zeroed at test time (WOD-E2E has no LiDAR).",
             f"Seeds averaged per frame: LTF {seeds['ltf']}, TF-zero {seeds['tf_zero']}.", "",
             "| metric | LTF | TF-zero | LTF - TF-zero [95% CI] | frames where LTF better |", "|---|---|---|---|---|"]
        for c in mets:
            a_, b_ = w[(c, "ltf")], w[(c, "tf_zero")]
            ok = a_.notna() & b_.notna()
            diff = (a_ - b_)[ok]
            lo, hi = boot_ci(diff)
            better = (diff > 0) if c == "rfs" else (diff < 0)
            L.append(f"| {c} | {a_[ok].mean():.3f} | {b_[ok].mean():.3f} | {fmt(diff.mean(), lo, hi)} | "
                     f"{better.mean()*100:.0f}% of {ok.sum()} |")
        L += ["", "A CI that excludes 0 means the difference is unlikely to be sampling noise over frames."]
        if seeds["ltf"] > 1 or seeds["tf_zero"] > 1:
            L.append("Compare the difference with the seed spread in e1_main.md: a gap smaller than that spread is not a model difference.")
        (tdir / "e2_lidar_ablation.md").write_text("\n".join(L) + "\n")

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True})
    # RFS per planner (dot + CI, labelled)
    fig, ax = plt.subplots(figsize=(5.2, 0.55 * len(models) + 1.0), dpi=200)
    for i, m in enumerate(models):
        x = df[df.model == m]["rfs"]
        lo, hi = boot_ci(x)
        ax.plot([lo, hi], [i, i], color=COLOR.get(m, "#666666"), lw=2, solid_capstyle="round")
        ax.plot(x.mean(), i, "o", ms=8, color=COLOR.get(m, "#666666"), mec="white", mew=2)
        ax.text(hi + 0.08, i, f"{x.mean():.2f}", va="center", color="#191919", fontsize=9)
    ax.set_yticks(range(len(models)), [LABEL.get(m, m) for m in models])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("RFS (0–10, higher is better): mean and 95% CI")
    ax.set_title(f"WOD-E2E val, {df['frame_name'].nunique()} rated frames", loc="left", fontsize=10, color="#191919")
    fig.tight_layout(); fig.savefig(fdir / "e1_rfs.png"); plt.close(fig)
    # ADE vs horizon
    hz = [c for c in ["ade_1s", "ade_2s", "ade_3s", "ade_4s"] if c in df]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    for m in models:
        y = [df[df.model == m][c].mean() for c in hz]
        ax.plot(range(1, len(hz) + 1), y, "-o", lw=2, ms=6, color=COLOR.get(m, "#666666"), mec="white", mew=1.5,
                label=LABEL.get(m, m))
    ax.set_xticks(range(1, len(hz) + 1), [f"{i} s" for i in range(1, len(hz) + 1)])
    ax.set_xlabel("Prediction horizon"); ax.set_ylabel("ADE (m), lower is better")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Average displacement error vs horizon on WOD-E2E val", loc="left", fontsize=10, color="#191919")
    fig.tight_layout(); fig.savefig(fdir / "e1_ade_horizon.png"); plt.close(fig)
    print("wrote", *sorted(str(p) for p in list(tdir.glob("*.md")) + list(fdir.glob("e1_*.png"))), sep="\n  ")


if __name__ == "__main__":
    main()
