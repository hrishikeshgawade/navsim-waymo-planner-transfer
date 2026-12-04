"""E2 failure gallery: WOD-E2E frames picked by fixed, documented rules from per_frame.csv (no hand-picking).
Each panel: the front camera image (left) and a top-down view (right) with the ego past, the logged human future,
the rater-scored trajectories (grey, labelled with their score) and every planner's 4 s plan.
    python scripts/make_gallery.py --data <wod extracted dir> --runs results/e1 results/e1_fpd_base results/e1_fpd_pro \
        results/e1_clover --out results/figures/gallery
Images contain Waymo data: results/figures/gallery/ is gitignored. Keep them for the course report only
(WOD non-commercial licence); never upload them publicly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_tables import COLOR, LABEL, ORDER, base  # noqa: E402
from src.adapters.wod_e2e import camera_mapping, load_meta  # noqa: E402
from src.interface import poses_from_row  # noqa: E402

LEARNED = ["ltf", "tf_zero", "fpd_base", "fpd_pro", "clover"]


def load_runs(runs):
    pf = pd.concat([pd.read_csv(Path(r) / "per_frame.csv") for r in runs if (Path(r) / "per_frame.csv").exists()],
                   ignore_index=True).drop_duplicates(["planner", "frame_name"])
    pf = pf[pf.planner != "oracle_log"]
    pf = pf[~pf.planner.str.contains(r"_s\d+$")]  # gallery shows seed-0 plans only
    preds = {}
    for r in runs:
        for p in sorted(Path(r).glob("predictions_*.parquet")):
            for _, row in pd.read_parquet(p).iterrows():
                if row.planner in set(pf.planner):
                    preds[(row.planner, str(row.sample_id))] = poses_from_row(row.poses)
    return pf, preds


def select(pf):
    """Fixed selection rules. Returns [(frame_name, reason)], distinct frames, in rule order."""
    w = pf.pivot_table(index=["frame_name", "intent"], columns="planner", values=["ade_4s", "rfs"]).reset_index()
    ade, rfs = w["ade_4s"], w["rfs"]
    learned = [m for m in LEARNED if m in rfs]
    picks, used = [], set()

    def take(order, reason):
        for i in order:
            f = w.loc[i, "frame_name"].iloc[0] if hasattr(w.loc[i, "frame_name"], "iloc") else w.loc[i, "frame_name"]
            if f not in used:
                used.add(f); picks.append((f, reason)); return

    if "const_vel" in ade and "ltf" in ade:
        ok = ade["const_vel"] < 1.0
        gap = (ade["ltf"] - ade["const_vel"]).where(ok)
        take(gap.sort_values(ascending=False).dropna().index,
             "Largest LTF ADE@4s gap over the const.-vel. baseline among frames where the baseline is within 1 m of the human")
    if "ltf" in ade and "tf_zero" in ade:
        take((ade["tf_zero"] - ade["ltf"]).sort_values(ascending=False).dropna().index,
             "Largest TF-zero minus LTF ADE@4s (LiDAR zeroed vs no-LiDAR-trained)")
    if learned:
        take(rfs[learned].mean(axis=1).sort_values().dropna().index,
             "Lowest RFS averaged over the learned planners (" + ", ".join(LABEL[m] for m in learned) + ")")
    for intent in ("GO_LEFT", "GO_RIGHT"):
        if learned:
            m = (w["intent"] == intent)
            take(rfs[learned].mean(axis=1).where(m).sort_values().dropna().index,
                 f"Lowest learned-planner mean RFS among {intent} frames")
    return picks


def draw(frame_dir: Path, fname, reason, pf, preds, out: Path, k: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    m = load_meta(frame_dir)
    front = next((w for w, nv in camera_mapping(m).items() if nv == "CAM_F0"), None)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=170, gridspec_kw={"width_ratios": [1.55, 1]})
    if front and (frame_dir / f"{front}.jpg").exists():
        a0.imshow(Image.open(frame_dir / f"{front}.jpg"))
    a0.set_axis_off(); a0.set_title(f"front camera · intent {m['intent']}", loc="left", fontsize=9, color="#191919")
    # top-down: x forward (up), y left (left)
    for t, s in zip(m["pref_trajs"], m["pref_scores"]):
        t = np.asarray(t, float)
        a1.plot(-t[:, 1], t[:, 0], color="#9c9c9c", lw=1.2, ls="--", zorder=1)
        a1.text(-t[-1, 1], t[-1, 0], f" {float(s):g}", color="#666666", fontsize=7, va="center")
    pp, fp = np.asarray(m["past_pos"], float), np.asarray(m["future_pos"], float)
    a1.plot(-pp[:, 1], pp[:, 0], color="#666666", lw=2, zorder=2)
    a1.plot(-fp[:16, 1], fp[:16, 0], color="#191919", lw=2.5, zorder=3, label="human (logged)")
    rows = pf[pf.frame_name == fname].set_index("planner")
    names = [p for p in ORDER if p in rows.index] + sorted(set(rows.index) - set(ORDER))
    for p in names:
        if (p, fname) not in preds:
            continue
        xy = preds[(p, fname)]
        a1.plot(-xy[:, 1], xy[:, 0], "-o", ms=3, lw=1.8, color=COLOR.get(base(p), "#666666"), zorder=4,
                label=f"{LABEL.get(p, p)}  RFS {rows.loc[p, 'rfs']:.1f}, ADE {rows.loc[p, 'ade_4s']:.1f} m")
    a1.plot(0, 0, marker=(3, 0, 0), ms=10, color="#191919", zorder=5)
    a1.set_aspect("equal", adjustable="datalim"); a1.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    a1.set_xlabel("lateral (m), left ←"); a1.set_ylabel("forward (m)")
    a1.legend(frameon=False, fontsize=6.8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    a1.set_title("top-down, 4 s (grey dashed: rater trajectories + score)", loc="left", fontsize=9, color="#191919")
    fig.suptitle(f"Case {k}: {reason}", x=0.01, ha="left", fontsize=9.5, color="#191919")
    fig.tight_layout(); fig.savefig(out / f"case{k}_{fname}.png", bbox_inches="tight"); plt.close(fig)


def _end(xy):
    xy = np.asarray(xy, float)[:, :2]
    d = xy[-1] - xy[-2] if len(xy) > 1 else xy[-1]
    return float(np.linalg.norm(xy[-1])), float(xy[-1, 1]), float(np.degrees(np.arctan2(d[1], d[0])))


def diagnose(dist_ratio, plan_y, hum_y, ade4):
    """Rule-based label from numbers only (thresholds fixed here, not tuned per case)."""
    tags = []
    if dist_ratio < 0.75:
        tags.append(f"too short ({dist_ratio:.2f}x human distance)")
    elif dist_ratio > 1.25:
        tags.append(f"too long ({dist_ratio:.2f}x human distance)")
    if abs(hum_y) > 3:
        if np.sign(plan_y) != np.sign(hum_y) and abs(plan_y) > 1:
            tags.append("turns the wrong way")
        elif abs(plan_y) < 0.5 * abs(hum_y):
            tags.append(f"under-turns ({plan_y:+.1f} m vs human {hum_y:+.1f} m sideways)")
        elif abs(plan_y) > 1.5 * abs(hum_y):
            tags.append(f"over-turns ({plan_y:+.1f} m vs human {hum_y:+.1f} m sideways)")
    elif abs(plan_y) > 3:
        tags.append(f"turns ({plan_y:+.1f} m) where the human goes straight")
    if not tags:
        tags.append("close to the human" if ade4 < 1.5 else "right length and direction, but off the human path")
    return "; ".join(tags)


def analyse(m, fname, pf, preds, nav_max):
    """Numbers behind one gallery case: scene, human, raters, each planner + a rule-based diagnosis."""
    spd = float(np.linalg.norm(m["past_vel"][-1]))
    hum = np.asarray(m["future_pos"], float)[1::2][:8]
    hd, hy, hh = _end(hum)
    sc = np.asarray(m["pref_scores"], float)
    L = [f"- Ego speed {spd:.1f} m/s ({spd * 3.6:.0f} km/h)" + (f"; fastest navtest scene in our E0 subset: {nav_max:.1f} m/s" if nav_max else "") + ".",
         f"- Human, 4 s: {hd:.1f} m travelled, ends {hy:+.1f} m sideways (+ = left), heading change {hh:+.0f} deg.",
         f"- Rater trajectories: {len(sc)}, scores " + ", ".join(f"{v:g}" for v in sc) + ".", "",
         "| planner | 4 s distance (m) | x human | implied avg speed (m/s) | sideways end (m) | ADE@4s | RFS | diagnosis |",
         "|---|---|---|---|---|---|---|---|"]
    rows = pf[pf.frame_name == fname].set_index("planner")
    for p in [q for q in ORDER if q in rows.index] + sorted(set(rows.index) - set(ORDER)):
        if (p, fname) not in preds:
            continue
        d, y, _ = _end(preds[(p, fname)])
        ratio = d / max(hd, 1e-3)
        L.append(f"| {LABEL.get(p, p)} | {d:.1f} | {ratio:.2f} | {d / 4:.1f} | {y:+.1f} | {rows.loc[p, 'ade_4s']:.2f} | "
                 f"{rows.loc[p, 'rfs']:.2f} | {diagnose(ratio, y, hy, rows.loc[p, 'ade_4s'])} |")
    return L


def highspeed_check(dirs, preds, planners, thr=15.0):
    sp = {f: float(np.linalg.norm(load_meta(d)["past_vel"][-1])) for f, d in dirs.items()}
    fast = sorted(f for f, v in sp.items() if v > thr)
    L = [f"## High-speed check: 4 s plan distance on the {len(fast)} frames above {thr:g} m/s", "",
         "| planner | median (m) | max (m) | max implied speed (m/s) |", "|---|---|---|---|"]
    if not fast:
        return L[:2] + ["No frames above the threshold.", ""]
    hum = [np.linalg.norm(np.asarray(load_meta(dirs[f])["future_pos"], float)[1::2][:8][-1]) for f in fast]
    L.append(f"| human (logged) | {np.median(hum):.1f} | {np.max(hum):.1f} | {np.max(hum) / 4:.1f} |")
    for p in planners:
        d = [np.linalg.norm(preds[(p, f)][-1, :2]) for f in fast if (p, f) in preds]
        if d:
            L.append(f"| {LABEL.get(p, p)} | {np.median(d):.1f} | {np.max(d):.1f} | {np.max(d) / 4:.1f} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/figures/gallery")
    ap.add_argument("--navtest-ade", default="results/e0/ade_per_token.csv", help="for the navtest max speed (optional)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pf, preds = load_runs(a.runs)
    dirs = {str(load_meta(d)["frame_name"]): d for d in Path(a.data).iterdir() if (d / "meta.npz").exists()}
    picks = select(pf)
    nav_max = None
    if Path(a.navtest_ade).exists():
        na = pd.read_csv(a.navtest_ade)
        if "speed_mps" in na:
            nav_max = float(na.drop_duplicates("token")["speed_mps"].max())
    L = ["# E2 failure gallery (WOD-E2E val)", "", "Sources: " + ", ".join(f"`{r}/per_frame.csv`" for r in a.runs) +
         ". Frames chosen by the fixed rules in scripts/make_gallery.py (first unused frame per rule).", ""]
    for k, (f, reason) in enumerate(picks, 1):
        draw(dirs[f], f, reason, pf, preds, out, k)
        r = pf[pf.frame_name == f].set_index("planner")
        L += [f"## Case {k}: `{f}` ({r['intent'].iloc[0]})", "", f"Selection rule: {reason}.", ""]
        L += analyse(load_meta(dirs[f]), f, pf, preds, nav_max) + [""]
        print(f"case {k}: {f}  [{reason}]")
    planners = [q for q in ORDER if q in set(pf.planner)] + sorted(set(pf.planner) - set(ORDER))
    L += highspeed_check(dirs, preds, planners)
    L += ["Diagnosis rules (fixed): too short/long = 4 s distance < 0.75x / > 1.25x the human's; when the human ends > 3 m",
          "sideways, under-turns = plan's sideways end < half the human's, over-turns > 1.5x, wrong way = opposite side by > 1 m;",
          "when the human ends within 3 m sideways, a plan ending > 3 m sideways 'turns where the human goes straight'."]
    (out / "gallery.md").write_text("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
