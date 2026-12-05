"""E2 "why does navtest performance not transfer to WOD-E2E?": tests over all rated WOD frames.

Each section tests one candidate explanation with numbers from our own runs (no retraining, so these are
consistent-with / not-consistent-with tests, not causal proof):
  A. Speed coverage   - how much of WOD lies above the fastest navtest scene we evaluated.
  B. Speed cap        - does each planner's planned speed follow ego speed, and where does it stop?
  C. In/out of range  - does the learned planners' RFS gap to the baseline exist even inside navtest's speed range?
                        (if yes, speed alone does not explain the gap; something else, e.g. cameras, also shifts)
  D. Error type       - is the 4 s endpoint error mostly along the human's path (how far) or across it (which way)?
  E. Turns            - on frames where the human ends > 3 m sideways, what fraction of that turn does each plan make?

    python scripts/explain_gap.py --data <wod extracted dir> \
        --runs results/e1 results/e1_fpd_base results/e1_fpd_pro results/e1_clover \
        --navtest-ade results/e0/ade_per_token.csv --out results/tables

Writes <out>/e2_why.md (aggregates only, safe to share) and results/raw/why_per_frame.parquet (per-frame geometry
derived from the logged WOD trajectories: gitignored, keep private).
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
from make_gallery import LEARNED, load_runs  # noqa: E402
from make_tables import LABEL, ORDER  # noqa: E402
from src.adapters.wod_e2e import load_meta  # noqa: E402

BASE = "const_vel"
H = 4.0  # seconds
N_BOOT, SEED = 2000, 0


def geometry(dirs, pf, preds):
    """One row per (planner, frame): ego speed, human/plan 4 s endpoint, along/across-track endpoint error."""
    rows = []
    for f in sorted(set(pf.frame_name)):
        if f not in dirs:
            continue
        m = load_meta(dirs[f])
        spd = float(np.linalg.norm(m["past_vel"][-1]))
        hum = np.asarray(m["future_pos"], float)[1::2][:8, :2]
        hd, hy = float(np.linalg.norm(hum[-1])), float(hum[-1, 1])
        d = hum[-1] - hum[-2]
        u = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-3 else np.array([1.0, 0.0])  # human's final heading
        n = np.array([-u[1], u[0]])
        for p in set(pf.planner):
            if (p, f) not in preds:
                continue
            xy = np.asarray(preds[(p, f)], float)[:8, :2]
            e = xy[-1] - hum[-1]
            rows.append({"planner": p, "frame_name": f, "speed": spd, "hum_dist": hd, "hum_y": hy,
                         "plan_dist": float(np.linalg.norm(xy[-1])), "plan_y": float(xy[-1, 1]),
                         "err_along": float(e @ u), "err_across": float(e @ n)})
    g = pd.DataFrame(rows)
    g["plan_speed"] = g.plan_dist / H
    g["ratio"] = g.plan_dist / g.hum_dist.clip(lower=1.0)  # humans that barely move: ratio vs >= 1 m
    return g.merge(pf[["planner", "frame_name", "ade_4s", "rfs"]], on=["planner", "frame_name"], how="left")


def paired_ci(a, b, rng):
    """Mean of a - b over the same frames, with a 95% bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2:
        return float(d.mean()) if len(d) else np.nan, np.nan, np.nan
    bs = rng.choice(d, (N_BOOT, len(d))).mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt_ci(t):
    m, lo, hi = t
    return "-" if np.isnan(m) else (f"{m:+.2f}" if np.isnan(lo) else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--navtest-ade", default="results/e0/ade_per_token.csv")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--raw", default="results/raw/why_per_frame.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    pf, preds = load_runs(a.runs)
    dirs = {str(load_meta(d)["frame_name"]): d for d in Path(a.data).iterdir() if (d / "meta.npz").exists()}
    g = geometry(dirs, pf, preds)
    Path(a.raw).parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(a.raw, index=False)
    planners = [p for p in ORDER if p in set(g.planner)] + sorted(set(g.planner) - set(ORDER))
    learned = [p for p in planners if p in LEARNED]
    lab = lambda p: LABEL.get(p, p)  # noqa: E731
    fr = g.drop_duplicates("frame_name")

    nav = None
    if Path(a.navtest_ade).exists():
        na = pd.read_csv(a.navtest_ade)
        if "speed_mps" in na:
            nav = na.drop_duplicates("token")["speed_mps"].astype(float)
    nav_max = float(nav.max()) if nav is not None else 15.0

    L = ["# E2: why navtest results do not transfer to WOD-E2E", "",
         f"Sources: {', '.join(f'`{r}/per_frame.csv`' for r in a.runs)}, WOD frame metadata, "
         f"`{a.navtest_ade}`. {fr.shape[0]} WOD frames. Tests of candidate explanations, not causal proof "
         "(no planner was retrained). Generated by `scripts/explain_gap.py`.", ""]

    # A. speed coverage
    L += ["## A. Speed coverage", "", "| set | n | median (m/s) | 95th pct | max | share above navtest max |",
          "|---|---|---|---|---|---|"]
    if nav is not None:
        L.append(f"| navtest (our E0 subset) | {len(nav)} | {nav.median():.1f} | {nav.quantile(.95):.1f} | "
                 f"{nav.max():.1f} | - |")
    s = fr.speed
    L += [f"| WOD-E2E val | {len(s)} | {s.median():.1f} | {s.quantile(.95):.1f} | {s.max():.1f} | "
          f"{(s > nav_max).mean():.1%} ({(s > nav_max).sum()} frames) |", "",
          f"Threshold used below: navtest max = {nav_max:.1f} m/s" + ("" if nav is not None else " (default; navtest file not found)") + ".", ""]

    # B. speed cap
    L += ["## B. Does planned speed follow ego speed?", "",
          "Planned speed = 4 s plan distance / 4 s. Slope = least-squares slope of planned speed on ego speed "
          "(1.0 = keeps the current speed). In range = ego speed at most the navtest max.", "",
          "| planner | slope, in range | slope, above range | max planned speed (m/s) | median planned / human distance, in range | same, above range |",
          "|---|---|---|---|---|---|"]
    for p in ["human"] + planners:
        if p == "human":
            x, y, rat = fr.speed, fr.hum_dist / H, pd.Series(np.ones(len(fr)), index=fr.index)
        else:
            q = g[g.planner == p]; x, y, rat = q.speed, q.plan_speed, q.ratio
        inr, out = x <= nav_max, x > nav_max
        sl = lambda k: f"{np.polyfit(x[k], y[k], 1)[0]:.2f}" if k.sum() >= 3 else "-"  # noqa: E731
        L.append(f"| {'Human (logged)' if p == 'human' else lab(p)} | {sl(inr)} | {sl(out)} | {y.max():.1f} | "
                 f"{rat[inr].median():.2f} | {rat[out].median() if out.any() else float('nan'):.2f} |")
    L += ["", "A planner whose max planned speed sits near the navtest max while the human goes faster, and whose slope "
          "drops above the range, is capped at speeds it saw in training.", ""]

    # C. in / out of navtest speed range
    if BASE in set(g.planner):
        L += ["## C. Gap to the constant-velocity baseline, inside vs above navtest's speed range", "",
              "Paired over the same frames; negative = worse than the baseline. 95% bootstrap CI.", "",
              "| planner | RFS gap, in range | RFS gap, above range | ADE@4s gap (m), in range | ADE@4s gap, above range |",
              "|---|---|---|---|---|"]
        w = g.pivot_table(index="frame_name", columns="planner", values=["rfs", "ade_4s"])
        spd = fr.set_index("frame_name").speed.reindex(w.index)
        for p in learned:
            cells = []
            for met, sign in (("rfs", 1), ("ade_4s", -1)):
                for k in (spd <= nav_max, spd > nav_max):
                    ok = k & w[met][p].notna() & w[met][BASE].notna()
                    cells.append(fmt_ci(paired_ci(sign * w[met][p][ok], sign * w[met][BASE][ok], rng)))
            L.append(f"| {lab(p)} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        L += ["", "ADE gap is sign-flipped so negative always means worse. If a learned planner is already worse than "
              "the baseline in range, speed is not the whole story: something else shifts too (cameras, scene types, "
              "metric).", ""]

    # D. error type
    L += ["## D. Endpoint error: how far vs which way", "",
          "4 s endpoint error split along the human's final heading (along = too short / too long) and across it "
          "(across = wrong direction). Share = along^2 / (along^2 + across^2), summed over frames.", "",
          "| planner | along-track share, in range | same, above range | median along error (m) | median abs across error (m) |",
          "|---|---|---|---|---|"]
    for p in planners:
        q = g[g.planner == p]
        def sh(k):
            tot = ((q.err_along[k] ** 2) + (q.err_across[k] ** 2)).sum()
            return f"{(q.err_along[k] ** 2).sum() / tot:.0%}" if k.any() and tot > 1e-9 else "-"
        L.append(f"| {lab(p)} | {sh(q.speed <= nav_max)} | {sh(q.speed > nav_max)} | {q.err_along.median():+.1f} | "
                 f"{q.err_across.abs().median():.1f} |")
    L += ["", "Negative median along error = plans stop short of the human.", ""]

    # E. turns
    t = g[g.hum_y.abs() > 3]
    L += ["## E. Turns", "", f"{t.frame_name.nunique()} frames where the human ends more than 3 m sideways. "
          "Turn fraction = plan's sideways end / human's (1.0 = full turn, 0 = straight, negative = wrong way).", "",
          "| planner | median turn fraction | share under half the turn | share wrong way (> 1 m) |", "|---|---|---|---|"]
    for p in planners:
        q = t[t.planner == p]
        if q.empty:
            continue
        frac = q.plan_y / q.hum_y
        wrong = (np.sign(q.plan_y) != np.sign(q.hum_y)) & (q.plan_y.abs() > 1)
        L.append(f"| {lab(p)} | {frac.median():.2f} | {(frac < 0.5).mean():.0%} | {wrong.mean():.0%} |")
    L.append("")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "e2_why.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out / "e2_why.md", "and", a.raw)


if __name__ == "__main__":
    main()
