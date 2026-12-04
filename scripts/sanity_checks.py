"""The brief's two sanity checks, from per_frame.csv files (numbers only).
  1. WOD: logged human path (oracle_log) must give ADE ~0 and high RFS (top rater trajectory region).
  2. NAVSIM: our LTF PDMS on the navtest subset vs the published full-navtest value (filled in by hand with citation).
    python scripts/sanity_checks.py --e1 results/e1/per_frame.csv [--e0 results/e0]"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--e1"); ap.add_argument("--e0"); ap.add_argument("--out", default="results/tables/sanity_checks.md")
a = ap.parse_args()
L = ["# Sanity checks", ""]
if a.e1:
    df = pd.read_csv(a.e1); o = df[df.planner == "oracle_log"]
    if len(o):
        L += ["## 1. WOD-E2E: logged human future scored as a plan", "", f"Source: `{a.e1}` (planner = oracle_log, n = {len(o)})", "",
              f"- ADE@4s mean {o['ade_4s'].mean():.4f} m (expected 0: confirms future/GT alignment and ADE code)",
              f"- RFS mean {o['rfs'].mean():.3f}, median {o['rfs'].median():.3f}, share >= 8: {(o['rfs'] >= 8).mean()*100:.1f}%",
              f"- RFS at floor (4.0): {(o['rfs'] <= 4.0001).mean()*100:.1f}% (should be near 0: human paths inside rater trust regions)", ""]
if a.e0 and Path(a.e0, "e0_summary.md").exists():
    L += ["## 2. NAVSIM navtest subset", "", Path(a.e0, "e0_summary.md").read_text(), "",
          "Compare LTF PDMS above with the published navtest value (cite source) before using E0 numbers.", ""]
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))
