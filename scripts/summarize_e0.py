"""results/e0/pdms_<agent>.csv (NAVSIM run_pdm_score output) + ade_per_token.csv -> results/e0/e0_summary.md.
PDMS means are recomputed from the per-token rows (the 'average' row NAVSIM appends is excluded)."""
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/e0")
L = ["# E0: navtest (camera subset), NAVSIM v1.1 PDMS + ADE/FDE", "", "Sources: pdms_*.csv, ade_per_token*.csv in this folder.", ""]
rows = []
for f in sorted(d.glob("pdms_*.csv")):
    df = pd.read_csv(f)
    df = df[df["token"] != "average"]
    v = df[df["valid"].astype(str) == "True"]
    sub = [c for c in ["no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
                       "comfort", "driving_direction_compliance"] if c in v]
    rows.append({"agent": f.stem[5:], "n_valid": len(v), "n_failed": len(df) - len(v), "PDMS": v["score"].mean(),
                 **{c: v[c].mean() for c in sub}})
if rows:
    L += ["## PDMS (mean over valid tokens)", "", pd.DataFrame(rows).round(4).to_markdown(index=False), ""]
ades = [pd.read_csv(f) for f in sorted(d.glob("ade_per_token*.csv"))]
if ades:
    df = pd.concat(ades, ignore_index=True)
    L += ["## ADE/FDE vs human (m)", "", "tokens per planner: " + ", ".join(f"{k} {v}" for k, v in df.groupby("planner")["token"].nunique().items()), "",
          df.groupby("planner")[["ade_1s", "ade_2s", "ade_3s", "ade_4s", "fde_4s"]].mean().round(3).to_markdown(), ""]
(d / "e0_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
