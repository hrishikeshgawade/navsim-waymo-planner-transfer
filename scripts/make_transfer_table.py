"""E2: navtest (E0) vs WOD-E2E (E1) side by side, plus the LiDAR ablation in both domains.
Every number is recomputed from per-token / per-frame files:
  results/e0/pdms_<agent>.csv, results/e0/ade_per_token*.csv   (navtest camera subset)
  per_frame.csv files from run_e1.py                           (WOD-E2E val)
    python scripts/make_transfer_table.py --e0 results/e0 --e1 results/e1/per_frame.csv results/e1_fpd_*/per_frame.csv \
        results/e1_clover/per_frame.csv --out results/tables
Seeds of one model are averaged per frame (E1). CIs: 95% percentile bootstrap (2000 resamples, seed 0).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# navtest agent name -> E1 planner name. constant_velocity_agent is NAVSIM's own straight-line baseline;
# const_vel_straight is ours (same idea, separate implementation). ctrv_agent wraps the same rollout as const_vel.
E0_TO_E1 = {"constant_velocity_agent": "const_vel_straight", "ctrv_agent": "const_vel", "ltf_agent": "ltf",
            "tf_zero_agent": "tf_zero", "fpd_base": "fpd_base", "fpd_pro": "fpd_pro", "clover": "clover"}
ORDER = ["const_vel_straight", "const_vel", "ltf", "tf_zero", "fpd_base", "fpd_pro", "clover"]
LABEL = {"const_vel_straight": "Const. vel. (straight)", "const_vel": "Const. vel. + yaw rate", "ltf": "LTF",
         "tf_zero": "TF-zero", "fpd_base": "FPD-Drive base", "fpd_pro": "FPD-Drive pro", "clover": "CLOVER"}


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def f(v, nd=3):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def load_e0(d: Path):
    pdms = {}
    for p in sorted(d.glob("pdms_*.csv")):
        df = pd.read_csv(p)
        df = df[(df["token"] != "average") & (df["valid"].astype(str) == "True")]
        pdms[E0_TO_E1.get(p.stem[5:], p.stem[5:])] = df.set_index("token")["score"]
    ade = [pd.read_csv(p) for p in sorted(d.glob("ade_per_token*.csv"))]
    ade = pd.concat(ade, ignore_index=True) if ade else pd.DataFrame(columns=["planner", "token", "ade_4s"])
    ade["model"] = ade["planner"].map(lambda n: E0_TO_E1.get(n, n))
    return pdms, ade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", default="results/e0")
    ap.add_argument("--e1", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pdms, ade0 = load_e0(Path(a.e0))
    e1 = pd.concat([pd.read_csv(p) for p in a.e1], ignore_index=True).drop_duplicates(["planner", "frame_name"])
    e1 = e1[e1["planner"] != "oracle_log"]
    e1["model"] = e1["planner"].map(lambda p: re.sub(r"_s\d+$", "", p))
    e1 = e1.groupby(["model", "frame_name"], as_index=False)[["ade_4s", "fde_4s", "rfs"]].mean()
    models = [m for m in ORDER if m in pdms or m in set(e1.model) or m in set(ade0.model)]

    L = ["# E2: navtest vs WOD-E2E (zero-shot transfer)", "",
         f"Sources: `{a.e0}/pdms_*.csv`, `{a.e0}/ade_per_token*.csv` (navtest camera subset); " + ", ".join(f"`{p}`" for p in a.e1) + " (WOD-E2E val).",
         "Mean [95% bootstrap CI]. PDMS 0-100 and RFS 0-10: higher is better. ADE in metres: lower is better.", "",
         "| planner | navtest n | navtest PDMS | navtest ADE@4s | WOD n | WOD ADE@4s | WOD RFS | navtest PDMS rank | WOD RFS rank |",
         "|---|---|---|---|---|---|---|---|---|"]
    pm = {m: pdms[m].mean() * 100 for m in models if m in pdms}
    rm = {m: e1[e1.model == m]["rfs"].mean() for m in models if m in set(e1.model)}
    rank = lambda d: {m: i + 1 for i, m in enumerate(sorted(d, key=d.get, reverse=True))}
    rp, rr = rank(pm), rank(rm)
    for m in models:
        cells = [LABEL.get(m, m)]
        if m in pdms:
            lo, hi = boot(pdms[m] * 100); cells += [str(len(pdms[m])), f"{f(pm[m], 1)} [{f(lo, 1)}, {f(hi, 1)}]"]
        else:
            cells += ["–", "–"]
        x = ade0[ade0.model == m]["ade_4s"]
        cells.append(f"{f(x.mean())} [{f(boot(x)[0])}, {f(boot(x)[1])}]" if len(x) else "–")
        d = e1[e1.model == m]
        if len(d):
            cells += [str(len(d)), f"{f(d.ade_4s.mean())} [{f(boot(d.ade_4s)[0])}, {f(boot(d.ade_4s)[1])}]",
                      f"{f(d.rfs.mean())} [{f(boot(d.rfs)[0])}, {f(boot(d.rfs)[1])}]"]
        else:
            cells += ["–", "–", "–"]
        cells += [str(rp.get(m, "–")), str(rr.get(m, "–"))]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "Ranks are among the planners with that metric in this table (1 = best).",
          "Const. vel. (straight) on navtest is NAVSIM's constant_velocity_agent; on WOD it is our straight-line baseline."]

    # LiDAR ablation in both domains (paired on the same tokens / frames)
    if "ltf" in pdms and "tf_zero" in pdms:
        L += ["", "## LiDAR ablation in both domains: LTF − TF-zero (paired)", "",
              "| domain | metric | n | LTF | TF-zero | LTF − TF-zero [95% CI] |", "|---|---|---|---|---|---|"]
        j = pd.concat([pdms["ltf"] * 100, pdms["tf_zero"] * 100], axis=1, keys=["a", "b"]).dropna()
        dlt = j.a - j.b; lo, hi = boot(dlt)
        L.append(f"| navtest | PDMS | {len(j)} | {f(j.a.mean(), 1)} | {f(j.b.mean(), 1)} | {f(dlt.mean(), 1)} [{f(lo, 1)}, {f(hi, 1)}] |")
        for met, nm, nd in (("ade_4s", "ADE@4s", 3),):
            p = ade0[ade0.model.isin(["ltf", "tf_zero"])].pivot_table(index="token", columns="model", values=met).dropna()
            if len(p):
                dl = p.ltf - p.tf_zero; lo, hi = boot(dl)
                L.append(f"| navtest | {nm} | {len(p)} | {f(p.ltf.mean())} | {f(p.tf_zero.mean())} | {f(dl.mean())} [{f(lo)}, {f(hi)}] |")
        p = e1[e1.model.isin(["ltf", "tf_zero"])].pivot_table(index="frame_name", columns="model", values=["ade_4s", "rfs"]).dropna()
        for met, nm in (("ade_4s", "ADE@4s"), ("rfs", "RFS")):
            if len(p):
                dl = p[met].ltf - p[met].tf_zero; lo, hi = boot(dl)
                L.append(f"| WOD-E2E | {nm} | {len(p)} | {f(p[met].ltf.mean())} | {f(p[met].tf_zero.mean())} | {f(dl.mean())} [{f(lo)}, {f(hi)}] |")
    (out / "e2_transfer.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
