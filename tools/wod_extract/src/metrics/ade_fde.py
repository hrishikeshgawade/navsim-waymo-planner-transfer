"""ADE/FDE at 1/2/3/4 s against the logged future (x, y only; poses at 0.5 s steps)."""
from __future__ import annotations

from typing import Dict

import numpy as np

HORIZONS_S = (1, 2, 3, 4)


def ade_fde(pred: np.ndarray, gt: np.ndarray, dt: float = 0.5) -> Dict[str, float]:
    """pred, gt: (T, >=2) in the same ego frame, first row at t=dt."""
    pred, gt = np.asarray(pred)[:, :2], np.asarray(gt)[:, :2]
    err = np.linalg.norm(pred - gt, axis=1)
    out = {}
    for h in HORIZONS_S:
        k = int(round(h / dt))
        if k > len(err):
            continue
        out[f"ade_{h}s"] = float(err[:k].mean())
        out[f"fde_{h}s"] = float(err[k - 1])
    return out
