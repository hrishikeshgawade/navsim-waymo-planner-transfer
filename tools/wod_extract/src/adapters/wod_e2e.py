"""WOD-E2E -> PlannerInput adapter (no TensorFlow).

Two stages so raw shards can be deleted after stage 1 (disk + license hygiene):
  1. `extract`: stream TFRecord shards, keep only the rater-labelled frame of each run (the evaluation
     frame; see METHODS_NOTES), write <out>/<frame_name>/{meta.npz, CAM_*.jpg}.
  2. `load_planner_input`: read one extracted frame into a NAVSIM-shaped PlannerInput.

Facts used (all from the official protos, waymo-open-dataset @ 99a4cb3):
  * E2EDFrame.past_states: t in (-4, 0] s at 4 Hz; future_states: t in (0, 5] s at 4 Hz.
  * Coordinates: +x forward, +y left, origin at rear-axle middle (same as NAVSIM) -> no offset.
  * intent: UNKNOWN=0, GO_STRAIGHT=1, GO_LEFT=2, GO_RIGHT=3.
  * preference_trajectories: up to 3 rated trajectories (score 0..10, -1 = invalid).
Usage:
  python -m src.adapters.wod_e2e extract --shards 'data/wod/val*' --out data/wod_extracted
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wod_protos"))
from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e_pb2  # noqa: E402
from waymo_open_dataset import dataset_pb2  # noqa: E402

from src.adapters.tfrecord import read_records  # noqa: E402
from src.interface import NAVSIM_CAMERAS, Camera, EgoState, PlannerInput  # noqa: E402

WOD_HZ = 4
NAVSIM_HISTORY_STEPS = 4  # NAVSIM v1: 4 frames at 2 Hz incl. current -> t = -1.5, -1.0, -0.5, 0 s
NAVSIM_IMG_HW = (1080, 1920)

# Nominal NAVSIM (nuPlan) camera yaws in degrees; WOD cameras are assigned to the nearest one
# by their measured extrinsic yaw (logged per frame in meta.npz -> camera_yaw_deg).
NAVSIM_NOMINAL_YAW = {"CAM_F0": 0, "CAM_L0": 55, "CAM_R0": -55, "CAM_L1": 90, "CAM_R1": -90,
                      "CAM_L2": 125, "CAM_R2": -125, "CAM_B0": 180}
WOD_TO_NAVSIM_DEFAULT = {"FRONT": "CAM_F0", "FRONT_LEFT": "CAM_L0", "FRONT_RIGHT": "CAM_R0",
                         "SIDE_LEFT": "CAM_L1", "SIDE_RIGHT": "CAM_R1", "REAR_LEFT": "CAM_L2",
                         "REAR_RIGHT": "CAM_R2", "REAR": "CAM_B0"}

# WOD intent -> NAVSIM one-hot index. NAVSIM docs list (left, straight, right, unknown) but the code just passes
# the OpenScene value through. MUST be verified on navtest logs (scripts/verify_command_order.py) before E1 runs.
NAVSIM_CMD_INDEX = {"GO_LEFT": 0, "GO_STRAIGHT": 1, "GO_RIGHT": 2, "UNKNOWN": 3}


def _arr(states, field) -> np.ndarray:
    return np.asarray(getattr(states, field), dtype=np.float64)


def _yaw_deg(extrinsic_flat) -> float:
    T = np.asarray(extrinsic_flat, dtype=np.float64).reshape(4, 4)  # camera -> vehicle
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def is_eval_frame(fr) -> bool:
    return len(fr.preference_trajectories) > 0 and fr.preference_trajectories[0].preference_score >= 0


def extract(shard_glob: str, out_dir: str, keep_images: bool = True, limit: Optional[int] = None) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for shard in sorted(glob.glob(shard_glob)):
        for raw in read_records(shard):
            fr = e2e_pb2.E2EDFrame()
            fr.ParseFromString(raw)
            if not is_eval_frame(fr):
                continue
            name = fr.frame.context.name
            d = out / name
            d.mkdir(exist_ok=True)
            calib = {c.name: c for c in fr.frame.context.camera_calibrations}
            cam_names, yaws, intr, extr, hw = [], [], [], [], []
            for img in fr.frame.images:
                cname = dataset_pb2.CameraName.Name.Name(img.name)
                c = calib[img.name]
                cam_names.append(cname)
                yaws.append(_yaw_deg(c.extrinsic.transform))
                intr.append(list(c.intrinsic)[:4])  # f_u, f_v, c_u, c_v
                extr.append(list(c.extrinsic.transform))
                hw.append((c.height, c.width))
                if keep_images:
                    (d / f"{cname}.jpg").write_bytes(img.image)
            prefs = [np.stack([_arr(p, "pos_x"), _arr(p, "pos_y")], -1) for p in fr.preference_trajectories]
            np.savez_compressed(
                d / "meta.npz",
                frame_name=name,
                shard=os.path.basename(shard),
                timestamp_micros=fr.frame.timestamp_micros,
                intent=e2e_pb2.EgoIntent.Intent.Name(fr.intent),
                past_pos=np.stack([_arr(fr.past_states, "pos_x"), _arr(fr.past_states, "pos_y")], -1),
                past_vel=np.stack([_arr(fr.past_states, "vel_x"), _arr(fr.past_states, "vel_y")], -1),
                past_acc=np.stack([_arr(fr.past_states, "accel_x"), _arr(fr.past_states, "accel_y")], -1),
                future_pos=np.stack([_arr(fr.future_states, "pos_x"), _arr(fr.future_states, "pos_y")], -1),
                pref_trajs=np.array(prefs, dtype=object),
                pref_scores=np.array([p.preference_score for p in fr.preference_trajectories]),
                cam_names=np.array(cam_names),
                camera_yaw_deg=np.array(yaws),
                intrinsics=np.array(intr),
                extrinsics=np.array(extr),
                image_hw=np.array(hw),
            )
            n += 1
            if limit and n >= limit:
                return n
    return n


def load_meta(frame_dir) -> Dict:
    m = np.load(Path(frame_dir) / "meta.npz", allow_pickle=True)
    return {k: m[k] for k in m.files}


def camera_mapping(meta) -> Dict[str, str]:
    """WOD camera name -> NAVSIM camera, by nearest nominal yaw (one-to-one, greedy on yaw error)."""
    pairs = []
    for wod, yaw in zip(meta["cam_names"], meta["camera_yaw_deg"]):
        for nav, ny in NAVSIM_NOMINAL_YAW.items():
            err = abs((yaw - ny + 180) % 360 - 180)
            pairs.append((err, str(wod), nav))
    used_w, used_n, mapping = set(), set(), {}
    for err, w, nv in sorted(pairs):
        if w in used_w or nv in used_n:
            continue
        mapping[w] = nv
        used_w.add(w)
        used_n.add(nv)
    return mapping


def heading_from_motion(pos: np.ndarray, vel: np.ndarray, min_speed: float = 0.5) -> np.ndarray:
    """WOD gives no history headings. Use velocity direction; fall back to position differences, then 0."""
    h = np.zeros(len(pos))
    for i in range(len(pos)):
        if np.linalg.norm(vel[i]) >= min_speed:
            h[i] = np.arctan2(vel[i, 1], vel[i, 0])
        elif i + 1 < len(pos) and np.linalg.norm(pos[i + 1] - pos[i]) > 1e-3:
            d = pos[i + 1] - pos[i]
            h[i] = np.arctan2(d[1], d[0])
        else:
            h[i] = 0.0 if i == len(pos) - 1 else h[i - 1] if i > 0 else 0.0
    h[-1] = 0.0  # current frame defines the ego frame
    return h


def _to_navsim_image(jpg_bytes: bytes) -> np.ndarray:
    """Centre-crop to 16:9, then resize to NAVSIM's 1920x1080 (keeps aspect; FOV mismatch is a logged confound)."""
    from PIL import Image

    im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    w, h = im.size
    th = round(w * 9 / 16)
    if th <= h:
        top = (h - th) // 2
        im = im.crop((0, top, w, top + th))
    else:
        tw = round(h * 16 / 9)
        left = (w - tw) // 2
        im = im.crop((left, 0, left + tw, h))
    im = im.resize((NAVSIM_IMG_HW[1], NAVSIM_IMG_HW[0]), Image.BILINEAR)
    return np.asarray(im)


def load_planner_input(frame_dir, with_images: bool = True) -> PlannerInput:
    frame_dir = Path(frame_dir)
    m = load_meta(frame_dir)
    pos, vel, acc = m["past_pos"], m["past_vel"], m["past_acc"]
    step = WOD_HZ // 2  # 4 Hz -> 2 Hz
    idx = list(range(len(pos) - 1, -1, -step))[:NAVSIM_HISTORY_STEPS][::-1]
    heads = heading_from_motion(pos, vel)
    cmd = np.zeros(4, dtype=np.float32)
    cmd[NAVSIM_CMD_INDEX[str(m["intent"])]] = 1.0
    hist = []
    for i in idx:
        # Velocities/accelerations: assumed expressed in the CURRENT ego frame by WOD; NAVSIM wants each frame's own
        # ego frame. Rotate by -heading_i (identity for the current frame, which is what all planners here read).
        c, s = np.cos(-heads[i]), np.sin(-heads[i])
        R = np.array([[c, -s], [s, c]])
        hist.append(EgoState(pose=np.array([pos[i, 0], pos[i, 1], heads[i]]), velocity=R @ vel[i],
                             acceleration=R @ acc[i], driving_command=cmd.copy()))
    cams = {}
    if with_images:
        mapping = camera_mapping(m)
        for wod, nav in mapping.items():
            p = frame_dir / f"{wod}.jpg"
            if p.exists():
                cams[nav] = Camera(image=_to_navsim_image(p.read_bytes()))
    return PlannerInput(
        dataset="wod_e2e", sample_id=str(m["frame_name"]), ego_history=hist, cameras=cams,
        meta={"intent": str(m["intent"]), "speed": float(np.linalg.norm(vel[-1])),
              "future_pos": m["future_pos"], "camera_mapping": camera_mapping(m) if with_images else {}},
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--shards", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    n = extract(a.shards, a.out, limit=a.limit)
    print(json.dumps({"extracted_eval_frames": n, "out": a.out}))


if __name__ == "__main__":
    main()
