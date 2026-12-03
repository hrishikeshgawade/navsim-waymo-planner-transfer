"""Inspect ONE WOD-E2E TFRecord file and explain what is in it. No TensorFlow, no GPU, no login.

Setup (once):   pip install -U numpy protobuf pillow matplotlib
Run:            python analyze_wod_file.py  PATH/TO/file.tfrecord-00000-of-00266  [--out wod_report] [--max-frames 0]

Writes <out>/report.md and figures in <out>/ :
  cameras_<frame>.jpg   all cameras of one frame, labelled with name + yaw
  bev_<frame>.png       top-down view: past path, logged future, rater trajectories (if present)
  front_<frame>.jpg     past/future path projected onto the front camera
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "wod_protos"))
from waymo_open_dataset import dataset_pb2  # noqa: E402
from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e_pb2  # noqa: E402


def read_records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            f.read(4)
            yield data


def xy(states, z=False):
    cols = [states.pos_x, states.pos_y] + ([states.pos_z] if z else [])
    if len(states.pos_x) == 0:
        return np.zeros((0, 3 if z else 2))
    if z and len(states.pos_z) != len(states.pos_x):
        cols[2] = [0.0] * len(states.pos_x)
    return np.stack([np.asarray(c, float) for c in cols], -1)


def yaw_deg(T):
    T = np.asarray(T, float).reshape(4, 4)
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def is_rated(fr):
    return len(fr.preference_trajectories) > 0 and fr.preference_trajectories[0].preference_score >= 0


def camera_montage(fr, path):
    from PIL import Image, ImageDraw

    calib = {c.name: c for c in fr.frame.context.camera_calibrations}
    order = [2, 1, 3, 4, 5, 6, 7, 8]  # FL, F, FR, SL, SR, RL, R, RR
    tiles = []
    for cid in order:
        for img in fr.frame.images:
            if img.name == cid:
                im = Image.open(io.BytesIO(img.image)).convert("RGB")
                im.thumbnail((640, 480))
                d = ImageDraw.Draw(im)
                name = dataset_pb2.CameraName.Name.Name(cid)
                d.rectangle((0, 0, 330, 28), fill=(0, 0, 0))
                d.text((6, 6), f"{name}  yaw {yaw_deg(calib[cid].extrinsic.transform):+.0f} deg", fill=(255, 255, 0))
                tiles.append(im)
    if not tiles:
        return False
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    W, H = 640, max(t.size[1] for t in tiles)
    canvas = Image.new("RGB", (cols * W, rows * H), (20, 20, 20))
    for i, t in enumerate(tiles):
        canvas.paste(t, ((i % cols) * W, (i // cols) * H))
    canvas.save(path, quality=85)
    return True


def bev_plot(fr, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    past, fut = xy(fr.past_states), xy(fr.future_states)
    if len(past):
        ax.plot(past[:, 1], past[:, 0], "o-", color="#1f4e9c", ms=3, label=f"past ({len(past)} pts, 4 Hz)")
    if len(fut):
        ax.plot(fut[:, 1], fut[:, 0], "o-", color="#e07a1f", ms=3, label=f"logged future ({len(fut)} pts, 4 Hz)")
    for i, p in enumerate(fr.preference_trajectories):
        t = xy(p)
        if len(t) and p.preference_score >= 0:
            ax.plot(t[:, 1], t[:, 0], "--", lw=1.5, label=f"rater traj {i}: score {p.preference_score:.1f}")
    ax.plot(0, 0, "ks", ms=8, label="ego now (rear axle)")
    ax.invert_xaxis()  # +y (left) drawn on the left
    ax.set_xlabel("y, left [m]")
    ax.set_ylabel("x, forward [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    intent = e2e_pb2.EgoIntent.Intent.Name(fr.intent)
    ax.set_title(f"{fr.frame.context.name}\nintent: {intent}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def project_on_front(fr, path):
    """Waymo camera frame: x forward (optical axis), y left, z up. u = c_u - f_u*y/x, v = c_v - f_v*z/x."""
    from PIL import Image, ImageDraw

    calib = {c.name: c for c in fr.frame.context.camera_calibrations}
    img = next((i for i in fr.frame.images if i.name == 1), None)
    if img is None or 1 not in calib:
        return False
    c = calib[1]
    fu, fv, cu, cv = list(c.intrinsic)[:4]
    T_cam_to_veh = np.asarray(c.extrinsic.transform, float).reshape(4, 4)
    T = np.linalg.inv(T_cam_to_veh)
    im = Image.open(io.BytesIO(img.image)).convert("RGB")
    d = ImageDraw.Draw(im)
    for pts, col in [(xy(fr.past_states, z=True), (40, 90, 255)), (xy(fr.future_states, z=True), (255, 140, 0))]:
        if len(pts) == 0:
            continue
        P = np.c_[pts, np.ones(len(pts))] @ T.T
        prev = None
        for X, Y, Z, _ in P:
            if X < 1.0:
                prev = None
                continue
            u, v = cu - fu * Y / X, cv - fv * Z / X
            if prev:
                d.line([prev, (u, v)], fill=col, width=6)
            d.ellipse((u - 6, v - 6, u + 6, v + 6), fill=col)
            prev = (u, v)
    im.thumbnail((1280, 1280))
    im.save(path, quality=85)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tfrecord")
    ap.add_argument("--out", default="wod_report")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = read the whole file")
    ap.add_argument("--figures", type=int, default=3, help="how many frames to draw")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    n = 0
    names, ts = [], []
    cams_per_frame = collections.Counter()
    cam_info = {}
    intents = collections.Counter()
    past_len, fut_len, speeds = collections.Counter(), collections.Counter(), []
    fields_populated = collections.Counter()
    rated, rater_scores, n_pref = [], [], collections.Counter()
    drawn = []
    rated_drawn = False

    for raw in read_records(a.tfrecord):
        fr = e2e_pb2.E2EDFrame()
        fr.ParseFromString(raw)
        n += 1
        names.append(fr.frame.context.name)
        ts.append(fr.frame.timestamp_micros)
        cams_per_frame[len(fr.frame.images)] += 1
        for c in fr.frame.context.camera_calibrations:
            nm = dataset_pb2.CameraName.Name.Name(c.name)
            if nm not in cam_info:
                T = np.asarray(c.extrinsic.transform, float).reshape(4, 4)
                cam_info[nm] = dict(w=c.width, h=c.height, fu=c.intrinsic[0], fv=c.intrinsic[1],
                                    yaw=yaw_deg(c.extrinsic.transform), pos=T[:3, 3].round(2).tolist())
        intents[e2e_pb2.EgoIntent.Intent.Name(fr.intent)] += 1
        past_len[len(fr.past_states.pos_x)] += 1
        fut_len[len(fr.future_states.pos_x)] += 1
        for f in ["pos_x", "pos_z", "vel_x", "accel_x"]:
            if len(getattr(fr.past_states, f)):
                fields_populated["past." + f] += 1
            if len(getattr(fr.future_states, f)):
                fields_populated["future." + f] += 1
        if len(fr.past_states.vel_x):
            speeds.append(float(np.hypot(fr.past_states.vel_x[-1], fr.past_states.vel_y[-1])))
        n_pref[len(fr.preference_trajectories)] += 1
        if is_rated(fr):
            rated.append(fr.frame.context.name)
            rater_scores += [p.preference_score for p in fr.preference_trajectories]
        want = len(drawn) < a.figures or (is_rated(fr) and not rated_drawn)
        if want:
            tag = f"{len(drawn):02d}"
            camera_montage(fr, out / f"cameras_{tag}.jpg")
            bev_plot(fr, out / f"bev_{tag}.png")
            project_on_front(fr, out / f"front_{tag}.jpg")
            drawn.append((tag, fr.frame.context.name, is_rated(fr)))
            rated_drawn = rated_drawn or is_rated(fr)
        if a.max_frames and n >= a.max_frames:
            break

    runs = collections.Counter(nm.rsplit("-", 1)[0] for nm in names)
    sp = np.array(speeds) if speeds else np.zeros(1)
    L = []
    L.append(f"# WOD-E2E file report\n\nFile: `{os.path.basename(a.tfrecord)}` ({os.path.getsize(a.tfrecord)/1e9:.2f} GB)\n")
    L.append("## 1. What is in the file\n")
    L.append(f"- Frames (records): **{n}**")
    L.append(f"- Distinct runs (frame name prefix before the last `-`; a guess at grouping, check the examples): **{len(runs)}**")
    L.append(f"- Example frame names: {', '.join('`'+x+'`' for x in names[:3])}")
    if ts:
        L.append(f"- Timestamps span: {(max(ts)-min(ts))/1e6:.1f} s across the file")
    L.append(f"- Images per frame: {dict(cams_per_frame)}")
    L.append("\n## 2. Cameras\n\n| Camera | Image W×H | f_u | yaw (deg, 0 = forward, + = left) | position on car x,y,z (m) |\n|---|---|---|---|---|")
    for nm, ci in sorted(cam_info.items(), key=lambda kv: -kv[1]["yaw"]):
        L.append(f"| {nm} | {ci['w']}×{ci['h']} | {ci['fu']:.0f} | {ci['yaw']:+.1f} | {ci['pos']} |")
    L.append("\n## 3. Ego motion\n")
    L.append(f"- Past states per frame (expected 16 = 4 s at 4 Hz): {dict(past_len)}")
    L.append(f"- Future states per frame (expected 20 = 5 s at 4 Hz; **0 means withheld**, as in the test split): {dict(fut_len)}")
    L.append(f"- Fields populated (frame counts): {dict(fields_populated)}")
    L.append(f"- Current speed: median {np.median(sp):.1f} m/s, min {sp.min():.1f}, max {sp.max():.1f}")
    L.append(f"- Driving intent: {dict(intents)}")
    L.append("\n## 4. Rater labels (needed for RFS)\n")
    L.append(f"- Number of preference trajectories per frame: {dict(n_pref)}")
    L.append(f"- Frames with valid rater scores: **{len(rated)}** of {n}")
    if rater_scores:
        rs = np.array(rater_scores)
        L.append(f"- Rater scores: mean {rs.mean():.2f}, min {rs.min():.1f}, max {rs.max():.1f}")
    else:
        L.append("- None in this file. Test-split files have no rater labels; use a **val** file for RFS.")
    L.append("\n## 5. Figures\n")
    for tag, nm, r in drawn:
        L.append(f"- `{tag}` {nm}{' (rated frame)' if r else ''}: `cameras_{tag}.jpg`, `bev_{tag}.png`, `front_{tag}.jpg`")
    L.append("\n## 6. How each field becomes planner input (NAVSIM format)\n")
    L.append("| Planner needs (NAVSIM) | Comes from (this file) | Conversion |\n|---|---|---|")
    L.append("| 8 cameras CAM_F0, L0, R0, L1, R1, L2, R2, B0 | `frame.images` + calibrations | match by camera yaw (table in section 2) |")
    L.append("| 1920×1080 images | Waymo images (sizes above) | centre-crop to 16:9, resize; field of view differs (confound) |")
    L.append("| Ego history: 4 frames at 2 Hz | `past_states` 16 points at 4 Hz | take every 2nd point: t = −1.5, −1.0, −0.5, 0 s |")
    L.append("| Heading in history | not provided | from velocity direction |")
    L.append("| Velocity, acceleration | `past_states.vel_*`, `accel_*` | already in metres, m/s, ego frame |")
    L.append("| Driving command (one-hot) | `intent` | LEFT/STRAIGHT/RIGHT/UNKNOWN → NAVSIM index order |")
    L.append("| Origin: rear axle | rear axle (per proto) | none needed |")
    L.append("| Ground truth for ADE/FDE (8 pts, 4 s) | `future_states` 20 pts at 4 Hz | every 2nd point up to 4 s |")
    L.append("| RFS (Waymo score) | `preference_trajectories` + scores | planner output resampled to 4 Hz, extended 4→5 s |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWrote {out/'report.md'} and figures in {out}/")


if __name__ == "__main__":
    main()
