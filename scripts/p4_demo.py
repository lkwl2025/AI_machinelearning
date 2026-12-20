"""
p4: demo on an unseen video. Draws the predicted exercise on every frame.

  # from a raw video (runs MediaPipe first, same settings as p1)
  python scripts/p4_demo.py --video path/to/p4_lunge_side.MOV --true lunge

  # reuse the keypoints p1 already extracted (same name under data/self_keypoints)
  python scripts/p4_demo.py --video data/self_train_videos/lunge/p4_lunge_side.MOV --use-saved

Output: results/demo/<video name>_demo.mp4  (and a per-window csv next to it)

What is on screen and why
  - skeleton            : shows what the model actually sees (MediaPipe keypoints)
  - big label           : prediction of the 1-second window centred on this frame
  - three bars          : softmax probability of each class (confidence)
  - frame colour        : green = prediction matches --true, red = wrong, grey = no answer given
  - strip at the bottom : prediction of every window in the whole video, white line = now
The model predicts one label per 30-frame window (stride 15), so each frame shows the
window whose centre is closest. Window-level display was chosen because the report
analyses window accuracy and the failure (p4_lunge_side) flips between classes
inside one video; a single video-level label would hide that.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SEQ_LENGTH, STRIDE, make_windows, to_features  # noqa: E402
from models import build_model  # noqa: E402

COLORS = {"jumping_jack": (224, 125, 37), "lunge": (48, 114, 244), "squat": (148, 184, 0)}  # BGR
NAMES = {"jumping_jack": "JUMPING JACK", "lunge": "LUNGE", "squat": "SQUAT"}
GREEN, RED, GREY = (80, 175, 76), (71, 70, 236), (160, 160, 160)
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30),
         (30, 32), (28, 32)]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "E4_final.pth"))
    p.add_argument("--labels", default=str(ROOT / "data" / "dataset" / "labels.json"))
    p.add_argument("--true", default=None, help="ground-truth class, to colour right/wrong")
    p.add_argument("--use-saved", action="store_true",
                   help="use data/self_keypoints/<class>/<name>.npz instead of running MediaPipe")
    p.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    p.add_argument("--duration", type=float, default=None, help="seconds to keep")
    p.add_argument("--height", type=int, default=720, help="output height in pixels")
    p.add_argument("--out", default=None)
    return p.parse_args()


def get_keypoints(video, use_saved):
    """-> world (T, 33, 3), image_xy (T, 33, 2) in 0..1, both indexed by frame."""
    name = Path(video).stem
    if use_saved:
        hits = list((ROOT / "data" / "self_keypoints").glob(f"*/{name}.npz"))
        if not hits:
            raise FileNotFoundError(f"no saved keypoints for {name}")
        npz = hits[0]
    else:
        from p1_create_raw_keypoints import extract_3d_keypoints
        out_dir = ROOT / "results" / "demo" / "keypoints"
        extract_3d_keypoints(str(video), out_dir=str(out_dir), name=name)
        npz = out_dir / f"{name}.npz"
    d = np.load(npz, allow_pickle=True)
    rows = d["data"]
    T = int(d["total_frames"])
    world = np.full((T, 33, 3), np.nan, dtype=np.float32)
    f, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
    world[f, j] = rows[:, 2:5]
    return world, d["image_xy"]


def predict_windows(world, model):
    ok = np.isfinite(world).all(axis=(1, 2))
    frames = np.flatnonzero(ok)                       # same frame dropping as load_raw_keypoints
    wins, starts = make_windows(world[ok])
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(to_features(wins, "norm"))), 1).numpy()
    centres = np.array([frames[s + SEQ_LENGTH // 2] for s in starts])
    return centres, prob


def draw_bar(img, x, y, w, h, frac, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * frac), y + h), color, -1)


def main():
    a = parse_args()
    if Path(a.labels).exists():
        labels = json.load(open(a.labels))                    # {"jumping_jack": 0, ...}
    else:                                                     # p2 sorts class names
        labels = {"jumping_jack": 0, "lunge": 1, "squat": 2}
    classes = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = build_model("mlp", num_classes=len(classes))
    model.load_state_dict(torch.load(a.model, map_location="cpu"))
    model.eval()

    world, img_xy = get_keypoints(a.video, a.use_saved)
    centres, prob = predict_windows(world, model)
    pred = prob.argmax(1)

    cap = cv2.VideoCapture(str(a.video))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(a.start * fps)
    last = len(world) if a.duration is None else min(len(world), first + int(a.duration * fps))

    out_dir = ROOT / "results" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else out_dir / f"{Path(a.video).stem}_demo.mp4"
    tmp = out.with_suffix(".tmp.mp4")
    writer = None

    true_idx = labels.get(a.true) if a.true else None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= last:
            break
        if idx < first:
            idx += 1
            continue
        scale = a.height / frame.shape[0]
        frame = cv2.resize(frame, (int(frame.shape[1] * scale) // 2 * 2, a.height))
        H, W = frame.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        # skeleton
        if idx < len(img_xy) and np.isfinite(img_xy[idx]).all():
            pts = (img_xy[idx] * [W, H]).astype(int)
            for i, j in EDGES:
                cv2.line(frame, tuple(pts[i]), tuple(pts[j]), (255, 255, 255), 2, cv2.LINE_AA)
            for i in range(11, 33):
                cv2.circle(frame, tuple(pts[i]), 4, (40, 40, 40), -1, cv2.LINE_AA)

        k = int(np.abs(centres - idx).argmin())
        c = classes[pred[k]]
        frame_col = GREY if true_idx is None else (GREEN if pred[k] == true_idx else RED)
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), frame_col, 10)

        # label panel
        panel_w = min(380, W - 40)
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (20 + panel_w, 200), (25, 25, 25), -1)
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
        cv2.putText(frame, NAMES[c], (35, 70), cv2.FONT_HERSHEY_DUPLEX, 1.2, COLORS[c], 2, cv2.LINE_AA)
        for r, cls in enumerate(classes):
            y = 95 + r * 30
            cv2.putText(frame, NAMES[cls], (35, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (230, 230, 230), 1, cv2.LINE_AA)
            draw_bar(frame, 170, y, panel_w - 210, 18, float(prob[k, r]), COLORS[cls])
            cv2.putText(frame, f"{prob[k, r]*100:3.0f}%", (panel_w - 32, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        if true_idx is not None:
            mark = "CORRECT" if pred[k] == true_idx else "WRONG"
            cv2.putText(frame, f"true: {NAMES[a.true]}  {mark}", (35, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, frame_col, 1, cv2.LINE_AA)

        # timeline strip of the whole clip
        y0, x0, x1 = H - 40, 20, W - 20
        span = max(last - first, 1)
        for kk, cen in enumerate(centres):
            if first <= cen < last:
                xa = x0 + int((cen - STRIDE // 2 - first) / span * (x1 - x0))
                xb = x0 + int((cen + STRIDE // 2 - first) / span * (x1 - x0))
                cv2.rectangle(frame, (max(xa, x0), y0), (min(xb, x1), y0 + 20), COLORS[classes[pred[kk]]], -1)
        xn = x0 + int((idx - first) / span * (x1 - x0))
        cv2.line(frame, (xn, y0 - 6), (xn, y0 + 26), (255, 255, 255), 3)

        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()

    # re-encode to H.264 so any player opens it (needs ffmpeg; otherwise keep mp4v)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", str(out)], check=True)
        tmp.unlink()
    except (OSError, subprocess.CalledProcessError):
        tmp.rename(out)

    with open(out.with_suffix(".csv"), "w") as f:
        f.write("centre_frame,pred," + ",".join(f"p_{c}" for c in classes) + "\n")
        for cen, pr in zip(centres, prob):
            f.write(f"{cen},{classes[pr.argmax()]}," + ",".join(f"{v:.3f}" for v in pr) + "\n")
    acc = "" if true_idx is None else f", windows correct {np.mean(pred == true_idx)*100:.1f}%"
    print(f"saved {out}{acc}")


if __name__ == "__main__":
    main()
