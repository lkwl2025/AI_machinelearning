"""
Shared helpers for the final project.

- load_raw_keypoints : npz (p1 output) -> (T, 33, 3) world coordinates
- make_windows       : (T, 33, 3) -> (N, 30, 33, 3) sliding windows
- to_features        : window -> model input, selected by a feature name
                       "raw"  : coordinates as MediaPipe gives them (baseline)
                       "norm" : body-centred, view-normalised coordinates
- mirror             : left/right flip used for data augmentation
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SEQ_LENGTH = 30   # 30 frames = about 1 s at 30 fps
STRIDE = 15       # windows overlap by half

# MediaPipe BlazePose landmark ids used below
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

# left/right landmark pairs (for mirroring)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
            (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
            (27, 28), (29, 30), (31, 32)]


def load_raw_keypoints(npz_path):
    """p1 output (rows: frame, landmark, x, y, z, visibility) -> (T, 33, 3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = []
    for _, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        pts = g[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if pts.shape == (33, 3) and np.isfinite(pts).all():
            frames.append(pts)
    return np.asarray(frames, dtype=np.float32)


def make_windows(motion, seq_length=SEQ_LENGTH, stride=STRIDE):
    """(T, 33, 3) -> (N, seq_length, 33, 3). Empty array if the video is too short."""
    starts = range(0, len(motion) - seq_length + 1, stride)
    wins = [motion[s:s + seq_length] for s in starts]
    if not wins:
        return np.zeros((0, seq_length, 33, 3), dtype=np.float32), []
    return np.stack(wins).astype(np.float32), list(starts)


def normalize_view(win):
    """
    Remove what depends on the camera, keep what depends on the movement.

    win: (T, 33, 3) one window
    1) translate: pelvis centre (mid-hip) of the first frame -> origin
       (keeps up/down movement of the pelvis inside the window, e.g. squat depth)
    2) rotate around the vertical (y) axis so that the hip line (left->right hip)
       averaged over the window points along +x.  Front view and side view
       then give the same coordinates for the same pose.
    3) scale by the mean torso length (mid-shoulder to mid-hip) so that tall/short
       people and near/far cameras look the same.
    """
    w = win.copy()
    mid_hip = (w[:, L_HIP] + w[:, R_HIP]) / 2              # (T, 3)
    w = w - mid_hip[0][None, None, :]

    hip_vec = (w[:, R_HIP] - w[:, L_HIP]).mean(axis=0)      # (3,)
    angle = np.arctan2(hip_vec[2], hip_vec[0])              # angle in the x-z plane
    c, s = np.cos(angle), np.sin(angle)
    # rotation about y that maps hip_vec onto +x
    R = np.array([[c, 0, s],
                  [0, 1, 0],
                  [-s, 0, c]], dtype=np.float32)
    w = w @ R.T

    mid_sh = (w[:, L_SHOULDER] + w[:, R_SHOULDER]) / 2
    mid_hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1).mean()
    w = w / max(torso, 1e-6)
    return w.astype(np.float32)


def mirror(win):
    """Left/right flip: x -> -x and swap left/right landmarks. win: (T, 33, 3)."""
    w = win.copy()
    w[..., 0] *= -1
    for a, b in LR_PAIRS:
        w[:, [a, b]] = w[:, [b, a]]
    return w


def to_features(windows, feature="raw"):
    """(N, T, 33, 3) -> (N, T, 99) model input."""
    if feature == "raw":
        out = windows
    elif feature == "norm":
        out = np.stack([normalize_view(w) for w in windows]) if len(windows) else windows
    else:
        raise ValueError(f"unknown feature: {feature}")
    return out.reshape(len(out), out.shape[1], 99).astype(np.float32)
