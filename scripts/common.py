# 공통 함수: 키포인트 읽기, 구간 자르기, 시점 정규화, 좌우 반전
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SEQ_LENGTH = 30   # 30프레임 = 약 1초
STRIDE = 15       # 절반씩 겹침

# MediaPipe 관절 번호
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

# 좌우 관절 쌍 (반전용)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
            (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
            (27, 28), (29, 30), (31, 32)]


def load_raw_keypoints(npz_path):
    # p1 결과 npz -> (T, 33, 3)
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
    # (T, 33, 3) -> (N, 30, 33, 3)
    starts = range(0, len(motion) - seq_length + 1, stride)
    wins = [motion[s:s + seq_length] for s in starts]
    if not wins:
        return np.zeros((0, seq_length, 33, 3), dtype=np.float32), []
    return np.stack(wins).astype(np.float32), list(starts)


def normalize_view(win):
    # 시점 정규화
    # 1) 첫 프레임 골반 중심을 원점으로
    # 2) 엉덩이선(왼->오른)이 +x를 향하도록 y축 회전
    # 3) 몸통 길이로 나눠 크기 맞춤
    w = win.copy()
    mid_hip = (w[:, L_HIP] + w[:, R_HIP]) / 2              # (T, 3)
    w = w - mid_hip[0][None, None, :]

    hip_vec = (w[:, R_HIP] - w[:, L_HIP]).mean(axis=0)      # (3,)
    angle = np.arctan2(hip_vec[2], hip_vec[0])              # x-z 평면 각도
    c, s = np.cos(angle), np.sin(angle)
    # y축 회전 행렬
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
    # 좌우 반전: x 부호 반전 + 좌우 관절 교환
    w = win.copy()
    w[..., 0] *= -1
    for a, b in LR_PAIRS:
        w[:, [a, b]] = w[:, [b, a]]
    return w


def to_features(windows, feature="raw"):
    # (N, T, 33, 3) -> (N, T, 99)
    if feature == "raw":
        out = windows
    elif feature == "norm":
        out = np.stack([normalize_view(w) for w in windows]) if len(windows) else windows
    else:
        raise ValueError(f"unknown feature: {feature}")
    return out.reshape(len(out), out.shape[1], 99).astype(np.float32)
