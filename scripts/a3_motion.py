"""
모션 데이터 입출력, 품질 지표, 후처리 필터.
p1_2_post_processing.py / a3_diagnose.py / a3_compare.py 가 공용으로 쓴다.
의존성은 numpy, pandas 뿐이다.
"""

import os
import warnings

import numpy as np
import pandas as pd

N_LANDMARKS = 33

NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

BONES = [
    ("L_upperarm", L_SHOULDER, L_ELBOW),
    ("L_forearm", L_ELBOW, L_WRIST),
    ("R_upperarm", R_SHOULDER, R_ELBOW),
    ("R_forearm", R_ELBOW, R_WRIST),
    ("shoulders", L_SHOULDER, R_SHOULDER),
    ("hips", L_HIP, R_HIP),
    ("L_torso", L_SHOULDER, L_HIP),
    ("R_torso", R_SHOULDER, R_HIP),
    ("L_thigh", L_HIP, L_KNEE),
    ("L_shin", L_KNEE, L_ANKLE),
    ("R_thigh", R_HIP, R_KNEE),
    ("R_shin", R_KNEE, R_ANKLE),
    ("L_foot", L_ANKLE, L_FOOT),
    ("R_foot", R_ANKLE, R_FOOT),
]

LONG_COLS = ["frame", "landmark", "x", "y", "z", "visibility"]


def load_motion(path):
    """npz(long format) 또는 npy(T,33,3)를 읽어 (seq, vis, meta)를 돌려준다."""
    path = str(path)

    if path.endswith(".npy"):
        seq = np.load(path).astype(np.float64)
        if seq.ndim != 3 or seq.shape[1:] != (N_LANDMARKS, 3):
            raise ValueError(f"expected (T,33,3), got {seq.shape}")
        return seq, np.ones(seq.shape[:2]), {}

    z = np.load(path, allow_pickle=True)
    df = pd.DataFrame(np.asarray(z["data"], dtype=np.float64), columns=LONG_COLS)

    meta = {k: z[k].item() for k in
            ("fps", "total_frames", "detected_frames", "width", "height")
            if k in z.files}
    if "missing_frames" in z.files:
        meta["missing_frames_list"] = z["missing_frames"].tolist()

    frames = np.sort(df["frame"].unique())
    meta["frame_index_gaps"] = (
        int((frames.max() - frames.min() + 1) - len(frames)) if len(frames) else 0
    )

    seq = np.full((len(frames), N_LANDMARKS, 3), np.nan)
    vis = np.zeros((len(frames), N_LANDMARKS))
    pos = {f: i for i, f in enumerate(frames)}
    idx = df["frame"].map(pos).to_numpy().astype(int)
    lm = df["landmark"].to_numpy().astype(int)
    seq[idx, lm, 0] = df["x"].to_numpy()
    seq[idx, lm, 1] = df["y"].to_numpy()
    seq[idx, lm, 2] = df["z"].to_numpy()
    vis[idx, lm] = df["visibility"].to_numpy()

    meta.setdefault("fps", 30.0)
    return seq, vis, meta


def save_motion_npz(path, seq, vis=None, meta=None):
    """(T,33,3)을 p1/p2와 같은 long format npz로 저장한다."""
    T = seq.shape[0]
    if vis is None:
        vis = np.ones((T, N_LANDMARKS))

    flat = seq.reshape(-1, 3)
    arr = np.column_stack([
        np.repeat(np.arange(T), N_LANDMARKS),
        np.tile(np.arange(N_LANDMARKS), T),
        flat[:, 0], flat[:, 1], flat[:, 2], vis.reshape(-1),
    ]).astype(np.float64)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    extra = {k: np.asarray(meta[k]) for k in ("fps", "total_frames", "detected_frames")
             if meta and k in meta}
    np.savez(path, data=arr, **extra)
    return path


def export_unity_csv(seq, path, vis=None):
    T = seq.shape[0]
    if vis is None:
        vis = np.ones((T, N_LANDMARKS))

    rows = [[t, j, float(seq[t, j, 0]), float(seq[t, j, 1]), float(seq[t, j, 2]),
             float(vis[t, j])]
            for t in range(T) for j in range(N_LANDMARKS)]

    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=LONG_COLS).to_csv(path, index=False, encoding="utf-8")
    return path


def missing_mask(seq):
    return np.isnan(seq).all(axis=(1, 2))


def speed_accel(seq, fps=30.0):
    """속도와 가속도의 크기. 실제 동작은 저주파, 추정 떨림은 고주파라 가속도를 키운다."""
    dt = 1.0 / max(fps, 1e-6)
    v = np.diff(seq, axis=0) / dt
    a = np.diff(seq, n=2, axis=0) / (dt ** 2)
    return np.linalg.norm(v, axis=-1), np.linalg.norm(a, axis=-1)


def bone_lengths(seq):
    out = np.full((seq.shape[0], len(BONES)), np.nan)
    for i, (_, a, b) in enumerate(BONES):
        out[:, i] = np.linalg.norm(seq[:, a] - seq[:, b], axis=-1)
    return out


def quality_report(seq, vis=None, fps=30.0):
    T = seq.shape[0]
    miss = missing_mask(seq)
    v, a = speed_accel(seq, fps)

    bl = bone_lengths(seq)
    with np.errstate(invalid="ignore"):
        bl_mean = np.nanmean(bl, axis=0)
        bl_std = np.nanstd(bl, axis=0)
        bl_cv = bl_std / np.where(bl_mean == 0, np.nan, bl_mean)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        foot_y = np.nanmin(seq[:, [L_FOOT, R_FOOT], 1], axis=1)

    rep = {
        "frames": int(T),
        "fps": round(float(fps), 2),
        "missing_frames": int(miss.sum()),
        "missing_ratio": round(float(miss.mean()), 4) if T else 0.0,
        "mean_speed": round(float(np.nanmean(v)), 4),
        "mean_accel": round(float(np.nanmean(a)), 2),
        "p95_accel": round(float(np.nanpercentile(a, 95)), 2),
        "bone_cv_mean": round(float(np.nanmean(bl_cv)), 4),
        "bone_cv_max": round(float(np.nanmax(bl_cv)), 4),
        "bone_cv_worst": BONES[int(np.nanargmax(bl_cv))][0],
        "foot_y_min": round(float(np.nanmin(foot_y)), 4),
        "foot_y_mean": round(float(np.nanmean(foot_y)), 4),
        "foot_y_std": round(float(np.nanstd(foot_y)), 4),
    }
    if vis is not None and vis.size:
        rep["mean_visibility"] = round(float(np.nanmean(vis)), 4)
        rep["low_visibility_ratio"] = round(float((vis < 0.5).mean()), 4)
    return rep


def drop_missing_frames(seq, vis=None):
    """검출 실패 프레임을 버린다. 원본 p1의 동작을 재현할 때 쓴다."""
    keep = ~missing_mask(seq)
    return (seq[keep], None) if vis is None else (seq[keep], vis[keep])


def interpolate_missing(seq):
    """NaN 구간을 시간축 선형 보간으로 메운다. 양끝은 가장 가까운 유효값으로 채운다."""
    out = seq.copy()
    T = out.shape[0]
    t = np.arange(T)
    for j in range(out.shape[1]):
        for c in range(3):
            y = out[:, j, c]
            good = ~np.isnan(y)
            if good.sum() == 0:
                out[:, j, c] = 0.0
            elif good.sum() < T:
                out[:, j, c] = np.interp(t, t[good], y[good])
    return out


def _sliding(seq, k):
    half = k // 2
    pad = np.pad(seq, ((half, half), (0, 0), (0, 0)), mode="edge")
    return np.stack([pad[i:i + seq.shape[0]] for i in range(k)], axis=0)


def median_filter(seq, k=5):
    """한두 프레임만 튀는 스파이크를 제거한다. 평균과 달리 튄 값에 끌려가지 않는다."""
    if k <= 1:
        return seq.copy()
    k += (k % 2 == 0)
    return np.median(_sliding(seq, k), axis=0)


def moving_average(seq, k=5):
    if k <= 1:
        return seq.copy()
    k += (k % 2 == 0)
    return _sliding(seq, k).mean(axis=0)


def _savgol_coeffs(window, poly):
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    return np.linalg.pinv(np.vander(x, poly + 1, increasing=True))[0]


def savgol_filter(seq, window=9, poly=2):
    """창 안에서 다항식을 최소제곱으로 맞춘다. 이동평균보다 동작의 정점을 덜 깎는다."""
    if window % 2 == 0:
        window += 1
    if window <= poly + 1:
        window = poly + 3 + ((poly + 3) % 2 == 0)
    c = _savgol_coeffs(window, poly)
    half = window // 2
    pad = np.pad(seq, ((half, half), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(seq)
    for i in range(window):
        out += c[i] * pad[i:i + seq.shape[0]]
    return out


def one_euro_filter(seq, fps=30.0, min_cutoff=1.0, beta=0.3, d_cutoff=1.0):
    """느릴 때는 세게, 빠를 때는 약하게 깎는다. 고정 창 필터의 지연 문제를 피한다."""
    dt = 1.0 / max(fps, 1e-6)
    a_d = 1.0 / (1.0 + (1.0 / (2 * np.pi * d_cutoff)) / dt)

    out = np.empty_like(seq)
    out[0] = seq[0]
    dx_prev = np.zeros_like(seq[0])

    for t in range(1, seq.shape[0]):
        dx = (seq[t] - out[t - 1]) / dt
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2 * np.pi * cutoff)) / dt)
        out[t] = a * seq[t] + (1 - a) * out[t - 1]
        dx_prev = dx_hat
    return out


def height_correction(seq):
    """제공된 후처리. 두 발 중 낮은 쪽을 y=0으로 맞추고 음수를 clamp한다."""
    out = seq.copy()
    foot_y = np.minimum(out[:, L_FOOT, 1], out[:, R_FOOT, 1])
    out[:, :, 1] -= foot_y[:, None]
    out[:, :, 1] = np.maximum(out[:, :, 1], 0)
    return out


SMOOTHERS = {
    "none": lambda s, fps, **kw: s.copy(),
    "moving_average": lambda s, fps, k=5, **kw: moving_average(s, k),
    "savgol": lambda s, fps, window=9, poly=2, **kw: savgol_filter(s, window, poly),
    "one_euro": lambda s, fps, min_cutoff=1.0, beta=0.3, **kw:
        one_euro_filter(s, fps, min_cutoff, beta),
}


def postprocess(seq, fps=30.0, do_drop_missing=False, do_interpolate=True,
                do_median=False, median_k=5, smoother="savgol",
                smoother_kwargs=None, do_height=True):
    """
    단계별로 켜고 끌 수 있는 후처리.
    순서: 결측 보간 -> 스파이크 제거 -> 스무딩 -> 높이 보정.
    보간을 먼저 해야 NaN이 필터에 섞이지 않고,
    높이 보정을 마지막에 해야 발의 노이즈가 전신으로 퍼지지 않는다.
    """
    smoother_kwargs = smoother_kwargs or {}
    steps = []
    out = seq

    if do_drop_missing:
        out, _ = drop_missing_frames(out)
        steps.append("drop_missing")

    if do_interpolate:
        out = interpolate_missing(out)
        steps.append("interpolate")
    elif np.isnan(out).any():
        out = np.nan_to_num(out, nan=0.0)
        steps.append("nan->0")

    if do_median:
        out = median_filter(out, median_k)
        steps.append(f"median(k={median_k})")

    if smoother and smoother != "none":
        out = SMOOTHERS[smoother](out, fps, **smoother_kwargs)
        steps.append(f"{smoother}({smoother_kwargs})")

    if do_height:
        out = height_correction(out)
        steps.append("height_correction")

    return out, steps
