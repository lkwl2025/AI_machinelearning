"""
p6: figures for the final report, built only from files already in results/ and
data/ (no retraining). Run after p3 (and p5) have produced results/<tag>/.

  python scripts/p6_report_figures.py

Writes results/figures/:
  01_experiments.png       test window accuracy per experiment (mean +- std over seeds)
  02_view_accuracy.png     front / diagonal / side accuracy for E0, E1, E4
  03_confusion_E0_E1_E4.png  test confusion matrices side by side
  04_loso_heatmap.png      person x (class, view) accuracy, each person held out (LOSO, mirror)
  05_loso_mirror.png       LOSO accuracy per person, without vs with mirror augmentation
  06_failure_timeline.png  window-by-window class probability, p4_lunge_side vs p1_lunge_side
  07_lead_leg.png          lunge accuracy split by which leg is in front (p1 vs p4)
  dataset_stats.csv        windows per class and split
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, L_HIP, R_HIP, load_raw_keypoints, make_windows,  # noqa: E402
                    normalize_view, to_features)
from models import build_model  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Korean font if one is installed (macOS: AppleGothic), otherwise default
for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic",
             "Noto Sans CJK KR", "WenQuanYi Zen Hei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "font.size": 11, "savefig.dpi": 200})

BLUE, ORANGE, AQUA, RED, GRAY = "#257de0", "#f47230", "#00b894", "#ec4647", "#9c9c9c"
CLASS_COLOR = {"jumping_jack": BLUE, "lunge": ORANGE, "squat": AQUA}
LABELS = ["jumping_jack", "lunge", "squat"]
KO = {"jumping_jack": "점핑잭", "lunge": "런지", "squat": "스쿼트",
      "front": "정면", "diag": "대각선", "side": "측면"}

exp = pd.read_csv(RES / "experiments.csv")
acc = dict(zip(exp["tag"], exp["test_win_acc"]))


def mean_std(tags):
    v = np.array([acc[t] for t in tags]) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


# ---------------------------------------------------------------- 01 experiments
rows = [
    ("E0\n베이스라인\n(원본 좌표)", ["E0_baseline_test"], GRAY),
    ("E1\n시점 정규화", ["E1_norm", "E1_norm_s1", "E1_norm_s2"], BLUE),
    ("E2\n1D-CNN", ["E2_cnn_norm"], GRAY),
    ("E2\nGRU", ["E2b_gru_norm"], GRAY),
    ("E3\n직접 촬영 추가", ["E3_self_mlp_norm", "E3_self_mlp_norm_s1", "E3_self_mlp_norm_s2"], BLUE),
    ("E4 (최종)\n좌우 반전 증강", ["E4_mirror_s42", "E4_mirror_s1", "E4_mirror_s2"], ORANGE),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (name, tags, c) in enumerate(rows):
    m, s, n = mean_std(tags)
    ax.bar(i, m, width=0.6, color=c, zorder=2)
    if n > 1:
        ax.errorbar(i, m, yerr=s, color="#191919", capsize=5, lw=1.5, zorder=3)
    ax.text(i, m + (s if n > 1 else 0) + 1.2,
            f"{m:.1f}" + (f" ± {s:.1f}" if n > 1 else ""), ha="center", fontsize=10)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
ax.set_ylim(50, 100)
ax.set_ylabel("테스트 구간 정확도 (%)")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.set_title("처음 보는 사람(p1, p4) 테스트 정확도. 막대 위 숫자는 seed 3회 평균 ± 표준편차 (E0·E2는 1회)",
             fontsize=10, loc="left", color="#666666")
fig.tight_layout()
fig.savefig(OUT / "01_experiments.png")
plt.close(fig)

# ---------------------------------------------------------------- 02 view accuracy


def view_acc(tags):
    dfs = [pd.read_csv(RES / t / "per_view.csv") for t in tags]
    out = {}
    for v in ["front", "diag", "side"]:
        out[v] = np.mean([d[(d.group == "view") & (d.name == v)].window_acc.iloc[0] for d in dfs]) * 100
    return out


series = [("E0 베이스라인", view_acc(["E0_baseline_test"]), GRAY),
          ("E1 시점 정규화", view_acc(["E1_norm", "E1_norm_s1", "E1_norm_s2"]), BLUE),
          ("E4 최종", view_acc(["E4_mirror_s42", "E4_mirror_s1", "E4_mirror_s2"]), ORANGE)]
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.26
for k, (name, d, c) in enumerate(series):
    xs = np.arange(3) + (k - 1) * (w + 0.02)
    vals = [d[v] for v in ["front", "diag", "side"]]
    ax.bar(xs, vals, width=w, color=c, label=name, zorder=2)
    for x, val in zip(xs, vals):
        ax.text(x, val + 1, f"{val:.1f}", ha="center", fontsize=9)
ax.set_xticks(range(3), [KO[v] for v in ["front", "diag", "side"]])
ax.set_ylim(50, 105)
ax.set_ylabel("테스트 구간 정확도 (%)")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(OUT / "02_view_accuracy.png")
plt.close(fig)

# ---------------------------------------------------------------- 03 confusion
mats = []
for tag, title in [("E0_baseline_test", "E0 베이스라인"), ("E1_norm", "E1 시점 정규화"),
                   ("E4_mirror_s42", "E4 최종 (seed 42)")]:
    m = json.load(open(RES / tag / "metrics.json"))["confusion"]["test"]
    mats.append((title, np.array(m), json.load(open(RES / tag / "metrics.json"))["test"]["window_acc"]))
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, (title, m, a) in zip(axes, mats):
    pct = m / m.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j]}\n{pct[i, j]*100:.0f}%", ha="center", va="center",
                    color="white" if pct[i, j] > 0.6 else "#191919", fontsize=10)
    names = [KO[c] for c in LABELS]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title(f"{title}  ·  {a*100:.1f}%", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "03_confusion_E0_E1_E4.png")
plt.close(fig)

# ---------------------------------------------------------------- 04 LOSO heatmap
people = ["p1", "p2", "p3", "p4"]
facing = {"p1": "왼쪽", "p2": "오른쪽", "p3": "왼쪽", "p4": "오른쪽"}
cols = [(c, v) for c in LABELS for v in ["front", "diag", "side"]]
grid = np.full((4, 9), np.nan)
for i, p in enumerate(people):
    d = pd.read_csv(RES / f"LOSO_mirror_{p}" / "per_video.csv")
    d = d[d.split == "test"]
    for j, (c, v) in enumerate(cols):
        r = d[d.video == f"{c}/{p}_{c}_{v}"]
        if len(r):
            grid[i, j] = r.window_acc.iloc[0] * 100
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.imshow(grid, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(4):
    for j in range(9):
        val = grid[i, j]
        ax.text(j, i, "-" if np.isnan(val) else f"{val:.0f}", ha="center", va="center",
                color="white" if val > 60 else ("#c0262a" if val < 50 else "#191919"),
                fontsize=11, fontweight="bold" if val < 50 else "normal")
ax.set_xticks(range(9), [f"{KO[c]}\n{KO[v]}" for c, v in cols], fontsize=9.5)
ax.set_yticks(range(4), [f"{p} (측면: {facing[p]})" for p in people])
for x in (2.5, 5.5):
    ax.axvline(x, color="white", lw=4)
ax.set_title("사람 한 명씩 빼고 학습했을 때(LOSO, 반전 증강) 그 사람 영상의 구간 정확도 (%)",
             fontsize=10, loc="left", color="#666666")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "04_loso_heatmap.png")
plt.close(fig)

# ---------------------------------------------------------------- 05 LOSO mirror
fig, ax = plt.subplots(figsize=(7.5, 4))
w = 0.36
for k, (pre, name, c) in enumerate([("LOSO_", "반전 없음", GRAY), ("LOSO_mirror_", "반전 증강 (최종)", ORANGE)]):
    vals = [acc[f"{pre}{p}"] * 100 for p in people]
    xs = np.arange(4) + (k - 0.5) * (w + 0.03)
    ax.bar(xs, vals, width=w, color=c, label=f"{name}  평균 {np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}", zorder=2)
    for x, val in zip(xs, vals):
        ax.text(x, val + 1, f"{val:.1f}", ha="center", fontsize=9)
ax.set_xticks(range(4), [f"{p}\n(측면: {facing[p]})" for p in people])
ax.set_ylim(50, 108)
ax.set_ylabel("빼놓은 사람의 구간 정확도 (%)")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
fig.savefig(OUT / "05_loso_mirror.png")
plt.close(fig)

# ---------------------------------------------------------------- 06 failure timeline
model = build_model("mlp", num_classes=3)
model.load_state_dict(torch.load(ROOT / "checkpoints" / "E4_mirror_s42.pth", map_location="cpu"))
model.eval()


def window_probs(npz):
    motion = load_raw_keypoints(npz)
    wins, starts = make_windows(motion)
    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(to_features(wins, "norm"))), 1).numpy()
    return np.array(starts) / 30.0 + 0.5, p, motion


clips = [("p1_lunge_side", "p1 측면 런지 (왼쪽을 보고 촬영) - 맞힘"),
         ("p4_lunge_side", "p4 측면 런지 (오른쪽을 보고 촬영) - 틀림")]
fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
motions = {}
for ax, (clip, title) in zip(axes, clips):
    t, p, motion = window_probs(ROOT / "data" / "self_keypoints" / "lunge" / f"{clip}.npz")
    motions[clip] = motion
    for k, c in enumerate(LABELS):
        ax.plot(t, p[:, k], color=CLASS_COLOR[c], lw=2, label=KO[c])
    wrong = p.argmax(1) != 1
    for x, bad in zip(t, wrong):
        if bad:
            ax.axvspan(x - 0.25, x + 0.25, color=RED, alpha=0.08, lw=0)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("확률")
    ax.set_title(f"{title}  ·  런지로 맞힌 구간 {np.mean(~wrong)*100:.0f}%", fontsize=10.5, loc="left")
axes[0].legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.32))
axes[1].set_xlabel("영상 시간 (초, 구간 중심)   ·   옅은 빨간 띠 = 런지가 아닌 다른 동작으로 예측한 구간")
fig.tight_layout()
fig.savefig(OUT / "06_failure_timeline.png")
plt.close(fig)

# ---------------------------------------------------------------- 07 lead leg
# Alternating lunge: in each window find the deepest frame (lowest pelvis) and call the
# leg whose knee is nearer the camera-depth front (larger z after normalisation) the
# lead leg. Simple heuristic, used only to split windows into two groups.


def lead_leg_accuracy(clip):
    motion = load_raw_keypoints(ROOT / "data" / "self_keypoints" / "lunge" / f"{clip}.npz")
    wins, _ = make_windows(motion)
    feats = to_features(wins, "norm")
    with torch.no_grad():
        pred = model(torch.from_numpy(feats)).argmax(1).numpy()
    n = feats.reshape(len(feats), 30, 33, 3)
    raw_hip_y = (wins[:, :, L_HIP, 1] + wins[:, :, R_HIP, 1]) / 2
    k = raw_hip_y.argmin(1)
    lead = np.where(n[np.arange(len(n)), k, 25, 2] > n[np.arange(len(n)), k, 26, 2], "L", "R")
    return {L: ((pred[lead == L] == 1).mean() * 100, int((lead == L).sum())) for L in "LR"}


groups = [("p1 측면", "p1_lunge_side"), ("p1 대각선", "p1_lunge_diag"),
          ("p4 측면", "p4_lunge_side"), ("p4 대각선", "p4_lunge_diag")]
res = {g: lead_leg_accuracy(c) for g, c in groups}
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.36
for k, (L, name, c) in enumerate([("L", "왼다리가 앞인 구간", BLUE), ("R", "오른다리가 앞인 구간", ORANGE)]):
    xs = np.arange(len(groups)) + (k - 0.5) * (w + 0.03)
    vals = [res[g][L][0] for g, _ in groups]
    ax.bar(xs, vals, width=w, color=c, label=name, zorder=2)
    for x, (g, _) in zip(xs, groups):
        v, cnt = res[g][L]
        ax.text(x, v + 1.5, f"{v:.0f}%\n(n={cnt})", ha="center", fontsize=8.5)
ax.set_xticks(range(len(groups)), [g for g, _ in groups])
ax.set_ylim(0, 115)
ax.set_ylabel("런지로 맞힌 구간 비율 (%)")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(OUT / "07_lead_leg.png")
plt.close(fig)
json.dump({g: {L: {"acc": round(v[0], 1), "n": v[1]} for L, v in r.items()} for g, r in res.items()},
          open(OUT / "07_lead_leg.json", "w"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- dataset stats
ds = ROOT / "data" / "dataset" / "windows.npz"
if ds.exists():
    d = np.load(ds)
    rows = []
    for split in ["train", "val", "test"]:
        y, vid = d[f"y_{split}"], d[f"vid_{split}"]
        for k, c in enumerate(LABELS):
            rows.append({"split": split, "class": c, "videos": len(np.unique(vid[y == k])),
                         "windows": int((y == k).sum())})
    pd.DataFrame(rows).to_csv(OUT / "dataset_stats.csv", index=False)

print("figures written to", OUT)
