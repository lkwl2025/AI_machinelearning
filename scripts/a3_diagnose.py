"""
모션 데이터의 문제를 그림과 숫자로 확인한다.
파일을 여러 개 넘기면 그대로 before/after 비교가 된다.

  python a3_diagnose.py -i ../data/raw_keypoints/squat/clip.npz -l RAW -o ../report/raw

  python a3_diagnose.py \
      -i ../data/raw_keypoints/squat/clip.npz        -l RAW \
      -i ../data/processed/clip/clip_provided.npy    -l PROVIDED \
      -i ../data/processed/clip/clip_ours.npy        -l OURS \
      -o ../report/clip
"""

import os
import json
import argparse
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import a3_motion as M

warnings.filterwarnings("ignore", category=RuntimeWarning)

JOINTS = {
    "r_wrist": M.R_WRIST, "l_wrist": M.L_WRIST,
    "r_ankle": M.R_ANKLE, "l_ankle": M.L_ANKLE,
    "r_knee": M.R_KNEE, "l_knee": M.L_KNEE,
    "r_foot": M.R_FOOT, "l_foot": M.L_FOOT,
    "nose": M.NOSE,
}

METRICS = [
    ("frames", "프레임 수"),
    ("missing_frames", "검출 실패 프레임"),
    ("missing_ratio", "실패 비율"),
    ("mean_visibility", "평균 visibility"),
    ("low_visibility_ratio", "visibility<0.5 비율"),
    ("mean_accel", "지터(평균 가속도)"),
    ("p95_accel", "가속도 상위5%"),
    ("bone_cv_mean", "뼈길이 변동계수 평균"),
    ("bone_cv_max", "뼈길이 변동계수 최대"),
    ("bone_cv_worst", "가장 불안정한 뼈"),
    ("foot_y_min", "발 y 최솟값"),
    ("foot_y_std", "발 y 표준편차"),
]


def parse_args():
    p = argparse.ArgumentParser(description="diagnose motion data quality")
    p.add_argument("-i", "--input", action="append", required=True)
    p.add_argument("-l", "--label", action="append", default=None)
    p.add_argument("-o", "--out", default="../report/diagnose")
    p.add_argument("-j", "--joint", default="r_wrist",
                   help=f"{sorted(JOINTS)} or 0-32")
    p.add_argument("--fps", type=float, default=None)
    return p.parse_args()


def resolve_joint(s):
    if s.isdigit():
        return int(s), f"joint{s}"
    if s.lower() not in JOINTS:
        raise SystemExit(f"unknown joint: {s}")
    return JOINTS[s.lower()], s.lower()


def main():
    args = parse_args()
    labels = list(args.label or [])
    while len(labels) < len(args.input):
        labels.append(os.path.basename(args.input[len(labels)]))

    joint_idx, joint_name = resolve_joint(args.joint)
    os.makedirs(args.out, exist_ok=True)

    loaded = []
    for path, label in zip(args.input, labels):
        seq, vis, meta = M.load_motion(path)
        fps = args.fps or float(meta.get("fps", 30.0))
        loaded.append({"label": label, "seq": seq, "vis": vis, "fps": fps,
                       "report": M.quality_report(seq, vis, fps)})

    lines = ["| 지표 | " + " | ".join(d["label"] for d in loaded) + " |",
             "|---|" + "---|" * len(loaded)]
    for key, ko in METRICS:
        if all(key not in d["report"] for d in loaded):
            continue
        lines.append(f"| {ko} | " +
                     " | ".join(str(d["report"].get(key, "-")) for d in loaded) + " |")
    table = "\n".join(lines)
    print("\n" + table + "\n")

    with open(os.path.join(args.out, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({d["label"]: d["report"] for d in loaded}, f,
                  indent=2, ensure_ascii=False)

    first = loaded[0]

    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    miss = M.missing_mask(first["seq"]).astype(float)
    ax[0].fill_between(np.arange(len(miss)), miss, step="mid", color="crimson", alpha=.7)
    ax[0].set_ylabel("detection\nfailed")
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].set_title(f"[{first['label']}] detection failure & visibility")
    if first["vis"].size:
        ax[1].plot(first["vis"].mean(axis=1), lw=1, label="mean")
        ax[1].plot(first["vis"][:, M.R_WRIST], lw=.8, alpha=.8, label="R_wrist")
        ax[1].plot(first["vis"][:, M.L_WRIST], lw=.8, alpha=.8, label="L_wrist")
        ax[1].axhline(0.5, color="gray", ls="--", lw=.8)
        ax[1].legend(fontsize=8, ncol=3)
    ax[1].set_ylabel("visibility")
    ax[1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "01_detection_visibility.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ci, cname in enumerate("xyz"):
        for d in loaded:
            axes[ci].plot(d["seq"][:, joint_idx, ci], lw=1, label=d["label"])
        axes[ci].set_ylabel(cname)
    axes[0].set_title(f"{joint_name} position over time")
    axes[0].legend(fontsize=8, ncol=len(loaded))
    axes[2].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"02_{joint_name}_xyz.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.4))
    for d in loaded:
        _, a = M.speed_accel(d["seq"], d["fps"])
        ax.plot(np.nanmean(a, axis=1), lw=1,
                label=f"{d['label']} (mean {d['report']['mean_accel']:.0f})")
    ax.set_title("acceleration magnitude (all joints mean) - higher = more jitter")
    ax.set_xlabel("frame")
    ax.set_ylabel("|accel|")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "03_jitter_accel.png"), dpi=140)
    plt.close(fig)

    names = [n for n, _, _ in M.BONES]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for d in loaded:
        worst = d["report"]["bone_cv_worst"]
        bi = names.index(worst) if worst in names else 1
        ax.plot(M.bone_lengths(d["seq"])[:, bi], lw=1, label=f"{d['label']} / {worst}")
    ax.set_title("bone length over time (should be constant for a real skeleton)")
    ax.set_xlabel("frame")
    ax.set_ylabel("length")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "04_bone_length.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.4))
    for d in loaded:
        ax.plot(np.nanmin(d["seq"][:, [M.L_FOOT, M.R_FOOT], 1], axis=1),
                lw=1, label=d["label"])
    ax.axhline(0, color="k", ls="--", lw=.8, label="ground (y=0)")
    ax.set_title("lower foot height - below 0 means the body is sunk into the ground")
    ax.set_xlabel("frame")
    ax.set_ylabel("y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "05_foot_height.png"), dpi=140)
    plt.close(fig)

    print(f"saved 5 plots + metrics.md/json -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
