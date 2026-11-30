"""
p1_2_post_processing.py --preset all 의 결과를 한 표로 모으고 막대그래프를 그린다.

  python p1_2_post_processing.py --preset all
  python a3_compare.py                 # processed 아래 전부
  python a3_compare.py --base clip     # 특정 영상만
"""

import os
import json
import argparse
import warnings
from glob import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")

METRICS = [
    ("frames", "프레임 수", None),
    ("missing_frames", "결측 프레임", True),
    ("mean_accel", "지터(평균 가속도)", True),
    ("p95_accel", "가속도 상위5%", True),
    ("bone_cv_mean", "뼈길이 변동계수", True),
    ("foot_y_min", "발 y 최솟값", None),
    ("foot_y_std", "발 y 표준편차", None),
    ("mean_speed", "평균 속도(동작 크기)", None),
]

ORDER = ["provided", "interp", "interp_median", "ma", "savgol",
         "one_euro", "ours_noheight", "ours"]


def parse_args():
    p = argparse.ArgumentParser(description="compare post-processing presets")
    p.add_argument("--base", default=None)
    p.add_argument("--processed", default=PROCESSED)
    p.add_argument("--out", default=os.path.join(ROOT, "report"))
    return p.parse_args()


def collect(base_dir):
    rows, before = {}, None
    for path in sorted(glob(os.path.join(base_dir, "*_report.json"))):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        rows[d["preset"]] = {"after": d["after"], "steps": d["steps"]}
        before = d["before"]
    return before, rows


def make_table(before, rows, presets):
    header = ["지표", "RAW (후처리 전)"] + presets
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for key, name, lower_better in METRICS:
        if key not in before:
            continue
        best = None
        if lower_better:
            vals = [rows[p]["after"].get(key) for p in presets]
            vals = [v for v in vals if isinstance(v, (int, float))]
            best = min(vals) if vals else None
        cells = [name, f"{before[key]}"]
        for p in presets:
            v = rows[p]["after"].get(key, "-")
            cells.append(f"**{v}**" if best is not None and v == best else f"{v}")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "적용 단계", "", "| preset | 단계 |", "|---|---|"]
    lines += [f"| {p} | {' → '.join(rows[p]['steps'])} |" for p in presets]
    return "\n".join(lines)


def make_chart(before, rows, presets, out_png, title):
    specs = [("mean_accel", "jitter (mean |accel|)  lower=better"),
             ("bone_cv_mean", "bone length CV  lower=better"),
             ("mean_speed", "mean speed (motion preserved)")]
    names = ["RAW"] + presets

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, sub) in zip(axes, specs):
        vals = [before.get(key, np.nan)] + [rows[p]["after"].get(key, np.nan)
                                            for p in presets]
        colors = ["#888"] + ["#4c78a8"] * len(presets)
        if "ours" in presets:
            colors[1 + presets.index("ours")] = "#e45756"
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_title(sub, fontsize=10)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    args = parse_args()
    bases = ([args.base] if args.base else
             sorted(os.path.basename(p) for p in glob(os.path.join(args.processed, "*"))
                    if os.path.isdir(p)))
    if not bases:
        print(f"nothing under {args.processed}")
        print("run p1_2_post_processing.py --preset all first.")
        return

    os.makedirs(args.out, exist_ok=True)
    sections = []

    for base in bases:
        before, rows = collect(os.path.join(args.processed, base))
        if not rows:
            print(f"[skip] no report json: {base}")
            continue

        presets = ([p for p in ORDER if p in rows] +
                   [p for p in sorted(rows) if p not in ORDER])
        table = make_table(before, rows, presets)
        make_chart(before, rows, presets,
                   os.path.join(args.out, f"compare_{base}.png"), base)

        sections.append(f"## {base}\n\n{table}\n\n![compare](compare_{base}.png)\n")
        print(f"\n=== {base} ===\n{table}")

    out_md = os.path.join(args.out, "comparison.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# 후처리 전후 비교\n\n" + "\n\n".join(sections))
    print(f"\nsaved: {out_md}")


if __name__ == "__main__":
    main()
