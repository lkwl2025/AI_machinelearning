"""
3D 모션 데이터 후처리.

제공된 높이 보정에 결측 보간 / 스파이크 제거 / 스무딩을 더했고,
단계를 따로 켜고 끌 수 있게 preset으로 나눴다.
한꺼번에 적용하면 어느 단계가 무엇을 고쳤는지 말할 수 없기 때문이다.

사용:
  python p1_2_post_processing.py --preset provided     # 제공된 방법만
  python p1_2_post_processing.py --preset ours         # 제안 방법
  python p1_2_post_processing.py --preset all          # 전체 조합 (비교용)
  python p1_2_post_processing.py --preset ours --visualize <name>   # viser 재생

출력 (data/processed/<name>/):
  <name>_raw.npy            후처리 전
  <name>_<preset>.npy       후처리 후 (분석 / viser)
  <name>_<preset>.npz       후처리 후 (p2_create_dataset.py 가 그대로 읽는 형식)
  <name>_<preset>.csv       Unity 시각화용
"""

import os
import sys
import json
import argparse
from glob import glob

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import a3_motion as M

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

PRESETS = {
    "provided": dict(do_drop_missing=True, do_interpolate=False,
                     do_median=False, smoother="none", do_height=True),

    "interp": dict(do_interpolate=True, do_median=False,
                   smoother="none", do_height=True),

    "interp_median": dict(do_interpolate=True, do_median=True, median_k=5,
                          smoother="none", do_height=True),

    "ma": dict(do_interpolate=True, do_median=False,
               smoother="moving_average", smoother_kwargs={"k": 5},
               do_height=True),

    "savgol": dict(do_interpolate=True, do_median=False,
                   smoother="savgol", smoother_kwargs={"window": 9, "poly": 2},
                   do_height=True),

    "one_euro": dict(do_interpolate=True, do_median=False,
                     smoother="one_euro",
                     smoother_kwargs={"min_cutoff": 1.0, "beta": 0.3},
                     do_height=True),

    "ours": dict(do_interpolate=True, do_median=True, median_k=5,
                 smoother="savgol", smoother_kwargs={"window": 9, "poly": 2},
                 do_height=True),

    "ours_noheight": dict(do_interpolate=True, do_median=True, median_k=5,
                          smoother="savgol",
                          smoother_kwargs={"window": 9, "poly": 2},
                          do_height=False),
}


def find_inputs():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    paths += sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz")))
    return [p for p in paths if not os.path.basename(p).startswith(".")]


def parse_args():
    p = argparse.ArgumentParser(description="post-process 3D motion data")
    p.add_argument("--preset", default="ours",
                   help=f"one of {sorted(PRESETS)}, or 'all'")
    p.add_argument("--input", action="append", default=None,
                   help="specific npz (default: everything under raw_keypoints)")
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--visualize", default=None,
                   help="play raw vs processed side by side in viser")
    return p.parse_args()


def process_one(path, preset_name, out_root):
    seq, vis, meta = M.load_motion(path)
    fps = float(meta.get("fps", 30.0))
    base = os.path.splitext(os.path.basename(path))[0]

    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)

    raw_path = os.path.join(out_dir, f"{base}_raw.npy")
    if not os.path.exists(raw_path):
        np.save(raw_path, seq)

    cfg = dict(PRESETS[preset_name])
    out, steps = M.postprocess(seq, fps=fps, **cfg)

    if np.isnan(out).any():
        raise RuntimeError("NaN remains after post-processing")

    vis_out = np.nan_to_num(vis, nan=0.0)
    if vis_out.shape[0] != out.shape[0]:
        keep = ~M.missing_mask(seq)
        vis_out = (vis_out[keep] if keep.sum() == out.shape[0]
                   else np.ones((out.shape[0], M.N_LANDMARKS)))

    np.save(os.path.join(out_dir, f"{base}_{preset_name}.npy"), out)
    M.save_motion_npz(os.path.join(out_dir, f"{base}_{preset_name}.npz"),
                      out, vis_out, {"fps": fps, "total_frames": out.shape[0]})
    M.export_unity_csv(out, os.path.join(out_dir, f"{base}_{preset_name}.csv"), vis_out)

    before = M.quality_report(seq, vis, fps)
    after = M.quality_report(out, vis_out, fps)
    with open(os.path.join(out_dir, f"{base}_{preset_name}_report.json"),
              "w", encoding="utf-8") as f:
        json.dump({"preset": preset_name, "steps": steps,
                   "config": {k: str(v) for k, v in cfg.items()},
                   "before": before, "after": after}, f, indent=2, ensure_ascii=False)

    print(f"  [{preset_name}] {' -> '.join(steps)}")
    for label, key, fmt in [("jitter (mean accel)", "mean_accel", "9.1f"),
                            ("bone length CV", "bone_cv_mean", "9.4f"),
                            ("missing frames", "missing_frames", "9d"),
                            ("foot y min", "foot_y_min", "9.4f")]:
        print(f"      {label:<20}{before[key]:>{fmt}}  ->{after[key]:>{fmt}}")


def main():
    args = parse_args()
    paths = args.input or find_inputs()

    if not paths:
        print(f"no npz under {RAW_KEYPOINTS_DIR}")
        print("run p1_create_raw_keypoints.py first.")
        return

    presets = sorted(PRESETS) if args.preset == "all" else [args.preset]
    for name in presets:
        if name not in PRESETS:
            raise SystemExit(f"unknown preset: {name} (use {sorted(PRESETS)} or 'all')")

    print(f"{len(paths)} input(s) / presets {presets}\n")
    for path in paths:
        print(os.path.relpath(path, ROOT))
        for name in presets:
            process_one(path, name, args.out)
        print()

    print("done. use a3_compare.py for the table, a3_diagnose.py for the plots.")

    if args.visualize:
        from utils.viser_test import PoseViser
        base = os.path.splitext(os.path.basename(args.visualize))[0]
        d = os.path.join(args.out, base)
        raw = np.nan_to_num(np.load(os.path.join(d, f"{base}_raw.npy")), nan=0.0)
        ref = np.load(os.path.join(d, f"{base}_{presets[-1]}.npy"))
        print(f"viser: left = raw, right = {presets[-1]}")
        PoseViser(fps=30).play_two_sequences(raw, ref)


if __name__ == "__main__":
    main()
