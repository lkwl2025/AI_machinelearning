"""
Unity 시각화용 CSV를 before/after 쌍으로 모은다.

data/processed/<name>/ 의 _raw.npy 와 _<preset>.npy 를 읽어
data/unity_demo/ 에 번호를 붙여 저장한다. Unity의 CSV Loader가
폴더 안의 파일을 인덱스로 고르므로, 번호 순서가 곧 선택 순서가 된다.

  python a3_export_unity.py
  python a3_export_unity.py --preset savgol
"""

import os
import argparse
from glob import glob

import numpy as np

import a3_motion as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "unity_demo")


def parse_args():
    p = argparse.ArgumentParser(description="export before/after CSV pairs for Unity")
    p.add_argument("--preset", default="ours")
    p.add_argument("--processed", default=PROCESSED)
    p.add_argument("--out", default=OUT)
    return p.parse_args()


def main():
    args = parse_args()
    bases = sorted(os.path.basename(p) for p in glob(os.path.join(args.processed, "*"))
                   if os.path.isdir(p))
    if not bases:
        print(f"nothing under {args.processed}")
        return

    os.makedirs(args.out, exist_ok=True)
    i = 1
    for base in bases:
        d = os.path.join(args.processed, base)
        raw_path = os.path.join(d, f"{base}_raw.npy")
        proc_path = os.path.join(d, f"{base}_{args.preset}.npy")
        if not (os.path.exists(raw_path) and os.path.exists(proc_path)):
            print(f"[skip] {base}: missing raw or {args.preset}")
            continue

        label = base.lower()[:20]
        pairs = [("raw", np.nan_to_num(np.load(raw_path), nan=0.0)),
                 (args.preset, np.load(proc_path))]
        for tag, seq in pairs:
            path = os.path.join(args.out, f"{i:02d}_{label}_{tag}.csv")
            M.export_unity_csv(seq, path)
            foot_min = seq[:, [M.L_FOOT, M.R_FOOT], 1].min()
            print(f"  [{i - 1}] {os.path.basename(path)}  "
                  f"frames={seq.shape[0]}  foot_y_min={foot_min:+.4f}")
            i += 1

    print(f"\nsaved to {args.out}")
    print("Unity: Play -> CSV Loader: Load CSV File Directory -> 이 폴더 선택 "
          "-> 인덱스 입력 -> Import CSV -> reset & play animation")


if __name__ == "__main__":
    main()
