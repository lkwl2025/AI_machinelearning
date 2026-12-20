"""
p2: keypoints -> windows, split by VIDEO (never by window).

  train / val : data/raw_keypoints/<class>/*.npz   (YouTube videos)
  self-filmed : data/self_keypoints/<class>/p<N>_<class>_<view>.npz
                (videos we filmed ourselves; p<N> = person id)
  test        : self-filmed videos of the people given in --test-subjects.
                A test person never appears in training or validation
                (subject-independent split).

Outputs (data/dataset/):
  X_train.npy, y_train.npy, X_val.npy, y_val.npy   (N, 30, 99)  <- same as the
                                                    provided baseline, raw coordinates
  windows.npz   raw windows (N, 30, 33, 3) + labels + video name of every window,
                for train / val / test. p3_train.py builds features from this file.
  labels.json, split.json (which video went where)

Run:  python scripts/p2_create_dataset.py --test-subjects p1
      python scripts/p2_create_dataset.py --test-subjects p1 --include-self
          (data experiment: also train on the self-filmed videos of the other people)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_raw_keypoints, make_windows  # noqa: E402

TRAIN_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints"
SELF_DIR = ROOT / "data" / "self_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

VAL_RATIO = 0.2
SEED = 42


def split_video_paths(paths, rng):
    """Split by video, not by individual window (windows overlap 50 %)."""
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def collect(paths, label, store):
    for path in paths:
        motion = load_raw_keypoints(path)
        wins, _ = make_windows(motion)
        if len(wins) == 0:
            print(f"  Skipped (too short): {path.name}")
            continue
        store["X"].append(wins)
        store["y"] += [label] * len(wins)
        store["vid"] += [f"{path.parent.name}/{path.stem}"] * len(wins)
        print(f"    {path.stem}: {len(motion)} frames -> {len(wins)} windows")


def stack(store):
    if not store["X"]:
        return (np.zeros((0, 30, 33, 3), np.float32), np.zeros(0, np.int64), np.array([], dtype=str))
    return (np.concatenate(store["X"]).astype(np.float32),
            np.asarray(store["y"], np.int64), np.asarray(store["vid"]))


def subject_of(path):
    return path.stem.split("_")[0]


def build_dataset(test_subjects=(), include_self=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in TRAIN_DIR.iterdir() if p.is_dir() and not p.name.startswith("_"))
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    stores = {k: {"X": [], "y": [], "vid": []} for k in ("train", "val", "test")}
    split_info = {}

    for d in class_dirs:
        label = labels[d.name]
        train_paths, val_paths = split_video_paths(sorted(d.glob("*.npz")), rng)
        self_paths = sorted((SELF_DIR / d.name).glob("*.npz")) if (SELF_DIR / d.name).exists() else []
        test_paths = [p for p in self_paths if subject_of(p) in test_subjects]
        if include_self:
            train_paths = train_paths + [p for p in self_paths if subject_of(p) not in test_subjects]
        if (TEST_DIR / d.name).exists():
            test_paths += sorted((TEST_DIR / d.name).glob("*.npz"))
        split_info[d.name] = {
            "train": [p.stem for p in train_paths],
            "val": [p.stem for p in val_paths],
            "test": [p.stem for p in test_paths],
        }
        print(f"\nClass {label}: {d.name}")
        for split, paths in (("train", train_paths), ("val", val_paths), ("test", test_paths)):
            print(f"  [{split}] {len(paths)} videos")
            collect(paths, label, stores[split])

    out = {}
    for split in ("train", "val", "test"):
        X, y, vid = stack(stores[split])
        out[f"X_{split}"], out[f"y_{split}"], out[f"vid_{split}"] = X, y, vid
    np.savez_compressed(OUTPUT_DIR / "windows.npz", **out)

    # same files as the provided baseline (flattened joints, raw coordinates)
    for split in ("train", "val"):
        X = out[f"X_{split}"]
        np.save(OUTPUT_DIR / f"X_{split}.npy", X.reshape(len(X), 30, 99))
        np.save(OUTPUT_DIR / f"y_{split}.npy", out[f"y_{split}"])

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    split_info["_settings"] = {"test_subjects": list(test_subjects), "include_self": include_self}
    with open(OUTPUT_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print("\nDataset created")
    for split in ("train", "val", "test"):
        y = out[f"y_{split}"]
        counts = {k: int((y == v).sum()) for k, v in labels.items()}
        print(f"  {split:5s}: {len(y):5d} windows  {counts}")
    print("  labels:", labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-subjects", nargs="*", default=[], help="person ids used only for test, e.g. p1")
    ap.add_argument("--include-self", action="store_true",
                    help="add the other people's self-filmed videos to TRAIN")
    a = ap.parse_args()
    build_dataset(tuple(a.test_subjects), a.include_self)
