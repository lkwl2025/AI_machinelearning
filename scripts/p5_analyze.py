"""
p5: per-view / per-person breakdown of the TEST split for one or more experiments.

Reads results/<tag>/per_video.csv (written by p3_train.py). Every row there has the
window accuracy and the number of windows of one video, so the accuracy of a group
(view or person) is the window-weighted mean over its videos. No model is needed.

Video names look like  <class>/p<N>_<class>_<view>   e.g. lunge/p1_lunge_side

Writes results/<tag>/per_view.csv and prints a table.

Run:  python scripts/p5_analyze.py E1_norm E2_cnn_norm
      python scripts/p5_analyze.py            (all tags that have per_video.csv)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

RESULT_DIR = ROOT / "results"


def analyze(tag):
    df = pd.read_csv(RESULT_DIR / tag / "per_video.csv")
    df = df[df["split"] == "test"].copy()
    if df.empty:
        print(f"[{tag}] no test videos")
        return None
    stem = df["video"].str.split("/").str[-1]
    df["person"] = stem.str.split("_").str[0]
    df["view"] = stem.str.split("_").str[-1]
    df["correct"] = df["window_acc"] * df["n_windows"]

    rows = []
    for kind in ("view", "person"):
        for key, g in df.groupby(kind):
            rows.append({"group": kind, "name": key,
                         "window_acc": round(g["correct"].sum() / g["n_windows"].sum(), 3),
                         "video_acc": round((g["true"] == g["pred"]).mean(), 3),
                         "n_videos": len(g), "n_windows": int(g["n_windows"].sum())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / tag / "per_view.csv", index=False)

    print(f"\n[{tag}] test, window-weighted")
    print(out.to_string(index=False))
    wrong = df[df["true"] != df["pred"]]
    if len(wrong):
        print("  wrong videos:")
        for _, r in wrong.iterrows():
            print(f"    {r['video']}: pred {r['pred']} (conf {r['conf']:.2f}, window_acc {r['window_acc']:.2f})")
    return out


if __name__ == "__main__":
    tags = sys.argv[1:] or sorted(p.parent.name for p in RESULT_DIR.glob("*/per_video.csv"))
    for t in tags:
        analyze(t)
