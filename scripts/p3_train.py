"""
p3: train one experiment setting and save everything needed for the report.

Examples
  python scripts/p3_train.py --tag E0_baseline --model mlp --feature raw
  python scripts/p3_train.py --tag E1_norm     --model mlp --feature norm
  python scripts/p3_train.py --tag E2_cnn      --model cnn --feature norm

Each run writes results/<tag>/:
  metrics.json             accuracy / macro-F1 on val and test (window and video level)
  confusion_val.png        confusion matrix on validation windows
  confusion_test.png       confusion matrix on my own test videos
  curves.png               train/val loss and accuracy per epoch
  per_video.csv            prediction for every val/test video (for failure analysis)
and appends one row to results/experiments.csv. Model: checkpoints/<tag>.pth
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, mirror, to_features  # noqa: E402
from models import build_model  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "checkpoints"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="experiment name, e.g. E0_baseline")
    p.add_argument("--model", default="mlp", choices=["mlp", "cnn", "gru"])
    p.add_argument("--feature", default="raw", choices=["raw", "norm"])
    p.add_argument("--mirror", action="store_true", help="add left/right flipped copies of training windows")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--note", default="", help="one line: what changed and why")
    return p.parse_args()


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def evaluate(prob, y, vid):
    """window-level and video-level (average probability over the video's windows)."""
    if len(y) == 0:
        return None, []
    pred = prob.argmax(1)
    res = {"window_acc": float((pred == y).mean()),
           "window_f1": float(f1_score(y, pred, average="macro"))}
    rows = []
    for v in np.unique(vid):
        m = vid == v
        p = prob[m].mean(0)
        rows.append({"video": v, "true": int(y[m][0]), "pred": int(p.argmax()),
                     "conf": float(p.max()), "window_acc": float((pred[m] == y[m]).mean()),
                     "n_windows": int(m.sum())})
    res["video_acc"] = float(np.mean([r["true"] == r["pred"] for r in rows]))
    return res, rows


def save_cm(y, pred, names, path, title):
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm.tolist()


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(DATA_DIR / "windows.npz")
    labels = json.load(open(DATA_DIR / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    Xw_train, y_train = d["X_train"], d["y_train"]
    if a.mirror:  # augmentation: training only
        Xw_train = np.concatenate([Xw_train, np.stack([mirror(w) for w in Xw_train])])
        y_train = np.concatenate([y_train, y_train])

    X_train = to_features(Xw_train, a.feature)
    X_val, y_val, vid_val = to_features(d["X_val"], a.feature), d["y_val"], d["vid_val"]
    X_test, y_test, vid_test = to_features(d["X_test"], a.feature), d["y_test"], d["vid_test"]
    print(f"input tensor: train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                        batch_size=a.batch_size, shuffle=True)
    model = build_model(a.model, len(names), a.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    MODEL_DIR.mkdir(exist_ok=True)
    out = RESULT_DIR / a.tag
    out.mkdir(parents=True, exist_ok=True)
    ckpt = MODEL_DIR / f"{a.tag}.pth"

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_epoch = -1.0, 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        tl, tc = 0.0, 0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
        prob_val = predict(model, X_val, device)
        vl = float(nn.functional.nll_loss(torch.log(torch.from_numpy(prob_val) + 1e-9),
                                          torch.from_numpy(y_val)))
        va = float((prob_val.argmax(1) == y_val).mean())
        hist["train_loss"].append(tl / len(y_train)); hist["train_acc"].append(tc / len(y_train))
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        print(f"Epoch {epoch:02d}/{a.epochs} | train loss {tl/len(y_train):.4f} acc {tc/len(y_train):.3f}"
              f" | val loss {vl:.4f} acc {va:.3f}")
        if va > best_acc:  # same rule as the baseline: keep the best validation epoch
            best_acc, best_epoch = va, epoch
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    prob_val, prob_test = predict(model, X_val, device), predict(model, X_test, device)
    m_val, rows_val = evaluate(prob_val, y_val, vid_val)
    m_test, rows_test = evaluate(prob_test, y_test, vid_test)

    cms = {"val": save_cm(y_val, prob_val.argmax(1), names, out / "confusion_val.png", f"{a.tag} - val")}
    if len(y_test):
        cms["test"] = save_cm(y_test, prob_test.argmax(1), names, out / "confusion_test.png", f"{a.tag} - test")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val")
    ax[1].axvline(best_epoch - 1, ls="--", c="gray"); ax[1].set_title("accuracy"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150); plt.close(fig)

    with open(out / "per_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "video", "true", "pred", "conf", "window_acc", "n_windows"])
        w.writeheader()
        for split, rows in (("val", rows_val), ("test", rows_test)):
            for r in rows:
                w.writerow({"split": split, **r, "true": names[r["true"]], "pred": names[r["pred"]]})

    metrics = {"tag": a.tag, "args": vars(a), "labels": names, "n_params": n_params,
               "input_shape": list(X_train.shape[1:]), "best_epoch": best_epoch,
               "val": m_val, "test": m_test, "confusion": cms}
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)

    row = {"tag": a.tag, "model": a.model, "feature": a.feature, "mirror": a.mirror,
           "params": n_params, "best_epoch": best_epoch,
           "val_win_acc": round(m_val["window_acc"], 3), "val_f1": round(m_val["window_f1"], 3),
           "test_win_acc": round(m_test["window_acc"], 3) if m_test else "",
           "test_f1": round(m_test["window_f1"], 3) if m_test else "",
           "test_video_acc": round(m_test["video_acc"], 3) if m_test else "",
           "note": a.note}
    summary = RESULT_DIR / "experiments.csv"
    new = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)

    print(f"\n[{a.tag}] params {n_params}, best epoch {best_epoch}")
    print("  val :", m_val)
    print("  test:", m_test)
    print("  confusion (test, rows=true, cols=pred):", cms.get("test"))


if __name__ == "__main__":
    main()
