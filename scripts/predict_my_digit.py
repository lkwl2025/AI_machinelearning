import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIGIT_DIR = ROOT / "my_digits"
CKPT_PATH = ROOT / "cnn_mnist.pth"

model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

model.load_state_dict(torch.load(CKPT_PATH))
model.eval()

def preprocess(path):
    img = Image.open(path).convert("L")      # 흑백으로
    a = np.array(img).astype(np.float32)

    # (1) 반전: 종이는 흰 바탕 검은 글씨, MNIST는 검은 바탕 흰 글씨
    a = 255.0 - a

    # (2) 이진화: 흐린 회색 배경을 0으로 눌러줌
    a[a < a.max() * 0.4] = 0

    # (3) 숫자가 있는 영역만 잘라내기 (bounding box)
    ys, xs = np.where(a > 0)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # (4) 긴 변을 20px로 맞춰 축소 (비율 유지)
    h, w = a.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(a).resize((new_w, new_h), Image.LANCZOS)
    a = np.array(small, dtype=np.float32)

    # (5) 28x28 캔버스 가운데에 배치
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = a

    # (6) 무게중심을 캔버스 중앙으로 이동
    cy, cx = np.argwhere(canvas > 0).mean(axis=0)
    shift_y, shift_x = int(round(14 - cy)), int(round(14 - cx))
    canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))

    # (7) 0~1로 정규화
    return canvas / 255.0

paths = sorted(DIGIT_DIR.glob("*.png"))
n = len(paths)

plt.figure(figsize=(3 * n, 3.5))

correct = 0
for i, p in enumerate(paths):
    arr = preprocess(p)
    x = torch.tensor(arr).unsqueeze(0).unsqueeze(0)   # (1,1,28,28)

    with torch.no_grad():
        probs = model(x)
    pred = int(torch.argmax(probs, dim=1))
    conf = float(probs[0, pred]) * 100

    true = int(p.stem)        # 파일명이 정답
    if pred == true:
        correct += 1

    plt.subplot(1, n, i + 1)
    plt.imshow(arr, cmap="gray")
    plt.title(f"Pred: {pred} ({conf:.1f}%)\nActual: {true}",
              color="green" if pred == true else "red")
    plt.axis("off")

    print(f"{p.name}: 예측 {pred} (확신도 {conf:.1f}%) / 정답 {true}")

print(f"\n정확도: {correct}/{n}")

plt.tight_layout()
plt.savefig(ROOT / "my_digits_result.png", dpi=150, bbox_inches="tight")
plt.show()