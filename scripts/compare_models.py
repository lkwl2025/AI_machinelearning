import matplotlib.pyplot as plt

# 실행 로그에서 옮겨 적은 값
# (baseline_loss.png / cnn_loss.png 를 만든 바로 그 실행의 숫자)
epochs = range(1, 11)

baseline_val_loss = [0.1775, 0.1203, 0.0918, 0.0855, 0.0713,
                     0.0806, 0.0719, 0.0636, 0.0723, 0.0634]
baseline_val_acc = [94.80, 96.21, 97.06, 97.25, 97.81,
                    97.57, 97.74, 98.04, 97.83, 97.95]

cnn_val_loss = [0.0592, 0.0318, 0.0296, 0.0263, 0.0260,
                0.0286, 0.0240, 0.0265, 0.0233, 0.0256]
cnn_val_acc = [98.11, 98.88, 98.99, 99.09, 99.14,
               99.03, 99.27, 99.20, 99.28, 99.27]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# 왼쪽: Validation Loss
axes[0].plot(epochs, baseline_val_loss, marker="o", label="Baseline MLP")
axes[0].plot(epochs, cnn_val_loss, marker="s", label="CNN")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Validation Loss")
axes[0].set_title("Validation Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 오른쪽: Validation Accuracy
axes[1].plot(epochs, baseline_val_acc, marker="o", label="Baseline MLP")
axes[1].plot(epochs, cnn_val_acc, marker="s", label="CNN")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation Accuracy (%)")
axes[1].set_title("Validation Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# 오답 개수로 환산
for name, acc in [("Baseline MLP", baseline_val_acc[-1]),
                  ("CNN", cnn_val_acc[-1])]:
    errors = round((100 - acc) / 100 * 10000)
    print(f"{name}: {acc:.2f}%  →  10,000장 중 {errors}장 오답")