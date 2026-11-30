import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from pathlib import Path

torch.manual_seed(42)

# 실행 위치와 상관없이 final_project/data 를 사용 (MNIST가 이미 받아져 있음)
DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")


# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# 1. Normalize Image Data
X_train = train_dataset.data.float().unsqueeze(1) / 255.0
X_test = test_dataset.data.float().unsqueeze(1) / 255.0

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# # 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
# 6. Construct the CNN
model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # (N,1,28,28) -> (N,32,28,28)
    nn.ReLU(),
    nn.MaxPool2d(2),                              # -> (N,32,14,14)

    nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> (N,64,14,14)
    nn.ReLU(),
    nn.MaxPool2d(2),                              # -> (N,64,7,7)

    nn.Flatten(),                                 # -> (N, 64*7*7 = 3136)
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

EPOCHS = 10
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
train_losses = []
val_losses = []
val_accs = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:

        # Forward propagation
        outputs = model(images)

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)
    
    # -------------------------
    # Validation
    # -------------------------
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accs.append(val_accuracy)

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

CKPT_PATH = Path(__file__).resolve().parent.parent / "cnn_mnist.pth"
torch.save(model.state_dict(), CKPT_PATH)
print(f"모델 저장 완료: {CKPT_PATH}")

# -------------------------
# Loss Curve
# -------------------------
epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(6, 4))
plt.plot(epochs_range, train_losses, marker="o", label="Train Loss")
plt.plot(epochs_range, val_losses, marker="o", label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("CNN: Training vs Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("cnn_loss.png", dpi=150, bbox_inches="tight")
plt.show()

# -------------------------
# Prediction Visualization
# -------------------------
model.eval()

test_images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs = model(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.savefig("cnn_predictions.png", dpi=150, bbox_inches="tight")
plt.show()


# model_student = nn.Sequential(
   # TODO: Build your own MLP for MNIST classification
   # HINT: Use PyTorch documentation or an LLM
# )