# 실험에 쓴 모델. 입력 (B, 30, 99), 출력 logits
# MLP: 제공 베이스라인 / CNN: 시간축 1D conv / GRU: 순서대로 읽는 RNN
import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    def __init__(self, in_features=99, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))  # (B, hidden, T)
        h = h.mean(dim=2)                 # 시간축 평균
        return self.head(h)


class ActionGRU(nn.Module):
    def __init__(self, in_features=99, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(in_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)                # 마지막 hidden state
        return self.head(h[-1])


def build_model(name, num_classes, dropout=None):
    if name == "mlp":
        return ActionMLP(num_classes=num_classes, dropout=0.0 if dropout is None else dropout)
    if name == "cnn":
        return ActionCNN(num_classes=num_classes, dropout=0.3 if dropout is None else dropout)
    if name == "gru":
        return ActionGRU(num_classes=num_classes, dropout=0.3 if dropout is None else dropout)
    raise ValueError(name)
