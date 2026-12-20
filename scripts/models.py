"""
Models compared in the experiments. All take x: (batch, 30, 99) and return logits.

ActionMLP  : provided baseline. Flattens 30 x 99 = 2970 numbers into one vector,
             so the order of frames is not built into the model.
ActionCNN  : 1D convolution along time. Each filter looks at 5 consecutive frames
             of all 99 coordinates, so it learns short motion patterns
             (e.g. "pelvis goes down then up") wherever they occur in the window.
ActionGRU  : recurrent model that reads the 30 frames in order.
"""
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
        h = h.mean(dim=2)                 # global average over time
        return self.head(h)


class ActionGRU(nn.Module):
    def __init__(self, in_features=99, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(in_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)                # h: (1, B, hidden) last hidden state
        return self.head(h[-1])


def build_model(name, num_classes, dropout=None):
    if name == "mlp":
        return ActionMLP(num_classes=num_classes, dropout=0.0 if dropout is None else dropout)
    if name == "cnn":
        return ActionCNN(num_classes=num_classes, dropout=0.3 if dropout is None else dropout)
    if name == "gru":
        return ActionGRU(num_classes=num_classes, dropout=0.3 if dropout is None else dropout)
    raise ValueError(name)
