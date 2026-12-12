"""Neural networks built from scratch (random init, NO pre-trained weights).

Input to every model is a raw window  x: (B, WINDOW, 10)  in degrees
(5 joint angles + 5 ground-angle channels).  Feature construction and
standardisation live INSIDE the model (as buffers fitted on the training split),
so inference code never has to re-implement preprocessing.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import config as C


class InputFront(nn.Module):
    """Builds features from a raw window and standardises them.
    temporal=False -> current (last) frame only: 10 static channels
    temporal=True  -> whole window: 10 static + 5 angular-velocity channels
    """
    def __init__(self, temporal: bool):
        super().__init__()
        self.temporal = temporal
        n = 15 if temporal else 10
        self.n_features = n
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))

    def raw_features(self, x: torch.Tensor) -> torch.Tensor:
        ang = x[..., :5] / 180.0
        gnd = x[..., 5:] / 90.0
        if self.temporal:
            vel = torch.diff(ang, dim=1, prepend=ang[:, :1])
            return torch.cat([ang, gnd, vel], dim=-1)             # (B,T,15)
        return torch.cat([ang, gnd], dim=-1)[:, -1]               # (B,10)

    @torch.no_grad()
    def fit(self, x_train: torch.Tensor):
        f = self.raw_features(x_train).reshape(-1, self.n_features)
        self.mean.copy_(f.mean(0))
        self.std.copy_(f.std(0).clamp_min(1e-3))

    def forward(self, x):
        return (self.raw_features(x) - self.mean) / self.std


class MLP(nn.Module):
    """Fully-connected network on the current frame."""
    def __init__(self, hidden=(32,), dropout=0.0, batch_norm=False):
        super().__init__()
        self.front = InputFront(temporal=False)
        layers, d = [], self.front.n_features
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, C.N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.front(x))


class TemporalNet(nn.Module):
    """Conv1D feature extractor -> unidirectional GRU -> classifier.
    Unidirectional so the same network can run on a live, causal stream."""
    def __init__(self, conv_ch=64, gru_hidden=64, dropout=0.3):
        super().__init__()
        self.front = InputFront(temporal=True)
        cin = self.front.n_features
        self.conv1 = nn.Sequential(nn.Conv1d(cin, conv_ch, 5, padding=2),
                                   nn.BatchNorm1d(conv_ch), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv1d(conv_ch, conv_ch, 5, padding=2),
                                   nn.BatchNorm1d(conv_ch), nn.ReLU())
        self.pool = nn.MaxPool1d(2)
        self.gru = nn.GRU(conv_ch, gru_hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(gru_hidden + conv_ch, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, C.N_CLASSES))

    def forward(self, x):
        f = self.front(x).transpose(1, 2)              # (B,C,T)
        h = self.conv1(f)
        h = h + self.conv2(h)                          # residual connection
        h = self.pool(h)                               # (B,C,T/2)
        seq = h.transpose(1, 2)                        # (B,T/2,C)
        out, _ = self.gru(seq)
        feat = torch.cat([out[:, -1], seq.mean(1)], dim=1)   # last state + average pooling
        return self.head(self.drop(feat))


def init_weights(m: nn.Module):
    """Explicit random initialisation (He-normal / Xavier / orthogonal)."""
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.GRU):
        for name, p in m.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)


def build_model(name: str) -> nn.Module:
    cfg = C.TRAIN_CFG[name]
    if name == "baseline":
        model = MLP(hidden=(32,), dropout=cfg["dropout"], batch_norm=cfg["batch_norm"])
    elif name == "improved":
        model = MLP(hidden=(128, 64, 32), dropout=cfg["dropout"], batch_norm=cfg["batch_norm"])
    elif name == "final":
        model = TemporalNet(conv_ch=64, gru_hidden=64, dropout=cfg["dropout"])
    else:
        raise ValueError(name)
    model.apply(init_weights)          # random init, never loads weights
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
