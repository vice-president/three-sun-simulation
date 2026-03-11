from __future__ import annotations

import torch
from torch import nn


class Hetero1DNet(nn.Module):
    def __init__(self, channels: list[int], n_classes: int = 10):
        super().__init__()
        blocks = []
        in_ch = 1
        for ch in channels:
            blocks += [nn.Conv1d(in_ch, ch, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2)]
            in_ch = ch
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels[-1], n_classes),
        )

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        feat = self.backbone(x)
        logits = self.head(feat)
        if return_feat:
            return logits, feat
        return logits


def build_model(kind: str, n_classes: int = 10) -> Hetero1DNet:
    presets = {
        "tiny": [16, 32],
        "small": [32, 64],
        "medium": [32, 64, 128],
        "large": [64, 128, 256],
    }
    if kind not in presets:
        raise ValueError(f"Unknown model kind: {kind}")
    return Hetero1DNet(channels=presets[kind], n_classes=n_classes)
