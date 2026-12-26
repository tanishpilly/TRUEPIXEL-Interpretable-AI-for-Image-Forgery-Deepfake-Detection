"""
CIFAR-Adapted Lightweight Residual CNN for Native 32x32 AI-Generated Image Detection.

Unlike standard ImageNet ResNet18 (7x7 stride-2 stem + maxpool designed for 224x224),
this architecture preserves 32x32 spatial fidelity using a 3x3 stride-1 stem and no
initial max-pooling layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock32(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class CifakeResNet32(nn.Module):
    """Compact ResNet tailored for 32x32 inputs (~1.25M parameters)."""

    def __init__(self, num_classes: int = 2, base_channels: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        # 32x32 -> 32x32
        self.stage1 = nn.Sequential(
            BasicBlock32(c, c, stride=1, dropout=dropout * 0.5),
            BasicBlock32(c, c, stride=1),
        )
        # 32x32 -> 16x16
        self.stage2 = nn.Sequential(
            BasicBlock32(c, c * 2, stride=2, dropout=dropout * 0.75),
            BasicBlock32(c * 2, c * 2, stride=1),
        )
        # 16x16 -> 8x8
        self.stage3 = nn.Sequential(
            BasicBlock32(c * 2, c * 4, stride=2, dropout=dropout),
            BasicBlock32(c * 4, c * 4, stride=1),
        )
        # 8x8 -> 4x4
        self.stage4 = nn.Sequential(
            BasicBlock32(c * 4, c * 4, stride=2, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(c * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)
