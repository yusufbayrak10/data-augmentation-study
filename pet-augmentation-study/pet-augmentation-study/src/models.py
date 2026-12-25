"""Model zoo: two ImageNet-pretrained ResNets and a from-scratch small CNN."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    resnet18,
    resnet50,
)

MODELS = ("smallcnn", "resnet18", "resnet50")


class SmallCNN(nn.Module):
    """Strided stem + four conv blocks, global average pooling (~2.35M params).

    Channels 32 -> 64 -> 128 -> 256 -> 256. The 3x3 stem with stride 2 keeps the
    high-resolution layers cheap, which matters because this model carries the
    from-scratch overfitting story and has to run 72 times.
    """

    def __init__(self, num_classes: int = 37):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            block(32, 64),
            block(64, 128),
            block(128, 256),
            block(256, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(name: str, num_classes: int = 37, pretrained: bool = True) -> nn.Module:
    if name == "smallcnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
    elif name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet50(weights=weights)
    else:
        raise ValueError(f"unknown model {name!r}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
