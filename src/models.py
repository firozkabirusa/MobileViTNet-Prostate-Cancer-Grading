"""
MobileViTNet and baseline backbones for prostate Gleason grading.

Author: Md Firoz Kabir
"""

import torch.nn as nn
from torchvision.models import (
    mobilenet_v2, MobileNet_V2_Weights,
    resnet50, ResNet50_Weights,
    densenet121, DenseNet121_Weights,
    efficientnet_b1, EfficientNet_B1_Weights,
    efficientnet_b7, EfficientNet_B7_Weights,
)

from mobilevit_block import MobileViTBlock

NUM_CLASSES = 6


class MobileViTNet(nn.Module):
    """
    MobileNetV2 stem for efficient local feature extraction, followed by two
    MobileViT blocks (Conv + Transformer fusion) and a global classifier head.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(*list(backbone.features.children())[:7])  # output: (B, 64, 28, 28)

        self.mvit1 = MobileViTBlock(in_channels=64, out_channels=96,
                                     patch_size=2, depth=2, heads=4, mlp_dim=192)
        self.down = nn.Sequential(
            nn.Conv2d(96, 96, 3, stride=2, padding=1, groups=96),
            nn.BatchNorm2d(96), nn.SiLU(),
        )
        self.mvit2 = MobileViTBlock(in_channels=96, out_channels=160,
                                     patch_size=2, depth=4, heads=4, mlp_dim=320)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(160, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.mvit1(x)
        x = self.down(x)
        x = self.mvit2(x)
        return self.head(x)


def build_resnet50(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_densenet121(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_efficientnet_b1(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = efficientnet_b1(weights=EfficientNet_B1_Weights.IMAGENET1K_V2)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_efficientnet_b7(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = efficientnet_b7(weights=EfficientNet_B7_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def get_model(name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    table = {
        "mobilevitnet": lambda: MobileViTNet(num_classes),
        "resnet50": lambda: build_resnet50(num_classes),
        "densenet121": lambda: build_densenet121(num_classes),
        "efficientnet_b1": lambda: build_efficientnet_b1(num_classes),
        "efficientnet_b7": lambda: build_efficientnet_b7(num_classes),
    }
    if name not in table:
        raise ValueError(f"unknown model {name!r}; choices: {list(table)}")
    return table[name]()
