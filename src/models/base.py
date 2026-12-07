"""
src/models/base.py
──────────────────
Shared frozen ResNet18 backbone base class for fair model comparison.
Ensures both parameter weights and BatchNorm running statistics remain frozen.
"""

import torch
import torch.nn as nn
from torchvision import models


class FrozenResNet18Base(nn.Module):
    """Base module providing a strictly frozen ImageNet ResNet18 feature extractor."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features  # 512 for ResNet18

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()

    def train(self, mode: bool = True):
        """Keep the frozen backbone in eval mode so BatchNorm stats never drift."""
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract frozen 512-d feature vectors without tracking gradients."""
        with torch.no_grad():
            features = self.feature_extractor(x)
        return features.flatten(1)

    def count_parameters(self) -> dict:
        """Return total, trainable, and frozen parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}
