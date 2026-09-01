"""
src/models/classical_model.py
──────────────────────────────
Classical ResNet18 baseline model.

Identical setup to the hybrid model (frozen backbone, same FC input dim)
but replaces the quantum circuit with a plain Linear(512 → n_classes) layer.
Trained under exactly the same conditions for a fair comparison.
"""

import torch
import torch.nn as nn
from torchvision import models


class ClassicalBaselineModel(nn.Module):
    """
    Classical Transfer Learning baseline.

    ResNet18 pre-trained on ImageNet (backbone frozen) + a single
    Linear(512 → n_classes) classifier. Equivalent parameter budget
    comparison point for the hybrid QTL model.
    """

    def __init__(self, n_classes: int = 3):
        super().__init__()

        # ── Backbone (frozen) ─────────────────────────────────────────────────
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_dim = backbone.fc.in_features  # 512

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # ── Classical classifier ──────────────────────────────────────────────
        self.classifier = nn.Linear(feature_dim, n_classes)

        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.feature_extractor(x)  # (batch, 512, 1, 1)
        features = features.flatten(1)             # (batch, 512)
        return self.classifier(features)           # (batch, n_classes)

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}
