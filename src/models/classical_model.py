"""
src/models/classical_model.py
──────────────────────────────
Classical ResNet18 transfer learning baselines & bottleneck controls:
  1. ClassicalBaselineModel   : Frozen ResNet18 + Linear(512 -> n_classes) [1,539 params]
  2. LinearBottleneckModel    : Frozen ResNet18 + Linear(512 -> 4) -> Linear(4 -> n_classes) [2,067 params]
  3. ClassicalBottleneckModel : Frozen ResNet18 + Linear(512 -> 4) + Tanh
                                + Linear(4 -> 4) + Tanh + Linear(4 -> n_classes) [2,087 params]
"""

import torch
import torch.nn as nn

from .base import FrozenResNet18Base


class ClassicalBaselineModel(FrozenResNet18Base):
    """Frozen ResNet18 + Linear(512 -> n_classes) linear-probe baseline."""

    def __init__(self, n_classes: int = 3, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.classifier = nn.Linear(self.feature_dim, n_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)


class LinearBottleneckModel(FrozenResNet18Base):
    """
    Pure linear-bottleneck ablation: Linear(512 -> 4) -> Linear(4 -> n_classes).

    Tests whether a 4-d linear projection alone preserves separability without
    any classical nonlinearity or quantum circuit.
    """

    def __init__(self, n_classes: int = 3, n_bottleneck: int = 4, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.pre_bottleneck = nn.Linear(self.feature_dim, n_bottleneck)
        self.post_bottleneck = nn.Linear(n_bottleneck, n_classes)
        for layer in (self.pre_bottleneck, self.post_bottleneck):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.post_bottleneck(self.pre_bottleneck(features))


class ClassicalBottleneckModel(FrozenResNet18Base):
    """
    Classical bottleneck MLP control matched to HybridQTLModel.

    Replaces the 4-qubit VQC (24 params) with a classical 4->4 nonlinear layer
    (20 params) after the same Linear(512 -> 4) + Tanh bottleneck.
    """

    def __init__(self, n_classes: int = 3, n_bottleneck: int = 4, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.pre_bottleneck = nn.Sequential(
            nn.Linear(self.feature_dim, n_bottleneck),
            nn.Tanh(),
        )
        self.bottleneck_block = nn.Sequential(
            nn.Linear(n_bottleneck, n_bottleneck),
            nn.Tanh(),
        )
        self.post_bottleneck = nn.Linear(n_bottleneck, n_classes)
        for layer in (self.pre_bottleneck[0], self.bottleneck_block[0], self.post_bottleneck):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        z = self.pre_bottleneck(features)
        z = self.bottleneck_block(z)
        return self.post_bottleneck(z)
