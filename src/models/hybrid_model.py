"""
src/models/hybrid_model.py
──────────────────────────
Hybrid Quantum-Classical Transfer Learning Model.

Architecture:
  ResNet18 (frozen ImageNet weights)
    → Linear(512 → n_qubits) + Tanh  [pre-quantum layer]
    → Angle Encoding (RY rotations)
    → 4-Qubit VQC (2x StronglyEntanglingLayers)
    → Pauli-Z Measurement
    → Linear(n_qubits → n_classes)   [post-quantum layer]

Reference: Mari et al. (2020) arXiv:1912.08278
"""

import torch
import torch.nn as nn
import numpy as np
import pennylane as qml
from torchvision import models
import math


class DressedQuantumCircuit(nn.Module):
    """
    A 'dressed' quantum circuit: classical pre-layer → VQC → classical post-layer.

    The pre-layer compresses features to n_qubits dimensions and scales them
    to [-pi, pi] via Tanh for valid angle encoding. The post-layer maps the
    n_qubits expectation values to class logits.
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 2,
                 n_classes: int = 3, input_dim: int = 512,
                 device_name: str = "default.qubit"):
        super().__init__()
        self.n_qubits  = n_qubits
        self.n_layers  = n_layers
        self.n_classes = n_classes

        # ── Quantum device & circuit ──────────────────────────────────────────
        dev = qml.device(device_name, wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
        def quantum_circuit(inputs, weights):
            """
            inputs  : (n_qubits,)  – angle-encoded classical features
            weights : (n_layers, n_qubits, 3)  – VQC parameters
            returns : list of n_qubits expectation values
            """
            # Angle encoding: RY(x_i) on qubit i
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            # Variational ansatz: StronglyEntanglingLayers
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

            # Measurement: Pauli-Z expectation on each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

        # ── Classical dressing layers ─────────────────────────────────────────
        # Pre-quantum: compress 512-d features → n_qubits, scale to [-pi, pi]
        self.pre_quantum = nn.Sequential(
            nn.Linear(input_dim, n_qubits),
            nn.Tanh(),                           # output in (-1, 1)
        )
        # Post-quantum: map n_qubits expectation values → class logits
        self.post_quantum = nn.Linear(n_qubits, n_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.pre_quantum[0].weight)
        nn.init.zeros_(self.pre_quantum[0].bias)
        nn.init.xavier_uniform_(self.post_quantum.weight)
        nn.init.zeros_(self.post_quantum.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 512) — ResNet18 feature vectors
        x = self.pre_quantum(x)                  # (batch, n_qubits) in (-1,1)
        x = x * math.pi                          # scale to (-pi, pi)

        # VQC must process one sample at a time (PennyLane TorchLayer)
        x = torch.stack([self.qlayer(x[i]) for i in range(x.shape[0])])
        # x: (batch, n_qubits) — Pauli-Z expectation values in [-1, 1]

        x = self.post_quantum(x)                 # (batch, n_classes)
        return x


class HybridQTLModel(nn.Module):
    """
    Full Hybrid Quantum Transfer Learning model.

    Frozen ResNet18 backbone (feature extractor) + DressedQuantumCircuit
    (classifier). Only the quantum circuit parameters and dressing layers
    are trained.
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 2,
                 n_classes: int = 3, device_name: str = "default.qubit"):
        super().__init__()

        # ── Classical backbone (frozen) ───────────────────────────────────────
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_dim = backbone.fc.in_features  # 512 for ResNet18

        # Remove the final FC — we only want the feature extractor
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # Freeze ALL backbone parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # ── Quantum classifier ────────────────────────────────────────────────
        self.quantum_classifier = DressedQuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            n_classes=n_classes,
            input_dim=feature_dim,
            device_name=device_name,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature extraction (no grad)
        with torch.no_grad():
            features = self.feature_extractor(x)  # (batch, 512, 1, 1)
        features = features.flatten(1)             # (batch, 512)

        # Quantum classification (with grad)
        logits = self.quantum_classifier(features) # (batch, n_classes)
        return logits

    def count_parameters(self) -> dict:
        """Return trainable and total parameter counts."""
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}
