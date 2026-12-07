"""
src/models/hybrid_model.py
──────────────────────────
Hybrid Quantum-Classical Transfer Learning Models:
  1. HybridQTLModel            : Frozen ResNet18 + 4-Qubit VQC (StronglyEntanglingLayers, 2,091 params)
  2. UnentangledHybridQTLModel : Identical architecture & parameter count (2,091) with CNOTs removed,
                                 isolating entanglement from single-qubit trigonometric activations.

Reference: Mari et al. (2020) Quantum 4, 340 (arXiv:1912.08278)
"""

import math
import torch
import torch.nn as nn
import pennylane as qml

from .base import FrozenResNet18Base


class DressedQuantumCircuit(nn.Module):
    """
    A 'dressed' quantum circuit: classical pre-layer -> VQC -> classical post-layer.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        n_classes: int = 3,
        input_dim: int = 512,
        device_name: str = "default.qubit",
        diff_method: str = "parameter-shift",
        entangle: bool = True,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.device_name = device_name
        self.diff_method = diff_method
        self.entangle = entangle

        dev = qml.device(device_name, wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def quantum_circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            if entangle:
                qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            else:
                for layer_idx in range(n_layers):
                    for q in range(n_qubits):
                        qml.Rot(
                            weights[layer_idx, q, 0],
                            weights[layer_idx, q, 1],
                            weights[layer_idx, q, 2],
                            wires=q,
                        )
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

        self.pre_quantum = nn.Sequential(
            nn.Linear(input_dim, n_qubits),
            nn.Tanh(),
        )
        self.post_quantum = nn.Linear(n_qubits, n_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.pre_quantum[0].weight)
        nn.init.zeros_(self.pre_quantum[0].bias)
        nn.init.xavier_uniform_(self.post_quantum.weight)
        nn.init.zeros_(self.post_quantum.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_device = x.device
        x = self.pre_quantum(x) * math.pi  # (-pi, pi)

        x_in = x.cpu() if (orig_device.type != "cpu" and self.device_name != "lightning.gpu") else x
        if self.diff_method == "backprop":
            x_q = self.qlayer(x_in)
        else:
            # parameter-shift and adjoint in PennyLane do not support trainable broadcasted inputs
            x_q = torch.stack([self.qlayer(x_in[i]) for i in range(x_in.shape[0])])

        if x_q.device != orig_device:
            x_q = x_q.to(orig_device)
        return self.post_quantum(x_q)


class HybridQTLModel(FrozenResNet18Base):
    """Frozen ResNet18 backbone + DressedQuantumCircuit (with entanglement)."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        n_classes: int = 3,
        device_name: str = "default.qubit",
        diff_method: str = "parameter-shift",
        pretrained: bool = True,
        entangle: bool = True,
    ):
        super().__init__(pretrained=pretrained)
        self.quantum_classifier = DressedQuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            n_classes=n_classes,
            input_dim=self.feature_dim,
            device_name=device_name,
            diff_method=diff_method,
            entangle=entangle,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.quantum_classifier(features)


class UnentangledHybridQTLModel(HybridQTLModel):
    """Parameter-matched (2,091) unentangled VQC ablation without CNOT gates."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        n_classes: int = 3,
        device_name: str = "default.qubit",
        diff_method: str = "parameter-shift",
        pretrained: bool = True,
    ):
        super().__init__(
            n_qubits=n_qubits,
            n_layers=n_layers,
            n_classes=n_classes,
            device_name=device_name,
            diff_method=diff_method,
            pretrained=pretrained,
            entangle=False,
        )
