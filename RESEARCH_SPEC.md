# RESEARCH SPECIFICATION
## Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification

**Institution:** Veer Surendra Sai University of Technology (VSSUT), Burla
**Type:** B.Tech (CSE) Minor Project
**Domain:** Quantum Machine Learning x Precision Agriculture
**Framework:** PennyLane + PyTorch
**Seminar Date:** September 21-22, 2026
**Abstract Deadline:** September 5, 2026
**Paper Format:** Font 10, 4-5 pages (IEEE/LNCS style) or institutional seminar report

---

## 1. Problem Statement

Plant diseases cause substantial global crop yield loss annually (with infectious diseases reducing potential yields by up to ~40% on average; Hughes & Salathé, 2015), making early and accurate visual diagnosis critical for agricultural productivity and food security. Classical deep learning models — particularly CNN-based transfer learning (e.g., ResNet18) — achieve high accuracy on plant disease image datasets. Quantum Machine Learning (QML) offers a distinct unitary inductive bias via variational quantum circuits (VQCs), but pure QML models are constrained by NISQ-era qubit limits and cannot process raw high-resolution images directly.

This study investigates a **hybrid quantum-classical Transfer Learning (QTL)** strategy: a strictly frozen ResNet18 CNN (weights and BatchNorm2d statistics fixed) extracts 512-dimensional image features, which are compressed to 4 dimensions and classified by a 4-qubit Variational Quantum Circuit. To disentangle quantum processing from dimensionality reduction, classical nonlinearity, and single-qubit activations, the Hybrid QTL model (2,091 trainable params) is benchmarked against **four** strictly matched controls: an Unentangled VQC (2,091), a Classical Bottleneck MLP (2,087), a Classical Linear Bottleneck (2,067), and a Classical Linear Probe (1,539).

---

## 2. Objectives

| # | Objective |
|---|-----------|
| O1 | Design a hybrid quantum-classical architecture for image-based plant leaf disease classification |
| O2 | Integrate a strictly frozen pre-trained ResNet18 backbone with a 4-qubit Variational Quantum Circuit (VQC) |
| O3 | Train and evaluate the hybrid model on PlantVillage tomato classes (with 10-class and `train_fraction` stress support) |
| O4 | Benchmark against Classical Linear Probe, Linear Bottleneck, Classical Bottleneck MLP, and Unentangled VQC controls |
| O5 | Perform exact parameter accounting across all five architectures (1,539 to 2,091 trainable params) |
| O6 | Discuss practical NISQ-era constraints (parameter-shift overhead, simulation speed, barren plateaus, hardware noise) |

---

## 3. Research Questions

| # | Question |
|---|----------|
| RQ1 | Does a 4-qubit VQC appended to a frozen ResNet18 achieve parity or statistically significant improvement (>= 90% baseline threshold) over classical bottleneck and unentangled controls? |
| RQ2 | How does Hybrid QTL compare across accuracy, macro P/R/F1, Holm-Bonferroni adjusted McNemar tests, and paired cross-seed sign-flip tests? |
| RQ3 | Given the 2,052-parameter 512->4 compression layer, how do quantum-stage (24) and full-head (2,091) parameter counts compare against the four matched controls? |
| RQ4 | What are the practical bottlenecks of NISQ-era quantum simulation (parameter-shift scaling, barren plateaus, encoding compression loss) in visual classification? |

---

## 4. Methodology

### 4.1 Architecture — Hybrid Quantum Transfer Learning

```text
Input Image (224x224 RGB)
        |
   [ResNet18 Backbone]        <- Pre-trained on ImageNet, weights & BatchNorm FROZEN
        |
  Feature Vector (512-d)
        |
  [Pre-Quantum FC + Tanh]     <- Linear(512->4) [2,052 params], scaled by pi to (-pi, pi)
        |
  [Angle Encoding]            <- RY(x_i) rotation on qubit i, i=0..3
        |
  [4-Qubit VQC]               <- 2x StronglyEntanglingLayers [24 quantum params]
        |
  [Pauli-Z Measurement]       <- 1-local <Z_i> expectation on each of 4 qubits
        |
  [Post-Quantum FC]           <- Linear(4->3) [15 params]
        |
    Class Logits (N=3)        <- Total trainable: 2,091 params
```

### 4.2 Quantum Circuit Design

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Qubits | 4 | Matches pre-quantum bottleneck; tractable in simulation |
| Encoding | Angle encoding (`RY` rotations) | Shallow, NISQ-compatible; bounded in `(-pi, pi)` via `tanh * pi` |
| Ansatz | `StronglyEntanglingLayers` (L=2) | Expressive entangled ansatz; 24 trainable quantum parameters |
| Measurement | 1-local Pauli-Z on all qubits | Produces 4 real values in `[-1, 1]`; avoids global observable barren plateaus |
| Gradient | Parameter-shift rule | Exact, hardware-compatible gradients (`2P = 48` circuit evaluations/step) |
| Simulator | PennyLane `default.qubit` | Exact, noise-free statevector simulation |

### 4.3 Experimental Setup

| Hyperparameter | Value |
|----------------|-------|
| Dataset split | 80% train / 10% val / 10% test (fixed `split_seed=42`; `model_seed` varied across `--seeds`) |
| Training augmentations | Resize 256 -> RandomCrop 224, RandomH/VFlip, ColorJitter(0.2, 0.2) |
| Eval preprocessing | Resize 256 -> CenterCrop 224, ImageNet normalization |
| Max epochs | 30 (early stopping patience=5 on val loss, synchronized `min_delta=1e-4`) |
| Batch size | 32 |
| Optimizer / LR | Adam, lr=1e-3, StepLR (gamma=0.5, step=10) |
| Loss function | Balanced Cross-Entropy (`w_c = N / (K * n_c)`) |
| Framework | PennyLane >= 0.36, PyTorch >= 2.0, torchvision |

### 4.4 Classical & Ablation Controls (Identical Conditions)

1. **Classical Linear Probe (`ClassicalBaselineModel`, 1,539 trainable params):** Frozen ResNet18 + `Linear(512 -> 3)`.
2. **Classical Linear Bottleneck (`LinearBottleneckModel`, 2,067 trainable params):** Frozen ResNet18 + `Linear(512 -> 4) -> Linear(4 -> 3)`.
3. **Classical Bottleneck MLP (`ClassicalBottleneckModel`, 2,087 trainable params):** Frozen ResNet18 + `Linear(512 -> 4) + Tanh -> Linear(4 -> 4) + Tanh -> Linear(4 -> 3)`.
4. **Unentangled VQC (`UnentangledHybridQTLModel`, 2,091 trainable params):** Identical to `HybridQTLModel` with all `CNOT` gates removed.

---

## 5. Dataset

| Property | Details |
|----------|---------|
| **Name** | PlantVillage Dataset |
| **Kaggle Source** | kaggle.com/datasets/emmarex/plantdisease |
| **GitHub Source** | github.com/spMohanty/PlantVillage-Dataset |
| **Subset Used** | `Tomato___Early_blight` (1,000), `Tomato___Late_blight` (1,909), `Tomato___healthy` (1,591) |
| **Subset Size** | 4,500 RGB JPEG images (1.91:1 class imbalance handled via balanced loss & macro-F1; 10-class preset in `config.yaml`) |
| **License** | Public domain (CC0) |

---

## 6. Expected Outputs (Generated Upon Execution)

| Output | Location | Description |
|--------|----------|-------------|
| Trained checkpoints | `results/{model}[_seedS]_best.pth` | Best val-loss checkpoints |
| Training histories | `results/history_{model}[_seedS].json` | Epoch metrics + runtime |
| Combined metrics | `results/metrics_combined[_seedS].json` | Accuracy, P/R/F1, Holm-Bonferroni McNemar tests |
| Multi-seed summary | `results/metrics_multiseed_summary.json` | Mean, SD, paired Student's t-tests & exact sign-flip tests (K >= 7 seeds; confirmatory 2-pair & 10-pair Holm-Bonferroni) |
| Training curves | `results/training_curves_*.png`, `results/comparison_curves*.png` | Per-model and comparative curves |
| Confusion matrices | `results/confusion_*.png` | Normalized test-set confusion matrices |
| Parameter outputs | `results/param_comparison*.csv`, `results/parameter_comparison*.png` | Trainable/frozen breakdown |
| Sample predictions | `results/samples_*.png` | Test prediction grids |
| Training logs | `results/training_log_*.csv` | Epoch-by-epoch CSV logs |

---

## 7. Key References

| Paper | Relevance |
|-------|-----------|
| Mari et al. (2020) — Transfer learning in hybrid classical-quantum neural networks (*Quantum*, 4, 340) | Foundational QTL architecture (Ants/Bees & binary CIFAR-10) |
| Sebastianelli et al. (2022) — On circuit-based hybrid quantum neural networks for remote sensing imagery classification (*IEEE JSTARS*, 15) | Visual classification QTL analogue |
| Hughes & Salathé (2015) — An open access repository of images on plant health (PlantVillage) | Primary dataset |
| Cerezo et al. (2021a, 2021b) — Variational quantum algorithms & Cost function dependent barren plateaus | VQC theory and 1-local observable trainability |
| Schuld et al. (2019, 2020, 2021) — Parameter-shift rule, circuit-centric classifiers, and Fourier expressibility | Analytic gradients and trigonometric spectrum |
| Preskill (2018) — Quantum Computing in the NISQ era and beyond (*Quantum*, 2, 79) | NISQ constraints framing |
