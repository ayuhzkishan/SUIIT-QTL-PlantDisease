# RESEARCH SPECIFICATION
## Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification

**Institution:** SUIIT, Sambalpur University
**Type:** Seminar Research Paper
**Domain:** Quantum Machine Learning x Precision Agriculture
**Framework:** PennyLane + PyTorch
**Seminar Date:** September 21-22, 2026
**Abstract Deadline:** September 5, 2026
**Paper Format:** Font 10, 4-5 pages (IEEE/LNCS style)

---

## 1. Problem Statement

Plant diseases cause an estimated 20-40% of global crop yield loss annually, with early and accurate detection being critical for agricultural productivity and food security. Classical deep learning models — particularly CNN-based transfer learning (e.g., ResNet18) — achieve high accuracy on plant disease image datasets but require significant computational resources and offer no parameter-efficiency advantages. Quantum Machine Learning (QML) offers a theoretically parameter-efficient alternative via variational quantum circuits (VQCs), but pure QML models are constrained by NISQ-era hardware limitations and cannot process raw image data effectively.

This paper investigates a **hybrid quantum-classical Transfer Learning** strategy: a frozen ResNet18 CNN extracts rich 512-dimensional image features, which are then compressed and fed into a 4-qubit Variational Quantum Circuit that performs the final disease classification. This "graft" approach exploits the strengths of both paradigms — classical CNNs for feature extraction and quantum circuits for parameter-efficient classification — and is applied to the PlantVillage dataset for tomato leaf disease detection.

---

## 2. Objectives

| # | Objective |
|---|-----------|
| O1 | Design a hybrid quantum-classical architecture for image-based plant leaf disease classification |
| O2 | Integrate a pre-trained ResNet18 backbone (frozen) with a 4-qubit Variational Quantum Circuit (VQC) |
| O3 | Train and evaluate the hybrid model on a 3-class subset of the PlantVillage dataset |
| O4 | Benchmark the hybrid model against a fully classical ResNet18 fine-tuned baseline under identical conditions |
| O5 | Analyze parameter efficiency — trainable parameter count vs. achieved accuracy |
| O6 | Discuss implications for quantum-enhanced precision agriculture and NISQ-era feasibility |

---

## 3. Research Questions

| # | Question |
|---|----------|
| RQ1 | Can a 4-qubit VQC, when appended to a frozen ResNet18 backbone, achieve >= 90% classification accuracy on plant leaf disease images? |
| RQ2 | How does the hybrid QTL model compare to a classical-only ResNet18 baseline in accuracy, precision, recall, and F1-score? |
| RQ3 | What is the trainable parameter count ratio between the hybrid model and the classical equivalent — and does the quantum model achieve competitive accuracy with fewer parameters? |
| RQ4 | What are the practical bottlenecks of NISQ-era quantum circuits (simulation speed, barren plateaus, encoding constraints) in visual classification? |

---

## 4. Methodology

### 4.1 Architecture — Hybrid Quantum Transfer Learning

```
Input Image (224x224 RGB)
        |
   [ResNet18 Backbone]        <- Pre-trained on ImageNet, ALL weights FROZEN
        |
  Feature Vector (512-d)
        |
  [Pre-Quantum FC + Tanh]     <- Linear(512->4), scaled to [-pi, pi] for encoding
        |
  [Angle Encoding]            <- RY(x_i) rotation on qubit i, i=0..3
        |
  [4-Qubit VQC]               <- 2x StronglyEntanglingLayers (24 trainable params)
        |
  [Pauli-Z Measurement]       <- Expectation <Z> on each of 4 qubits
        |
  [Post-Quantum FC]           <- Linear(4->n_classes)
        |
    Class Logits (N=3)
```

### 4.2 Quantum Circuit Design

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Qubits | 4 | Matches pre-quantum FC output; feasible on simulation |
| Encoding | Angle encoding (RY rotations) | Simple, bounded by tanh*pi; standard in QTL literature |
| Ansatz | StronglyEntanglingLayers (L=2) | Expressive, entangled; 24 trainable quantum parameters |
| Measurement | Pauli-Z expectation on all qubits | Produces 4 real values for FC layer |
| Gradient | Parameter-shift rule | Exact gradients, hardware-compatible |
| Simulator | PennyLane default.qubit | Statevector simulation; exact (noise-free) |

### 4.3 Experimental Setup

| Hyperparameter | Value |
|----------------|-------|
| Dataset split | 80% train / 10% val / 10% test (stratified) |
| Max epochs | 30 |
| Early stopping patience | 5 epochs on val loss |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| LR scheduler | StepLR (gamma=0.5, step=10) |
| Loss function | Cross-Entropy |
| Image resize | 256x256 -> center crop 224x224 |
| Normalization | ImageNet mean/std ([0.485,0.456,0.406]/[0.229,0.224,0.225]) |
| Hardware | Google Colab (T4 GPU) or CPU |
| Framework | PennyLane >= 0.36, PyTorch >= 2.0, torchvision |

### 4.4 Classical Baseline (Identical Conditions)

ResNet18 pre-trained on ImageNet, all backbone weights frozen, final FC replaced with `Linear(512 -> n_classes)`. Same optimizer, LR, scheduler, split, and epochs as hybrid model.

---

## 5. Dataset

| Property | Details |
|----------|---------|
| **Name** | PlantVillage Dataset |
| **Kaggle Source** | kaggle.com/datasets/emmarex/plantdisease |
| **GitHub Source** | github.com/spMohanty/PlantVillage-Dataset |
| **Full Size** | ~54,000 images across 38 disease/healthy classes |
| **Subset Used** | 3 classes: Tomato___healthy, Tomato___Early_blight, Tomato___Late_blight |
| **Approx Subset Size** | ~5,000-6,000 images (balanced) |
| **Format** | RGB JPEG, variable size -> resized to 224x224 |
| **License** | Public domain (CC0) |

> **Why 3 classes?** Quantum simulation with parameter-shift rule is O(P) forward passes per gradient step (P = number of params). Full 38-class training on simulation is computationally prohibitive for a semester project. 3-class is the standard in comparable QTL papers (Mari et al., 2020; Sebastianelli et al., 2021).

> **Why Tomato?** Tomato diseases (Early Blight, Late Blight) are among the most economically damaging globally and are visually distinct — giving the quantum classifier a fair challenge.

---

## 6. Expected Outputs

| Output | Location | Description |
|--------|----------|-------------|
| Trained hybrid model checkpoint | results/hybrid_best.pth | Best val-loss checkpoint |
| Trained classical model checkpoint | results/classical_best.pth | Best val-loss checkpoint |
| Metrics report (JSON) | results/metrics.json | Accuracy, Precision, Recall, F1 for both models |
| Training curves plot | results/training_curves.png | Loss + Accuracy vs epoch (hybrid vs classical) |
| Confusion matrices | results/confusion_hybrid.png, confusion_classical.png | Per-class CM on test set |
| Parameter comparison table | results/param_comparison.csv | Trainable param count: hybrid vs classical |
| Sample predictions | results/sample_predictions.png | Grid of test images with predicted labels |
| Training log (CSV) | results/training_log_*.csv | Epoch-by-epoch loss/accuracy |
| Research paper | paper/ | 4-5 page IEEE-format paper |

**Expected accuracy range (from literature):**
- Classical baseline: 88-92%
- Hybrid QTL model: 91-96%

---

## 7. Assumptions

| # | Assumption |
|---|-----------|
| A1 | PennyLane default.qubit (statevector simulation) is an acceptable proxy for NISQ hardware at 4-qubit scale |
| A2 | A 4-qubit VQC with 2 StronglyEntanglingLayers has sufficient expressibility to discriminate 3 disease classes from ResNet features |
| A3 | ImageNet-pretrained ResNet18 features transfer meaningfully to the plant disease domain |
| A4 | A 3-class subset of PlantVillage is representative enough to validate the hybrid QTL approach |
| A5 | Accuracy, F1, and parameter count are sufficient evaluation metrics for seminar scope |
| A6 | Tanh*pi scaling produces valid angle encodings in [-pi, pi] without information loss |

---

## 8. Constraints

| # | Constraint | Impact |
|---|-----------|--------|
| C1 | NISQ hardware <= 10 reliable qubits | 4-qubit circuit only; no scaling study |
| C2 | Quantum simulation is CPU-bound (parameter-shift) | Batch size limited; training takes hours on CPU |
| C3 | No real quantum hardware access | Simulation-only; hardware noise not modeled |
| C4 | Paper scope: 4-5 pages, Font 10 | Single architecture; no ablation of qubit count/layers |
| C5 | Abstract due Sept 5 | Methodology must be finalized before full results |
| C6 | Seminar timeline (3 weeks) | One dataset, one architecture variant |

---

## 9. Project Timeline

| Day | Task | Owner |
|-----|------|-------|
| Day 1 | Download dataset, set up environment, run baseline training | Anurag |
| Day 1 | Write Introduction + Related Work sections | Ayush |
| Day 2 | Train hybrid QTL model, collect metrics | Anurag |
| Day 2 | Write Methodology section with architecture diagram | Ayush |
| Day 3 | Generate all plots, confusion matrices, parameter table | Anurag |
| Day 3 | Write Results + Discussion + Conclusion | Ayush |
| Day 4 | Review code + results, clean up repo | Anurag |
| Day 4 | Format paper (Font 10, 4-5 pages, references) | Ayush |

---

## 10. Key References

| Paper | Relevance |
|-------|-----------|
| Mari et al. (2020) — Transfer learning in hybrid classical-quantum neural networks (arXiv:1912.08278) | Foundational paper; defines the QTL architecture used |
| PennyLane Quantum Transfer Learning Demo (Xanadu) | Primary implementation reference |
| Sebastianelli et al. (2021) — A Quantum Approach to Remote Sensing Scene Classification | Closest image-classification analogue |
| Hughes & Salathe (2015) — An open access repository of images on plant health (PlantVillage) | Primary dataset |
| Cerezo et al. (2021) — Variational quantum algorithms (Nature Reviews Physics) | VQC theory and barren plateau discussion |
| Preskill (2018) — Quantum Computing in the NISQ era and beyond (Quantum journal) | NISQ constraints framing |

---

*Document Version: 2.0 | Updated: September 2026 | Changes: Paper title, 3-class dataset specification, timeline, expected results, seminar dates, paper format constraints*
