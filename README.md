# Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification

**SUIIT Sambalpur University — Seminar Research Paper**

---

## Project Structure

```
SUIIT research paper/
├── RESEARCH_SPEC.md              ← Research specification (authoritative)
├── config.yaml                   ← ALL hyperparameters (single source of truth)
├── requirements.txt              ← Python dependencies
├── README.md                     ← This file
│
├── src/
│   ├── dataset.py                ← PlantVillage loader, 80/10/10 stratified split
│   ├── utils.py                  ← Logging, checkpointing, all plots
│   ├── train.py                  ← Training loop (CLI: --model hybrid/classical)
│   ├── evaluate.py               ← Evaluation + metrics + plots (CLI: --model both)
│   └── models/
│       ├── hybrid_model.py       ← ResNet18 (frozen) + 4-Qubit VQC
│       └── classical_model.py    ← ResNet18 (frozen) + Linear (baseline)
│
├── scripts/
│   └── run_experiment.py         ← One-shot: trains both + evaluates both
│
├── notebooks/
│   └── QTL_PlantDisease_Colab.ipynb  ← Google Colab notebook (recommended)
│
├── data/
│   └── PlantVillage/             ← Dataset (download separately)
│
└── results/                      ← Auto-created; all outputs saved here
    ├── hybrid_best.pth
    ├── classical_best.pth
    ├── metrics_combined.json
    ├── training_curves_hybrid.png
    ├── training_curves_classical.png
    ├── comparison_curves.png
    ├── confusion_hybrid.png
    ├── confusion_classical.png
    ├── parameter_comparison.png
    ├── samples_hybrid.png
    └── samples_classical.png
```

---

## Quickstart

### Option A — Google Colab (Recommended)

1. Upload this entire folder to Google Drive
2. Open `notebooks/QTL_PlantDisease_Colab.ipynb` in Colab
3. Set runtime to **GPU (T4)**
4. Run all cells top to bottom

### Option B — Local Machine

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (Kaggle CLI)
kaggle datasets download -d emmarex/plantdisease -p data/ --unzip

# 3. Train classical baseline first (fast, ~5-10 min)
python src/train.py --model classical --config config.yaml

# 4. Train hybrid QTL model (slow, ~2-4h on CPU)
python src/train.py --model hybrid --config config.yaml

# 5. Evaluate both and generate all plots
python src/evaluate.py --model both --config config.yaml

# --- OR ---

# Run everything in one command
python scripts/run_experiment.py --config config.yaml
```

---

## Architecture

```
Input Image (224×224)
      │
 ResNet18 Backbone          ← ImageNet pre-trained, ALL weights frozen
      │
Feature Vector (512-d)
      │
Pre-Quantum FC + Tanh       ← Linear(512→4), scaled to [-π, π]
      │
Angle Encoding (RY gates)   ← 4 qubits, one rotation per feature
      │
4-Qubit VQC                 ← 2× StronglyEntanglingLayers (24 trainable params)
      │
Pauli-Z Measurement         ← 4 expectation values ∈ [-1, 1]
      │
Post-Quantum FC             ← Linear(4→3)
      │
Class Logits (3 classes)
```

---

## Hyperparameters (from config.yaml)

| Parameter | Value |
|-----------|-------|
| Classes | Tomato: Healthy, Early Blight, Late Blight |
| Split | 80% train / 10% val / 10% test |
| Epochs | 30 (early stop patience=5) |
| Batch size | 32 |
| Learning rate | 1e-3 (StepLR, γ=0.5, step=10) |
| Qubits | 4 |
| VQC Layers | 2 (StronglyEntanglingLayers) |
| Trainable quantum params | 24 |
| Simulator | PennyLane default.qubit |

---

## Key References

- Mari et al. (2020) — *Transfer learning in hybrid classical-quantum neural networks* — arXiv:1912.08278
- PennyLane Quantum Transfer Learning Demo — pennylane.ai
- Sebastianelli et al. (2021) — Quantum approach to remote sensing classification
- Hughes & Salathé (2015) — PlantVillage dataset
- Cerezo et al. (2021) — Variational quantum algorithms — Nature Reviews Physics
- Preskill (2018) — Quantum Computing in the NISQ era — Quantum journal
