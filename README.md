# Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification

**VSSUT, Burla — B.Tech (CSE) Minor Project**

---

## Project Structure

```text
SUIIT-QTL-PlantDisease/
├── RESEARCH_SPEC.md              <- Research specification (authoritative)
├── THEORY_CHAPTER.md             <- Theoretical foundations chapter
├── config.yaml                   <- ALL hyperparameters (single source of truth)
├── requirements.txt              <- Python dependencies
├── README.md                     <- This file
│
├── src/
│   ├── dataset.py                <- PlantVillage loader, fixed stratified split, balanced weights
│   ├── utils.py                  <- Seeding, McNemar + Holm-Bonferroni, paired seed tests, plots
│   ├── train.py                  <- Training loop (hybrid, unentangled, bottleneck, linear_bottleneck, classical)
│   ├── evaluate.py               <- Evaluation + metrics + pairwise McNemar + plots (--model all)
│   └── models/
│       ├── base.py               <- Strictly frozen ResNet18 extractor (weights + BatchNorm eval)
│       ├── hybrid_model.py       <- HybridQTLModel (2,091) & UnentangledHybridQTLModel (2,091)
│       └── classical_model.py    <- LinearProbe (1,539), LinearBottleneck (2,067), BottleneckMLP (2,087)
│
├── scripts/
│   └── run_experiment.py         <- One-shot: trains & evaluates all 5 models + multi-seed paired tests
│
├── notebooks/
│   └── QTL_PlantDisease_Colab.ipynb  <- Google Colab notebook (recommended)
│
├── data/
│   └── PlantVillage/             <- Dataset (download separately)
│
└── results/                      <- Auto-created; all outputs saved here
```

---

## Quickstart

### Option A — Google Colab (Recommended)

1. Upload this entire folder to Google Drive (or clone from GitHub)
2. Open `notebooks/QTL_PlantDisease_Colab.ipynb` in Colab
3. Set runtime to **GPU (T4)**
4. Run all cells top to bottom

### Option B — Local Machine

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (Kaggle CLI)
kaggle datasets download -d emmarex/plantdisease -p data/ --unzip

# 3. Train and evaluate all 5 models across 7 seeds (fixed split_seed=42)
python scripts/run_experiment.py --config config.yaml --seeds 42 43 44 45 46 47 48

# --- OR run a single seed / subset ---
python scripts/run_experiment.py --config config.yaml
python src/train.py --model hybrid --config config.yaml
python src/evaluate.py --model all --config config.yaml
```

---

## Experimental Models & Ablations (Strictly Frozen ResNet18 Backbone)

1. **Hybrid QTL (`2,091` trainable params):** `Linear(512→4) + Tanh` (2,052) → `RY` Angle Encoding → `2×StronglyEntanglingLayers` (24 quantum params) → `Linear(4→3)` (15)
2. **Unentangled VQC (`2,091` trainable params):** Identical to Hybrid QTL with all `CNOT` gates removed (isolates entanglement)
3. **Classical Bottleneck MLP (`2,087` trainable params):** `Linear(512→4) + Tanh` (2,052) → `Linear(4→4) + Tanh` (20) → `Linear(4→3)` (15)
4. **Classical Linear Bottleneck (`2,067` trainable params):** `Linear(512→4)` (2,052) → `Linear(4→3)` (15)
5. **Classical Linear Probe (`1,539` trainable params):** `Linear(512→3)`

---

## Hyperparameters (from config.yaml)

| Parameter | Value |
|-----------|-------|
| Classes | Tomato: Healthy (1,591), Early Blight (1,000), Late Blight (1,909) — 4,500 total (10-class preset in `config.yaml`) |
| Split | 80% train / 10% val / 10% test (fixed `split_seed=42`; `model_seed` varied in `--seeds`) |
| Loss | Balanced Cross-Entropy (`w_c = N / (K * n_c)`) |
| Epochs | 30 (early stop patience=5, synchronized `min_delta=1e-4`) |
| Batch size | 32 |
| Learning rate | 1e-3 (StepLR, γ=0.5, step=10) |
| Qubits / VQC Layers | 4 qubits / 2 layers (24 quantum params) |
| Simulator | PennyLane `default.qubit` (`parameter-shift`) |

---

## Key References

- Mari et al. (2020) — *Transfer learning in hybrid classical-quantum neural networks* — *Quantum*, 4, 340
- Sebastianelli et al. (2022) — *On circuit-based hybrid quantum neural networks for remote sensing imagery classification* — *IEEE JSTARS*, 15, 565–580
- Hughes & Salathé (2015) — *An open access repository of images on plant health* (PlantVillage) — arXiv:1511.08060
- Cerezo et al. (2021a, 2021b) — *Variational quantum algorithms* (*Nature Reviews Physics*) & *Cost function dependent barren plateaus* (*Nature Communications*)
- Schuld et al. (2019, 2020, 2021) — Parameter-shift gradients, circuit-centric classifiers, and Fourier encoding expressibility (*Phys. Rev. A*)
- Preskill (2018) — *Quantum Computing in the NISQ era and beyond* — *Quantum*, 2, 79
