"""
src/utils.py
─────────────
Shared utilities: deterministic seeding, logging, checkpointing,
statistical testing (McNemar's test + Holm-Bonferroni + paired seed tests),
and publication plots.
"""

import csv
import itertools
import json
import math
import random
from datetime import datetime
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


MODEL_DISPLAY_NAMES = {
    "hybrid": "Hybrid QTL\n(VQC + CNOT)",
    "unentangled": "Unentangled VQC\n(No CNOT)",
    "bottleneck": "Classical Bottleneck\n(4-d MLP)",
    "linear_bottleneck": "Linear Bottleneck\n(512->4->3)",
    "classical": "Classical Linear\n(512->3)",
}

MODEL_STYLES = {
    "hybrid": ("b-o", "#1f77b4", "Hybrid QTL"),
    "unentangled": ("c--d", "#17becf", "Unentangled VQC"),
    "bottleneck": ("g-s", "#2ca02c", "Classical Bottleneck"),
    "linear_bottleneck": ("m-.p", "#9467bd", "Linear Bottleneck"),
    "classical": ("r-^", "#d62728", "Classical Linear"),
}


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Logging & Serialization ───────────────────────────────────────────────────

class CSVLogger:
    """Append epoch metrics to a CSV file."""

    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = fieldnames
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, row: dict) -> None:
        with open(self.filepath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


def save_checkpoint(model, optimizer, epoch: int, val_loss: float, filepath: str) -> None:
    """Save model + optimizer state dict."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }, filepath)


def load_checkpoint(model, filepath: str, device: torch.device):
    """Load model weights from checkpoint and return (model, epoch, val_loss)."""
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[Checkpoint] Loaded from {filepath} (epoch {checkpoint['epoch']}, "
          f"val_loss={checkpoint['val_loss']:.4f})")
    return model, checkpoint["epoch"], checkpoint["val_loss"]


def save_metrics(metrics: dict, filepath: str) -> None:
    """Save metrics or history dict as JSON."""
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[JSON] Saved -> {filepath}")


def load_json(filepath: str) -> dict:
    """Load a JSON file as dict."""
    with open(filepath, "r") as f:
        return json.load(f)


def save_parameter_comparison_csv(param_infos: Dict[str, dict], filepath: str) -> None:
    """Export trainable/frozen/total parameter counts to CSV."""
    fieldnames = ["model", "trainable_params", "frozen_params", "total_params"]
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, info in param_infos.items():
            writer.writerow({
                "model": name,
                "trainable_params": info["trainable"],
                "frozen_params": info["frozen"],
                "total_params": info["total"],
            })
    print(f"[CSV] Parameter comparison saved -> {filepath}")


# ── Statistical Testing ───────────────────────────────────────────────────────

def mcnemar_test(y_true: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray) -> dict:
    """
    Exact two-sided McNemar test + continuity-corrected chi2 comparing two models
    evaluated on the exact same test set.
    """
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    n10 = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n_disc = n10 + n01

    if n_disc == 0:
        return {"n_a_only": 0, "n_b_only": 0, "chi2_corrected": 0.0, "exact_p_value": 1.0}

    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) >= 1 else 0.0
    k = min(n10, n01)
    p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1)))

    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "chi2_corrected": round(float(chi2), 4),
        "exact_p_value": round(float(p_val), 6),
    }


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(sorted_items):
        adj = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adj)
        adjusted[name] = round(float(running_max), 6)
    return adjusted


def _paired_t_p_value(t_stat: float, df: int) -> float:
    """Two-sided Student's t p-value using scipy if available, else regularized beta."""
    if df <= 0 or t_stat == 0.0:
        return 1.0
    try:
        from scipy.stats import t as student_t
        return float(2.0 * student_t.sf(abs(t_stat), df=df))
    except ImportError:
        # Pure-Python numerical integration fallback via Simpson's rule on [0, x]
        x = df / (df + t_stat * t_stat)
        a, b = df / 2.0, 0.5
        steps = 1000
        h = x / steps
        def _beta_integrand(u: float) -> float:
            u_safe = max(min(u, 1.0 - 1e-15), 1e-15)
            return (u_safe ** (a - 1.0)) * ((1.0 - u_safe) ** (b - 1.0))
        total = _beta_integrand(0.0) + _beta_integrand(x)
        for idx in range(1, steps):
            coeff = 4.0 if idx % 2 == 1 else 2.0
            total += coeff * _beta_integrand(idx * h)
        inc_beta = (h / 3.0) * total
        beta_fn = math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
        return min(1.0, max(0.0, inc_beta / beta_fn))


def paired_seed_comparison(vals_a: List[float], vals_b: List[float]) -> dict:
    """
    Compute paired difference statistics across seeds: mean diff, std diff,
    paired t-stat + two-sided t p-value, and exact sign-flip permutation p-value.
    Note: Exact two-sided sign-flip test has minimum possible p = 2 / 2^K
    (e.g., 0.0625 for K=5, 0.015625 for K=7).
    """
    diffs = np.asarray(vals_a, dtype=float) - np.asarray(vals_b, dtype=float)
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    t_stat = (mean_diff / (std_diff / math.sqrt(n))) if (n > 1 and std_diff > 0) else 0.0
    t_p_val = _paired_t_p_value(float(t_stat), n - 1)

    if n <= 12:
        obs = abs(mean_diff)
        extreme = 0
        total = 2 ** n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            perm_mean = abs(float(np.mean(diffs * np.asarray(signs))))
            if perm_mean >= obs - 1e-12:
                extreme += 1
        p_perm = extreme / total
    else:
        rng = np.random.default_rng(42)
        obs = abs(mean_diff)
        signs = rng.choice([-1.0, 1.0], size=(10000, n))
        perm_means = np.abs(np.mean(signs * diffs, axis=1))
        p_perm = float(np.mean(perm_means >= obs - 1e-12))

    return {
        "mean_diff": round(mean_diff, 4),
        "std_diff": round(std_diff, 4),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_p_value": round(float(t_p_val), 6),
        "exact_sign_flip_p": round(float(p_perm), 6),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_training_curves(history: Dict[str, List], save_path: str,
                         title: str = "Training Curves") -> None:
    """Plot loss and accuracy curves for train and validation."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    axes[0].plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=4)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    axes[1].plot(epochs, history["val_acc"], "r-o", label="Val Acc", markersize=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Training curves saved -> {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names: List[str],
                          save_path: str, title: str = "Confusion Matrix") -> None:
    """Plot and save a row-normalised confusion matrix with raw counts."""
    cm = confusion_matrix(y_true, y_pred)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(float) / row_sums

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
        annot_kws={"size": 11},
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j + 0.5, i + 0.72, f"({cm[i, j]})",
                    ha="center", va="center", fontsize=8, color="gray")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Confusion matrix saved -> {save_path}")


def plot_parameter_comparison(param_infos: Dict[str, dict], save_path: str) -> None:
    """
    Two-panel comparison:
      Left : Trainable classifier-head parameters (linear scale)
      Right: Trainable vs. frozen parameters (log scale)
    """
    keys = list(param_infos.keys())
    labels = [MODEL_DISPLAY_NAMES.get(k, k) for k in keys]
    trainable = [param_infos[k]["trainable"] for k in keys]
    frozen = [param_infos[k]["frozen"] for k in keys]

    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("Parameter Comparison Across Models & Ablations", fontsize=13, fontweight="bold")

    colors = [MODEL_STYLES.get(k, ("", "#1f77b4", k))[1] for k in keys]
    bars = axes[0].bar(x, trainable, width=0.55, color=colors, alpha=0.85)
    axes[0].set_ylabel("Trainable Parameters")
    axes[0].set_title("Trainable Classifier Head Parameters")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, max(trainable) * 1.2)
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.02,
                     f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8.5)

    width = 0.35
    b1 = axes[1].bar(x - width / 2, trainable, width, label="Trainable", color="#2196F3", alpha=0.85)
    b2 = axes[1].bar(x + width / 2, frozen, width, label="Frozen", color="#90CAF9", alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Parameters (log scale)")
    axes[1].set_title("Trainable vs. Frozen Backbone")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.15,
                     f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Parameter comparison saved -> {save_path}")


def plot_sample_predictions(model, dataloader, class_names: List[str],
                            device: torch.device, save_path: str,
                            n_samples: int = 12) -> None:
    """Grid of test images with true vs predicted labels."""
    model.eval()
    images_shown, preds_shown, labels_shown = [], [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            for img, pred, label in zip(images.cpu(), preds, labels):
                images_shown.append(img)
                preds_shown.append(pred.item())
                labels_shown.append(label.item())
                if len(images_shown) >= n_samples:
                    break
            if len(images_shown) >= n_samples:
                break

    n_actual = len(images_shown)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    short_names = [c.replace("Tomato___", "") for c in class_names]

    cols = 4
    rows = max(1, (n_actual + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.atleast_1d(axes).flatten()

    for i in range(n_actual):
        img = images_shown[i].numpy().transpose(1, 2, 0)
        img = np.clip(img * std + mean, 0, 1)
        color = "green" if preds_shown[i] == labels_shown[i] else "red"
        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {short_names[labels_shown[i]]}\nPred: {short_names[preds_shown[i]]}",
            color=color, fontsize=8,
        )
        axes[i].axis("off")

    for j in range(n_actual, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Sample predictions saved -> {save_path}")


def plot_combined_comparison(histories: Dict[str, dict], save_path: str) -> None:
    """Side-by-side validation accuracy and validation loss comparison across models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Validation Performance Comparison", fontsize=13, fontweight="bold")

    for model_key, hist in histories.items():
        epochs = range(1, len(hist["val_acc"]) + 1)
        fmt, _, label = MODEL_STYLES.get(model_key, ("-o", "#333333", model_key))
        axes[0].plot(epochs, hist["val_acc"], fmt, label=label, markersize=4)
        axes[1].plot(epochs, hist["val_loss"], fmt, label=label, markersize=4)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Accuracy (%)")
    axes[0].set_title("Validation Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Loss")
    axes[1].set_title("Validation Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Comparison curves saved -> {save_path}")


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
