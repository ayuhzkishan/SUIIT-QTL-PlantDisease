"""
src/utils.py
─────────────
Shared utilities: result logging, plotting (training curves, confusion matrix,
sample predictions, parameter comparison table).
"""

import os
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


# ── Logging ───────────────────────────────────────────────────────────────────

class CSVLogger:
    """Append epoch metrics to a CSV file."""

    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = fieldnames
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, row: dict):
        with open(self.filepath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


# ── Checkpointing ─────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch: int, val_loss: float,
                    filepath: str):
    """Save model + optimizer state dict."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }, filepath)


def load_checkpoint(model, filepath: str, device: torch.device):
    """Load model weights from checkpoint."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[Checkpoint] Loaded from {filepath} (epoch {checkpoint['epoch']}, "
          f"val_loss={checkpoint['val_loss']:.4f})")
    return model


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_training_curves(history: Dict[str, List], save_path: str,
                         title: str = "Training Curves"):
    """
    Plot loss and accuracy curves for train and validation.

    history keys: train_loss, val_loss, train_acc, val_acc
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Training curves saved → {save_path}")


def plot_confusion_matrix(y_true: List, y_pred: List, class_names: List[str],
                          save_path: str, title: str = "Confusion Matrix"):
    """Plot and save a normalised confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
        annot_kws={"size": 11},
    )
    # Also add raw counts in parentheses
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j + 0.5, i + 0.72,
                    f"({cm[i, j]})",
                    ha="center", va="center",
                    fontsize=8, color="gray")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Confusion matrix saved → {save_path}")


def plot_parameter_comparison(hybrid_params: dict, classical_params: dict,
                               save_path: str):
    """Bar chart comparing trainable parameter counts."""
    labels = ["Hybrid QTL\n(ResNet18 + VQC)", "Classical Baseline\n(ResNet18 + FC)"]
    trainable = [hybrid_params["trainable"], classical_params["trainable"]]
    frozen    = [hybrid_params["frozen"],    classical_params["frozen"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, trainable, width, label="Trainable", color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + width/2, frozen,    width, label="Frozen",    color="#90CAF9", alpha=0.85)

    ax.set_ylabel("Number of Parameters")
    ax.set_title("Parameter Comparison: Hybrid QTL vs Classical Baseline",
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend()
    ax.yaxis.get_major_formatter().set_scientific(False)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1000,
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1000,
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Parameter comparison saved → {save_path}")


def plot_sample_predictions(model, dataloader, class_names: List[str],
                             device: torch.device, save_path: str,
                             n_samples: int = 12):
    """Grid of test images with true vs predicted labels."""
    model.eval()
    images_shown, preds_shown, labels_shown = [], [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()

            for img, pred, label in zip(images.cpu(), preds, labels):
                images_shown.append(img)
                preds_shown.append(pred.item())
                labels_shown.append(label.item())
                if len(images_shown) >= n_samples:
                    break
            if len(images_shown) >= n_samples:
                break

    # Denormalize
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    cols = 4
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for i in range(n_samples):
        img = images_shown[i].numpy().transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)

        correct = preds_shown[i] == labels_shown[i]
        color   = "green" if correct else "red"
        short_names = [c.replace("Tomato___", "") for c in class_names]

        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {short_names[labels_shown[i]]}\n"
            f"Pred: {short_names[preds_shown[i]]}",
            color=color, fontsize=8
        )
        axes[i].axis("off")

    for j in range(n_samples, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Sample predictions saved → {save_path}")


def plot_combined_comparison(hybrid_history: dict, classical_history: dict,
                              save_path: str):
    """Side-by-side val accuracy and val loss comparison of both models."""
    epochs_h = range(1, len(hybrid_history["val_acc"]) + 1)
    epochs_c = range(1, len(classical_history["val_acc"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Hybrid QTL vs Classical Baseline — Validation Performance",
                 fontsize=13, fontweight="bold")

    axes[0].plot(epochs_h, hybrid_history["val_acc"],   "b-o", label="Hybrid QTL",  markersize=4)
    axes[0].plot(epochs_c, classical_history["val_acc"],"r-o", label="Classical",   markersize=4)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Val Accuracy (%)")
    axes[0].set_title("Validation Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_h, hybrid_history["val_loss"],   "b-o", label="Hybrid QTL",  markersize=4)
    axes[1].plot(epochs_c, classical_history["val_loss"],"r-o", label="Classical",   markersize=4)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val Loss")
    axes[1].set_title("Validation Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Comparison curves saved → {save_path}")


# ── Metrics saving ────────────────────────────────────────────────────────────

def save_metrics(metrics: dict, filepath: str):
    """Save metrics dict as JSON."""
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Metrics] Saved → {filepath}")


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
