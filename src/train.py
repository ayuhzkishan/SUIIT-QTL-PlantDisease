"""
src/train.py
─────────────
Training loop for both hybrid QTL and classical baseline models.

Usage:
    python src/train.py --model hybrid   --config config.yaml
    python src/train.py --model classical --config config.yaml
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import build_dataloaders
from src.models import HybridQTLModel, ClassicalBaselineModel
from src.utils import (
    CSVLogger, save_checkpoint, get_timestamp,
    plot_training_curves, plot_sample_predictions,
)


# ── Early stopping helper ──────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device,
              is_train: bool = True):
    """Run one train or eval epoch. Returns (avg_loss, accuracy_%)."""
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ── Main training function ────────────────────────────────────────────────────

def train(cfg: dict, model_type: str):
    # ── Setup ──────────────────────────────────────────────────────────────────
    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = get_timestamp()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training: {model_type.upper()} model")
    print(f"  Device  : {device}")
    print(f"  Run ID  : {ts}")
    print(f"{'='*60}\n")

    # ── Data ───────────────────────────────────────────────────────────────────
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        root        = ds_cfg["root"],
        classes     = ds_cfg["classes"],
        image_size  = ds_cfg["image_size"],
        resize      = ds_cfg["resize"],
        mean        = ds_cfg["mean"],
        std         = ds_cfg["std"],
        train_split = ds_cfg["train_split"],
        val_split   = ds_cfg["val_split"],
        batch_size  = tr_cfg["batch_size"],
        num_workers = tr_cfg["num_workers"],
        pin_memory  = tr_cfg["pin_memory"] and device.type == "cuda",
        seed        = ds_cfg["random_seed"],
    )

    n_classes = len(class_names)

    # ── Model ──────────────────────────────────────────────────────────────────
    q_cfg = cfg["quantum"]
    if model_type == "hybrid":
        model = HybridQTLModel(
            n_qubits    = q_cfg["n_qubits"],
            n_layers    = q_cfg["n_layers"],
            n_classes   = n_classes,
            device_name = q_cfg["device"],
        )
    else:
        model = ClassicalBaselineModel(n_classes=n_classes)

    model = model.to(device)

    param_info = model.count_parameters()
    print(f"[Model] Trainable params : {param_info['trainable']:,}")
    print(f"[Model] Frozen params    : {param_info['frozen']:,}")
    print(f"[Model] Total params     : {param_info['total']:,}\n")

    # ── Optimiser + scheduler ──────────────────────────────────────────────────
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=tr_cfg["learning_rate"],
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=tr_cfg["lr_step_size"],
        gamma=tr_cfg["lr_gamma"],
    )
    criterion = nn.CrossEntropyLoss()

    # ── Logging ────────────────────────────────────────────────────────────────
    log_path = results_dir / f"training_log_{model_type}_{ts}.csv"
    logger   = CSVLogger(str(log_path), ["epoch", "train_loss", "train_acc",
                                          "val_loss", "val_acc", "lr"])
    ckpt_path = results_dir / f"{model_type}_best.pth"
    es = EarlyStopping(patience=tr_cfg["early_stop_patience"])

    history = {"train_loss": [], "train_acc": [],
               "val_loss":   [], "val_acc":   []}
    best_val_loss = float("inf")

    # ── Training loop ──────────────────────────────────────────────────────────
    for epoch in range(1, tr_cfg["num_epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                          optimizer, device, is_train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion,
                                          optimizer, device, is_train=False)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.log({
            "epoch": epoch, "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2), "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2), "lr": current_lr,
        })

        print(f"Epoch {epoch:3d}/{tr_cfg['num_epochs']} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}% | "
              f"LR: {current_lr:.2e} | {elapsed:.1f}s")

        # Checkpoint best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, str(ckpt_path))
            print(f"  ✓ Best model saved (val_loss={val_loss:.4f})")

        # Early stopping
        if es.step(val_loss):
            print(f"\n[Early Stopping] No improvement for {es.patience} epochs. "
                  f"Stopping at epoch {epoch}.")
            break

    # ── Save training curves ───────────────────────────────────────────────────
    plot_training_curves(
        history,
        save_path=str(results_dir / f"training_curves_{model_type}.png"),
        title=f"Training Curves — {model_type.capitalize()} Model",
    )

    print(f"\n[Done] Best val loss: {best_val_loss:.4f}")
    print(f"[Done] Checkpoint   : {ckpt_path}")
    print(f"[Done] Log          : {log_path}\n")

    return model, history, train_loader, val_loader, test_loader, class_names, param_info


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train QTL or classical model")
    parser.add_argument("--model",  type=str, default="hybrid",
                        choices=["hybrid", "classical"],
                        help="Model type to train")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    train(cfg, args.model)
