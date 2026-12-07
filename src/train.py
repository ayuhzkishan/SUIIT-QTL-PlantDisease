"""
src/train.py
─────────────
Training loop for hybrid QTL, unentangled VQC ablation, classical bottleneck MLP,
classical linear-bottleneck ablation, and classical linear-probe baseline.

Usage:
    python src/train.py --model hybrid            --config config.yaml
    python src/train.py --model unentangled       --config config.yaml
    python src/train.py --model bottleneck        --config config.yaml
    python src/train.py --model linear_bottleneck --config config.yaml
    python src/train.py --model classical         --config config.yaml
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import build_dataloaders, compute_class_weights
from src.models import (
    ClassicalBaselineModel,
    ClassicalBottleneckModel,
    HybridQTLModel,
    LinearBottleneckModel,
    UnentangledHybridQTLModel,
)
from src.utils import (
    CSVLogger, get_timestamp, plot_training_curves, save_checkpoint, save_metrics, set_seed,
)


MODEL_CHOICES = ["hybrid", "unentangled", "bottleneck", "linear_bottleneck", "classical"]


class EarlyStopping:
    """Stop training when validation loss fails to improve by min_delta."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.triggered = False

    def is_improvement(self, val_loss: float) -> bool:
        return val_loss < self.best_loss - self.min_delta

    def step(self, val_loss: float) -> bool:
        if self.is_improvement(val_loss):
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


def build_model(model_type: str, cfg: dict, n_classes: int) -> nn.Module:
    """Instantiate one of the five experimental architectures from config."""
    q_cfg = cfg["quantum"]
    m_cfg = cfg.get("model", {})
    pretrained = m_cfg.get("pretrained", True)

    if model_type == "hybrid":
        return HybridQTLModel(
            n_qubits=q_cfg["n_qubits"],
            n_layers=q_cfg["n_layers"],
            n_classes=n_classes,
            device_name=q_cfg["device"],
            diff_method=q_cfg.get("diff_method", "parameter-shift"),
            pretrained=pretrained,
        )
    if model_type == "unentangled":
        return UnentangledHybridQTLModel(
            n_qubits=q_cfg["n_qubits"],
            n_layers=q_cfg["n_layers"],
            n_classes=n_classes,
            device_name=q_cfg["device"],
            diff_method=q_cfg.get("diff_method", "parameter-shift"),
            pretrained=pretrained,
        )
    if model_type == "bottleneck":
        return ClassicalBottleneckModel(
            n_classes=n_classes,
            n_bottleneck=q_cfg["n_qubits"],
            pretrained=pretrained,
        )
    if model_type == "linear_bottleneck":
        return LinearBottleneckModel(
            n_classes=n_classes,
            n_bottleneck=q_cfg["n_qubits"],
            pretrained=pretrained,
        )
    if model_type == "classical":
        return ClassicalBaselineModel(n_classes=n_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model_type: {model_type}")


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool = True):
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
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, 100.0 * correct / total


def train(cfg: dict, model_type: str, seed_override: Optional[int] = None):
    """
    Train a model end-to-end and save checkpoint, CSV log, history JSON, and curves.

    Keeps the dataset split fixed at `dataset.random_seed` while varying model
    initialization and DataLoader shuffling via `seed_override`.
    """
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    split_seed = ds_cfg["random_seed"]
    model_seed = split_seed if seed_override is None else seed_override
    set_seed(model_seed)

    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = get_timestamp()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training: {model_type.upper()} (split_seed={split_seed}, model_seed={model_seed})")
    print(f"  Device  : {device}")
    print(f"  Run ID  : {ts}")
    print(f"{'='*60}\n")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        root=ds_cfg["root"],
        classes=ds_cfg["classes"],
        image_size=ds_cfg["image_size"],
        resize=ds_cfg["resize"],
        mean=ds_cfg["mean"],
        std=ds_cfg["std"],
        train_split=ds_cfg["train_split"],
        val_split=ds_cfg["val_split"],
        test_split=ds_cfg.get("test_split", 1.0 - ds_cfg["train_split"] - ds_cfg["val_split"]),
        train_fraction=ds_cfg.get("train_fraction", 1.0),
        batch_size=tr_cfg["batch_size"],
        num_workers=tr_cfg["num_workers"],
        pin_memory=tr_cfg["pin_memory"] and device.type == "cuda",
        seed=split_seed,
        shuffle_seed=model_seed,
    )

    n_classes = len(class_names)
    model = build_model(model_type, cfg, n_classes).to(device)

    param_info = model.count_parameters()
    print(f"[Model] Trainable params : {param_info['trainable']:,}")
    print(f"[Model] Frozen params    : {param_info['frozen']:,}")
    print(f"[Model] Total params     : {param_info['total']:,}\n")

    class_weights = None
    if tr_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(train_loader.dataset, n_classes).to(device)
        print(f"[Loss] Using balanced class weights: {[round(w, 4) for w in class_weights.tolist()]}")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=tr_cfg["learning_rate"],
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=tr_cfg["lr_step_size"],
        gamma=tr_cfg["lr_gamma"],
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    seed_suffix = f"_seed{model_seed}" if seed_override is not None else ""
    log_path = results_dir / f"training_log_{model_type}{seed_suffix}_{ts}.csv"
    logger = CSVLogger(
        str(log_path),
        ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_sec"],
    )
    ckpt_path = results_dir / f"{model_type}{seed_suffix}_best.pth"
    min_delta = float(tr_cfg.get("early_stop_min_delta", 1e-4))
    es = EarlyStopping(patience=tr_cfg["early_stop_patience"], min_delta=min_delta)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "total_training_sec": 0.0,
        "split_seed": split_seed,
        "model_seed": model_seed,
    }
    t_total_start = time.time()

    for epoch in range(1, tr_cfg["num_epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, is_train=False)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.log({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "lr": current_lr,
            "epoch_sec": round(elapsed, 2),
        })

        print(f"Epoch {epoch:3d}/{tr_cfg['num_epochs']} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}% | "
              f"LR: {current_lr:.2e} | {elapsed:.1f}s")

        # Keep checkpointing and EarlyStopping strictly synchronized via min_delta
        improved = es.is_improvement(val_loss)
        stop_now = es.step(val_loss)
        if improved:
            history["best_epoch"] = epoch
            history["best_val_loss"] = round(float(val_loss), 4)
            save_checkpoint(model, optimizer, epoch, val_loss, str(ckpt_path))
            print(f"  * Best model saved (val_loss={val_loss:.4f})")

        if stop_now:
            print(f"\n[Early Stopping] No improvement >= {min_delta} for {es.patience} epochs. "
                  f"Stopping at epoch {epoch}.")
            break

    history["total_training_sec"] = round(time.time() - t_total_start, 2)
    save_metrics(history, str(results_dir / f"history_{model_type}{seed_suffix}.json"))

    plot_training_curves(
        history,
        save_path=str(results_dir / f"training_curves_{model_type}{seed_suffix}.png"),
        title=f"Training Curves — {model_type} (seed={model_seed})",
    )

    print(f"\n[Done] Best val loss: {history['best_val_loss']:.4f} (epoch {history['best_epoch']})")
    print(f"[Done] Total time   : {history['total_training_sec']:.1f}s")
    print(f"[Done] Checkpoint   : {ckpt_path}")
    print(f"[Done] Log          : {log_path}\n")

    return model, history, train_loader, val_loader, test_loader, class_names, param_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train hybrid, ablation, or classical baseline model")
    parser.add_argument("--model", type=str, default="hybrid", choices=MODEL_CHOICES)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Optional model seed override")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    train(cfg, args.model, seed_override=args.seed)
