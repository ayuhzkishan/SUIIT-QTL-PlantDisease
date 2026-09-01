"""
src/evaluate.py
────────────────
Evaluation script: load a trained checkpoint, run on test set,
compute all metrics, save confusion matrix and sample predictions.

Usage:
    python src/evaluate.py --model hybrid    --config config.yaml
    python src/evaluate.py --model classical --config config.yaml
    python src/evaluate.py --model both      --config config.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report,
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import build_dataloaders
from src.models import HybridQTLModel, ClassicalBaselineModel
from src.utils import (
    load_checkpoint, save_metrics,
    plot_confusion_matrix, plot_sample_predictions,
    plot_parameter_comparison, plot_combined_comparison,
)


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, loader, device) -> tuple:
    """Run model on loader, return (all_labels, all_preds)."""
    model.eval()
    all_labels, all_preds = [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_preds)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, class_names) -> dict:
    """Compute accuracy, per-class P/R/F1, macro averages."""
    accuracy = accuracy_score(y_true, y_pred) * 100

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names)))
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )

    report = classification_report(y_true, y_pred, target_names=class_names,
                                   digits=4)

    metrics = {
        "accuracy": round(float(accuracy), 2),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall":    round(float(macro_r), 4),
        "macro_f1":        round(float(macro_f1), 4),
        "per_class": {
            class_names[i]: {
                "precision": round(float(precision[i]), 4),
                "recall":    round(float(recall[i]),    4),
                "f1":        round(float(f1[i]),        4),
                "support":   int(support[i]),
            }
            for i in range(len(class_names))
        },
    }

    print(f"\n{'─'*55}")
    print(f"  Accuracy : {accuracy:.2f}%")
    print(f"  Macro P  : {macro_p:.4f}")
    print(f"  Macro R  : {macro_r:.4f}")
    print(f"  Macro F1 : {macro_f1:.4f}")
    print(f"{'─'*55}")
    print(report)

    return metrics


# ── Per-model evaluation ──────────────────────────────────────────────────────

def evaluate_model(model_type: str, cfg: dict, device: torch.device):
    """Load checkpoint and evaluate one model. Returns (metrics, param_info)."""
    results_dir = Path(cfg["results"]["dir"])
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    q_cfg  = cfg["quantum"]

    _, _, test_loader, class_names = build_dataloaders(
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
        pin_memory  = False,
        seed        = ds_cfg["random_seed"],
    )

    n_classes = len(class_names)
    ckpt_path = results_dir / f"{model_type}_best.pth"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. "
            f"Run training first: python src/train.py --model {model_type}"
        )

    if model_type == "hybrid":
        model = HybridQTLModel(
            n_qubits    = q_cfg["n_qubits"],
            n_layers    = q_cfg["n_layers"],
            n_classes   = n_classes,
            device_name = q_cfg["device"],
        )
    else:
        model = ClassicalBaselineModel(n_classes=n_classes)

    model = load_checkpoint(model, str(ckpt_path), device)
    model = model.to(device)

    param_info = model.count_parameters()

    print(f"\n{'='*55}")
    print(f"  Evaluating: {model_type.upper()} model on test set")
    print(f"{'='*55}")

    y_true, y_pred = predict(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics["parameters"] = param_info

    # Confusion matrix
    short_names = [c.replace("Tomato___", "") for c in class_names]
    plot_confusion_matrix(
        y_true, y_pred, short_names,
        save_path=str(results_dir / f"confusion_{model_type}.png"),
        title=f"Confusion Matrix — {model_type.capitalize()} Model"
    )

    # Sample predictions
    plot_sample_predictions(
        model, test_loader, class_names, device,
        save_path=str(results_dir / f"samples_{model_type}.png"),
    )

    # Save metrics JSON
    save_metrics(metrics, str(results_dir / f"metrics_{model_type}.json"))

    return metrics, param_info, class_names


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--model",  type=str, default="both",
                        choices=["hybrid", "classical", "both"])
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    models_to_eval = (["hybrid", "classical"] if args.model == "both"
                      else [args.model])

    all_metrics = {}
    param_infos = {}

    for model_type in models_to_eval:
        metrics, params, class_names = evaluate_model(model_type, cfg, device)
        all_metrics[model_type] = metrics
        param_infos[model_type] = params

    # Combined comparison plots (only if both were evaluated)
    if "hybrid" in param_infos and "classical" in param_infos:
        plot_parameter_comparison(
            param_infos["hybrid"],
            param_infos["classical"],
            save_path=str(results_dir / "parameter_comparison.png"),
        )

        # Print comparison table
        print(f"\n{'='*65}")
        print(f"  {'METRIC':<28} {'HYBRID QTL':>15} {'CLASSICAL':>15}")
        print(f"  {'─'*28} {'─'*15} {'─'*15}")
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            h = all_metrics.get("hybrid", {}).get(key, "N/A")
            c = all_metrics.get("classical", {}).get(key, "N/A")
            suffix = "%" if key == "accuracy" else ""
            print(f"  {key.replace('_',' ').title():<28} {str(h)+suffix:>15} {str(c)+suffix:>15}")
        print(f"  {'Trainable Params':<28} "
              f"{param_infos['hybrid']['trainable']:>15,} "
              f"{param_infos['classical']['trainable']:>15,}")
        print(f"{'='*65}\n")

        # Save combined metrics
        save_metrics(all_metrics, str(results_dir / "metrics_combined.json"))
