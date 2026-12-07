"""
src/evaluate.py
────────────────
Evaluation script: load trained checkpoints, run on test set, compute metrics,
paired McNemar significance tests with Holm-Bonferroni correction, and save plots/CSVs/JSONs.

Usage:
    python src/evaluate.py --model all --config config.yaml
"""

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import build_dataloaders
from src.train import MODEL_CHOICES, build_model
from src.utils import (
    holm_bonferroni_adjust,
    load_checkpoint,
    load_json,
    mcnemar_test,
    plot_combined_comparison,
    plot_confusion_matrix,
    plot_parameter_comparison,
    plot_sample_predictions,
    save_metrics,
    save_parameter_comparison_csv,
)

ALL_MODELS = MODEL_CHOICES


@torch.no_grad()
def predict(model, loader, device) -> tuple:
    """Run model on loader, return (all_labels, all_preds)."""
    model.eval()
    all_labels, all_preds = [], []

    for images, labels in loader:
        images = images.to(device)
        preds = model(images).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_preds)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list) -> dict:
    """Compute accuracy, per-class P/R/F1, and macro averages."""
    accuracy = accuracy_score(y_true, y_pred) * 100.0
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)

    metrics = {
        "accuracy": round(float(accuracy), 2),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            class_names[i]: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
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


def evaluate_model(
    model_type: str,
    cfg: dict,
    device: torch.device,
    seed_override: Optional[int] = None,
):
    """Load checkpoint and evaluate one model on the fixed held-out test split."""
    results_dir = Path(cfg["results"]["dir"])
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    split_seed = ds_cfg["random_seed"]
    model_seed = split_seed if seed_override is None else seed_override
    seed_suffix = f"_seed{model_seed}" if seed_override is not None else ""

    _, _, test_loader, class_names = build_dataloaders(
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
        pin_memory=False,
        seed=split_seed,
        shuffle_seed=model_seed,
    )

    n_classes = len(class_names)
    ckpt_path = results_dir / f"{model_type}{seed_suffix}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. "
            f"Run training first: python src/train.py --model {model_type}"
        )

    model = build_model(model_type, cfg, n_classes)
    model, best_epoch, best_val_loss = load_checkpoint(model, str(ckpt_path), device)
    model = model.to(device)
    param_info = model.count_parameters()

    print(f"\n{'='*55}")
    print(f"  Evaluating: {model_type.upper()} on test set (seed={model_seed})")
    print(f"{'='*55}")

    y_true, y_pred = predict(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics["parameters"] = param_info
    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss"] = round(float(best_val_loss), 4)
    metrics["split_seed"] = split_seed
    metrics["model_seed"] = model_seed

    history_path = results_dir / f"history_{model_type}{seed_suffix}.json"
    if history_path.exists():
        hist = load_json(str(history_path))
        metrics["training_time_sec"] = hist.get("total_training_sec")

    short_names = [c.replace("Tomato___", "") for c in class_names]
    plot_confusion_matrix(
        y_true, y_pred, short_names,
        save_path=str(results_dir / f"confusion_{model_type}{seed_suffix}.png"),
        title=f"Confusion Matrix — {model_type} (seed={model_seed})",
    )
    plot_sample_predictions(
        model, test_loader, class_names, device,
        save_path=str(results_dir / f"samples_{model_type}{seed_suffix}.png"),
    )
    save_metrics(metrics, str(results_dir / f"metrics_{model_type}{seed_suffix}.json"))

    return metrics, param_info, class_names, y_true, y_pred


def generate_comparison_outputs(
    all_metrics: Dict[str, dict],
    param_infos: Dict[str, dict],
    predictions: Dict[str, tuple],
    results_dir: Path,
    histories: Optional[Dict[str, dict]] = None,
    seed_suffix: str = "",
) -> dict:
    """Generate combined plots, parameter CSV, pairwise McNemar + Holm-Bonferroni tests, and JSON."""
    if len(param_infos) >= 2:
        plot_parameter_comparison(
            param_infos, save_path=str(results_dir / f"parameter_comparison{seed_suffix}.png")
        )
        save_parameter_comparison_csv(
            param_infos, str(results_dir / f"param_comparison{seed_suffix}.csv")
        )

    if histories is None:
        histories = {}
        for k in param_infos:
            hp = results_dir / f"history_{k}{seed_suffix}.json"
            if hp.exists():
                histories[k] = load_json(str(hp))
    if len(histories) >= 2:
        plot_combined_comparison(
            histories, save_path=str(results_dir / f"comparison_curves{seed_suffix}.png")
        )

    significance = {}
    raw_pvals_all = {}
    confirmatory_pairs = {"hybrid_vs_bottleneck", "hybrid_vs_unentangled"}
    model_keys = list(predictions.keys())
    for m_a, m_b in itertools.combinations(model_keys, 2):
        y_true_a, preds_a = predictions[m_a]
        y_true_b, preds_b = predictions[m_b]
        if not np.array_equal(y_true_a, y_true_b):
            raise ValueError(f"Test labels mismatch between {m_a} and {m_b}; cannot run paired McNemar test.")
        pair_name = f"{m_a}_vs_{m_b}"
        res = mcnemar_test(y_true_a, preds_a, preds_b)
        significance[pair_name] = res
        raw_pvals_all[pair_name] = res["exact_p_value"]

    holm_all = holm_bonferroni_adjust(raw_pvals_all)
    holm_conf = holm_bonferroni_adjust({
        k: v for k, v in raw_pvals_all.items()
        if k in confirmatory_pairs or f"{k.split('_vs_')[1]}_vs_{k.split('_vs_')[0]}" in confirmatory_pairs
    })
    for pair_name, p_adj in holm_all.items():
        significance[pair_name]["p_holm_all"] = p_adj
        if pair_name in holm_conf:
            significance[pair_name]["p_holm_confirmatory"] = holm_conf[pair_name]

    combined = dict(all_metrics)
    if significance:
        combined["statistical_tests"] = significance
        print("\n[Significance] Pairwise McNemar Tests (Holm-Bonferroni adjusted):")
        for pair, res in significance.items():
            conf_str = f", p_holm_conf={res['p_holm_confirmatory']}" if "p_holm_confirmatory" in res else ""
            print(
                f"  {pair}: a_only={res['n_a_only']}, b_only={res['n_b_only']}, "
                f"chi2={res['chi2_corrected']}, p={res['exact_p_value']}, "
                f"p_holm_all={res['p_holm_all']}{conf_str}"
            )

    save_metrics(combined, str(results_dir / f"metrics_combined{seed_suffix}.json"))
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--model", type=str, default="all",
                        choices=ALL_MODELS + ["both", "all"])
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "all":
        models_to_eval = ALL_MODELS
    elif args.model == "both":
        models_to_eval = ["hybrid", "classical"]
    else:
        models_to_eval = [args.model]

    seed_suffix = f"_seed{args.seed}" if args.seed is not None else ""
    all_metrics, param_infos, predictions = {}, {}, {}
    for model_type in models_to_eval:
        ckpt = results_dir / f"{model_type}{seed_suffix}_best.pth"
        if args.model == "all" and not ckpt.exists():
            print(f"[Skip] Checkpoint not found for '{model_type}': {ckpt}")
            continue
        metrics, params, _, y_true, y_pred = evaluate_model(
            model_type, cfg, device, seed_override=args.seed
        )
        all_metrics[model_type] = metrics
        param_infos[model_type] = params
        predictions[model_type] = (y_true, y_pred)

    if len(all_metrics) >= 2:
        generate_comparison_outputs(
            all_metrics, param_infos, predictions, results_dir, seed_suffix=seed_suffix
        )
