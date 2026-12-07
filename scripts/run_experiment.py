"""
scripts/run_experiment.py
──────────────────────────
End-to-end experiment runner: trains Classical Linear, Linear Bottleneck,
Classical Bottleneck MLP, Unentangled VQC, and Hybrid QTL models on a fixed
stratified split (`dataset.random_seed`), evaluates all models on the exact
same held-out test set, runs pairwise McNemar tests (Holm-Bonferroni adjusted),
and aggregates multi-seed statistics + paired cross-seed tests.

Usage:
    python scripts/run_experiment.py --config config.yaml
    python scripts/run_experiment.py --config config.yaml --seeds 42 43 44 45 46
"""

import argparse
import itertools
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import evaluate_model, generate_comparison_outputs
from src.train import MODEL_CHOICES, train
from src.utils import holm_bonferroni_adjust, paired_seed_comparison, save_metrics

DEFAULT_MODELS_ORDER = ["classical", "linear_bottleneck", "bottleneck", "unentangled", "hybrid"]


def run_single(cfg: dict, models_order: List[str], seed: Optional[int] = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    active_seed = seed if seed is not None else cfg["dataset"]["random_seed"]
    seed_suffix = f"_seed{seed}" if seed is not None else ""
    histories, all_metrics, param_infos, predictions = {}, {}, {}, {}

    for idx, model_type in enumerate(models_order, start=1):
        print(f"\n{'='*65}")
        print(f"  TRAINING {idx}/{len(models_order)} — {model_type.upper()} (model_seed={active_seed})")
        print(f"{'='*65}")
        _, hist, *_, params = train(cfg, model_type, seed_override=seed)
        histories[model_type] = hist

    for model_type in models_order:
        metrics, params, _, y_true, y_pred = evaluate_model(
            model_type, cfg, device, seed_override=seed
        )
        all_metrics[model_type] = metrics
        param_infos[model_type] = params
        predictions[model_type] = (y_true, y_pred)

    combined = generate_comparison_outputs(
        all_metrics,
        param_infos,
        predictions,
        results_dir,
        histories=histories,
        seed_suffix=seed_suffix,
    )
    return combined, param_infos


def main(config_path: str, models_order: List[str], seeds: Optional[List[int]] = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["results"]["dir"])
    if not seeds:
        combined, param_infos = run_single(cfg, models_order, seed=None)
        _print_summary(combined, param_infos, models_order, results_dir)
        return

    per_seed = []
    for s in seeds:
        combined, param_infos = run_single(cfg, models_order, seed=s)
        per_seed.append(combined)

    summary = {"seeds": seeds, "split_seed": cfg["dataset"]["random_seed"], "models": {}}
    for model_type in models_order:
        summary["models"][model_type] = {"trainable_params": param_infos[model_type]["trainable"]}
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            vals = [run[model_type][key] for run in per_seed]
            summary["models"][model_type][key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "values": vals,
            }

    # Paired cross-seed statistical comparisons (confirmatory 2-pair vs all-pair exploratory)
    confirmatory_pairs = {
        "hybrid_vs_bottleneck", "bottleneck_vs_hybrid",
        "hybrid_vs_unentangled", "unentangled_vs_hybrid",
    }
    paired_tests = {}
    for metric_key in ("accuracy", "macro_f1"):
        paired_tests[metric_key] = {}
        raw_t_all, raw_perm_all = {}, {}
        for m_a, m_b in itertools.combinations(models_order, 2):
            vals_a = summary["models"][m_a][metric_key]["values"]
            vals_b = summary["models"][m_b][metric_key]["values"]
            res = paired_seed_comparison(vals_a, vals_b)
            pair_name = f"{m_a}_vs_{m_b}"
            paired_tests[metric_key][pair_name] = res
            raw_t_all[pair_name] = res["paired_t_p_value"]
            raw_perm_all[pair_name] = res["exact_sign_flip_p"]

        holm_t_all = holm_bonferroni_adjust(raw_t_all)
        holm_perm_all = holm_bonferroni_adjust(raw_perm_all)
        holm_t_conf = holm_bonferroni_adjust({k: v for k, v in raw_t_all.items() if k in confirmatory_pairs})
        holm_perm_conf = holm_bonferroni_adjust({k: v for k, v in raw_perm_all.items() if k in confirmatory_pairs})

        for pair_name in raw_t_all:
            paired_tests[metric_key][pair_name]["p_t_holm_all"] = holm_t_all[pair_name]
            paired_tests[metric_key][pair_name]["p_perm_holm_all"] = holm_perm_all[pair_name]
            if pair_name in holm_t_conf:
                paired_tests[metric_key][pair_name]["p_t_holm_confirmatory"] = holm_t_conf[pair_name]
                paired_tests[metric_key][pair_name]["p_perm_holm_confirmatory"] = holm_perm_conf[pair_name]

    summary["paired_cross_seed_tests"] = paired_tests
    save_metrics(summary, str(results_dir / "metrics_multiseed_summary.json"))


def _print_summary(all_metrics: dict, param_infos: dict, models_order: List[str], results_dir: Path) -> None:
    col_w = 18
    total_w = 24 + len(models_order) * col_w
    print(f"\n{'='*total_w}")
    print("  EXPERIMENT COMPLETE — RESULTS SUMMARY")
    print(f"{'='*total_w}")
    header = f"  {'METRIC':<22}" + "".join(f"{m.upper():>{col_w}}" for m in models_order)
    print(header)
    print(f"  {'─'*22}" + "".join(f"{'─'*(col_w-1):>{col_w}}" for _ in models_order))
    for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
        suffix = "%" if key == "accuracy" else ""
        row = f"  {key.replace('_', ' ').title():<22}" + "".join(
            f"{str(all_metrics[m][key]) + suffix:>{col_w}}" for m in models_order
        )
        print(row)
    prow = f"  {'Trainable Params':<22}" + "".join(
        f"{param_infos[m]['trainable']:>{col_w},}" for m in models_order
    )
    print(prow)
    print(f"{'='*total_w}")
    print(f"\n  All results saved to: {results_dir.resolve()}/\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS_ORDER,
        choices=MODEL_CHOICES,
        help="Subset/order of models to run",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Optional list of model training seeds (split_seed remains fixed)",
    )
    args = parser.parse_args()
    main(args.config, args.models, args.seeds)
