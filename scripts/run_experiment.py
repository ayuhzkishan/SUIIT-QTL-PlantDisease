"""
scripts/run_experiment.py
──────────────────────────
End-to-end experiment runner: trains BOTH models and evaluates both.
Run this single script to reproduce all results.

Usage (local):
    python scripts/run_experiment.py --config config.yaml

Usage (Colab):
    !python scripts/run_experiment.py --config config.yaml
"""

import argparse
import sys
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train    import train
from src.evaluate import evaluate_model
from src.utils    import (
    plot_combined_comparison, plot_parameter_comparison, save_metrics
)


def main(config_path: str):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(cfg["results"]["dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*65)
    print("  STEP 1/4 — Training Classical Baseline")
    print("="*65)
    _, classical_history, *_, class_names, classical_params = train(cfg, "classical")

    print("\n" + "="*65)
    print("  STEP 2/4 — Training Hybrid QTL Model")
    print("  NOTE: This is slower due to quantum simulation")
    print("="*65)
    _, hybrid_history, *_, _, hybrid_params = train(cfg, "hybrid")

    print("\n" + "="*65)
    print("  STEP 3/4 — Evaluating Both Models")
    print("="*65)
    hybrid_metrics,   hybrid_params,   class_names = evaluate_model("hybrid",    cfg, device)
    classical_metrics, classical_params, _          = evaluate_model("classical", cfg, device)

    print("\n" + "="*65)
    print("  STEP 4/4 — Generating Comparison Plots")
    print("="*65)
    plot_combined_comparison(
        hybrid_history, classical_history,
        save_path=str(results_dir / "comparison_curves.png"),
    )
    plot_parameter_comparison(
        hybrid_params, classical_params,
        save_path=str(results_dir / "parameter_comparison.png"),
    )

    all_metrics = {"hybrid": hybrid_metrics, "classical": classical_metrics}
    save_metrics(all_metrics, str(results_dir / "metrics_combined.json"))

    # ── Final summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  EXPERIMENT COMPLETE — RESULTS SUMMARY")
    print(f"{'='*65}")
    print(f"  {'METRIC':<28} {'HYBRID QTL':>15} {'CLASSICAL':>15}")
    print(f"  {'─'*28} {'─'*15} {'─'*15}")
    for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
        h = hybrid_metrics.get(key, "N/A")
        c = classical_metrics.get(key, "N/A")
        suffix = "%" if key == "accuracy" else ""
        print(f"  {key.replace('_',' ').title():<28} "
              f"{str(h)+suffix:>15} {str(c)+suffix:>15}")
    print(f"  {'Trainable Params':<28} "
          f"{hybrid_params['trainable']:>15,} "
          f"{classical_params['trainable']:>15,}")
    print(f"{'='*65}")
    print(f"\n  All results saved to: {results_dir.resolve()}/")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
