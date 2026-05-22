"""
TempLLM-KGRec — Evaluation Script
===================================
Reproduces all results from Tables 4, 5, and 6 in the paper.

Usage:
    # Evaluate warm-start + cold-start (full paper results)
    python evaluate.py --dataset movielens --checkpoint checkpoints/movielens_best.pt

    # Reproduce full paper Table 4 (all datasets)
    bash scripts/reproduce_paper.sh

    # Ablation study (Table 6)
    python evaluate.py --dataset movielens --checkpoint checkpoints/movielens_best.pt \
        --ablation no_temporal

Paper: Irawan & Sudarmaji, IJAIN 2026
Code:  https://github.com/dedimti/TempLLM-KGRec
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon

from models.templlm_kgrec import TempLLMKGRec
from utils.metrics import evaluate_model, retention_rate
from utils.data_loader import load_kg_snapshots, load_test_data


ABLATION_CONFIGS = {
    "no_temporal":    {"use_temporal": False},
    "no_llm_align":   {"use_llm_align": False},
    "no_dynamic_prop":{"use_dynamic_prop": False},
    "no_meta_bridge": {"use_meta_bridge": False},
    "no_ssl":         {"use_ssl": False},
    "sequential":     {"joint_training": False},
    "full":           {},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate TempLLM-KGRec")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["movielens", "amazon_electronics", "fb15k237", "mind"])
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint (.pt file)")
    parser.add_argument("--config", type=str, default=None,
                        help="Config YAML (auto-detected from checkpoint if omitted)")
    parser.add_argument("--ablation", type=str, default="full",
                        choices=list(ABLATION_CONFIGS.keys()),
                        help="Ablation variant to evaluate (default: full model)")
    parser.add_argument("--k_list", type=int, nargs="+", default=[10, 20],
                        help="Cutoff values for NDCG@K and Recall@K")
    parser.add_argument("--cold_start_k", type=int, default=5,
                        help="Max training interactions for cold-start users")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    return parser.parse_args()


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    return ckpt


def print_results(results: dict, dataset: str, ablation: str):
    print("\n" + "=" * 60)
    print(f"  TempLLM-KGRec Evaluation Results")
    print(f"  Dataset : {dataset}")
    print(f"  Variant : {ablation}")
    print("=" * 60)

    warm_keys = [k for k in results if not k.startswith("Cold")]
    cold_keys = [k for k in results if k.startswith("Cold")]

    if warm_keys:
        print("\n  Warm-Start Performance:")
        for k in sorted(warm_keys):
            print(f"    {k:<20} {results[k]:.4f}")

    if cold_keys:
        print("\n  Cold-Start Performance (≤5 interactions):")
        for k in sorted(cold_keys):
            metric_name = k.replace("Cold_", "")
            print(f"    {metric_name:<20} {results[k]:.4f}")

    # Retention rates
    print("\n  Warm-to-Cold Retention Rates:")
    for k_val in [10, 20]:
        warm_key = f"NDCG@{k_val}"
        cold_key = f"Cold_NDCG@{k_val}"
        if warm_key in results and cold_key in results:
            ret = retention_rate(results[warm_key], results[cold_key])
            print(f"    Retention@{k_val:<10} {ret:.1f}%")

    print("=" * 60)


def main():
    args   = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = load_checkpoint(args.checkpoint, device)
    cfg  = ckpt.get("config", {})

    # Override with config file if provided
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f))

    # Apply ablation overrides
    ablation_overrides = ABLATION_CONFIGS[args.ablation]
    cfg.update(ablation_overrides)

    data_dir = Path(cfg.get("data_dir", f"data/processed/{args.dataset}/"))

    # Build model
    class Config:
        pass
    model_cfg = Config()
    for k, v in cfg.items():
        setattr(model_cfg, k, v)

    model = TempLLMKGRec(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load data
    print("Loading KG snapshots and test data...")
    kg_snapshots   = load_kg_snapshots(data_dir, cfg)
    kg_snapshots   = [{k: v.to(device) if torch.is_tensor(v) else v
                       for k, v in snap.items()} for snap in kg_snapshots]

    llm_emb_path   = data_dir / "llm_embeddings" / "embeddings.pt"
    llm_embeddings = torch.load(llm_emb_path, map_location=device)

    test_data = load_test_data(data_dir / "test.pkl")

    # Full-ranking evaluation
    print("Running full-ranking evaluation (this may take several minutes)...")
    results = evaluate_model(
        model       = model,
        test_data   = test_data,
        kg_snapshots= kg_snapshots,
        llm_embeddings = llm_embeddings,
        k_list      = args.k_list,
        cold_start_k= args.cold_start_k,
        device      = str(device),
    )

    print_results(results, args.dataset, args.ablation)

    # Save results
    if args.output:
        import json
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({
                "dataset":  args.dataset,
                "ablation": args.ablation,
                "results":  results,
            }, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    return results


if __name__ == "__main__":
    main()
