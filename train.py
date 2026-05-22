"""
TempLLM-KGRec — Training Script
================================
Usage:
    python train.py --dataset movielens --config configs/movielens.yaml
    python train.py --dataset amazon_electronics --config configs/amazon_electronics.yaml
    python train.py --dataset fb15k237 --config configs/fb15k237.yaml
    python train.py --dataset mind --config configs/mind.yaml

Low-memory (24GB GPU):
    python train.py --dataset movielens --config configs/movielens.yaml \
        --batch_size 512 --grad_accum_steps 4

Paper: Irawan & Sudarmaji, IJAIN 2026
Code:  https://github.com/dedimti/TempLLM-KGRec
"""

import os
import time
import argparse
import yaml
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from models.templlm_kgrec import TempLLMKGRec
from models.llm_bridge_encoder import precompute_llm_embeddings, select_anchors
from utils.metrics import evaluate_model, wilcoxon_significance_test
from utils.data_loader import InteractionDataset, load_kg_snapshots
from utils.logger import Logger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Train TempLLM-KGRec")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["movielens", "amazon_electronics", "fb15k237", "mind"])
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override config batch_size (use 512 for 24GB GPU)")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="Gradient accumulation steps (set 4 for 24GB GPU)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="checkpoints/")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    return parser.parse_args()


def train_epoch(model, dataloader, optimizer, kg_snapshots, llm_embeddings,
                config, device, grad_accum_steps=1):
    model.train()
    total_loss = total_bpr = total_ssl = total_align = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}

        loss, bpr_loss, ssl_loss, align_loss = model(
            batch, kg_snapshots, llm_embeddings, mode="train"
        )

        # Gradient accumulation for low-memory training
        loss = loss / grad_accum_steps
        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss  += loss.item() * grad_accum_steps
        total_bpr   += bpr_loss.item()
        total_ssl   += ssl_loss.item()
        total_align += align_loss.item()

    n = len(dataloader)
    return {
        "loss":       total_loss  / n,
        "bpr_loss":   total_bpr   / n,
        "ssl_loss":   total_ssl   / n,
        "align_loss": total_align / n,
    }


def main():
    args  = parse_args()
    cfg   = load_config(args.config)
    set_seed(args.seed)

    # Override batch_size if specified via CLI
    if args.batch_size:
        cfg["batch_size"] = args.batch_size

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Paths ────────────────────────────────────────────────────
    data_dir    = Path(cfg["data_dir"])
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = Logger(output_dir / f"{args.dataset}_train.log")
    logger.log(f"Config: {cfg}")

    # ── Step 1: Pre-compute LLM embeddings (offline, one-time) ───
    llm_emb_path = data_dir / "llm_embeddings" / "embeddings.pt"
    if llm_emb_path.exists():
        print(f"Loading cached LLM embeddings from {llm_emb_path}")
        llm_embeddings = torch.load(llm_emb_path, map_location=device)
    else:
        print("Pre-computing LLM embeddings (one-time, ~3h on A100 for MIND)...")
        print("Tip: Run scripts/precompute_llm.py separately to cache embeddings.")
        item_texts = load_item_texts(data_dir)
        llm_embeddings = precompute_llm_embeddings(
            item_texts,
            model_name=cfg["llm_model"],
            batch_size=cfg.get("llm_batch_size", 64),
            device=str(device),
            output_path=str(llm_emb_path),
        )
    llm_embeddings = llm_embeddings.to(device)

    # ── Step 2: Load temporal KG snapshots (C1) ──────────────────
    print("Loading temporal KG snapshots...")
    kg_snapshots = load_kg_snapshots(data_dir, cfg)
    kg_snapshots = [{k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in snap.items()} for snap in kg_snapshots]

    # ── Step 3: Load interaction datasets ────────────────────────
    train_dataset = InteractionDataset(data_dir / "train.pkl", cfg)
    val_dataset   = InteractionDataset(data_dir / "val.pkl",   cfg)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
    )

    # ── Step 4: Build model ───────────────────────────────────────
    class Config:
        pass

    model_cfg = Config()
    for k, v in cfg.items():
        setattr(model_cfg, k, v)

    model = TempLLMKGRec(model_cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    # Resume from checkpoint
    start_epoch = 1
    best_ndcg   = 0.0
    patience    = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_ndcg   = ckpt.get("best_ndcg", 0.0)
        print(f"Resumed from epoch {start_epoch - 1}, best NDCG@10={best_ndcg:.4f}")

    # ── Step 5: Training loop (Algorithm 1 in paper) ─────────────
    print(f"\nStarting training for up to {cfg['max_epochs']} epochs...")
    print(f"Early stopping patience: {cfg['patience']} (after {cfg['warmup_epochs']} warmup epochs)")

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        t0 = time.time()

        # Warm-start training (C1, C2, C3, C5)
        train_metrics = train_epoch(
            model, train_loader, optimizer,
            kg_snapshots, llm_embeddings, cfg, device,
            grad_accum_steps=args.grad_accum_steps,
        )

        # Cold-start MAML update (C4) — run on meta-tasks
        if hasattr(model, "meta_bridge"):
            meta_tasks = train_dataset.sample_cold_start_tasks(
                n_tasks=32,
                support_size=cfg["maml_support_size"],
            )
            model.meta_bridge.meta_train_step(meta_tasks, model, optimizer)

        elapsed = time.time() - t0

        # Validation
        val_results = evaluate_model(
            model, val_dataset, kg_snapshots, llm_embeddings,
            k_list=cfg.get("eval_k_list", [10, 20]),
            cold_start_k=cfg.get("cold_start_k", 5),
            device=device,
        )
        val_ndcg = val_results.get("NDCG@10", 0.0)

        logger.log(
            f"Epoch {epoch:3d} | "
            f"Loss={train_metrics['loss']:.4f} | "
            f"BPR={train_metrics['bpr_loss']:.4f} | "
            f"SSL={train_metrics['ssl_loss']:.4f} | "
            f"Align={train_metrics['align_loss']:.4f} | "
            f"Val NDCG@10={val_ndcg:.4f} | "
            f"Time={elapsed:.0f}s"
        )

        # Save best model
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            patience  = 0
            ckpt_path = output_dir / f"{args.dataset}_best.pt"
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_ndcg":       best_ndcg,
                "config":          cfg,
            }, ckpt_path)
            logger.log(f"  ✓ New best model saved: NDCG@10={best_ndcg:.4f}")
        else:
            if epoch > cfg.get("warmup_epochs", 30):
                patience += 1

        # Early stopping
        if patience >= cfg["patience"]:
            logger.log(f"Early stopping at epoch {epoch} (patience={cfg['patience']})")
            break

    logger.log(f"\nTraining complete. Best Val NDCG@10: {best_ndcg:.4f}")
    print(f"Best model saved to: {output_dir}/{args.dataset}_best.pt")
    print(f"Run evaluation: python evaluate.py --dataset {args.dataset} "
          f"--checkpoint {output_dir}/{args.dataset}_best.pt")


def load_item_texts(data_dir: Path) -> list:
    """Load item text descriptions for LLM embedding pre-computation."""
    import pickle
    text_path = data_dir / "item_texts.pkl"
    if text_path.exists():
        with open(text_path, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(
        f"Item texts not found at {text_path}. "
        f"Run scripts/preprocess.py first."
    )


if __name__ == "__main__":
    main()
