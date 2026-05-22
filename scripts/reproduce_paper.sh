#!/bin/bash
# =============================================================================
# Reproduce all main results from the paper (Tables 4, 5, 6)
# TempLLM-KGRec: IJAIN 2026
# Runtime: ~23-31 hours total on A100 80GB
# =============================================================================

set -e

DATASETS=("movielens" "amazon_electronics" "fb15k237" "mind")
SEEDS=(42 123 456 789 1024)
RESULTS_DIR="experiments/paper_results"
mkdir -p $RESULTS_DIR

echo "============================================================"
echo "TempLLM-KGRec — Paper Reproduction Script"
echo "Reproducing Tables 4, 5, 6 from IJAIN 2026 paper"
echo "============================================================"

# Step 1: Preprocess all datasets
echo ""
echo "[Step 1/4] Preprocessing datasets..."
for ds in "${DATASETS[@]}"; do
    echo "  Processing $ds..."
    python scripts/preprocess.py --dataset $ds
done

# Step 2: Build KG snapshots (C1)
echo ""
echo "[Step 2/4] Building temporal KG snapshots (C1)..."
for ds in "${DATASETS[@]}"; do
    echo "  Building snapshots for $ds..."
    python scripts/build_snapshots.py --dataset $ds --delta_t 30 --lambda_decay 0.1
done

# Step 3: Pre-compute LLM embeddings (C2, offline)
echo ""
echo "[Step 3/4] Pre-computing LLM embeddings (C2)..."
echo "  Note: This takes ~3.2h for MIND on A100. Skip if already cached."
for ds in "${DATASETS[@]}"; do
    LLM_CACHE="data/processed/${ds}/llm_embeddings/embeddings.pt"
    if [ -f "$LLM_CACHE" ]; then
        echo "  $ds: Using cached embeddings ($LLM_CACHE)"
    else
        echo "  Computing embeddings for $ds..."
        python scripts/precompute_llm.py --dataset $ds --batch_size 64
    fi
done

# Step 4: Train and evaluate (5 seeds × 4 datasets)
echo ""
echo "[Step 4/4] Training and evaluating (5 seeds × 4 datasets)..."

for ds in "${DATASETS[@]}"; do
    echo ""
    echo "  === Dataset: $ds ==="
    DS_RESULTS="$RESULTS_DIR/$ds"
    mkdir -p $DS_RESULTS

    SEED_NDCG=()
    for seed in "${SEEDS[@]}"; do
        echo "    Training seed=$seed..."
        python train.py \
            --dataset $ds \
            --config  configs/${ds}.yaml \
            --seed    $seed \
            --output_dir checkpoints/${ds}_seed${seed}/

        echo "    Evaluating seed=$seed..."
        python evaluate.py \
            --dataset    $ds \
            --checkpoint checkpoints/${ds}_seed${seed}/${ds}_best.pt \
            --output     $DS_RESULTS/seed${seed}_full.json
    done

    # Aggregate results across seeds
    python - <<EOF
import json, glob, numpy as np
files = sorted(glob.glob("$DS_RESULTS/seed*_full.json"))
ndcg10 = [json.load(open(f))["results"]["NDCG@10"] for f in files]
cold10 = [json.load(open(f))["results"].get("Cold_NDCG@10", 0) for f in files]
print(f"  {ds} Results (mean ± std over {len(files)} seeds):")
print(f"    Warm NDCG@10: {np.mean(ndcg10):.4f} ± {np.std(ndcg10):.4f}")
print(f"    Cold NDCG@10: {np.mean(cold10):.4f} ± {np.std(cold10):.4f}")
summary = {"dataset": "$ds", "n_seeds": len(files),
           "warm_ndcg10_mean": np.mean(ndcg10), "warm_ndcg10_std": np.std(ndcg10),
           "cold_ndcg10_mean": np.mean(cold10), "cold_ndcg10_std": np.std(cold10)}
json.dump(summary, open("$DS_RESULTS/summary.json", "w"), indent=2)
EOF
done

# Ablation study (Table 6) on MovieLens-20M only
echo ""
echo "  === Ablation Study (Table 6) — MovieLens-20M ==="
ABLATIONS=("no_temporal" "no_llm_align" "no_dynamic_prop" "no_meta_bridge" "no_ssl" "sequential")
ABL_DIR="$RESULTS_DIR/ablation"
mkdir -p $ABL_DIR

# Use seed=42 checkpoint for ablation
for abl in "${ABLATIONS[@]}"; do
    echo "    Ablation: $abl"
    python evaluate.py \
        --dataset    movielens \
        --checkpoint checkpoints/movielens_seed42/movielens_best.pt \
        --ablation   $abl \
        --output     $ABL_DIR/${abl}.json
done

# Full model for comparison
python evaluate.py \
    --dataset    movielens \
    --checkpoint checkpoints/movielens_seed42/movielens_best.pt \
    --ablation   full \
    --output     $ABL_DIR/full.json

echo ""
echo "============================================================"
echo "Reproduction complete!"
echo "Results saved to: $RESULTS_DIR/"
echo ""
echo "Compare with paper values:"
echo "  Table 4 (Warm-Start):  experiments/paper_results/*/summary.json"
echo "  Table 5 (Cold-Start):  experiments/paper_results/*/summary.json"
echo "  Table 6 (Ablation):    experiments/paper_results/ablation/*.json"
echo "============================================================"
