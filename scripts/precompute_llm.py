"""
Offline LLM Embedding Pre-computation (C2 — Step 1)
=====================================================
Computes LLaMA-3-8B embeddings for all items once before training.
Results are cached to disk and reused across all training runs.

Runtime: ~3.2 hours on A100 80GB for MIND dataset (|V|=161,013)
Memory:  ~16GB GPU VRAM for LLaMA-3-8B in float16

Usage:
    python scripts/precompute_llm.py --dataset movielens
    python scripts/precompute_llm.py --dataset mind --batch_size 32
"""

import os
import pickle
import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    required=True,
                        choices=["movielens", "amazon_electronics", "fb15k237", "mind"])
    parser.add_argument("--data_dir",   default="data/processed/")
    parser.add_argument("--model_name", default="meta-llama/Meta-Llama-3-8B",
                        help="HuggingFace model ID")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Items per forward pass (reduce if OOM)")
    parser.add_argument("--max_length", type=int, default=512,
                        help="Max token length per item description")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--dtype",      default="float16",
                        choices=["float16", "bfloat16", "float32"])
    return parser.parse_args()


def load_item_texts(data_dir: Path, dataset: str) -> list:
    """Load item text descriptions based on dataset."""
    text_path = data_dir / dataset / "item_texts.pkl"

    if text_path.exists():
        with open(text_path, "rb") as f:
            return pickle.load(f)

    # Fallback: try to build from raw metadata
    print(f"item_texts.pkl not found. Attempting to build from raw data...")
    return build_item_texts(data_dir, dataset)


def build_item_texts(data_dir: Path, dataset: str) -> list:
    """Build item text descriptions from raw metadata files."""
    if dataset == "movielens":
        movies_path = data_dir.parent / "raw" / "movielens" / "movies.csv"
        import pandas as pd
        df = pd.read_csv(movies_path, names=["movieId", "title", "genres"], skiprows=1)
        texts = [f"{row.title} | Genres: {row.genres.replace('|', ', ')}"
                 for _, row in df.iterrows()]
        return texts

    elif dataset == "amazon_electronics":
        import json
        meta_path = data_dir.parent / "raw" / "amazon_electronics" / "meta.json"
        texts = []
        with open(meta_path) as f:
            for line in f:
                item = json.loads(line)
                title = item.get("title", "")
                desc  = item.get("description", [""])[0] if item.get("description") else ""
                texts.append(f"{title}. {desc}"[:512])
        return texts

    elif dataset == "mind":
        news_path = data_dir.parent / "raw" / "mind" / "news.tsv"
        import pandas as pd
        df = pd.read_csv(news_path, sep="\t",
                         names=["news_id","category","subcategory",
                                "title","abstract","url","title_entities","abstract_entities"])
        texts = [f"{row.title}. {row.abstract}" for _, row in df.iterrows()]
        return texts

    elif dataset == "fb15k237":
        # Use entity descriptions from Wikidata or fallback to entity names
        entity_path = data_dir.parent / "raw" / "fb15k237" / "entity2text.txt"
        if entity_path.exists():
            texts = []
            with open(entity_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    texts.append(parts[1] if len(parts) > 1 else parts[0])
            return texts
        else:
            # Fallback: use entity IDs as text
            with open(data_dir / "fb15k237" / "triples.pkl", "rb") as f:
                triples = pickle.load(f)
            entities = sorted(set(t["head"] for t in triples) |
                              set(t["tail"] for t in triples))
            return [e.replace("/", " ").replace(".", " ") for e in entities]

    raise ValueError(f"Unknown dataset: {dataset}")


def compute_embeddings(texts, model_name, batch_size=64,
                       max_length=512, device="cuda", dtype="float16"):
    """
    Compute mean-pooled embeddings for all item texts using LLaMA-3-8B.

    Mean pooling over last hidden state (following standard practice).
    """
    from transformers import AutoTokenizer, AutoModel

    dtype_map = {
        "float16":  torch.float16,
        "bfloat16": torch.bfloat16,
        "float32":  torch.float32,
    }
    torch_dtype = dtype_map[dtype]

    print(f"Loading {model_name} in {dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()

    all_embeddings = []
    n_batches = (len(texts) + batch_size - 1) // batch_size

    print(f"Computing embeddings for {len(texts):,} items "
          f"({n_batches} batches of {batch_size})...")

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i + batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)

            # Mean pooling over token dimension
            hidden  = outputs.last_hidden_state          # [B, T, d_llm]
            mask    = inputs["attention_mask"].unsqueeze(-1).float()
            emb     = (hidden * mask).sum(1) / mask.sum(1)  # [B, d_llm]
            all_embeddings.append(emb.cpu().float())

    embeddings = torch.cat(all_embeddings, dim=0)   # [N, d_llm]
    print(f"  Embeddings shape: {embeddings.shape}")
    return embeddings


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    # Load item texts
    print(f"Loading item texts for {args.dataset}...")
    texts = load_item_texts(data_dir, args.dataset)
    print(f"  {len(texts):,} item texts loaded")

    # Save item texts if not cached
    text_path = data_dir / args.dataset / "item_texts.pkl"
    if not text_path.exists():
        with open(text_path, "wb") as f:
            pickle.dump(texts, f)
        print(f"  Item texts cached → {text_path}")

    # Compute embeddings
    embeddings = compute_embeddings(
        texts,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        dtype=args.dtype,
    )

    # Save
    out_dir  = data_dir / args.dataset / "llm_embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "embeddings.pt"
    torch.save(embeddings, out_path)
    print(f"  LLM embeddings saved → {out_path}")
    print(f"  Shape: {embeddings.shape}  "
          f"Size: {embeddings.numel() * 4 / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
