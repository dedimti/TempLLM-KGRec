"""
Data Preprocessing Script for TempLLM-KGRec
=============================================
Prepares raw datasets for training.

Usage:
    python scripts/preprocess.py --dataset movielens --min_rating 4 --min_interactions 5
    python scripts/preprocess.py --dataset amazon_electronics --min_rating 4 --min_interactions 5
    python scripts/preprocess.py --dataset fb15k237
    python scripts/preprocess.py --dataset mind --binarize_clicks True
"""

import os
import pickle
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["movielens", "amazon_electronics", "fb15k237", "mind"])
    parser.add_argument("--raw_dir",  default="data/raw/")
    parser.add_argument("--out_dir",  default="data/processed/")
    parser.add_argument("--min_rating",       type=float, default=4.0)
    parser.add_argument("--min_interactions", type=int,   default=5)
    parser.add_argument("--binarize_clicks",  type=bool,  default=True)
    parser.add_argument("--kg_hops",  type=int, default=3)
    parser.add_argument("--val_ratio",  type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.20)
    return parser.parse_args()


def filter_interactions(df, min_rating=4.0, min_interactions=5):
    """Filter by rating threshold and minimum interaction count."""
    if "rating" in df.columns:
        df = df[df["rating"] >= min_rating]

    # Filter users and items with too few interactions
    for _ in range(3):  # iterate to handle cascading effects
        user_counts = df.groupby("user_id")["item_id"].count()
        item_counts = df.groupby("item_id")["user_id"].count()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_interactions].index)]
        df = df[df["item_id"].isin(item_counts[item_counts >= min_interactions].index)]

    return df.reset_index(drop=True)


def chronological_split(df, val_ratio=0.10, test_ratio=0.20):
    """Chronological 70/10/20 split based on timestamp."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    n  = len(df)
    train_end = int(n * (1 - val_ratio - test_ratio))
    val_end   = int(n * (1 - test_ratio))

    train = df.iloc[:train_end]
    val   = df.iloc[train_end:val_end]
    test  = df.iloc[val_end:]

    return train, val, test


def leave_one_out_split(df):
    """Leave-one-out: last interaction per user → test, second last → val."""
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    test_idx = df.groupby("user_id").tail(1).index
    val_idx  = df.drop(test_idx).groupby("user_id").tail(1).index

    test  = df.loc[test_idx]
    val   = df.loc[val_idx]
    train = df.drop(test_idx).drop(val_idx)

    return train, val, test


def encode_ids(df, user_col="user_id", item_col="item_id"):
    """Map raw user/item IDs to sequential integers starting from 0."""
    users = {u: i for i, u in enumerate(sorted(df[user_col].unique()))}
    items = {v: i for i, v in enumerate(sorted(df[item_col].unique()))}
    df[user_col] = df[user_col].map(users)
    df[item_col] = df[item_col].map(items)
    return df, users, items


def preprocess_movielens(raw_dir, out_dir, args):
    print("Preprocessing MovieLens-20M...")
    ratings_path = Path(raw_dir) / "movielens" / "ratings.csv"
    df = pd.read_csv(ratings_path,
                     names=["user_id", "item_id", "rating", "timestamp"],
                     skiprows=1)

    df = filter_interactions(df, args.min_rating, args.min_interactions)
    df, user_map, item_map = encode_ids(df)

    train_loo, val_loo, test_loo   = leave_one_out_split(df)
    train_chr, val_chr, test_chr   = chronological_split(df, args.val_ratio, args.test_ratio)

    out = Path(out_dir) / "movielens"
    out.mkdir(parents=True, exist_ok=True)

    for name, data in [("train", train_loo), ("val", val_loo), ("test", test_loo),
                        ("train_temporal", train_chr), ("val_temporal", val_chr),
                        ("test_temporal", test_chr)]:
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(data.to_dict("records"), f)

    with open(out / "user_map.pkl", "wb") as f: pickle.dump(user_map, f)
    with open(out / "item_map.pkl", "wb") as f: pickle.dump(item_map, f)

    print(f"  Users: {len(user_map):,}  Items: {len(item_map):,}  "
          f"Interactions: {len(df):,}  Sparsity: "
          f"{1 - len(df)/(len(user_map)*len(item_map)):.4%}")
    print(f"  Saved to {out}/")


def preprocess_amazon(raw_dir, out_dir, args):
    print("Preprocessing Amazon Electronics...")
    import json
    reviews = []
    path = Path(raw_dir) / "amazon_electronics" / "reviews.json"
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            reviews.append({
                "user_id":   r["reviewerID"],
                "item_id":   r["asin"],
                "rating":    float(r["overall"]),
                "timestamp": int(r["unixReviewTime"]),
            })
    df = pd.DataFrame(reviews)
    df = filter_interactions(df, args.min_rating, args.min_interactions)
    df, user_map, item_map = encode_ids(df)

    train, val, test = leave_one_out_split(df)
    out = Path(out_dir) / "amazon_electronics"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("val", val), ("test", test)]:
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(data.to_dict("records"), f)
    print(f"  Users: {len(user_map):,}  Items: {len(item_map):,}  Saved to {out}/")


def preprocess_fb15k237(raw_dir, out_dir, args):
    print("Preprocessing FB15k-237...")
    triples = []
    for split in ["train", "valid", "test"]:
        path = Path(raw_dir) / "fb15k237" / f"{split}.txt"
        with open(path) as f:
            for line in f:
                h, r, t = line.strip().split("\t")
                triples.append({"head": h, "relation": r, "tail": t, "split": split})
    df = pd.DataFrame(triples)

    out = Path(out_dir) / "fb15k237"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "triples.pkl", "wb") as f:
        pickle.dump(df.to_dict("records"), f)
    print(f"  Triples: {len(df):,}  Saved to {out}/")


def preprocess_mind(raw_dir, out_dir, args):
    print("Preprocessing MIND...")
    behaviors_path = Path(raw_dir) / "mind" / "behaviors.tsv"
    df = pd.read_csv(behaviors_path, sep="\t",
                     names=["impression_id", "user_id", "time", "history", "impressions"])

    records = []
    for _, row in df.iterrows():
        if pd.isna(row["impressions"]): continue
        ts = pd.Timestamp(row["time"]).timestamp()
        for imp in str(row["impressions"]).split():
            parts = imp.split("-")
            if len(parts) == 2:
                news_id, click = parts[0], int(parts[1])
                if click == 1:
                    records.append({"user_id": row["user_id"],
                                    "item_id": news_id,
                                    "timestamp": int(ts)})
    df_clicks = pd.DataFrame(records)
    df_clicks = filter_interactions(df_clicks, min_rating=0, min_interactions=args.min_interactions)
    df_clicks, user_map, item_map = encode_ids(df_clicks)

    train, val, test = leave_one_out_split(df_clicks)
    out = Path(out_dir) / "mind"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("val", val), ("test", test)]:
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(data.to_dict("records"), f)
    print(f"  Users: {len(user_map):,}  Items: {len(item_map):,}  Saved to {out}/")


def main():
    args = parse_args()
    dispatch = {
        "movielens":           preprocess_movielens,
        "amazon_electronics":  preprocess_amazon,
        "fb15k237":            preprocess_fb15k237,
        "mind":                preprocess_mind,
    }
    dispatch[args.dataset](args.raw_dir, args.out_dir, args)
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
