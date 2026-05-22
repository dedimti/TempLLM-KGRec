"""
Data Loading Utilities for TempLLM-KGRec
"""

import pickle
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    """
    PyTorch Dataset for user-item interaction training.
    Returns (user, pos_item, neg_item) triplets for BPR training.
    """

    def __init__(self, data_path, config):
        with open(data_path, "rb") as f:
            self.records = pickle.load(f)

        self.config          = config
        self.num_neg_samples = config.get("negative_samples", 200)

        # Build user→items mapping for negative sampling
        self.user_items = {}
        all_items       = set()
        for r in self.records:
            uid = r["user_id"]
            iid = r["item_id"]
            if uid not in self.user_items:
                self.user_items[uid] = set()
            self.user_items[uid].add(iid)
            all_items.add(iid)
        self.all_items = list(all_items)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        user   = record["user_id"]
        pos    = record["item_id"]

        # Uniform negative sampling
        neg = random.choice(self.all_items)
        while neg in self.user_items.get(user, set()):
            neg = random.choice(self.all_items)

        return {
            "user_ids":     torch.tensor(user, dtype=torch.long),
            "pos_item_ids": torch.tensor(pos,  dtype=torch.long),
            "neg_item_ids": torch.tensor(neg,  dtype=torch.long),
        }

    def sample_cold_start_tasks(self, n_tasks=32, support_size=5):
        """
        Sample MAML meta-tasks for cold-start training (C4).
        Each task = (support set of K interactions, query set).
        """
        tasks = []
        cold_users = [uid for uid, items in self.user_items.items()
                      if len(items) <= support_size * 2]

        if not cold_users:
            return tasks

        sampled = random.sample(cold_users, min(n_tasks, len(cold_users)))

        for uid in sampled:
            items = list(self.user_items[uid])
            random.shuffle(items)
            support_items = items[:support_size]
            query_items   = items[support_size:support_size * 2] or items[:1]

            def make_set(pos_items):
                negs = []
                for _ in pos_items:
                    neg = random.choice(self.all_items)
                    while neg in self.user_items.get(uid, set()):
                        neg = random.choice(self.all_items)
                    negs.append(neg)
                return {
                    "pos_item_emb": torch.tensor(pos_items, dtype=torch.long),
                    "neg_item_emb": torch.tensor(negs,      dtype=torch.long),
                }

            tasks.append({
                "user_id":       torch.tensor(uid, dtype=torch.long),
                "support_set":   make_set(support_items),
                "query_set":     make_set(query_items),
                "kg_schema_stats": torch.zeros(34),  # filled by KG schema encoder
            })

        return tasks


def load_kg_snapshots(data_dir, config):
    """Load pre-built temporal KG snapshots from disk."""
    snap_path = Path(data_dir) / "kg_snapshots.pkl"
    if not snap_path.exists():
        raise FileNotFoundError(
            f"KG snapshots not found at {snap_path}. "
            f"Run: python scripts/build_snapshots.py --dataset <dataset>"
        )
    with open(snap_path, "rb") as f:
        snapshots = pickle.load(f)
    return snapshots


def load_test_data(test_path):
    """Load test set as list of user evaluation records."""
    with open(test_path, "rb") as f:
        records = pickle.load(f)
    return records
