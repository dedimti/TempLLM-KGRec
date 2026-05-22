"""
Temporal KG Snapshot Builder (C1)
===================================
Partitions interaction history into non-overlapping monthly snapshots
as described in Section 3.1 of the paper.

Usage:
    python scripts/build_snapshots.py --dataset movielens --delta_t 30 --lambda_decay 0.1
"""

import pickle
import argparse
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",      required=True)
    parser.add_argument("--data_dir",     default="data/processed/")
    parser.add_argument("--delta_t",      type=int,   default=30,  help="Days per snapshot")
    parser.add_argument("--lambda_decay", type=float, default=0.1, help="Time-decay λ")
    parser.add_argument("--min_lifetime", type=int,   default=5,   help="Min entity lifetime (days)")
    parser.add_argument("--kg_path",      default=None, help="Path to KG triples (optional)")
    return parser.parse_args()


def build_snapshots(interactions, delta_t=30, lambda_decay=0.1, min_lifetime=5):
    """
    Build ordered temporal KG snapshots from interaction history.

    Paper Section 3.1:
        α(t, t') = exp(-λ(t - t'))
        Entity lifetime l_v = t_last(v) - t_first(v)
        Discard entities with lifetime < min_lifetime days

    Args:
        interactions: list of dicts {user_id, item_id, timestamp}
        delta_t: snapshot window width in days
        lambda_decay: time-decay coefficient λ
        min_lifetime: minimum entity activity span in days

    Returns:
        snapshots: list of dicts with keys:
            - edge_index: [2, E] torch.LongTensor
            - edge_attr:  [E]    torch.FloatTensor (timestamps in days)
            - entity_ids: [N]    torch.LongTensor
            - entity_lifetimes: [N] torch.FloatTensor
            - snapshot_time: float (days from epoch)
    """
    if not interactions:
        return []

    # Convert timestamps to days from earliest interaction
    ts_arr  = np.array([r["timestamp"] for r in interactions], dtype=np.float64)
    t_min   = ts_arr.min()
    ts_days = (ts_arr - t_min) / 86400.0  # seconds → days

    users    = np.array([r["user_id"] for r in interactions])
    items    = np.array([r["item_id"] for r in interactions])
    t_max    = ts_days.max()

    # Compute entity lifetimes
    entity_first = defaultdict(lambda: float("inf"))
    entity_last  = defaultdict(float)
    for i, ts in enumerate(ts_days):
        for eid in [users[i], items[i]]:
            entity_first[eid] = min(entity_first[eid], ts)
            entity_last[eid]  = max(entity_last[eid],  ts)

    lifetime = {eid: entity_last[eid] - entity_first[eid]
                for eid in entity_first}

    # Build snapshots
    n_snapshots = max(1, int(np.ceil(t_max / delta_t)))
    snapshots   = []

    for b in range(n_snapshots):
        t_start = b * delta_t
        t_end   = (b + 1) * delta_t

        # Edges active in this window
        mask = (ts_days >= t_start) & (ts_days < t_end)
        if mask.sum() == 0:
            continue

        snap_users = users[mask]
        snap_items = items[mask]
        snap_ts    = ts_days[mask].astype(np.float32)

        # Entity set for this snapshot (both users and items)
        entity_ids = np.unique(np.concatenate([snap_users, snap_items]))

        # Filter ephemeral entities (lifetime < min_lifetime)
        entity_ids = np.array([e for e in entity_ids
                                if lifetime.get(e, 0) >= min_lifetime])
        if len(entity_ids) == 0:
            continue

        entity_set = set(entity_ids)
        valid      = np.array([u in entity_set and v in entity_set
                               for u, v in zip(snap_users, snap_items)])
        if valid.sum() == 0:
            continue

        snap_users = snap_users[valid]
        snap_items = snap_items[valid]
        snap_ts    = snap_ts[valid]

        # Compute time-decay weights: α(t_end, t') = exp(-λ(t_end - t'))
        alpha = np.exp(-lambda_decay * (t_end - snap_ts)).astype(np.float32)

        # Build bidirectional edges: user→item and item→user
        src = np.concatenate([snap_users, snap_items])
        dst = np.concatenate([snap_items, snap_users])
        ts2 = np.concatenate([snap_ts,    snap_ts])
        alp = np.concatenate([alpha,      alpha])

        edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
        edge_attr  = torch.tensor(ts2, dtype=torch.float32)
        alpha_t    = torch.tensor(alp, dtype=torch.float32)

        entity_lifetimes = torch.tensor(
            [lifetime.get(e, 0.0) for e in entity_ids], dtype=torch.float32
        )

        snapshots.append({
            "edge_index":       edge_index,
            "edge_attr":        edge_attr,
            "alpha":            alpha_t,
            "entity_ids":       torch.tensor(entity_ids, dtype=torch.long),
            "entity_lifetimes": entity_lifetimes,
            "snapshot_time":    float(t_end),
            "snapshot_idx":     b,
        })

    print(f"  Built {len(snapshots)} snapshots "
          f"(Δt={delta_t}d, λ={lambda_decay}, min_lifetime={min_lifetime}d)")
    return snapshots


def main():
    args = parse_args()
    data_dir = Path(args.data_dir) / args.dataset

    # Load training interactions
    with open(data_dir / "train.pkl", "rb") as f:
        interactions = pickle.load(f)

    print(f"Building snapshots for {args.dataset}...")
    print(f"  Interactions: {len(interactions):,}")

    snapshots = build_snapshots(
        interactions,
        delta_t=args.delta_t,
        lambda_decay=args.lambda_decay,
        min_lifetime=args.min_lifetime,
    )

    # Save snapshots
    out_path = data_dir / "kg_snapshots.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(snapshots, f)
    print(f"  Saved {len(snapshots)} snapshots → {out_path}")

    # Summary stats
    n_edges = sum(s["edge_index"].shape[1] for s in snapshots)
    n_ents  = max(s["entity_ids"].max().item() for s in snapshots) + 1
    print(f"  Total edges across snapshots: {n_edges:,}")
    print(f"  Max entity ID: {n_ents:,}")
    print(f"  Memory estimate: {n_ents * 256 * len(snapshots) * 4 / 1e9:.2f} GB "
          f"(d=256, float32)")


if __name__ == "__main__":
    main()
