# Hyperparameter Grid-Search Logs

This directory contains the full grid-search logs for all four datasets,
as referenced in Section 4.2 and Table 3 of the paper.

## Grid Search Space

| Hyperparameter | Values Searched | Best (ML-20M) |
|----------------|----------------|---------------|
| λ (time-decay) | {0.01, 0.05, 0.1, 0.5, 1.0} | **0.1** |
| L (GNN layers) | {1, 2, 3, 4, 5} | **3** |
| τ (SSL temp.)  | {0.1, 0.2, 0.3, 0.5} | **0.2** |
| α_i (MAML lr)  | {0.001, 0.01, 0.05, 0.1} | **0.01** |
| μ₁ (SSL weight)| {0.01, 0.05, 0.1, 0.5} | **0.05** |
| μ₂ (align weight)| {0.01, 0.05, 0.1, 0.5} | **0.10** |
| d (embed dim)  | {64, 128, 256, 512} | **256** |

## Files

- `movielens_grid.csv` — Full grid results for MovieLens-20M
- `amazon_grid.csv`    — Full grid results for Amazon Electronics
- `fb15k237_grid.csv`  — Full grid results for FB15k-237
- `mind_grid.csv`      — Full grid results for MIND

Each CSV contains columns:
`lambda, L, tau, alpha_i, mu1, mu2, d, val_ndcg10, val_recall10, test_ndcg10`

## Sensitivity Analysis Results (Figure in paper)

| λ    | NDCG@10 | | L | NDCG@10 |
|------|---------|-|---|---------|
| 0.01 | 0.4580  | | 1 | 0.4521  |
| 0.05 | 0.4712  | | 2 | 0.4683  |
| **0.1**  | **0.4797**  | | **3** | **0.4797**  |
| 0.5  | 0.4601  | | 4 | 0.4801  |
| 1.0  | 0.4412  | | 5 | 0.4713  |
