# Pre-trained Model Checkpoints

Pre-trained TempLLM-KGRec models for all four benchmark datasets.

## Download

Checkpoints will be made available upon paper acceptance.
In the meantime, train your own using:

```bash
python train.py --dataset movielens --config configs/movielens.yaml
```

## Expected Results (paper Table 4)

| Dataset | NDCG@10 | Recall@10 | Cold NDCG@10 |
|---------|---------|-----------|--------------|
| MovieLens-20M | 0.4797 | 0.5991 | 0.3112 |
| Amazon Electronics | 0.3347 | 0.4288 | 0.2289 |
| FB15k-237 | 0.3842 | 0.4790 | 0.2611 |
| MIND | 0.3677 | 0.4589 | 0.2701 |

Results are averaged over 5 independent runs (seeds: 42, 123, 456, 789, 1024).
All differences vs. KGLLMRec are statistically significant (Wilcoxon, p < 0.05).

## Checkpoint Format

Each `.pt` file contains:
```python
{
    "epoch":           int,
    "model_state":     dict,   # model.state_dict()
    "optimizer_state": dict,   # optimizer.state_dict()
    "best_ndcg":       float,
    "config":          dict,   # full hyperparameter config
}
```

Load with:
```python
import torch
from models.templlm_kgrec import TempLLMKGRec

ckpt = torch.load("checkpoints/movielens_best.pt")
model = TempLLMKGRec(ckpt["config"])
model.load_state_dict(ckpt["model_state"])
```
