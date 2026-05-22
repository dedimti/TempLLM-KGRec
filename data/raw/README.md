# Raw Dataset Download Instructions

Place downloaded files in the corresponding subdirectories below.

## MovieLens-20M
Download: https://grouplens.org/datasets/movielens/20m/

```
data/raw/movielens/
├── ratings.csv      ← required
└── movies.csv       ← required (for item text descriptions)
```

## Amazon Electronics
Download: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/

```
data/raw/amazon_electronics/
├── reviews.json     ← required (Electronics 5-core)
└── meta.json        ← required (product metadata for LLM embeddings)
```

## FB15k-237
Download: https://www.microsoft.com/en-us/download/details.aspx?id=52312

```
data/raw/fb15k237/
├── train.txt        ← required
├── valid.txt        ← required
├── test.txt         ← required
└── entity2text.txt  ← optional (Wikidata descriptions)
```

## MIND (Microsoft News Dataset)
Download: https://msnews.github.io/

```
data/raw/mind/
├── behaviors.tsv    ← required (user click logs)
└── news.tsv         ← required (news titles + abstracts for LLM)
```

## After Downloading

Run preprocessing:
```bash
python scripts/preprocess.py --dataset movielens
python scripts/preprocess.py --dataset amazon_electronics
python scripts/preprocess.py --dataset fb15k237
python scripts/preprocess.py --dataset mind
```

Then build KG snapshots:
```bash
python scripts/build_snapshots.py --dataset movielens
python scripts/build_snapshots.py --dataset amazon_electronics
python scripts/build_snapshots.py --dataset fb15k237
python scripts/build_snapshots.py --dataset mind
```

Then pre-compute LLM embeddings (one-time, ~3h on A100):
```bash
python scripts/precompute_llm.py --dataset movielens
python scripts/precompute_llm.py --dataset amazon_electronics
python scripts/precompute_llm.py --dataset fb15k237
python scripts/precompute_llm.py --dataset mind
```
