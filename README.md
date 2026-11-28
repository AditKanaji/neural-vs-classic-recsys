# Do Neural Recommenders Beat Tuned Classic Methods?

A controlled comparison of **matrix factorization (ALS)** and a **variational autoencoder recommender (Mult-VAE)** on MovieLens-20M. The question: when both models get the same tuning effort, how much of the neural model's reported advantage survives, and which parts of its design produce it?

> Status: data pipeline, metrics, popularity baseline, and ALS with fold-in are implemented and tested. Mult-VAE is next.

## Approach

- **Data:** MovieLens-20M. Ratings of 4 or higher become "likes"; users with fewer than 5 likes are dropped. 10,000 validation and 10,000 test users are held out entirely. For each held-out user, the model sees 80% of their likes and must predict the other 20%. This follows the Mult-VAE reference protocol, so results are directly comparable to published numbers.
- **Models:** popularity baseline, weighted matrix factorization trained with alternating least squares (ALS), and Mult-VAE (in progress).
- **New users (fold-in):** held-out users are never trained on. For ALS, item vectors stay fixed and each new user's vector is solved with one closed-form ridge regression from their visible likes.
- **Fair tuning:** every model gets random search with the same number of trials. Each trial logs its wall-clock time, so results can be compared under equal trials *and* equal compute.
- **Metrics:** Recall@20, Recall@50, NDCG@100.

## Results

| Model | Recall@20 | Recall@50 | NDCG@100 | Published NDCG@100 |
|---|---|---|---|---|
| Popularity | – | – | – | 0.191 |
| ALS (tuned) | – | – | – | 0.386 |
| Mult-VAE (tuned) | – | – | – | 0.426 |

*Test-set results will be filled in after full tuning runs.*

## Project structure

```
src/recbench/
  data.py          download + preprocessing (reference protocol), save/load splits
  metrics.py       Recall@K, NDCG@K
  evaluate.py      batched evaluation, published reference numbers
  tuning.py        resumable random search with time logging
  models/
    popularity.py  popularity baseline
    als.py         weighted matrix factorization with ALS and fold-in
scripts/
  prepare_data.py  build processed splits (full or pilot)
  train.py         train + evaluate one config
  tune.py          random-search tuning, optional final test evaluation
  summarize.py     tuning-budget plots (equal trials vs. equal wall-clock)
configs/           model configs and search spaces
tests/             metric hand checks, data split checks, ALS correctness
notebooks/         Colab runner
```

## Quickstart

```bash
pip install -e .

# 1. Data: quick pilot on 15% of users, then the full protocol
python scripts/prepare_data.py --pilot
python scripts/prepare_data.py          # checks counts against the paper (136,677 users, 20,108 items)

# 2. Baselines with fixed configs
python scripts/train.py --model popularity --data data/processed/pilot
python scripts/train.py --model als --config configs/als.yaml --data data/processed/pilot

# 3. Tuning (resumable; re-run the same command after an interruption)
python scripts/tune.py --model als --space configs/search/als.yaml --trials 30 --final-test

# 4. Tuning-budget plots
python scripts/summarize.py --data-tag full

# Tests
pytest
```

On Google Colab, use `notebooks/colab_runner.ipynb`.

## Data license

MovieLens-20M is provided by GroupLens for non-commercial research use and is not redistributed in this repository; `prepare_data.py` downloads it from the official source.
