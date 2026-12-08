# Do Neural Recommenders Beat Tuned Classic Methods?

A controlled comparison of **matrix factorization (ALS)** and a **variational autoencoder recommender (Mult-VAE)** on MovieLens-20M. The question: when both models get the same tuning effort, how much of the neural model's reported advantage survives, and which parts of its design produce it?

> Status: complete. Data pipeline, popularity, ALS with fold-in, Mult-VAE with ablations, tuning (30 trials per model), and error analysis are implemented, tested, and run on the full dataset.

## Results

All numbers are on the 10,000 held-out **test users** of MovieLens-20M. Published values are from the original Mult-VAE paper (Liang et al., WWW 2018), under the same protocol.

| Model (test users) | Recall@20 | Recall@50 | NDCG@100 | Published NDCG@100 |
|---|---|---|---|---|
| Mult-VAE, paper settings | 0.3945 | 0.5358 | 0.4257 | 0.426 |
| Mult-VAE, tuned (30 trials) | 0.3963 | 0.5345 | 0.4256 | 0.426 |
| ALS, tuned (30 trials) | 0.3582 | 0.4944 | 0.3898 | 0.386 |
| Ablation: No annealing (β = 1) | 0.3592 | 0.5000 | 0.3901 | - |
| Ablation: Gaussian likelihood | 0.3746 | 0.4992 | 0.4056 | - |
| Ablation: Mult-DAE (linear bottleneck) | 0.3701 | 0.5035 | 0.3996 | 0.419 |
| Ablation: Mult-DAE (tanh bottleneck) | 0.3679 | 0.5033 | 0.3979 | 0.419 |

### Key findings

- **Reproduction:** preprocessing matches the paper's dataset counts exactly (136,677 users, 20,108 movies, about 10.0M interactions), and Mult-VAE reproduces the published test scores within about 0.001, inside the paper's reported standard error of about 0.002.
- **The neural advantage survives equal tuning.** With 30 random-search trials each, Mult-VAE leads ALS by 0.036 NDCG@100 (the paper reports 0.040). A single random Mult-VAE trial beats the best of 30 ALS trials, and a sensitivity check beyond the ALS search range gained only about 0.002 more. Tuning did not improve Mult-VAE over the paper's own settings.
- **The advantage comes from β < 1.** A standard VAE (β = 1) scores the same as tuned ALS. Swapping the multinomial likelihood for a Gaussian one loses about half of the gap.
- **It holds for every kind of user.** Mult-VAE beats ALS in all five user-activity groups (paired t-tests, p < 10⁻²⁴), with the largest relative gain for users with few likes (+12%) and the smallest for the most active (+5%).
- **Most sensitive settings:** the learning rate for Mult-VAE (above about 0.0025 training becomes unstable) and the confidence weight α for ALS (α above about 30 clearly hurts).
- **Not reproduced:** Mult-DAE falls about 0.02 short of the published value. A bottleneck-activation hypothesis was tested and ruled out; weight-decay implementation and architecture differences remain possible causes.

![Tuning budget](docs/figures/tuning_budget_full.png)
![Ablations](docs/figures/ablations.png)
![NDCG by user activity](docs/figures/error_by_activity.png)
![Hyperparameters](docs/figures/hyperparams.png)

## Approach

- **Data:** MovieLens-20M. Ratings of 4 or higher become "likes"; users with fewer than 5 likes are dropped. 10,000 validation and 10,000 test users are held out entirely. For each held-out user, the model sees 80% of their likes and must predict the other 20%. This follows the Mult-VAE reference protocol, so results are directly comparable to published numbers.
- **Models:** popularity baseline; weighted matrix factorization trained with alternating least squares (ALS); and Mult-VAE in PyTorch, with switches for each ablation (Gaussian likelihood, no KL annealing, no variational part).
- **New users (fold-in):** held-out users are never trained on. For ALS, item vectors stay fixed and each new user's vector is solved with one closed-form ridge regression from their visible likes. Mult-VAE's encoder handles new users directly.
- **Fair tuning:** each model gets random search with the same number of trials (30), selected on validation users only. Each trial logs its wall-clock time, so results can be compared under equal trials *and* equal compute. Tuning-budget curves show the expected best score after n trials, averaged over random orderings of the trials. Test users are used once per model, for its best configuration.
- **Error analysis:** test users split into five equal-size groups by activity, as in the paper's Figure 3, with paired t-tests between models in each group.
- **Metrics:** Recall@20, Recall@50, NDCG@100.

## Hardware and timing

Everything ran on one laptop: ALS on the CPU (single-threaded), Mult-VAE on an RTX 3050 Laptop GPU (4 GB).

| Task | Time |
|---|---|
| Preprocessing the full dataset | 26 s |
| One ALS run (50 / 100 / 200 factors) | about 4 / 9 / 27 min |
| One Mult-VAE run (paper settings, 200 epochs) | about 24 min |
| 30-trial tuning: ALS / Mult-VAE | 5.3 h / 8.1 h |

**Performance note:** ALS solves tens of thousands of small k×k systems per round. NumPy's default multithreading made each solve far slower (97,540 vs. 168 microseconds per solve in a benchmark), so ALS runs with BLAS limited to one thread, which cut a pilot round from 190 s to 7.4 s with identical results.

## Project structure

```
src/recbench/
  data.py           download + preprocessing (reference protocol), save/load splits
  metrics.py        Recall@K, NDCG@K
  evaluate.py       batched evaluation, published reference numbers
  tuning.py         resumable random search, split across workers, expected-best curves
  final.py          merge tuning logs, retrain the best config, test once, save the model
  models/
    popularity.py   popularity baseline
    als.py          weighted matrix factorization with ALS and fold-in
    multvae.py      Mult-VAE (PyTorch) with ablation switches
scripts/
  prepare_data.py   build processed splits (full or pilot)
  train.py          train + evaluate one config (--set overrides, --save)
  tune.py           random-search tuning (--worker/--seed to split across machines)
  final_test.py     final test of the best tuned config
  summarize.py      tuning-budget plots
  error_analysis.py NDCG by user-activity group, paired t-tests
  figures.py        hyperparameter and ablation figures, results table
configs/            model configs, search spaces, ablation configs
tests/              metric hand checks, data splits, ALS correctness, Mult-VAE, tuning
notebooks/          Colab and Kaggle runners
docs/figures/       figures shown in this README
```

## Quickstart

```bash
pip install -e .
# Mult-VAE needs PyTorch; install the GPU build separately, e.g.:
# pip install torch --index-url https://download.pytorch.org/whl/cu126

# 1. Data: quick pilot on 15% of users, then the full protocol
python scripts/prepare_data.py --pilot
python scripts/prepare_data.py          # checks counts against the paper (136,677 users, 20,108 items)

# 2. Single runs
python scripts/train.py --model als --config configs/als.yaml --data data/processed/pilot
python scripts/train.py --model multvae --config configs/multvae.yaml --save results/models/multvae_paper.pt

# 3. Tuning (resumable; re-run the same command after an interruption)
python scripts/tune.py --model als --space configs/search/als.yaml --trials 30 --final-test
python scripts/tune.py --model multvae --space configs/search/multvae.yaml --trials 30 --worker laptop --seed 0
python scripts/final_test.py --model multvae

# 4. Ablations (test scores; fixed settings)
python scripts/train.py --model multvae --config configs/ablations/multvae_no_anneal.yaml --split test
python scripts/train.py --model multvae --config configs/ablations/multvae_gaussian.yaml --split test
python scripts/train.py --model multvae --config configs/ablations/multdae.yaml --split test --save results/models/ablation_multdae_tanh.pt

# 5. Analysis and figures
python scripts/summarize.py --data-tag full
python scripts/error_analysis.py
python scripts/figures.py

# Tests (21)
pytest
```

## Data license

MovieLens-20M is provided by GroupLens for non-commercial research use and is not redistributed in this repository; `prepare_data.py` downloads it from the official source.
