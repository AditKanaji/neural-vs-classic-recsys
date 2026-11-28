"""Random-search tuning with logged trial counts and wall-clock time.

Every trial is appended to a JSONL log as soon as it finishes, so a run can be
interrupted (e.g. a Colab disconnect) and resumed without losing work. Logging both the
trial index and the cumulative time lets us compare models under an equal number of
trials *and* under an equal compute budget.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .evaluate import evaluate
from .models import build_model, fit_model


def sample_config(space: dict, rng: np.random.RandomState) -> dict:
    """Search space format (YAML):
        k:      {choice: [50, 100, 200]}
        alpha:  {loguniform: [1, 100]}
        lam:    {loguniform: [0.01, 100]}
        n_iters: 10                      # fixed value
    """
    cfg = {}
    for name, spec in space.items():
        if isinstance(spec, dict) and "choice" in spec:
            opts = spec["choice"]
            cfg[name] = opts[rng.randint(len(opts))]
        elif isinstance(spec, dict) and "loguniform" in spec:
            lo, hi = spec["loguniform"]
            cfg[name] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        elif isinstance(spec, dict) and "uniform" in spec:
            lo, hi = spec["uniform"]
            cfg[name] = float(rng.uniform(lo, hi))
        else:
            cfg[name] = spec
    return cfg


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def random_search(model_name: str, space: dict, data, n_trials: int, log_path: str | Path,
                  seed: int = 0) -> list[dict]:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    trials = read_log(log_path)
    rng = np.random.RandomState(seed)
    # replay the RNG for finished trials so a resumed run samples the same sequence
    for _ in trials:
        sample_config(space, rng)
    cumulative = trials[-1]["cumulative_time_s"] if trials else 0.0

    for t in range(len(trials), n_trials):
        cfg = sample_config(space, rng)
        t0 = time.time()
        model = fit_model(build_model(model_name, **cfg), data)
        train_time = time.time() - t0
        t0 = time.time()
        metrics = evaluate(model, data.X_val_in, data.X_val_out)
        eval_time = time.time() - t0
        cumulative += train_time + eval_time
        rec = {"trial": t, "model": model_name, "config": cfg, "val": metrics,
               "train_time_s": round(train_time, 2), "eval_time_s": round(eval_time, 2),
               "cumulative_time_s": round(cumulative, 2)}
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        trials.append(rec)
        best = max(r["val"]["ndcg@100"] for r in trials)
        print(f"[{model_name}] trial {t + 1}/{n_trials}  ndcg@100={metrics['ndcg@100']:.4f}  "
              f"best={best:.4f}  ({train_time + eval_time:.0f}s)  {cfg}")
    return trials


def best_trial(trials: list[dict], metric: str = "ndcg@100") -> dict:
    return max(trials, key=lambda r: r["val"][metric])
