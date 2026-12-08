"""Random-search tuning with logged trial counts and wall-clock time.

Every trial is appended to a JSONL log as soon as it finishes, so a run can be
interrupted (e.g. a Colab disconnect) and resumed without losing work. Logging both the
trial index and the cumulative time lets us compare models under an equal number of
trials *and* under an equal compute budget.

Random-search trials are independent (no trial uses another trial's results), so the
trials for one model can be split across several machines ("workers"). Each worker uses
its own seed, so it samples different settings, and writes its own log:
    results/tuning/<model>_<data>.jsonl            (single worker, no name)
    results/tuning/<model>_<data>_<worker>.jsonl   (named worker)
read_logs() merges all of them.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from .evaluate import evaluate
from .models import build_model, fit_model

TUNING_DIR = Path("results/tuning")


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


def log_path(model_name: str, data_tag: str, worker: str | None = None, root: Path = TUNING_DIR) -> Path:
    suffix = f"_{worker}" if worker else ""
    return Path(root) / f"{model_name}_{data_tag}{suffix}.jsonl"


def read_log(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_logs(model_name: str, data_tag: str, root: Path = TUNING_DIR) -> list[dict]:
    """All trials for a model and dataset, merged across workers."""
    trials = []
    for path in sorted(Path(root).glob(f"{model_name}_{data_tag}*.jsonl")):
        rest = path.stem[len(f"{model_name}_{data_tag}"):]
        if rest and not rest.startswith("_"):
            continue  # e.g. "als_full" must not pick up "als_fullsomething"
        for rec in read_log(path):
            rec.setdefault("worker", rest[1:] or "default")
            trials.append(rec)
    return trials


def _device_name() -> str:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU ({platform.processor() or platform.machine()})"


def random_search(model_name: str, space: dict, data, n_trials: int, log_file: str | Path,
                  seed: int = 0, worker: str | None = None, max_hours: float | None = None) -> list[dict]:
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    trials = read_log(log_file)
    rng = np.random.RandomState(seed)
    # replay the RNG for finished trials so a resumed run samples the same sequence
    for _ in trials:
        sample_config(space, rng)
    cumulative = trials[-1]["cumulative_time_s"] if trials else 0.0
    session_start = time.time()

    for t in range(len(trials), n_trials):
        if max_hours is not None and (time.time() - session_start) / 3600 >= max_hours:
            print(f"[{model_name}] stopping: reached the {max_hours} h limit for this session "
                  f"({len(trials)} trials done). Re-run to continue.")
            break
        cfg = sample_config(space, rng)
        t0 = time.time()
        model = fit_model(build_model(model_name, **cfg), data)
        train_time = time.time() - t0
        t0 = time.time()
        metrics = evaluate(model, data.X_val_in, data.X_val_out)
        eval_time = time.time() - t0
        cumulative += train_time + eval_time
        rec = {"trial": t, "model": model_name, "worker": worker or "default", "seed": seed,
               "device": _device_name(), "config": cfg, "val": metrics,
               "train_time_s": round(train_time, 2), "eval_time_s": round(eval_time, 2),
               "cumulative_time_s": round(cumulative, 2)}
        if hasattr(model, "best_epoch_"):
            rec["best_epoch"] = int(model.best_epoch_)
        with log_file.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        trials.append(rec)
        best = max(r["val"]["ndcg@100"] for r in trials)
        print(f"[{model_name}{'/' + worker if worker else ''}] trial {t + 1}/{n_trials}  "
              f"ndcg@100={metrics['ndcg@100']:.4f}  best={best:.4f}  ({train_time + eval_time:.0f}s)  {cfg}",
              flush=True)
    return trials


def best_trial(trials: list[dict], metric: str = "ndcg@100") -> dict:
    return max(trials, key=lambda r: r["val"][metric])


def expected_best_by_trials(values: np.ndarray, n_perm: int = 2000, seed: int = 0) -> np.ndarray:
    """Expected best score after 1..n trials, averaged over random orderings of the trials.
    Independent of the order the trials happened to run in (or which machine ran them)."""
    rng = np.random.RandomState(seed)
    values = np.asarray(values, dtype=float)
    curves = np.empty((n_perm, len(values)))
    for p in range(n_perm):
        curves[p] = np.maximum.accumulate(values[rng.permutation(len(values))])
    return curves.mean(0)


def expected_best_by_time(values: np.ndarray, times_s: np.ndarray, grid_h: np.ndarray,
                          n_perm: int = 2000, seed: int = 0) -> np.ndarray:
    """Expected best score within a compute budget (hours), over random orderings of the trials.
    Returns NaN for budgets too small to finish even the first trial in some orderings."""
    rng = np.random.RandomState(seed)
    values, times_h = np.asarray(values, float), np.asarray(times_s, float) / 3600
    out = np.zeros((n_perm, len(grid_h)))
    for p in range(n_perm):
        order = rng.permutation(len(values))
        done_at = np.cumsum(times_h[order])
        best = np.maximum.accumulate(values[order])
        idx = np.searchsorted(done_at, grid_h, side="right") - 1
        out[p] = np.where(idx >= 0, best[np.clip(idx, 0, None)], np.nan)
    # Only report budgets where every ordering has finished at least one trial; averaging
    # over just the orderings that happened to start with a fast trial biases the curve.
    return np.where(np.isnan(out).any(0), np.nan, out.mean(0))
