import json

import numpy as np

from recbench.tuning import expected_best_by_time, expected_best_by_trials, read_logs, sample_config


def _write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_read_logs_merges_workers(tmp_path):
    rec = lambda t, v: {"trial": t, "val": {"ndcg@100": v}, "train_time_s": 1, "eval_time_s": 0}
    _write(tmp_path / "multvae_full_laptop.jsonl", [rec(0, 0.40), rec(1, 0.41)])
    _write(tmp_path / "multvae_full_kaggle0.jsonl", [rec(0, 0.42)])
    _write(tmp_path / "multvae_pilot.jsonl", [rec(0, 0.99)])     # other dataset: ignored
    _write(tmp_path / "als_full.jsonl", [rec(0, 0.99)])          # other model: ignored
    trials = read_logs("multvae", "full", root=tmp_path)
    assert len(trials) == 3
    assert sorted({t["worker"] for t in trials}) == ["kaggle0", "laptop"]


def test_different_seeds_sample_different_configs():
    space = {"lr": {"loguniform": [1e-4, 1e-2]}, "k": {"choice": [1, 2, 3]}}
    a = [sample_config(space, np.random.RandomState(0)) for _ in range(1)]
    b = [sample_config(space, np.random.RandomState(1)) for _ in range(1)]
    assert a != b


def test_expected_best_curves():
    vals = np.array([0.1, 0.5, 0.3, 0.2])
    curve = expected_best_by_trials(vals)
    assert np.all(np.diff(curve) >= -1e-12)               # never decreases
    assert np.isclose(curve[0], vals.mean(), atol=0.02)   # one trial: average score
    assert np.isclose(curve[-1], vals.max())              # all trials: the best score
    by_time = expected_best_by_time(vals, np.full(4, 3600.0), np.array([1.0, 4.0]))
    assert np.isclose(by_time[0], vals.mean(), atol=0.02) and np.isclose(by_time[1], vals.max())
