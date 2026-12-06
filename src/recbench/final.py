"""Final evaluation: pick the best tuned configuration (merged across workers), retrain it,
score it once on the test users, and save the model."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .evaluate import evaluate
from .models import build_model, fit_model
from .tuning import best_trial, read_logs


def final_test(model_name: str, data, data_tag: str, out_dir: str | Path = "results") -> dict:
    trials = read_logs(model_name, data_tag)
    if not trials:
        raise SystemExit(f"No tuning logs for {model_name}_{data_tag} in results/tuning/")
    best = best_trial(trials)
    print(f"Best of {len(trials)} trials (workers: {sorted({t['worker'] for t in trials})}): "
          f"val ndcg@100={best['val']['ndcg@100']:.4f} with {best['config']}")

    t0 = time.time()
    model = fit_model(build_model(model_name, **best["config"]), data)
    test = evaluate(model, data.X_test_in, data.X_test_out)
    out = {"model": model_name, "data": data_tag, "config": best["config"], "val": best["val"], "test": test,
           "n_trials": len(trials), "best_from_worker": best.get("worker"), "time_s": time.time() - t0}
    out_dir = Path(out_dir)
    (out_dir / "final").mkdir(parents=True, exist_ok=True)
    (out_dir / "final" / f"{model_name}_{data_tag}.json").write_text(json.dumps(out, indent=2))
    print(f"TEST: {json.dumps({k: round(v, 4) for k, v in test.items()})}")

    if hasattr(model, "save"):
        (out_dir / "models").mkdir(parents=True, exist_ok=True)
        path = out_dir / "models" / f"{model_name}_{data_tag}{getattr(model, 'file_ext', '')}"
        model.save(path)
        print(f"Saved trained model to {path}")
    return out
