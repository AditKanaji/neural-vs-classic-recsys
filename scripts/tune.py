"""Random-search tuning on validation users, then (optionally) one final test evaluation.

    python scripts/tune.py --model als --space configs/search/als.yaml --trials 30 --data data/processed/pilot
    python scripts/tune.py --model als --space configs/search/als.yaml --trials 30 --final-test

Re-running the same command resumes from the log instead of starting over.
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from recbench.data import load_dataset
from recbench.evaluate import evaluate
from recbench.models import build_model
from recbench.tuning import best_trial, random_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--space", required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--data", default="data/processed/full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-test", action="store_true", help="retrain best config and evaluate on test users")
    args = ap.parse_args()

    space = yaml.safe_load(Path(args.space).read_text())
    data = load_dataset(args.data)
    tag = Path(args.data).name
    log = Path("results/tuning") / f"{args.model}_{tag}.jsonl"

    trials = random_search(args.model, space, data, args.trials, log, seed=args.seed)
    best = best_trial(trials)
    print(f"\nBest of {len(trials)} trials: ndcg@100={best['val']['ndcg@100']:.4f} with {best['config']}")
    print(f"Total tuning time: {trials[-1]['cumulative_time_s'] / 3600:.2f} h")

    if args.final_test:
        t0 = time.time()
        model = build_model(args.model, **best["config"]).fit(data.X_train)
        test = evaluate(model, data.X_test_in, data.X_test_out)
        out = {"model": args.model, "data": tag, "config": best["config"], "val": best["val"], "test": test,
               "n_trials": len(trials), "time_s": time.time() - t0}
        Path("results/final").mkdir(parents=True, exist_ok=True)
        (Path("results/final") / f"{args.model}_{tag}.json").write_text(json.dumps(out, indent=2))
        print(f"TEST: {json.dumps({k: round(v, 4) for k, v in test.items()})}")


if __name__ == "__main__":
    main()
