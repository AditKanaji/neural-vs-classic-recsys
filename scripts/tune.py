"""Random-search tuning on validation users.

Single machine:
    python scripts/tune.py --model als --space configs/search/als.yaml --trials 30 --final-test

Split across machines (trials are independent): give each machine a worker name and seed,
then merge with scripts/final_test.py once all logs are in results/tuning/:
    python scripts/tune.py --model multvae --space configs/search/multvae.yaml --trials 10 --worker laptop --seed 0
    python scripts/tune.py --model multvae --space configs/search/multvae.yaml --trials 10 --worker kaggle0 --seed 1

Re-running the same command resumes from that worker's log instead of starting over.
"""
import argparse
from pathlib import Path

import yaml

from recbench.data import load_dataset
from recbench.final import final_test
from recbench.tuning import best_trial, log_path, random_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--space", required=True)
    ap.add_argument("--trials", type=int, default=30, help="number of trials for this worker")
    ap.add_argument("--data", default="data/processed/full")
    ap.add_argument("--seed", type=int, default=0, help="use a different seed on each worker")
    ap.add_argument("--worker", default=None, help="name for this machine when splitting trials")
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new trials after this long")
    ap.add_argument("--final-test", action="store_true",
                    help="after tuning, retrain the best config (across all workers), test it, and save it")
    args = ap.parse_args()

    space = yaml.safe_load(Path(args.space).read_text())
    data = load_dataset(args.data)
    tag = Path(args.data).name
    log = log_path(args.model, tag, args.worker)

    trials = random_search(args.model, space, data, args.trials, log, seed=args.seed,
                           worker=args.worker, max_hours=args.max_hours)
    if trials:
        best = best_trial(trials)
        print(f"\nThis worker: best of {len(trials)} trials ndcg@100={best['val']['ndcg@100']:.4f} "
              f"with {best['config']}")
        print(f"This worker's tuning time: {trials[-1]['cumulative_time_s'] / 3600:.2f} h  (log: {log})")

    if args.final_test:
        final_test(args.model, data, tag)


if __name__ == "__main__":
    main()
