"""Summarize tuning logs: best-so-far validation NDCG@100 vs. number of trials and vs. wall-clock time.

    python scripts/summarize.py --data-tag pilot
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recbench.tuning import read_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-tag", default="full")
    ap.add_argument("--metric", default="ndcg@100")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    logs = sorted(Path("results/tuning").glob(f"*_{args.data_tag}.jsonl"))
    if not logs:
        raise SystemExit(f"No tuning logs for '{args.data_tag}' in results/tuning/")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    print(f"{'model':<12}{'trials':>8}{'best ' + args.metric:>16}{'hours':>8}")
    for log in logs:
        trials = read_log(log)
        name = trials[0]["model"]
        vals = np.array([r["val"][args.metric] for r in trials])
        best_so_far = np.maximum.accumulate(vals)
        hours = np.array([r["cumulative_time_s"] for r in trials]) / 3600
        ax1.plot(np.arange(1, len(vals) + 1), best_so_far, marker="o", ms=3, label=name)
        ax2.plot(hours, best_so_far, marker="o", ms=3, label=name)
        print(f"{name:<12}{len(trials):>8}{best_so_far[-1]:>16.4f}{hours[-1]:>8.2f}")

    ax1.set(xlabel="number of tuning trials", ylabel=f"best validation {args.metric}", title="Equal trials")
    ax2.set(xlabel="cumulative compute (hours)", ylabel=f"best validation {args.metric}", title="Equal wall-clock")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"tuning_budget_{args.data_tag}.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
