"""Tuning-budget plots, merged across workers.

Left:  expected best validation NDCG@100 after n trials.
Right: expected best validation NDCG@100 within a compute budget (hours).
Both average over random orderings of the trials, so they don't depend on the order the
trials happened to run in or on which machine ran them.

    python scripts/summarize.py --data-tag full
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recbench.tuning import expected_best_by_time, expected_best_by_trials, read_logs, TUNING_DIR

DISPLAY = {"als": "ALS", "multvae": "Mult-VAE", "popularity": "Popularity"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-tag", default="full")
    ap.add_argument("--metric", default="ndcg@100")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    models = sorted({p.name.split(f"_{args.data_tag}")[0] for p in TUNING_DIR.glob(f"*_{args.data_tag}*.jsonl")})
    if not models:
        raise SystemExit(f"No tuning logs for '{args.data_tag}' in {TUNING_DIR}/")

    data = {m: read_logs(m, args.data_tag) for m in models}
    max_hours = max(sum(r["train_time_s"] + r["eval_time_s"] for r in t) for t in data.values()) / 3600
    grid = np.linspace(0, max_hours, 400)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    print(f"{'model':<12}{'trials':>7}{'best ' + args.metric:>16}{'hours':>8}  devices")
    for m, trials in data.items():
        vals = np.array([r["val"][args.metric] for r in trials])
        times = np.array([r["train_time_s"] + r["eval_time_s"] for r in trials])
        label = DISPLAY.get(m, m)
        devices_used = {r.get("device", "") for r in trials}
        if len(devices_used) == 1:
            dev = next(iter(devices_used))
            label += " (GPU)" if dev.startswith(("NVIDIA", "Tesla")) else " (CPU)" if dev.startswith("CPU") else ""
        ax1.plot(np.arange(1, len(vals) + 1), expected_best_by_trials(vals), marker="o", ms=3, label=label)
        own_grid = grid[grid <= times.sum() / 3600]
        ax2.plot(own_grid, expected_best_by_time(vals, times, own_grid), label=label)
        devices = Counter(r.get("device", "unknown") for r in trials)
        print(f"{m:<12}{len(vals):>7}{vals.max():>16.4f}{times.sum() / 3600:>8.2f}  {dict(devices)}")
        if len(devices) > 1:
            print(f"  note: {m} trials ran on different hardware, so its time axis mixes machines")

    nice = args.metric.replace("ndcg", "NDCG").replace("recall", "Recall")
    ax1.set(xlabel="number of tuning trials", ylabel=f"expected best validation {nice}",
            title="Equal number of trials")
    ax2.set(xlabel="tuning compute time on the laptop (hours)", ylabel=f"expected best validation {nice}",
            title="Equal compute time")
    fig.suptitle("Tuning budget: expected best score, averaged over random trial orderings", fontsize=11)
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
