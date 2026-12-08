"""Error analysis: which test users does each model serve better?

Splits test users into five equal-size groups by activity (number of likes the model
sees, i.e. the 80% fold-in part), as in the Mult-VAE paper's Figure 3, then compares
per-user NDCG@100 across models within each group, with paired t-tests.

    python scripts/error_analysis.py

Uses whichever of these saved models exist:
    results/models/als_full.npz               tuned ALS
    results/models/multvae_full.pt            tuned Mult-VAE
    results/models/multvae_paper.pt           Mult-VAE with the paper's settings
    results/models/ablation_multdae_tanh.pt   Mult-DAE (tanh bottleneck)
Popularity is refit on the spot (it takes a second).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from recbench.data import load_dataset
from recbench.metrics import ndcg_at_k
from recbench.models import load_model
from recbench.models.popularity import Popularity

CANDIDATES = [  # (label, model name, path)
    ("ALS (tuned)", "als", "results/models/als_full.npz"),
    ("Mult-VAE (tuned)", "multvae", "results/models/multvae_full.pt"),
    ("Mult-VAE (paper settings)", "multvae", "results/models/multvae_paper.pt"),
    ("Mult-DAE", "multvae", "results/models/ablation_multdae_tanh.pt"),
]
PAIRS = [("Mult-VAE (tuned)", "ALS (tuned)"), ("Mult-VAE (paper settings)", "Mult-DAE")]
# left out of the plot only (nearly identical to the tuned Mult-VAE); still in the table and tests
PLOT_EXCLUDE = {"Mult-VAE (paper settings)"}


def per_user_ndcg(model, X_in, X_out, k=100, batch=2000):
    out = []
    for s in range(0, X_in.shape[0], batch):
        xin, xout = X_in[s:s + batch], X_out[s:s + batch]
        scores = np.asarray(model.score(xin), dtype=np.float64)
        scores[xin.nonzero()] = -np.inf
        out.append(ndcg_at_k(scores, xout, k))
    return np.concatenate(out)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/full")
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data = load_dataset(args.data)
    X_in, X_out = data.X_test_in, data.X_test_out

    models = {"Popularity": Popularity().fit(data.X_train)}
    for label, name, path in CANDIDATES:
        if Path(path).exists():
            models[label] = load_model(name, path)
        else:
            print(f"(skipping {label}: {path} not found)")

    ndcg = {}
    for label, model in models.items():
        ndcg[label] = per_user_ndcg(model, X_in, X_out)
        print(f"{label:<28} mean test NDCG@100 = {ndcg[label].mean():.4f}")

    # equal-size activity groups by number of visible (fold-in) likes
    activity = np.asarray(X_in.sum(1)).ravel()
    order = np.argsort(activity, kind="stable")
    group_of = np.empty(len(activity), dtype=int)
    for g, idx in enumerate(np.array_split(order, args.groups)):
        group_of[idx] = g

    rows = []
    print(f"\n{'group':<12}{'likes':>12}" + "".join(f"{m[:18]:>20}" for m in ndcg))
    for g in range(args.groups):
        mask = group_of == g
        lo, hi = int(activity[mask].min()), int(activity[mask].max())
        row = {"group": g + 1, "users": int(mask.sum()), "likes_min": lo, "likes_max": hi,
               "mean": {m: float(v[mask].mean()) for m, v in ndcg.items()},
               "stderr": {m: float(v[mask].std(ddof=1) / np.sqrt(mask.sum())) for m, v in ndcg.items()},
               "paired_tests": {}}
        for a, b in PAIRS:
            if a in ndcg and b in ndcg:
                t, p = stats.ttest_rel(ndcg[a][mask], ndcg[b][mask])
                row["paired_tests"][f"{a} vs {b}"] = {"diff": float((ndcg[a][mask] - ndcg[b][mask]).mean()),
                                                      "t": float(t), "p": float(p)}
        rows.append(row)
        print(f"{'Q' + str(g + 1) + ' (' + str(g * 20) + '-' + str(g * 20 + 20) + '%)':<12}{f'{lo}-{hi}':>12}"
              + "".join(f"{row['mean'][m]:>20.4f}" for m in ndcg))

    print("\nPaired t-tests (difference in mean NDCG@100, positive = first model better):")
    overall = {}
    for a, b in PAIRS:
        if a in ndcg and b in ndcg:
            t, p = stats.ttest_rel(ndcg[a], ndcg[b])
            overall[f"{a} vs {b}"] = {"diff": float((ndcg[a] - ndcg[b]).mean()), "t": float(t), "p": float(p)}
            print(f"  {a} vs {b}:")
            for row in rows:
                r = row["paired_tests"][f"{a} vs {b}"]
                print(f"    Q{row['group']}: {r['diff']:+.4f}  p={r['p']:.2g} {stars(r['p'])}")
            print(f"    all users: {overall[f'{a} vs {b}']['diff']:+.4f}  p={p:.2g} {stars(p)}")

    out = Path(args.out)
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    (out / "analysis" / "activity_groups.json").write_text(json.dumps({"groups": rows, "overall": overall}, indent=2))

    plotted = [m for m in ndcg if m not in PLOT_EXCLUDE]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(args.groups)
    width = 0.8 / len(plotted)
    for i, m in enumerate(plotted):
        means = [r["mean"][m] for r in rows]
        errs = [r["stderr"][m] for r in rows]
        ax.bar(x + (i - (len(plotted) - 1) / 2) * width, means, width, yerr=errs, capsize=2, label=m)
    ax.set_xticks(x, [f"Q{r['group']}\n{r['likes_min']}\u2013{r['likes_max']} likes" for r in rows])
    ax.set(xlabel="test users in five equal-size groups by activity (likes the model sees)",
           ylabel="mean test NDCG@100", title="NDCG@100 by user activity (error bars: \u00b11 standard error)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    path = out / "figures" / "error_by_activity.png"
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path} and {out / 'analysis' / 'activity_groups.json'}")


if __name__ == "__main__":
    main()
