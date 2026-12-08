"""Report figures from saved logs (no training):
  1. results/figures/hyperparams.png  validation NDCG@100 vs. each tuned setting
  2. results/figures/ablations.png    test NDCG@100 of the ablations vs. the full model
and results/summary.md, a table of all test results next to the published numbers.

    python scripts/figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from recbench.evaluate import PUBLISHED_ML20M
from recbench.tuning import read_logs

FIG = Path("results/figures")


def scatter(ax, trials, x_key, color_key, title, logx=False):
    xs = np.array([t["config"][x_key] for t in trials], dtype=float)
    ys = np.array([t["val"]["ndcg@100"] for t in trials])
    cs = np.array([t["config"][color_key] for t in trials])
    for c in sorted(set(cs)):
        m = cs == c
        ax.scatter(xs[m], ys[m], s=22, label=f"{color_key}={c}")
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())  # avoid crowded minor tick labels
    ax.set(xlabel=x_key, ylabel="validation NDCG@100", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def hyperparam_figure():
    als, vae = read_logs("als", "full"), read_logs("multvae", "full")
    if not als or not vae:
        print("(skipping hyperparams.png: need tuning logs for both models)")
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    scatter(axes[0, 0], als, "alpha", "k", "ALS: confidence weight alpha", logx=True)
    scatter(axes[0, 1], als, "lam", "k", "ALS: regularization lambda", logx=True)
    scatter(axes[1, 0], vae, "dropout", "hidden_dim", "Mult-VAE: input dropout")
    scatter(axes[1, 1], vae, "lr", "hidden_dim", "Mult-VAE: learning rate", logx=True)
    fig.tight_layout()
    fig.savefig(FIG / "hyperparams.png", dpi=150)
    print(f"Saved {FIG / 'hyperparams.png'}")


def ablation_runs():
    """Test-set Mult-VAE runs from results/runs.jsonl, labeled by what they change."""
    path = Path("results/runs.jsonl")
    if not path.exists():
        return []
    runs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    runs = [r for r in runs if r["model"] == "multvae" and r["split"] == "test"]
    dae = [r for r in runs if r["params"].get("variational") is False]
    out = []
    for r in runs:
        p = r["params"]
        if p.get("anneal") is False:
            out.append(("No annealing (beta = 1)", r["metrics"]))
        elif p.get("likelihood") == "gaussian":
            out.append(("Gaussian likelihood", r["metrics"]))
        elif p.get("variational") is False:
            label = "Mult-DAE (tanh bottleneck)" if r is dae[-1] and len(dae) > 1 else \
                    "Mult-DAE (linear bottleneck)" if len(dae) > 1 else "Mult-DAE"
            out.append((label, r["metrics"]))
    return out


def load_final(name):
    p = Path(f"results/final/{name}_full.json")
    return json.loads(p.read_text())["test"] if p.exists() else None


def paper_setting_test():
    """Test scores of the paper-setting Mult-VAE (evaluated on the spot; about 15 s)."""
    p = Path("results/models/multvae_paper.pt")
    if not p.exists():
        return None
    from recbench.data import load_dataset
    from recbench.evaluate import evaluate
    from recbench.models import load_model
    d = load_dataset("data/processed/full")
    return evaluate(load_model("multvae", p), d.X_test_in, d.X_test_out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    hyperparam_figure()

    als, vae_tuned, vae_paper = load_final("als"), load_final("multvae"), paper_setting_test()
    ablations = ablation_runs()

    rows = []  # (label, metrics, published metrics or None)
    if vae_paper: rows.append(("Mult-VAE, paper settings", vae_paper, PUBLISHED_ML20M["multvae"]))
    if vae_tuned: rows.append(("Mult-VAE, tuned (30 trials)", vae_tuned, PUBLISHED_ML20M["multvae"]))
    if als: rows.append(("ALS, tuned (30 trials)", als, PUBLISHED_ML20M["als"]))
    for label, m in ablations:
        pub = PUBLISHED_ML20M["multdae"] if label.startswith("Mult-DAE") else None
        rows.append((f"Ablation: {label}", m, pub))

    lines = ["| Model (test users) | Recall@20 | Recall@50 | NDCG@100 | Published NDCG@100 |",
             "|---|---|---|---|---|"]
    for label, m, pub in rows:
        lines.append(f"| {label} | {m['recall@20']:.4f} | {m['recall@50']:.4f} | {m['ndcg@100']:.4f} | "
                     f"{pub['ndcg@100']:.3f} |" if pub else
                     f"| {label} | {m['recall@20']:.4f} | {m['recall@50']:.4f} | {m['ndcg@100']:.4f} | - |")
    Path("results/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Saved results/summary.md")

    base = vae_paper or vae_tuned
    if base and ablations:
        labels = ["Full model (paper settings)"] + [l for l, _ in ablations]
        vals = [base["ndcg@100"]] + [m["ndcg@100"] for _, m in ablations]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(labels[::-1], vals[::-1], color=["#888"] * len(ablations) + ["#d95f02"])
        for b, v in zip(bars, vals[::-1]):
            ax.text(v + 0.0005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
        if als:
            ax.axvline(als["ndcg@100"], ls="--", color="#1f77b4", label=f"Tuned ALS ({als['ndcg@100']:.4f})")
            ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(min(vals + ([als["ndcg@100"]] if als else [])) - 0.01, max(vals) + 0.008)
        ax.set(xlabel="test NDCG@100", title="Mult-VAE ablations (one change each)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "ablations.png", dpi=150)
        print(f"Saved {FIG / 'ablations.png'}")


if __name__ == "__main__":
    main()
