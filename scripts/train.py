"""Train one model with a fixed config and evaluate it.

    python scripts/train.py --model als --config configs/als.yaml --data data/processed/pilot
    python scripts/train.py --model multvae --config configs/multvae.yaml --set n_epochs=3   # timing pilot
    python scripts/train.py --model als --config configs/als.yaml --split test --save results/models/als_default.npz
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from recbench.data import load_dataset
from recbench.evaluate import PUBLISHED_ML20M, evaluate
from recbench.models import build_model, fit_model


def parse_overrides(pairs):
    """--set key=value pairs; values are parsed as YAML, so numbers and true/false work."""
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None, help="YAML file of model parameters")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--data", default="data/processed/full")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--save", default=None, help="path to save the trained model")
    ap.add_argument("--log", default="results/runs.jsonl")
    args = ap.parse_args()

    params = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    params = {**(params or {}), **parse_overrides(args.set)}
    data = load_dataset(args.data)

    t0 = time.time()
    model = fit_model(build_model(args.model, **params), data)
    train_time = time.time() - t0

    X_in, X_out = (data.X_val_in, data.X_val_out) if args.split == "val" else (data.X_test_in, data.X_test_out)
    t0 = time.time()
    metrics = evaluate(model, X_in, X_out)
    eval_time = time.time() - t0

    print(f"{args.model} on {args.split} ({args.data}): {json.dumps({k: round(v, 4) for k, v in metrics.items()})}")
    print(f"train {train_time:.1f}s | eval {eval_time:.1f}s")
    if args.model in PUBLISHED_ML20M:
        print(f"published (full ML-20M test): {PUBLISHED_ML20M[args.model]}")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save)
        print(f"Saved model to {args.save}")

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a") as f:
        f.write(json.dumps({"model": args.model, "params": params, "data": args.data, "split": args.split,
                            "metrics": metrics, "train_time_s": train_time, "eval_time_s": eval_time}) + "\n")


if __name__ == "__main__":
    main()