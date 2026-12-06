"""Merge all tuning logs for a model, retrain the best configuration, evaluate it once
on the test users, and save the model.

    python scripts/final_test.py --model multvae --data data/processed/full
"""
import argparse
from pathlib import Path

from recbench.data import load_dataset
from recbench.final import final_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/processed/full")
    args = ap.parse_args()
    final_test(args.model, load_dataset(args.data), Path(args.data).name)


if __name__ == "__main__":
    main()
