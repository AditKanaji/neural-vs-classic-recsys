"""Download MovieLens-20M and build the processed splits.

    python scripts/prepare_data.py                 # full protocol -> data/processed/full
    python scripts/prepare_data.py --pilot         # 15% of users  -> data/processed/pilot
"""
import argparse
import json
import time

from recbench.data import download_ml20m, load_ratings, preprocess, save_dataset

PAPER_COUNTS = {"users": 136_677, "items": 20_108}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="use a subset of users for a quick run")
    ap.add_argument("--pilot-fraction", type=float, default=0.15)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    ratings = load_ratings(download_ml20m(args.raw_dir))
    print(f"Loaded {len(ratings):,} ratings ({time.time() - t0:.0f}s)")

    if args.pilot:
        ds = preprocess(ratings, n_heldout=1500, user_fraction=args.pilot_fraction)
        out = args.out or "data/processed/pilot"
    else:
        ds = preprocess(ratings, n_heldout=10_000)
        out = args.out or "data/processed/full"
    save_dataset(ds, out)
    print(json.dumps(ds.stats, indent=2))

    if not args.pilot:
        for key, expected in PAPER_COUNTS.items():
            status = "matches" if ds.stats[key] == expected else "DOES NOT MATCH"
            print(f"{key}: {ds.stats[key]:,} vs paper {expected:,} -> {status}")
    print(f"Saved to {out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
