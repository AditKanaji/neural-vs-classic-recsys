"""Download and preprocess MovieLens-20M following the Mult-VAE reference protocol.

Protocol:
  * ratings > 3.5 (i.e. 4 and above) become binary "likes"; the rest are dropped
  * keep users with at least 5 likes; no minimum for movies
  * shuffle users with a fixed seed; the last 2 x n_heldout users become
    validation and test users, the rest are training users ("strong generalization")
  * the item set is the movies seen among training users
  * for each held-out user, a random 20% of likes is hidden (the target) and
    the other 80% is shown to the model (the fold-in input)
"""
from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ML20M_URL = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
DEFAULT_SEED = 98765  # same seed as the reference code


# --------------------------------------------------------------------------- download
def download_ml20m(raw_dir: str | Path = "data/raw") -> Path:
    """Download and unzip MovieLens-20M if it is not already present. Returns ratings.csv path."""
    raw_dir = Path(raw_dir)
    ratings = raw_dir / "ml-20m" / "ratings.csv"
    if ratings.exists():
        return ratings
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "ml-20m.zip"
    if not zip_path.exists():
        print(f"Downloading {ML20M_URL} ...")
        urllib.request.urlretrieve(ML20M_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    return ratings


def load_ratings(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["userId", "movieId", "rating"])


# --------------------------------------------------------------------------- preprocessing
def filter_likes(raw: pd.DataFrame, min_user_count: int = 5) -> pd.DataFrame:
    data = raw[raw["rating"] > 3.5]
    counts = data.groupby("userId").size()
    keep = counts.index[counts >= min_user_count]
    return data[data["userId"].isin(keep)]


def split_train_test_proportion(data: pd.DataFrame, test_prop: float = 0.2,
                                seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user, hide a random `test_prop` share of likes. Mirrors the reference procedure."""
    rng = np.random.RandomState(seed)
    tr_list, te_list = [], []
    for _, group in data.groupby("userId"):
        n = len(group)
        if n >= 5:
            idx = np.zeros(n, dtype=bool)
            idx[rng.choice(n, size=int(test_prop * n), replace=False)] = True
            tr_list.append(group[~idx])
            te_list.append(group[idx])
        else:
            tr_list.append(group)
    te = pd.concat(te_list) if te_list else data.iloc[0:0]
    return pd.concat(tr_list), te


@dataclass
class Dataset:
    X_train: sp.csr_matrix   # training users x items
    X_val_in: sp.csr_matrix  # validation users: 80% shown to the model
    X_val_out: sp.csr_matrix # validation users: 20% hidden targets
    X_test_in: sp.csr_matrix
    X_test_out: sp.csr_matrix
    item_ids: np.ndarray     # MovieLens movieId for each item column
    stats: dict

    @property
    def n_items(self) -> int:
        return self.X_train.shape[1]


def _to_matrix(df: pd.DataFrame, user_order: np.ndarray, item2col: dict, n_items: int) -> sp.csr_matrix:
    row_of = {u: i for i, u in enumerate(user_order)}
    rows = df["userId"].map(row_of).values
    cols = df["movieId"].map(item2col).values
    vals = np.ones(len(df), dtype=np.float32)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(user_order), n_items))


def preprocess(raw: pd.DataFrame, n_heldout: int = 10_000, user_fraction: float = 1.0,
               seed: int = DEFAULT_SEED) -> Dataset:
    data = filter_likes(raw)
    users = np.sort(data["userId"].unique())
    users = users[np.random.RandomState(seed).permutation(len(users))]
    if user_fraction < 1.0:  # pilot mode: keep a random subset of users
        users = users[: int(len(users) * user_fraction)]
        data = data[data["userId"].isin(users)]

    n = len(users)
    if n <= 2 * n_heldout:
        raise ValueError(f"Only {n} users; too few for 2 x {n_heldout} held-out users.")
    tr_users = users[: n - 2 * n_heldout]
    val_users = users[n - 2 * n_heldout: n - n_heldout]
    te_users = users[n - n_heldout:]

    train = data[data["userId"].isin(tr_users)]
    item_ids = pd.unique(train["movieId"])
    item2col = {m: i for i, m in enumerate(item_ids)}
    n_items = len(item_ids)

    def heldout(user_set):
        d = data[data["userId"].isin(user_set) & data["movieId"].isin(item2col)]
        return split_train_test_proportion(d, seed=seed)

    val_in, val_out = heldout(val_users)
    te_in, te_out = heldout(te_users)

    # keep held-out users that have both an input and a target after filtering
    val_order = np.intersect1d(val_in["userId"].unique(), val_out["userId"].unique())
    te_order = np.intersect1d(te_in["userId"].unique(), te_out["userId"].unique())
    val_in, val_out = (d[d["userId"].isin(val_order)] for d in (val_in, val_out))
    te_in, te_out = (d[d["userId"].isin(te_order)] for d in (te_in, te_out))
    tr_order = pd.unique(train["userId"])

    n_inter = len(train) + len(val_in) + len(val_out) + len(te_in) + len(te_out)
    stats = {
        "users": int(n),
        "items": int(n_items),
        "interactions": int(n_inter),
        "density_percent": round(100 * n_inter / (n * n_items), 4),
        "train_users": int(len(tr_order)),
        "val_users": int(len(val_order)),
        "test_users": int(len(te_order)),
        "user_fraction": user_fraction,
        "seed": seed,
    }
    return Dataset(
        X_train=_to_matrix(train, tr_order, item2col, n_items),
        X_val_in=_to_matrix(val_in, val_order, item2col, n_items),
        X_val_out=_to_matrix(val_out, val_order, item2col, n_items),
        X_test_in=_to_matrix(te_in, te_order, item2col, n_items),
        X_test_out=_to_matrix(te_out, te_order, item2col, n_items),
        item_ids=np.asarray(item_ids),
        stats=stats,
    )


# --------------------------------------------------------------------------- save / load
_MATRICES = ["X_train", "X_val_in", "X_val_out", "X_test_in", "X_test_out"]


def save_dataset(ds: Dataset, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _MATRICES:
        sp.save_npz(out_dir / f"{name}.npz", getattr(ds, name))
    np.save(out_dir / "item_ids.npy", ds.item_ids)
    (out_dir / "stats.json").write_text(json.dumps(ds.stats, indent=2))


def load_dataset(data_dir: str | Path) -> Dataset:
    data_dir = Path(data_dir)
    if not (data_dir / "stats.json").exists():
        raise FileNotFoundError(f"No processed data in {data_dir}. Run scripts/prepare_data.py first.")
    mats = {name: sp.load_npz(data_dir / f"{name}.npz").tocsr() for name in _MATRICES}
    return Dataset(**mats, item_ids=np.load(data_dir / "item_ids.npy", allow_pickle=True),
                   stats=json.loads((data_dir / "stats.json").read_text()))
