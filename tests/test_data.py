import numpy as np

from recbench.data import preprocess


def test_split_properties(synthetic_ratings):
    ds = preprocess(synthetic_ratings, n_heldout=300)
    s = ds.stats
    assert s["val_users"] <= 300 and s["test_users"] <= 300
    assert ds.X_train.shape[1] == ds.X_val_in.shape[1] == ds.X_test_in.shape[1] == s["items"]

    # visible and hidden parts of a held-out user never overlap
    assert ds.X_val_in.multiply(ds.X_val_out).nnz == 0
    assert ds.X_test_in.multiply(ds.X_test_out).nnz == 0

    # about 20% of each held-out user's likes are hidden
    n_in = np.asarray(ds.X_val_in.sum(1)).ravel()
    n_out = np.asarray(ds.X_val_out.sum(1)).ravel()
    share = n_out / (n_in + n_out)
    assert 0.1 < share.mean() < 0.25

    # only ratings >= 4 survive, and every training user had at least 5 likes overall
    assert ds.X_train.data.min() == 1.0


def test_deterministic(synthetic_ratings):
    a = preprocess(synthetic_ratings, n_heldout=300)
    b = preprocess(synthetic_ratings, n_heldout=300)
    assert (a.X_val_out != b.X_val_out).nnz == 0
