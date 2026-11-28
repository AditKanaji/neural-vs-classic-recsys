import numpy as np
import scipy.sparse as sp

from recbench.data import preprocess
from recbench.evaluate import evaluate
from recbench.models.als import ALS
from recbench.models.popularity import Popularity
from recbench.models.als import solve_rows


def test_als_user_step_matches_dense_weighted_ridge():
    # The fast solver must equal the textbook formula x = (Y^T C Y + lam I)^-1 Y^T C p
    rng = np.random.RandomState(1)
    n_items, k, alpha, lam = 30, 5, 7.0, 0.5
    Y = rng.randn(n_items, k)
    p = (rng.rand(n_items) < 0.3).astype(float)
    C = np.diag(1 + alpha * p)
    expected = np.linalg.solve(Y.T @ C @ Y + lam * np.eye(k), Y.T @ C @ p)
    got = solve_rows(sp.csr_matrix(p[None, :]), Y, alpha, lam)[0]
    assert np.allclose(got, expected)


def test_fold_in_uses_fixed_item_vectors(synthetic_ratings):
    ds = preprocess(synthetic_ratings, n_heldout=300)
    model = ALS(k=16, n_iters=3).fit(ds.X_train)
    Y_before = model.item_factors_.copy()
    model.score(ds.X_val_in[:10])
    assert np.array_equal(Y_before, model.item_factors_)


def test_als_beats_popularity(synthetic_ratings):
    ds = preprocess(synthetic_ratings, n_heldout=300)
    pop = evaluate(Popularity().fit(ds.X_train), ds.X_val_in, ds.X_val_out)
    als = evaluate(ALS(k=32, alpha=10, lam=1, n_iters=8).fit(ds.X_train), ds.X_val_in, ds.X_val_out)
    assert als["ndcg@100"] > pop["ndcg@100"] + 0.05



def test_als_save_and_load(synthetic_ratings, tmp_path):
    ds = preprocess(synthetic_ratings, n_heldout=300)
    model = ALS(k=16, n_iters=2).fit(ds.X_train)
    path = tmp_path / "als.npz"
    model.save(path)
    loaded = ALS.load(path)
    assert np.allclose(model.score(ds.X_val_in[:20]), loaded.score(ds.X_val_in[:20]))