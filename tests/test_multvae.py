import numpy as np
import pytest

torch = pytest.importorskip("torch")

from recbench.data import preprocess
from recbench.evaluate import evaluate
from recbench.metrics import ndcg_at_k
from recbench.models import fit_model
from recbench.models.multvae import MultVAE
from recbench.models.popularity import Popularity

SMALL = dict(hidden_dim=64, latent_dim=16, batch_size=128, n_epochs=25, anneal_steps=500, seed=0)


@pytest.fixture(scope="module")
def ds(synthetic_ratings):
    return preprocess(synthetic_ratings, n_heldout=300)


@pytest.fixture(scope="module")
def trained(ds):
    return fit_model(MultVAE(**SMALL), ds)


def test_beats_popularity(ds, trained):
    pop = evaluate(Popularity().fit(ds.X_train), ds.X_val_in, ds.X_val_out)
    vae = evaluate(trained, ds.X_val_in, ds.X_val_out)
    assert vae["ndcg@100"] > pop["ndcg@100"] + 0.03


def test_gpu_ndcg_matches_reference_metric(ds, trained):
    # the fast in-training NDCG must agree with recbench.metrics.ndcg_at_k
    scores = trained.score(ds.X_val_in).astype(np.float64)
    scores[ds.X_val_in.nonzero()] = -np.inf
    reference = ndcg_at_k(scores, ds.X_val_out, 100).mean()
    assert abs(trained.val_ndcg(ds.X_val_in, ds.X_val_out) - reference) < 1e-4


def test_keeps_best_epoch(trained):
    vals = [h["val_ndcg@100"] for h in trained.history_]
    assert np.isclose(trained.best_val_ndcg_, max(vals))


def test_save_and_load(ds, trained, tmp_path):
    path = tmp_path / "vae.pt"
    trained.save(path)
    loaded = MultVAE.load(path)
    assert np.allclose(trained.score(ds.X_val_in[:20]), loaded.score(ds.X_val_in[:20]), atol=1e-5)


@pytest.mark.parametrize("variant", [dict(likelihood="gaussian"), dict(anneal=False, beta_cap=1.0),
                                     dict(variational=False)])
def test_ablation_variants_run(ds, variant):
    model = fit_model(MultVAE(**{**SMALL, "n_epochs": 3, **variant}), ds)
    assert len(model.history_) == 3
    assert np.isfinite(model.history_[-1]["loss"])


def test_early_stopping(ds):
    model = fit_model(MultVAE(**{**SMALL, "n_epochs": 200, "patience": 3, "lr": 1e-6}), ds)
    assert len(model.history_) < 200