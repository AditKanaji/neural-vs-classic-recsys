import numpy as np
import pandas as pd
import pytest


def make_synthetic_ratings(n_users=3000, n_items=800, k=8, seed=0) -> pd.DataFrame:
    """MovieLens-format ratings generated from a low-rank taste model, so structure exists to learn."""
    rng = np.random.RandomState(seed)
    U, V = rng.randn(n_users, k), rng.randn(n_items, k)
    pop = 1.5 * rng.randn(n_items)
    rows = []
    for u in range(n_users):
        s = U[u] @ V.T + pop
        p = np.exp(s - s.max())
        p /= p.sum()
        for i in rng.choice(n_items, size=rng.randint(3, 60), replace=False, p=p):
            rows.append((u + 1, i + 1, rng.choice([3.0, 4.0, 4.5, 5.0], p=[0.2, 0.4, 0.2, 0.2])))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


@pytest.fixture(scope="session")
def synthetic_ratings():
    return make_synthetic_ratings()
