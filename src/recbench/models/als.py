"""Weighted matrix factorization for implicit feedback, trained with alternating least squares.

Each user u has a vector x_u and each item i a vector y_i (k numbers). The predicted
preference is x_u . y_i. Every (u, i) pair has target p_ui (1 if liked, else 0) and
confidence c_ui = 1 + alpha * p_ui. The loss is

    sum_ui c_ui (p_ui - x_u . y_i)^2 + lam (sum_u |x_u|^2 + sum_i |y_i|^2)

With all item vectors fixed, each user vector is a ridge regression with closed form

    x_u = (Y^T Y + alpha * Y_u^T Y_u + lam I)^(-1) (1 + alpha) sum_{i liked by u} y_i

where Y_u holds the vectors of items u liked. Item vectors are solved the same way.

Fold-in: held-out users are never trained on. To score them, item vectors stay fixed and
we solve one user step from their visible likes, exactly the same ridge regression.

Speed note: ALS solves many tiny (k x k) systems. Multithreaded BLAS adds overhead to each
tiny call and can make this many times slower, especially on Windows, so the solves run
with BLAS limited to one thread.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from .base import Recommender


def solve_rows(R: sp.csr_matrix, Y: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    """For each row of binary sparse R, solve the ridge regression for its vector given fixed Y."""
    k = Y.shape[1]
    YtY_reg = Y.T @ Y + lam * np.eye(k)
    X = np.zeros((R.shape[0], k))
    indptr, indices = R.indptr, R.indices
    for u in range(R.shape[0]):
        idx = indices[indptr[u]:indptr[u + 1]]
        if len(idx) == 0:
            continue
        Yu = Y[idx]
        A = YtY_reg + alpha * (Yu.T @ Yu)
        b = (1.0 + alpha) * Yu.sum(0)
        X[u] = np.linalg.solve(A, b)
    return X


class ALS(Recommender):
    file_ext = ".npz"

    def __init__(self, k: int = 100, alpha: float = 10.0, lam: float = 1.0,
                 n_iters: int = 10, seed: int = 0, verbose: bool = False):
        self.k, self.alpha, self.lam = int(k), float(alpha), float(lam)
        self.n_iters, self.seed, self.verbose = int(n_iters), seed, verbose

    def fit(self, X_train: sp.csr_matrix) -> "ALS":
        rng = np.random.RandomState(self.seed)
        R_user = X_train.tocsr()
        R_item = X_train.T.tocsr()
        Y = 0.01 * rng.randn(X_train.shape[1], self.k)
        self.iter_times_ = []
        with threadpool_limits(limits=1, user_api="blas"):
            for it in range(self.n_iters):
                t0 = time.time()
                U = solve_rows(R_user, Y, self.alpha, self.lam)
                t_users = time.time() - t0
                Y = solve_rows(R_item, U, self.alpha, self.lam)
                self.iter_times_.append(time.time() - t0)
                if self.verbose:
                    print(f"  ALS iter {it + 1}/{self.n_iters}: {self.iter_times_[-1]:.1f}s "
                          f"(users {t_users:.1f}s, items {self.iter_times_[-1] - t_users:.1f}s)", flush=True)
        self.item_factors_ = Y
        self.train_user_factors_ = U
        return self

    def fold_in(self, X_in: sp.csr_matrix) -> np.ndarray:
        """User vectors for unseen users, with item vectors held fixed."""
        with threadpool_limits(limits=1, user_api="blas"):
            return solve_rows(X_in.tocsr(), self.item_factors_, self.alpha, self.lam)

    def score(self, X_in: sp.csr_matrix) -> np.ndarray:
        return self.fold_in(X_in) @ self.item_factors_.T

    
    def save(self, path) -> None:
        """Save the learned item vectors and settings. Users are folded in at load time."""
        np.savez(path, item_factors=self.item_factors_, k=self.k, alpha=self.alpha,
                 lam=self.lam, n_iters=self.n_iters, seed=self.seed)

    @classmethod
    def load(cls, path) -> "ALS":
        f = np.load(path)
        model = cls(k=int(f["k"]), alpha=float(f["alpha"]), lam=float(f["lam"]),
                    n_iters=int(f["n_iters"]), seed=int(f["seed"]))
        model.item_factors_ = f["item_factors"]
        return model
