from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class Popularity(Recommender):
    """Recommend the movies liked by the most training users, to everyone."""

    def fit(self, X_train: sp.csr_matrix) -> "Popularity":
        self.counts_ = np.asarray(X_train.sum(0)).ravel()
        return self

    def score(self, X_in: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.counts_, (X_in.shape[0], 1))
