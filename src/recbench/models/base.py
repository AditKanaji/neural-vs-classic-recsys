from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Recommender:
    """Interface shared by all models.

    fit(X_train): learn from training users (users x items, binary sparse matrix).
    score(X_in):  given held-out users' visible likes, return a dense (users x items)
                  score matrix. Higher means more likely to be liked.
    """

    def fit(self, X_train: sp.csr_matrix) -> "Recommender":
        raise NotImplementedError

    def score(self, X_in: sp.csr_matrix) -> np.ndarray:
        raise NotImplementedError
