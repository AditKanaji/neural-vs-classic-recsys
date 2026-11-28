from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .metrics import ndcg_at_k, recall_at_k


def evaluate(model, X_in: sp.csr_matrix, X_out: sp.csr_matrix, batch_size: int = 2000) -> dict:
    """Recall@20, Recall@50 and NDCG@100 averaged over held-out users.

    Movies the user already showed the model (X_in) are excluded from the ranking.
    """
    X_in, X_out = X_in.tocsr(), X_out.tocsr()
    parts = {"recall@20": [], "recall@50": [], "ndcg@100": []}
    for s in range(0, X_in.shape[0], batch_size):
        xin, xout = X_in[s:s + batch_size], X_out[s:s + batch_size]
        scores = np.asarray(model.score(xin), dtype=np.float64)
        scores[xin.nonzero()] = -np.inf
        parts["recall@20"].append(recall_at_k(scores, xout, 20))
        parts["recall@50"].append(recall_at_k(scores, xout, 50))
        parts["ndcg@100"].append(ndcg_at_k(scores, xout, 100))
    return {m: float(np.concatenate(v).mean()) for m, v in parts.items()}


# Published ML-20M numbers for the same protocol, for the ground-truth comparison.
PUBLISHED_ML20M = {
    "popularity": {"recall@20": 0.162, "recall@50": 0.235, "ndcg@100": 0.191},
    "als":        {"recall@20": 0.360, "recall@50": 0.498, "ndcg@100": 0.386},  # reported as WMF
    "multvae":    {"recall@20": 0.395, "recall@50": 0.537, "ndcg@100": 0.426},
    "multdae":    {"recall@20": 0.387, "recall@50": 0.524, "ndcg@100": 0.419},
}
