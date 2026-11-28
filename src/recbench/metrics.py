"""Ranking metrics, matching the Mult-VAE reference implementation.

Recall@K divides hits by min(K, number of hidden likes), so a perfect model can reach 1.0.
NDCG@K uses binary relevance with a 1/log2(rank + 1) discount.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _dense_bool(x) -> np.ndarray:
    return (x.toarray() if sp.issparse(x) else np.asarray(x)) > 0


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the top-k scores per row, best first."""
    if k >= scores.shape[1]:
        return np.argsort(-scores, axis=1)[:, :k]
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    return np.take_along_axis(idx, np.argsort(-part, axis=1), axis=1)


def recall_at_k(scores: np.ndarray, heldout, k: int) -> np.ndarray:
    true = _dense_bool(heldout)
    hits = np.take_along_axis(true, topk_indices(scores, k), axis=1).sum(1)
    return hits / np.minimum(k, true.sum(1))


def ndcg_at_k(scores: np.ndarray, heldout, k: int) -> np.ndarray:
    true = _dense_bool(heldout)
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (np.take_along_axis(true, topk_indices(scores, k), axis=1) * discount).sum(1)
    cum = np.concatenate([[0.0], np.cumsum(discount)])
    idcg = cum[np.minimum(true.sum(1), k)]
    return dcg / idcg
