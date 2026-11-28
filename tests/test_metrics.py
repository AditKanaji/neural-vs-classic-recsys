import numpy as np

from recbench.metrics import ndcg_at_k, recall_at_k, topk_indices


def test_hand_checked_example():
    # Scores rank movies 2, 0, 4, 1, 3. Hidden likes: movies 0 and 3.
    scores = np.array([[0.8, 0.3, 0.9, 0.1, 0.5]])
    heldout = np.array([[1, 0, 0, 1, 0]])
    # Recall@2: top-2 = {2, 0} -> 1 hit / min(2, 2) = 0.5
    assert np.isclose(recall_at_k(scores, heldout, 2)[0], 0.5)
    # NDCG@5: hits at ranks 2 and 5 -> (1/log2(3) + 1/log2(6)) / (1 + 1/log2(3)) = 0.6241
    assert np.isclose(ndcg_at_k(scores, heldout, 5)[0], 0.6241, atol=1e-4)


def test_perfect_ranking_scores_one():
    heldout = np.array([[0, 1, 1, 0, 0, 1]])
    scores = heldout + 0.01 * np.arange(6)
    assert np.isclose(recall_at_k(scores, heldout, 3)[0], 1.0)
    assert np.isclose(ndcg_at_k(scores, heldout, 6)[0], 1.0)


def test_recall_denominator_is_min_k_and_true_count():
    # 4 hidden likes, K = 2, both top-2 are hits -> recall 1.0 (not 0.5)
    heldout = np.array([[1, 1, 1, 1, 0, 0]])
    scores = np.array([[6, 5, 1, 1, 4, 3]], dtype=float)
    assert np.isclose(recall_at_k(scores, heldout, 2)[0], 1.0)


def test_topk_is_sorted_best_first():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert topk_indices(scores, 3).tolist() == [[1, 3, 2]]
