import numpy as np
import pytest

from vri.metrics import median_rank, positives_from_groups, recall_at_k


def test_perfect_recall():
    sim = np.eye(5) * 10 + np.random.RandomState(0).rand(5, 5) * 0.01
    assert recall_at_k(sim, 1) == 1.0
    assert median_rank(sim) == 0.0


def test_worst_recall():
    sim = np.ones((4, 4))
    for i in range(4):
        sim[i, i] = -1.0
    assert recall_at_k(sim, 1) == 0.0


def test_multiple_positives_use_the_best_ranked_match():
    sim = np.array([[0.9, 0.8, 0.1], [0.1, 0.7, 0.8]])
    positives = [{0, 1}, {1, 2}]
    assert recall_at_k(sim, 1, positives) == 1.0
    assert median_rank(sim, positives) == 0.0


def test_group_positives_include_all_paraphrases():
    groups = ["a", "a", "b", "b"]
    assert positives_from_groups(groups) == [{0, 1}, {0, 1}, {2, 3}, {2, 3}]
    sim = np.eye(4)[[1, 0, 3, 2]]
    assert recall_at_k(sim, 1) == 0.0
    assert recall_at_k(sim, 1, positives_from_groups(groups)) == 1.0


def test_rectangular_matrix_with_explicit_positives():
    sim = np.array([[0.5, 0.9, 0.4], [0.8, 0.1, 0.7]])
    positives = [[1], [0, 2]]
    assert recall_at_k(sim, 1, positives) == 1.0
    assert recall_at_k(sim, 2, [[0], [1]]) == 0.5
    with pytest.raises(ValueError, match="rectangular"):
        recall_at_k(sim, 1)


def test_ties_are_broken_by_stable_candidate_order():
    sim = np.array([[1.0, 1.0, 0.0]])
    assert recall_at_k(sim, 1, [[1]]) == 0.0
    assert recall_at_k(sim, 2, [[1]]) == 1.0
    assert median_rank(sim, [[1]]) == 1.0


@pytest.mark.parametrize("k", [0, 4])
def test_out_of_range_k_is_rejected(k):
    with pytest.raises(ValueError, match="k"):
        recall_at_k(np.eye(3), k)


@pytest.mark.parametrize("k", [1.5, True])
def test_non_integer_k_is_rejected(k):
    with pytest.raises(TypeError, match="k"):
        recall_at_k(np.eye(3), k)


@pytest.mark.parametrize("bad", [-1, 3, 1.5, True, []])
def test_invalid_positive_indices_are_rejected(bad):
    with pytest.raises(ValueError, match="positives"):
        recall_at_k(np.eye(3), 1, [[0], [1], bad])


def test_string_positive_is_rejected_as_an_invalid_type():
    with pytest.raises(TypeError, match="positives"):
        recall_at_k(np.eye(2), 1, [[0], "1"])


def test_non_finite_and_invalid_shapes_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        recall_at_k(np.array([[np.nan]]), 1)
    with pytest.raises(ValueError, match="2D"):
        recall_at_k(np.array([1.0, 2.0]), 1)
    with pytest.raises(ValueError, match="one entry per query"):
        recall_at_k(np.eye(2), 1, [[0]])
