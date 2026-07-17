import numpy as np
from vri.metrics import recall_at_k, median_rank


def test_perfect_recall():
    sim = np.eye(5) * 10 + np.random.RandomState(0).rand(5, 5) * 0.01
    assert recall_at_k(sim, 1) == 1.0
    assert median_rank(sim) == 0.0


def test_worst_recall():
    # true match always ranked last
    sim = np.ones((4, 4))
    for i in range(4):
        sim[i, i] = -1.0
    assert recall_at_k(sim, 1) == 0.0
