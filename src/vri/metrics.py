"""Retrieval metrics over a similarity matrix. Pure numpy, no framework needed."""
from __future__ import annotations

import numpy as np


def recall_at_k(sim: np.ndarray, k: int = 1) -> float:
    """sim[i, j] = similarity of query i to candidate j; diagonal is the true match.

    Returns Recall@k for text->item retrieval (each row's true match is index i).
    """
    n = sim.shape[0]
    # rank of the true match (higher similarity = better)
    ranks = []
    for i in range(n):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0])
        ranks.append(rank)
    ranks = np.array(ranks)
    return float((ranks < k).mean())


def median_rank(sim: np.ndarray) -> float:
    n = sim.shape[0]
    ranks = []
    for i in range(n):
        order = np.argsort(-sim[i])
        ranks.append(int(np.where(order == i)[0][0]))
    return float(np.median(ranks))
