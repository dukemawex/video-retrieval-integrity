"""Retrieval metrics with explicit support for multiple positive matches."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def _similarity_matrix(sim: np.ndarray) -> np.ndarray:
    matrix = np.asarray(sim, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("sim must be a non-empty 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("sim must contain only finite values")
    return matrix


def _positive_sets(
    positives: Sequence[int | Iterable[int]] | None,
    n_rows: int,
    n_cols: int,
) -> list[set[int]]:
    if positives is None:
        if n_rows != n_cols:
            raise ValueError("rectangular sim requires explicit positives")
        return [{index} for index in range(n_rows)]
    if len(positives) != n_rows:
        raise ValueError("positives must contain one entry per query row")
    normalized: list[set[int]] = []
    for row, value in enumerate(positives):
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            indices = {int(value)}
        else:
            if isinstance(value, (str, bytes)):
                raise ValueError(f"positives[{row}] must be an index or iterable of indices")
            try:
                raw_indices = list(value)
            except TypeError as exc:
                raise ValueError(f"positives[{row}] is invalid") from exc
            if any(
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer))
                for index in raw_indices
            ):
                raise ValueError(f"positives[{row}] indices must be integers")
            indices = {int(index) for index in raw_indices}
        if not indices:
            raise ValueError(f"positives[{row}] must not be empty")
        if any(index < 0 or index >= n_cols for index in indices):
            raise ValueError(f"positives[{row}] contains an out-of-range index")
        normalized.append(indices)
    return normalized


def positives_from_groups(groups: Sequence[object]) -> list[set[int]]:
    """Return all same-group candidate indices for each query, including self."""
    labels = list(groups)
    if not labels:
        raise ValueError("groups must not be empty")
    return [
        {index for index, candidate in enumerate(labels) if candidate == labels[query]}
        for query in range(len(labels))
    ]


def _best_ranks(
    sim: np.ndarray,
    positives: Sequence[int | Iterable[int]] | None,
) -> np.ndarray:
    matrix = _similarity_matrix(sim)
    positive_sets = _positive_sets(positives, matrix.shape[0], matrix.shape[1])
    ranks = []
    for row, positive in enumerate(positive_sets):
        # Stable sorting makes ties deterministic: lower candidate indices win.
        order = np.argsort(-matrix[row], kind="stable")
        positions = {int(candidate): rank for rank, candidate in enumerate(order)}
        ranks.append(min(positions[index] for index in positive))
    return np.asarray(ranks, dtype=int)


def _validate_k(k: int, n_candidates: int) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    if k < 1 or k > n_candidates:
        raise ValueError(f"k must be between 1 and {n_candidates}")


def recall_at_k(
    sim: np.ndarray,
    k: int = 1,
    positives: Sequence[int | Iterable[int]] | None = None,
) -> float:
    """Return Recall@K using the best-ranked positive for each query.

    ``sim[i, j]`` is query i's similarity to candidate j. With no explicit
    positives, a square matrix uses its diagonal. Rectangular matrices and
    duplicate/parallel correct answers require explicit positive indices.
    """
    matrix = _similarity_matrix(sim)
    _validate_k(k, matrix.shape[1])
    ranks = _best_ranks(matrix, positives)
    return float((ranks < k).mean())


def median_rank(
    sim: np.ndarray,
    positives: Sequence[int | Iterable[int]] | None = None,
) -> float:
    """Return the median zero-based rank of each query's best positive."""
    return float(np.median(_best_ranks(sim, positives)))
