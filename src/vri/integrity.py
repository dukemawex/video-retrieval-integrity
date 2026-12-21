"""Framework-agnostic integrity probes for retrieval embeddings."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vri.metrics import positives_from_groups, recall_at_k


@dataclass
class ProbeResult:
    name: str
    value: float
    baseline: float
    flagged: bool
    detail: str


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _sim(text: np.ndarray, img: np.ndarray) -> np.ndarray:
    text = _matrix(text, "text_emb")
    img = _matrix(img, "img_emb")
    if text.shape[0] != img.shape[0]:
        raise ValueError("text_emb and img_emb must have the same number of rows")
    return _l2norm(text) @ _l2norm(img).T


def _groups(groups: Sequence[object] | None, n: int) -> list[set[int]] | None:
    if groups is None:
        return None
    if len(groups) != n:
        raise ValueError("groups must contain one label per embedding row")
    return positives_from_groups(groups)


def shortcut_audit(
    text_emb: np.ndarray,
    img_emb: np.ndarray,
    ablated_img_emb: np.ndarray,
    k: int = 1,
    keep_threshold: float = 0.5,
    groups: Sequence[object] | None = None,
) -> ProbeResult:
    """Measure how much Recall@K survives visual ablation."""
    if keep_threshold < 0:
        raise ValueError("keep_threshold must be non-negative")
    positive = _groups(groups, len(text_emb))
    real = recall_at_k(_sim(text_emb, img_emb), k, positive)
    ablated = recall_at_k(_sim(text_emb, ablated_img_emb), k, positive)
    surviving = ablated / real if real > 0 else 0.0
    return ProbeResult(
        "shortcut_audit",
        surviving,
        real,
        surviving >= keep_threshold,
        f"Recall@{k} real={real:.2f}, after visual ablation={ablated:.2f} "
        f"-> {surviving:.0%} of recall survives without visual content",
    )


def caption_prior_leakage(
    text_emb: np.ndarray,
    k: int = 1,
    flag_threshold: float = 0.2,
    groups: Sequence[object] | None = None,
) -> ProbeResult:
    """Measure whether other same-group captions leak the answer from text.

    By default, adjacent rows are paraphrase pairs, matching ``build_dataset``.
    Custom group labels support real benchmarks. Singleton groups are excluded
    because they have no other caption that could leak their answer.
    """
    text = _matrix(text_emb, "text_emb")
    n = text.shape[0]
    if n < 2:
        raise ValueError("caption_prior_leakage requires at least two captions")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < n:
        raise ValueError(f"k must be an integer between 1 and {n - 1}")
    labels = list(groups) if groups is not None else [index // 2 for index in range(n)]
    if len(labels) != n:
        raise ValueError("groups must contain one label per caption")
    sim = _l2norm(text) @ _l2norm(text).T
    np.fill_diagonal(sim, -np.inf)
    leaked = []
    for index in range(n):
        partners = {
            other
            for other in range(n)
            if other != index and labels[other] == labels[index]
        }
        if not partners:
            continue
        order = np.argsort(-sim[index], kind="stable")
        leaked.append(bool(partners.intersection(int(v) for v in order[:k])))
    if not leaked:
        raise ValueError("no caption has a same-group partner")
    leak = float(np.mean(leaked))
    return ProbeResult(
        "caption_prior_leakage",
        leak,
        0.0,
        leak >= flag_threshold,
        f"{leak:.0%} of eligible captions retrieve a same-group partner "
        f"within Recall@{k} from text alone",
    )


def distractor_hardness_gap(
    text_emb: np.ndarray,
    img_emb: np.ndarray,
    hard_idx: Sequence[int],
    k: int = 1,
    gap_threshold: float = 0.15,
    groups: Sequence[object] | None = None,
) -> ProbeResult:
    """Compare full-set Recall@K with a two-candidate hard-distractor task."""
    text = _matrix(text_emb, "text_emb")
    img = _matrix(img_emb, "img_emb")
    if text.shape[0] != img.shape[0]:
        raise ValueError("text_emb and img_emb must have the same number of rows")
    n = text.shape[0]
    hard = np.asarray(hard_idx)
    if hard.ndim != 1 or len(hard) != n or not np.issubdtype(hard.dtype, np.integer):
        raise ValueError("hard_idx must contain one integer index per query")
    if np.any(hard < 0) or np.any(hard >= n) or np.any(hard == np.arange(n)):
        raise ValueError("hard_idx must point to a different, valid distractor")
    labels = list(groups) if groups is not None else None
    if labels is not None:
        if len(labels) != n:
            raise ValueError("groups must contain one label per embedding row")
        if any(labels[i] == labels[int(hard[i])] for i in range(n)):
            raise ValueError("hard distractors must belong to a different group")
    positive = _groups(groups, n)
    full = recall_at_k(_sim(text, img), k, positive)
    tn = _l2norm(text)
    inn = _l2norm(img)
    if k >= 2:
        # Both candidates are returned in a two-item Recall@2+ task.
        two_way = 1.0
    else:
        # Candidate order is [true, hard], so ties favor the true item, matching
        # the stable candidate-index tie breaking used by recall_at_k.
        correct = []
        for i in range(n):
            candidates = positive[i] if positive is not None else {i}
            true_score = max(float(tn[i] @ inn[j]) for j in candidates)
            hard_score = float(tn[i] @ inn[int(hard[i])])
            correct.append(true_score >= hard_score)
        two_way = float(np.mean(correct))
    gap = full - two_way
    flagged = abs(gap) >= gap_threshold
    if gap >= gap_threshold:
        interpretation = "easy-negative inflation; the headline is propped up by easy negatives"
    elif gap <= -gap_threshold:
        interpretation = (
            "the headline under-states pairwise ability; competing candidates distort difficulty"
        )
    else:
        interpretation = "consistent"
    detail = (
        f"full-set Recall@{k}={full:.2f}, 2-way vs a HARD distractor={two_way:.2f} "
        f"-> {interpretation} (gap {gap:+.0%})"
    )
    return ProbeResult("distractor_hardness_gap", gap, full, flagged, detail)
