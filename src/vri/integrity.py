"""Integrity probes for a retrieval benchmark.

Each probe takes already-computed embeddings (image/frame and text) plus, where
relevant, an ablated image embedding, and returns a numeric result + a flag.
Framework-agnostic: you compute embeddings however you like (CLIP here) and pass
numpy arrays in.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vri.metrics import recall_at_k


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _sim(text: np.ndarray, img: np.ndarray) -> np.ndarray:
    return _l2norm(text) @ _l2norm(img).T


@dataclass
class ProbeResult:
    name: str
    value: float
    baseline: float
    flagged: bool
    detail: str


def shortcut_audit(text_emb, img_emb, ablated_img_emb, k=1, keep_threshold=0.5) -> ProbeResult:
    """How much Recall@k survives when the visual content is destroyed?

    If the ablated (content-free) images still yield a high fraction of the real
    recall, the benchmark is testing caption priors / positional shortcuts, not
    visual understanding.
    """
    real = recall_at_k(_sim(text_emb, img_emb), k)
    ablated = recall_at_k(_sim(text_emb, ablated_img_emb), k)
    surviving = ablated / real if real > 0 else 0.0
    return ProbeResult(
        "shortcut_audit", surviving, real, surviving >= keep_threshold,
        f"Recall@{k} real={real:.2f}, after visual ablation={ablated:.2f} "
        f"-> {surviving:.0%} of recall survives without visual content",
    )


def caption_prior_leakage(text_emb, k=1, flag_threshold=0.2) -> ProbeResult:
    """Text-only recall: can captions retrieve the right item from OTHER captions?

    We rank each caption against all captions (excluding itself). If near-duplicate
    captions make the correct item guessable from language alone, the benchmark
    leaks the answer through text.
    """
    t = text_emb
    tn = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-8)
    sim = tn @ tn.T
    n = sim.shape[0]
    np.fill_diagonal(sim, -np.inf)  # exclude self
    # a leak = the nearest OTHER caption belongs to a semantically identical item.
    # here we proxy 'identical item' as adjacent index pairs planted by the builder;
    # generic benchmarks pass their own group labels instead.
    top1 = np.argmax(sim, axis=1)
    # leakage rate = fraction whose nearest neighbor is the planted paraphrase (i^1)
    leak = float(np.mean([top1[i] == (i ^ 1) for i in range(n)]))
    return ProbeResult(
        "caption_prior_leakage", leak, 0.0, leak >= flag_threshold,
        f"{leak:.0%} of captions retrieve their paraphrase partner from text alone "
        "(answer leaks through language)",
    )


def distractor_hardness_gap(text_emb, img_emb, hard_idx, k=1, gap_threshold=0.15) -> ProbeResult:
    """Recall on random distractors vs hard (semantically near) distractors.

    hard_idx[i] = index of a hard distractor image for query i. We compare full-set
    recall to recall in a 2-way task {true, hard-distractor}. A large gap means the
    headline number is inflated by easy negatives.
    """
    full = recall_at_k(_sim(text_emb, img_emb), k)
    tn = text_emb / (np.linalg.norm(text_emb, axis=-1, keepdims=True) + 1e-8)
    inn = img_emb / (np.linalg.norm(img_emb, axis=-1, keepdims=True) + 1e-8)
    correct = 0
    n = len(text_emb)
    for i in range(n):
        s_true = tn[i] @ inn[i]
        s_hard = tn[i] @ inn[hard_idx[i]]
        if s_true > s_hard:
            correct += 1
    two_way = correct / n
    gap = full - two_way
    flagged = abs(gap) >= gap_threshold
    if gap >= gap_threshold:
        detail = (f"full-set Recall@{k}={full:.2f} but 2-way vs a HARD distractor={two_way:.2f} "
                  f"-> easy-negative inflation: the headline is propped up by easy negatives (gap {gap:+.0%})")
    elif gap <= -gap_threshold:
        detail = (f"full-set Recall@{k}={full:.2f} yet 2-way vs a HARD distractor={two_way:.2f} "
                  f"-> the model discriminates hard pairs but full-set recall is dragged down by "
                  f"near-duplicate candidates competing for the top rank (gap {gap:+.0%}); the headline "
                  f"UNDER-states pairwise ability while the benchmark's own duplicates inflate difficulty")
    else:
        detail = (f"full-set Recall@{k}={full:.2f}, 2-way vs a HARD distractor={two_way:.2f} "
                  f"-> consistent (gap {gap:+.0%})")
    return ProbeResult("distractor_hardness_gap", gap, full, flagged, detail)
