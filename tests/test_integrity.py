import numpy as np
import pytest

from vri.integrity import caption_prior_leakage, distractor_hardness_gap, shortcut_audit


def test_shortcut_flags_when_ablation_keeps_recall():
    emb = np.eye(6)
    res = shortcut_audit(emb, emb, emb, k=1)
    assert res.flagged
    assert res.value == pytest.approx(1.0)
    assert res.baseline == pytest.approx(1.0)


def test_shortcut_ok_when_ablation_destroys_recall():
    emb = np.eye(4)
    ablated = np.roll(emb, 1, axis=0)
    res = shortcut_audit(emb, emb, ablated, k=1)
    assert res.baseline == pytest.approx(1.0)
    assert res.value == pytest.approx(0.0)
    assert not res.flagged


def test_shortcut_supports_multiple_positive_groups():
    text = np.eye(4)
    img = np.eye(4)[[1, 0, 3, 2]]
    groups = ["a", "a", "b", "b"]
    diagonal_only = shortcut_audit(text, img, img)
    group_aware = shortcut_audit(text, img, img, groups=groups)
    assert diagonal_only.baseline == pytest.approx(0.0)
    assert group_aware.baseline == pytest.approx(1.0)
    assert group_aware.value == pytest.approx(1.0)


def test_shortcut_handles_zero_baseline_without_dividing_by_zero():
    text = np.eye(2)
    img = np.roll(text, 1, axis=0)
    res = shortcut_audit(text, img, img)
    assert res.baseline == pytest.approx(0.0)
    assert res.value == pytest.approx(0.0)


def test_caption_leakage_honors_k():
    # With adjacent paraphrase pairs and orthogonal captions, stable ties put
    # the second pair's partner at rank 3. Recall@1 and Recall@3 must differ.
    text = np.eye(4)
    assert caption_prior_leakage(text, k=1).value == pytest.approx(0.5)
    assert caption_prior_leakage(text, k=3).value == pytest.approx(1.0)


def test_caption_leakage_supports_custom_groups():
    text = np.eye(4)
    groups = ["a", "b", "a", "b"]
    res = caption_prior_leakage(text, k=2, groups=groups)
    assert res.value == pytest.approx(0.75)


def test_caption_leakage_excludes_singleton_groups():
    res = caption_prior_leakage(np.eye(4), k=1, groups=["a", "a", "b", "c"])
    assert res.value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no caption"):
        caption_prior_leakage(np.eye(3), groups=["a", "b", "c"])


@pytest.mark.parametrize("k", [0, 4, 1.5, True])
def test_caption_leakage_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k"):
        caption_prior_leakage(np.eye(4), k=k)


def test_distractor_gap_small_when_consistent():
    emb = np.eye(5)
    hard = np.array([(i + 1) % 5 for i in range(5)])
    res = distractor_hardness_gap(emb, emb, hard, k=1)
    assert res.baseline == pytest.approx(1.0)
    assert res.value == pytest.approx(0.0)
    assert not res.flagged


def test_distractor_gap_flags_full_set_that_understates_pairwise_ability():
    # text @ img.T is the row-normalized score matrix below. In rows 0 and 1,
    # candidate 2 beats the true match, while the selected hard distractor does not.
    scores = np.array([
        [0.8, 0.7, 0.9],
        [0.7, 0.8, 0.9],
        [0.7, 0.8, 0.9],
    ])
    text = scores
    img = np.eye(3)
    hard = np.array([1, 0, 0])
    res = distractor_hardness_gap(text, img, hard, k=1, gap_threshold=0.15)
    assert res.baseline == pytest.approx(1 / 3)
    assert res.value == pytest.approx(-2 / 3)
    assert res.flagged
    assert "under-states" in res.detail


def test_distractor_two_candidate_recall_k_above_one_is_defined():
    emb = np.eye(3)
    hard = np.array([1, 2, 0])
    res = distractor_hardness_gap(emb, emb, hard, k=2)
    assert res.baseline == pytest.approx(1.0)
    assert res.value == pytest.approx(0.0)
    assert "2-way vs a HARD distractor=1.00" in res.detail


def test_distractor_rejects_invalid_hard_indices():
    emb = np.eye(3)
    for hard in ([0, 1, 2], [1, 2, 3], [1, 2], [1.0, 2.0, 0.0]):
        with pytest.raises(ValueError, match="hard_idx"):
            distractor_hardness_gap(emb, emb, hard)


def test_distractor_rejects_same_group_hard_distractor():
    emb = np.eye(4)
    with pytest.raises(ValueError, match="different group"):
        distractor_hardness_gap(
            emb,
            emb,
            [1, 0, 3, 2],
            groups=["a", "a", "b", "b"],
        )


def test_probes_reject_non_finite_and_mismatched_inputs():
    with pytest.raises(ValueError, match="finite"):
        shortcut_audit(np.array([[np.nan]]), np.eye(1), np.eye(1))
    with pytest.raises(ValueError, match="same number of rows"):
        distractor_hardness_gap(np.eye(3), np.eye(2), [1, 0, 0])
