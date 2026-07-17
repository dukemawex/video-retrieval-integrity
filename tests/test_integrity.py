import numpy as np
from vri.integrity import shortcut_audit, distractor_hardness_gap


def test_shortcut_flags_when_ablation_keeps_recall():
    # identical real and ablated embeddings -> recall fully survives -> flagged
    rng = np.random.RandomState(0)
    img = rng.rand(6, 8); txt = img.copy()
    res = shortcut_audit(txt, img, img, k=1)
    assert res.flagged and res.value >= 0.99


def test_shortcut_ok_when_ablation_destroys_recall():
    rng = np.random.RandomState(1)
    img = rng.rand(6, 8); txt = img.copy()
    ablated = rng.rand(6, 8)  # unrelated -> recall collapses
    res = shortcut_audit(txt, img, ablated, k=1)
    assert not res.flagged


def test_distractor_gap_small_when_consistent():
    # perfectly aligned embeddings: full recall high AND pairwise correct -> small gap
    rng = np.random.RandomState(2)
    img = np.eye(5) + rng.rand(5, 5) * 0.001
    txt = img.copy()
    hard = np.array([(i + 1) % 5 for i in range(5)])
    res = distractor_hardness_gap(txt, img, hard, k=1)
    assert abs(res.value) <= 0.2 and not res.flagged
