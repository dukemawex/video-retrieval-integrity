import numpy as np

from vri.clip_backend import build_dataset


def _assert_image_equal(left, right):
    assert np.array_equal(np.asarray(left), np.asarray(right))


def test_dataset_generation_is_seeded_and_reproducible():
    first = build_dataset(seed=7)
    second = build_dataset(seed=7)
    images, captions, ablated, hard_idx = first
    other_images, other_captions, other_ablated, other_hard_idx = second

    assert len(images) == len(captions) == len(ablated) == len(hard_idx) == 36
    assert captions == other_captions
    assert np.array_equal(hard_idx, other_hard_idx)
    assert all(index != i for i, index in enumerate(hard_idx))
    for left, right in zip(images, other_images):
        _assert_image_equal(left, right)
    for left, right in zip(ablated, other_ablated):
        _assert_image_equal(left, right)


def test_dataset_generation_does_not_touch_global_random_state():
    np.random.seed(123)
    expected = np.random.RandomState(123).rand()
    np.random.seed(123)
    build_dataset(seed=7)
    assert np.random.rand() == expected
