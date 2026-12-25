"""The off-centre test."""

import numpy as np
import pytest

from solar.eval.shift import OFFSET, shifted


def test_moves_down_and_right_with_mirrored_borders():
    a = np.arange(512 * 512).reshape(512, 512)
    b = shifted(a)
    assert b.shape == a.shape and (b[OFFSET:, OFFSET:] == a[:-OFFSET, :-OFFSET]).all()
    assert (b[OFFSET - 1, OFFSET:] == a[1, :-OFFSET]).all() and (b[OFFSET:, 0] == a[:-OFFSET, OFFSET]).all()
    assert (shifted(np.dstack([a] * 3))[..., 1] == b).all() and shifted(a, 0) is a


def test_flat_fill_moves_the_same_content():
    a = np.random.default_rng(0).integers(1, 256, (512, 512, 3), np.uint8)
    flat, mirror = shifted(a, fill="flat"), shifted(a)
    assert (flat[OFFSET:, OFFSET:] == mirror[OFFSET:, OFFSET:]).all() and not flat[:OFFSET].any() and not flat[:, :OFFSET].any()
    with pytest.raises(ValueError):
        shifted(a, fill="grey")
