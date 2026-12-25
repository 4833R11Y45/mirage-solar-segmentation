import numpy as np
import pytest
from PIL import Image

from solar.tiling import plan_stretch, plan_tiles, resize, split_image, stitch

SIZES = [(4000, 6000), (5000, 5000), (513, 1), (1, 513), (1, 1), (400, 400), (511, 1025), (512, 512), (1024, 512)]


def noise(shape, dtype=np.uint8, seed=0):
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.floating):
        return rng.random(shape).astype(dtype)
    return rng.integers(1, 256, shape, dtype=dtype)  # never 0, so padding cannot hide


@pytest.mark.parametrize("h,w", SIZES)
def test_round_trip_is_bit_identical(h, w):
    img = noise((h, w, 3))
    tiles, plan = split_image(img)
    assert tiles.shape == (plan.rows * plan.cols, 512, 512, 3)
    out = stitch(tiles, plan)
    assert out.dtype == img.dtype
    assert np.array_equal(out, img)


@pytest.mark.parametrize("h,w", SIZES)
def test_every_pixel_is_covered_exactly_once(h, w):
    plan = plan_tiles(h, w)
    hits = np.zeros((h, w), dtype=np.uint8)
    for t in plan.tiles:
        assert t.valid_h > 0 and t.valid_w > 0
        hits[t.y0 : t.y0 + t.valid_h, t.x0 : t.x0 + t.valid_w] += 1
    assert (hits == 1).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.uint8, np.int32])
def test_mask_and_probability_maps(dtype):
    prob = noise((4000, 6000), dtype) if dtype != np.int32 else np.arange(24_000_000, dtype=dtype).reshape(4000, 6000)
    tiles, plan = split_image(prob)
    out = stitch(list(tiles), plan)
    assert out.dtype == dtype and np.array_equal(out, prob)


def test_padding_is_zero_and_never_reaches_the_output():
    img = noise((600, 700))
    tiles, plan = split_image(img)
    for t, a in zip(plan.tiles, tiles):
        assert (a[t.valid_h :] == 0).all() and (a[:, t.valid_w :] == 0).all()
        a[t.valid_h :] = 99
        a[:, t.valid_w :] = 99
    assert np.array_equal(stitch(tiles, plan), img)


def test_grid_shapes():
    p = plan_tiles(5000, 5000)
    assert (p.rows, p.cols, len(p)) == (10, 10, 100)
    assert (p.tiles[-1].valid_h, p.tiles[-1].valid_w) == (392, 392)
    p = plan_tiles(4000, 6000)
    assert (p.rows, p.cols) == (8, 12)
    assert (p.tiles[-1].valid_h, p.tiles[-1].valid_w) == (416, 368)


def test_stretch_nearest_round_trip_is_lossless():
    mask = noise((400, 400))
    tiles, plan = split_image(mask, plan=plan_stretch(400, 400), method="nearest")
    assert tiles.shape == (1, 512, 512)
    assert np.array_equal(stitch(tiles, plan), mask)


def test_stretch_probability_map_returns_original_size():
    out = stitch(np.full((1, 512, 512), 0.25, np.float32), plan_stretch(400, 400), method="bilinear")
    assert out.shape == (400, 400)
    assert np.allclose(out, 0.25)


@pytest.mark.parametrize("name,flag", [("bicubic", Image.BICUBIC), ("bilinear", Image.BILINEAR)])
def test_upscale_matches_pillow(name, flag):
    # Values stay in 64..191: Pillow clips to uint8 between its two passes, we clip once.
    # Borders are skipped: Pillow renormalises the kernel there, we replicate the edge pixel.
    img = np.random.default_rng(0).integers(64, 192, (400, 400, 3), dtype=np.uint8)
    ours = resize(img, 512, 512, name).astype(int)
    pil = np.asarray(Image.fromarray(img).resize((512, 512), flag)).astype(int)
    assert np.abs(ours - pil)[4:-4, 4:-4].max() <= 1


def test_bad_input_is_rejected():
    tiles, plan = split_image(noise((600, 600)))
    with pytest.raises(ValueError):
        stitch(tiles[:-1], plan)
    with pytest.raises(ValueError):
        stitch(tiles[:, :256], plan)
    with pytest.raises(ValueError):
        split_image(noise((10, 10)), plan=plan)
    with pytest.raises(ValueError):
        plan_tiles(0, 5)
