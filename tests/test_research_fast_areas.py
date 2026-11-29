# SPDX-FileCopyrightText: 2025-2026 opera-adt
# SPDX-License-Identifier: BSD-3-Clause
# Part of Venti, https://github.com/opera-adt/Venti (BSD-3-Clause, see LICENSE).
"""Fast-area fit masks (NA baseline, d2v studies/island_pass)."""

from __future__ import annotations

import numpy as np

from venti.research.fast_areas import (
    FAST,
    MIXED,
    fast_area_codes,
    fast_areas,
    fit_mask_from_codes,
    main,
    mixed_sign_areas,
)

PX = 300.0


def _quiet(seed, shape=(300, 300)):
    return 1.0 + np.random.default_rng(seed).normal(0, 0.5, shape)


def test_a_bowl_is_found_and_buffered():
    r = _quiet(3)
    yy, xx = np.mgrid[:300, :300]
    d = np.hypot(yy - 150, xx - 150)
    r -= 40.0 * np.exp(-(d**2) / (2 * 50.0**2))
    valid = np.ones(r.shape, bool)
    fast = fast_areas(r, valid, PX)
    assert fast[150, 150]
    assert not fast[5, 5]
    core = fast_areas(r, valid, PX, buffer_m=PX)
    assert fast.sum() > core.sum()  # the 3 km margin is added


def test_small_patches_and_quiet_frames_are_left_alone():
    r = _quiet(5)
    r[10:14, 10:14] -= 40.0  # 1.4 km2 < 25 km2
    valid = np.ones(r.shape, bool)
    assert not fast_areas(r, valid, PX).any()
    assert not fast_areas(_quiet(6), valid, PX).any()


def test_mixed_sign_blobs_are_an_unwrapping_area_and_a_bowl_is_not():
    r = _quiet(4)
    r[40:90, 40:90] += 30.0
    r[40:90, 90:140] -= 30.0  # touching blobs of opposite sign
    r[200:250, 200:250] -= 30.0  # a bowl
    valid = np.ones(r.shape, bool)
    codes = fast_area_codes(r, valid, PX)
    assert codes[65, 65] == MIXED
    assert codes[65, 115] == MIXED
    assert codes[225, 225] == FAST
    assert codes[5, 5] == 0
    fast = fast_areas(r, valid, PX)
    mixed = mixed_sign_areas(r, fast, valid)
    np.testing.assert_array_equal(codes == MIXED, mixed)


def test_invalid_pixels_are_never_flagged():
    r = _quiet(7)
    r[100:200, 100:200] -= 30.0
    valid = np.ones(r.shape, bool)
    valid[:, :150] = False
    r[~valid] = np.nan
    fast = fast_areas(r, valid, PX)
    assert fast[150, 170]
    assert not fast[:, :150].any()


def test_fit_mask_keeps_the_previous_mask():
    codes = np.zeros((4, 4), np.uint8)
    codes[0, 0] = FAST
    codes[0, 1] = MIXED
    prev = np.ones((4, 4), bool)
    prev[3, 3] = False
    fitted = fit_mask_from_codes(codes, prev)
    assert not fitted[0, 0]
    assert not fitted[0, 1]
    assert not fitted[3, 3]
    assert fitted.sum() == 13


def test_cli_writes_the_mask_on_the_like_grid(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    r = _quiet(8).astype(np.float32)
    r[200:250, 200:250] -= 30.0
    prof = {
        "driver": "GTiff",
        "height": 300,
        "width": 300,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32615",
        "transform": from_origin(500000, 3300000, PX, PX),
        "nodata": np.nan,
    }
    res = tmp_path / "res.tif"
    with rasterio.open(res, "w", **prof) as d:
        d.write(r, 1)
    like = tmp_path / "like.tif"  # the DISP grid: 30 m
    lp = prof | {
        "height": 3000,
        "width": 3000,
        "dtype": "uint16",
        "nodata": 0,
        "transform": from_origin(500000, 3300000, 30.0, 30.0),
    }
    with rasterio.open(like, "w", **lp) as d:
        d.write(np.ones((3000, 3000), np.uint16), 1)
    out = tmp_path / "mask.tif"
    main([str(res), "--like", str(like), "--out", str(out),
          "--codes-out", str(tmp_path / "codes.tif")])  # fmt: skip
    with rasterio.open(out) as d:
        m = d.read(1)
        assert m.shape == (3000, 3000)
        assert d.dtypes[0] == "uint8"
    assert m[2250, 2250] == 0
    assert m[100, 100] == 1
    with rasterio.open(tmp_path / "codes.tif") as d:
        assert d.read(1)[225, 225] == FAST
