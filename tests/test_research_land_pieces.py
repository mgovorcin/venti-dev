# SPDX-FileCopyrightText: 2025-2026 opera-adt
# SPDX-License-Identifier: BSD-3-Clause
# Part of Venti, https://github.com/opera-adt/Venti (BSD-3-Clause, see LICENSE).
"""Land-piece filters from the NA campaign (islands only, orphans, land-joined)."""

from __future__ import annotations

import numpy as np

from venti.research.land_pieces import (
    islands_only,
    label_orphans,
    unlabel_land_joined,
)


def _lake_scene():
    labels = np.zeros((200, 200), np.uint16)
    land = np.ones((200, 200), bool)
    labels[:, :100] = 1  # main piece
    land[:, 100:] = False  # a lake on the right half
    return labels, land


def test_island_kept_and_land_locked_fragment_unlabelled():
    labels, land = _lake_scene()
    labels[90:100, 150:160] = 2  # island in the lake
    land[90:100, 150:160] = True
    labels[18:26, 38:46] = 0  # decorrelation gap inside the main land ...
    labels[20:24, 40:44] = 3  # ... around a fragment
    out = islands_only(labels, land, 30.0, ring_m=150.0)
    assert (out[90:100, 150:160] == 2).all()
    assert (out[20:24, 40:44] == 0).all()
    assert (out[:, :30] == 1).all()  # the main piece is never touched
    np.testing.assert_array_equal(labels[20:24, 40:44], 3)  # input left alone


def test_large_pieces_are_not_judged_as_islands():
    labels, land = _lake_scene()
    labels[0:4, 40:44] = 2
    out = islands_only(labels, land, 30.0, piece_min_km2=0.01, ring_m=150.0)
    np.testing.assert_array_equal(out, labels)  # 0.0144 km2 >= 0.01: kept


def test_label_orphans_labels_a_small_island_not_a_land_patch():
    labels, land = _lake_scene()
    valid = labels > 0
    valid[90:100, 150:160] = True  # 100 px islet, no label from the blocks
    land[90:100, 150:160] = True
    labels[25:45, 35:55] = 0
    valid[30:40, 40:50] = True  # unlabelled patch inside the land
    out = label_orphans(labels, valid, land, 30.0, min_pixels=50, ring_m=150.0)
    assert (out[90:100, 150:160] == 2).all()
    assert (out[30:40, 40:50] == 0).all()


def test_label_orphans_skips_patches_under_min_pixels():
    labels, land = _lake_scene()
    valid = labels > 0
    valid[90:95, 150:155] = True  # 25 px
    land[90:95, 150:155] = True
    out = label_orphans(labels, valid, land, 30.0, min_pixels=50, ring_m=150.0)
    np.testing.assert_array_equal(out, labels)


def test_unlabel_land_joined_without_land_drops_every_large_piece():
    labels = np.zeros((3000, 3000), np.uint16)
    labels[:, :2000] = 1  # main, 3600 km2 at 30 m
    labels[:, 2100:2900] = 2  # 2160 km2: would get a surface of its own
    labels[10:20, 2950:2960] = 3  # small island
    out = unlabel_land_joined(labels, 30.0)
    assert (out[:, :2000] == 1).all()
    assert (out[:, 2100:2900] == 0).all()
    assert (out[10:20, 2950:2960] == 3).all()


def test_unlabel_land_joined_keeps_a_large_island():
    labels = np.zeros((3000, 3000), np.uint16)
    land = np.ones((3000, 3000), bool)
    labels[:, :1500] = 1  # main, 2025 km2
    labels[:, 1600:2000] = 2  # 540 km2, joined by land (decorrelation gap only)
    land[:, 2100:] = False  # lake
    labels[1000:1600, 2400:2800] = 3  # 216 km2 island in the lake
    land[1000:1600, 2400:2800] = True
    out = unlabel_land_joined(labels, 30.0, land=land)
    assert (out[:, 1600:2000] == 0).all()
    assert (out[1000:1600, 2400:2800] == 3).all()
    assert (out[:, :1500] == 1).all()


def test_filters_need_the_water_mask(tmp_path):
    import h5py
    import pytest

    from venti.research.land_pieces import land_pieces_from_products

    p = tmp_path / "F00001.nc"
    with h5py.File(p, "w") as f:
        f["x"] = np.arange(60) * 30.0
        f["y"] = np.arange(60)[::-1] * 30.0
        f["temporal_coherence"] = np.ones((60, 60), np.float32)
    with pytest.raises(ValueError, match="water_mask"):
        land_pieces_from_products([p], islands=True)
