# SPDX-FileCopyrightText: 2025-2026 opera-adt
# SPDX-License-Identifier: BSD-3-Clause
# Part of Venti, https://github.com/opera-adt/Venti (BSD-3-Clause, see LICENSE).
"""Build a per-frame land-piece label map for breaklines (``surface.regions='pieces'``).

A per-pair calibration surface blurs a step between land pieces separated by
water (an unwrapping offset or disconnected components) up to ~20 km into
both (Gulf/East campaign: a 92 mm/yr LOS step in F28220). Each large piece of
a fixed map gets a surface of its own instead. The map is built once per
frame from the whole stack, so every pair of the frame uses the same pieces.

Recipe (the per-pair trade study, cal-vlm-batch gulf_east validate): pixels
that are land in the ``water_mask`` layer and have a stack-mean temporal
coherence of at least `--min-coherence`; blocks of `--factor` x `--factor`
pixels (the fit grid) more than half valid; gaps narrower than about twice
`--close-iterations` blocks bridged **over land only** (a block that is mostly
water in the ``water_mask`` layer is never bridged, so a channel a few hundred
meters wide still separates two pieces); connected pieces labelled
(`venti.unwrap.regions.segment_regions`). The labels are written at full
resolution on the frame's DISP grid.

Three optional filters come from the North America campaign (cal-vlm-batch
``campaigns/na_lakes``, 2026-11-16/17), where the island pass
(``surface.small_pieces='offset'``) must move islands only:

- `islands_only`: a small piece keeps its label only when water surrounds it.
  A land-locked fragment (cut off by decorrelation, not water) is unlabelled
  and stays in the frame fit.
- `label_orphans`: islands too small for a fit-grid block get a label.
- `unlabel_land_joined`: a large piece joined to the rest by land, not
  water, is unlabelled, so it is not given a surface of its own (inland
  frames, the Upper Peninsula in F12653).

    venti-land-pieces DISP_DIR/*.nc --out F28220_land_pieces.tif
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..unwrap.regions import segment_regions
from .fit_mask import mean_coherence

__all__ = [
    "islands_only",
    "label_orphans",
    "land_piece_labels",
    "land_pieces_from_products",
    "unlabel_land_joined",
    "write_land_pieces",
]

logger = logging.getLogger(__name__)


def _majority_blocks(mask: np.ndarray, factor: int) -> np.ndarray:
    h, w = mask.shape[0] // factor, mask.shape[1] // factor
    return (
        mask[: h * factor, : w * factor].reshape(h, factor, w, factor).mean(axis=(1, 3))
        > 0.5
    )


def land_piece_labels(
    valid: np.ndarray,
    *,
    land: np.ndarray | None = None,
    factor: int = 6,
    close_iterations: int = 8,
    min_region_area: int = 50,
) -> np.ndarray:
    """Label the land pieces of a full-resolution mask (0 = no piece).

    Parameters
    ----------
    valid : np.ndarray
        Pixels that carry data (land with enough coherence).
    land : np.ndarray, optional
        True on land, with or without data. Gaps are then bridged over land
        only: a water block never joins two pieces. Without it every gap
        narrower than about twice `close_iterations` blocks is bridged.
    factor : int
        Fit-grid block size in pixels.
    close_iterations : int
        Closing iterations on the block grid.
    min_region_area : int
        Pieces smaller than this many blocks are dropped.

    Returns
    -------
    np.ndarray
        uint16 labels at full resolution.

    """
    valid = np.asarray(valid, dtype=bool)
    h, w = valid.shape[0] // factor, valid.shape[1] // factor
    blocks = _majority_blocks(valid, factor)
    bridged = ndimage.binary_closing(
        blocks, np.ones((3, 3), bool), iterations=close_iterations
    )
    if land is not None:
        # water keeps pieces apart, however narrow the channel
        bridged &= _majority_blocks(np.asarray(land, dtype=bool), factor) | blocks
    labels_ds = segment_regions(
        bridged, erosion_iterations=1, min_region_area=min_region_area
    )
    labels = np.zeros(valid.shape, dtype=np.uint16)
    labels[: h * factor, : w * factor] = np.repeat(
        np.repeat(labels_ds, factor, axis=0), factor, axis=1
    )
    return labels


def _water_share(mask: np.ndarray, land: np.ndarray, iterations: int) -> float:
    """Share of water in a ring `iterations` pixels wide around `mask` (NaN: none)."""
    ring = ndimage.binary_dilation(
        mask, iterations=iterations
    ) & ~ndimage.binary_dilation(mask, iterations=1)
    return float((~land[ring]).mean()) if ring.any() else float("nan")


def _window(sl: tuple[slice, ...], pad: int) -> tuple[slice, ...]:
    return tuple(slice(max(0, s.start - pad), s.stop + pad) for s in sl)


def islands_only(
    labels: np.ndarray,
    land: np.ndarray,
    pixel_m: float,
    *,
    piece_min_km2: float = 97.0,
    water_min: float = 0.5,
    ring_m: float = 900.0,
) -> np.ndarray:
    """Unlabel small pieces whose surroundings are mostly land.

    Parameters
    ----------
    labels : np.ndarray
        Land-piece labels (0 = no piece); the largest piece is the main one.
    land : np.ndarray
        True on land, with or without data (the DISP ``water_mask``).
    pixel_m : float
        Pixel size of `labels` in meters.
    piece_min_km2 : float
        Pieces at least this large are left alone (the breakline size:
        ``surface.piece_min_pixels`` 3000 at the 180 m fit grid is ~97 km^2).
    water_min : float
        Share of water a ring around a small piece needs for it to be an
        island.
    ring_m : float
        Ring width in meters.

    Returns
    -------
    np.ndarray
        The labels, land-locked small pieces set to 0.

    """
    labels = np.asarray(labels)
    land = np.asarray(land, dtype=bool)
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if ids.size == 0:
        return labels.copy()
    main = ids[counts.argmax()]
    limit = piece_min_km2 * 1e6 / pixel_m**2
    it = max(1, round(ring_m / pixel_m))
    out = labels.copy()
    slices = ndimage.find_objects(labels)
    dropped = 0
    for k, n in zip(ids, counts, strict=True):
        if k == main or n >= limit:
            continue
        s = _window(slices[k - 1], it + 1)
        m = labels[s] == k
        if not _water_share(m, land[s], it) >= water_min:
            out[s][m] = 0
            dropped += 1
    logger.info("islands_only: %d land-locked small pieces unlabelled", dropped)
    return out


def label_orphans(
    labels: np.ndarray,
    valid: np.ndarray,
    land: np.ndarray,
    pixel_m: float,
    *,
    water_min: float = 0.5,
    min_pixels: int = 50,
    ring_m: float = 900.0,
) -> np.ndarray:
    """Label islands too small for the fit-grid blocks of `land_piece_labels`.

    Each 8-connected patch of `valid` but unlabelled pixels, of at least
    `min_pixels`, gets a new label when water makes up at least `water_min`
    of a ring `ring_m` wide around it. Patches inside land stay unlabelled.
    """
    labels = np.asarray(labels)
    land = np.asarray(land, dtype=bool)
    patches, n = ndimage.label(
        np.asarray(valid, dtype=bool) & (labels == 0), structure=np.ones((3, 3), bool)
    )
    out = labels.astype(np.uint32 if labels.max() + n >= 2**16 else labels.dtype)
    if n == 0:
        return out
    sizes = np.bincount(patches.ravel())
    it = max(1, round(ring_m / pixel_m))
    nxt = int(labels.max()) + 1
    for k, sl in enumerate(ndimage.find_objects(patches), start=1):
        if sl is None or sizes[k] < min_pixels:
            continue
        s = _window(sl, it + 1)
        m = patches[s] == k
        if _water_share(m, land[s], it) >= water_min:
            out[s][m] = nxt
            nxt += 1
    logger.info("label_orphans: %d islands labelled", nxt - int(labels.max()) - 1)
    return out


def unlabel_land_joined(
    labels: np.ndarray,
    pixel_m: float,
    *,
    land: np.ndarray | None = None,
    piece_min_km2: float = 97.0,
    water_min: float = 0.5,
    ring_m: float = 3000.0,
) -> np.ndarray:
    """Unlabel large non-main pieces that are joined to the rest by land.

    With ``surface.regions='pieces'`` a piece of at least `piece_min_km2`
    gets a surface of its own; unlabelled it stays in the frame fit. A large
    piece that water surrounds (at least `water_min` of a ring `ring_m` wide,
    by `land`) is an island and keeps its label. Without `land` every large
    non-main piece is unlabelled. The ring is judged on a ~300 m grid.
    """
    labels = np.asarray(labels)
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if ids.size == 0:
        return labels.copy()
    main = ids[counts.argmax()]
    limit = piece_min_km2 * 1e6 / pixel_m**2
    big = [int(k) for k, n in zip(ids, counts, strict=True) if k != main and n >= limit]
    if land is not None and big:
        f = max(1, round(300.0 / pixel_m))
        lab_c, land_c = labels[::f, ::f], np.asarray(land, dtype=bool)[::f, ::f]
        it = max(1, round(ring_m / (pixel_m * f)))
        big = [k for k in big if not _water_share(lab_c == k, land_c, it) >= water_min]
    out = labels.copy()
    out[np.isin(out, big)] = 0
    logger.info("unlabel_land_joined: %d large pieces unlabelled", len(big))
    return out


def land_pieces_from_products(
    paths: Sequence[Path | str],
    *,
    min_coherence: float = 0.5,
    factor: int = 6,
    close_iterations: int = 8,
    islands: bool = False,
    orphans: bool = False,
    no_breaklines: bool = False,
) -> np.ndarray:
    """Label map from the stack-mean coherence and the land mask of the DISP `paths`.

    `islands`, `orphans` and `no_breaklines` apply `islands_only`,
    `label_orphans` and `unlabel_land_joined` (in that order); they need the
    ``water_mask`` layer.
    """
    import h5py

    coherence = mean_coherence(paths)
    valid = np.nan_to_num(coherence, nan=0.0) >= min_coherence
    land = None
    with h5py.File(paths[0], "r") as f:
        x = f["x"][()]
        pixel_m = float(abs(x[1] - x[0]))
        if "water_mask" in f:
            land = np.asarray(f["water_mask"][()], dtype=bool)
            valid &= land
    labels = land_piece_labels(
        valid, land=land, factor=factor, close_iterations=close_iterations
    )
    if (islands or orphans or no_breaklines) and land is None:
        msg = "islands/orphans/no_breaklines need the water_mask layer"
        raise ValueError(msg)
    if islands:
        labels = islands_only(labels, land, pixel_m)
    if orphans:
        labels = label_orphans(labels, valid, land, pixel_m)
    if no_breaklines:
        labels = unlabel_land_joined(labels, pixel_m, land=land)
    return labels


def write_land_pieces(
    path: Path | str, labels: np.ndarray, product: Path | str
) -> Path:
    """Write `labels` as a uint16 GeoTIFF on the grid of the DISP `product`."""
    import h5py
    import rasterio
    from affine import Affine

    with h5py.File(product, "r") as f:
        x, y = f["x"][()], f["y"][()]
        wkt = f["spatial_ref"].attrs["crs_wkt"]
    wkt = wkt.decode() if isinstance(wkt, bytes) else str(wkt)
    if labels.shape != (y.size, x.size):
        msg = f"labels shape {labels.shape} != product grid {(y.size, x.size)}"
        raise ValueError(msg)
    dx, dy = float(x[1] - x[0]), float(y[0] - y[1])
    transform = Affine(dx, 0.0, x[0] - dx / 2, 0.0, -dy, y[0] + dy / 2)
    path = Path(path)
    with rasterio.open(
        path, "w", driver="GTiff", height=labels.shape[0], width=labels.shape[1],
        count=1, dtype="uint16", nodata=0, crs=wkt, transform=transform,
        compress="deflate", predictor=2, tiled=True,
    ) as dst:  # fmt: skip
        dst.write(labels.astype(np.uint16), 1)
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI: ``venti-land-pieces PRODUCTS... --out PIECES.tif``."""
    ap = argparse.ArgumentParser(prog="venti-land-pieces", description=__doc__)
    ap.add_argument("products", nargs="+", type=Path, help="DISP-S1 products")
    ap.add_argument("--min-coherence", type=float, default=0.5)
    ap.add_argument(
        "--factor",
        type=int,
        default=6,
        help="fit-grid block size (calibration downsample_factor)",
    )
    ap.add_argument("--close-iterations", type=int, default=8)
    ap.add_argument(
        "--islands-only",
        action="store_true",
        help=(
            "unlabel small pieces that land surrounds (island pass moves islands only)"
        ),
    )
    ap.add_argument(
        "--label-orphans",
        action="store_true",
        help="label islands too small for a fit-grid block",
    )
    ap.add_argument(
        "--no-breaklines",
        action="store_true",
        help="unlabel large pieces joined by land (no surface of their own)",
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    products = sorted(a.products)
    labels = land_pieces_from_products(
        products,
        min_coherence=a.min_coherence,
        factor=a.factor,
        close_iterations=a.close_iterations,
        islands=a.islands_only,
        orphans=a.label_orphans,
        no_breaklines=a.no_breaklines,
    )
    write_land_pieces(a.out, labels, products[0])
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    sizes = sorted((counts // a.factor**2).tolist(), reverse=True)[:10]
    logger.info(
        "%s: %d products, %d pieces, sizes in fit cells %s",
        a.out, len(products), ids.size, sizes,
    )  # fmt: skip


if __name__ == "__main__":  # pragma: no cover
    main()
