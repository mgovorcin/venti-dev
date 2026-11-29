# SPDX-FileCopyrightText: 2025-2026 opera-adt
# SPDX-License-Identifier: BSD-3-Clause
# Part of Venti, https://github.com/opera-adt/Venti (BSD-3-Clause, see LICENSE).
r"""Fast-moving areas of a calibrated velocity, as a per-frame fit mask.

A subsidence bowl or an unwrapping patch joined to the mainland bends the
calibration surface around it when no hand-drawn deformation polygon covers
it. The NA VLM baseline (disp2vlm_validation ``studies/island_pass.py``,
owner 2026-11-12) finds them on the frame's calibrated velocity residual
(calibrated LOS velocity minus the GNSS LOS rate) and leaves them out of the
fit. They are calibrated, never fitted: remove-restore keeps them in the
product.

- `fast_areas`: pixels whose median-filtered residual is `fast_min` or more
  off zero, in patches of at least `min_km2`, grown by `buffer_m`.
- `mixed_sign_areas`: the fast areas that look like unwrapping errors, not
  ground motion: real deformation is one-signed, while an unwrapping area in
  incoherent land (the Everglades, F12638) has strong positive and negative
  blobs side by side (owner option A, 2026-11-12: flagged, not blanked here).

Codes follow the study: 0 fitted, 2 one-signed fast area, 3 mixed-sign
(unwrapping) area. The mask is delivered as cal-disp ``fit_mask_file``
(uint8, 1 = fitted), so nothing in `venti.calibration` changes.

    venti-fast-areas RESIDUAL.tif --like F12638_land_pieces.tif \
        --out F12638_fit_mask.tif [--codes-out F12638_fast_codes.tif] \
        [--previous F12638_stable.tif]

Thresholds are in the units of the residual: the defaults are mm/yr.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

__all__ = [
    "FAST",
    "MIXED",
    "fast_area_codes",
    "fast_areas",
    "fit_mask_from_codes",
    "mixed_sign_areas",
]

logger = logging.getLogger(__name__)

FAST = 2  #: code of a one-signed fast area
MIXED = 3  #: code of a mixed-sign (unwrapping) fast area


def _smoothed(residual: np.ndarray, valid: np.ndarray, size: int) -> np.ndarray:
    return ndimage.median_filter(
        np.where(valid, np.nan_to_num(np.asarray(residual, dtype=np.float64)), 0.0),
        size=size,
    )


def fast_areas(
    residual: np.ndarray,
    valid: np.ndarray,
    pixel_m: float,
    *,
    fast_min: float = 10.0,
    min_km2: float = 25.0,
    buffer_m: float = 3000.0,
    median_size: int = 5,
) -> np.ndarray:
    """Find the fast-moving areas of a calibrated residual.

    Parameters
    ----------
    residual : np.ndarray
        Calibrated LOS velocity minus the GNSS LOS rate (NaN where invalid).
    valid : np.ndarray
        Pixels that take part.
    pixel_m : float
        Pixel size in meters.
    fast_min : float
        Threshold on the median-filtered residual, in its units.
    min_km2 : float
        Smaller patches are left to the robust fit weights.
    buffer_m : float
        Margin around a patch also left out of the fit.
    median_size : int
        Median-filter size in pixels (5 at 300 m in the study).

    Returns
    -------
    np.ndarray
        True on a fast area (inside `valid`).

    """
    valid = np.asarray(valid, dtype=bool)
    hot = valid & (np.abs(_smoothed(residual, valid, median_size)) >= fast_min)
    labels, n = ndimage.label(hot)
    if n == 0:
        return np.zeros(valid.shape, dtype=bool)
    size = ndimage.sum(hot, labels, np.arange(1, n + 1))
    px_km2 = (pixel_m / 1000.0) ** 2
    keep = np.isin(labels, np.flatnonzero(size * px_km2 >= min_km2) + 1)
    if not keep.any():
        return keep
    grow = max(1, round(buffer_m / pixel_m))
    return ndimage.binary_dilation(keep, iterations=grow) & valid


def mixed_sign_areas(
    residual: np.ndarray,
    fast: np.ndarray,
    valid: np.ndarray,
    *,
    fast_min: float = 10.0,
    mixed_share: float = 0.2,
    median_size: int = 5,
) -> np.ndarray:
    """Return the connected fast areas whose minority sign holds `mixed_share` of them.

    Only pixels at `fast_min` or beyond (median-filtered) count toward each
    sign.
    """
    fast = np.asarray(fast, dtype=bool)
    out = np.zeros(fast.shape, dtype=bool)
    labels, n = ndimage.label(fast)
    if n == 0:
        return out
    sm = _smoothed(residual, np.asarray(valid, dtype=bool), median_size)
    idx = np.arange(1, n + 1)
    pos = ndimage.sum(valid & (sm >= fast_min), labels, idx)
    neg = ndimage.sum(valid & (sm <= -fast_min), labels, idx)
    share = np.minimum(pos, neg) / np.maximum(pos + neg, 1)
    return np.isin(labels, idx[share >= mixed_share])


def fast_area_codes(
    residual: np.ndarray,
    valid: np.ndarray,
    pixel_m: float,
    *,
    fast_min: float = 10.0,
    min_km2: float = 25.0,
    buffer_m: float = 3000.0,
    mixed_share: float = 0.2,
    median_size: int = 5,
) -> np.ndarray:
    """Return uint8 codes: 0 fitted, `FAST` one-signed area, `MIXED` unwrapping area."""
    fast = fast_areas(
        residual, valid, pixel_m, fast_min=fast_min, min_km2=min_km2,
        buffer_m=buffer_m, median_size=median_size,
    )  # fmt: skip
    codes = np.where(fast, FAST, 0).astype(np.uint8)
    mixed = mixed_sign_areas(
        residual, fast, valid, fast_min=fast_min, mixed_share=mixed_share,
        median_size=median_size,
    )  # fmt: skip
    codes[mixed] = MIXED
    logger.info(
        "fast areas: %.2f%% one-signed, %.2f%% mixed-sign of the grid",
        100.0 * float((codes == FAST).mean()),
        100.0 * float((codes == MIXED).mean()),
    )
    return codes


def fit_mask_from_codes(
    codes: np.ndarray, previous: np.ndarray | None = None
) -> np.ndarray:
    """Stable-pixel mask (True = fitted): no fast area, and fitted in `previous`."""
    fitted = np.asarray(codes) == 0
    if previous is not None:
        fitted &= np.asarray(previous, dtype=bool)
    return fitted


def _read_like(path: Path, like) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    out = np.zeros((like.height, like.width), np.uint8)
    with rasterio.open(path) as src:
        reproject(
            (src.read(1) > 0).astype(np.uint8), out, src_transform=src.transform,
            src_crs=src.crs, dst_transform=like.transform, dst_crs=like.crs,
            resampling=Resampling.nearest,
        )  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: ``venti-fast-areas RESIDUAL.tif --like GRID.tif --out MASK.tif``."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    ap = argparse.ArgumentParser(prog="venti-fast-areas", description=__doc__)
    ap.add_argument(
        "residual", type=Path, help="calibrated velocity minus GNSS (mm/yr)"
    )
    ap.add_argument("--like", type=Path, required=True, help="GeoTIFF on the DISP grid")
    ap.add_argument(
        "--out", type=Path, required=True, help="uint8 fit mask, 1 = fitted"
    )
    ap.add_argument("--codes-out", type=Path, help="uint8 codes on the residual grid")
    ap.add_argument("--previous", type=Path, help="an earlier fit mask to keep")
    ap.add_argument("--fast-min", type=float, default=10.0)
    ap.add_argument("--min-km2", type=float, default=25.0)
    ap.add_argument("--buffer-m", type=float, default=3000.0)
    ap.add_argument("--mixed-share", type=float, default=0.2)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with rasterio.open(a.residual) as src:
        if not src.crs.is_projected:
            msg = f"{a.residual}: the residual must be on a projected grid"
            raise ValueError(msg)
        residual = src.read(1).astype(np.float64)
        if src.nodata is not None:
            residual[residual == src.nodata] = np.nan
        profile, r_transform, r_crs = src.profile, src.transform, src.crs
    codes = fast_area_codes(
        residual, np.isfinite(residual), abs(r_transform.a), fast_min=a.fast_min,
        min_km2=a.min_km2, buffer_m=a.buffer_m, mixed_share=a.mixed_share,
    )  # fmt: skip
    if a.codes_out:
        profile.update(dtype="uint8", nodata=None, count=1, compress="deflate")
        with rasterio.open(a.codes_out, "w", **profile) as dst:
            dst.write(codes, 1)
    with rasterio.open(a.like) as like:
        on_grid = np.zeros((like.height, like.width), np.uint8)
        reproject(
            codes, on_grid, src_transform=r_transform, src_crs=r_crs,
            dst_transform=like.transform, dst_crs=like.crs,
            resampling=Resampling.nearest,
        )  # fmt: skip
        previous = _read_like(a.previous, like) if a.previous else None
        fitted = fit_mask_from_codes(on_grid, previous)
        out = like.profile.copy()
    out.update(dtype="uint8", nodata=None, count=1, compress="deflate", predictor=1)
    with rasterio.open(a.out, "w", **out) as dst:
        dst.write(fitted.astype(np.uint8), 1)
    logger.info(
        "%s: %.2f%% of the grid left out of the fit", a.out, 100 * (1 - fitted.mean())
    )


if __name__ == "__main__":  # pragma: no cover
    main()
