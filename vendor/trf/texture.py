#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Terrain texture measures derived from gradient entropy.

Implements *delentropy* — the Shannon entropy of the 2D joint histogram
of gradient components (∂z/∂x, ∂z/∂y), called the *deldensity* — as a
global scalar texture measure for a DEM, or as a spatial raster of local
entropy values when a neighbourhood radius is supplied.

Reference: Larkin, K.G. (2016). Reflections on Shannon Information:
In search of a natural information-entropy for images. arXiv:1609.01117.
Bib key: ``Larkin2016``.
"""

import numpy as np
from scipy.ndimage import uniform_filter

__all__ = ["delentropy", "surprise_map"]


def _deldensity(
    gradient: tuple[np.ndarray, np.ndarray],
    bins: int,
    clip_percentile: float,
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute tau, bin index arrays, and normalized deldensity.

    :param gradient: ``(q, p)`` gradient tuple per ADR 003.
    :param bins: Number of histogram bins per axis.
    :param clip_percentile: Percentile of ``|gradient|`` for the symmetric
        bin range ``[-tau, tau]``.
    :returns: ``(tau, q_bins, p_bins, probs)`` where *q_bins* and *p_bins*
        are ``(H, W)`` int32 arrays and *probs* is a ``(bins, bins)`` float64
        normalized histogram.  All three arrays are ``None`` when *tau* is 0
        (all-zero gradients) or the histogram is empty.
    """
    q, p = gradient
    tau = float(np.percentile(np.abs([q, p]), clip_percentile))
    if tau == 0.0:
        return tau, None, None, None

    def _quantize(component: np.ndarray) -> np.ndarray:
        scaled = (component + tau) / (2.0 * tau)  # → [0, 1]
        idx = np.floor(scaled * bins).astype(np.int32)
        return np.clip(idx, 0, bins - 1)

    q_bins = _quantize(q)
    p_bins = _quantize(p)
    counts, _, _ = np.histogram2d(
        q_bins.ravel(),
        p_bins.ravel(),
        bins=bins,
        range=[[-0.5, bins - 0.5], [-0.5, bins - 0.5]],
    )
    total = counts.sum()
    if total == 0:
        return tau, q_bins, p_bins, None
    probs = counts / total
    return tau, q_bins, p_bins, probs


def delentropy(
    gradient: tuple[np.ndarray, np.ndarray],
    bins: int = 16,
    clip_percentile: float = 99.0,
    radius: int | None = None,
    mode: str = "reflect",
) -> float | np.ndarray:
    """Compute delentropy of a DEM gradient field.

    Without *radius* (global mode), returns the Shannon entropy of the 2D
    joint histogram of gradient components (deldensity) for the entire input
    as a Python ``float``.  This is the Phase 1 behaviour and is unchanged.

    With *radius* (windowed mode), returns a same-shape ``float64`` raster
    where each pixel value is the delentropy of the local neighbourhood of
    side ``2*radius + 1`` pixels.

    :param gradient: ``(q, p)`` tuple where ``q = ∂z/∂y`` and
        ``p = ∂z/∂x``, as returned by ``Terrain.gradient`` or any
        ADR 003-conforming operator.
    :param bins: Number of histogram bins per gradient axis.  Total
        deldensity cells = ``bins ** 2``.  Must be ≥ 2.  Default 16.
    :param clip_percentile: Percentile of ``|gradient|`` used to set
        the symmetric bin range ``[-tau, tau]``.  Must be in ``(0, 100]``.
        Default 99.0.  Use 100 to disable clipping.
    :param radius: Neighbourhood radius in pixels.  When ``None`` (default)
        the global scalar is returned.  When a positive integer the windowed
        raster is returned.  Must be ≥ 1 when not ``None``.
    :param mode: Border padding mode passed to ``scipy.ndimage.uniform_filter``.
        Only used in windowed mode.  Default ``'reflect'``.
    :returns: Global mode: delentropy in bits as a Python ``float``, range
        ``[0.0, 2 * log2(bins)]``.  Windowed mode: ``np.ndarray`` of shape
        ``(H, W)``, dtype ``float64``, values in ``[0.0, 2 * log2(bins)]``.
    :raises ValueError: If ``bins < 2``, ``clip_percentile`` not in
        ``(0, 100]``, or ``radius`` is not ``None`` and ``radius < 1``.
    """
    if bins < 2:
        raise ValueError(f"bins must be ≥ 2; got {bins}")
    if not (0 < clip_percentile <= 100):
        raise ValueError(f"clip_percentile must be in (0, 100]; got {clip_percentile}")
    if radius is not None and radius < 1:
        raise ValueError(f"radius must be ≥ 1; got {radius}")

    if radius is None:
        # --- Global mode — uses shared _deldensity helper ---
        tau, _q_bins, _p_bins, probs = _deldensity(gradient, bins, clip_percentile)
        if tau == 0.0 or probs is None:
            return 0.0
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    else:
        # --- Windowed mode (Phase 2) ---
        q, p = gradient
        shape = q.shape

        tau = float(np.percentile(np.abs([q, p]), clip_percentile))
        if tau == 0.0:
            return np.zeros(shape, dtype=np.float64)

        def _quantize(component: np.ndarray) -> np.ndarray:
            scaled = (component + tau) / (2.0 * tau)
            idx = np.floor(scaled * bins).astype(np.int32)
            return np.clip(idx, 0, bins - 1)

        q_bins = _quantize(q)
        p_bins = _quantize(p)

        window = 2 * radius + 1
        _log2e = 1.0 / np.log(2)

        # Pre-allocate all working buffers — no per-iteration heap allocation.
        mask_q = np.empty(shape, dtype=bool)
        mask_p = np.empty(shape, dtype=bool)
        mask_and = np.empty(shape, dtype=bool)
        mask_f = np.empty(shape, dtype=np.float32)
        prob = np.empty(shape, dtype=np.float32)
        term = np.empty(shape, dtype=np.float64)
        entropy = np.zeros(shape, dtype=np.float64)

        for bq in range(bins):
            np.equal(q_bins, bq, out=mask_q)
            for bp in range(bins):
                np.equal(p_bins, bp, out=mask_p)
                np.logical_and(mask_q, mask_p, out=mask_and)
                np.copyto(mask_f, mask_and)
                uniform_filter(mask_f, size=window, mode=mode, output=prob)
                with np.errstate(divide="ignore", invalid="ignore"):
                    np.log(prob, out=term)
                np.multiply(prob, term, out=term)
                np.nan_to_num(term, nan=0.0, copy=False)
                term *= -_log2e
                entropy += term

        return entropy


def surprise_map(
    gradient: tuple[np.ndarray, np.ndarray],
    bins: int = 16,
    clip_percentile: float = 99.0,
) -> np.ndarray:
    """Compute the per-pixel gradient self-information (surprise map).

    Assigns each pixel the Shannon self-information ``-log₂(p_bin)`` of
    the global gradient histogram bin its gradient falls into.  High values
    indicate gradient directions that are globally rare in this DEM; zero
    indicates a direction shared by all pixels.

    Key property: ``surprise_map(gradient).mean() == delentropy(gradient)``
    — the global scalar delentropy equals the spatial mean of the surprise map.

    :param gradient: ``(q, p)`` tuple where ``q = ∂z/∂y`` and
        ``p = ∂z/∂x``, as returned by ``Terrain.gradient`` or any
        ADR 003-conforming operator.
    :param bins: Number of histogram bins per gradient axis.  Must be ≥ 2.
        Default 16.
    :param clip_percentile: Percentile of ``|gradient|`` for the symmetric
        bin range ``[-tau, tau]``.  Must be in ``(0, 100]``.  Default 99.0.
    :returns: ``np.ndarray`` of shape ``(H, W)``, dtype ``float64``,
        values ≥ 0.
    :raises ValueError: If ``bins < 2`` or ``clip_percentile`` not in
        ``(0, 100]``.
    """
    if bins < 2:
        raise ValueError(f"bins must be ≥ 2; got {bins}")
    if not (0 < clip_percentile <= 100):
        raise ValueError(f"clip_percentile must be in (0, 100]; got {clip_percentile}")

    q, _ = gradient
    tau, q_bins, p_bins, probs = _deldensity(gradient, bins, clip_percentile)
    if tau == 0.0 or probs is None:
        return np.zeros(q.shape, dtype=np.float64)

    # Assign each pixel -log2(p_bin) — the self-information of its gradient bin.
    return -np.log2(probs[q_bins, p_bins])
