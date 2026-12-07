#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Implementations using matrix convolutions."""

import numpy as np
from scipy.signal import convolve2d

from . import kernels


def _apply(dem: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    Apply a correlation kernel using convolution semantics.

    All gradient kernels below are defined as correlation kernels: the weight at
    position [row, col] corresponds to the neighbor at that compass position
    (row 0 = north, col 0 = west). The semantics of a convolution requires that
    this matrix be "flipped".  We pass them to convolve2d via np.rot90(..., 2)
    to undo its internal 180-degree flip.
    """
    return convolve2d(dem, np.rot90(k, 2), mode="same", boundary="symm")


def _SIMPLED(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Simple Difference (SIMPLED)

    This is a first order finite difference.  Uses a "backward" finite difference, comparing
    the target cell against the cell "before" it in the sequence.

    """
    k_p = np.array(
        [
            [0, 0, 0],
            [-1, 1, 0],
            [0, 0, 0],
        ],
    )
    k_q = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
        ]
    )
    p = _apply(dem, k_p) / dx
    q = _apply(dem, k_q) / -dy
    return (q, p)


def _N4(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N4 - Four Neighbors. Also called "2FD".

    Second order finite difference (Rook's Case). This is a "central" finite difference.

    Fleming and Hoffer, 1979; Ritter, 1987; Zevenbergen and Thorne (1987); O'Neill & Mark (1987)
    """
    k_p = np.array(
        [
            [0, 0, 0],
            [-1, 0, 1],
            [0, 0, 0],
        ]
    )
    k_q = np.array(
        [
            [0, 1, 0],
            [0, 0, 0],
            [0, -1, 0],
        ]
    )
    p = _apply(dem, k_p) / (2 * dx)
    q = _apply(dem, k_q) / (2 * -dy)
    return (q, p)


def _FFD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """FFD - Finite Frame Difference."""
    k_p = np.array(
        [
            [-1, 0, 1],
            [0, 0, 0],
            [-1, 0, 1],
        ]
    )
    k_q = np.array(
        [
            [1, 0, 1],
            [0, 0, 0],
            [-1, 0, -1],
        ]
    )
    p = _apply(dem, k_p) / (4 * dx)
    q = _apply(dem, k_q) / (4 * -dy)
    return (q, p)


def _3FDWRD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N8R - 8 neighbors, weighted. Third order finite difference weighted by reciprocal distance.

    Unwin, D., 1981. Introductory Spatial Analysis. Methuen, London and New York, 12, 819-820.
    """
    r = np.sqrt(2)
    k_p = np.array(
        [
            [-1, 0, 1],
            [-r, 0, r],
            [-1, 0, 1],
        ]
    )
    k_q = np.array(
        [
            [1, r, 1],
            [0, 0, 0],
            [-1, -r, -1],
        ]
    )
    p = _apply(dem, k_p) / ((4 + 2 * r) * dx)
    q = _apply(dem, k_q) / ((4 + 2 * r) * -dy)
    return (q, p)


def _3FD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N8E - 8 neighbors, even weighting. "Queen's case": Third order finite difference.

    Wood, 1996; Horn, 1981; Heerdegen and Beran, 1982
    """
    k_p = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    k_q = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
    p = _apply(dem, k_p) / (6 * dx)
    q = _apply(dem, k_q) / (6 * -dy)
    return (q, p)


def _SOBEL(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Obtain gradient using a Sobel Filter.

    This is also known as "N82 - 8 neighbors, weighted." It is a third order finite difference
    weighted by reciprocal of squared distance differential weights (Horn, 1981); Sobel operator
    (Richards, 1986).

    This is the method Esri uses for computing gradients (and from gradients, slope and aspect).
    """
    k_p = np.array(
        [
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ]
    )
    k_q = np.array(
        [
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1],
        ]
    )
    p = _apply(dem, k_p) / (8 * dx)
    q = _apply(dem, k_q) / (8 * -dy)
    return (q, p)


gradient = _SOBEL


def hessian(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Hessian of a 2-D elevation array using ZT 3x3 convolution kernels.

    :param dem: 2-D elevation array.
    :param dy: Row spacing (negative in standard GIS rasters).
    :param dx: Column spacing.
    :returns: Tuple ``(zxx, zyy, zxy)`` — second partial derivatives, each with the same shape as ``dem``.
    """
    k_zxx = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=dem.dtype)
    k_zyy = np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=dem.dtype)
    k_zxy = np.array([[-1, 0, 1], [0, 0, 0], [1, 0, -1]], dtype=dem.dtype)
    zxx = _apply(dem, k_zxx) / dx**2
    zyy = _apply(dem, k_zyy) / dy**2
    zxy = _apply(dem, k_zxy) / (4 * abs(dx) * abs(dy))
    return (zxx, zyy, zxy)


def laplacian(dem: np.ndarray, dy: float = 1, dx: float = 1) -> np.ndarray:
    """
    Finite-difference Laplacian via convolution kernels.

    Uses the isotropic 9-point Mehrstellen stencil when pixels are square;
    falls back to separable 5-point stencil otherwise.

    :param dem: 2-D elevation array.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :returns: Laplacian array, same shape as *dem*.
    """
    h = (abs(dx) + abs(dy)) / 2.0
    if np.isclose(abs(dx), abs(dy), rtol=1e-3):
        # 9-point Mehrstellen (Collatz) stencil — isotropic to O(h²)
        k = np.array(
            [
                [1, 4, 1],
                [4, -20, 4],
                [1, 4, 1],
            ],
            dtype=float,
        )
        return -convolve2d(dem, k, mode="same", boundary="symm") / (6 * h**2)
    # Anisotropic fallback: 5-point stencil (separable, so no single kernel)
    k_yy = np.array([[1], [-2], [1]], dtype=float)
    k_xx = np.array([[1, -2, 1]], dtype=float)
    # fmt: off
    return -(convolve2d(dem, k_yy, mode="same", boundary="symm") / (dy**2) +
             convolve2d(dem, k_xx, mode="same", boundary="symm") / (dx**2))
    # fmt: on


def selective_smooth(
    dem: np.ndarray,
    sigma: float,
    dy: float = 1.0,
    dx: float = 1.0,
    lo_pct: float = 5.0,
    hi_pct: float = 95.0,
) -> np.ndarray:
    """
    Curvature-aware selective smoothing.

    Applies Gaussian blur then blends with the original DEM using an alpha
    mask derived from the Laplacian magnitude of the blurred surface.  Where
    curvature is high the original detail is preserved; where curvature is
    low the smoothed surface is used.

    :param dem: Input elevation array.
    :param sigma: Gaussian blur width in the same physical units as *dx*/*dy*.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :param lo_pct: Lower percentile for normalising the alpha mask.
    :param hi_pct: Upper percentile for normalising the alpha mask.
    :returns: Selectively smoothed array, same shape as *dem*.
    """
    dem_blur = blur(dem, sigma=sigma, dy=dy, dx=dx)
    lap_mag = np.abs(laplacian(dem_blur, dy=dy, dx=dx))
    lo, hi = np.percentile(lap_mag, lo_pct), np.percentile(lap_mag, hi_pct)
    alpha = np.clip((lap_mag - lo) / (hi - lo), 0, 1)
    return alpha * dem + (1 - alpha) * dem_blur


def blur(dem: np.ndarray, sigma: float, dy: float = 1.0, dx: float = 1.0) -> np.ndarray:
    """
    Gaussian blur via 2D convolution.

    Supports anisotropic grids: *sigma* is specified in physical units
    and converted to pixel units independently for each axis.

    :param dem: Input array.
    :param sigma: Standard deviation of the Gaussian in the same units as
        *dx* and *dy*.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :returns: Smoothed array, same shape as *dem*.
    """
    sigma_px_x = sigma / abs(dx)
    sigma_px_y = sigma / abs(dy)
    # Kernel half-width: 3σ rounded up per axis, minimum 1 pixel
    rx = max(int(np.ceil(3 * sigma_px_x)), 1)
    ry = max(int(np.ceil(3 * sigma_px_y)), 1)
    ax_x = np.arange(-rx, rx + 1)
    ax_y = np.arange(-ry, ry + 1)
    x, y = np.meshgrid(ax_x, ax_y)
    k = np.exp(-0.5 * (x**2 / sigma_px_x**2 + y**2 / sigma_px_y**2))
    k /= k.sum()
    return convolve2d(dem, k, mode="same", boundary="symm")
