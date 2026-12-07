#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Implementations based on finite-difference using array views/windows."""

import numpy as np


def _slicing_strategy(arr: np.ndarray) -> tuple[np.ndarray, ...]:
    arr = np.pad(arr, 1, "edge")
    # adds a border; covers edge cases.  Will be trimmed in the slicing manipulations.

    # Create slices of the padded height array, shifted in each direction.
    NW = arr[0:-2, 0:-2]
    N = arr[0:-2, 1:-1]
    NE = arr[0:-2, 2:]

    W = arr[1:-1, 0:-2]
    C = arr[1:-1, 1:-1]
    E = arr[1:-1, 2:]

    SW = arr[2:, 0:-2]
    S = arr[2:, 1:-1]
    SE = arr[2:, 2:]

    #
    # +-------+-------+-------+
    # |       |       |       |
    # |  NW   |   N   |   NE  |
    # |       |       |       |
    # +-------+-------+-------+
    # |       |       |       |
    # |   W   |   C   |   E   |
    # |       |       |       |
    # +-------+-------+-------+
    # |       |       |       |
    # |   SW  |   S   |   SE  |
    # |       |       |       |
    # +-------+-------+-------+
    #
    # For a given cell at 'C', we can now compute differences among its neighbors by referring to the arrays
    # at each neighboring cell .  Subtracting E  from W , for example, yields an array where the cell values are the difference
    # between the west and east orthogonal cells for all cells in the array.

    # I'm using these different views into the array rather than convolutions, because it is marginally faster
    # than importing ndimage and using ndimage.convolve with the relevant kernels.  Slicing in this way also
    # avoids making copies of the DEM array.
    return (NW, N, NE, W, C, E, SW, S, SE)


# region Finite Difference Operators
# NOTE: dy is negative for north-up rasters (row 0 = north), because the geographic y-axis
# is inverted relative to numpy row order. This is an orientation fact, not a hemisphere fact
# (it holds in both hemispheres). See ADR 004.


def _SIMPLED(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Simple Difference (SIMPLED) - 4 neighbors, unweighted.

    First order finite difference.
    """
    (_, _, _, W, C, _, _, S, _) = _slicing_strategy(dem)
    p = (C - W) / dx
    q = (C - S) / -dy
    return (q, p)


def _N4(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N4 - Four Neighbors. Also called "2FD".

    This is a second order, finite difference (i.e. the Rook's Case).

    Fleming and Hoffer, 1979; Ritter, 1987; Zevenbergen and Thorne (1987); O'Neill & Mark (1987)
    """
    (_, N, _, W, _, E, _, S, _) = _slicing_strategy(dem)
    p = (E - W) / (2 * dx)
    q = (N - S) / (2 * -dy)
    return (q, p)


def _FFD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """FFD - Finite Frame Difference"""
    (NW, _, NE, _, _, _, SW, _, SE) = _slicing_strategy(dem)

    p = (NE + SE - NW - SW) / (4 * dx)
    q = (NW + NE - SW - SE) / (4 * -dy)

    return (q, p)


def _3FDWRD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N8R - 8 neighbors, weighted. Third order finite difference weighted by reciprocal  distance.

    Unwin, D., 1981. Introductory Spatial Analysis. Methuen, London and New York, 12, 819-820. Retrieved July 30, 2019

    """
    (NW, N, NE, W, _, E, SW, S, SE) = _slicing_strategy(dem)
    r = np.sqrt(2)
    p = ((NE + r * E + SE) - (NW + r * W + SW)) / ((4 + 2 * r) * dx)
    q = ((NW + r * N + NE) - (SW + r * S + SE)) / ((4 + 2 * r) * -dy)
    return (q, p)


def _3FD(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    N8E - 8 neighbors, even weighting. "Queen's case": Equivalent to fitting a second order trend surface.
          Identical weights. TAPES-G calls this "3FD" -- "Third order finite difference"
                 Wood, 1996 ; Horn, 1981; Heerdegen and Beran, 1982;
    """
    (NW, N, NE, W, _, E, SW, S, SE) = _slicing_strategy(dem)
    p = ((NE + E + SE) - (NW + W + SW)) / (6 * dx)
    q = ((NW + N + NE) - (SW + S + SE)) / (6 * -dy)
    return (q, p)


def _SOBEL(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Obtain gradient using a Sobel Filter.

    This is also known as "N82 - 8 neighbors, weighted." It is a third order finite difference
    weighted by reciprocal of squared distance differential weights (Horn, 1981); Sobel operator
    (Richards, 1986).

    This is the method Esri uses for computing gradients (and from gradients, slope and aspect).
    """
    (NW, N, NE, W, _, E, SW, S, SE) = _slicing_strategy(dem)

    p = ((NE + 2 * E + SE) - (NW + 2 * W + SW)) / (8 * dx)
    q = ((NW + 2 * N + NE) - (SW + 2 * S + SE)) / (8 * -dy)
    return (q, p)


gradient = _SOBEL


# region Other Operators
def laplacian(dem: np.ndarray, dy: float = 1, dx: float = 1) -> np.ndarray:
    """
    Finite-difference Laplacian.

    Uses the isotropic 9-point Mehrstellen stencil when pixels are square;
    falls back to the 5-point anisotropic stencil otherwise.

    :param dem: 2-D elevation array.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :returns: Laplacian array, same shape as *dem*.
    """
    h = (abs(dx) + abs(dy)) / 2.0
    if np.isclose(abs(dx), abs(dy), rtol=1e-3):
        # 9-point Mehrstellen (Collatz) stencil — isotropic to O(h²)
        (NW, N, NE, W, C, E, SW, S, SE) = _slicing_strategy(dem)
        return -(NW + NE + SW + SE + 4 * (N + S + E + W) - 20 * C) / (6 * h**2)
    # Anisotropic fallback: 5-point stencil
    (_, N, _, W, C, E, _, S, _) = _slicing_strategy(dem)
    return -((N + S - 2 * C) / (dy**2) + (E + W - 2 * C) / (dx**2))


def hessian(dem: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Hessian of a 2-D elevation array using ZT 3x3 finite-difference stencils.

    :param dem: 2-D elevation array.
    :param dy: Row spacing (negative in standard GIS rasters).
    :param dx: Column spacing.
    :returns: Tuple ``(zxx, zyy, zxy)`` — second partial derivatives, each with the same shape as ``dem``.
    """
    (NW, N, NE, W, C, E, SW, S, SE) = _slicing_strategy(dem)
    zxx = (W + E - 2 * C) / dx**2
    zyy = (N + S - 2 * C) / dy**2
    zxy = (-NW + NE + SW - SE) / (4 * abs(dx) * abs(dy))
    return (zxx, zyy, zxy)


def blur(dem: np.ndarray, method: str = "box") -> np.ndarray:
    """
    Blur a DEM using a simple neighbourhood kernel.

    :param dem: 2-D elevation array.
    :param method: ``"box"`` (default) applies a 3×3 box average.
    :returns: Blurred array, same shape as *dem*.
    """
    (NW, N, NE, W, C, E, SW, S, SE) = _slicing_strategy(dem)
    if method == "box":
        return (NW + N + NE + W + C + E + SW + S + SE) / 9.0
    elif method == "gauss":
        raise NotImplementedError("Gaussian blur not yet implemented.")
    else:
        raise NotImplementedError(f"Unknown blur method: {method}")
