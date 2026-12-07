#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#

"""
Manipulations in the Frequency Domain via DCT-II.

Uses the Discrete Cosine Transform (Type II) rather than the vanilla FFT as the
spectral basis.  Terrain DEMs/tiles are not naturally periodic; Using the DCT-II
enforces a Neumann (zero-derivative) boundary condition via internal mechanisms.

The gradient uses a DCT-II → DST-II derivative relationship: the derivative of
cos-basis functions yields sin-basis functions with an index shift.

The Laplacian stays entirely in DCT space (second derivative: even → odd → even)
and supports fractional orders.
"""

import numpy as np
from scipy.fft import dct, dctn, idct, idctn, idst, idstn, irfft, rfft, rfftfreq


def dct_df(signal: np.ndarray, stepsize: float = 1.0, order: float = 1.0, sigma: float = -1.0) -> np.ndarray:
    """
    Spectral derivative of a 1D signal via DCT-II.

    The differentiation operator is ``(-iω)^α = ω^α · e^{-iπα/2}``.  The complex
    phase decomposes into a cosine component (DCT reconstruction, same-index) and a
    sine component (DST reconstruction, index-shifted by -1).  The index shift is
    required because scipy's DST-II index *k* reconstructs frequency *(k+1)·π/L*,
    while DCT-II index *k* reconstructs frequency *k·π/L* — so DCT mode *k* must
    map to DST index *k-1* to preserve frequency alignment.

    The formula sweeps continuously over fractional orders:

    - α = 0 → identity (DC preserved)
    - α = 1 → first derivative  (pure DST reconstruction)
    - α = 2 → second derivative (pure DCT reconstruction, negated)

    A Gaussian spectral taper ``exp(-½σ²ω²)`` is applied before differentiation to
    suppress high-frequency noise that ``ω^α`` amplification would otherwise blow up.
    The default (``sigma=-1``) uses one stepsize width, which leaves low frequencies
    essentially untouched while attenuating modes near Nyquist by ~70%.  Pass
    ``sigma=0`` to disable smoothing entirely.

    :param signal: 1-D elevation array.
    :param stepsize: Sample spacing in physical units.
    :param order: Derivative order; may be fractional.
    :param sigma: Gaussian taper width in the same units as *stepsize*.
        ``-1`` (default) uses one stepsize width.  ``0`` disables the taper.
    :returns: Array of the same shape as *signal*.
    """
    n = signal.size
    h = abs(stepsize)
    if sigma < 0:
        sigma = h
    C = dct(signal, type=2, norm="ortho")
    w = np.pi * np.arange(n) / (n * h)

    w_alpha = w**order  # 0**0 = 1 (identity at α=0); 0**positive = 0 (DC zeroed for derivatives)
    if sigma > 0:
        w_alpha *= np.exp(-0.5 * sigma**2 * w**2)

    # (-iω)^α = ω^α · e^{-iπα/2};  real part → idct (same index), imag part → idst (index−1)
    cos_phase = np.cos(np.pi * order / 2)
    sin_phase = -np.sin(np.pi * order / 2)

    result = np.zeros(n)
    if not np.isclose(cos_phase, 0.0):
        result += idct(cos_phase * w_alpha * C, type=2, norm="ortho")
    if not np.isclose(sin_phase, 0.0):
        S = np.zeros(n)
        S[:-1] = sin_phase * w_alpha[1:] * C[1:]
        result += idst(S, type=2, norm="ortho")
    return result


def fft_df(signal: np.ndarray, stepsize: float = 1.0, order: float = 1.0) -> np.ndarray:
    """
    Spectral derivative of a 1D signal via FFT.

    Uses the standard FFT (periodic boundary condition) rather than the DCT-II
    approach of :func:`dct_df`.  The operator ``(iω)^α`` is applied directly
    in the complex Fourier domain — no basis-conversion or index-shift bookkeeping.

    The key trade-off versus :func:`dct_df`: FFT assumes the signal is
    periodic.  For terrain tiles whose left and right edges are not equal this
    creates a step discontinuity in the implied periodic extension, which appears
    as Gibbs ringing in the derivative.  DCT-II avoids this by reflecting the
    signal at both boundaries (Neumann BC).

    :param signal: 1-D array.
    :param stepsize: Sample spacing in physical units.
    :param order: Derivative order; may be fractional.
    :returns: Array of the same shape as *signal*.
    """
    n = signal.size
    h = abs(stepsize)
    omega = 2 * np.pi * rfftfreq(n, d=h)
    return irfft(rfft(signal) * (1j * omega) ** order, n=n)


def gradient(
    dem: np.ndarray, dy: float, dx: float, sigma: float = -1.0, order: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    2D gradient via DCT-II / DST-II.

    :param dem: 2D elevation array.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :param order: Derivative order; must be strictly positive.  Default ``1.0``
        gives the standard first-order gradient.  Fractional values (e.g.
        ``0.5``, ``1.5``) are supported via the ``(-iω)^α`` decomposition.
    :param sigma: Gaussian spectral taper width in physical units (same as
        *dx*/*dy*).  Suppresses high-frequency noise that spectral
        differentiation would otherwise amplify.  Default is ``-1``, which
        uses one pixel width (average of ``abs(dx)`` and ``abs(dy)``).
        Set to ``0`` to disable smoothing.
    :returns: ``(q, p)`` where ``p = dz/dx``, ``q = dz/dy``.
    """
    if order <= 0:
        raise ValueError(f"order must be positive; got {order}")
    if sigma < 0:
        sigma = (abs(dx) + abs(dy)) / 2.0

    ny, nx = dem.shape

    # Fractional operator (-iω)^α = ω^α · e^{-iπα/2}; decomposes into:
    #   cos(πα/2) · ω^α  → IDCT reconstruction (same index)
    #   -sin(πα/2) · ω^α → IDST reconstruction (DCT mode k → DST mode k-1)
    # At α=1: cos_phase=0 (no IDCT term), sin_phase=-1 (pure IDST — original behavior).
    cos_phase = np.cos(np.pi * order / 2)
    sin_phase = -np.sin(np.pi * order / 2)

    # dz/dx — DCT along columns (axis=1)
    Cx = dct(dem, type=2, axis=1, norm="ortho")
    wx = np.pi * np.arange(nx) / (nx * abs(dx))  # DCT-II frequencies ω_k, k=0..n-1
    wx_alpha = wx**order  # 0**positive = 0 (DC zeroed); 0**0 = 1 (identity at α=0)
    if sigma > 0:
        Cx *= np.exp(-0.5 * sigma**2 * wx**2)[np.newaxis, :]

    p = np.zeros((ny, nx), dtype=np.float64)
    if not np.isclose(cos_phase, 0.0):
        p += idct(cos_phase * wx_alpha[np.newaxis, :] * Cx, type=2, axis=1, norm="ortho")
    if not np.isclose(sin_phase, 0.0):
        Sx = np.zeros_like(Cx, dtype=np.float64)
        Sx[:, :-1] = sin_phase * wx_alpha[1:][np.newaxis, :] * Cx[:, 1:]
        p += idst(Sx, type=2, axis=1, norm="ortho")

    # dz/dy — DCT along rows (axis=0), then negate for north-up convention
    # (row index increases southward; geographic y increases northward)
    Cy = dct(dem, type=2, axis=0, norm="ortho")
    wy = np.pi * np.arange(ny) / (ny * abs(dy))  # DCT-II frequencies ω_k, k=0..n-1
    wy_alpha = wy**order
    if sigma > 0:
        Cy *= np.exp(-0.5 * sigma**2 * wy**2)[:, np.newaxis]

    q = np.zeros((ny, nx), dtype=np.float64)
    if not np.isclose(cos_phase, 0.0):
        q += idct(cos_phase * wy_alpha[:, np.newaxis] * Cy, type=2, axis=0, norm="ortho")
    if not np.isclose(sin_phase, 0.0):
        Sy = np.zeros_like(Cy, dtype=np.float64)
        Sy[:-1, :] = sin_phase * wy_alpha[1:][:, np.newaxis] * Cy[1:, :]
        q += idst(Sy, type=2, axis=0, norm="ortho")
    q = -q

    return (q, p)


def laplacian(
    dem: np.ndarray,
    dy: float = 1,
    dx: float = 1,
    *,
    alpha: float = 2.0,
    sigma: float = 0.0,
    interpolate: bool = False,
) -> np.ndarray:
    """
    Fractional Laplacian via 2D DCT-II.

    Parameters
    ----------
    alpha : float, optional
        Order of the Laplacian (default 2.0 = standard Laplacian).
        Must be in the range (0, 2].

        Recommended values:

        - **2.0** — standard Laplacian (curvature, diffusion).
        - **1.0-1.5** — fractional; useful as an edge/ridge detector in
          cartographic shading. Lower alpha preserves more low-frequency
          terrain structure while still enhancing edges.
        - **< 1.0** — very gentle enhancement; subtle texture effects.

    sigma : float, optional
        Gaussian smoothing width in physical units, i.e. the same units as
        dx/dy (default 0.0 = no smoothing). Spectral methods can be sensitive
        to noise in the original signal.  A small smoothing operator can help
        reduce the effects of this noise and can actually make the result
        more accurate.

        Recommended values:

        - **0** — no smoothing. Use for clean synthetic data or when alpha < 1.5.
        - **1 x cellsize** — light smoothing. Suppresses single-pixel noise
          while preserving terrain features. Good default for alpha=2 on
          typical lidar DEMs.
        - **2 x cellsize** — moderate smoothing. Use on noisier data or when
          combining with higher alpha values.

    interpolate : bool, optional
        Apply cubic B-spline deconvolution before the Laplacian (default
        False).  Gridded DEMs represent pixel-averaged elevations, not point
        samples.  The B-spline correction recovers a continuous surface from
        the averaged grid, sharpening fine detail that would otherwise be
        attenuated.

        This is the technique described by Leland Brown. Because the correction
        amplifies high frequencies (~6x at Nyquist), pair it with ``sigma > 0``
        to avoid noise blow-up.  A good starting point is ``interpolate=True``,
        ``sigma=dx``.
    """
    if not 0.0 < alpha <= 2.0:
        raise ValueError(f"Invalid value for alpha: {alpha}. Must be in the range (0, 2].")

    ny, nx = dem.shape

    # 2D DCT-II
    C = dctn(dem, type=2, norm="ortho")

    # Wavenumber grids...
    wx = np.pi * np.arange(nx) / (nx * abs(dx))
    wy = np.pi * np.arange(ny) / (ny * abs(dy))
    W2 = wy[:, np.newaxis] ** 2 + wx[np.newaxis, :] ** 2

    # Multiplier -- this is the differentiator "operator"
    #  -(ωx² + ωy²)^(α/2).  At α=2 this is -(ωx² + ωy²).
    multiplier = np.zeros_like(W2)
    nonzero = W2 > 0
    multiplier[nonzero] = W2[nonzero] ** (alpha / 2)

    # Cubic B-spline deconvolution (Texture shading correction; see [Brown, 2014]).
    # Compensates for the pixel-averaging implicit in gridded DEM sampling.
    # B̂₃(ω) = (sin(ωh/2) / (ωh/2))⁴;  divide multiplier by B̂₃(ωx)·B̂₃(ωy).
    if interpolate:
        bx = np.sinc(np.arange(nx) / (2 * nx)) ** 4
        by = np.sinc(np.arange(ny) / (2 * ny)) ** 4
        bspline = by[:, np.newaxis] * bx[np.newaxis, :]
        multiplier[nonzero] /= bspline[nonzero]

    # Optional Gaussian spectral window
    if sigma > 0:
        multiplier *= np.exp(-0.5 * sigma**2 * W2)

    return idctn(C * multiplier, type=2, norm="ortho")


def hessian(
    dem: np.ndarray, dy: float, dx: float, sigma: float = 0.0, *, order: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Spectral Hessian via 2D DCT-II.

    Returns the three second-order partial derivatives of *dem* computed
    spectrally.  All three components share a single 2D DCT transform.

    :param dem: 2-D elevation array.
    :param dy: Row spacing (may be negative for north-up rasters).
    :param dx: Column spacing.
    :param sigma: Gaussian spectral taper width in the same physical units as
        *dx*/*dy*.  ``0`` (default) disables smoothing.
    :param order: Derivative order; must be in ``(0, 2]``.  Default ``2.0``
        gives the standard second-order Hessian.  Fractional values are
        supported via the ``(-iω)^order`` decomposition.
    :returns: ``(zxx, zyy, zxy)`` — second partial derivatives, each with the
        same shape as *dem*.
    """
    if not 0.0 < order <= 2.0:
        raise ValueError(f"order must be in (0, 2]; got {order}")
    ny, nx = dem.shape

    C = dctn(dem, type=2, norm="ortho")

    wx = np.pi * np.arange(nx) / (nx * abs(dx))
    wy = np.pi * np.arange(ny) / (ny * abs(dy))

    W2 = wy[:, np.newaxis] ** 2 + wx[np.newaxis, :] ** 2
    if sigma > 0:
        C = C * np.exp(-0.5 * sigma**2 * W2)

    # (-iω)^α = ω^α · e^{-iπα/2}; cos_phase → IDCT (same index), sin_phase → IDST (k→k-1)
    wx_alpha = wx**order
    wy_alpha = wy**order
    cos_phase = np.cos(np.pi * order / 2)
    sin_phase = -np.sin(np.pi * order / 2)

    zxx = np.zeros((ny, nx))
    if not np.isclose(cos_phase, 0.0):
        zxx += idctn(cos_phase * C * wx_alpha[np.newaxis, :], type=2, norm="ortho")
    if not np.isclose(sin_phase, 0.0):
        Sx = np.zeros_like(C)
        Sx[:, :-1] = sin_phase * wx_alpha[1:][np.newaxis, :] * C[:, 1:]
        # [DCT-y, DST-x] basis: reconstruct x with IDST, then y with IDCT
        zxx += idct(idst(Sx, type=2, axis=1, norm="ortho"), type=2, axis=0, norm="ortho")

    zyy = np.zeros((ny, nx))
    if not np.isclose(cos_phase, 0.0):
        zyy += idctn(cos_phase * C * wy_alpha[:, np.newaxis], type=2, norm="ortho")
    if not np.isclose(sin_phase, 0.0):
        Sy = np.zeros_like(C)
        Sy[:-1, :] = sin_phase * wy_alpha[1:][:, np.newaxis] * C[1:, :]
        # [DST-y, DCT-x] basis: reconstruct y with IDST, then x with IDCT
        zyy += idct(idst(Sy, type=2, axis=0, norm="ortho"), type=2, axis=1, norm="ortho")

    # zxy: order/2 applied per axis (A-7). Let beta = order/2.
    # (-iωx)^beta · (-iωy)^beta decomposes into four (cos/sin) × (cos/sin) quadrants.
    # At order=2 (beta=1): cos_h=0 → only SS survives, recovering the integer result.
    beta = order / 2
    cos_h = np.cos(np.pi * beta / 2)
    sin_h = -np.sin(np.pi * beta / 2)
    wx_half = wx**beta
    wy_half = wy**beta

    zxy = np.zeros((ny, nx))

    # CC: DCT-y × DCT-x
    if not np.isclose(cos_h, 0.0):
        Gcc = (cos_h**2) * wy_half[:, np.newaxis] * wx_half[np.newaxis, :] * C
        zxy += idctn(Gcc, type=2, norm="ortho")

    # SS: DST-y × DST-x (index-shifted in both axes)
    if not np.isclose(sin_h, 0.0):
        Gss = np.zeros_like(C)
        Gss[:-1, :-1] = (sin_h**2) * wy_half[1:][:, np.newaxis] * wx_half[1:][np.newaxis, :] * C[1:, 1:]
        zxy += idstn(Gss, type=2, norm="ortho")

    # CS: DCT-x × DST-y (index-shifted in y only)
    if not (np.isclose(cos_h, 0.0) or np.isclose(sin_h, 0.0)):
        Gcs = np.zeros_like(C)
        Gcs[:-1, :] = (cos_h * sin_h) * wy_half[1:][:, np.newaxis] * wx_half[np.newaxis, :] * C[1:, :]
        zxy += idct(idst(Gcs, type=2, axis=0, norm="ortho"), type=2, axis=1, norm="ortho")

    # SC: DST-x × DCT-y (index-shifted in x only)
    if not (np.isclose(sin_h, 0.0) or np.isclose(cos_h, 0.0)):
        Gsc = np.zeros_like(C)
        Gsc[:, :-1] = (sin_h * cos_h) * wy_half[:, np.newaxis] * wx_half[1:][np.newaxis, :] * C[:, 1:]
        zxy += idct(idst(Gsc, type=2, axis=1, norm="ortho"), type=2, axis=0, norm="ortho")

    return (zxx, zyy, zxy)


def blur(dem: np.ndarray, dy: float, dx: float, sigma: float) -> np.ndarray:
    """
    Gaussian blur via 2D DCT-II.

    Exact (non-truncated) Gaussian smoothing in the frequency domain.
    Cost is O(N log N) regardless of sigma, making this efficient for
    large blur radii where a convolution kernel would be expensive.

    :param dem: Input 2D array.
    :param dy: Row spacing (may be negative).
    :param dx: Column spacing.
    :param sigma: Standard deviation of the Gaussian, in the same physical
        units as *dx* and *dy*.
    :returns: Smoothed array, same shape as *dem*.
    """
    ny, nx = dem.shape
    C = dctn(dem, type=2, norm="ortho")

    wx = np.pi * np.arange(nx) / (nx * abs(dx))
    wy = np.pi * np.arange(ny) / (ny * abs(dy))
    W2 = wy[:, np.newaxis] ** 2 + wx[np.newaxis, :] ** 2

    C *= np.exp(-0.5 * sigma**2 * W2)
    return idctn(C, type=2, norm="ortho")
