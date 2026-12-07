#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Kernel-builder convenience funcions for convolution operations."""

import numpy as np
from scipy.signal import convolve2d


def gauss_1d(k=3):
    """Return a 1-D Gaussian kernel of half-width *k*."""
    _strength = 2.5
    sigma = (_strength * k + 1) / (2 * np.pi)
    var = sigma**2
    n = np.meshgrid(range(-k, k + 1))
    return np.exp((-1 / 2) * (np.power(n, 2) / var)) / np.sqrt(2 * np.pi * var)


def gauss_2d(k=3):
    """Return a 2-D Gaussian kernel of half-width *k*."""
    g = gauss_1d(k)
    kernel = convolve2d(g, g.T)
    return kernel / kernel.sum()


def box_1d(k=3):
    """Return a 1-D box (uniform) kernel of width *k*."""
    return np.ones((1, k)) / k


def box_2d(k=3):
    """Return a 2-D box (uniform) kernel of size *k* × *k*."""
    return np.ones((k, k)) / k**2


def triangle_2d(r: int = 1):
    """
    Return a 2-D triangle kernel.

    The size of the returned kernel is a function of the parameter *r*.
    """
    _f = np.atleast_2d(np.array([1.0, 2.0, 1.0]))
    f3x3 = convolve2d(_f, _f.T)
    kernel = f3x3
    for _ in range(r - 1):
        kernel = convolve2d(kernel, f3x3)
    return kernel / kernel.sum()
