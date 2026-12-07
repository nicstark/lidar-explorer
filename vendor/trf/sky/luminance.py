#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""CIE standard sky luminance models.

Implements the 15 CIE standard general sky types described in
Darula & Kittler (2002).
"""

from __future__ import annotations

import logging
from collections import UserDict
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CIE_TYPES",
    "SkyLuminanceModel",
    "SkyLuminanceRegistry",
]

logger = logging.getLogger(__name__)


@dataclass
class SkyLuminanceModel:
    """A CIE standard sky luminance distribution.

    :param type: CIE sky type number (1--15).
    :param gradation: Gradation group (I--VI).
    :param indikatrix: Indicatrix number within the gradation group.
    :param a: Gradation parameter *a*.
    :param b: Gradation parameter *b*.
    :param c: Indicatrix parameter *c*.
    :param d: Indicatrix parameter *d*.
    :param e: Indicatrix parameter *e*.
    :param description: Human-readable description of the sky condition.
    """

    type: int
    gradation: str
    indikatrix: int
    a: float
    b: float
    c: float
    d: float
    e: float
    description: str

    def luminance(self, sun: np.ndarray, poi: np.ndarray, *, normalize: bool = True) -> float:
        """Calculate relative luminance at a point of interest.

        Uses equations 4, 5, and 7 from Darula & Kittler (2002).

        :param sun: Normalized 3-element vector pointing toward the sun.
        :param poi: Normalized 3-element vector pointing toward the point
            of interest on the sky dome.
        :param normalize: If ``True``, normalize against zenith luminance.
        :returns: Relative luminance value.
        """
        cos_chi = np.dot(poi, sun)
        chi = np.arccos(np.clip(cos_chi, -1.0, 1.0))

        cos_z = poi[2]
        cos_z_sun = sun[2]
        z_sun = np.arccos(np.clip(cos_z_sun, -1.0, 1.0))

        # Eqn 7 — scattering indicatrix
        f = 1.0 + self.c * (np.exp(self.d * chi) - np.exp(self.d * (np.pi / 2.0))) + self.e * cos_chi**2

        # Eqn 5 — luminance gradation
        phi = 1.0 + self.a * np.exp(self.b / cos_z)

        if normalize:
            f_z_sun = (
                1.0 + self.c * (np.exp(self.d * z_sun) - np.exp(self.d * (np.pi / 2.0))) + self.e * np.cos(z_sun) ** 2
            )
            phi_0 = 1.0 + self.a * np.exp(self.b)
        else:
            f_z_sun = 1.0
            phi_0 = 1.0

        # Eqn 4 — relative luminance
        return (f * phi) / (f_z_sun * phi_0)


class SkyLuminanceRegistry(UserDict):
    """Lookup container mapping string keys to :class:`SkyLuminanceModel` instances."""

    def __init__(self) -> None:
        super().__init__()
        self._aliases: dict[str, str] = {}

    def register(self, model: SkyLuminanceModel, *, key: str | None = None) -> SkyLuminanceModel:
        """Add a model to the registry.

        :param model: The sky luminance model to register.
        :param key: Optional override key.  Defaults to ``"<gradation>.<indikatrix>"``.
        :returns: The same model, for chaining.
        """
        _key = (key or f"{model.gradation}.{model.indikatrix}").upper()
        if _key in self.data:
            logger.warning("Model %s already registered; overwriting.", _key)
        self.data[_key] = model
        return model

    def add_alias(self, alias: str, model_key: str) -> None:
        """Register a convenience alias for an existing model.

        :param alias: The alias name (e.g. ``"CLEAR"``).
        :param model_key: The canonical key of the model to alias.
        """
        self._aliases[alias.upper()] = model_key.upper()
        self.register(self.data[model_key.upper()], key=alias)

    @property
    def aliases(self) -> dict[str, str]:
        """Mapping of alias names to canonical model keys."""
        return dict(self._aliases)

    def models(self) -> list[str]:
        """Sorted list of registered model keys."""
        return sorted(self.data.keys())

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({len(self.data)} models registered)"


CIE_TYPES: list[dict] = [
    {
        "type": 1,
        "gradation": "I",
        "indikatrix": 1,
        "a": 4.0,
        "b": -0.7,
        "c": 0.0,
        "d": -1.0,
        "e": 0.0,
        "description": (
            "CIE Standard Overcast Sky, alternative form. "
            "Steep luminance gradation towards zenith, azimuthal uniformity."
        ),
    },
    {
        "type": 2,
        "gradation": "I",
        "indikatrix": 2,
        "a": 4.0,
        "b": -0.7,
        "c": 2.0,
        "d": -1.5,
        "e": 0.15,
        "description": ("Overcast, with steep luminance gradation and slight brightening towards the sun."),
    },
    {
        "type": 3,
        "gradation": "II",
        "indikatrix": 1,
        "a": 1.1,
        "b": -0.8,
        "c": 0.0,
        "d": -1.0,
        "e": 0.0,
        "description": "Overcast, moderately graded with azimuthal uniformity.",
    },
    {
        "type": 4,
        "gradation": "II",
        "indikatrix": 2,
        "a": 1.1,
        "b": -0.8,
        "c": 2.0,
        "d": -1.5,
        "e": 0.15,
        "description": ("Overcast, moderately graded and slight brightening towards the sun."),
    },
    {
        "type": 5,
        "gradation": "III",
        "indikatrix": 1,
        "a": 0.0,
        "b": -1.0,
        "c": 0.0,
        "d": -1.0,
        "e": 0.0,
        "description": "Sky of uniform luminance.",
    },
    {
        "type": 6,
        "gradation": "III",
        "indikatrix": 2,
        "a": 0.0,
        "b": -1.0,
        "c": 2.0,
        "d": -1.5,
        "e": 0.15,
        "description": ("Partly cloudy sky, no gradation towards zenith, slight brightening towards the sun."),
    },
    {
        "type": 7,
        "gradation": "III",
        "indikatrix": 3,
        "a": 0.0,
        "b": -1.0,
        "c": 5.0,
        "d": -2.5,
        "e": 0.3,
        "description": ("Partly cloudy sky, no gradation towards zenith, brighter circumsolar region."),
    },
    {
        "type": 8,
        "gradation": "III",
        "indikatrix": 4,
        "a": 0.0,
        "b": -1.0,
        "c": 10.0,
        "d": -3.0,
        "e": 0.45,
        "description": ("Partly cloudy sky, no gradation towards zenith, distinct solar corona."),
    },
    {
        "type": 9,
        "gradation": "IV",
        "indikatrix": 2,
        "a": -1.0,
        "b": -0.55,
        "c": 2.0,
        "d": -2.5,
        "e": 0.15,
        "description": "Partly cloudy, with the obscured sun.",
    },
    {
        "type": 10,
        "gradation": "IV",
        "indikatrix": 3,
        "a": -1.0,
        "b": -0.55,
        "c": 5.0,
        "d": -2.5,
        "e": 0.3,
        "description": "Partly cloudy, with brighter circumsolar region.",
    },
    {
        "type": 11,
        "gradation": "IV",
        "indikatrix": 4,
        "a": -1.0,
        "b": -0.55,
        "c": 10.0,
        "d": -3.0,
        "e": 0.45,
        "description": "White-blue sky with distinct solar corona.",
    },
    {
        "type": 12,
        "gradation": "V",
        "indikatrix": 4,
        "a": -1.0,
        "b": -0.32,
        "c": 10.0,
        "d": -3.0,
        "e": 0.45,
        "description": "CIE Standard Clear Sky, low illuminance turbidity.",
    },
    {
        "type": 13,
        "gradation": "V",
        "indikatrix": 5,
        "a": -1.0,
        "b": -0.32,
        "c": 16.0,
        "d": -3.0,
        "e": 0.3,
        "description": "CIE Standard Clear Sky, polluted atmosphere.",
    },
    {
        "type": 14,
        "gradation": "VI",
        "indikatrix": 5,
        "a": -1.0,
        "b": -0.15,
        "c": 16.0,
        "d": -3.0,
        "e": 0.3,
        "description": "Cloudless turbid sky with broad solar corona.",
    },
    {
        "type": 15,
        "gradation": "VI",
        "indikatrix": 6,
        "a": -1.0,
        "b": -0.15,
        "c": 24.0,
        "d": -2.8,
        "e": 0.15,
        "description": "White-blue turbid sky with broad solar corona.",
    },
]
