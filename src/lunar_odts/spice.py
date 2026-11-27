"""Confinement of SPICE global state.

SPICE keeps one global kernel pool. DE421's ``moon_080317.tf`` and DE440's
``moon_de440_250416.tf`` both define MOON_PA and MOON_ME, so the two sets must
never be loaded together. :func:`kernel_set` clears the pool, furnishes exactly
one set, yields, and clears the pool again on exit. Nothing outside a
``with kernel_set(...)`` block may call SPICE.

Time argument: ``et`` = TDB seconds past J2000 (SPICE ET). Frames: J2000 is
treated as ICRF. Units: km, s, rad.
"""

from __future__ import annotations

from contextlib import contextmanager

import spiceypy as sp

from . import data

__all__ = ["KERNEL_SETS", "kernel_set", "coverage", "earth_coverage", "SpiceCoverageError"]

KERNEL_SETS = {
    "de440": (
        "naif0012.tls", "pck00011.tpc", "de440s.bsp", "moon_pa_de440_200625.bpc",
        "moon_de440_250416.tf", "earth_000101_270222_261126.bpc",
    ),
    "de421": (
        "naif0012.tls", "pck00011.tpc", "de421.bsp", "moon_pa_de421_1900-2050.bpc",
        "moon_080317.tf", "earth_000101_270222_261126.bpc",
    ),
}

# Body ids whose SPK coverage is required: SSB-relative chains used by the time scales.
_SPK_BODIES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 301, 399)
# Lunar PA frame class ids (PCK) per set; Earth ITRF93 body id 3000.
_LUNAR_PCK_ID = {"de440": 31008, "de421": 31006}
_EARTH_PCK_ID = 3000


class SpiceCoverageError(ValueError):
    """Raised when a requested span lies outside kernel coverage."""


def _check(name: str) -> tuple[str, ...]:
    if name not in KERNEL_SETS:
        raise KeyError(f"unknown kernel set {name!r}; choose from {sorted(KERNEL_SETS)}")
    return KERNEL_SETS[name]


@contextmanager
def kernel_set(name: str):
    """Clear the SPICE pool, furnish kernel set ``name``, yield, clear again on exit."""
    files = _check(name)
    paths = [str(data.path(f)) for f in files]
    sp.kclear()
    try:
        for p in paths:
            sp.furnsh(p)
        yield name
    finally:
        sp.kclear()


def _window_span(win) -> tuple[float, float]:
    n = sp.wncard(win)
    if n != 1:
        raise SpiceCoverageError(f"expected one contiguous coverage interval, found {n}")
    return sp.wnfetd(win, 0)


def _intersect(wins):
    cur = wins[0]
    for w in wins[1:]:
        cur = sp.wnintd(cur, w)
    return cur


def coverage(name: str) -> tuple[float, float]:
    """ET span [s past J2000, TDB] common to the set's SPK (bodies 1-10, 301, 399) and lunar PCK.

    The Earth PCK is excluded (see :func:`earth_coverage`). Opens its own context.
    """
    files = _check(name)
    spk = str(data.path(files[2]))
    pck = str(data.path(files[3]))
    wins = []
    for b in _SPK_BODIES:
        c = sp.stypes.SPICEDOUBLE_CELL(4000)
        sp.spkcov(spk, b, c)
        wins.append(c)
    c = sp.stypes.SPICEDOUBLE_CELL(4000)
    sp.pckcov(pck, _LUNAR_PCK_ID[name], c)
    wins.append(c)
    return _window_span(_intersect(wins))


def earth_coverage(name: str) -> tuple[float, float]:
    """ET span covered by the set's Earth high-precision PCK (ITRF93)."""
    files = _check(name)
    c = sp.stypes.SPICEDOUBLE_CELL(4000)
    sp.pckcov(str(data.path(files[5])), _EARTH_PCK_ID, c)
    return _window_span(c)
