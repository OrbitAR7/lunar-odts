"""Initial states of the two reference constellation designs.

The designs are the S-ELFO and CLFO Walker patterns of ``lunarnav.constellation``
(lunar-gnss-sim), six satellites in three planes each. Elements are given in the
"orbit_plane" reference frame (inclination measured from the mean Earth-Moon orbit plane, the
convention frozen-orbit theory needs) and converted with ``lunarnav.propagate.elements_to_mci``.

Time: lunarnav takes a Julian date labelled TDB (its code treats it as TT; the difference,
at most 1.7 ms, moves the slowly varying reference plane by far less than any other
approximation here). ``jd = 2451545.0 + et / 86400`` with ``et`` in TDB seconds past J2000.
Units: km, km/s; frame MCI (ICRF axes, Moon centre).
"""

from __future__ import annotations

import datetime as _dt

import numpy as np

from . import constants as K

__all__ = ["DEFAULT_ET0", "jd_from_et", "reference_elements", "reference_states", "DESIGNS"]

DESIGNS = ("s_elfo", "clfo")
_JD_J2000 = 2451545.0

# 2026-03-01 00:00:00 TDB in seconds past J2000 (2000-01-01 12:00:00 TDB), exact:
# calendar days times 86400 less half a day. Equal to SPICE str2et('2026-03-01 TDB').
DEFAULT_ET0 = float((_dt.date(2026, 3, 1) - _dt.date(2000, 1, 1)).days * K.SECONDS_PER_DAY - 43200.0)


def jd_from_et(et: float) -> float:
    """Julian date (labelled TDB, as lunarnav expects) of ``et`` [s past J2000 TDB]."""
    return _JD_J2000 + et / K.SECONDS_PER_DAY


def _constellation(design: str, n_sats: int, n_planes: int):
    from lunarnav import constellation as lc

    if design == "s_elfo":
        return lc.s_elfo(n_sats=n_sats, n_planes=n_planes)
    if design == "clfo":
        return lc.clfo(n_sats=n_sats, n_planes=n_planes)
    raise ValueError(f"design must be one of {DESIGNS}")


def reference_elements(design: str, n_sats: int = 6, n_planes: int = 3) -> list:
    """(a, e, i, raan, argp, M) per satellite [km, rad] in the orbit-plane frame."""
    return list(_constellation(design, n_sats, n_planes).elements)


def reference_states(design: str, et0: float = DEFAULT_ET0, n_sats: int = 6, n_planes: int = 3) -> np.ndarray:
    """MCI states [km, km/s] at ``et0`` of every satellite of a design, shape (n_sats, 6).

    Uses ``lunarnav.propagate.elements_to_mci(elements, jd0, "orbit_plane")`` with
    ``jd0 = jd_from_et(et0)``.
    """
    from lunarnav.propagate import elements_to_mci

    jd0 = jd_from_et(et0)
    out = np.empty((n_sats, 6))
    for k, el in enumerate(reference_elements(design, n_sats, n_planes)):
        r, v = elements_to_mci(el, jd0, "orbit_plane")
        out[k, :3], out[k, 3:] = r, v
    return out
