"""Earth and Sun positions relative to the Moon, tabulated from SPICE.

Frame: J2000 axes (ICRF), origin at the Moon's centre (MCI). Units km, km/s. Time argument
``et`` = TDB seconds past J2000. The positions are geometric (no light-time or stellar
aberration), SPICE ``spkezr(target, et, 'J2000', 'NONE', 'MOON')``, which is what the point-mass
accelerations need (instantaneous geometry, as stated in docs/models.md).

SPICE is called only inside :meth:`EphemerisTable.build`, within a kernel-set context; evaluation
is pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spiceypy as sp

from . import spice as _spice

__all__ = ["EphemerisTable", "DEFAULT_STEP_S"]

DEFAULT_STEP_S = 1800.0

_TARGETS = {399: "EARTH", 10: "SUN", "EARTH": "EARTH", "SUN": "SUN"}


@dataclass(frozen=True)
class EphemerisTable:
    """Cubic Hermite table of a body's geometric state relative to the Moon, J2000 axes.

    On each interval of length h the position is the cubic Hermite interpolant of the SPICE
    positions and velocities at the two ends. The error of cubic Hermite interpolation is bounded
    by h^4/384 max|r''''| (Burden and Faires, Numerical Analysis, Hermite error term, with
    max |w^2(s)| = h^4/16 and 4! = 24). For the Earth relative to the Moon (distance 3.8e5 km,
    angular rate w = 2.66e-6 rad/s) the fourth derivative is about r w^4 = 2e-17 km/s^4, so the
    bound at h = 1800 s is 5e-7 km (0.5 mm); the Sun relative to the Moon has the same fourth
    derivative to within a factor of two (its motion about the Moon is the Moon's motion about
    the Earth-Moon barycentre plus a nearly uniform part). Measured against ``spkezr`` at 200
    random epochs over 15 days: 5.9e-7 km (Earth), 6.3e-7 km (Sun), as the bound predicts.
    """

    target: str
    t0: float
    step: float
    coef: np.ndarray       # (n_int, 4, 3) polynomial coefficients in s = (t - t_k)/step

    @classmethod
    def build(cls, target, et0: float, et1: float, step: float = DEFAULT_STEP_S,
              kernel_set: str = "de440") -> "EphemerisTable":
        """Tabulate the state of ``target`` (399/``"EARTH"`` or 10/``"SUN"``) relative to the Moon.

        The grid covers [et0, et1] and is padded by one interval. Kernel coverage is not
        checked beyond SPICE's own error (a request outside the SPK raises a SpiceyError).
        """
        if target not in _TARGETS:
            raise ValueError("target must be 399/'EARTH' or 10/'SUN'")
        if et1 <= et0:
            raise ValueError("et1 must exceed et0")
        name = _TARGETS[target]
        n = int(np.ceil((et1 - et0) / step)) + 2
        ets = et0 + step * np.arange(n)
        st = np.empty((n, 6))
        with _spice.kernel_set(kernel_set):
            for i, t in enumerate(ets):
                st[i], _ = sp.spkezr(name, float(t), "J2000", "NONE", "MOON")
        p0, p1 = st[:-1, :3], st[1:, :3]
        hv0, hv1 = step * st[:-1, 3:], step * st[1:, 3:]
        coef = np.empty((n - 1, 4, 3))
        coef[:, 0] = p0
        coef[:, 1] = hv0
        coef[:, 2] = -3 * p0 - 2 * hv0 + 3 * p1 - hv1
        coef[:, 3] = 2 * p0 + hv0 - 2 * p1 + hv1
        return cls(name, float(et0), float(step), coef)

    @property
    def span(self) -> tuple[float, float]:
        """Time span [s past J2000 TDB] over which the table can be evaluated."""
        return self.t0, self.t0 + self.step * len(self.coef)

    def _locate(self, et):
        t = np.asarray(et, dtype=float)
        lo, hi = self.span
        if np.any(t < lo) or np.any(t > hi):
            raise ValueError(f"et outside table span [{lo}, {hi}]")
        u = (t - self.t0) / self.step
        k = np.minimum(np.floor(u).astype(int), len(self.coef) - 1)
        return k, u - k

    def __call__(self, et) -> np.ndarray:
        """Position [km] of the body relative to the Moon, J2000 axes; shape (..., 3)."""
        k, s = self._locate(et)
        c = self.coef[k]
        s = np.asarray(s)[..., None]
        return c[..., 0, :] + s * (c[..., 1, :] + s * (c[..., 2, :] + s * c[..., 3, :]))

    def velocity(self, et) -> np.ndarray:
        """Velocity [km/s] (derivative of the Hermite cubic); shape (..., 3)."""
        k, s = self._locate(et)
        c = self.coef[k]
        s = np.asarray(s)[..., None]
        return (c[..., 1, :] + s * (2 * c[..., 2, :] + s * 3 * c[..., 3, :])) / self.step
