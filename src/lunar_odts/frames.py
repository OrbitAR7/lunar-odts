"""Reference frames and rotation tables.

Frames (names as in SPICE):

* ``J2000``: SPICE's J2000 frame, used here as ICRF (the frame tie is ~20 mas and is
  not modelled).
* MCI: ICRF axes translated to the Moon's centre. A rotation from J2000 is the same
  matrix as from ICRF, so MCI position vectors use ``J2000`` rotations.
* ``MOON_PA`` principal-axis frame and ``MOON_ME`` mean-Earth/polar-axis frame, from
  the lunar PCK and frame kernel of the chosen kernel set.
* ``ITRF93``: Earth body-fixed frame from the high-precision Earth PCK.

Units: km, s, rad. Time argument ``et`` = TDB seconds past J2000. A rotation matrix R
maps coordinates in the "from" frame to the "to" frame: ``v_to = R @ v_from``.

SPICE is used only inside :meth:`RotationTable.build` and :func:`pa_to_me`, within a
kernel-set context; evaluation afterwards is pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spiceypy as sp

from . import spice as _spice

__all__ = [
    "RotationTable", "DEFAULT_STEP_S", "pa_to_me", "rotation_angle",
    "max_surface_displacement", "mci_to_me", "me_to_mci", "mci_to_pa", "pa_to_mci",
]

# Default grid step [s] per target frame (from J2000). Cubic Hermite interpolation of the
# matrix elements has position error <= (h w)^4 / 384 for an element oscillating at
# angular rate w, and derivative error <= (h w)^3 / 24 relative to w. Measured values
# against pxform/sxform over 14 days are in the docstring of RotationTable.
DEFAULT_STEP_S = {"MOON_PA": 1800.0, "MOON_ME": 1800.0, "ITRF93": 180.0}


def rotation_angle(R) -> np.ndarray:
    """Rotation angle [rad] of a proper rotation matrix (or stack, shape (..., 3, 3)).

    Uses theta = atan2(|v|, (tr R - 1)/2) with v = (R32-R23, R13-R31, R21-R12)/2, which
    is accurate for tiny angles (no arccos of the trace).
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.stack(
        [R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]],
        axis=-1,
    )
    s = np.linalg.norm(v, axis=-1)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    return np.arctan2(s, c)


def max_surface_displacement(R, radius) -> np.ndarray:
    """Largest displacement [same unit as radius] of a point on a sphere moved by R.

    Equals 2 radius sin(theta/2) (chord length), attained for points perpendicular to the axis.
    """
    return 2.0 * np.asarray(radius, dtype=float) * np.sin(0.5 * rotation_angle(R))


def _orthonormalise(M: np.ndarray) -> np.ndarray:
    """Nearest rotation (polar factor via SVD), proper orientation enforced."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    det = np.linalg.det(R)
    if np.any(det < 0):
        raise ValueError("interpolated matrix is not a proper rotation")
    # Two Newton-Schulz steps remove the SVD round-off (orthogonality 2e-15 -> ~4.5e-16, which
    # is the float64 storage floor: SPICE's own matrices show up to 5.4e-16).
    for _ in range(2):
        R = 1.5 * R - 0.5 * (R @ np.swapaxes(R, -1, -2) @ R)
    return R


@dataclass(frozen=True)
class RotationTable:
    """Rotation matrix and its time derivative from ``frame_from`` to ``frame_to`` on a grid.

    Evaluation uses cubic Hermite interpolation of the nine matrix elements (values and
    time derivatives from SPICE ``sxform``), then re-orthonormalisation (polar factor,
    SVD). ``rate`` returns dR/dt [1/s] from the derivative of the Hermite cubic, projected
    onto the rotation's tangent space (R @ skew part of R^T dR/dt).

    Default steps (``DEFAULT_STEP_S``): 1800 s for MOON_PA/MOON_ME, 180 s for ITRF93.
    The worst-case cubic Hermite bound (h w)^4/384 is 1.4e-12 rad at h = 1800 s for the
    Moon (w = 2.66e-6 rad/s) and 7.7e-11 rad at h = 180 s for the Earth (w = 7.29e-5
    rad/s); the relative derivative bound (h w)^3/24 is 4.6e-9 and 9.4e-8. Measured
    against pxform/sxform at 200 epochs over 14 days from 2026-03-01: 7.7e-13 rad (lunar
    frames, DE440), 8.7e-13 rad (DE421), 9.7e-12 rad (ITRF93); rate errors 2.2e-10,
    2.5e-10 and 1.9e-9 relative.
    """

    frame_from: str
    frame_to: str
    t0: float
    step: float
    R: np.ndarray       # (n, 3, 3)
    dR: np.ndarray      # (n, 3, 3), d/dt [1/s]

    @classmethod
    def build(cls, frame_from: str, frame_to: str, et0: float, et1: float,
              step: float | None = None, kernel_set: str = "de440") -> "RotationTable":
        """Tabulate SPICE ``sxform(frame_from, frame_to, et)`` on ``[et0, et1]``.

        Parameters
        ----------
        frame_from, frame_to : str
            SPICE frame names.
        et0, et1 : float
            Span [s past J2000 TDB]. The grid is padded to cover ``et1`` and one point beyond.
        step : float, optional
            Grid step [s]. Default from ``DEFAULT_STEP_S[frame_to]`` (or frame_from if that is
            the lunar/Earth frame).
        kernel_set : str
            ``"de440"`` or ``"de421"``.

        Raises
        ------
        SpiceCoverageError
            If the span is outside kernel coverage.
        """
        if et1 <= et0:
            raise ValueError("et1 must exceed et0")
        if step is None:
            key = frame_to if frame_to in DEFAULT_STEP_S else frame_from
            if key not in DEFAULT_STEP_S:
                raise ValueError(f"no default step for {frame_from}->{frame_to}; pass step")
            step = DEFAULT_STEP_S[key]
        n = int(np.ceil((et1 - et0) / step)) + 2
        ets = et0 + step * np.arange(n)
        names = {frame_from, frame_to}
        lo, hi = ets[0], ets[-1]
        with _spice.kernel_set(kernel_set):
            if names & {"MOON_PA", "MOON_ME"}:
                a, b = _spice.coverage(kernel_set)
                if lo < a or hi > b:
                    raise _spice.SpiceCoverageError(
                        f"span [{lo}, {hi}] outside lunar coverage [{a}, {b}] of set {kernel_set!r}")
            if "ITRF93" in names:
                a, b = _spice.earth_coverage(kernel_set)
                if lo < a or hi > b:
                    raise _spice.SpiceCoverageError(
                        f"span [{lo}, {hi}] outside Earth PCK coverage [{a}, {b}]")
            R = np.empty((n, 3, 3))
            dR = np.empty((n, 3, 3))
            for i, t in enumerate(ets):
                M = sp.sxform(frame_from, frame_to, float(t))
                R[i] = M[:3, :3]
                dR[i] = M[3:, :3]
        return cls(frame_from, frame_to, float(et0), float(step), R, dR)

    @property
    def span(self) -> tuple[float, float]:
        """Time span [s] over which the table may be evaluated."""
        return self.t0, self.t0 + self.step * (len(self.R) - 1)

    def _locate(self, et):
        t = np.asarray(et, dtype=float)
        lo, hi = self.span
        if np.any(t < lo) or np.any(t > hi):
            raise ValueError(f"et outside table span [{lo}, {hi}]")
        u = (t - self.t0) / self.step
        k = np.minimum(np.floor(u).astype(int), len(self.R) - 2)
        return t, k, u - k

    def _hermite(self, et):
        t, k, s = self._locate(et)
        h = self.step
        s = s[..., None, None]
        s2, s3 = s * s, s * s * s
        h00 = 2 * s3 - 3 * s2 + 1
        h10 = s3 - 2 * s2 + s
        h01 = -2 * s3 + 3 * s2
        h11 = s3 - s2
        d00 = (6 * s2 - 6 * s) / h
        d10 = (3 * s2 - 4 * s + 1)
        d01 = (-6 * s2 + 6 * s) / h
        d11 = (3 * s2 - 2 * s)
        p0, p1, d0, d1 = self.R[k], self.R[k + 1], self.dR[k], self.dR[k + 1]
        M = h00 * p0 + h10 * h * d0 + h01 * p1 + h11 * h * d1
        dM = d00 * p0 + d10 * d0 + d01 * p1 + d11 * d1
        return M, dM

    def __call__(self, et) -> np.ndarray:
        """Rotation matrix (or stack, shape (..., 3, 3)) at ``et`` [s past J2000 TDB]."""
        M, _ = self._hermite(et)
        return _orthonormalise(M)

    def rate(self, et) -> np.ndarray:
        """dR/dt [1/s] at ``et``, same shape as :meth:`__call__`."""
        M, dM = self._hermite(et)
        R = _orthonormalise(M)
        W = np.swapaxes(R, -1, -2) @ dM
        Om = 0.5 * (W - np.swapaxes(W, -1, -2))
        return R @ Om


def pa_to_me(kernel_set: str, et: float = 0.0) -> np.ndarray:
    """Constant rotation MOON_PA -> MOON_ME (3x3) for a kernel set, from ``pxform`` at ``et``.

    The frame kernel defines MOON_ME as fixed relative to MOON_PA, so the matrix does not
    depend on ``et`` (checked in the tests). For DE440 the rotation angle is about 0.02886 deg
    (about 875 m at the lunar surface), per the comments of ``moon_de440_250416.tf``.
    """
    with _spice.kernel_set(kernel_set):
        return np.array(sp.pxform("MOON_PA", "MOON_ME", float(et)))


def mci_to_me(table_j2000_to_me: RotationTable, et, r_mci) -> np.ndarray:
    """Rotate Moon-centred inertial (ICRF axes) vectors [km] to MOON_ME at ``et``."""
    return np.einsum("...ij,...j->...i", table_j2000_to_me(et), np.asarray(r_mci, dtype=float))


def me_to_mci(table_j2000_to_me: RotationTable, et, r_me) -> np.ndarray:
    """Rotate MOON_ME vectors [km] to Moon-centred inertial (ICRF axes) at ``et``."""
    return np.einsum("...ji,...j->...i", table_j2000_to_me(et), np.asarray(r_me, dtype=float))


def mci_to_pa(table_j2000_to_pa: RotationTable, et, r_mci) -> np.ndarray:
    """Rotate Moon-centred inertial vectors [km] to MOON_PA at ``et``."""
    return mci_to_me(table_j2000_to_pa, et, r_mci)


def pa_to_mci(table_j2000_to_pa: RotationTable, et, r_pa) -> np.ndarray:
    """Rotate MOON_PA vectors [km] to Moon-centred inertial vectors at ``et``."""
    return me_to_mci(table_j2000_to_pa, et, r_pa)
