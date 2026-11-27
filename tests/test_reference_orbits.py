"""Tests for lunar_odts.reference_orbits."""

import numpy as np
import pytest
import spiceypy as sp

from lunar_odts import constants as K
from lunar_odts import reference_orbits as RO
from lunar_odts import spice


def test_default_epoch_matches_spice(requires_data):
    requires_data("naif0012.tls")
    with spice.kernel_set("de440"):
        assert sp.str2et("2026-03-01 TDB") == RO.DEFAULT_ET0


def test_jd_from_et():
    assert RO.jd_from_et(0.0) == 2451545.0
    assert RO.jd_from_et(86400.0) == 2451546.0


@pytest.mark.parametrize("design", RO.DESIGNS)
def test_states_reproduce_lunarnav_exactly(design):
    from lunarnav import constellation as lc
    from lunarnav.propagate import elements_to_mci

    const = lc.s_elfo(n_sats=6, n_planes=3) if design == "s_elfo" else lc.clfo(n_sats=6, n_planes=3)
    jd0 = 2451545.0 + RO.DEFAULT_ET0 / 86400.0
    states = RO.reference_states(design)
    assert states.shape == (6, 6)
    for k, el in enumerate(const.elements):
        r, v = elements_to_mci(el, jd0, "orbit_plane")
        assert np.array_equal(states[k, :3], r) and np.array_equal(states[k, 3:], v)
    assert RO.reference_elements(design) == list(const.elements)


def test_vis_viva_semi_major_axis():
    mu = K.GRGM1200A_GM_KM3_S2
    for design, period_h in (("s_elfo", 24.0), ("clfo", 12.0)):
        for s in RO.reference_states(design):
            a = 1.0 / (2.0 / np.linalg.norm(s[:3]) - (s[3:] @ s[3:]) / mu)
            period = 2 * np.pi * np.sqrt(a**3 / mu) / 3600.0
            assert period == pytest.approx(period_h, rel=1e-9)


def test_other_epoch_changes_states_and_bad_design():
    a = RO.reference_states("s_elfo")
    b = RO.reference_states("s_elfo", et0=RO.DEFAULT_ET0 + 30 * 86400.0)
    assert not np.allclose(a, b)
    with pytest.raises(ValueError):
        RO.reference_states("walker")
