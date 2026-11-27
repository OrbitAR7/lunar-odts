"""GPS constellation, antenna pattern, link budget, visibility and pseudorange noise."""

import math

import numpy as np
import pytest
import spiceypy as sp
from scipy.integrate import quad

from lunar_odts import constants as K
from lunar_odts import gnss as G
from lunar_odts import spice


# --------------------------------------------------------------------------------------------
# constellation
# --------------------------------------------------------------------------------------------
# Table A.2-3 (1 Jan 2017 00:00 UTC) and A.2-5 (1 Jan 2018) of the SPS Performance Standard, 5th ed.,
# argument of latitude for slots A1..A4, B1, F4 and RAAN of planes A, B, F.
A23 = {"A1": 239.68, "A2": 133.34, "A3": 343.24, "A4": 13.36, "B1": 52.52, "F4": 106.90}
A25 = {"A1": 268.55, "A2": 162.21, "A3": 12.11, "A4": 42.23, "B1": 81.39}
A25_RAAN = {"A": 274.18, "B": 334.18}


def test_table_epoch_and_size():
    assert len(G.GPS_SLOTS) == 24
    assert sorted({v[0] for v in G.GPS_SLOTS.values()}) == [48.85, 108.85, 168.85, 228.85, 288.85, 348.85]
    with spice.kernel_set("de440"):
        assert G.GPS_TABLE_EPOCH_ET == pytest.approx(sp.str2et("2016-12-31 23:59:43 UTC"), abs=1e-6)


def test_propagation_recipe_reproduces_the_standards_table():
    """The recipe applied to Table 3.2-1 moved to 2018-01-01 00:00 UTC reproduces Table A.2-5 (the
    standard's own example of the propagation) to 0.02 deg (the tables are rounded to 0.01 deg and
    Table 3.2-1 is at an epoch 18 s earlier than Table A.2-3; measured 0.009 deg)."""
    with spice.kernel_set("de440"):
        et18 = sp.str2et("2018-01-01 00:00:00 UTC")
    c = G.GpsConstellation.nominal(et18)
    worst = 0.0
    for slot, u in A25.items():
        k = c.names.index(slot)
        du = (math.degrees(c.u0[k]) - u + 180.0) % 360.0 - 180.0
        worst = max(worst, abs(du))
    for slot, r in A25_RAAN.items():
        k = c.names.index(slot + "1")
        worst = max(worst, abs(math.degrees(c.raan[k]) - r))
    assert worst <= 0.02


def test_orbit_geometry():
    c = G.GpsConstellation.nominal(536500851.18 + 1e8)
    et = np.array([c.et_ref, c.et_ref + 3600.0, c.et_ref + 40000.0])
    r, v = c.state(et)
    assert np.allclose(np.linalg.norm(r, axis=-1), 26559.8, rtol=1e-14)
    # circular velocity, and r perpendicular to v
    assert np.allclose(np.linalg.norm(v, axis=-1), math.sqrt(K.GM_EARTH / 26559.8), rtol=1e-13)
    assert np.abs(np.sum(r * v, axis=-1)).max() < 1e-9
    # inclination 55 deg: angular momentum direction z component
    h = np.cross(r, v)
    assert np.allclose(h[..., 2] / np.linalg.norm(h, axis=-1), math.cos(math.radians(55.0)), atol=1e-14)
    # velocity is the derivative of the position
    h_ = 0.5
    rp, _ = c.state(et + h_)
    rm, _ = c.state(et - h_)
    assert np.allclose((rp - rm) / (2 * h_), v, atol=1e-8)
    # period of the two-body motion about 11 h 58 min
    assert 2 * math.pi / c.n_rad_s == pytest.approx(43077.27, abs=0.01)


# --------------------------------------------------------------------------------------------
# antenna pattern and link budget
# --------------------------------------------------------------------------------------------
def test_pattern_table_shape():
    a = np.array([x for x, _ in G.TX_PATTERN_DEG_DBI])
    assert a[0] == 0.0 and a[-1] == 90.0 and np.all(np.diff(a) > 0) and np.diff(a).max() <= 5.0
    g = np.array([y for _, y in G.TX_PATTERN_DEG_DBI])
    assert g[:7].min() > 12.0                                    # main lobe above 12 dBi to 16 deg
    assert np.all(g[a >= 25.0] < 0.0)                            # side lobes below 0 dBi
    assert G.tx_gain_dbi(math.radians(13.8)) == pytest.approx(14.8, abs=0.05)
    assert G.tx_gain_dbi(math.radians(10.5)) == pytest.approx(0.5 * (14.4 + 14.9) - 0.0, abs=0.2)
    assert G.tx_gain_dbi(math.radians(91.0)) == -np.inf


def test_free_space_loss_hand_value():
    lam = 299792458.0 / 1575.42e6
    hand = 20.0 * math.log10(4.0 * math.pi * 1.0e6 / lam)        # 1000 km
    assert G.free_space_loss_db(1000.0) == pytest.approx(hand, rel=1e-14)
    assert hand == pytest.approx(156.4, abs=0.1)
    assert G.free_space_loss_db(2000.0) - G.free_space_loss_db(1000.0) == pytest.approx(20 * math.log10(2.0), rel=1e-12)


def test_link_budget_terms_add_up():
    b = G.link_budget(380000.0, math.radians(10.0), math.radians(5.0), l_sys_db=2.0, shortfall_db=3.0)
    assert b["cn0_dbhz"] == pytest.approx(b["p_tx_dbw"] + b["g_tx_dbi"] - b["l_fs_db"] + b["g_rx_dbi"]
                                          - 2.0 - 3.0 - b["kt_dbw_hz"], abs=1e-12)
    assert b["kt_dbw_hz"] == pytest.approx(10 * math.log10(1.380649e-23 * 290.0), abs=1e-12)
    assert b["g_rx_dbi"] == pytest.approx(14.0 - 12.0 * (5.0 / 40.0) ** 2, abs=1e-12)


def test_surface_user_against_the_minimum_received_power(capsys):
    """GPS L1 C/A at 5 deg elevation for a 3 dBi linearly polarised antenna: IS-GPS-200 minimum -158.5
    dBW (value read from Marquis, Lockheed Martin 2014, slide 20, which quotes it). Budget: transmit 14.3 dBW
    with the pattern gain at the Earth-edge angle, free-space loss, 3 dBi receive gain, 3 dB polarisation
    mismatch of a linear antenna, and the 'other losses' of 1.31 dB of Donaldson et al. Table 2. The
    specification is a minimum, so a few dB above it is expected; limit 3 dB."""
    re_, a = 6378.137, G.GPS_A_KM
    el = math.radians(5.0)
    d = math.sqrt(a**2 - (re_ * math.cos(el)) ** 2) - re_ * math.sin(el)
    eta = math.asin(re_ / a * math.cos(el))
    b = G.link_budget(d, eta, rx_gain_dbi=3.0, l_sys_db=3.0 + 1.31)
    bare = G.link_budget(d, eta, rx_gain_dbi=3.0, l_sys_db=3.0)
    with capsys.disabled():
        print(f"\nsurface user, 5 deg elevation: d = {d:.0f} km, nadir angle {math.degrees(eta):.2f} deg, "
              f"G_tx {float(b['g_tx_dbi']):.2f} dBi, L_fs {float(b['l_fs_db']):.2f} dB, P_rx {float(b['p_rx_dbw']):.2f} dBW "
              f"(without the 1.31 dB other losses {float(bare['p_rx_dbw']):.2f}), spec -158.5")
    assert abs(float(b["p_rx_dbw"]) - (-158.5)) <= 3.0


def test_cn0_at_the_moon_main_lobe_and_side_lobe(capsys):
    """C/N0 at 384 400 km for a satellite at the edge of the Earth's disc as seen from the Moon (main lobe,
    off-boresight about 13.8 deg to 20 deg) and for a side lobe geometry (60 deg off-boresight). Reported."""
    d = 384400.0 - 26559.8
    out = {}
    for name, th in (("main lobe 15 deg", 15.0), ("main lobe 20 deg", 20.0), ("side lobe 40 deg", 40.0), ("side lobe 60 deg", 60.0)):
        out[name] = float(G.link_budget(d, math.radians(th), 0.0)["cn0_dbhz"])
    with capsys.disabled():
        print("\nC/N0 at the Moon, rx on boresight: " + ", ".join(f"{k} {v:.1f}" for k, v in out.items()) + " dB-Hz")
    assert out["main lobe 15 deg"] > out["main lobe 20 deg"] > out["side lobe 40 deg"]
    assert out["main lobe 15 deg"] - out["side lobe 60 deg"] > 15.0


# --------------------------------------------------------------------------------------------
# visibility
# --------------------------------------------------------------------------------------------
def test_gps_visibility_hand_cases():
    r_e = np.array([384400.0, 0.0, 0.0])               # Earth centre in MCI
    # lunar satellite 2000 km from the Moon centre on the Earth side; GPS satellite on the far side of the Earth
    sat = np.array([2500.0, 0.0, 0.0])
    gps_far = r_e + np.array([26559.8, 0.0, 0.0])      # beyond the Earth: blocked by the Earth ball
    gps_side = r_e + np.array([0.0, 26559.8, 0.0])     # on the limb side: clear of the Earth
    v = G.gps_visibility(sat, np.stack([gps_far, gps_side]), r_e)
    assert v.geometric.tolist() == [False, True]
    assert v.visible[1] == (v.cn0_dbhz[1] >= 15.0)
    # satellite on the far side of the Moon from the Earth: the Moon is in the way
    v2 = G.gps_visibility(np.array([-2500.0, 0.0, 0.0]), r_e + np.array([0.0, 26559.8, 0.0]), r_e)
    assert not bool(v2.geometric)
    # a satellite beside the Moon sees the same GPS satellite
    assert bool(G.gps_visibility(np.array([0.0, 2500.0, 0.0]), r_e + np.array([0.0, 26559.8, 0.0]), r_e).geometric)
    v3 = G.gps_visibility(np.array([2500.0, 0.0, 0.0]), np.array([-30000.0, 0.0, 0.0]), r_e)
    assert not bool(v3.geometric)                      # a GPS-like point behind the Moon
    # shortfall lowers C/N0 by exactly its value
    v4 = G.gps_visibility(sat, gps_side, r_e, shortfall_db=10.0)
    v5 = G.gps_visibility(sat, gps_side, r_e)
    assert float(v5.cn0_dbhz - v4.cn0_dbhz) == pytest.approx(10.0, abs=1e-12)
    # main lobe flag uses 23.5 deg
    assert bool(v5.main_lobe) == (float(v5.theta_tx_rad) <= math.radians(23.5))


# --------------------------------------------------------------------------------------------
# DLL noise
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cn0_dbhz", [15.0, 20.0, 30.0])
def test_dll_noise_hand_value(cn0_dbhz):
    cn0 = 10 ** (cn0_dbhz / 10.0)
    b_l, d, t = 0.25, 0.5, 0.02
    var = b_l * d / (2 * cn0) * (1 + 2.0 / ((2 - d) * t * cn0))
    sig_chips = math.sqrt(var)
    assert G.dll_sigma_chips(cn0_dbhz) == pytest.approx(sig_chips, rel=1e-14)
    assert G.pseudorange_sigma_m(cn0_dbhz) == pytest.approx(sig_chips * 299792458.0 / 1.023e6, rel=1e-14)
    coh = math.sqrt(b_l * d / (2 * cn0))
    assert G.dll_sigma_chips(cn0_dbhz, coherent=True) == pytest.approx(coh, rel=1e-14)
    assert G.CHIP_M == pytest.approx(293.05, abs=0.01)


def test_dll_noise_numbers_for_the_record(capsys):
    with capsys.disabled():
        print("\nDLL sigma [m] at 15, 20, 30 dB-Hz: "
              + ", ".join(f"{float(G.pseudorange_sigma_m(c)):.3f}" for c in (15.0, 20.0, 30.0))
              + " (non-coherent); coherent "
              + ", ".join(f"{float(G.pseudorange_sigma_m(c, coherent=True)):.3f}" for c in (15.0, 20.0, 30.0)))


def test_dll_formula_matches_the_spectral_integrals():
    """The closed form (BPSK, infinite bandwidth, early-late spacing d chips) equals the general
    expression with the spectral integrals, evaluated numerically with S(f) = Tc sinc^2(pi f Tc):
    sigma = (1/Tc) sqrt( B int S sin^2(pi f d Tc) / ((2 pi)^2 CN0 [int f S sin(pi f d Tc)]^2) ) x
    sqrt(1 + int S cos^2(pi f d Tc) / (T CN0 [int S cos(pi f d Tc)]^2)). Navipedia, Delay Lock Loop (DLL),
    non-coherent discriminator; the integrals run over +-B_fe/2 with a large B_fe standing for infinity.
    Chips: Tc = 1."""
    d, b_l, t, cn0 = 0.5, 0.25, 0.02, 10 ** (2.0)       # 20 dB-Hz
    bfe = 400.0                                         # [chip rate units]; tails of S decay as 1/f^2
    S = lambda f: (np.sinc(f)) ** 2                     # np.sinc(x) = sin(pi x)/(pi x), Tc = 1
    def I(g):
        # integrand is even; integrate 0..bfe/2 and double; sin/cos oscillate, use many points
        val, _ = quad(lambda f: g(f), 0.0, bfe / 2.0, limit=4000)
        return 2.0 * val
    num = b_l * I(lambda f: S(f) * np.sin(np.pi * f * d) ** 2)
    den = (2 * np.pi) ** 2 * cn0 * I(lambda f: f * S(f) * np.sin(np.pi * f * d)) ** 2
    sq = 1.0 + I(lambda f: S(f) * np.cos(np.pi * f * d) ** 2) / (t * cn0 * I(lambda f: S(f) * np.cos(np.pi * f * d)) ** 2)
    general = math.sqrt(num / den) * math.sqrt(sq)
    closed = float(G.dll_sigma_chips(10 * math.log10(cn0), b_l, d, t))
    print(f'\nDLL closed form {closed:.6e} chips vs integral form {general:.6e}: relative {abs(general / closed - 1):.2e}')
    assert general == pytest.approx(closed, rel=5e-3), (general, closed)
