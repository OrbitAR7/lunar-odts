"""Two-pass parallel reference arcs: bit-identical output for every worker count, agreement with the single-pass
reference arc, the chain property of the step quantities, and the standard scenario run with both methods."""

import numpy as np
import pytest

from lunar_odts import odts as O
from lunar_odts import parameters as par
from lunar_odts import reference_orbits as ro
from lunar_odts import scenario as SC
from lunar_odts.forces import ForceModel

DAY = 86400.0
SEGMENT_S = 7200.0


@pytest.fixture(scope="module")
def force8(et0, field100):
    return ForceModel.from_spice(et0, et0 + 2 * DAY, n_max=8, field=field100.truncated(8))


@pytest.fixture(scope="module")
def problem(et0, force8):
    """Two S-ELFO satellites over 12 h on a 60 s grid, 2 h segments; the first has 24 sensitivities (gravity
    degrees 2-4, lunar orientation, k2, SRP scale), the second fewer (no gravity of order 4)."""
    et = et0 + 60.0 * np.arange(0, 721)
    xs = list(ro.reference_states("s_elfo")[:2])
    p1 = [par.gravity_parameter(k, n, m) for n in range(2, 5) for m in range(n + 1) for k in ("C", "S")
          if not (k == "S" and m == 0)] + par.pa_rotation_parameters()[:1] + [par.k2_parameter(), par.srp_scale_parameter()]
    p2 = [p for p in p1 if not p.name.endswith("_4")]
    return force8, xs, et, [tuple(p1), tuple(p2)]


@pytest.fixture(scope="module")
def two_pass(problem):
    force, xs, et, ps = problem
    return {w: O.reference_arcs(force, xs, et, ps, SEGMENT_S, workers=w) for w in (1, 3, 8)}


def _fields(arc):
    return arc.states, arc.phi_step, arc.psi_step


def test_bit_identical_for_1_3_and_8_workers(two_pass, problem):
    ps = problem[3]
    assert len(ps[0]) == 24
    for w in (3, 8):
        for a, b, p in zip(two_pass[1], two_pass[w], ps):
            for x, y in zip(_fields(a), _fields(b)):
                assert np.array_equal(x, y)
            assert a.psi_step.shape == (720, 6, len(p)) and a.segment_steps == 120 and a.parameters == p
            assert np.array_equal(a.et, b.et)


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.fixture(scope="module")
def single(problem):
    force, xs, et, ps = problem
    return [O.reference_arc(force, x0, et, p, SEGMENT_S) for x0, p in zip(xs, ps)]


def _compare_to_single(arcs, single):
    worst_x = worst_phi = worst_psi = 0.0
    for arc, ref in zip(arcs, single):
        worst_x = max(worst_x, np.max(np.abs(arc.states - ref.states)))
        worst_phi = max(worst_phi, max(_rel(arc.phi_step[k], ref.phi_step[k]) for k in range(0, 720, 7)))
        worst_psi = max(worst_psi, max(_rel(arc.psi_step[k], ref.psi_step[k]) for k in range(0, 720, 7)))
    return worst_x, worst_phi, worst_psi


def test_step_quantities_agree_with_single_pass_reference_arc(two_pass, single):
    """Phi_k and Psi_k differ from the single pass by at most 1e-7 relative (measured 2e-11 and 3e-8)."""
    x, phi, psi = _compare_to_single(two_pass[1], single)
    print(f"\ntwo-pass against single pass: states {x:.2e} km (max abs), Phi_k {phi:.2e}, Psi_k {psi:.2e}")
    assert phi <= 1e-7
    assert psi <= 1e-7


def test_states_agree_with_single_pass_at_default_tolerance(two_pass, single):
    # Default state_rtol = rtol / 10; at state_rtol = rtol the state-only pass was 8.9e-6 km off (3200 km perilune).
    assert _compare_to_single(two_pass[1], single)[0] <= 1e-6


def test_states_agree_with_single_pass_with_tighter_state_pass(problem, single):
    """With state_rtol = 1e-13 for pass 1 the states are within 1e-6 km of the single pass (measured 5e-8 km)."""
    force, xs, et, ps = problem
    arcs = O.reference_arcs(force, xs, et, ps, SEGMENT_S, workers=2, state_rtol=1e-13)
    x, phi, psi = _compare_to_single(arcs, single)
    print(f"\nstate_rtol 1e-13: states {x:.2e} km, Phi_k {phi:.2e}, Psi_k {psi:.2e}")
    assert x <= 1e-6 and phi <= 1e-7 and psi <= 1e-7


def test_chain_property_against_one_step_propagation(two_pass, problem):
    """Phi_k and Psi_k equal a direct propagation from the pass-1 state over one step (as the assembly test)."""
    force = problem[0]
    idx = [0, 119, 120, 359, 600, 719]
    for arc in two_pass[1]:
        ep, es, ef = O.step_errors(arc, force, idx)
        print(f"\nchain property: Phi {ep.max():.1e}, Psi against differenced sensitivity {ef.max():.1e}")
        assert ep.max() <= 1e-8
        assert ef.max() <= 1e-8


def test_input_validation(problem):
    force, xs, et, ps = problem
    with pytest.raises(ValueError):
        O.reference_arcs(force, xs, et, ps, 7230.0)
    with pytest.raises(ValueError):
        O.reference_arcs(force, xs, et, ps[:1], SEGMENT_S)
    with pytest.raises(ValueError):
        O.reference_arcs(force, xs, et, ps, SEGMENT_S, workers=0)


@pytest.mark.slow
def test_scenario_two_pass_against_single_and_across_workers():
    """S-ELFO A1+A3, 6 satellites, 1 d of data and 6 h of prediction from the cutoffs 6 h and 24 h: P_con agrees between the
    methods to 1e-6 (relative, Frobenius, per satellite and cutoff, at age 0 and at the end of the prediction), and two-pass
    results with 1 and 6 workers are bit-identical."""
    SC.limit_threads(1)
    kw = dict(n_sats=6, data_days=1.0, predict_hours=6.0, cutoffs=[6.0, 24.0], message=None)
    single = SC.run_scenario("s_elfo", "A1+A3", workers=6, arc_method="single", **kw)
    t1 = SC.run_scenario("s_elfo", "A1+A3", workers=1, arc_method="two_pass", **kw)
    t6 = SC.run_scenario("s_elfo", "A1+A3", workers=6, arc_method="two_pass", **kw)
    assert t1.meta["arc_method"] == "two_pass"
    for name in ("P_x", "P_con"):
        assert np.array_equal(getattr(t1, name), getattr(t6, name))
    for g in t1.contrib:
        assert np.array_equal(t1.contrib[g], t6.contrib[g])
    worst = 0.0
    for ic in range(2):
        for i in range(6):
            for ia in (0, -1):
                a, b = t6.P_con[ic, i, ia], single.P_con[ic, i, ia]
                worst = max(worst, np.linalg.norm(a - b) / np.linalg.norm(b))
    print(f"\nscenario two-pass vs single: worst relative P_con difference {worst:.2e}")
    assert worst <= 1e-6
