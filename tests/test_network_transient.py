"""Tests for transient gas flow on a network.

The load-bearing test is the first one: a one-branch network has to
reproduce `simulate_gas_transient` to floating point. That solver is
already validated against an analytic bound, a conservation law, a physical
period and the steady-state solver, so a generalisation that reduces to it
exactly inherits all of it. Everything after that checks the things only a
graph can get wrong -- a header splitting flow, storage attributed to the
wrong node, a loop.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from resx.sim.components import (
    AGA,
    PANHANDLE_B,
    WEYMOUTH,
    Compressor,
    GasPipe,
    LiquidPipe,
    OUTLET_PRESSURE,
)
from resx.sim.fluids import GasProperties, LiquidProperties
from resx.sim.network_transient import (
    DEFAULT_SEGMENTS,
    simulate_network_transient,
    steady_limit_gap,
    step_schedule,
)
from resx.sim.solver import FLOW, GAS, LIQUID, PRESSURE, Network, Node
from resx.sim.transient import GasLine, simulate_gas_transient

GAS_PROPS = GasProperties(gravity=0.65, temperature_r=520.0)


def darcy_pipe(a, b, diameter_in, length_mi, **kw):
    """A branch whose friction model matches the transient momentum equation.

    AGA's transmission factor is F = 2/sqrt(f), so AGA at unit efficiency is
    the Darcy friction factor the transient solver uses. Any other
    correlation is a different friction model and the steady limits differ.
    """
    return GasPipe(a=a, b=b, diameter_in=diameter_in, length_mi=length_mi,
                   roughness_in=0.0007, equation=AGA, efficiency=1.0, **kw)


def single_pipe_network(demand=150e6, inlet=900.0):
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=inlet))
    net.add_node(Node(1, FLOW, withdrawal=demand))
    net.add_branch(darcy_pipe(0, 1, 16.0, 50.0))
    return net


def gathering(n_offtakes, draw=6e6, inlet=1000.0):
    """A trunk out of the plant with a lateral at every station."""
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=inlet, name="plant"))
    previous = 0
    for i in range(1, n_offtakes + 1):
        net.add_node(Node(i, FLOW, withdrawal=0.0))
        net.add_branch(darcy_pipe(previous, i, 16.0, 3.0))
        previous = i
    draws = {}
    for i in range(1, n_offtakes + 1):
        lateral = n_offtakes + i
        net.add_node(Node(lateral, FLOW, withdrawal=draw))
        net.add_branch(darcy_pipe(i, lateral, 8.0, 1.5))
        draws[lateral] = draw
    return net, draws


# ------------------------------------------------- the reduction to 1-D ---


def test_one_branch_network_reproduces_the_single_pipe_solver():
    """The acceptance test for the whole module.

    Same scheme, same grid, same timestep, same boundary conditions: the
    graph solver's matrix is the 1-D solver's matrix, so the histories must
    agree to solver tolerance rather than to engineering tolerance. If this
    ever loosens, the generalisation has stopped being one.
    """
    segments, demand, duration, dt = 40, 150e6, 12 * 3600, 120.0

    line = GasLine(length_mi=50.0, diameter_in=16.0, segments=segments,
                   gas=GAS_PROPS)
    reference = simulate_gas_transient(line, 900.0, lambda t: demand,
                                       duration_s=duration, dt_s=dt)

    result = simulate_network_transient(
        single_pipe_network(demand), duration_s=duration, dt_s=dt,
        segments=segments)

    assert len(result.times_s) == len(reference.times_s)
    want = np.array(reference.outlet_pressure_psia)
    got = np.array(result.pressures_psia[1])
    assert np.max(np.abs(want - got) / want) < 1e-8


def test_the_mesh_is_the_one_dimensional_grid_on_one_branch():
    """n segments on one branch is n+1 nodes and n faces -- the staggered
    grid, not something coincidentally the same size."""
    result = simulate_network_transient(single_pipe_network(), duration_s=600.0,
                                        dt_s=60.0, segments=12)
    assert result.mesh_nodes == 13
    assert result.mesh_faces == 12


# ------------------------------------------------------- conservation -----


@pytest.mark.parametrize("n_offtakes", [2, 5, 12])
def test_mass_balance_closes_on_a_gathering_network(n_offtakes):
    """M2's acceptance criterion is under 0.5% over the run. Line pack change
    has to equal everything injected minus everything withdrawn; a scheme
    that leaks mass gives plausible pressure histories that mean nothing."""
    net, draws = gathering(n_offtakes)
    schedule = step_schedule(draws, {k: 11e6 for k in draws}, 4 * 3600)
    result = simulate_network_transient(
        net, duration_s=12 * 3600, dt_s=60.0, segments=6, schedule=schedule)
    assert result.mass_balance_error < 0.005


def test_nothing_drifts_under_constant_demand():
    """Constant boundary conditions must produce a flat run. A scheme that
    bleeds pressure slowly is only visible on a long one."""
    net, _ = gathering(5)
    result = simulate_network_transient(net, duration_s=24 * 3600, dt_s=120.0,
                                        segments=6)
    for nid, history in result.pressures_psia.items():
        first, last = history[0], history[-1]
        assert abs(last - first) / first < 0.005, nid
    pack = result.line_pack_scf
    assert abs(pack[-1] - pack[0]) / pack[0] < 0.005


# ------------------------------------------- what only a graph can do -----


def test_a_header_splits_flow_between_two_laterals():
    """The case the single-pipe solver cannot express at all. The bigger
    lateral draw must sit at the lower pressure, and the header between
    them."""
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=1000.0))
    net.add_node(Node(1, FLOW, withdrawal=0.0))          # header
    net.add_node(Node(2, FLOW, withdrawal=30e6))         # small offtake
    net.add_node(Node(3, FLOW, withdrawal=90e6))         # large offtake
    net.add_branch(darcy_pipe(0, 1, 16.0, 20.0))
    net.add_branch(darcy_pipe(1, 2, 10.0, 10.0))
    net.add_branch(darcy_pipe(1, 3, 10.0, 10.0))

    result = simulate_network_transient(net, duration_s=8 * 3600, dt_s=120.0,
                                        segments=6)
    final = result.final_pressures_psia()
    assert final[0] > final[1] > final[2] > final[3]
    assert result.mass_balance_error < 0.005


def test_a_loop_carries_flow_both_ways_round():
    """Two parallel paths to the same offtake deliver more than either alone,
    which is the property a tree-only solver gets wrong."""
    def ring(with_second_path):
        net = Network(phase=GAS, fluid=GAS_PROPS)
        net.add_node(Node(0, PRESSURE, pressure_psia=1000.0))
        net.add_node(Node(1, FLOW, withdrawal=0.0))
        net.add_node(Node(2, FLOW, withdrawal=50e6))
        net.add_branch(darcy_pipe(0, 1, 12.0, 10.0))
        net.add_branch(darcy_pipe(1, 2, 12.0, 10.0))
        if with_second_path:
            net.add_branch(darcy_pipe(0, 2, 12.0, 22.0))
        return net

    one = simulate_network_transient(ring(False), duration_s=8 * 3600,
                                     dt_s=120.0, segments=6)
    two = simulate_network_transient(ring(True), duration_s=8 * 3600,
                                     dt_s=120.0, segments=6)
    assert two.final_pressures_psia()[2] > one.final_pressures_psia()[2]
    assert two.mass_balance_error < 0.005


def test_line_pack_rises_when_demand_falls():
    """Storage is the whole point of a transient run: cutting the draw has to
    repack the line rather than only lifting the pressure."""
    net, draws = gathering(5, draw=10e6)
    schedule = step_schedule(draws, {k: 2e6 for k in draws}, 2 * 3600)
    result = simulate_network_transient(
        net, duration_s=10 * 3600, dt_s=120.0, segments=6, schedule=schedule)
    early = result.line_pack_scf[5]
    assert result.line_pack_scf[-1] > early


# -------------------------------------------------- the steady limit ------


def test_darcy_branches_settle_onto_the_steady_solver():
    """Two independent solvers, one time-marching and one Newton, have to
    agree once the transient settles -- but only where they share a friction
    model. AGA at unit efficiency is the Darcy factor this scheme uses."""
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=900.0))
    net.add_node(Node(1, FLOW, withdrawal=60e6))
    net.add_node(Node(2, FLOW, withdrawal=60e6))
    net.add_branch(darcy_pipe(0, 1, 16.0, 25.0))
    net.add_branch(darcy_pipe(1, 2, 12.0, 15.0))

    gap = steady_limit_gap(net, duration_s=36 * 3600, dt_s=180.0, segments=6)
    assert gap["steady_converged"]
    assert gap["worst"] < 0.01


def test_a_different_correlation_is_reported_not_hidden():
    """A Weymouth branch is a different friction model from the momentum
    equation's Darcy factor, so the steady limits genuinely differ. The gap
    has to be visible, because a caller who assumes it is zero is reading a
    number that is wrong by whatever the correlations disagree by."""
    def case(equation, efficiency):
        net = Network(phase=GAS, fluid=GAS_PROPS)
        net.add_node(Node(0, PRESSURE, pressure_psia=900.0))
        net.add_node(Node(1, FLOW, withdrawal=60e6))
        net.add_node(Node(2, FLOW, withdrawal=60e6))
        net.add_branch(GasPipe(a=0, b=1, diameter_in=16.0, length_mi=25.0,
                               equation=equation, efficiency=efficiency))
        net.add_branch(GasPipe(a=1, b=2, diameter_in=12.0, length_mi=15.0,
                               equation=equation, efficiency=efficiency))
        return net

    darcy = steady_limit_gap(case(AGA, 1.0), duration_s=36 * 3600, dt_s=180.0,
                             segments=6)["worst"]
    weymouth = steady_limit_gap(case(WEYMOUTH, 1.0), duration_s=36 * 3600,
                                dt_s=180.0, segments=6)["worst"]
    panhandle = steady_limit_gap(case(PANHANDLE_B, 0.92), duration_s=36 * 3600,
                                 dt_s=180.0, segments=6)["worst"]
    assert weymouth > darcy * 3.0
    assert panhandle > darcy


# --------------------------------------------------------- limits ---------


def test_an_undeliverable_demand_is_reported_not_clamped():
    """The scheme can always return numbers; what it must not do is return
    numbers from below the pressure floor as though they were a forecast."""
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=300.0))
    net.add_node(Node(1, FLOW, withdrawal=0.0))
    net.add_branch(darcy_pipe(0, 1, 6.0, 60.0))
    schedule = step_schedule({1: 5e6}, {1: 900e6}, 600.0)

    result = simulate_network_transient(net, duration_s=6 * 3600, dt_s=60.0,
                                        segments=6, schedule=schedule)

    assert result.floor_reached_at_s > 0.0
    assert result.notes
    assert "not a prediction" in result.notes[0]
    assert min(result.pressures_psia[1]) >= 14.6


def test_a_control_device_is_refused_rather_than_ignored():
    """A compressor imposes a condition the staggered scheme has no unknown
    for. Simulating the network without it would silently answer a different
    question."""
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=800.0))
    net.add_node(Node(1, FLOW, withdrawal=0.0))
    net.add_node(Node(2, FLOW, withdrawal=40e6))
    net.add_branch(darcy_pipe(0, 1, 12.0, 10.0))
    net.add_control(Compressor(a=1, b=2, mode=OUTLET_PRESSURE, setpoint=1200.0))

    with pytest.raises(ValueError, match="control device"):
        simulate_network_transient(net, duration_s=3600.0, dt_s=60.0)


def test_a_liquid_branch_is_refused():
    net = Network(phase=GAS, fluid=GAS_PROPS)
    net.add_node(Node(0, PRESSURE, pressure_psia=800.0))
    net.add_node(Node(1, FLOW, withdrawal=100.0))
    net.add_branch(LiquidPipe(a=0, b=1, diameter_in=8.0, length_mi=5.0))
    with pytest.raises(ValueError, match="GasPipe"):
        simulate_network_transient(net, duration_s=3600.0, dt_s=60.0)


def test_a_liquid_network_is_refused():
    net = Network(phase=LIQUID, fluid=LiquidProperties(api_gravity=35.0,
                                                       temperature_r=560.0))
    net.add_node(Node(0, PRESSURE, pressure_psia=800.0))
    net.add_node(Node(1, FLOW, withdrawal=100.0))
    net.add_branch(LiquidPipe(a=0, b=1, diameter_in=8.0, length_mi=5.0))
    with pytest.raises(ValueError, match="gas only"):
        simulate_network_transient(net, duration_s=3600.0, dt_s=60.0)


@pytest.mark.parametrize("bad", [{"segments": 0}, {"dt_s": 0.0}, {"dt_s": -60.0}])
def test_nonsense_discretisation_is_refused(bad):
    kwargs = {"duration_s": 3600.0, "dt_s": 60.0, "segments": DEFAULT_SEGMENTS}
    kwargs.update(bad)
    with pytest.raises(ValueError):
        simulate_network_transient(single_pipe_network(), **kwargs)


# ------------------------------------------------------------ profiles ----


def test_a_branch_profile_runs_from_a_to_b():
    """The profile is what a UI colours the pipe with, so its order has to be
    the branch's own direction and its ends have to be the branch's nodes."""
    result = simulate_network_transient(single_pipe_network(), duration_s=3600.0,
                                        dt_s=120.0, segments=10,
                                        profile_every=10)
    branch = single_pipe_network().branches[0]
    profiles = next(iter(result.branch_profiles.values()))
    assert profiles
    t, pressures = profiles[-1]
    assert len(pressures) == 11
    # Gas flows from the fixed-pressure end downhill in pressure.
    assert pressures[0] > pressures[-1]
    assert all(math.isfinite(v) for v in pressures)
