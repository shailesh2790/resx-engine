"""Two-phase waterflood, checked against things known without this code.

Three independent anchors, none of them this module's own output: the
Buckley-Leverett closed form for the front, a conservation law for the water,
and an invariant that falls out of the scheme itself -- with total mobility
held constant the pressure field cannot depend on saturation, which is the
only way to test that the mobility coupling is wired the right way round.

The fourth group is the refusals. A reservoir simulator that quietly returns
numbers for a case it cannot represent is worse than one that stops.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from resx.reservoir.synthetic import Grid, Well
from resx.reservoir.waterflood import (
    RelativePermeability,
    buckley_leverett,
    one_dimensional_area,
    one_dimensional_case,
    simulate_waterflood,
)


def five_spot(cells=21, perm=150.0):
    """Four injectors round one producer: the pattern mature fields run."""
    grid = Grid(nx=cells, ny=cells, dx_ft=100.0, dy_ft=100.0,
                thickness_ft=25.0, porosity=0.2,
                permeability_md=np.full((cells, cells), perm))
    mid, edge = cells // 2, cells // 5
    injectors = [
        Well(name="I-1", ix=edge, iy=edge),
        Well(name="I-2", ix=cells - 1 - edge, iy=edge),
        Well(name="I-3", ix=edge, iy=cells - 1 - edge),
        Well(name="I-4", ix=cells - 1 - edge, iy=cells - 1 - edge),
    ]
    return grid, injectors, [Well(name="P-1", ix=mid, iy=mid)]


# ------------------------------------------ relative permeability --------


def test_the_curves_hit_their_endpoints():
    rel = RelativePermeability()
    assert rel.water(rel.swc) == pytest.approx(0.0)
    assert rel.oil(1.0 - rel.sor) == pytest.approx(0.0)
    assert rel.water(1.0 - rel.sor) == pytest.approx(rel.krw_max)
    assert rel.oil(rel.swc) == pytest.approx(rel.kro_max)


def test_fractional_flow_runs_from_no_water_to_all_water():
    rel = RelativePermeability()
    assert rel.fractional_flow(rel.swc) == pytest.approx(0.0)
    assert rel.fractional_flow(1.0 - rel.sor) == pytest.approx(1.0)
    sweep = np.linspace(rel.swc, 1.0 - rel.sor, 60)
    cut = rel.fractional_flow(sweep)
    assert np.all(np.diff(cut) >= -1e-12), "water cut must not fall as water rises"


def test_fractional_flow_is_finite_where_nothing_moves():
    """Below connate water and above residual oil both phases are immobile,
    so the ratio is 0/0. A NaN there propagates into every neighbouring
    cell's flux and the whole field goes blank two steps later."""
    rel = RelativePermeability()
    for s in (-0.5, 0.0, rel.swc - 1e-9, 1.0 - rel.sor + 1e-9, 1.0, 1.5):
        assert math.isfinite(float(rel.fractional_flow(s)))


def test_a_less_viscous_oil_is_swept_better():
    """Mobility ratio is the whole story of a waterflood: thick oil fingers
    and thin oil sweeps. If this is the wrong way round the model will
    recommend the opposite of the right thing."""
    thin = RelativePermeability(mu_oil_cp=1.0)
    thick = RelativePermeability(mu_oil_cp=20.0)
    at_half = 0.5
    assert thin.fractional_flow(at_half) < thick.fractional_flow(at_half)


@pytest.mark.parametrize("bad", [
    {"swc": 0.6, "sor": 0.6},
    {"nw": 0.0},
    {"no": -1.0},
    {"mu_water_cp": 0.0},
])
def test_impossible_curves_are_refused(bad):
    with pytest.raises(ValueError):
        RelativePermeability(**bad)


# ------------------------------------------------ Buckley-Leverett -------


def test_the_welge_construction_lands_inside_the_movable_range():
    rel = RelativePermeability()
    front = buckley_leverett(rel, 1000.0, 2000.0, 0.2, 300.0)
    assert rel.swc < front.shock_saturation < 1.0 - rel.sor
    assert front.shock_speed_dfw > 1.0, (
        "the shock must outrun the average injected velocity")


def test_the_tangent_condition_actually_holds_at_the_shock():
    """Checked directly rather than trusting the search: at the shock the
    secant from connate water equals the local slope."""
    rel = RelativePermeability()
    s = buckley_leverett(rel, 1000.0, 2000.0, 0.2, 300.0).shock_saturation
    secant = float(rel.fractional_flow(s)) / (s - rel.swc)
    slope = float(rel.dfw_dsw(s))
    assert secant == pytest.approx(slope, rel=1e-3)


def test_the_simulated_front_arrives_when_the_closed_form_says():
    """The load-bearing test. A 1D flood has an analytic breakthrough time;
    the simulator has to land on it, and slightly early because numerical
    dispersion smears a sharp front forward."""
    rel = RelativePermeability()
    grid, injectors, producers = one_dimensional_case(cells=200,
                                                      length_ft=1000.0)
    total_rate = 300.0
    analytic = buckley_leverett(rel, 1000.0, one_dimensional_area(grid),
                                grid.porosity, total_rate)

    result = simulate_waterflood(
        grid, injectors, producers, rel=rel,
        injection_bpd=total_rate / len(injectors),
        producer_bhp_psia=1500.0, days=500.0, report_days=5.0,
        snapshots=False)

    simulated = result.breakthrough_days(0.01)
    assert simulated > 0.0, "the flood never broke through"
    ratio = simulated / analytic.breakthrough_days
    assert 0.9 <= ratio <= 1.05, (
        "breakthrough %.1f d against an analytic %.1f d (ratio %.3f)"
        % (simulated, analytic.breakthrough_days, ratio))


def test_injecting_harder_breaks_through_sooner():
    rel = RelativePermeability()
    previous = None
    for rate in (120.0, 300.0, 600.0):
        grid, injectors, producers = one_dimensional_case(cells=120)
        result = simulate_waterflood(
            grid, injectors, producers, rel=rel,
            injection_bpd=rate / len(injectors), days=900.0,
            report_days=10.0, snapshots=False)
        day = result.breakthrough_days(0.01)
        assert day > 0.0
        if previous is not None:
            assert day < previous
        previous = day


# ---------------------------------------------------- conservation ------


@pytest.mark.parametrize("case", ["line", "five-spot"])
def test_water_is_conserved(case):
    """Water in place has to change by injection minus production. The two
    sides are accumulated independently -- one from the saturation field, one
    from the well rates -- so agreement is evidence rather than arithmetic."""
    rel = RelativePermeability()
    if case == "line":
        grid, injectors, producers = one_dimensional_case(cells=100)
        rate = 100.0
    else:
        grid, injectors, producers = five_spot()
        rate = 200.0

    result = simulate_waterflood(grid, injectors, producers, rel=rel,
                                 injection_bpd=rate, days=1200.0,
                                 report_days=30.0, snapshots=False)
    assert result.mass_balance_error < 1e-9, result.mass_balance_error


def test_saturation_stays_physical_everywhere():
    rel = RelativePermeability()
    grid, injectors, producers = five_spot()
    result = simulate_waterflood(grid, injectors, producers, rel=rel,
                                 injection_bpd=250.0, days=1500.0,
                                 report_days=50.0)
    for _, field in result.saturation:
        assert np.all(field >= rel.swc - 1e-12)
        assert np.all(field <= 1.0 - rel.sor + 1e-12)
        assert np.all(np.isfinite(field))


# ------------------------------------------- the mobility coupling ------


def test_constant_total_mobility_leaves_pressure_independent_of_saturation():
    """The invariant that tests the coupling is wired the right way round.

    With linear curves, unit endpoints and equal viscosities the total
    mobility is krw/mu + kro/mu = 1/mu everywhere, regardless of saturation.
    The pressure equation then has no saturation in it, so two runs starting
    from different water saturations must produce the same pressure field. If
    mobility were applied to the wrong phase, or upwinded on the wrong side,
    this is where it shows.
    """
    rel = RelativePermeability(swc=0.0, sor=0.0, nw=1.0, no=1.0,
                               krw_max=1.0, kro_max=1.0,
                               mu_water_cp=2.0, mu_oil_cp=2.0)
    grid, injectors, producers = one_dimensional_case(cells=60)
    runs = []
    for start in (0.0, 0.35, 0.8):
        result = simulate_waterflood(
            grid, injectors, producers, rel=rel, injection_bpd=80.0,
            days=10.0, report_days=10.0, initial_water=start)
        runs.append(result.pressure[0][1])

    for other in runs[1:]:
        assert np.allclose(runs[0], other, rtol=1e-10, atol=1e-8)


def test_a_high_permeability_streak_breaks_through_early():
    """The reason a waterflood optimiser exists. A thief zone short-circuits
    injection to a producer, and a model that misses it recommends more
    injection into the channel."""
    rel = RelativePermeability()
    cells = 80
    uniform = np.full((3, cells), 120.0)
    streaked = uniform.copy()
    streaked[1, :] = 1800.0           # the middle row is the thief

    days = []
    for permeability in (uniform, streaked):
        grid = Grid(nx=cells, ny=3, dx_ft=12.5, dy_ft=100.0,
                    thickness_ft=20.0, porosity=0.2,
                    permeability_md=permeability)
        injectors = [Well(name="I-%d" % i, ix=0, iy=i) for i in range(3)]
        producers = [Well(name="P-%d" % i, ix=cells - 1, iy=i)
                     for i in range(3)]
        result = simulate_waterflood(grid, injectors, producers, rel=rel,
                                     injection_bpd=100.0, days=700.0,
                                     report_days=10.0, snapshots=False)
        days.append(result.breakthrough_days(0.01))

    assert days[1] > 0.0 and days[0] > 0.0
    assert days[1] < days[0], (
        "the streaked case broke through at %.0f d and the uniform one at "
        "%.0f d" % (days[1], days[0]))


# ------------------------------------------------------- refusals -------


def test_a_flood_with_no_injector_or_no_producer_is_refused():
    grid, injectors, producers = one_dimensional_case(cells=20)
    with pytest.raises(ValueError, match="injector"):
        simulate_waterflood(grid, [], producers)
    with pytest.raises(ValueError, match="producer"):
        simulate_waterflood(grid, injectors, [])


@pytest.mark.parametrize("bad", [
    {"days": 0.0},
    {"report_days": -5.0},
    {"cfl": 0.0},
    {"cfl": 1.4},
])
def test_nonsense_timestepping_is_refused(bad):
    grid, injectors, producers = one_dimensional_case(cells=20)
    kwargs = {"days": 100.0, "report_days": 10.0}
    kwargs.update(bad)
    with pytest.raises(ValueError):
        simulate_waterflood(grid, injectors, producers, **kwargs)


def test_an_initial_saturation_outside_the_movable_range_is_refused():
    grid, injectors, producers = one_dimensional_case(cells=20)
    with pytest.raises(ValueError, match="movable range"):
        simulate_waterflood(grid, injectors, producers, initial_water=0.95)


def test_an_injection_schedule_must_name_every_injector():
    grid, injectors, producers = five_spot()
    with pytest.raises(ValueError, match="one value per injector"):
        simulate_waterflood(grid, injectors, producers,
                            injection_bpd=[100.0, 200.0], days=60.0,
                            report_days=30.0)


def test_a_schedule_can_be_a_callable():
    """Rates change every few years in a real field, so the schedule has to
    be a function of time and not a constant."""
    grid, injectors, producers = one_dimensional_case(cells=40)
    seen = []

    def schedule(day):
        seen.append(day)
        return [40.0 if day < 100.0 else 90.0] * len(injectors)

    result = simulate_waterflood(grid, injectors, producers,
                                 injection_bpd=schedule, days=200.0,
                                 report_days=20.0, snapshots=False)
    assert seen, "the schedule was never consulted"
    early = result.injection_rate[0].sum()
    late = result.injection_rate[-1].sum()
    assert late > early
    assert result.mass_balance_error < 1e-9
