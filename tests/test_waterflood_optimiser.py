"""Ranking what to do with a waterflood, and the discipline that makes it safe.

The rule under test is PRD v3's rule for the whole physical-AI layer: a
learned model may propose, but only the physics engine may confirm. Here the
CRM fit proposes a shortlist and the full simulator judges it, and the tests
that matter are the ones that would fail if that order were ever reversed --
if a candidate reached the ranking unsimulated, or if the screening model's
own estimate were used as the score.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from resx.reservoir.optimise import (
    Economics,
    net_present_value,
    optimise_waterflood,
)
from resx.reservoir.synthetic import Grid, Well
from resx.reservoir.waterflood import RelativePermeability


def thief_field(n=17, background=150.0, channel=1500.0):
    """A pattern with a high-permeability streak through the middle.

    The streak is what makes the exercise meaningful: it short-circuits
    injection to whichever producer sits on it, so there is a right answer
    and a wrong one rather than five equivalent wells.
    """
    permeability = np.full((n, n), background)
    if channel > background:
        for i in range(n):
            lo = max(0, i - 1)
            permeability[lo:i + 2, lo:i + 2] = channel
    grid = Grid(nx=n, ny=n, dx_ft=100.0, dy_ft=100.0, thickness_ft=25.0,
                porosity=0.2, permeability_md=permeability)
    edge, mid = n // 5, n // 2
    injectors = [
        Well(name="I-1", ix=edge, iy=edge),
        Well(name="I-2", ix=n - 1 - edge, iy=edge),
        Well(name="I-3", ix=edge, iy=n - 1 - edge),
        Well(name="I-4", ix=n - 1 - edge, iy=n - 1 - edge),
    ]
    producers = [
        Well(name="P-1", ix=mid, iy=edge),
        Well(name="P-2", ix=edge, iy=mid),
        Well(name="P-3", ix=n - 1 - edge, iy=mid),
        Well(name="P-centre", ix=mid, iy=mid),
    ]
    return grid, injectors, producers


def quick(**kwargs):
    grid, injectors, producers = thief_field()
    options = dict(years=6.0, report_days=180.0, base_injection_bpd=300.0)
    options.update(kwargs)
    return optimise_waterflood(grid, injectors, producers, **options)


# ------------------------------------------------------------- NPV ------


def test_front_loaded_oil_is_worth_more_than_the_same_barrels_later():
    """If this fails, discounting is not happening and every plan that defers
    production looks as good as one that does not."""

    class Fake:
        def __init__(self, early):
            self.times_days = np.array([0.0, 365.0, 730.0])
            high, low = (900.0, 100.0) if early else (100.0, 900.0)
            self.oil_rate = np.array([[high], [low], [low]])
            self.water_rate = np.zeros((3, 1))
            self.injection_rate = np.zeros((3, 1))

    econ = Economics(water_cost=0.0, injection_cost=0.0)
    assert net_present_value(Fake(True), econ) > net_present_value(Fake(False), econ)


def test_water_costs_money_or_a_shut_in_can_never_pay():
    """The term most screening tools leave out. With free water handling,
    shutting in a producer only ever loses its oil."""
    class Fake:
        times_days = np.array([0.0, 365.0])
        oil_rate = np.array([[100.0], [100.0]])
        water_rate = np.array([[2000.0], [2000.0]])
        injection_rate = np.array([[2500.0], [2500.0]])

    free = net_present_value(Fake(), Economics(water_cost=0.0,
                                               injection_cost=0.0))
    costly = net_present_value(Fake(), Economics(water_cost=4.0,
                                                 injection_cost=1.0))
    assert costly < free


@pytest.mark.parametrize("bad", [
    {"oil_price": 0.0},
    {"water_cost": -1.0},
    {"discount_rate": 2.0},
])
def test_impossible_economics_are_refused(bad):
    with pytest.raises(ValueError):
        Economics(**bad)


# ------------------------------------------- screen, then simulate ------


def test_every_candidate_was_actually_simulated():
    """The load-bearing test. A candidate reaches the ranking only by way of
    the full simulator, so each one carries its own mass-balance error -- and
    a plan whose water does not balance cannot have been simulated."""
    report = quick()
    assert len(report.candidates) >= 4
    for candidate in report.candidates:
        assert candidate.mass_balance_error < 1e-6, candidate.label
        assert candidate.oil_bbl > 0.0
        assert candidate.injected_bbl > 0.0


def test_the_baseline_is_always_one_of_the_candidates():
    """Carrying on unchanged has to be on the list, or the optimiser cannot
    report that doing nothing was best -- which is sometimes the answer."""
    report = quick()
    assert report.baseline is not None
    assert report.baseline in report.candidates
    assert report.baseline.label == "Current plan"
    assert report.baseline.shut_in == []


def test_the_winner_is_the_highest_simulated_npv():
    report = quick()
    assert report.best is not None
    assert report.best.npv == max(c.npv for c in report.candidates)


def test_the_screening_model_finds_the_well_on_the_channel():
    """CRM's job here. The centre producer sits on the thief streak, so it
    cycles injected water and should score highest -- which is a different
    question from which has the highest water cut."""
    report = quick()
    worst = max(report.cycling_score, key=report.cycling_score.get)
    assert worst == "P-centre", report.cycling_score
    assert report.cycling_score["P-centre"] > 2.0 * max(
        v for k, v in report.cycling_score.items() if k != "P-centre")


def test_shutting_in_the_cycler_beats_carrying_on():
    """The commercial claim, as a test. On a field with a thief channel there
    is money in shutting the cycling producer, and the simulator has to find
    it rather than the screening model asserting it."""
    report = quick()
    assert report.uplift > 0.0, report.describe()
    assert report.best is not report.baseline
    assert "P-centre" in report.best.shut_in


def test_a_homogeneous_field_offers_less_than_a_channelled_one():
    """A sanity check on the premise. With no thief channel the producers are
    near-equivalent and there is far less to win by choosing between them."""
    grid, injectors, producers = thief_field(channel=150.0)
    flat = optimise_waterflood(grid, injectors, producers, years=6.0,
                               report_days=180.0)
    channelled = quick()
    assert channelled.uplift > flat.uplift


def test_the_fit_quality_is_reported_rather_than_hidden():
    """A screening model that fitted badly should not be trusted to choose
    the shortlist, and the caller is owed the number either way."""
    report = quick()
    assert report.crm_rmse >= 0.0
    assert report.connectivity is not None
    assert report.connectivity.shape[0] == 4     # four injectors


# -------------------------------------------------------- refusals -----


def test_optimising_needs_something_to_choose_between():
    grid, injectors, producers = thief_field()
    with pytest.raises(ValueError, match="at least two"):
        optimise_waterflood(grid, injectors, producers[:1], years=2.0)


def test_a_flood_with_no_injector_is_refused():
    grid, injectors, producers = thief_field()
    with pytest.raises(ValueError, match="injector"):
        optimise_waterflood(grid, [], producers, years=2.0)


def test_candidates_arrive_as_they_finish():
    """A ten-plan study takes long enough that a caller needs to show
    progress, so the callback fires per candidate rather than at the end."""
    seen = []
    report = quick(on_candidate=lambda c, k: seen.append((k, c.label)))
    assert len(seen) == len(report.candidates)
    assert [k for k, _ in seen] == list(range(1, len(seen) + 1))
