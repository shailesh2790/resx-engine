"""The station's own files, balanced four ways, and the faults planted in them.

A reconciler cannot be tested on whether its arithmetic adds up, because
arithmetic always adds up. It has to be tested against faults somebody
wrote down first. So the fixture plants five -- a meter drifting, an
input left blank, a pump down for a week, a well quietly off, a well
watering out -- and the tests here ask whether the rules found them, and
on which day.

The other half, and the half that decides whether an engineer still
opens this in week three, is **silence**. A station with no faults
planted must produce no findings at all: not low-confidence ones, not
notes. The meters here carry noise on every one of thirty days, so a
reconciler that compared raw numbers instead of clearing an uncertainty
band would light up on a station where nothing happened. Several tests
below exist only to hold that line.

Two tests are regressions for bugs this fixture caught on its first run,
both of which were silent:

  * `_gap` returned None when asked for a pair in the order opposite to
    the one it stores, which disabled the meter-drift rule entirely --
    the rule the module exists for.
  * the gas sales view added injection, counting lift gas drawn from the
    station's own stream and sent back down a well as production. The
    month's gas balance came out at 374.5 against a true 215.2.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from resx.reconcile import (FAULTS, VIEWS, balance_day, balance_month,
                            diagnose_day, diagnose_month, monthly_totals,
                            summarise, synthetic_station)
from resx.reconcile.causes import _gap, watering_out

SEEDS = (1, 2, 3, 5, 7, 11)


def found_kinds(station, balances=None):
    return summarise(diagnose_month(station, balances))


# --------------------------------------------------- the planted faults ---


@pytest.mark.parametrize("seed", SEEDS)
def test_every_planted_fault_is_recovered(seed):
    """The PRD's own bar: the tests must recover every injected fault."""
    station = synthetic_station(seed=seed)
    found = found_kinds(station)
    missed = [p.kind for p in station.planted if p.kind not in found]
    assert missed == [], "planted but not found: %s" % missed


def test_all_five_fault_shapes_are_actually_planted():
    """Guard against a fixture that quietly stops planting something."""
    station = synthetic_station(seed=1)
    assert {p.kind for p in station.planted} == set(FAULTS)


def test_each_fault_is_flagged_no_later_than_the_rule_allows():
    """A rule may lag its fault, but only by what the rule itself needs.

    Drift needs a run of same-signed days before it is a drift rather
    than a bad dip, so day 12 for a fault planted on day 10 is the rule
    being careful rather than slow. A trend across the month is reported
    at the month's end because that is when the comparison exists.
    """
    station = synthetic_station(seed=1)
    found = found_kinds(station)
    allowed = {"missing-input": 0, "pump-down": 0, "well-stopped": 0,
               "meter-drift": 3, "watering-out": 30}
    for planted in station.planted:
        lag = found[planted.kind]["first_day"] - planted.day_from
        assert 0 <= lag <= allowed[planted.kind], (
            "%s flagged %d days after it began" % (planted.kind, lag))


def test_the_drift_is_named_as_a_run_not_as_a_single_day():
    """Days 10-11 are surfaced as a gap to watch; the drift comes after."""
    station = synthetic_station(seed=1)
    causes = diagnose_month(station)
    drift = [c for c in causes if c.kind == "meter-drift"]
    early = [c for c in causes
             if c.kind == "balance-gap" and c.day in (10, 11)]
    assert early, "the first days of the drift should still be surfaced"
    assert all(c.confidence < 0.5 for c in early)
    assert all(c.confidence > 0.6 for c in drift)
    assert min(c.day for c in drift) > max(c.day for c in early)


def test_the_stopped_well_is_named_by_name():
    station = synthetic_station(seed=1)
    planted = next(p for p in station.planted if p.kind == "well-stopped")
    causes = [c for c in diagnose_month(station) if c.kind == "well-stopped"]
    assert causes and all(c.where == planted.where for c in causes)


def test_watering_out_compares_a_well_against_itself():
    """A field-wide decline is not a well watering out.

    Every well in the fixture declines 10-22% a year. A rule reading oil
    alone would flag all twelve; it must flag only the one whose liquid
    held steady while its oil gave way to water.
    """
    station = synthetic_station(seed=1)
    planted = next(p for p in station.planted if p.kind == "watering-out")
    wet = watering_out(station)
    assert [c.where for c in wet] == [planted.where]


def test_a_declining_field_with_no_watering_says_nothing():
    station = synthetic_station(seed=1, faults=("meter-drift",))
    assert watering_out(station) == []


# ------------------------------------------------------------ silence ----


@pytest.mark.parametrize("seed", SEEDS)
def test_a_station_with_nothing_wrong_reports_nothing(seed):
    """The test that decides whether this is still read in week three.

    Not "few findings" -- none.
    """
    station = synthetic_station(seed=seed, faults=())
    assert diagnose_month(station) == []


def test_every_day_of_a_clean_month_closes():
    station = synthetic_station(seed=1, faults=())
    assert all(b.closes() for b in balance_month(station))


def test_a_gap_inside_its_uncertainty_is_not_a_gap():
    station = synthetic_station(seed=1, faults=())
    for balance in balance_month(station):
        for gap in balance.gaps:
            if abs(gap.absolute) <= gap.uncertainty:
                assert not gap.significant


def test_a_tank_dip_is_an_absolute_error_not_a_proportional_one():
    """A dip's error is its resolution, whatever the stock.

    Treating it proportionally is how a small stock movement on a nearly
    empty tank gets waved through, and how a large one on a full tank
    gets flagged for nothing.
    """
    day = synthetic_station(seed=1, faults=()).days[0]
    tight = balance_day(day, tank_absolute=1.5)
    loose = balance_day(day, tank_absolute=40.0)
    oil_tight = next(g for g in tight.gaps
                     if g.stream == "oil" and g.right == "stock")
    oil_loose = next(g for g in loose.gaps
                     if g.stream == "oil" and g.right == "stock")
    assert oil_loose.absolute == pytest.approx(oil_tight.absolute)
    assert oil_loose.uncertainty > oil_tight.uncertainty
    assert not oil_loose.significant


# --------------------------------------------------------- regressions ---


def test_gaps_can_be_asked_for_in_either_order():
    """Regression: _gap returned None for the reversed pair.

    Gaps are stored once per pair in the fixed view order. A rule asking
    for `scada - tests` when the gap is stored `tests - scada` got None
    and silently did nothing. The meter-drift rule asked exactly that
    way, so for one run of this fixture the module's main rule was dead
    code that raised no error and failed no assertion.
    """
    balance = balance_day(synthetic_station(seed=1).days[14])
    forward = _gap(balance, "oil", "tests", "scada")
    reverse = _gap(balance, "oil", "scada", "tests")
    assert forward is not None and reverse is not None
    assert reverse.absolute == pytest.approx(-forward.absolute)
    assert reverse.uncertainty == forward.uncertainty
    assert reverse.significant == forward.significant
    assert (reverse.left, reverse.right) == ("scada", "tests")


def test_recycled_lift_gas_is_not_counted_as_production():
    """Regression: the sales view added injection.

    Lift gas is drawn from this same stream and returned down a well. A
    view that adds it counts a volume nobody produced, and the month's
    gas balance was out by three quarters of the true total -- an error
    large enough that no gas rule above it could ever be trusted.
    """
    station = synthetic_station(seed=1)
    injected = sum(d.injection_km3 for d in station.days)
    assert injected > 100.0, "the fixture should inject real volume"

    totals = monthly_totals(station)["gas"]
    assert totals["sales"] == pytest.approx(totals["tests"], rel=0.02)
    assert totals["sales"] == pytest.approx(totals["scada"], rel=0.02)

    day = station.days[0]
    view = balance_day(day).views["gas"]["sales"]
    assert view == pytest.approx(day.sales_gas_km3 + day.flare_km3
                                 + day.fuel_gas_km3)


# ------------------------------------------------- evidence and shape ----


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_is_reported_without_its_evidence(seed):
    """A finding an engineer cannot argue with is one they stop trusting."""
    for cause in diagnose_month(synthetic_station(seed=seed)):
        assert cause.evidence, cause.kind
        assert cause.rule, cause.kind
        assert cause.headline
        assert 0.0 < cause.confidence <= 1.0
        assert cause.severity in ("act", "watch", "note")
        assert cause.day >= 1


def test_every_kind_reported_is_one_the_module_claims_to_name():
    kinds = {c.kind for c in diagnose_month(synthetic_station(seed=1))}
    assert kinds <= set(FAULTS) | {"balance-gap"}


def test_causes_come_back_most_urgent_first():
    station = synthetic_station(seed=1)
    balances = balance_month(station)
    for balance, day in zip(balances, station.days):
        balance.views["_wells"] = [w.name for w in day.tests]
    rank = {"act": 0, "watch": 1, "note": 2}
    for i, (balance, day) in enumerate(zip(balances, station.days)):
        causes = diagnose_day(balance, history=balances[:i], day_record=day)
        keys = [(rank[c.severity], -c.confidence) for c in causes]
        assert keys == sorted(keys)


def test_a_gap_reports_the_band_it_had_to_clear():
    """An engineer who disagrees needs the threshold, not just a verdict."""
    balance = balance_day(synthetic_station(seed=1).days[14])
    for gap in balance.gaps:
        assert gap.uncertainty >= 0.0
        assert gap.stream in ("oil", "water", "liquid", "gas")
        assert gap.left in VIEWS and gap.right in VIEWS
        assert gap.line()


def test_views_are_compared_pairwise_and_only_once():
    balance = balance_day(synthetic_station(seed=1).days[0])
    for stream, measured in balance.views.items():
        pairs = [frozenset((g.left, g.right)) for g in balance.gaps
                 if g.stream == stream]
        assert len(pairs) == len(set(pairs))
        n = len(measured)
        assert len(pairs) == n * (n - 1) // 2


# -------------------------------------------------------- determinism ----


def test_the_same_seed_gives_the_same_station():
    a, b = synthetic_station(seed=4), synthetic_station(seed=4)
    assert [d.scada_oil_m3 for d in a.days] == [d.scada_oil_m3 for d in b.days]
    assert ([c.line() for c in diagnose_month(a)]
            == [c.line() for c in diagnose_month(b)])


def test_different_seeds_give_different_stations():
    a, b = synthetic_station(seed=4), synthetic_station(seed=5)
    assert ([d.scada_oil_m3 for d in a.days]
            != [d.scada_oil_m3 for d in b.days])


def test_the_month_can_be_any_length_the_sheet_is():
    station = synthetic_station(seed=1, wells=5, days=45)
    assert len(station.days) == 45
    assert len(station.days[0].tests) == 5
    assert found_kinds(station)


# -------------------------------------------------------- the summary ----


def test_the_summary_counts_what_recurred():
    station = synthetic_station(seed=1)
    causes = diagnose_month(station)
    summary = summarise(causes)
    for kind, entry in summary.items():
        days = [c.day for c in causes if c.kind == kind]
        assert entry["count"] == len(days)
        assert entry["first_day"] == min(days)
        assert entry["last_day"] == max(days)
    assert sum(e["count"] for e in summary.values()) == len(causes)


def test_the_pump_down_week_is_counted_as_a_week():
    station = synthetic_station(seed=1)
    planted = next(p for p in station.planted if p.kind == "pump-down")
    entry = found_kinds(station)["pump-down"]
    assert entry["first_day"] == planted.day_from
    assert entry["last_day"] == planted.day_to
    assert entry["count"] == planted.day_to - planted.day_from + 1


def test_the_drift_carries_a_volume_at_stake():
    """What it cost is the only part of a finding that reaches a manager."""
    entry = found_kinds(synthetic_station(seed=1))["meter-drift"]
    assert entry["cost_m3"] > 0.0


# ------------------------------------------------------- no real data ----


def test_the_fixture_names_no_operator_and_no_field():
    """The repository's rule, as a test rather than a promise.

    Asserted as a whitelist rather than a blacklist of company names.
    A blacklist is unbounded -- it can only ever list the operators
    somebody thought of -- and writing those names here would put them
    in the repository, which is what the publish guard is for. So the
    test instead pins every string the fixture can emit: one known
    station name, well names of the form W-nn, and remarks drawn from a
    fixed set. Anything else is a leak by construction.
    """
    station = synthetic_station(seed=1)
    assert station.name == "Synthetic GGS"

    for day in station.days:
        for test in day.tests:
            assert re.fullmatch(r"W-\d{2}", test.name), test.name
        for remark in filter(None, day.remarks.split("; ")):
            assert remark in ("despatch pump under repair",
                              "injection meter reading not taken"), remark

    for planted in station.planted:
        assert planted.where == "" or re.fullmatch(
            r"W-\d{2}|scada_oil|injection_km3|despatch_pump", planted.where)
