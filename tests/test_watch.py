"""The morning list, and the silences that make it worth reading.

A monitoring system fails in a particular way. It does not usually fail
by missing an event; it fails by reporting so much that the list stops
being read, and *then* it misses the event. So about half the tests here
are about what the watchers do **not** say: a healthy well, a noisy well
that is not actually declining, a well with too little history to judge.

The other half is that nothing reaches the list without its evidence.
Every finding must name the rule, the threshold it crossed, the number
the engine computed and where the threshold came from, because a list an
engineer cannot argue with is a list they will stop trusting the first
time it is wrong.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from resx.rodpump.rodstring import taper_86
from resx.rodpump.synthetic import PumpSpec, surface_card_for
from resx.watch import (DynacardChange, Finding, GasLiftHeading,
                        ProductionDrop, WaterCutJump, Well, default_watchers,
                        describe, morning_list)

DAYS = list(range(0, 600, 30))


def decline(qi, d_per_year, noise=0.0, last=None, seed=0):
    rng = np.random.default_rng(seed)
    rates = [qi * float(np.exp(-d_per_year * x / 365.0))
             * (1.0 + rng.normal(0.0, noise)) for x in DAYS]
    if last is not None:
        rates[-1] = last
    return [round(r, 1) for r in rates]


def card_for(fault, severity=0.6):
    spec = PumpSpec(plunger_diameter_in=1.75, net_lift_ft=4200.0,
                    stroke_in=120.0, strokes_per_minute=7.0)
    card, _ = surface_card_for(fault, taper_86(4600.0), spec, samples=48,
                               severity=severity,
                               rng=np.random.default_rng(1))
    return card, spec


# ------------------------------------------------------- silence --------


def test_a_well_on_its_own_curve_says_nothing():
    well = Well(name="W-01", days=DAYS, rates=decline(900, 0.22),
                water_cut=0.35)
    assert morning_list([well]) == []


def test_a_noisy_well_that_is_not_declining_says_nothing():
    """The rule that makes this list readable. A well that always bounces
    around by 20% must not be reported for bouncing around by 20%."""
    well = Well(name="W-03", days=DAYS,
                rates=decline(700, 0.20, noise=0.22, seed=3))
    assert [f for f in morning_list([well])
            if f.rule == "production-drop"] == []


def test_too_little_history_is_not_an_opinion():
    well = Well(name="W-08", days=DAYS[:4], rates=[500, 480, 470, 455])
    assert morning_list([well]) == []


def test_a_full_pump_is_not_reported():
    card, spec = card_for("full_pump", severity=0.2)
    well = Well(name="W-09", days=DAYS, rates=decline(500, 0.18),
                card=card, pump=spec)
    assert [f for f in morning_list([well])
            if f.rule == "dynacard-shape"] == []


def test_an_empty_field_produces_an_honest_empty_list():
    assert morning_list([]) == []
    assert "Nothing needs attention" in describe([])


# ------------------------------------------------------- firing ---------


def test_a_real_drop_is_reported_with_what_it_costs():
    well = Well(name="W-02", days=DAYS, rates=decline(1200, 0.25, last=430.0))
    found = [f for f in morning_list([well]) if f.rule == "production-drop"]
    assert len(found) == 1
    finding = found[0]
    assert finding.severity == "act"
    assert finding.barrels_at_stake > 100
    assert finding.measured["latest_stb_d"] == 430.0
    assert finding.measured["expected_stb_d"] > 430.0


def test_the_point_being_judged_does_not_shape_the_curve_it_is_judged_against():
    """Fitting on the whole history lets a bad point drag the curve down to
    meet itself, which is how a dropped well hides."""
    rates = decline(1200, 0.25, last=430.0)
    well = Well(name="W-02", days=DAYS, rates=rates)
    finding = [f for f in morning_list([well])
               if f.rule == "production-drop"][0]
    # The expectation must come from the earlier trend, not from a curve
    # bent toward the final point.
    assert finding.measured["expected_stb_d"] > 0.9 * rates[-2]


def test_gas_below_the_minimum_stable_rate_is_urgent():
    well = Well(name="W-05", days=DAYS, rates=decline(650, 0.21),
                lift_gas_scf_d=180_000.0, min_stable_gas_scf_d=260_000.0)
    found = [f for f in morning_list([well]) if f.rule == "gaslift-heading"]
    assert found and found[0].severity == "act"
    assert "Asheim" in found[0].source


def test_gas_just_under_the_minimum_is_measurement_noise():
    well = Well(name="W-05", days=DAYS, rates=decline(650, 0.21),
                lift_gas_scf_d=255_000.0, min_stable_gas_scf_d=260_000.0)
    assert [f for f in morning_list([well])
            if f.rule == "gaslift-heading"] == []


def test_a_water_cut_jump_is_reported_without_a_diagnosis():
    """This rule sees one number. It must not pretend to know why."""
    well = Well(name="W-06", days=DAYS, rates=decline(800, 0.23),
                water_cut=0.74, meta={"previous_water_cut": 0.58})
    found = [f for f in morning_list([well]) if f.rule == "water-cut-jump"][0]
    assert found.severity == "watch"
    assert "cannot tell" in found.detail


def test_a_hesitant_dynacard_call_is_hedged_and_not_urgent():
    """Fluid pound and gas interference look alike. An engineer told the
    wrong one confidently acts on it; told it hesitantly, they look."""
    card, spec = card_for("fluid_pound", severity=0.6)
    well = Well(name="W-04", days=DAYS, rates=decline(500, 0.18),
                card=card, pump=spec)
    found = [f for f in morning_list([well])
             if f.rule == "dynacard-shape"][0]
    confidence = found.evidence["confidence"]
    if confidence < DynacardChange().trust_fault_above:
        assert "confident" in found.headline
        assert found.severity == "watch"
    assert 0.0 <= confidence <= 1.0


def test_the_rod_pump_source_admits_it_is_unvalidated():
    """It is the one capability with no open labelled data anywhere. A
    morning list that quietly implies otherwise is worse than silence."""
    card, spec = card_for("worn_pump")
    well = Well(name="W-04", days=DAYS, rates=decline(500, 0.18),
                card=card, pump=spec)
    found = [f for f in morning_list([well])
             if f.rule == "dynacard-shape"]
    if found:
        assert "NOT validated" in found[0].source


# ------------------------------------------------- evidence and rank ----


def test_every_finding_carries_what_an_engineer_needs_to_argue_with_it():
    wells = [
        Well(name="W-02", days=DAYS, rates=decline(1200, 0.25, last=430.0)),
        Well(name="W-05", days=DAYS, rates=decline(650, 0.21),
             lift_gas_scf_d=180_000.0, min_stable_gas_scf_d=260_000.0),
        Well(name="W-07", days=DAYS, rates=decline(300, 0.15), water_cut=0.94),
    ]
    found = morning_list(wells)
    assert found
    for finding in found:
        assert finding.rule
        assert finding.source, finding.rule
        assert finding.headline
        assert finding.measured or finding.threshold, finding.rule


def test_the_list_is_ranked_by_urgency_then_by_what_it_costs():
    wells = [
        Well(name="small", days=DAYS, rates=decline(200, 0.25, last=120.0)),
        Well(name="big", days=DAYS, rates=decline(2000, 0.25, last=900.0)),
        Well(name="watery", days=DAYS, rates=decline(300, 0.15),
             water_cut=0.94),
    ]
    found = morning_list(wells)
    severities = [f.severity for f in found]
    assert severities == sorted(severities,
                                key=lambda s: ["act", "watch", "note"].index(s))
    acts = [f for f in found if f.severity == "act"]
    if len(acts) > 1:
        assert acts[0].barrels_at_stake >= acts[1].barrels_at_stake


def test_a_watcher_that_raises_becomes_a_note_rather_than_a_dead_list():
    """Three hundred wells, and one of them has a malformed card. The list
    still has to arrive before nine."""
    class Broken:
        name = "broken-rule"

        def look(self, well):
            raise ValueError("the historian returned nonsense")

    found = morning_list([Well(name="W-01", days=DAYS,
                               rates=decline(900, 0.22))],
                         watchers=[Broken()])
    assert len(found) == 1
    assert found[0].severity == "note"
    assert "could not run" in found[0].headline


# ---------------------------------------------------- thresholds --------


def test_a_threshold_belongs_to_the_engineer():
    """Every field is different. A number baked into a function is a
    number nobody can tune."""
    rates = decline(1000, 0.22, last=880.0)      # a mild, real shortfall
    well = Well(name="W-10", days=DAYS, rates=rates)

    strict = morning_list([well], watchers=[ProductionDrop(shortfall=0.02)])
    lax = morning_list([well], watchers=[ProductionDrop(shortfall=0.60)])
    assert len(strict) >= len(lax)
    assert lax == []


def test_the_threshold_that_fired_travels_with_the_finding():
    well = Well(name="W-02", days=DAYS, rates=decline(1200, 0.25, last=430.0))
    finding = morning_list([well], watchers=[ProductionDrop()])[0]
    assert finding.threshold["shortfall"] == ProductionDrop().shortfall


def test_turning_off_the_band_check_makes_the_rule_noisier():
    """The band is what separates a drop from a well's usual scatter, and
    an engineer should be able to see the difference it makes."""
    well = Well(name="W-03", days=DAYS,
                rates=decline(700, 0.20, noise=0.22, seed=3))
    with_band = morning_list([well], watchers=[ProductionDrop()])
    without = morning_list([well],
                           watchers=[ProductionDrop(must_clear_band=False)])
    assert len(without) >= len(with_band)


def test_the_shipped_set_is_the_four_documented_watchers():
    names = {w.name for w in default_watchers()}
    assert names == {"production-drop", "dynacard-shape", "gaslift-heading",
                     "water-cut-jump"}


# ------------------------------------------------------- shape ---------


def test_an_invented_severity_is_refused():
    with pytest.raises(ValueError, match="severity must be"):
        Finding(well="W-01", rule="r", severity="urgent", headline="h",
                detail="d")


def test_the_written_list_groups_by_urgency():
    wells = [Well(name="W-02", days=DAYS,
                  rates=decline(1200, 0.25, last=430.0)),
             Well(name="W-07", days=DAYS, rates=decline(300, 0.15),
                  water_cut=0.94)]
    text = describe(morning_list(wells))
    assert "ACT" in text and "NOTE" in text
    assert text.index("ACT") < text.index("NOTE")


def test_a_limit_keeps_the_most_urgent():
    wells = [Well(name="W-%02d" % i, days=DAYS,
                  rates=decline(500 + 100 * i, 0.25, last=200.0 + i))
             for i in range(6)]
    full = morning_list(wells)
    short = morning_list(wells, limit=3)
    assert len(short) == 3
    assert [f.well for f in short] == [f.well for f in full[:3]]
