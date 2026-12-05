"""The twin's harness.

Four things are being tested, in rising order of what they are worth.

The cheapest: that the dataclasses refuse bad input. Worth having, and no
evidence that anything works.

Next: that each detector fires on a fault built by hand. This is where
most test suites for a rulebook stop, and it is why most rulebooks ship
with an unmeasured false-positive rate.

Then: plant-then-recover across seeds and station sizes. The generator
writes the faults down first and the audit never sees the record, so the
diagnosis is marked rather than trusted. Both halves are asserted --
every planted fault found, and a clean twin left completely silent. The
silence half is the one that decides whether this is installable: a twin
that flags something every morning is a twin whose findings are in a
filtered folder by week three.

Last, and the ones worth writing down: the claims the vision doc makes.
If the doc says the calibration target is one day, a test says one day, so
that the day someone relaxes it to seven the suite objects rather than the
slide quietly becoming true.
"""
import math
import re

import pytest

from resx.twin import (BADGES, AssetGraph, Band, Comparison, Decision,
                       Node, Reading, TWIN_FAULTS, confirm, health, level,
                       synthetic_twin, unbadged)
from resx.twin.audit import (CONSEQUENTIAL, DETECTORS, audit, report,
                             scorecard)
from resx.twin.health import CALIBRATION_TARGET_DAYS
from resx.twin.ladder import (EVIDENCE, RUNGS, asset_rung, blockers, ladder,
                              rung_name)
from resx.twin.synthetic import FIXTURE_SOLVER

SEEDS = (1, 2, 3, 5, 7, 11)
SIZES = (4, 5, 12, 24)


# --------------------------------------------------------------------
# badge: a number cannot exist without saying where it came from
# --------------------------------------------------------------------

def _solved(value=20.0, node="W-01", quantity="oil_rate", unit="m3/d"):
    return Reading(node, quantity, value, unit, "solved", "fingerprint:abc")


def test_a_number_without_a_badge_cannot_be_constructed():
    with pytest.raises(ValueError, match="badge"):
        Reading("W-01", "oil_rate", 20.0, "m3/d", "trust me", "someone")


def test_a_badge_must_name_its_source():
    for badge in BADGES:
        with pytest.raises(ValueError, match="source named"):
            Reading("W-01", "oil_rate", 20.0, "m3/d", badge, "")


def test_a_reading_refuses_a_non_finite_value():
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="not a finite number"):
            Reading("W-01", "oil_rate", bad, "m3/d", "measured", "PT-01")


def test_a_reading_refuses_a_bare_number_with_no_unit():
    # This field reports in m3/d and in bar, and a bare 14 has been read
    # as both.
    with pytest.raises(ValueError, match="no unit"):
        Reading("W-01", "oil_rate", 14.0, "", "measured", "FT-01")


def test_only_a_solved_number_earns_motion():
    assert _solved().animates
    assert not Reading("W-01", "p", 12.0, "bar", "measured", "PT-01").animates
    assert not Reading("W-01", "p", 12.0, "bar", "estimated", "surr").animates


def test_the_badges_rank_as_evidence():
    ranks = [Reading("W-01", "q", 1.0, "u", b, "s").evidence_rank
             for b in ("estimated", "measured", "solved")]
    assert ranks == sorted(ranks), (
        "a solved number must outrank a measured one, which must outrank "
        "an estimate; two readings of one quantity are resolved by this")


def test_confirming_an_agreeing_surrogate_returns_the_solved_number():
    estimate = Reading("W-01", "oil_rate", 20.4, "m3/d", "estimated", "surr")
    out = confirm(estimate, _solved(20.0))
    assert out.badge == "solved", (
        "the solved reading is the better evidence; keeping the estimate "
        "would be keeping the weaker number for no reason")
    assert out.value == 20.0


def test_confirming_a_drifted_surrogate_is_refused():
    estimate = Reading("W-01", "oil_rate", 28.0, "m3/d", "estimated", "surr")
    with pytest.raises(ValueError, match="not confirmed"):
        confirm(estimate, _solved(20.0))


def test_a_surrogate_cannot_pass_by_being_compared_near_zero():
    # A dead well. 0.4 against 0.01 is forty times out, and any purely
    # fractional test on a scale that small lets it through.
    estimate = Reading("W-01", "oil_rate", 0.4, "m3/d", "estimated", "surr")
    with pytest.raises(ValueError, match="not confirmed"):
        confirm(estimate, _solved(0.01))


def test_confirmation_refuses_to_compare_different_things():
    estimate = Reading("W-01", "oil_rate", 20.0, "m3/d", "estimated", "surr")
    with pytest.raises(ValueError, match="different quantities"):
        confirm(estimate, _solved(20.0, quantity="water_rate"))
    with pytest.raises(ValueError, match="estimate in"):
        confirm(Reading("W-01", "oil_rate", 20.0, "bbl/d", "estimated", "s"),
                _solved(20.0))


def test_confirmation_refuses_to_promote_something_already_solved():
    with pytest.raises(ValueError, match="promotes an estimate"):
        confirm(_solved(20.0), _solved(20.0))


def test_a_tuple_appended_by_a_loader_is_what_unbadged_catches():
    # By construction a Reading cannot be unbadged, so the real route in
    # is a loader appending a tuple and a renderer drawing it.
    assert unbadged([_solved(), ("GGS-1", "rate", 212.4)]) == \
        [("GGS-1", "rate", 212.4)]


# --------------------------------------------------------------------
# graph: the two structural errors that produce plausible numbers
# --------------------------------------------------------------------

def _line(name="W-01"):
    """A minimal well-to-sales graph."""
    g = AssetGraph("test")
    g.add(Node(name, "well", serves="nodal"))
    g.add(Node("GGS-1", "station", serves="sim"))
    g.add(Node("SALE", "sales"))
    g.connect(name, "GGS-1")
    g.connect("GGS-1", "SALE")
    return g


def _kinds(graph):
    return {p.kind for p in graph.validate()}


def test_a_well_with_no_route_to_sales_is_found():
    g = _line()
    g.add(Node("W-02", "well", serves="nodal"))
    assert "orphan-well" in _kinds(g), (
        "its barrels are measured and allocated to nothing, and the station "
        "balances better than it should -- the worst possible symptom")


def test_a_well_with_two_routes_to_sales_is_found():
    g = _line()
    g.add(Node("FL-OLD", "flowline", serves="sim"))
    g.connect("W-01", "FL-OLD")
    g.connect("FL-OLD", "GGS-1")
    found = _kinds(g)
    assert "double-counted-well" in found
    assert "shares-do-not-sum" in found, (
        "two routes each carrying all of it is also a flow accounting "
        "error at that well, and saying so is not noise")


def test_a_split_that_does_not_sum_to_one_is_found_in_both_directions():
    for share, word in ((0.4, "lost"), (0.8, "lost")):
        g = _line()
        g.add(Node("B", "station", serves="sim"))
        g.connect("B", "SALE")
        g.edges = [e for e in g.edges if e.frm != "W-01"]
        g.connect("W-01", "GGS-1", share=share)
        problems = [p for p in g.validate()
                    if p.kind == "shares-do-not-sum"]
        assert problems and word in problems[0].headline


def test_a_single_edge_carrying_less_than_everything_is_the_same_error():
    # Easier to miss than a visible split, so the check is not restricted
    # to nodes with more than one route out.
    g = _line()
    g.edges = [e for e in g.edges if e.frm != "W-01"]
    g.connect("W-01", "GGS-1", share=0.95)
    assert "shares-do-not-sum" in _kinds(g)


def test_declared_lift_gas_recycle_is_not_an_error():
    g = _line()
    g.connect("GGS-1", "W-01", recycle=True, note="lift gas")
    found = _kinds(g)
    assert "undeclared-cycle" not in found, (
        "lift gas really does go round; a twin that calls the asset wrong "
        "is a twin an engineer stops using")
    assert "shares-do-not-sum" not in found, (
        "a recycle edge is excluded from flow accounting, which is the "
        "whole point of declaring it")


def test_an_undeclared_cycle_is_refused():
    g = _line()
    g.connect("GGS-1", "W-01")          # the same line, not declared
    assert "undeclared-cycle" in _kinds(g), (
        "undeclared, recycled lift gas is counted as new production on "
        "every pass")


def test_a_graph_with_no_sales_point_cannot_be_reconciled():
    g = AssetGraph("test")
    g.add(Node("W-01", "well", serves="nodal"))
    g.add(Node("GGS-1", "station", serves="sim"))
    g.connect("W-01", "GGS-1")
    assert "no-sales-point" in _kinds(g)


def test_two_wells_with_one_name_is_refused_at_the_door():
    g = _line()
    with pytest.raises(ValueError, match="already in the graph"):
        g.add(Node("W-01", "well"))


def test_an_edge_to_a_node_that_does_not_exist_is_refused():
    g = _line()
    with pytest.raises(ValueError, match="not in the graph"):
        g.connect("W-01", "W-99")


def test_a_node_of_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="asset graph knows"):
        Node("X", "turbine")


def test_an_impossible_share_is_refused():
    g = _line()
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="share"):
            g.connect("W-01", "SALE", share=bad)


def test_a_node_cannot_flow_to_itself():
    g = _line()
    with pytest.raises(ValueError, match="flows to itself"):
        g.connect("W-01", "W-01")


def test_a_node_with_no_module_is_a_note_not_a_failure():
    g = AssetGraph("test")
    g.add(Node("W-01", "well"))          # no `serves`
    g.add(Node("SALE", "sales"))
    g.connect("W-01", "SALE")
    notes = [p for p in g.validate() if p.kind == "no-model"]
    assert notes and notes[0].severity == "note", (
        "a twin is allowed to mirror a node it cannot explain; it is not "
        "allowed to claim a rung for it")


def test_paths_to_sales_names_the_routes_rather_than_counting_them():
    g = _line()
    g.add(Node("FL-OLD", "flowline", serves="sim"))
    g.connect("W-01", "FL-OLD")
    g.connect("FL-OLD", "GGS-1")
    paths = g.paths_to_sales("W-01")
    assert len(paths) == 2
    assert all(p[0] == "W-01" and p[-1] == "SALE" for p in paths)
    assert any("FL-OLD" in p for p in paths), (
        "the useful report is which two routes, not that there are two")


def test_flow_order_puts_the_reservoir_before_the_sale():
    twin = synthetic_twin(seed=1, wells=8, faults=())
    order = twin.graph.order()
    assert order.index("RES-1") < order.index("W-01") < \
        order.index("HDR-1") < order.index("GGS-1") < order.index("SALE")
    assert len(order) == len(twin.graph.nodes), (
        "a clean graph is fully orderable; anything left over is in a cycle")


# --------------------------------------------------------------------
# ladder: no rung without every rung below it
# --------------------------------------------------------------------

def test_the_five_rungs_are_the_ones_the_vision_doc_names():
    assert [RUNGS[r][0] for r in sorted(RUNGS)] == \
        ["Mirror", "Explain", "Predict", "Prescribe", "Act"]


def test_a_forecast_on_an_unreconciled_node_is_rung_zero():
    lvl = level("W-01", {"forecast", "forecast_band", "cause_rules"})
    assert lvl.rung == 0, (
        "this is the industry's twin failure in one assertion: a model "
        "that predicts and optimises on top of a mirror nobody checks "
        "against the field")
    assert "reconciled" in " ".join(lvl.missing)


def test_the_rung_is_the_highest_contiguous_one():
    lvl = level("W-01", {"reconciled_today", "cause_rules", "forecast",
                         "forecast_band"})
    assert lvl.rung == 3 and lvl.name == "Predict"
    assert lvl.met == [1, 2, 3]


def test_evidence_above_the_rung_reached_is_reported_as_overclaimed():
    lvl = level("W-01", {"cause_rules", "ranked_actions",
                         "physics_verified"})
    assert lvl.rung == 0
    assert lvl.overclaimed == [2, 4], (
        "the signature of a twin built top down -- an optimiser wired up "
        "before anything reconciled")


def test_a_rung_needs_every_key_not_just_one():
    lvl = level("W-01", {"reconciled_today", "cause_rules", "forecast"})
    assert lvl.rung == 2, "a forecast with no band is not a forecast"


def test_evidence_filled_in_with_defaults_does_not_hold_up_a_rung():
    # What a loader that populates every key produces.
    lvl = level("W-01", {"reconciled_today": True, "cause_rules": False})
    assert lvl.rung == 1


def test_an_unknown_evidence_key_is_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="unknown evidence"):
        level("W-01", {"reconcilled_today"})


def test_every_rung_requirement_has_a_plain_english_description():
    needed = {key for rung in RUNGS for key in RUNGS[rung][2]}
    assert needed <= set(EVIDENCE), (
        "a report that names a missing field instead of a missing thing is "
        "a report an engineer cannot action")


def test_act_requires_a_tested_rollback_and_a_signature():
    assert set(RUNGS[5][2]) == {"limits_set", "rollback_tested",
                                "operator_signed_off"}, (
        "unattended setpoint change is the one rung where the requirement "
        "is organisational as well as technical")


def test_the_asset_rung_is_the_lowest_node_not_the_average():
    twin = synthetic_twin(seed=1, wells=8, faults=("overclaimed-rung",))
    levels = ladder(twin.graph, twin.evidence)
    assert asset_rung(levels) == 0, (
        "averaging the rung is how a twin reports progress while the "
        "barrels hide in the nodes nobody wired up")
    assert max(l.rung for l in levels) >= 2


def test_blockers_read_as_a_work_queue_worst_first():
    twin = synthetic_twin(seed=1, wells=8, faults=("overclaimed-rung",))
    rows = blockers(ladder(twin.graph, twin.evidence))
    assert rows and rows[0]["rung"] == 0
    assert [r["rung"] for r in rows] == sorted(r["rung"] for r in rows)
    assert all(r["needs"] for r in rows)


def test_rung_zero_is_named_rather_than_blank():
    assert rung_name(0) == "Dark"


# --------------------------------------------------------------------
# health: the four metrics the vision doc commits to
# --------------------------------------------------------------------

def _comparisons(n=10, off=1.02):
    return [Comparison("W-%02d" % i, "oil_rate", "rate", 20.0 * off, 20.0,
                       "m3/d") for i in range(n)]


def test_the_calibration_target_is_one_day():
    assert CALIBRATION_TARGET_DAYS == 1, (
        "the vision doc commits to a target of one day. A twin calibrated "
        "weekly is wrong for six days at a time, and the week it is wrong "
        "is the week something changed.")


def test_staleness_is_a_refusal_and_not_a_caveat():
    state = health(_comparisons(), calibrated_day=20, today=30)
    assert not state.trustworthy_today
    assert not state.calibrated
    assert state.days_since_calibration == 10
    assert state.headline().startswith("Not trustworthy today"), (
        "a caveat in a tooltip loses to a number in a large font, so the "
        "headline itself has to carry the bad news")


def test_a_twin_calibrated_today_with_everything_in_band_is_trustworthy():
    state = health(_comparisons(), calibrated_day=30, today=30)
    assert state.trustworthy_today
    assert state.in_band_share == 1.0


def test_a_calibration_in_the_future_is_a_clock_problem_not_freshness():
    with pytest.raises(ValueError, match="clock problem"):
        health(_comparisons(), calibrated_day=31, today=30)


def test_a_twin_that_has_compared_nothing_is_not_trustworthy():
    state = health([], calibrated_day=30, today=30)
    assert not state.trustworthy_today
    assert any("unknown rather than small" in r
               for r in state.not_trustworthy_because), (
        "no comparisons means the twin's error is unknown, which is not "
        "the same as small")


def test_an_unbadged_number_makes_the_whole_twin_untrustworthy():
    state = health(_comparisons(), 30, 30,
                   readings=[_solved(), ("GGS-1", "rate", 212.4)])
    assert not state.trustworthy_today
    assert state.unbadged == 1


def test_a_rate_band_is_proportional_and_a_pressure_band_is_not():
    band = Band(rate_fraction=0.10, pressure_bar=3.0)
    small = Comparison("W-01", "oil_rate", "rate", 1.15, 1.0, "m3/d")
    large = Comparison("W-02", "oil_rate", "rate", 115.0, 100.0, "m3/d")
    assert not small.in_band(band) and not large.in_band(band)
    assert band.allows(large) > band.allows(small), (
        "a ten per cent meter on a bigger flow is a bigger absolute error")

    low = Comparison("W-01", "whp", "pressure", 4.0, 2.0, "bar")
    high = Comparison("W-02", "whp", "pressure", 202.0, 200.0, "bar")
    assert band.allows(low) == band.allows(high) == 3.0, (
        "a gauge's error is its resolution, whatever the pressure; "
        "treating it as proportional waves small movements through")
    assert low.in_band(band) and high.in_band(band)


def test_a_quantity_with_no_agreed_band_cannot_be_tracked_against_one():
    with pytest.raises(ValueError, match="agreed band is defined"):
        Comparison("W-01", "water_cut", "fraction", 0.4, 0.3, "-")


def test_a_band_tighter_than_nothing_is_refused():
    with pytest.raises(ValueError, match="rate band"):
        Band(rate_fraction=0.0)
    with pytest.raises(ValueError, match="pressure band"):
        Band(pressure_bar=0.0)


def test_one_well_out_of_band_does_not_revoke_the_whole_twin():
    bad = Comparison("W-99", "oil_rate", "rate", 25.0, 20.0, "m3/d")
    state = health(_comparisons(19) + [bad], 30, 30)
    assert len(state.out_of_band) == 1
    assert state.trustworthy_today, (
        "the asset-level trust is a share, not an any(); one well needing "
        "a re-fit is a finding, not a reason to disbelieve the station")


def test_enough_wells_out_of_band_does_revoke_it():
    state = health(_comparisons(10, off=1.4), 30, 30)
    assert not state.trustworthy_today
    assert len(state.out_of_band) == 10


def test_the_band_records_who_agreed_it():
    assert Band(agreed_with="asset manager").agreed_with == "asset manager", (
        "'agreed' is the operative word; a band nobody agreed is a "
        "threshold we chose and called a standard")


def _three_months(counts):
    out = []
    for month, made, accepted in counts:
        for i in range(made):
            out.append(Decision(month, "W-01", "do a thing", i < accepted,
                                verified=True, value_m3=1.0 if i < accepted
                                else 0.0))
    return out


def test_acceptance_is_reported_per_month_with_its_denominator():
    state = health(_comparisons(), 30, 30, decisions=_three_months(
        [("2026-09", 10, 5), ("2026-10", 10, 7)]))
    assert [m["made"] for m in state.acceptance] == [10, 10]
    assert [round(m["share"], 2) for m in state.acceptance] == [0.5, 0.7]
    assert state.acceptance_rising


def test_a_falling_last_month_is_not_rising_however_long_the_run():
    # A fitted trend over six months keeps saying "rising" through the two
    # months it has been falling, and those are the months that matter.
    state = health(_comparisons(), 30, 30, decisions=_three_months(
        [("2026-07", 10, 2), ("2026-08", 10, 4), ("2026-09", 10, 8),
         ("2026-10", 10, 5)]))
    assert not state.acceptance_rising


def test_a_rising_share_on_a_shrinking_count_is_called_what_it_is():
    state = health(_comparisons(), 30, 30, decisions=_three_months(
        [("2026-09", 20, 10), ("2026-10", 4, 4)]))
    assert state.acceptance_rising
    assert state.acceptance_gamed, (
        "a twin can reach ninety per cent acceptance by recommending only "
        "what the engineer had already decided; that is a rising metric "
        "and a worthless product")


def test_an_honest_rise_is_not_flagged_as_gamed():
    state = health(_comparisons(), 30, 30, decisions=_three_months(
        [("2026-09", 14, 7), ("2026-10", 15, 10)]))
    assert state.acceptance_rising and not state.acceptance_gamed


def test_value_is_attributed_only_to_advice_that_was_taken():
    state = health(_comparisons(), 30, 30, decisions=[
        Decision("2026-10", "W-01", "x", True, True, value_m3=5.0,
                 value_inr=165000.0),
        Decision("2026-10", "W-02", "y", False, True, value_m3=99.0,
                 value_inr=9.9e6)])
    assert state.attributed_m3 == 5.0
    assert state.attributed_inr == 165000.0, (
        "the value of advice nobody took is zero, however good it was")


def test_accepted_but_unverified_advice_is_counted_separately():
    state = health(_comparisons(), 30, 30, decisions=[
        Decision("2026-10", "W-01", "x", True, verified=False),
        Decision("2026-10", "W-02", "y", True, verified=True)])
    assert state.unverified_accepted == 1, (
        "engineers accepting it is a fact about the month; nothing having "
        "checked it is a liability accruing quietly, and the two are not "
        "the same number")


def test_health_serialises_every_metric_the_doc_commits_to():
    out = health(_comparisons(), 29, 30,
                 decisions=_three_months([("2026-10", 4, 2)])).as_dict()
    for key in ("days_since_calibration", "in_band_share", "acceptance",
                "attributed_m3", "attributed_inr", "trustworthy_today"):
        assert key in out
    assert all(isinstance(v, (int, float, str, bool, list, dict))
               for v in out.values()), "must be JSON-safe for the web API"


# --------------------------------------------------------------------
# plant then recover: the harness proper
# --------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("wells", SIZES)
def test_every_planted_fault_is_recovered(seed, wells):
    card = scorecard(synthetic_twin(seed=seed, wells=wells))
    assert card["missed"] == [], (
        "planted and not found at seed %d, %d wells: %s"
        % (seed, wells, card["missed"]))
    assert len(card["caught"]) == len(TWIN_FAULTS)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("wells", SIZES)
def test_a_clean_twin_says_nothing_at_all(seed, wells):
    twin = synthetic_twin(seed=seed, wells=wells, faults=())
    card = scorecard(twin)
    assert card["quiet"], (
        "a twin that flags something every morning is a twin whose "
        "findings are in a filtered folder by week three. At seed %d with "
        "%d wells it said: %s"
        % (seed, wells, [f.line() for f in audit(twin)]))


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_is_flagged_that_was_not_planted(seed):
    card = scorecard(synthetic_twin(seed=seed, wells=12))
    assert card["false_positives"] == []


@pytest.mark.parametrize("fault", TWIN_FAULTS)
def test_each_fault_is_found_on_its_own(fault):
    # One at a time as well as all together: a detector that only fires in
    # the presence of another is a detector that will not fire in the
    # field, where faults arrive singly.
    twin = synthetic_twin(seed=4, wells=12, faults=(fault,))
    card = scorecard(twin)
    assert card["caught"] == [fault], card


@pytest.mark.parametrize("fault", TWIN_FAULTS)
def test_each_fault_is_the_only_thing_flagged(fault):
    card = scorecard(synthetic_twin(seed=4, wells=12, faults=(fault,)))
    assert card["false_positives"] == [], (
        "%s dragged other findings with it: %s" % (fault,
                                                   card["false_positives"]))


def test_a_consequential_finding_is_not_counted_as_a_false_positive():
    card = scorecard(synthetic_twin(seed=1, wells=12,
                                    faults=("double-counted-well",)))
    assert "shares-do-not-sum" in card["consequential"], (
        "a well allocated down two routes genuinely does break the flow "
        "accounting at that well; saying both is correct, not noise")
    assert card["false_positives"] == []


def test_the_consequential_exemption_stays_a_short_readable_list():
    # The moment this becomes a pattern-matched exemption the
    # false-positive count stops meaning anything.
    assert len(CONSEQUENTIAL) <= 3
    for kind, causes in CONSEQUENTIAL.items():
        assert kind in DETECTORS
        assert causes and all(c in TWIN_FAULTS for c in causes), (
            "%s claims to follow from %s, which is not a fault this "
            "generator plants -- a stale exemption" % (kind, causes))


def test_an_unknown_fault_name_is_refused_rather_than_silently_ignored():
    with pytest.raises(ValueError, match="unknown fault"):
        synthetic_twin(faults=("meter-drift",))


def test_a_station_too_small_to_carry_the_faults_says_so():
    with pytest.raises(ValueError, match="at least 4"):
        synthetic_twin(wells=3)


def test_every_detector_names_the_rule_that_fired_and_why_it_matters():
    for finding in audit(synthetic_twin(seed=1, wells=12)):
        assert finding.rule, (
            "%s fired without naming its rule; a twin that cannot say "
            "which rule fired is one an engineer learns to dismiss"
            % finding.kind)
        assert finding.severity in ("act", "watch", "note")
        assert DETECTORS[finding.kind][2], finding.kind


def test_findings_are_ordered_so_act_comes_first():
    findings = audit(synthetic_twin(seed=1, wells=12))
    order = {"act": 0, "watch": 1, "note": 2}
    ranks = [order[f.severity] for f in findings]
    assert ranks == sorted(ranks)


def test_the_report_is_json_safe_and_carries_its_own_marking():
    import json
    out = report(synthetic_twin(seed=2, wells=12))
    json.dumps(out)
    assert out["scorecard"]["missed"] == []
    assert out["health"]["headline"]
    assert out["rung_name"]


# --------------------------------------------------------------------
# the data rules
# --------------------------------------------------------------------

def test_the_fixture_is_visibly_synthetic():
    twin = synthetic_twin(seed=1, wells=12)
    assert twin.name == "Synthetic GGS"
    assert "synthetic" in FIXTURE_SOLVER, (
        "a fixture's solver string must not look like an engine "
        "fingerprint, or it ends up quoted in a report")
    assert "not an engine fingerprint" in FIXTURE_SOLVER


def test_nothing_in_the_fixture_names_a_real_asset_or_person():
    # A whitelist, not a blacklist. A blacklist of operator names is
    # itself a list of operator names, and it ships.
    twin = synthetic_twin(seed=1, wells=12)
    allowed = re.compile(r"^(W-\d{2}|FL-\d{2}(-OLD)?|RES-1|HDR-1|GGS-1|"
                         r"MTR-1|SALE)$")
    for node in twin.graph.nodes.values():
        assert allowed.match(node.id), node.id
    for reading in twin.readings:
        if isinstance(reading, Reading):
            assert allowed.match(reading.node), reading.node
    for decision in twin.decisions:
        assert allowed.match(decision.node), decision.node
    assert twin.band.agreed_with == "asset manager, synthetic"


def test_the_fixture_is_deterministic_across_runs():
    one = report(synthetic_twin(seed=9, wells=12))
    two = report(synthetic_twin(seed=9, wells=12))
    assert one == two, (
        "a test that plants a fault at a particular well and asserts the "
        "diagnosis names that well must not depend on the standard "
        "library's generator staying put")


def test_two_seeds_are_actually_different():
    one = synthetic_twin(seed=1, wells=12)
    two = synthetic_twin(seed=2, wells=12)
    rates = lambda t: [r.value for r in t.readings
                       if isinstance(r, Reading) and r.quantity == "oil_rate"]
    assert rates(one) != rates(two)
    assert all(math.isfinite(v) for v in rates(one))
