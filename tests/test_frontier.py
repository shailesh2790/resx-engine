"""Deciding a $140 million deepwater well, and the ways that goes wrong.

Frontier exploration has no ground truth to test against -- the whole
problem is that nobody has drilled it. So these tests are built the way
the reconciler's are: plant a specific, named form of optimism in a
prospect and check the rulebook finds it, then check an honest prospect
produces no flags at all. A rulebook that fires on good prospects is one
an exploration team stops reading, and then it misses the bad one.

Three groups of tests carry most of the weight.

**Convention.** P90 is the low estimate in petroleum usage and the 10th
percentile statistically. Getting this backwards is the commonest error
in volumetrics and it is silent, because a reversed range still looks
like a range. Several tests pin the direction.

**Arithmetic that spreadsheets get wrong.** The P50 of a product is not
the product of the P50s. The sum of prospect P50s is not the portfolio
P50. An expectation uses the mean, not the median. Each has a test,
because each is a defensible-looking shortcut that inverts rankings.

**The value of information identity.** When a survey cannot change the
decision its value is exactly zero, and that is provable rather than
approximate: expected value is linear in chance of success, and the two
posteriors average back to the prior. The test asserts the exact zero,
because an implementation that returns a small non-zero number there is
one that will eventually justify buying data that changes nothing.

The PRD's own economic claim is also a test. It states that lifting
chance of success from 15% to 20% saves 1.7 wells and about $230 million
per discovery. It is right, and the test holds it to its own figure --
while also pinning the half of it the PRD does not split out, which
accrues to the exchequer rather than to the operator.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from resx.frontier import (BBL_PER_M3, CAP_BINDS_ABOVE_MUSD, SCHEME_CAP_MUSD,
                           SCHEME_SHARE, Decision, Development, Evidence,
                           Factors, FlagDisposition, Prospect, Survey, Terms,
                           Uncertain, aggregate, cap_schedule, decisions_in,
                           high_grading_value, monte_carlo, overruled, rank,
                           record, risk, swanson_mean, value_of_information,
                           well_case)
from resx.sim.ledger import Ledger

MM = 1e6


def a_prospect(name="KG-A", basin="krishna-godavari",
               grv=(1500.0, 4500.0, 13000.0), rf_mid=0.30,
               grv_distribution="lognormal"):
    """A deepwater prospect at a size that clears the commercial floor."""
    return Prospect(
        name=name, basin=basin, phase="oil",
        grv_m3=Uncertain("GRV", grv[0] * MM, grv[1] * MM, grv[2] * MM,
                         grv_distribution, "m3"),
        net_to_gross=Uncertain("NTG", 0.40, 0.65, 0.85, "triangular"),
        porosity=Uncertain("phi", 0.14, 0.20, 0.26, "triangular"),
        water_saturation=Uncertain("Sw", 0.25, 0.35, 0.50, "triangular"),
        formation_volume_factor=Uncertain("Bo", 1.25, 1.35, 1.50,
                                          "triangular"),
        recovery_factor=Uncertain("RF", rf_mid - 0.10, rf_mid, rf_mid + 0.12,
                                  "triangular"),
        water_depth_m=1800.0)


def honest_evidence(basin="krishna-godavari"):
    return Evidence(basin=basin, proven_source_rock_in_basin=True,
                    proven_reservoir_in_basin=True, regional_seal_mapped=True,
                    seismic="3d-modern", analogue_field="published analogue")


def honest_factors():
    return Factors(trap=0.7, reservoir=0.7, charge=0.6, seal=0.7)


# ------------------------------------------------------- the convention ---


def test_p90_is_the_low_estimate_not_the_high_one():
    """Petroleum convention, which is the reverse of the statistical one.

    P90 means "90% chance of at least this much", so it is the 10th
    percentile. A tool that reports it as the 90th has its range
    backwards and nothing downstream will notice.
    """
    result = monte_carlo(a_prospect(), samples=20_000, seed=1)
    r = result.recoverable_m3
    assert r["P90"] < r["P50"] < r["P10"]
    assert "90% chance of at least" in result.convention


def test_the_mean_of_a_skewed_distribution_sits_above_the_median():
    """Which is why an expectation must not use P50."""
    result = monte_carlo(a_prospect(), samples=40_000, seed=1)
    assert result.recoverable_mean_m3 > result.recoverable_m3["P50"]


def test_a_reversed_input_triple_is_refused():
    """The error this convention invites, caught at the input."""
    with pytest.raises(ValueError, match="ordered"):
        Uncertain("GRV", 13000.0, 4500.0, 1500.0)


def test_the_refusal_explains_the_convention():
    """A validation message that only says "invalid" teaches nothing."""
    with pytest.raises(ValueError) as caught:
        Uncertain("GRV", 100.0, 50.0, 10.0)
    assert "P90" in str(caught.value) and "P10" in str(caught.value)


# --------------------------------------- arithmetic spreadsheets get wrong ---


def test_the_p50_of_a_product_is_not_the_product_of_the_p50s():
    """Six mid cases multiplied together has no percentile at all."""
    prospect = a_prospect()
    result = monte_carlo(prospect, samples=40_000, seed=1)

    product_of_mids = 1.0
    for item in prospect.inputs():
        product_of_mids *= item.mid
    # Bo divides rather than multiplies, so undo it twice over.
    product_of_mids /= prospect.formation_volume_factor.mid ** 2
    product_of_mids *= (1.0 - prospect.water_saturation.mid)
    product_of_mids /= prospect.water_saturation.mid

    assert product_of_mids != pytest.approx(result.recoverable_m3["P50"],
                                            rel=0.01)


def test_the_sum_of_prospect_p50s_overstates_the_portfolio():
    """The aggregation error, which gets worse with every prospect added.

    Adding P50s assumes every prospect works and every one comes in at
    its median. Sampling applies each prospect's own chance of success,
    so most trials have most prospects contributing nothing.
    """
    prospects = [a_prospect("P-%d" % i) for i in range(6)]
    results = [monte_carlo(p, samples=20_000, seed=7) for p in prospects]
    chances = [0.2] * len(results)

    portfolio = aggregate(results, chances, seed=3)
    naive = sum(r.recoverable_m3["P50"] for r in results)

    assert naive > portfolio["P50"] * 2
    assert portfolio["P90"] < portfolio["P50"] < portfolio["P10"]


def test_the_portfolio_can_find_nothing_and_says_so():
    prospects = [a_prospect("P-%d" % i) for i in range(4)]
    results = [monte_carlo(p, samples=10_000, seed=7) for p in prospects]
    portfolio = aggregate(results, [0.1] * 4, seed=3)
    # Four independent prospects at 10% leave a 0.9^4 = 65.6% chance of
    # a completely dry programme, which is the number a board asks for.
    assert portfolio["chance_of_nothing"] == pytest.approx(0.656, abs=0.03)


def test_swanson_understates_the_mean_of_a_skewed_distribution():
    """Why the sampler exists, rather than the three-point shortcut."""
    result = monte_carlo(a_prospect(), samples=40_000, seed=1)
    assert swanson_mean(result) < result.recoverable_mean_m3


def test_a_distribution_on_too_few_samples_is_refused():
    with pytest.raises(ValueError, match="sampling"):
        monte_carlo(a_prospect(), samples=100)


# ------------------------------------------------- planted optimism -------


def test_an_honest_prospect_raises_nothing():
    """The half that decides whether the rulebook is read in month two."""
    risked = risk(a_prospect(), honest_factors(), honest_evidence())
    assert risked.flags == []


def test_charge_scored_high_without_a_proven_source_rock_is_caught():
    """The PRD names this one first, and it is the commonest."""
    risked = risk(
        a_prospect(basin="mahanadi"),
        Factors(trap=0.7, reservoir=0.6, charge=0.85, seal=0.7),
        Evidence(basin="mahanadi", proven_source_rock_in_basin=False,
                 regional_seal_mapped=True, seismic="3d-modern"))
    rules = [f.rule for f in risked.flags]
    assert any("source rock" in r for r in rules)
    assert any(f.severity == "act" for f in risked.flags)


def test_trap_confidence_cannot_exceed_the_seismic():
    risked = risk(
        a_prospect(basin="andaman"),
        Factors(trap=0.9, reservoir=0.6, charge=0.4, seal=0.6),
        Evidence(basin="andaman", seismic="2d"))
    assert any("seismic coverage" in f.rule for f in risked.flags)


def test_the_same_trap_score_passes_on_modern_seismic():
    """The rule is about the data, not about the number being large."""
    risked = risk(
        a_prospect(),
        Factors(trap=0.9, reservoir=0.7, charge=0.6, seal=0.7),
        honest_evidence())
    assert not any("seismic coverage" in f.rule for f in risked.flags)


def test_a_narrow_range_on_sparse_data_is_false_precision():
    """The rule that catches the most, because it is never argued with.

    A GRV range of 1.2x on sparse 3D was not estimated. Every number
    downstream inherits that confidence while looking rigorous.
    """
    risked = risk(
        a_prospect(basin="bengal", grv=(3600.0, 4000.0, 4500.0)),
        Factors(trap=0.6, reservoir=0.5, charge=0.4, seal=0.6),
        Evidence(basin="bengal", seismic="3d-sparse"))
    flags = [f for f in risked.flags if "too narrow" in f.rule]
    assert flags and flags[0].severity == "act"
    assert "assumed" in flags[0].headline


def test_nearby_dry_holes_that_changed_nothing_are_caught():
    risked = risk(
        a_prospect(basin="cauvery"),
        Factors(trap=0.8, reservoir=0.8, charge=0.7, seal=0.8),
        Evidence(basin="cauvery", proven_source_rock_in_basin=True,
                 regional_seal_mapped=True, seismic="3d-modern",
                 dry_holes_nearby=3))
    assert any("dry holes" in f.rule for f in risked.flags)


def test_an_unknown_basin_is_reported_as_unknown_not_as_average():
    """An invented analogue is worse than no analogue."""
    risked = risk(
        a_prospect(basin="offshore nowhere"),
        honest_factors(),
        Evidence(basin="offshore nowhere", seismic="3d-modern"))
    flags = [f for f in risked.flags if "no published analogue" in f.rule]
    assert flags and flags[0].severity == "note"
    assert "unchecked" in flags[0].headline


def test_every_flag_names_its_evidence_and_what_to_do():
    """A flag an exploration manager cannot argue with is one they ignore."""
    cases = [
        (a_prospect(basin="mahanadi"),
         Factors(trap=0.9, reservoir=0.6, charge=0.9, seal=0.8),
         Evidence(basin="mahanadi", seismic="2d", dry_holes_nearby=3)),
        (a_prospect(basin="bengal", grv=(3600.0, 4000.0, 4500.0)),
         Factors(trap=0.6, reservoir=0.5, charge=0.4, seal=0.6),
         Evidence(basin="bengal", seismic="3d-sparse")),
    ]
    for prospect, factors, evidence in cases:
        risked = risk(prospect, factors, evidence)
        assert risked.flags
        for flag in risked.flags:
            assert flag.rule and flag.headline and flag.evidence
            assert flag.severity in ("act", "watch", "note")
            if flag.severity in ("act", "watch"):
                assert flag.suggests, flag.rule


def test_a_zero_factor_probability_is_refused():
    """Almost always a blank cell rather than a geological statement."""
    with pytest.raises(ValueError, match="blank cell"):
        Factors(trap=0.7, reservoir=0.0, charge=0.6, seal=0.7)


def test_chance_of_success_is_the_product_of_the_four_factors():
    factors = Factors(trap=0.5, reservoir=0.6, charge=0.5, seal=0.8)
    assert factors.chance_of_success == pytest.approx(0.5 * 0.6 * 0.5 * 0.8)
    assert factors.weakest() in ("trap", "charge")


# ------------------------------------------------------- the scheme -------


def test_the_cap_binds_above_a_one_hundred_and_forty_two_million_well():
    """The finding the headline terms hide.

    "Up to 50%, capped at $71 million" behaves as two different schemes
    either side of $142 million, and the expensive ultra-deepwater wells
    are all on the far side of it.
    """
    assert CAP_BINDS_ABOVE_MUSD == pytest.approx(142.0)
    terms = Terms()
    assert not terms.cap_binds(140.0)
    assert terms.cap_binds(150.0)
    assert terms.effective_share(140.0) == pytest.approx(0.50)
    assert terms.effective_share(150.0) == pytest.approx(71.0 / 150.0)
    assert terms.effective_share(180.0) < 0.40


def test_the_effective_share_never_rises_as_the_well_gets_dearer():
    rows = cap_schedule(costs=tuple(float(c) for c in range(100, 220, 5)))
    shares = [r["effective_share"] for r in rows]
    assert shares == sorted(shares, reverse=True)
    assert max(shares) == pytest.approx(SCHEME_SHARE)


def test_the_subsidy_is_never_more_than_the_cap():
    terms = Terms()
    for cost in (50.0, 142.0, 400.0):
        assert terms.subsidy(cost) <= SCHEME_CAP_MUSD + 1e-9


def test_with_no_scheme_the_operator_pays_everything():
    terms = Terms(eligible=False)
    assert terms.subsidy(140.0) == 0.0
    assert terms.operator_cost(140.0) == 140.0


def test_the_prds_own_value_claim_holds():
    """The PRD says 1.7 wells and about $230 million. It is right."""
    value = high_grading_value(0.15, 0.20, 140.0)
    assert value.wells_per_discovery_before == pytest.approx(6.667, abs=0.01)
    assert value.wells_per_discovery_after == pytest.approx(5.0)
    assert value.wells_saved == pytest.approx(1.667, abs=0.01)
    assert value.gross_saving_musd == pytest.approx(233.0, abs=1.0)


def test_the_operator_keeps_only_half_the_high_grading_saving():
    """What the PRD does not split, and what a buyer will ask about.

    The $233 million is the case for the scheme. The operator's own
    saving is about $117 million, because the exchequer was paying half
    of every dry hole that is no longer drilled.
    """
    value = high_grading_value(0.15, 0.20, 140.0)
    assert value.operator_saving_musd == pytest.approx(117.0, abs=1.0)
    assert value.exchequer_saving_musd == pytest.approx(117.0, abs=1.0)
    assert (value.operator_saving_musd + value.exchequer_saving_musd
            == pytest.approx(value.gross_saving_musd))


def test_a_subsidy_dependent_well_is_named_as_one():
    """Positive to the operator, negative without the cost share.

    The scheme is designed to do this, so it is not an accusation. But a
    regulator should be able to see it per well, and a model that
    reports one expected value cannot show it at all.
    """
    # The window is narrow and worth stating: the well is dependent
    # only while chance of success x value sits between the operator's
    # $70M cost and the full $140M. Above that the rock pays for it.
    case = well_case("marginal", 0.06, 400.0, 140.0)
    assert case.expected_value_musd > 0.0
    assert case.expected_value_gross_musd < 0.0
    assert case.subsidy_dependent
    assert "subsidy-dependent" in case.line()


def test_a_strong_well_is_not_subsidy_dependent():
    case = well_case("strong", 0.30, 2200.0, 140.0)
    assert case.expected_value_gross_musd > 0.0
    assert not case.subsidy_dependent


def test_a_discovery_below_the_commercial_floor_is_worth_nothing():
    """A deepwater find too small for its own facilities is not a small
    development, it is a non-development."""
    development = Development(minimum_commercial_mmbbl=150.0)
    assert development.value_musd(149.0) == 0.0
    assert development.value_musd(151.0) > 0.0

    case = well_case("tiddler", 0.30, 100.0, 140.0, development=development)
    assert not case.commercial
    assert not case.worth_drilling


# --------------------------------------------- value of information -------


def test_information_that_cannot_change_the_decision_is_worth_nothing():
    """The identity, asserted as an exact zero.

    Expected value is linear in chance of success and the two posteriors
    average back to the prior, so a survey that leaves the decision
    unchanged cannot move the expectation. An implementation returning a
    small non-zero number here will eventually justify buying data that
    changes nothing.
    """
    survey = Survey("3D infill", cost_musd=25.0, sensitivity=0.80,
                    specificity=0.70)
    # A prospect so good it is drilled on either outcome.
    info = value_of_information("strong", 0.30, 3000.0, survey, 140.0)
    assert info.drill_if_positive and info.drill_if_negative
    assert info.value_of_information_musd == 0.0
    assert not info.worth_shooting
    assert "same either way" in info.reason


def test_information_is_never_worth_less_than_nothing():
    survey = Survey("3D infill", cost_musd=5.0, sensitivity=0.75,
                    specificity=0.65)
    for cos in (0.05, 0.10, 0.20, 0.40, 0.60):
        info = value_of_information("p", cos, 2000.0, survey, 140.0)
        assert info.value_of_information_musd >= 0.0


def test_a_survey_that_flips_the_decision_can_be_worth_shooting():
    """Value appears exactly where the decision is marginal."""
    survey = Survey("3D infill", cost_musd=8.0, sensitivity=0.85,
                    specificity=0.80)
    # Sized so the drill threshold (COS 4.4%) falls between the two
    # posteriors: 29.6% if the survey is positive, 1.8% if negative.
    info = value_of_information("marginal", 0.09, 400.0, survey, 140.0)
    assert info.drill_if_positive != info.drill_if_negative
    assert info.value_of_information_musd > 0.0


def test_a_perfect_survey_is_refused():
    """A test that always reveals the truth is not a survey, and
    modelling one invents the value of information."""
    with pytest.raises(ValueError, match="not a survey"):
        Survey("oracle", cost_musd=1.0, sensitivity=1.0, specificity=1.0)


def test_a_survey_worse_than_a_coin_is_refused():
    with pytest.raises(ValueError, match="worse than a coin"):
        Survey("useless", cost_musd=1.0, sensitivity=0.4, specificity=0.5)


def test_the_posteriors_average_back_to_the_prior():
    """Law of total probability, which is what makes the identity hold."""
    survey = Survey("3D", cost_musd=10.0, sensitivity=0.8, specificity=0.7)
    info = value_of_information("p", 0.20, 2000.0, survey, 140.0)
    recovered = (info.p_positive * info.posterior_if_positive
                 + (1 - info.p_positive) * info.posterior_if_negative)
    assert recovered == pytest.approx(0.20)
    assert info.posterior_if_positive > info.prior_cos
    assert info.posterior_if_negative < info.prior_cos


# ------------------------------------------------------- the programme ----


def test_the_programme_reports_the_chance_it_returns_nothing():
    """Expected value hides it, and a board will ask for it."""
    cases = [well_case("P-%d" % i, 0.15, 2500.0, 140.0) for i in range(10)]
    programme = rank(cases, wells=10)
    assert len(programme.chosen) == 10
    # Ten independent wells at 15% leave 0.85^10 = 19.7%.
    assert programme.chance_of_no_discovery == pytest.approx(0.197, abs=0.01)
    assert programme.expected_discoveries == pytest.approx(1.5)


def test_the_programme_is_ranked_by_expected_value():
    cases = [well_case("P-%d" % i, 0.10 + 0.03 * i, 2500.0, 140.0)
             for i in range(6)]
    programme = rank(cases, wells=3)
    values = [c.expected_value_musd for c in programme.chosen]
    assert values == sorted(values, reverse=True)
    assert len(programme.chosen) == 3


def test_a_budget_is_respected():
    cases = [well_case("P-%d" % i, 0.25, 2500.0, 140.0) for i in range(10)]
    programme = rank(cases, wells=10, budget_musd=200.0)
    # Each well costs the operator $70M after the cost share, so $200M
    # buys two and not three.
    assert len(programme.chosen) == 2
    assert programme.capital_at_risk_musd <= 200.0


def test_prospects_worth_nothing_are_never_chosen():
    cases = ([well_case("good-%d" % i, 0.30, 2500.0, 140.0) for i in range(2)]
             + [well_case("bad-%d" % i, 0.02, 200.0, 140.0) for i in range(3)])
    programme = rank(cases, wells=10)
    assert all(c.expected_value_musd > 0 for c in programme.chosen)
    assert any(c.prospect.startswith("bad") for c in programme.deferred)


def test_the_programme_counts_its_subsidy_dependent_wells():
    cases = ([well_case("strong", 0.30, 2500.0, 140.0)]
             + [well_case("marginal-%d" % i, 0.06, 400.0, 140.0)
                for i in range(2)])
    programme = rank(cases, wells=5)
    assert len(programme.subsidy_dependent) == 2
    assert programme.expected_value_gross_musd < programme.expected_value_musd


# ---------------------------------------------------- the decision ledger --


def test_a_decision_is_recorded_with_its_whole_argument(tmp_path):
    prospect = a_prospect(basin="mahanadi")
    evidence = Evidence(basin="mahanadi", seismic="3d-modern",
                        regional_seal_mapped=True)
    factors = Factors(trap=0.7, reservoir=0.6, charge=0.85, seal=0.7)
    risked = risk(prospect, factors, evidence)
    volumes = monte_carlo(prospect, samples=10_000, seed=1)
    case = well_case(prospect.name, risked.chance_of_success,
                     volumes.recoverable_mean_m3 * BBL_PER_M3 / 1e6, 140.0)

    ledger = Ledger(tmp_path / "decisions.jsonl")
    decision = Decision(
        prospect=prospect.name, basin="mahanadi", outcome="drill",
        decided_by="exploration director", risked=risked, volumes=volumes,
        case=case,
        dispositions=[FlagDisposition(
            rule=risked.flags[0].rule, disposition="accepted",
            reviewer="chief geologist",
            reason="new geochemistry from the 2026 well supports charge")],
        rationale="ranked second of eleven on expected value")
    record(ledger, decision)

    stored = decisions_in(ledger)
    assert len(stored) == 1
    payload = stored[0].payload
    assert payload["prospect"] == prospect.name
    assert payload["factors"]["charge"] == pytest.approx(0.85)
    assert payload["flags"]
    assert payload["dispositions"][0]["reviewer"] == "chief geologist"
    assert payload["economics"]["cap_binds"] is False
    assert "90% chance of at least" in payload["percentile_convention"]
    # The seed and sample count travel with the record, so the
    # distribution can be regenerated rather than taken on trust.
    assert payload["volumetrics_seed"] == 1
    assert payload["volumetrics_samples"] == 10_000


def test_the_ledger_detects_an_edited_decision(tmp_path):
    """Tamper-evidence, which is the point of reusing the engine's ledger."""
    path = tmp_path / "decisions.jsonl"
    ledger = Ledger(path)
    for i in range(3):
        record(ledger, Decision(prospect="P-%d" % i, basin="cauvery",
                                outcome="drill", decided_by="someone"))
    assert ledger.verify().ok

    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"drill"', '"defer"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    verdict = ledger.verify()
    assert not verdict.ok
    assert verdict.first_bad_index == 1


def test_a_flag_waved_through_without_a_reason_is_refused():
    """A flag accepted silently is indistinguishable from one nobody read."""
    with pytest.raises(ValueError, match="needs a reason"):
        FlagDisposition(rule="charge scored high", disposition="accepted",
                        reviewer="someone")


def test_a_disposition_needs_a_named_reviewer():
    with pytest.raises(ValueError, match="named reviewer"):
        FlagDisposition(rule="r", disposition="accepted", reviewer="",
                        reason="because")


def test_a_decision_needs_a_named_decision_maker():
    with pytest.raises(ValueError, match="named decision maker"):
        Decision(prospect="P", basin="cauvery", outcome="drill",
                 decided_by="")


def test_drilling_over_an_unanswered_blocking_flag_is_recorded_not_refused(
        tmp_path):
    """Refusing would push the real decision outside the ledger.

    An exploration director may overrule any rule here, and a record of
    an overruled flag is worth far more than a clean ledger that stops
    at the hard cases. So the objection is written into the record
    instead.
    """
    prospect = a_prospect(basin="mahanadi")
    risked = risk(prospect,
                  Factors(trap=0.7, reservoir=0.6, charge=0.85, seal=0.7),
                  Evidence(basin="mahanadi", seismic="3d-modern",
                           regional_seal_mapped=True))
    assert risked.must_answer

    ledger = Ledger(tmp_path / "decisions.jsonl")
    decision = Decision(prospect=prospect.name, basin="mahanadi",
                        outcome="drill", decided_by="director",
                        risked=risked)
    assert decision.unanswered()
    record(ledger, decision)

    flagged = overruled(ledger)
    assert len(flagged) == 1
    assert flagged[0].payload["unanswered_blocking_flags"]


def test_an_answered_flag_leaves_nothing_unanswered(tmp_path):
    prospect = a_prospect(basin="mahanadi")
    risked = risk(prospect,
                  Factors(trap=0.7, reservoir=0.6, charge=0.85, seal=0.7),
                  Evidence(basin="mahanadi", seismic="3d-modern",
                           regional_seal_mapped=True))
    decision = Decision(
        prospect=prospect.name, basin="mahanadi", outcome="drill",
        decided_by="director", risked=risked,
        dispositions=[FlagDisposition(rule=f.rule, disposition="resolved",
                                      reviewer="chief geologist")
                      for f in risked.must_answer])
    assert decision.unanswered() == []

    ledger = Ledger(tmp_path / "decisions.jsonl")
    record(ledger, decision)
    assert overruled(ledger) == []


def test_an_unknown_outcome_is_refused():
    with pytest.raises(ValueError, match="outcome must be"):
        Decision(prospect="P", basin="cauvery", outcome="probably",
                 decided_by="someone")


# -------------------------------------------------------- determinism -----


def test_the_same_seed_gives_the_same_volumes():
    a = monte_carlo(a_prospect(), samples=10_000, seed=4)
    b = monte_carlo(a_prospect(), samples=10_000, seed=4)
    assert a.recoverable_m3 == b.recoverable_m3
    assert np.array_equal(a.recoverable_draws, b.recoverable_draws)


def test_different_seeds_give_different_volumes():
    a = monte_carlo(a_prospect(), samples=10_000, seed=4)
    b = monte_carlo(a_prospect(), samples=10_000, seed=5)
    assert a.recoverable_m3 != b.recoverable_m3


# ------------------------------------------------------- no real data -----


def test_the_analogue_table_holds_basins_not_operators_or_fields():
    """The repository's data rule, as a test rather than a promise.

    Published basin-level ranges only. A table of named fields with
    their volumes would be the kind of thing that must not be here,
    whatever its provenance.
    """
    from resx.frontier import FRONTIER_ANALOGUES
    for basin, row in FRONTIER_ANALOGUES.items():
        assert basin == basin.lower()
        assert " " not in basin.strip() or "-" in basin
        cos_low, cos_high, proven, rf_low, rf_high, wells = row
        assert 0.0 < cos_low <= cos_high < 1.0
        assert 0.0 < rf_low <= rf_high < 1.0
        assert isinstance(proven, bool)
        # Well counts are qualitative on purpose: a precise count would
        # be a claim about a specific drilling record.
        assert wells in ("very few", "few", "some", "many")
