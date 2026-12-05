"""The plan contract and the guard, which are what make a local model
safe to put in front of an engineer.

No model is involved in any of these tests, deliberately. Both pieces
have to hold whatever produced the output -- a fine-tuned 4B, a hosted
model, or the rules planner the Agent Desk uses today -- and a test that
needed a model to run would not be run.

The guard tests carry most of the weight. The PRD makes "no invented
numbers" the one hard gate with zero failures allowed, and cites prior
work where fine-tuning lifted accuracy substantially and invented
numbers persisted anyway. The point of a mechanical gate is that it does
not care how good the model got.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from resx.mcp.tools import build_registry
from resx.sovereign.guard import (
    ORDINAL_CEILING,
    agrees,
    check,
    numbers_in,
    significant_digits,
)
from resx.sovereign.plan import (
    MAX_STEPS,
    normalise,
    parse,
    validate,
)


@pytest.fixture(scope="module")
def registry():
    return build_registry()


GOOD_STEP = {
    "tool": "well_pressure_traverse",
    "arguments": {
        "depth_ft": 8000.0,
        "tubing_id_in": 2.441,
        "wellhead_pressure_psia": 400.0,
        "gas_rate_scf_d": 1.5e6,
    },
}


# ------------------------------------------------------------ reading --


def test_a_bare_json_list_is_a_plan():
    plan, problem = parse('[{"tool": "x", "arguments": {}}]')
    assert not problem
    assert plan == [{"tool": "x", "arguments": {}}]


def test_a_fenced_block_is_accepted():
    """Refusing a model's markdown fence is pedantry, not safety -- the
    shape is still checkable."""
    plan, problem = parse('Here is the plan:\n```json\n[{"tool": "x"}]\n```')
    assert not problem
    assert plan == [{"tool": "x"}]


def test_prose_before_the_json_is_tolerated():
    plan, problem = parse('I will run one call. [{"tool": "x"}]')
    assert not problem
    assert plan == [{"tool": "x"}]


def test_text_with_no_plan_in_it_is_reported_not_guessed():
    plan, problem = parse("I am not sure which tool to use.")
    assert plan == []
    assert "not valid JSON" in problem


# --------------------------------------------------------- validating --


def test_a_well_formed_plan_validates(registry):
    result = validate([GOOD_STEP], registry)
    assert result.ok, result.describe()
    assert result.steps == 1


def test_an_invented_tool_name_is_refused_with_the_real_ones(registry):
    """The failure one candidate base model's own card warns about by
    name, so it is checked rather than hoped about."""
    result = validate([{"tool": "well_pressure_calculator", "arguments": {}}],
                      registry)
    assert not result.ok
    assert "no such tool" in result.describe()
    # And it points at the near miss rather than only listing everything.
    assert "well_pressure_traverse" in result.describe()


def test_a_missing_required_argument_names_it_and_its_unit(registry):
    step = {"tool": "well_pressure_traverse",
            "arguments": {"depth_ft": 8000.0}}
    result = validate([step], registry)
    assert not result.ok
    assert "tubing_id_in is required" in result.describe()
    assert "wellhead_pressure_psia is required" in result.describe()


def test_an_argument_the_tool_never_heard_of_is_refused(registry):
    step = {"tool": "well_pressure_traverse",
            "arguments": dict(GOOD_STEP["arguments"], tubing_diameter_mm=62.0)}
    result = validate([step], registry)
    assert not result.ok
    assert "tubing_diameter_mm is not an argument" in result.describe()
    # Naming what is accepted is what lets a second attempt be better.
    assert "tubing_id_in" in result.describe()


def test_a_string_where_a_number_belongs_is_refused(registry):
    step = {"tool": "well_pressure_traverse",
            "arguments": dict(GOOD_STEP["arguments"], depth_ft="8000 ft")}
    result = validate([step], registry)
    assert not result.ok
    assert "depth_ft should be a number" in result.describe()


def test_a_value_outside_an_enum_is_refused(registry):
    step = {"tool": "well_pressure_traverse",
            "arguments": dict(GOOD_STEP["arguments"], correlation="gray")}
    result = validate([step], registry)
    assert not result.ok
    assert "must be one of" in result.describe()


def test_a_non_finite_number_is_refused(registry):
    """It is never a measurement, and the engine would carry it into
    every result that followed."""
    step = {"tool": "well_pressure_traverse",
            "arguments": dict(GOOD_STEP["arguments"],
                              depth_ft=float("inf"))}
    result = validate([step], registry)
    assert not result.ok
    assert "never a measurement" in result.describe()


def test_an_empty_plan_is_refused_rather_than_run(registry):
    """Declining is a correct output; an empty plan is a dropped one, and
    they must not look alike."""
    result = validate([], registry)
    assert not result.ok
    assert "decline and say which data is missing" in result.describe()


def test_a_runaway_plan_is_refused(registry):
    result = validate([GOOD_STEP] * (MAX_STEPS + 1), registry)
    assert not result.ok
    assert "lost the thread" in result.describe()


def test_every_problem_is_reported_not_just_the_first(registry):
    """A model that gets one correction per attempt takes as many
    attempts as it made mistakes."""
    step = {"tool": "well_pressure_traverse", "arguments": {}}
    result = validate([step], registry)
    assert len(result.problems) >= 3


def test_validation_reads_the_live_registry(registry):
    """Not a frozen copy. A second source of truth would start passing
    calls the engine refuses the first time a tool changed."""
    names = {tool["name"] for tool in registry.schemas()}
    result = validate([{"tool": sorted(names)[0], "arguments": {}}], registry)
    # It may fail on arguments, but never on the tool being unknown.
    assert "no such tool" not in result.describe()


def test_normalise_gives_the_shape_the_agent_surface_expects(registry):
    plan = normalise([{"name": "well_pressure_traverse",
                       "args": GOOD_STEP["arguments"], "why": "ignored"}],
                     registry)
    assert plan == [GOOD_STEP]


# ------------------------------------------------- the guard, the gate --


ENGINE = {"outputs": {"bottomhole_pressure_psia": 510.7952,
                      "elevation_fraction": 0.7612,
                      "friction_fraction": 0.2388}}


def test_a_well_rounded_figure_passes():
    """510.8 is 510.7952 written for a human. A guard that demanded exact
    equality would block every readable sentence and be switched off
    within a day."""
    report = check("Bottomhole pressure is 510.8 psia.", [ENGINE])
    assert report.passed, report.describe()


def test_a_figure_the_engine_never_produced_is_blocked():
    report = check("Bottomhole pressure is 612.4 psia.", [ENGINE])
    assert not report.passed
    assert "612.4" in report.describe()
    assert "worse than no answer" in report.describe()


def test_the_same_number_at_fewer_figures_still_passes():
    """511 is 510.7952 stated to three figures, and blocking it would be
    wrong. I had this backwards at first and the guard was right."""
    assert agrees(511.0, 510.7952, significant_digits("511"))
    assert check("Bottomhole pressure is 511 psia.", [ENGINE]).passed


def test_precision_the_engine_never_produced_is_blocked():
    """A figure claiming more precision than the engine gave is its own
    kind of invention: 510.79999 is a different number from 510.7952."""
    report = check("Bottomhole pressure is 510.79999 psia.", [ENGINE])
    assert not report.passed


def test_a_number_from_the_question_is_not_an_invention():
    """Repeating the engineer's own input back is not a fabrication."""
    report = check("At 8000 ft the pressure is 510.8 psia.", [ENGINE],
                   asked="What is the bottomhole pressure at 8000 ft?")
    assert report.passed, report.describe()


def test_ordinals_and_years_pass():
    report = check(
        "Step 2 of 3 ran in 2026 and gave 510.8 psia.", [ENGINE],
        asked="")
    assert report.passed, report.describe()
    assert ORDINAL_CEILING >= 3


def test_a_cited_passage_grounds_a_figure():
    report = check("The last test recorded 1,240 stb/d.", [ENGINE],
                   citations=["Well test 14 Mar 2024: 1240 stb/d, 38% water"])
    assert report.passed, report.describe()


def test_with_no_engine_output_the_guard_fails_closed():
    """A guard with nothing to compare against must not wave an answer
    through."""
    report = check("Bottomhole pressure is 510.8 psia.", [])
    assert not report.passed
    assert "fail closed" in " ".join(report.notes)


def test_percentages_and_fractions_are_checked_too():
    report = check("Gravity accounts for 76% of the drop.", [ENGINE])
    assert report.passed, report.describe()
    bad = check("Gravity accounts for 91% of the drop.", [ENGINE])
    assert not bad.passed


def test_every_offending_figure_is_named_not_only_the_first():
    report = check("It made 612.4 psia at 44% gravity.", [ENGINE])
    assert len(report.invented) == 2
    assert "612.4" in report.describe() and "44" in report.describe()


def test_a_thousands_separator_is_read_as_one_number():
    report = check("Cumulative oil 19,741,876 stb.",
                   [{"outputs": {"FOPT": 19741876.4}}])
    assert report.passed, report.describe()


def test_numbers_are_found_anywhere_in_a_nested_result():
    """Engine output arrives as provenance bundles, not a flat list."""
    found = numbers_in({"a": [1.0, {"b": 2.5}], "c": "rate 3.25 stb/d"})
    assert 1.0 in found and 2.5 in found and 3.25 in found


def test_booleans_are_not_numbers():
    assert numbers_in({"ok": True, "n": 4.0}) == [4.0]


def test_an_answer_with_no_figures_passes_trivially():
    report = check("The well will not flow at this wellhead pressure.",
                   [ENGINE])
    assert report.passed
    assert report.figures == []


def test_the_guard_does_not_claim_the_number_is_the_right_one():
    """The limit, demonstrated rather than described. An answer that
    quotes the friction share where the gravity share was asked for
    passes, because both came from the engine. Whether it answered the
    question is the benchmark's end-to-end suite, not this gate's."""
    wrong_but_real = check("Gravity accounts for 24% of the drop.", [ENGINE])
    assert wrong_but_real.passed


def test_a_split_number_cannot_sneak_through_as_ordinals():
    """The bug that made this gate porous. With the thousands branch
    written greedily, "2026" came out as 202 and 6 and a fabricated
    figure could pass in pieces, each small enough to read as an
    ordinal."""
    from resx.sovereign.guard import NUMBER
    assert [m.group(0) for m in NUMBER.finditer("in 2026 we made 1,240")] == [
        "2026", "1,240"]
    assert not check("Cumulative was 4821 stb.", [ENGINE]).passed
