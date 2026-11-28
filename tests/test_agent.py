"""The agent's four rules, each checked against the real engine.

A scripted model stands in for the language model, so these run offline
and deterministically. What is under test is everything that is *not* the
model: that tools really run, that impossible inputs are stopped before
they reach the engine, that the defaults the engine applied are named,
and that a number nobody computed is caught.

The one test here that is not about the agent is
`test_the_handler_defaults_are_what_the_handlers_do`. The assumption log
is only worth having if it is true, and it is a hand-written list sitting
beside handlers that can change under it. A log that confidently names a
default the engine did not apply is worse than no log, because an engineer
reads it and stops asking.
"""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from resx.agent import (Call, ModelError, Reply, ResXAgent, Scripted,
                        catalogue, from_spec, review)
from resx.agent.guard import numbers_in, ungrounded
from resx.agent.loop import HANDLER_DEFAULTS, assumptions_for
from resx.mcp.tools import build_registry

WELL = {
    "reservoir_pressure_psia": 3000.0, "max_rate_stb_d": 1500.0,
    "depth_ft": 8000.0, "tubing_id_in": 2.441,
    "wellhead_pressure_psia": 200.0,
    "gas_oil_ratio_scf_stb": 500.0, "water_cut": 0.5,
}


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def agent(registry, replies, **kw):
    return ResXAgent(Scripted(replies), registry, **kw)


# ------------------------------------------------- the engine computes --


def test_a_tool_call_reaches_the_engine_and_carries_its_bundle(registry):
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis", dict(WELL))]),
        Reply(content="The well flows."),
    ]).run("Operating point?")
    assert len(t.steps) == 1
    step = t.steps[0]
    assert step.ran is True
    assert step.is_error is False
    # The digest is what an auditor looks up, so the transcript must quote
    # the same one the registry printed rather than inventing a reference.
    assert step.digest, "no provenance bundle digest was captured"
    assert step.digest in t.render()


def test_an_unknown_tool_is_reported_rather_than_invented(registry):
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_magic", {})]),
        Reply(content="No such tool."),
    ]).run("do magic")
    assert t.steps == []
    assert t.answer == "No such tool."


def test_a_model_that_never_answers_stops_rather_than_looping(registry):
    calls = [Reply(calls=[Call("c%d" % i, "well_nodal_analysis", dict(WELL))])
             for i in range(6)]
    t = agent(registry, calls, max_steps=3).run("Operating point?")
    assert t.stopped
    assert "3 steps" in t.stopped


def test_an_unreachable_model_is_reported_not_raised(registry):
    t = agent(registry, []).run("Operating point?")      # script runs out
    assert t.stopped
    assert t.answer == ""


# --------------------------------------------------- field judgement ----


def test_water_cut_as_a_percentage_stops_the_call(registry):
    """The load-bearing one. A percent where a fraction belongs is the
    commonest unit slip in this domain, and the engine would answer it."""
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis", dict(WELL, water_cut=50))]),
        Reply(content="I need the water cut as a fraction."),
    ]).run("50% water cut")
    step = t.steps[0]
    assert step.ran is False, "the engine ran on an impossible input"
    assert any(f.severity == "stop" and f.rule == "water-cut-as-percent"
               for f in step.findings)


def test_a_wellhead_above_reservoir_pressure_stops_the_call(registry):
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis",
                          dict(WELL, wellhead_pressure_psia=3200.0))]),
        Reply(content="That well cannot flow."),
    ]).run("Operating point?")
    assert t.steps[0].ran is False
    assert any(f.rule == "no-drawdown" for f in t.steps[0].findings)


def test_casing_sized_tubing_stops_the_call():
    found = review("well_nodal_analysis", dict(WELL, tubing_id_in=9.625))
    assert any(f.rule == "tubing-id-plausible" and f.severity == "stop"
               for f in found)


def test_a_condensate_gor_warns_but_still_runs(registry):
    """A warn must not block: the engineer may well mean it."""
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis",
                          dict(WELL, gas_oil_ratio_scf_stb=9000.0))]),
        Reply(content="Flowing."),
    ]).run("Operating point?")
    assert t.steps[0].ran is True
    assert any(f.rule == "condensate-gor" and f.severity == "warn"
               for f in t.steps[0].findings)


def test_every_finding_names_a_source():
    """An engineer has to be able to argue with the threshold, which means
    knowing where it came from."""
    for args in (dict(WELL, water_cut=50), dict(WELL, tubing_id_in=9.625),
                 dict(WELL, gas_oil_ratio_scf_stb=9000.0),
                 dict(WELL, api_gravity=0.85)):
        for f in review("well_nodal_analysis", args):
            assert f.source.strip(), f.rule


def test_the_catalogue_lists_every_rule():
    listed = catalogue()
    assert listed
    assert any("water-cut-as-percent" in line for line in listed)
    assert all("(" in line and ")" in line for line in listed)


# ------------------------------------------------------- the guard ------


@pytest.mark.parametrize("written,ok", [
    ("oil is 504.3 stb/d", True),        # exact
    ("oil is 504 stb/d", True),          # rounded
    ("about 504.30 stb/d", True),        # trailing zero
    ("water cut is 50%", True),          # percent of 0.5
    ("oil is 871.2 stb/d", False),       # invented
    ("3 wells", True),                   # small integer, a count
    ("in 1980 Fetkovich showed", True),  # a year
])
def test_the_guard_separates_grounded_numbers_from_invented_ones(written, ok):
    evidence = [{"outputs": {"oil_rate_stb_d": 504.3, "water_cut": 0.5}}]
    assert (ungrounded(written, evidence) == []) is ok


def test_the_guard_reads_numbers_out_of_the_question_too():
    """A figure the user supplied is grounded; they are the source."""
    assert ungrounded("at 8000 ft", ["the well is 8000 ft deep"]) == []


def test_numbers_in_handles_thousands_separators():
    values = [v for v, _, _ in numbers_in("1,234.5 and 900")]
    assert 1234.5 in values and 900.0 in values


def test_an_invented_number_forces_one_revision_then_is_marked(registry):
    """Caught once, the model gets a chance to fix it. Caught twice, the
    figure travels with a warning rather than being silently dropped."""
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis", dict(WELL))]),
        Reply(content="Oil is 9999.7 stb/d."),
        Reply(content="Oil is 8888.3 stb/d."),
    ]).run("Operating point?")
    assert t.revised is True
    assert t.ungrounded == ["8888.3"]
    assert "do not act on them" in t.render()


def test_a_clean_answer_is_not_revised(registry):
    t = agent(registry, [
        Reply(calls=[Call("c1", "well_nodal_analysis", dict(WELL))]),
        Reply(content="The well flows; see the bundle."),
    ]).run("Operating point?")
    assert t.revised is False
    assert t.ungrounded == []


# --------------------------------------------------- the assumptions ----


def test_the_defaults_a_call_relied_on_are_named(registry):
    schema = {s["name"]: s for s in registry.schemas()}["well_nodal_analysis"]
    said = assumptions_for("well_nodal_analysis", schema["inputSchema"],
                           {k: v for k, v in WELL.items()
                            if k != "water_cut"})
    joined = " ".join(said)
    assert "correlation" in joined and "beggs_brill" in joined
    assert "water_cut" in joined
    # temperature_f is read by the handler but is not in the schema, so a
    # caller reading only the schema would never learn it was assumed.
    assert "temperature_f" in joined


def test_a_value_the_caller_gave_is_not_reported_as_an_assumption(registry):
    schema = {s["name"]: s for s in registry.schemas()}["well_nodal_analysis"]
    said = assumptions_for("well_nodal_analysis", schema["inputSchema"],
                           dict(WELL, correlation="hagedorn_brown"))
    assert not any("correlation" in s for s in said)


def test_the_handler_defaults_are_what_the_handlers_do(registry):
    """The assumption log is a hand-written list beside code that moves.

    Every default named in HANDLER_DEFAULTS must appear in the handler's
    own source, directly or through a helper it calls. If this fails the
    list has drifted, and the agent is telling engineers the engine
    assumed something it did not.
    """
    import resx.mcp.tools as tools_module

    for name, defaults in HANDLER_DEFAULTS.items():
        tool = registry._tools.get(name)
        assert tool is not None, "%s is in HANDLER_DEFAULTS but not in the registry" % name
        source = inspect.getsource(tool.handler)
        # Helpers the handler delegates to, so `_gas(args)` is followed.
        for helper in ("_gas", "_correlation", "_oil"):
            if helper + "(" in source and hasattr(tools_module, helper):
                source += inspect.getsource(getattr(tools_module, helper))
        schema = tool.schema.get("properties", {})
        for key, value in defaults.items():
            in_schema = key in schema and "default" in schema[key]
            assert in_schema or key in source, (
                "%s.%s is claimed as a handler default but the handler never "
                "reads it" % (name, key))
            if in_schema:
                continue
            # The value may be written as a literal (`0.0`) or reached
            # through a module constant (`BEGGS_BRILL`), so both count.
            spellings = {repr(value), str(value),
                         str(value).rstrip("0").rstrip(".")}
            spellings |= {const for const, held in vars(tools_module).items()
                          if isinstance(held, str) and held == value
                          and const.isupper()}
            assert any(s and s in source for s in spellings), (
                "%s.%s is claimed to default to %r, which does not appear "
                "in the handler under any spelling" % (name, key, value))


# ------------------------------------------------------- model specs ----


def test_a_missing_model_spec_says_how_to_give_one(monkeypatch):
    monkeypatch.delenv("RESX_MODEL", raising=False)
    with pytest.raises(ModelError, match="no model given"):
        from_spec("")


def test_model_specs_resolve_to_endpoints(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert from_spec("ollama:qwen3:8b").base_url == "http://localhost:11434/v1"
    assert from_spec("q@http://gpu:8000/v1").base_url == "http://gpu:8000/v1"
    assert from_spec("openai:gpt-4.1").base_url == "https://api.openai.com/v1"


def test_an_unreadable_spec_is_refused():
    with pytest.raises(ModelError, match="cannot read model spec"):
        from_spec("just-a-name")


def test_no_model_is_contacted_by_default(registry):
    """ResX must not call out on its own. The only endpoint it ever uses is
    the one the operator named."""
    t = agent(registry, [Reply(content="hello")]).run("hello")
    assert t.endpoint == "scripted"
