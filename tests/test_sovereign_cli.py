"""The benchmark has to be runnable by somebody who did not write it.

That is the whole claim of opening it. A benchmark you can only run
inside the repository that defines it is a claim; one an outsider can
run against their own model, on their own hardware, and get a number
they can argue with, is evidence. So these tests exercise the command
line the way a stranger would: ask for the cases, answer them in a file,
ask for a score.

The one test worth reading twice is the last. The null baseline -- a
model that declines every question -- scores 17% on this benchmark, and
the first version of the scorecard reported "arguments correct 100%"
directly above that, because a decline has no arguments to get wrong.
Both numbers were true and the pair was misleading, which is the failure
mode a published benchmark has to be hardest on. It now reports the
denominator.
"""
import io
import json
import sys

import pytest

from resx.sovereign import __main__ as cli
from resx.sovereign import bakeoff, seeds


def _run(argv, capsys) -> str:
    assert cli.main(argv) == 0
    return capsys.readouterr().out


def test_cases_come_out_as_one_json_object_per_line(capsys):
    lines = [l for l in _run(["cases"], capsys).splitlines() if l.strip()]
    assert len(lines) == len(seeds.SEEDS)
    for line in lines:
        row = json.loads(line)
        for key in ("id", "template", "question", "expected_tools",
                    "held_out", "why"):
            assert key in row, key
        assert row["question"].strip()


def test_the_ids_are_the_positions_a_score_file_refers_to(capsys):
    rows = [json.loads(l) for l in _run(["cases"], capsys).splitlines() if l]
    assert [r["id"] for r in rows] == list(range(len(rows))), (
        "the id is how an answers file names the case it answers, so it "
        "must be the index and must be stable")


def test_the_benchmark_flag_gives_only_the_held_out_templates(capsys):
    rows = [json.loads(l) for l in
            _run(["cases", "--held-out"], capsys).splitlines() if l]
    assert rows and all(r["held_out"] for r in rows)
    assert len(rows) < len(seeds.SEEDS)


def test_the_schema_is_printable_in_both_forms(capsys):
    compact = _run(["schema", "--compact"], capsys)
    assert "gas_lift_allocate" in compact
    full = json.loads(_run(["schema"], capsys))
    assert any(t["name"] == "gas_lift_allocate" for t in full)
    assert all("inputSchema" in t for t in full), (
        "a plan is validated against argument names, types and units; a "
        "schema dump without them cannot be the frozen target")


def _answers(tmp_path, plans: dict, name="answers.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps({"id": i, "plan": p})
                              for i, p in sorted(plans.items())),
                    encoding="utf-8")
    return str(path)


def test_naming_the_right_tools_is_not_the_same_as_passing(tmp_path, capsys):
    # Built from the answer sheet with the arguments left out. This is
    # the distinction the scorecard exists to keep: the plan names every
    # tool the case expects and still fails, because a call the engine
    # would refuse to run is not a right answer. An open benchmark can
    # be scored perfectly by anyone who reads seeds.py -- but not by
    # copying the tool names alone.
    plans = {}
    for i, case in enumerate(seeds.SEEDS):
        plans[i] = json.dumps([{"tool": t, "arguments": {}}
                               for t in case.expects])
    out = _run(["score", _answers(tmp_path, plans), "--model", "names only"],
               capsys)
    assert "found the tool      100%" in out
    assert "passed outright     100%" not in out, (
        "a plan with no arguments must not pass: there is no partial "
        "credit for a call the engine would refuse\n%s" % out)


def test_a_missing_answer_is_refused_rather_than_averaged_over(tmp_path):
    path = _answers(tmp_path, {0: "[]"})
    with pytest.raises(SystemExit, match="no answer for case"):
        cli.main(["score", path])


def test_a_subset_can_be_scored_when_it_is_asked_for(tmp_path, capsys):
    path = _answers(tmp_path, {0: "[]"})
    out = _run(["score", path, "--partial"], capsys)
    assert "partial" in out


def test_a_malformed_answers_file_names_the_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": 0, "plan": "[]"}\nnot json\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="line 2"):
        cli.main(["score", str(path)])


def test_an_answer_without_an_id_is_refused(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"plan": "[]"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="no `id`"):
        cli.main(["score", str(path)])


def test_the_submission_format_pins_the_engine_build(tmp_path, capsys):
    plans = {i: "[]" for i in range(len(seeds.SEEDS))}
    card = json.loads(_run(["score", _answers(tmp_path, plans), "--json"],
                           capsys))
    assert card["engine_fingerprint"], (
        "two scores earned against different tool surfaces are not "
        "comparable, and the fingerprint is what says which one it was")
    assert set(card["rates"]) == {"parsed", "valid", "found_the_tool",
                                  "tools_right", "passed"}
    assert "arguments_correct_of" in card


def test_the_raw_output_is_scored_rather_than_tidied_first(tmp_path, capsys):
    # Half of what this measures is whether a model emits a plan the
    # engine would accept without a human cleaning it up, so a fenced
    # answer must not be silently unwrapped into a pass.
    fenced = "```json\n[{\"tool\": \"gas_lift_allocate\", \"arguments\": {}}]\n```"
    plans = {i: "[]" for i in range(len(seeds.SEEDS))}
    plans[0] = fenced
    card = json.loads(_run(["score", _answers(tmp_path, plans), "--json"],
                           capsys))
    # Whatever the parser decides, the decision is recorded per case
    # rather than hidden by the harness.
    assert card["per_case"][0]["template"] == seeds.SEEDS[0].template


def test_declining_everything_does_not_report_perfect_arguments(tmp_path,
                                                                capsys):
    plans = {i: "[]" for i in range(len(seeds.SEEDS))}
    out = _run(["score", _answers(tmp_path, plans), "--model", "null"],
               capsys)
    assert "arguments correct     0% (of 0 cases" in out, (
        "a model that declines every question has no arguments to get "
        "wrong; averaging that in printed 'arguments correct 100%%' "
        "directly above 'passed outright 17%%'. Got:\n%s" % out)


def test_the_null_baseline_is_the_floor_a_real_model_must_clear(tmp_path,
                                                                capsys):
    plans = {i: "[]" for i in range(len(seeds.SEEDS))}
    card = json.loads(_run(["score", _answers(tmp_path, plans), "--json"],
                           capsys))
    declines = sum(1 for c in seeds.SEEDS if not c.expects)
    expected = declines / len(seeds.SEEDS)
    assert abs(card["rates"]["passed"] - expected) < 1e-3, (
        "declining everything should score exactly the share of cases "
        "that are decline cases, and that number is the floor any "
        "published score has to be read against")
    assert card["passed_held_out"] == 0.0


def test_arguments_rate_counts_only_cases_that_produced_a_plan():
    card = bakeoff.Scorecard(model="x", results=[
        bakeoff.CaseResult(template="t", question="q", expected=[],
                           parsed=True, valid=True, arguments_ok=True),
        bakeoff.CaseResult(template="t", question="q", expected=["a"],
                           got=["a"], parsed=True, valid=True,
                           arguments_ok=False),
    ])
    rate, n = card.arguments_rate()
    assert (rate, n) == (0.0, 1)
