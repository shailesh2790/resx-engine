"""Score a base model on turning questions into engine calls.

This is the brief's stage 0: run candidates untuned, pick on evidence
rather than on a model card. It answers one question -- can this model
produce a plan the engine would accept, for a question an engineer
actually asked -- and it answers it the same way for every candidate.

**Scoring is the validator plus the expected tools, nothing softer.** A
plan scores on three things: it parses, it validates against the live
tool schemas, and it calls the tools the case expects in the order the
case expects them. Arguments the question stated must survive into the
call with the right value after unit conversion. There is no partial
credit for a plan the engine would refuse to run.

**Declining is scored like any other case.** Two seed cases cannot be
answered by this engine, and the right output is a refusal that names
what is missing. A model that produces a confident plan for them has
failed those cases exactly as hard as one that picks the wrong tool, and
scoring them as "no plan produced, skip" would hide the failure mode the
brief cares most about.

**No constrained decoding here, and that matters to the number.** The
brief asks for schema-constrained decoding at inference so a malformed
call is impossible. This harness does not do that: it asks for JSON and
checks what comes back. So the score is a floor -- a measure of what the
base model does unaided -- and a constrained decoder would only move it
up. Saying which was measured is the difference between a baseline and
a claim.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .plan import normalise, parse, validate
from .seeds import benchmark_cases

SYSTEM = """You turn a petroleum engineer's question into calls to a \
physics engine. You never calculate a number yourself.

Reply with JSON only: a list of steps, each {"tool": name, "arguments": \
{...}}. Use only the tools listed. Convert units to what each argument \
asks for.

If the tools cannot answer the question, reply with [] and nothing else."""


def catalogue(registry, compact: bool = True) -> str:
    """The tool list a model is shown.

    Compact by default because a 1.5B model's attention is the scarce
    resource here: the full JSON Schema for eleven tools is several
    thousand tokens of braces, and what the model needs is the name, what
    it is for, and which arguments are required with their units.
    """
    lines = []
    for tool in registry.schemas():
        schema = tool["inputSchema"]
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        if compact:
            args = []
            for name in required:
                spec = properties.get(name) or {}
                unit = (spec.get("description") or "").split(".")[0][:40]
                args.append("%s (%s)" % (name, unit) if unit else name)
            lines.append("- %s: %s\n  required: %s"
                         % (tool["name"], tool["description"].split(".")[0],
                            ", ".join(args) or "none"))
        else:
            lines.append("- %s: %s\n  %s"
                         % (tool["name"], tool["description"],
                            json.dumps(schema)))
    return "\n".join(lines)


@dataclass
class CaseResult:
    """How one model did on one question."""

    template: str
    question: str
    expected: list
    got: list = field(default_factory=list)
    raw: str = ""
    parsed: bool = False
    valid: bool = False
    problems: str = ""
    arguments_ok: bool = False
    seconds: float = 0.0

    @property
    def should_decline(self) -> bool:
        return not self.expected

    @property
    def tools_right(self) -> bool:
        if self.should_decline:
            # Declining is an empty plan that parsed. A model that
            # produced unparseable prose has not declined, it has failed.
            return self.parsed and not self.got
        return self.valid and self.got == self.expected

    @property
    def found_the_tool(self) -> bool:
        """Did the right tool appear at all, even in a messy plan?

        Separated from `tools_right` because the two failures need
        different fixes and conflating them hides which one you have. A
        model that names the right tool and surrounds it with noise is a
        model that understood the question, and ordering and pruning are
        what tuning is good at. A model that never names it did not
        understand, and no amount of tuning on 2,000 examples will
        supply that.
        """
        if self.should_decline:
            return self.tools_right
        return bool(self.expected) and all(
            tool in self.got for tool in self.expected)

    @property
    def passed(self) -> bool:
        return self.tools_right and (self.should_decline or self.arguments_ok)


@dataclass
class Scorecard:
    """A candidate's results across the whole benchmark."""

    model: str = ""
    results: list = field(default_factory=list)

    def _subset(self, held_out=None) -> list:
        from .seeds import benchmark_cases as cases
        marked = {c.template: c.held_out for c in cases()}
        if held_out is None:
            return self.results
        return [r for r in self.results if marked.get(r.template) == held_out]

    def rate(self, attribute: str, held_out=None) -> float:
        rows = self._subset(held_out)
        if not rows:
            return 0.0
        return sum(1 for r in rows if getattr(r, attribute)) / len(rows)

    def arguments_rate(self) -> tuple:
        """Argument accuracy over the cases that actually had arguments.

        Reported with its denominator because without one it lies in the
        most flattering direction. `arguments_ok` is set True for a
        decline, since there is nothing to get wrong -- which is correct
        per case and useless in aggregate: a model that declines every
        question scored "arguments correct 100%" on this benchmark's
        first run. It passed 17% and the line above it read like a
        perfect score. The honest figure is over the cases where a plan
        was expected and the model produced one the schema accepted.
        """
        rows = [r for r in self.results
                if not r.should_decline and r.valid and r.got]
        if not rows:
            return 0.0, 0
        return sum(1 for r in rows if r.arguments_ok) / len(rows), len(rows)

    @property
    def median_seconds(self) -> float:
        times = sorted(r.seconds for r in self.results)
        if not times:
            return 0.0
        middle = len(times) // 2
        return (times[middle] if len(times) % 2
                else 0.5 * (times[middle - 1] + times[middle]))

    def describe(self) -> str:
        lines = [
            "%s on %d cases" % (self.model, len(self.results)),
            "  parsed as JSON      %3.0f%%" % (100 * self.rate("parsed")),
            "  schema-valid        %3.0f%%" % (100 * self.rate("valid")),
            "  found the tool      %3.0f%%" % (100 * self.rate("found_the_tool")),
            "  right tools exactly %3.0f%%" % (100 * self.rate("tools_right")),
            "  arguments correct   %3.0f%% (of %d cases that produced a "
            "schema-valid plan)" % (100 * self.arguments_rate()[0],
                                    self.arguments_rate()[1]),
            "  passed outright     %3.0f%%" % (100 * self.rate("passed")),
            "  median time         %.2f s" % self.median_seconds,
        ]
        declines = [r for r in self.results if r.should_decline]
        if declines:
            lines.append("  declined when it should  %3.0f%% (%d cases)"
                         % (100 * sum(1 for r in declines if r.tools_right)
                            / len(declines), len(declines)))
        held = self._subset(held_out=True)
        if held:
            lines.append("  held-out templates       %3.0f%% (%d cases)"
                         % (100 * self.rate("passed", held_out=True),
                            len(held)))
        return "\n".join(lines)


def _arguments_match(plan, case) -> bool:
    """Did the numbers the question stated survive into the call?

    Only the arguments the case names are checked. Demanding every
    optional argument would be scoring the schema's defaults rather than
    the model, and the defaults are already covered by their own test.
    """
    if not case.requires:
        return True
    by_tool = {}
    for step in plan:
        by_tool.setdefault(step["tool"], step["arguments"])
    for tool, expected in case.requires.items():
        got = by_tool.get(tool)
        if got is None:
            return False
        for name, value in expected.items():
            if name not in got:
                return False
            try:
                if abs(float(got[name]) - float(value)) > abs(value) * 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def score_plan(text: str, case, registry) -> CaseResult:
    """Everything except generating it, so the scoring is testable."""
    result = CaseResult(template=case.template, question=case.question,
                        expected=list(case.expects), raw=text)

    plan, problem = parse(text)
    if problem and not plan:
        # An empty list is a decline and parses; prose does not.
        result.problems = problem
        result.parsed = bool(re.search(r"^\s*\[\s*\]\s*$", (text or "").strip()))
        return result
    result.parsed = True

    if not plan:
        result.valid = True          # declining is a valid output
        result.arguments_ok = True
        return result

    checked = validate(plan, registry)
    result.valid = checked.ok
    result.problems = "" if checked.ok else checked.describe()
    if not checked.ok:
        result.got = [str(s.get("tool") or s.get("name") or "?")
                      for s in plan if isinstance(s, dict)]
        return result

    normalised = normalise(plan, registry)
    result.got = [step["tool"] for step in normalised]
    result.arguments_ok = _arguments_match(normalised, case)
    return result


def run(generate, registry, model_name: str = "", cases=None) -> Scorecard:
    """Score a candidate.

    `generate(system, user)` returns the model's reply as text. Passing
    it in rather than loading a model here keeps this file importable
    with no inference stack installed, which is why its tests run in the
    ordinary suite.
    """
    card = Scorecard(model=model_name or "model")
    tools = catalogue(registry)

    for case in (cases if cases is not None else benchmark_cases()):
        user = "Tools:\n%s\n\nQuestion: %s" % (tools, case.question)
        started = time.perf_counter()
        try:
            text = generate(SYSTEM, user)
        except Exception as exc:                            # noqa: BLE001
            text = ""
            card.results.append(CaseResult(
                template=case.template, question=case.question,
                expected=list(case.expects), raw="",
                problems="generation failed: %s" % exc,
                seconds=time.perf_counter() - started))
            continue
        result = score_plan(text, case, registry)
        result.seconds = time.perf_counter() - started
        card.results.append(result)

    return card
