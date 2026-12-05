"""The contract a plan must satisfy before anything runs it.

A language model's job here is to turn a question into a sequence of
engine calls. It never produces a number. So the only thing it can get
wrong is the *shape* of the request -- a tool that does not exist, an
argument the tool never heard of, a string where a number belongs -- and
every one of those is checkable before a single calculation happens.

The PRD asks for schema-constrained decoding so that a malformed call is
impossible. Constrained decoding is the right thing to do and it is not
sufficient on its own: it depends on the decoder, the runtime and the
quantisation all behaving, and a model card for one of the candidate
bases warns in plain terms that it invents function names. So the
constraint is enforced again here, after generation, where it is a
property of the system rather than of the sampler.

**Validation is against the live registry, not a copy of it.** A frozen
list of tool names in this file would be a second source of truth, and
the first time a tool gained an argument the validator would start
passing calls the engine refuses. The schemas come from the registry the
product actually serves.

**An invalid plan is refused, never repaired.** It is tempting to drop
the unknown argument and run the rest, and that is how a model learns
that malformed output is survivable. The failure is reported with enough
detail to retry -- which tool, which argument, what was expected -- and
nothing executes.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

# A plan longer than this is not a study, it is a model that has lost the
# thread. The PRD's own risk table says to keep plans short and
# tool-driven on a 4B base.
MAX_STEPS = 8

JSON_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass
class PlanProblem:
    """One reason a plan cannot be run, in terms a model can act on."""

    step: int                 # 1-based; 0 means the plan as a whole
    tool: str
    detail: str

    def __str__(self) -> str:
        where = "step %d (%s)" % (self.step, self.tool) if self.step else "plan"
        return "%s: %s" % (where, self.detail)


@dataclass
class Validation:
    """Whether a plan may run, and everything wrong with it if not."""

    problems: list = field(default_factory=list)
    steps: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems

    def describe(self) -> str:
        if self.ok:
            return "plan of %d step%s validates against the tool schemas" % (
                self.steps, "" if self.steps == 1 else "s")
        return "; ".join(str(problem) for problem in self.problems)


def parse(text) -> tuple:
    """Read a plan out of whatever the model produced.

    Returns `(plan, problem)`. A model asked for JSON will sometimes wrap
    it in prose or a fenced block, and refusing that is pedantry rather
    than safety -- the shape is still checkable. What is *not* accepted
    is guessing at a structure that is not there.
    """
    if isinstance(text, list):
        return text, ""
    if isinstance(text, dict):
        return ([text.get("plan")] if isinstance(text.get("plan"), dict)
                else text.get("plan") or [text]), ""
    if not isinstance(text, str):
        return [], "a plan must be JSON, got %s" % type(text).__name__

    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", body, re.S)
    if fence:
        body = fence.group(1).strip()
    else:
        # The first bracketed run, so a sentence before the JSON is fine.
        start = min((i for i in (body.find("["), body.find("{")) if i >= 0),
                    default=-1)
        if start > 0:
            body = body[start:]

    try:
        loaded = json.loads(body)
    except ValueError as exc:
        return [], "the plan is not valid JSON: %s" % exc

    if isinstance(loaded, dict):
        loaded = loaded.get("plan", [loaded])
    if not isinstance(loaded, list):
        return [], "a plan must be a list of steps, got %s" % type(
            loaded).__name__
    return loaded, ""


def _check_value(name, value, spec, tool, index, problems) -> None:
    kind = spec.get("type")
    expected = JSON_TYPES.get(kind)
    if expected and not isinstance(value, expected):
        # A bool is an int in Python, and "true" where a number belongs is
        # exactly the sort of thing a small model does.
        if not (kind in ("number", "integer") and isinstance(value, bool)):
            if isinstance(value, expected if expected else object):
                return
        problems.append(PlanProblem(
            index, tool, "%s should be a %s, got %s"
            % (name, kind, type(value).__name__)))
        return

    if kind in ("number", "integer") and isinstance(value, (int, float)):
        if isinstance(value, bool):
            problems.append(PlanProblem(
                index, tool, "%s should be a %s, got a boolean"
                % (name, kind)))
        elif not math.isfinite(float(value)):
            problems.append(PlanProblem(
                index, tool,
                "%s is %s. A non-finite number is never a measurement, and "
                "the engine would carry it into every result that followed."
                % (name, value)))

    choices = spec.get("enum")
    if choices and value not in choices:
        problems.append(PlanProblem(
            index, tool, "%s must be one of %s, got %r"
            % (name, ", ".join(str(c) for c in choices), value)))


def validate(plan, registry) -> Validation:
    """Check a plan against the schemas the product actually serves."""
    result = Validation()

    if not isinstance(plan, list):
        result.problems.append(PlanProblem(
            0, "", "a plan must be a list of steps"))
        return result
    if not plan:
        result.problems.append(PlanProblem(
            0, "", "the plan is empty. If the question cannot be answered "
                   "with these tools, decline and say which data is "
                   "missing -- an empty plan looks like a dropped answer."))
        return result
    if len(plan) > MAX_STEPS:
        result.problems.append(PlanProblem(
            0, "", "%d steps is more than the %d allowed. A study this long "
                   "is usually a plan that lost the thread rather than a "
                   "question that needed it." % (len(plan), MAX_STEPS)))
        return result

    schemas = {tool["name"]: tool["inputSchema"] for tool in registry.schemas()}
    result.steps = len(plan)

    for position, step in enumerate(plan, start=1):
        if not isinstance(step, dict):
            result.problems.append(PlanProblem(
                position, "", "a step must be an object with a tool and "
                              "arguments, got %s" % type(step).__name__))
            continue

        tool = step.get("tool") or step.get("name") or ""
        if not isinstance(tool, str) or not tool:
            result.problems.append(PlanProblem(
                position, "", "a step needs a tool name"))
            continue

        schema = schemas.get(tool)
        if schema is None:
            # The failure the Phi-4 card warns about by name.
            close = [known for known in schemas
                     if known.split("_")[0] == tool.split("_")[0]]
            hint = (" Did you mean %s?" % ", ".join(sorted(close))) if close \
                else " Available: %s." % ", ".join(sorted(schemas))
            result.problems.append(PlanProblem(
                position, tool, "no such tool.%s" % hint))
            continue

        arguments = step.get("arguments", step.get("args"))
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            result.problems.append(PlanProblem(
                position, tool, "arguments must be an object, got %s"
                % type(arguments).__name__))
            continue

        properties = schema.get("properties") or {}
        for required in schema.get("required") or []:
            if required not in arguments:
                spec = properties.get(required) or {}
                unit = spec.get("description", "")
                result.problems.append(PlanProblem(
                    position, tool, "%s is required%s"
                    % (required, " (%s)" % unit.split(".")[0] if unit else "")))

        for name, value in arguments.items():
            spec = properties.get(name)
            if spec is None:
                result.problems.append(PlanProblem(
                    position, tool, "%s is not an argument of this tool. "
                    "Accepted: %s." % (name, ", ".join(sorted(properties)))))
                continue
            _check_value(name, value, spec, tool, position, result.problems)

    return result


def normalise(plan, registry) -> list:
    """A validated plan in the exact shape the agent surface expects.

    Only ever called on a plan that already validated, so it assumes
    nothing and repairs nothing -- it renames `args` to `arguments` and
    drops anything the model added alongside, which is presentation
    rather than meaning.
    """
    out = []
    for step in plan:
        tool = step.get("tool") or step.get("name")
        arguments = step.get("arguments", step.get("args")) or {}
        out.append({"tool": tool, "arguments": dict(arguments)})
    return out
