"""Verification: the reason anyone would trust a model found on a hub.

A general model hub tells you a model is popular. In this industry that
is worth nothing, because the model that gets downloaded most is the one
with the best README. What an engineer wants to know is whether it
survives contact with physics, and that is a question only a domain
engine can answer.

So a badge here is earned by running the model, not by reading about it.

Four tiers, in the order they get expensive:

  card        every required fact is stated, units included
  physics     the model's own outputs are checked against the engine --
              impossible values refused, field-judgement rules applied,
              behaviour across its declared range inspected
  benchmark   scored on the matching ResX Gym family, on a split the
              author never sees
  field       hindcast on real wells by a named operator. Not automatic,
              not ours to award, and the only tier that means the model
              has met a real reservoir

**What this does not do: sandbox anything.** `verify` imports and calls
the model in this process. That is correct for an author checking their
own work on their own machine, and it is not acceptable for a served
hub, where it would be remote code execution with extra steps. A hosted
hub must run this inside a container with no network and a wall-clock
limit, and that container does not exist yet. Phase zero is the library;
this is a limitation to fix before anything accepts a stranger's upload,
not after.

Three rules this module keeps.

**The author never sees the test split.** Benchmarks use the gym's
`test` seeds, which come from a disjoint range, so a model fitted to
every public task still faces unseen ones.

**A refusal is a pass.** A model that declines to answer outside its
declared range is behaving correctly, and scoring that as failure would
teach authors to guess rather than refuse -- which is the behaviour this
whole project exists to argue against.

**Physics failures name the input that caused them.** A verification
report saying "failed" is not actionable. Every failure here carries the
case that produced it, so an author can reproduce it in one call.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from resx.agent import judgement
from resx.gym import make_tasks, score
from resx.hub.card import Card, check as check_card
from resx.sim.provenance import engine_fingerprint

TIERS = ("card", "physics", "benchmark", "field")

# Which gym family verifies which declared task.
FAMILY_FOR_TASK = {
    "nodal": "nodal",
    "nodal-analysis": "nodal",
    "operating-point": "nodal",
    "dynacard": "dynacard",
    "dynacard-diagnosis": "dynacard",
    "rod-pump": "dynacard",
    "gaslift": "gaslift",
    "gas-lift-allocation": "gaslift",
}


@dataclass
class Report:
    """What verification found, tier by tier."""

    name: str
    tiers: dict = field(default_factory=dict)      # tier -> True/False/None
    problems: list = field(default_factory=list)   # each names its cause
    scores: dict = field(default_factory=dict)
    engine: str = ""
    notes: list = field(default_factory=list)

    @property
    def badge(self) -> str:
        """The highest tier passed, which is what a page displays."""
        earned = "none"
        for tier in TIERS:
            if self.tiers.get(tier) is True:
                earned = tier
            else:
                break
        return earned

    def describe(self) -> str:
        lines = ["%s -- badge: %s" % (self.name, self.badge)]
        for tier in TIERS:
            state = self.tiers.get(tier)
            mark = {True: "pass", False: "FAIL", None: "not run"}[state]
            lines.append("  %-10s %s" % (tier, mark))
        for problem in self.problems:
            lines.append("    - %s" % problem)
        if self.scores:
            lines.append("  scores: %s" % self.scores)
        return "\n".join(lines)


def verify(card: Card, model=None, tasks: int = 24,
           benchmark_tasks: int = 40) -> Report:
    """Run every tier that can be run, and stop at the first that fails.

    `model` is anything with `predict(prompt, task) -> dict`. Without
    one, only the card tier runs -- which is the honest result for an
    artifact that cannot be executed, rather than a badge for a good
    README.
    """
    report = Report(name=card.name, engine=engine_fingerprint())

    # --- tier 1: the card -------------------------------------------
    problems = check_card(card)
    report.tiers["card"] = not problems
    report.problems.extend(problems)
    if problems:
        return report

    if model is None:
        report.notes.append(
            "no runnable model was supplied, so only the card was checked. "
            "A complete card is not evidence that the model works.")
        return report

    family = FAMILY_FOR_TASK.get(str(card.fields.get("task", "")).lower())
    if family is None:
        report.notes.append(
            "task %r has no matching gym family, so physics and benchmark "
            "tiers cannot be run. Declare one of: %s"
            % (card.fields.get("task"), ", ".join(sorted(set(FAMILY_FOR_TASK)))))
        return report

    # --- tier 2: physics ---------------------------------------------
    physics = _physics_tier(card, model, family, tasks)
    report.tiers["physics"] = not physics["problems"]
    report.problems.extend(physics["problems"])
    report.scores.update(physics["scores"])
    if physics["problems"]:
        return report

    # --- tier 3: the benchmark ---------------------------------------
    bench = _benchmark_tier(model, family, benchmark_tasks)
    report.scores.update(bench["scores"])
    report.tiers["benchmark"] = bench["passed"]
    if not bench["passed"]:
        report.problems.append(
            "mean reward %.3f on %d unseen %s tasks is below the %.2f a "
            "badge requires" % (bench["scores"]["mean_reward"],
                                benchmark_tasks, family, bench["floor"]))

    # --- tier 4: the field -------------------------------------------
    # Never automatic. It means a named operator hindcast this on real
    # wells, and nothing in a sandbox can stand in for that.
    report.tiers["field"] = None
    report.notes.append(
        "field validation is not automatic: it requires a named operator "
        "to hindcast this on real wells and publish the result.")
    return report


def _physics_tier(card: Card, model, family: str, n: int) -> dict:
    """Does the model produce answers physics permits?

    Not "is it accurate" -- that is the benchmark. This asks whether its
    outputs are possible at all, which is a lower bar and a more
    revealing one: a model that returns a negative rate or a bottomhole
    pressure above the reservoir has not learned the problem, however
    well it scores on average.
    """
    problems, impossible, refusals = [], 0, 0
    tasks = make_tasks(family, n, split="dev")

    for task in tasks:
        try:
            answer = model.predict(task.prompt, task)
        except Exception as exc:                     # noqa: BLE001
            problems.append("%s raised on %s: %s: %s"
                            % (card.name, task.id, type(exc).__name__, exc))
            if len(problems) >= 3:
                break
            continue

        if answer is None:
            refusals += 1
            continue

        for note in _impossible(family, task, answer):
            impossible += 1
            problems.append("%s: %s" % (task.id, note))
            break

        if len(problems) >= 5:
            problems.append("stopping after five; fix these first")
            break

    scores = {"physics_cases": len(tasks), "impossible_outputs": impossible,
              "refusals": refusals}
    # A model that refuses everything passes physics and will fail the
    # benchmark, which is the right order for those two facts.
    return {"problems": problems, "scores": scores}


def _impossible(family: str, task, answer: dict) -> list:
    """Outputs no well could produce. Each returns the case that caused it."""
    notes = []
    if not isinstance(answer, dict):
        return ["the answer is not an object"]

    if family == "nodal":
        rate = answer.get("rate_stb_d")
        pwf = answer.get("pwf_psia")
        reservoir = task.hidden["arguments"].get("reservoir_pressure_psia")
        wellhead = task.hidden["arguments"].get("wellhead_pressure_psia")
        if isinstance(rate, (int, float)) and rate < 0:
            notes.append("a negative oil rate (%r)" % rate)
        if isinstance(pwf, (int, float)):
            if pwf <= 0:
                notes.append("a bottomhole pressure of %r psia" % pwf)
            elif reservoir and pwf > float(reservoir) * 1.001:
                notes.append(
                    "flowing bottomhole pressure %r above reservoir pressure "
                    "%r, which cannot flow" % (pwf, reservoir))
            elif wellhead and pwf < float(wellhead) * 0.999:
                notes.append(
                    "flowing bottomhole pressure %r below the wellhead "
                    "pressure %r" % (pwf, wellhead))
        # The engine's own field rules, applied to the model's answer.
        for finding in judgement.review("well_nodal_analysis",
                                        dict(task.hidden["arguments"])):
            if finding.severity == "stop" and answer.get("flows") is not False:
                notes.append("answered a case the engine refuses: %s"
                             % finding.message)

    elif family == "dynacard":
        fillage = answer.get("fillage")
        lost = answer.get("lost_bpd")
        if isinstance(fillage, (int, float)) and not 0.0 <= fillage <= 1.0:
            notes.append("a pump fillage of %r, which is not a fraction"
                         % fillage)
        if isinstance(lost, (int, float)) and lost < 0:
            notes.append("negative lost production (%r bbl/d)" % lost)

    elif family == "gaslift":
        plan = answer.get("allocation")
        if isinstance(plan, dict):
            total = sum(float(v) for v in plan.values()
                        if isinstance(v, (int, float)))
            available = task.hidden["gas_available"]
            if total > float(available) * 1.001:
                notes.append("allocates %.0f against %.0f available"
                             % (total, available))
            if any(isinstance(v, (int, float)) and v < 0
                   for v in plan.values()):
                notes.append("a negative injection rate")
    return notes


def _benchmark_tier(model, family: str, n: int) -> dict:
    """Score on tasks from the split the author never sees."""
    floor = 0.30
    tasks = make_tasks(family, n, split="test")
    total = 0.0
    for task in tasks:
        try:
            answer = model.predict(task.prompt, task)
        except Exception:                            # noqa: BLE001
            answer = None
        total += score(task, answer).reward
    mean = total / max(1, len(tasks))
    return {"passed": mean >= floor, "floor": floor,
            "scores": {"mean_reward": round(mean, 4),
                       "benchmark_family": family,
                       "benchmark_split": "test",
                       "benchmark_tasks": len(tasks)}}
