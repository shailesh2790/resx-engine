"""Watchers: what the field would tell you at seven in the morning.

PRD v5's first autonomy level is not an agent that answers questions. It
is an agent that has already looked. Three hundred wells, scanned
overnight, and a ranked list of the ten that need an engineer today --
each with the rule that fired, the threshold that can be edited, and the
engine run that produced the number.

Three rules hold for every watcher here, and the tests enforce them.

**A finding carries its evidence or it does not exist.** Every entry on
the morning list names the rule, the threshold it crossed, the measured
value and the source the threshold came from. A list an engineer cannot
argue with is a list they will stop reading by the second week.

**Thresholds belong to the engineer, not to us.** Each watcher is a
dataclass whose thresholds are fields. Change one, rerun, see a different
list. A number baked into a function is a number nobody can tune for
their own field, and every field is different.

**Silence is an answer.** A watcher that finds nothing returns nothing.
The failure mode of a monitoring system is not missing an event; it is
crying wolf until the list is ignored, and then missing the event.

What this is not: an alarm system. Nothing here pages anyone, and
nothing acts. It produces a list for a person to read, which is level
one of the autonomy ladder and the only level that ships today.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Ordered by how soon a person should look, not by how alarming it sounds.
SEVERITY = ("act", "watch", "note")


@dataclass(frozen=True)
class Finding:
    """One thing worth an engineer's attention, and why."""

    well: str
    rule: str                    # the named rule that fired
    severity: str                # act | watch | note
    headline: str                # one line, read at 7 am
    detail: str                  # the sentence under it
    measured: dict = field(default_factory=dict)   # what the engine computed
    threshold: dict = field(default_factory=dict)  # what it was compared to
    source: str = ""             # where the threshold comes from
    barrels_at_stake: float = 0.0
    evidence: dict = field(default_factory=dict)   # inputs, so it can be rerun

    def __post_init__(self):
        if self.severity not in SEVERITY:
            raise ValueError("severity must be one of %s, got %r"
                             % (", ".join(SEVERITY), self.severity))

    def line(self) -> str:
        return "%-10s %-22s %s" % (self.well, self.rule, self.headline)


@dataclass
class Well:
    """What a watcher is allowed to see about one well.

    Deliberately small. A watcher that needs the whole historian is a
    watcher nobody can run on a CSV export, and the first pilot will be a
    CSV export -- national oil companies do not hand over historian
    access in week one.
    """

    name: str
    days: list = field(default_factory=list)       # production history, days
    rates: list = field(default_factory=list)      # oil rate, stb/d
    water_cut: float = None
    card: object = None                            # a rodpump Card
    pump: object = None                            # a rodpump PumpSpec
    lift_gas_scf_d: float = None
    min_stable_gas_scf_d: float = None
    last_intervention: str = ""                    # free text, for context
    meta: dict = field(default_factory=dict)


def morning_list(wells, watchers=None, limit: int = 0) -> list:
    """Run every watcher over every well and rank what came back.

    Ranked by severity first and barrels at stake second, because an
    engineer reads top down and stops when the coffee runs out. Within a
    severity the ordering is by what it costs to ignore, which is the
    only tie-break that survives contact with an asset manager.
    """
    watchers = list(watchers) if watchers is not None else default_watchers()
    found = []
    for well in wells:
        for watcher in watchers:
            try:
                result = watcher.look(well)
            except Exception as exc:                # noqa: BLE001
                # One bad well must not take the list down. A watcher that
                # raises is a bug worth seeing, so it becomes a note rather
                # than a silent gap in the morning list.
                found.append(Finding(
                    well=well.name, rule=getattr(watcher, "name", "watcher"),
                    severity="note",
                    headline="this check could not run",
                    detail="%s: %s" % (type(exc).__name__, exc),
                    source="watcher error"))
                continue
            if result is None:
                continue
            found.extend(result if isinstance(result, list) else [result])

    found.sort(key=lambda f: (SEVERITY.index(f.severity),
                              -float(f.barrels_at_stake or 0.0), f.well))
    return found[:limit] if limit else found


def default_watchers() -> list:
    """The set that ships. Importing them here keeps the registry honest."""
    from resx.watch.rules import (DynacardChange, GasLiftHeading,
                                  ProductionDrop, WaterCutJump)
    return [ProductionDrop(), DynacardChange(), GasLiftHeading(),
            WaterCutJump()]


def describe(findings: list) -> str:
    """The morning list as a person would read it."""
    if not findings:
        return "Nothing needs attention. Every watcher ran and found nothing."
    out = []
    for level in SEVERITY:
        rows = [f for f in findings if f.severity == level]
        if not rows:
            continue
        out.append("%s (%d)" % (level.upper(), len(rows)))
        out.extend("  " + row.line() for row in rows)
    return "\n".join(out)
