"""Why the day did not close, ranked, with the rule that said so.

The balance says *that* two views disagree. This says *why*, and it is
the part that earns or loses an engineer's trust in the first fortnight.

Each rule reads the pattern across views rather than one number, because
that is what distinguishes the causes. A drifting station meter pushes
scada away from tests and stock while those two still agree with each
other. A pump down holds tests steady while stock stops moving. A well
off drops tests while scada holds. One number cannot tell those apart;
the shape across four views can.

**A rule names its own evidence and its own confidence.** An engineer
who disagrees needs to see which comparison fired, not a verdict. And a
cause offered at 40% confidence is a different instruction from one at
90% -- the first means look, the second means act -- so the number is on
the finding rather than hidden behind a sort order.

What this cannot do: tell a real meter drift from a real change in the
well stock it is measuring, on one day. Several days of the same signed
gap is the evidence, and rules that need history say so and take it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from resx.reconcile.balance import Gap

SEVERITY = ("act", "watch", "note")


@dataclass
class Cause:
    """One explanation for a gap, and what it rests on."""

    day: int
    kind: str                       # matches station.FAULTS where it can
    severity: str
    headline: str
    evidence: list = field(default_factory=list)
    confidence: float = 0.5
    where: str = ""
    rule: str = ""
    cost_m3: float = 0.0            # barrels (m3) at stake, where knowable

    def line(self) -> str:
        return "day %-3d %-15s %-8s %s" % (self.day, self.kind,
                                           "%.0f%%" % (100 * self.confidence),
                                           self.headline)


def _gap(balance, stream, left, right):
    """The gap between two views, oriented as `left - right`.

    Gaps are stored once per pair, in the fixed view order, so asking
    for them the other way round has to flip the sign rather than miss.
    An earlier version returned None in that case, which silently
    disabled every rule that asked for `scada - tests` -- including the
    meter-drift rule, the one this module exists for.
    """
    for g in balance.gaps:
        if g.stream != stream or {g.left, g.right} != {left, right}:
            continue
        if g.left == left:
            return g
        return Gap(stream=g.stream, left=g.right, right=g.left,
                   left_value=g.right_value, right_value=g.left_value,
                   uncertainty=g.uncertainty)
    return None


def diagnose_day(balance, history=None, day_record=None) -> list:
    """Causes for one day, most confident first.

    `history` is the balances of preceding days, which several rules
    need: a meter drifting is a run of same-signed gaps, and one day of
    it is indistinguishable from a bad dip.
    """
    history = list(history or [])
    found = []

    # --- a required input left blank ---------------------------------
    for name in balance.missing:
        found.append(Cause(
            day=balance.day, kind="missing-input", severity="act",
            headline="%s is zero, which its history says it should not be"
                     % name,
            evidence=["%s = 0 on this day" % name],
            confidence=0.9, where=name,
            rule="a required daily value is blank or zero"))

    # --- station meter drifting ---------------------------------------
    oil_scada_tests = _gap(balance, "oil", "scada", "tests")
    if oil_scada_tests is not None and oil_scada_tests.significant:
        # Does the gap have the same sign day after day? Noise does not.
        run = 1
        for past in reversed(history):
            prior = _gap(past, "oil", "scada", "tests")
            if (prior is not None and prior.significant
                    and (prior.absolute > 0) == (oil_scada_tests.absolute > 0)):
                run += 1
            else:
                break

        # A meter fault also leaves stock agreeing with tests, because the
        # tank does not care what the meter thinks.
        stock_tests = _gap(balance, "oil", "stock", "tests")
        stock_agrees = stock_tests is not None and not stock_tests.significant

        if run >= 3:
            confidence = min(0.92, 0.45 + 0.08 * run + (0.15 if stock_agrees else 0.0))
            found.append(Cause(
                day=balance.day, kind="meter-drift", severity="act",
                headline="station oil meter reads %.0f%% %s for %d days running"
                         % (abs(100 * oil_scada_tests.fraction),
                            "high" if oil_scada_tests.absolute > 0 else "low",
                            run),
                evidence=[oil_scada_tests.line(),
                          "same sign for %d consecutive days" % run]
                         + (["tank stock still agrees with the well tests"]
                            if stock_agrees else []),
                confidence=confidence, where="scada_oil",
                rule="a meter disagrees with the station balance beyond its "
                     "uncertainty for several days",
                cost_m3=abs(oil_scada_tests.absolute)))
        else:
            found.append(Cause(
                day=balance.day, kind="balance-gap", severity="watch",
                headline="oil meter and well tests disagree by %.1f m3"
                         % abs(oil_scada_tests.absolute),
                evidence=[oil_scada_tests.line(),
                          "only %d day(s) so far; a drift needs a run" % run],
                confidence=0.35, where="scada_oil",
                rule="single-day gap beyond uncertainty"))

    # --- the pump is down, so stock builds -----------------------------
    if day_record is not None:
        if day_record.despatch_m3 == 0.0 and day_record.tests_oil_m3() > 0.0:
            built = day_record.tank_closing_m3 - day_record.tank_opening_m3
            found.append(Cause(
                day=balance.day, kind="pump-down", severity="act",
                headline="nothing despatched while the wells made %.1f m3"
                         % day_record.tests_oil_m3(),
                evidence=["despatch = 0", "stock rose %.1f m3" % built,
                          day_record.remarks or "no remark recorded"],
                confidence=0.88, where="despatch_pump",
                rule="despatch is zero while production continues",
                cost_m3=0.0))

    # --- a well stopped -------------------------------------------------
    if history and day_record is not None:
        previous = history[-1]
        before = set(previous.views.get("_wells", []) or [])
        now = set(w.name for w in day_record.tests)
        gone = before - now
        for well in sorted(gone):
            found.append(Cause(
                day=balance.day, kind="well-stopped", severity="act",
                headline="%s is absent from today's sheet" % well,
                evidence=["tested yesterday, missing today"],
                confidence=0.8, where=well,
                rule="a well present yesterday is absent today"))

    order = {"act": 0, "watch": 1, "note": 2}
    found.sort(key=lambda c: (order[c.severity], -c.confidence))
    return found


def watering_out(station, window: int = 7, drop: float = 0.08) -> list:
    """Wells whose oil is falling while their liquid holds steady.

    The failure this catches is not a dramatic one, which is why it goes
    unnoticed: the well keeps making the same volume, the station keeps
    handling the same volume, and only the oil inside it shrinks. By the
    time somebody looks at a monthly total it has been true for weeks.

    Compares the first and last `window` days of each well's own tests,
    so a field-wide decline does not trip it -- the comparison is the
    well against itself.
    """
    by_well = {}
    for day in station.days:
        for test in day.tests:
            by_well.setdefault(test.name, []).append((day.day, test))

    found = []
    for name, series in sorted(by_well.items()):
        if len(series) < 2 * window:
            continue
        early = [t for _, t in series[:window]]
        late = [t for _, t in series[-window:]]

        def mean(rows, pick):
            return sum(pick(r) for r in rows) / max(1, len(rows))

        oil_then = mean(early, lambda t: t.oil_m3_d)
        oil_now = mean(late, lambda t: t.oil_m3_d)
        liquid_then = mean(early, lambda t: t.liquid_m3_d)
        liquid_now = mean(late, lambda t: t.liquid_m3_d)
        if oil_then <= 0 or liquid_then <= 0:
            continue

        oil_fall = (oil_then - oil_now) / oil_then
        liquid_fall = (liquid_then - liquid_now) / liquid_then
        # Oil down materially, liquid broadly unchanged. If both fell the
        # well is simply declining, which is not this.
        if oil_fall < drop or liquid_fall > oil_fall * 0.5:
            continue

        cut_then = 1.0 - oil_then / liquid_then
        cut_now = 1.0 - oil_now / liquid_now
        found.append(Cause(
            day=series[-1][0], kind="watering-out", severity="act",
            headline="%s: oil down %.0f%% while liquid held, water cut "
                     "%.0f%% to %.0f%%"
                     % (name, 100 * oil_fall, 100 * cut_then, 100 * cut_now),
            evidence=["oil %.1f to %.1f m3/d" % (oil_then, oil_now),
                      "liquid %.1f to %.1f m3/d" % (liquid_then, liquid_now),
                      "compared against this well's own first %d days" % window],
            confidence=min(0.9, 0.5 + 2.0 * oil_fall), where=name,
            rule="oil falling while liquid holds steady on the same well",
            cost_m3=max(0.0, oil_then - oil_now)))
    return found


def diagnose_month(station, balances=None) -> list:
    """Every cause across the month, with the history each rule needs."""
    from resx.reconcile.balance import balance_month

    balances = balances or balance_month(station)
    # The well list travels with the balance so the stopped-well rule can
    # see yesterday without being handed the whole station.
    for balance, day in zip(balances, station.days):
        balance.views["_wells"] = [w.name for w in day.tests]

    out = []
    for i, (balance, day) in enumerate(zip(balances, station.days)):
        out.extend(diagnose_day(balance, history=balances[:i], day_record=day))
    # A trend is not a day, so it is diagnosed over the month rather than
    # inside the daily loop.
    out.extend(watering_out(station))
    return out


def summarise(causes: list) -> dict:
    """What recurred, which is what a monthly note is actually about."""
    by_kind = {}
    for cause in causes:
        entry = by_kind.setdefault(cause.kind, {
            "days": [], "first_day": cause.day, "last_day": cause.day,
            "where": cause.where, "rule": cause.rule, "cost_m3": 0.0})
        entry["days"].append(cause.day)
        entry["first_day"] = min(entry["first_day"], cause.day)
        entry["last_day"] = max(entry["last_day"], cause.day)
        entry["cost_m3"] += cause.cost_m3
    for entry in by_kind.values():
        entry["count"] = len(entry["days"])
        entry["cost_m3"] = round(entry["cost_m3"], 1)
    return by_kind
