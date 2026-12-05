"""Every check on the twin, in one place, scored against planted truth.

One module rather than a check inside each of the others, for a reason
that is about people and not about code: the question an engineer asks at
07:30 is "can I believe this today", and an answer assembled from four
screens is an answer nobody assembles. So the detectors live together and
return one list of findings in the shape the morning list already uses --
kind, severity, where, headline, the rule that fired, and the evidence.

Severity follows the watchers' three levels. `act` means the twin is
telling you something is wrong with the twin or the asset; `watch` means
it will matter if it continues; `note` means it limits what the twin can
claim but nothing is broken. Only `act` and `watch` interrupt anybody,
because a rulebook whose notes interrupt is a rulebook that gets muted.

**The scorecard is the harness.** `scorecard` marks the findings against
`Twin.planted`, which the audit never reads. It reports both halves: what
was caught, and whether a clean twin was left alone. The second half is
the one that decides whether this ships, because the failure mode of a
monitoring product is not missing a fault, it is reporting so much that
nobody reads it -- and silence is only provable with a fixture that has
nothing in it.

One subtlety the scorecard handles explicitly. Some findings are true
consequences of a planted fault rather than separate discoveries: a well
allocated down two routes genuinely does break the flow accounting at that
well, so `shares-do-not-sum` firing alongside `double-counted-well` is
correct, not noise. Those pairs are declared in `CONSEQUENTIAL` and
excluded from the false-positive count -- declared, so that the exemption
is a short readable list rather than a quietly loosened threshold.
"""
from dataclasses import dataclass, field

from resx.twin.badge import confirm, unbadged
from resx.twin.health import CALIBRATION_TARGET_DAYS, health
from resx.twin.ladder import asset_rung, blockers, ladder, rung_name

# kind -> (severity, the rule that fires, why it matters)
DETECTORS = {
    "stale-calibration": (
        "act", "a twin is calibrated against the field every day",
        "a model compared with a field it has not seen is a model whose "
        "agreement means nothing"),
    "out-of-band": (
        "act", "modelled rates and pressures sit inside the agreed band",
        "past the band the twin is not mirroring the asset, and every rung "
        "above the mirror is standing on it"),
    "unbadged-number": (
        "act", "no number is shown without saying where it came from",
        "a value with no provenance is indistinguishable from a solved one "
        "on screen, and gets acted on as though it were"),
    "overclaimed-rung": (
        "act", "no rung is claimed without every rung below it",
        "a ranked action on a node that has never been reconciled is the "
        "exact shape of a twin built top down"),
    "surrogate-drift": (
        "act", "an estimate becomes solved only when the engine agrees",
        "a surrogate that is right thirty-nine times in forty is worse "
        "than none, because it is believed"),
    "orphan-well": (
        "act", "every well reaches sales exactly once",
        "its barrels are measured and allocated to nothing, and the station "
        "balances better than it should"),
    "double-counted-well": (
        "act", "every well reaches sales exactly once",
        "the station over-reports by about one well, and the gap gets "
        "hunted as a leak"),
    "undeclared-cycle": (
        "act", "a cycle in the asset graph is declared recycle",
        "recycled lift gas read as new production every pass"),
    "shares-do-not-sum": (
        "act", "flow out of a node sums to one",
        "the missing or duplicated fraction goes somewhere, and the "
        "somewhere is a number in a report"),
    "dangling-edge": (
        "act", "every edge end is a node",
        "the flowline list and the well list disagree about what exists"),
    "no-sales-point": (
        "act", "a twin of a producing asset ends at a sale",
        "nothing can be reconciled against a buyer's meter"),
    "no-model": (
        "note", "a node above rung 1 names the module that solves it",
        "the node can be mirrored but not explained, which caps its rung"),
    "acceptance-gamed": (
        "watch", "a rising acceptance share is read with its denominator",
        "a share that rises while the count falls is a twin recommending "
        "only what was already decided"),
    "unverified-advice": (
        "watch", "advice is engine-verified before it is offered",
        "accepted recommendations that nothing checked are a liability "
        "accruing quietly"),
}


@dataclass
class Finding:
    """One thing wrong, in the shape the morning list already speaks."""

    kind: str
    severity: str
    where: str
    headline: str
    rule: str = ""
    evidence: list = field(default_factory=list)

    def line(self) -> str:
        return "%-8s %-20s %-10s %s" % (self.severity, self.kind, self.where,
                                        self.headline)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "severity": self.severity,
                "where": self.where, "headline": self.headline,
                "rule": self.rule, "evidence": list(self.evidence),
                "why_it_matters": DETECTORS.get(self.kind, ("", "", ""))[2]}


# A finding that is a true consequence of another, not a separate
# discovery. Short and explicit on purpose: the moment this becomes a
# pattern-matched exemption, the false-positive count stops meaning
# anything.
CONSEQUENTIAL = {
    "shares-do-not-sum": ("double-counted-well", "undeclared-cycle"),
}


def _severity(kind: str) -> str:
    return DETECTORS.get(kind, ("act",))[0]


def audit(twin) -> list:
    """Run every detector. Knows nothing about what was planted."""
    findings = []

    # 1. Structure. First, because an orphan well makes every number
    # downstream of it wrong in a way no amount of calibration fixes.
    for problem in twin.graph.validate():
        findings.append(Finding(
            problem.kind, problem.severity or _severity(problem.kind),
            problem.where, problem.headline, problem.rule,
            list(problem.evidence)))

    # 2. Provenance.
    stray = unbadged(twin.readings)
    for item in stray:
        where = ""
        if isinstance(item, (tuple, list)) and item:
            where = str(item[0])
        elif isinstance(item, dict):
            where = str(item.get("node", ""))
        findings.append(Finding(
            "unbadged-number", "act", where or twin.name,
            "a value reached the twin with no badge: %r. It would render "
            "beside solved numbers and be read as one." % (item,),
            DETECTORS["unbadged-number"][1]))

    # 3. The rungs, and anything claimed above the one reached.
    levels = ladder(twin.graph, twin.evidence)
    for lvl in levels:
        if lvl.overclaimed:
            findings.append(Finding(
                "overclaimed-rung", "act", lvl.node,
                "%s has evidence for rung %s (%s) while sitting at rung %d, "
                "because it is missing %s"
                % (lvl.node, ", ".join(str(r) for r in lvl.overclaimed),
                   ", ".join(rung_name(r) for r in lvl.overclaimed),
                   lvl.rung, ", ".join(lvl.missing)),
                DETECTORS["overclaimed-rung"][1],
                ["at rung %d (%s)" % (lvl.rung, lvl.name),
                 "missing: %s" % ", ".join(lvl.missing)]))

    # 4. The surrogates, one promotion at a time. `confirm` is the
    # authority rather than a reimplementation of its tolerance here --
    # two copies of a threshold is how the screen and the engine come to
    # disagree about what was confirmed.
    for estimate, solved in getattr(twin, "confirmations", ()):
        try:
            confirm(estimate, solved)
        except ValueError as exc:
            findings.append(Finding(
                "surrogate-drift", "act", estimate.node, str(exc),
                DETECTORS["surrogate-drift"][1],
                ["estimate %.3f %s via %s" % (estimate.value, estimate.unit,
                                              estimate.source),
                 "solved %.3f %s" % (solved.value, solved.unit)]))

    # 5. The four metrics.
    state = health(twin.comparisons, twin.calibrated_day, twin.today,
                   readings=twin.readings, decisions=twin.decisions,
                   band=twin.band, asset_rung=asset_rung(levels))

    if state.days_since_calibration > CALIBRATION_TARGET_DAYS:
        findings.append(Finding(
            "stale-calibration", "act", twin.name,
            "last calibrated %d days ago against a target of %d. Until it "
            "is, this twin is not trustworthy and the rungs above Mirror "
            "are standing on a model nobody has checked."
            % (state.days_since_calibration, CALIBRATION_TARGET_DAYS),
            DETECTORS["stale-calibration"][1],
            ["calibrated on day %d, today is day %d"
             % (twin.calibrated_day, twin.today)]))

    for comparison in state.out_of_band:
        findings.append(Finding(
            "out-of-band", "act", comparison.node,
            "%s reads %+.1f%% against the field (%.2f vs %.2f %s), outside "
            "the agreed %s"
            % (comparison.quantity, 100.0 * comparison.fraction(),
               comparison.modelled, comparison.measured, comparison.unit,
               "%.0f%% rate band" % (100.0 * twin.band.rate_fraction)
               if comparison.kind == "rate"
               else "%.1f bar pressure band" % twin.band.pressure_bar),
            DETECTORS["out-of-band"][1],
            ["allowed %.3f %s, actual %.3f %s"
             % (twin.band.allows(comparison), comparison.unit,
                abs(comparison.error), comparison.unit)]))

    if state.acceptance_gamed:
        last, prior = state.acceptance[-1], state.acceptance[-2]
        findings.append(Finding(
            "acceptance-gamed", "watch", twin.name,
            "acceptance rose from %.0f%% to %.0f%% while recommendations "
            "made fell from %d to %d. That is the shape of a twin "
            "proposing only what was already decided; read the share with "
            "its denominator."
            % (100.0 * prior["share"], 100.0 * last["share"],
               prior["made"], last["made"]),
            DETECTORS["acceptance-gamed"][1]))

    if state.unverified_accepted:
        findings.append(Finding(
            "unverified-advice", "watch", twin.name,
            "%d accepted recommendation%s were never confirmed by the "
            "engine. They may well have been right; nothing here knows."
            % (state.unverified_accepted,
               "" if state.unverified_accepted == 1 else "s"),
            DETECTORS["unverified-advice"][1]))

    order = {"act": 0, "watch": 1, "note": 2}
    findings.sort(key=lambda f: (order.get(f.severity, 3), f.kind, f.where))
    return findings


def scorecard(twin, findings=None) -> dict:
    """Mark the audit against the answer sheet it could not see."""
    findings = audit(twin) if findings is None else findings
    planted = twin.planted_kinds()
    raised = {f.kind for f in findings}
    loud = {f.kind for f in findings if f.severity in ("act", "watch")}

    consequential = set()
    for kind, causes in CONSEQUENTIAL.items():
        if kind in loud and planted & set(causes):
            consequential.add(kind)

    extra = sorted(loud - planted - consequential)
    return {
        "planted": sorted(planted),
        "caught": sorted(planted & raised),
        "missed": sorted(planted - raised),
        "consequential": sorted(consequential),
        "false_positives": extra,
        "findings": len(findings),
        "loud": len([f for f in findings if f.severity in ("act", "watch")]),
        "quiet": not loud,
        "line": ("caught %d of %d planted | %d false positive%s | %s"
                 % (len(planted & raised), len(planted), len(extra),
                    "" if len(extra) == 1 else "s",
                    "silent on everything else" if not extra
                    else "flagged " + ", ".join(extra))),
    }


def report(twin) -> dict:
    """Everything a morning screen needs, assembled once."""
    levels = ladder(twin.graph, twin.evidence)
    findings = audit(twin)
    state = health(twin.comparisons, twin.calibrated_day, twin.today,
                   readings=twin.readings, decisions=twin.decisions,
                   band=twin.band, asset_rung=asset_rung(levels))
    return {
        "asset": twin.name,
        "graph": twin.graph.summary(),
        "health": state.as_dict(),
        "rung": asset_rung(levels),
        "rung_name": rung_name(asset_rung(levels)),
        "levels": [{"node": l.node, "kind": twin.graph.nodes[l.node].kind
                    if l.node in twin.graph.nodes else "",
                    "rung": l.rung, "at": l.name, "needs": l.missing,
                    "overclaimed": l.overclaimed} for l in levels],
        "blockers": blockers(levels),
        "findings": [f.as_dict() for f in findings],
        "scorecard": scorecard(twin, findings),
    }
