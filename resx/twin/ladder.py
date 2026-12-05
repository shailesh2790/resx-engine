"""Which rung the twin has actually reached, node by node.

Five rungs, each running on the trust and the data the one below created:

  1 Mirror     Show the asset's true state each day, reconciled.
  2 Explain    Say why barrels were lost or meters disagree.
  3 Predict    Forecast wells, station and reservoir with honest bands.
  4 Prescribe  Rank actions by value and verify them with physics.
  5 Act        Change setpoints within engineer-set limits, with rollback.

Two rules make this a measurement rather than a slogan.

**The rung is derived from evidence, never asserted.** There is no
`node.level = 4`. A node is at Prescribe because a ranked, physics-verified
action exists for it today, and when that stops being true the node drops
back on its own. Every twin that disappoints was at level 4 on a slide.

**No rung without every rung below it.** The level returned is the highest
*contiguous* one, so a node with a forecast but no reconciled reading is
at rung 0, not rung 3. This is the whole failure mode of the industry's
twins in one line: optimisers and dashboards built on a model nobody
checks against the field. A recommendation derived from an uncalibrated
mirror is not a level-4 capability, it is a level-4 liability, and
reporting it as the former is how an engineer gets handed a setpoint
change that is confidently wrong.

The contiguity rule is also why `missing` matters more than `rung`. The
useful output of this module is not "you are at 2", it is "you are at 2
and the one thing in the way of 3 is that this well has no forecast band".
"""
from dataclasses import dataclass, field

# rung -> (name, what it can do, the evidence keys it requires)
RUNGS = {
    1: ("Mirror", "show the asset's true state each day, reconciled",
        ("reconciled_today",)),
    2: ("Explain", "say why barrels were lost or meters disagree",
        ("cause_rules",)),
    3: ("Predict", "forecast with honest bands",
        ("forecast", "forecast_band")),
    4: ("Prescribe", "rank actions by value and verify them with physics",
        ("ranked_actions", "physics_verified")),
    5: ("Act", "change setpoints within engineer-set limits, with rollback",
        ("limits_set", "rollback_tested", "operator_signed_off")),
}

# What each evidence key means, so a report can say what is missing in
# words rather than in field names.
EVIDENCE = {
    "reconciled_today": "a reconciled reading from today",
    "cause_rules": "at least one cause rule that covers this node's kind",
    "forecast": "a forecast for this node",
    "forecast_band": "a band on that forecast, not a single line",
    "ranked_actions": "at least one action ranked by value",
    "physics_verified": "the engine having confirmed that action, not a "
                        "surrogate alone",
    "limits_set": "limits an engineer set, in engineering units",
    "rollback_tested": "a rollback that has been exercised, not designed",
    "operator_signed_off": "the asset owner's written sign-off for "
                           "unattended change",
}


def rung_name(rung: int) -> str:
    return RUNGS[rung][0] if rung in RUNGS else "Dark"


@dataclass
class Level:
    """A node's rung, and the first thing standing in the way of the next."""

    node: str
    rung: int
    name: str
    met: list = field(default_factory=list)       # rungs fully satisfied
    missing: list = field(default_factory=list)   # keys for the next rung
    overclaimed: list = field(default_factory=list)

    @property
    def next_rung(self) -> int:
        return self.rung + 1 if self.rung < 5 else 5

    def line(self) -> str:
        if self.rung == 0:
            return "%-10s dark -- %s" % (self.node, self.why_not())
        return "%-10s %d %-9s %s" % (
            self.node, self.rung, self.name,
            "top of the ladder" if self.rung == 5 else
            "next: %s needs %s" % (rung_name(self.next_rung),
                                   ", ".join(self.missing)))

    def why_not(self) -> str:
        return ("needs %s" % ", ".join(self.missing)) if self.missing else \
               "no evidence of any kind"


def level(node_id: str, evidence) -> Level:
    """The highest contiguous rung the evidence supports.

    `evidence` is a set, dict or any container of the keys above. A dict
    is read by truthiness of its values, so `{"forecast": False}` counts
    as absent -- which is what a loader that fills every key with a
    default will produce, and it must not read as present.
    """
    if isinstance(evidence, dict):
        have = {key for key, value in evidence.items() if value}
    else:
        have = set(evidence or ())

    unknown = sorted(have - set(EVIDENCE))
    if unknown:
        raise ValueError(
            "unknown evidence %s on %s. A key this module does not know is "
            "a key it cannot check, and a typo'd one would silently fail to "
            "hold up a rung." % (", ".join(unknown), node_id))

    met, missing, reached = [], [], 0
    for rung in sorted(RUNGS):
        needed = set(RUNGS[rung][2])
        absent = sorted(needed - have)
        if absent:
            if not missing:
                missing = [EVIDENCE[key] for key in absent]
            break
        met.append(rung)
        reached = rung

    # Evidence for rungs above the one reached. Worth naming: it is the
    # signature of a twin built top down, where someone wired up an
    # optimiser before anything reconciled.
    overclaimed = []
    for rung in sorted(RUNGS):
        if rung <= reached:
            continue
        if set(RUNGS[rung][2]) & have:
            overclaimed.append(rung)

    return Level(node_id, reached, rung_name(reached), met, missing,
                 overclaimed)


def ladder(graph, evidence_by_node: dict) -> list:
    """A level for every node in the graph, in flow order."""
    ordered = graph.order()
    tail = sorted(set(graph.nodes) - set(ordered))
    return [level(nid, evidence_by_node.get(nid, ()))
            for nid in ordered + tail]


def asset_rung(levels) -> int:
    """One rung for the whole asset: the lowest any node is at.

    The minimum rather than the mean or the mode, and this is a deliberate
    choice that makes the headline number look worse. An asset twin whose
    station reconciles beautifully and whose six newest wells are dark is
    not a level-1 twin with a rounding error; the barrels hide in exactly
    the nodes nobody has wired up. Averaging the rung is how a twin reports
    progress while the gap it is meant to find grows.
    """
    if not levels:
        return 0
    return min(lvl.rung for lvl in levels)


def blockers(levels, limit: int = 6) -> list:
    """What to fix next, worst nodes first.

    Ordered by rung, then by how much is missing, so the list reads as a
    work queue rather than a status report. A twin that tells an engineer
    its score and not its next action has reproduced the dashboard it was
    supposed to replace.
    """
    ranked = sorted(levels, key=lambda l: (l.rung, -len(l.missing), l.node))
    out = []
    for lvl in ranked:
        if lvl.rung >= 5 or not lvl.missing:
            continue
        out.append({
            "node": lvl.node,
            "rung": lvl.rung,
            "at": lvl.name,
            "next": rung_name(lvl.next_rung),
            "needs": lvl.missing,
            "overclaimed": lvl.overclaimed,
        })
        if len(out) >= limit:
            break
    return out
