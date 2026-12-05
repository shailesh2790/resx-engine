"""A twin with its faults written down first.

The same discipline the reconciliation and frontier fixtures use, for the
same reason: a diagnosis you cannot mark is a diagnosis you have to take
on faith, and taking a diagnostic engine on faith is the thing this
product exists to stop other people doing.

So the generator plants faults and records them in `Twin.planted`. The
audit then runs with no knowledge of that record, and `audit.scorecard`
marks its answers against it. Two halves are scored and the second is the
one that matters: whether the planted faults were found, and whether a
clean twin is left in silence. A twin that flags something every morning
is a twin whose findings get filtered into a folder by week three, and a
rulebook with no measured false-positive rate is a rulebook nobody should
install on their asset.

The asset is a small onshore gathering station, which is the shape ResX
starts with: a reservoir, a dozen wells on flowlines into one header, a
station, a custody meter, a sale, and lift gas going back round -- that
last one declared, because it is real and because an undeclared version of
it is one of the faults planted here.
"""
from dataclasses import dataclass, field

from resx.twin.badge import Reading
from resx.twin.graph import AssetGraph, Node
from resx.twin.health import Band, Comparison, Decision

TWIN_FAULTS = (
    "stale-calibration",     # nobody calibrated it; the quiet killer
    "out-of-band",           # the model has drifted off the field
    "unbadged-number",       # a value on the screen with no provenance
    "overclaimed-rung",      # an optimiser above an uncalibrated mirror
    "orphan-well",           # a well with no route to sales
    "double-counted-well",   # a well allocated down two routes
    "undeclared-cycle",      # lift gas counted as new production
    "surrogate-drift",       # an estimate the engine would not confirm
    "unverified-advice",     # accepted advice nothing ever checked
    "acceptance-gamed",      # a rising share on a shrinking count
)

# A fingerprint stand-in for the fixture. Real solved readings carry the
# engine's own fingerprint; a fixture must not, because a fixture that
# looks like engine output is a fixture that ends up quoted in a report.
FIXTURE_SOLVER = "fixture-solver (synthetic; not an engine fingerprint)"


@dataclass
class Planted:
    kind: str
    where: str = ""
    size: float = 0.0
    note: str = ""


@dataclass
class Twin:
    """Everything the audit is allowed to look at, plus the answer sheet."""

    name: str
    graph: AssetGraph
    readings: list = field(default_factory=list)
    comparisons: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)      # node -> set of keys
    decisions: list = field(default_factory=list)
    confirmations: list = field(default_factory=list)  # (estimate, solved)
    calibrated_day: int = 0
    today: int = 0
    band: Band = field(default_factory=Band)
    planted: list = field(default_factory=list)       # the answer sheet

    def planted_kinds(self) -> set:
        return {p.kind for p in self.planted}


def _rng(seed: int):
    """The same small deterministic generator the station fixture uses.

    Written out rather than imported from `random`, so that a fixture is a
    fixture across Python versions: a test that plants a fault at a
    particular well and asserts the diagnosis names that well must not
    depend on the standard library's Mersenne Twister staying put.
    """
    state = {"x": (seed * 2862933555777941757 + 3037000493) % (2 ** 64)}

    def nxt() -> float:
        state["x"] = (state["x"] * 6364136223846793005 + 1442695040888963407) \
            % (2 ** 64)
        return (state["x"] >> 11) / float(2 ** 53)

    return nxt


def synthetic_twin(seed: int = 1, wells: int = 12, faults=TWIN_FAULTS,
                   today: int = 30) -> Twin:
    """Build the station twin, plant the named faults, record them.

    `faults` defaults to all of them. Pass `()` for a clean twin, which is
    the fixture the silence half of the scorecard needs.
    """
    unknown = sorted(set(faults or ()) - set(TWIN_FAULTS))
    if unknown:
        raise ValueError("unknown fault%s %s; this generator plants %s"
                         % ("" if len(unknown) == 1 else "s",
                            ", ".join(unknown), ", ".join(TWIN_FAULTS)))
    if wells < 4:
        raise ValueError(
            "a station of %d wells cannot carry an orphan and a "
            "double-counted well without them being the same well; use at "
            "least 4" % wells)

    faults = set(faults or ())
    rnd = _rng(seed)
    graph = AssetGraph("Synthetic GGS")
    planted = []

    graph.add(Node("RES-1", "reservoir", "Main sand",
                   serves="resx.reservoir"))
    graph.add(Node("HDR-1", "header", "Group header", serves="resx.sim"))
    graph.add(Node("GGS-1", "station", "Gathering station", serves="resx.sim"))
    graph.add(Node("MTR-1", "meter", "Custody meter"))
    graph.add(Node("SALE", "sales", "Pipeline offtake"))

    names = ["W-%02d" % (i + 1) for i in range(wells)]
    # Which well carries which structural fault. Scaled with the well
    # count rather than hard-coded, because an index that works at twelve
    # wells raises on a five-well fixture, and the small fixture is the one
    # a contributor reaches for first.
    orphan = names[wells // 4]
    doubled = names[wells // 2]
    drifted = names[(3 * wells) // 4]
    overclaimed = names[-1]

    for i, name in enumerate(names):
        graph.add(Node(name, "well", name, serves="resx.physics.nodal",
                       x=250.0 * (i % 4), y=300.0 * (i // 4),
                       depth_m=1200.0 + 400.0 * rnd()))
        graph.connect("RES-1", name, share=1.0 / wells)
        line = "FL-%02d" % (i + 1)
        graph.add(Node(line, "flowline", "%s flowline" % name,
                       serves="resx.sim.network"))
        if name == orphan and "orphan-well" in faults:
            # The flowline exists; the well never joins it. This is what a
            # well list with one more row than the flowline list produces.
            planted.append(Planted(
                "orphan-well", name,
                note="the well-to-flowline row is missing, so its oil is "
                     "measured and allocated to nothing"))
        else:
            graph.connect(name, line)
        # All of a flowline's flow goes to the header: the share splits a
        # node's own flow, it does not allocate a fraction of the field.
        graph.connect(line, "HDR-1")

        if name == doubled and "double-counted-well" in faults:
            # A second route, also carrying all of it. Two spreadsheets
            # merged, one of them listing the old tie-in.
            spare = "FL-%02d-OLD" % (i + 1)
            graph.add(Node(spare, "flowline", "%s old tie-in" % name,
                           serves="resx.sim.network"))
            graph.connect(name, spare)
            graph.connect(spare, "HDR-1")
            planted.append(Planted(
                "double-counted-well", name,
                note="an old tie-in left in the flowline list, so the well "
                     "is allocated down two routes"))

    graph.connect("HDR-1", "GGS-1")
    graph.connect("GGS-1", "MTR-1")
    graph.connect("MTR-1", "SALE")
    # Lift gas, going back round. Real, and declared -- unless planted
    # otherwise, in which case it is counted as new production each pass.
    declared = "undeclared-cycle" not in faults
    graph.connect("GGS-1", names[0], share=1.0, recycle=declared,
                  note="lift gas to the first well")
    if not declared:
        planted.append(Planted(
            "undeclared-cycle", "GGS-1",
            note="the lift gas return is in the flowline list without being "
                 "marked recycle, so every pass reads as new gas"))

    # ---- readings, comparisons, evidence -----------------------------

    readings, comparisons, evidence, confirmations = [], [], {}, []
    for name in names:
        rate = 18.0 + 14.0 * rnd()
        whp = 11.0 + 6.0 * rnd()
        readings.append(Reading(name, "oil_rate", rate, "m3/d", "solved",
                                FIXTURE_SOLVER, day=today))
        readings.append(Reading(name, "wellhead_pressure", whp, "bar",
                                "measured", "%s/PT-01" % name, day=today))

        # The model sits a little off the field everywhere, as it does.
        off = 1.0 + 0.04 * (2.0 * rnd() - 1.0)
        if name == drifted and "out-of-band" in faults:
            off = 1.0 + 0.23          # well past a ten per cent band
            planted.append(Planted(
                "out-of-band", name, size=0.23,
                note="the model reads 23% above the field on rate, which is "
                     "a well test the twin has not been re-fitted to"))
        comparisons.append(Comparison(name, "oil_rate", "rate", rate * off,
                                      rate, "m3/d", day=today))
        comparisons.append(Comparison(name, "wellhead_pressure", "pressure",
                                      whp + 1.2 * (2.0 * rnd() - 1.0), whp,
                                      "bar", day=today))

        evidence[name] = {"reconciled_today", "cause_rules", "forecast",
                          "forecast_band"}

        if name == overclaimed and "overclaimed-rung" in faults:
            # The signature of a twin built top down: an optimiser wired
            # up on a node that has never been reconciled.
            evidence[name] = {"cause_rules", "ranked_actions",
                              "physics_verified"}
            planted.append(Planted(
                "overclaimed-rung", name,
                note="ranked, physics-verified actions on a well with no "
                     "reconciled reading -- a recommendation standing on a "
                     "mirror nobody checked"))

        if name == names[1] and "surrogate-drift" in faults:
            estimate = Reading(name, "oil_rate", rate * 1.4, "m3/d",
                               "estimated", "surrogate-nodal-v3", day=today)
            solved = Reading(name, "oil_rate", rate, "m3/d", "solved",
                             FIXTURE_SOLVER, day=today)
            confirmations.append((estimate, solved))
            planted.append(Planted(
                "surrogate-drift", name, size=0.4,
                note="the surrogate proposed a rate 40% above the engine's, "
                     "so the promotion to solved must be refused"))
        else:
            estimate = Reading(name, "oil_rate", rate * 1.01, "m3/d",
                               "estimated", "surrogate-nodal-v3", day=today)
            solved = Reading(name, "oil_rate", rate, "m3/d", "solved",
                             FIXTURE_SOLVER, day=today)
            confirmations.append((estimate, solved))

    for nid, keys in (("RES-1", {"reconciled_today", "cause_rules",
                                 "forecast", "forecast_band"}),
                      ("HDR-1", {"reconciled_today", "cause_rules"}),
                      ("GGS-1", {"reconciled_today", "cause_rules",
                                 "forecast", "forecast_band",
                                 "ranked_actions", "physics_verified"}),
                      ("MTR-1", {"reconciled_today", "cause_rules"}),
                      ("SALE", {"reconciled_today", "cause_rules"})):
        evidence[nid] = set(keys)
    for node in graph.nodes.values():
        evidence.setdefault(node.id, {"reconciled_today", "cause_rules"})

    if "unbadged-number" in faults:
        # Not a Reading -- that is the point. A loader appended a tuple and
        # a renderer was happy to draw it.
        readings.append(("GGS-1", "station_oil_rate", 212.4))
        planted.append(Planted(
            "unbadged-number", "GGS-1",
            note="a station rate appended as a bare tuple by a CSV loader, "
                 "with nothing saying where it came from"))

    calibrated_day = today
    if "stale-calibration" in faults:
        calibrated_day = today - 9
        planted.append(Planted(
            "stale-calibration", "Synthetic GGS", size=9.0,
            note="nine days since the last calibration against a target of "
                 "one, so the twin is being read against a field it has not "
                 "seen since"))

    decisions = _decisions(gamed="acceptance-gamed" in faults,
                           unverified="unverified-advice" in faults)
    if "acceptance-gamed" in faults:
        planted.append(Planted(
            "acceptance-gamed", "Synthetic GGS",
            note="the acceptance share rose while the number of "
                 "recommendations fell, which is what a twin proposing only "
                 "the already-decided looks like"))
    if "unverified-advice" in faults:
        planted.append(Planted(
            "unverified-advice", "Synthetic GGS", size=3.0,
            note="three accepted recommendations that the engine never "
                 "confirmed"))
    return Twin(name="Synthetic GGS", graph=graph, readings=readings,
                comparisons=comparisons, evidence=evidence,
                decisions=decisions, confirmations=confirmations,
                calibrated_day=calibrated_day, today=today,
                band=Band(agreed_with="asset manager, synthetic"),
                planted=planted)


def _decisions(gamed: bool = False, unverified: bool = False) -> list:
    """Three months of recommendations, with what became of them.

    Counts are constructed rather than sampled. A sampled acceptance share
    lands near the intended one and sometimes on the wrong side of it, and
    a fixture whose planted trend only usually points the right way is a
    fixture that fails one seed in nine and gets marked flaky.

    The clean history is deliberately clean in every respect: acceptance
    rising on a steady number of recommendations, every accepted one
    engine-verified. Both decision-side faults are planted rather than
    left in, because a detector whose own fixture always trips it has no
    measured false-positive rate.
    """
    months = [("2026-09", 14, 7), ("2026-10", 15, 9), ("2026-11", 15, 10)]
    if gamed:
        # The share rises to 83% and the count collapses to six. Each
        # number alone reads as a good month.
        months[-1] = ("2026-11", 6, 5)

    out = []
    for month, made, accepted in months:
        for i in range(made):
            took = i < accepted
            out.append(Decision(
                month=month, node="W-%02d" % (1 + (i % 12)),
                headline="raise gas lift by 1.5 km3/d",
                accepted=took,
                verified=not (unverified and took and i < 3),
                value_m3=3.2 if took else 0.0,
                value_inr=3.2 * 33000.0 if took else 0.0))
    return out
