"""Chance of success, and the rules that argue with it.

Four things must all be true for a prospect to work: a trap to hold
hydrocarbons, a reservoir to store them, a charge to fill it, and a seal
to keep it. Chance of success is the joint probability, and the industry
convention is to multiply the four.

**Multiplying assumes independence, and they are not independent.** A
basin with no proven source rock usually has no proven seal either,
because both are learned from the same wells. Multiplying four
correlated factors understates the chance of success when they are all
poor and overstates it when they disagree. This module multiplies --
because that is the convention a partner and a regulator will expect --
and then flags the cases where the assumption is doing visible damage,
which is more useful than silently applying a correlation nobody can
calibrate on five wells.

**The rulebook is the product, not the number.** A consistent chance of
success across forty prospects is worth more than an accurate one on any
single prospect, because the decision is a ranking. So the rules here
look for the ways a team's own numbers contradict themselves or drift
from the basin's analogues, and each one names its evidence. An
exploration manager who disagrees with a flag needs to see which
comparison fired, not a score.

The hardest rule to argue with, and the one that catches the most: a
frontier prospect on thin seismic cannot have a narrow volume range. If
the P10/P90 ratio is two, the uncertainty was assumed away rather than
estimated, and every number downstream inherits a false precision. Real
frontier prospects run 5x to 30x.

No operator's prospect inventory is in this repository. The analogues
below are published basin-level ranges, and the fixtures are generated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# The four factors, in the order a prospect summary sheet lists them.
FACTORS = ("trap", "reservoir", "charge", "seal")

SEVERITY = ("act", "watch", "note")

# Published frontier ranges, used only to ask whether a number is
# unusual enough to need a sentence of justification. Deliberately wide:
# the purpose is to catch optimism outside the envelope, not to push
# every prospect towards an average.
#
# A basin absent from this table is treated as unknown rather than
# average, and the rules say so instead of silently comparing against a
# default -- an invented analogue is worse than no analogue.
FRONTIER_ANALOGUES = {
    # basin: (typical COS low, typical COS high, proven source rock?,
    #         typical recovery factor low, high, wells drilled)
    "krishna-godavari": (0.15, 0.30, True, 0.25, 0.45, "many"),
    "mahanadi": (0.08, 0.20, False, 0.20, 0.40, "few"),
    "cauvery": (0.10, 0.25, True, 0.20, 0.40, "some"),
    "bengal": (0.05, 0.15, False, 0.20, 0.40, "very few"),
    "andaman": (0.05, 0.15, False, 0.20, 0.40, "very few"),
}


@dataclass
class Factors:
    """The four geological factor probabilities, each in (0, 1]."""

    trap: float
    reservoir: float
    charge: float
    seal: float

    def __post_init__(self):
        for name in FACTORS:
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(
                    "%s probability must be in (0, 1], got %g. A factor of "
                    "zero makes the prospect undrillable by definition and "
                    "is almost always a blank cell." % (name, value))

    @property
    def chance_of_success(self) -> float:
        return self.trap * self.reservoir * self.charge * self.seal

    def weakest(self) -> str:
        return min(FACTORS, key=lambda n: getattr(self, n))

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in FACTORS}


@dataclass
class Evidence:
    """What the team says it knows, which is what the rules check against."""

    basin: str
    proven_source_rock_in_basin: bool = False
    proven_reservoir_in_basin: bool = False
    regional_seal_mapped: bool = False
    seismic: str = "3d-sparse"       # 2d | 3d-sparse | 3d-modern
    nearby_discovery_km: float = math.inf
    dry_holes_nearby: int = 0
    analogue_field: str = ""
    note: str = ""

    @property
    def analogue(self):
        return FRONTIER_ANALOGUES.get(self.basin.strip().lower())


@dataclass
class Flag:
    """One way the numbers contradict themselves, and the rule that said so."""

    rule: str
    severity: str
    headline: str
    evidence: list = field(default_factory=list)
    suggests: str = ""

    def line(self) -> str:
        return "%-8s %s" % (self.severity, self.headline)


@dataclass
class Risked:
    """A chance of success, with everything that was said about it."""

    prospect: str
    factors: dict
    chance_of_success: float
    flags: list = field(default_factory=list)

    @property
    def must_answer(self) -> list:
        """Flags that should block a drill decision until answered."""
        return [f for f in self.flags if f.severity == "act"]

    def line(self) -> str:
        return "%s  COS %.1f%%  %d flag(s)" % (
            self.prospect, 100 * self.chance_of_success, len(self.flags))


def _charge_without_source(factors, evidence) -> list:
    """The rule the PRD names first.

    A high charge probability asserts that a source rock generated and
    migrated hydrocarbons here. In a basin where no source rock has been
    proven, that is a geological argument and it has to be written down,
    not scored. This is the commonest single form of frontier optimism
    because charge is the factor with the least seismic constraint.
    """
    if factors.charge <= 0.6 or evidence.proven_source_rock_in_basin:
        return []
    return [Flag(
        rule="charge scored high where no source rock is proven in the basin",
        severity="act",
        headline="charge at %.0f%% but no proven source rock in %s"
                 % (100 * factors.charge, evidence.basin),
        evidence=["charge = %.2f" % factors.charge,
                  "proven_source_rock_in_basin = False",
                  ("nearest discovery %.0f km" % evidence.nearby_discovery_km)
                  if math.isfinite(evidence.nearby_discovery_km)
                  else "no discovery recorded nearby"],
        suggests="state the source rock, its maturity and the migration "
                 "path, or bring charge below 0.6")]


def _trap_beyond_the_seismic(factors, evidence) -> list:
    """Trap confidence cannot exceed what the seismic can resolve.

    Trap is the one factor seismic genuinely constrains, so it is also
    the one where the data quality puts a ceiling on the score. On 2D
    or sparse 3D, a mapped closure has a real chance of not being there.
    """
    ceiling = {"2d": 0.6, "3d-sparse": 0.8, "3d-modern": 0.95}
    limit = ceiling.get(evidence.seismic)
    if limit is None or factors.trap <= limit:
        return []
    return [Flag(
        rule="trap probability above what the seismic coverage supports",
        severity="act",
        headline="trap at %.0f%% on %s seismic, which supports at most %.0f%%"
                 % (100 * factors.trap, evidence.seismic, 100 * limit),
        evidence=["trap = %.2f" % factors.trap,
                  "seismic = %s" % evidence.seismic],
        suggests="acquire or reprocess seismic over the closure, or bring "
                 "trap to %.2f and re-rank" % limit)]


def _seal_without_a_seal(factors, evidence) -> list:
    if factors.seal <= 0.7 or evidence.regional_seal_mapped:
        return []
    return [Flag(
        rule="seal scored high with no regional seal mapped",
        severity="watch",
        headline="seal at %.0f%% with no regional seal mapped"
                 % (100 * factors.seal),
        evidence=["seal = %.2f" % factors.seal,
                  "regional_seal_mapped = False"],
        suggests="map the seal or justify a local one")]


def _dry_holes_ignored(factors, evidence) -> list:
    """Nearby dry holes are information, and optimism tends to discard it."""
    if evidence.dry_holes_nearby < 2:
        return []
    cos = factors.chance_of_success
    if cos <= 0.15:
        return []
    return [Flag(
        rule="chance of success unchanged by nearby dry holes",
        severity="act",
        headline="%d dry hole(s) nearby, yet COS is %.0f%%"
                 % (evidence.dry_holes_nearby, 100 * cos),
        evidence=["dry_holes_nearby = %d" % evidence.dry_holes_nearby,
                  "chance of success = %.3f" % cos,
                  "weakest factor is %s" % factors.weakest()],
        suggests="say which factor the dry holes tested and failed, and "
                 "reduce it")]


def _outside_the_basin_envelope(factors, evidence) -> list:
    """Optimism that drifts from the analogues, which the PRD asks for."""
    analogue = evidence.analogue
    cos = factors.chance_of_success
    if analogue is None:
        # An unknown basin is reported as unknown. Comparing against an
        # invented average would be worse than not comparing.
        return [Flag(
            rule="no published analogue range for this basin",
            severity="note",
            headline="%s is not in the analogue table, so COS of %.0f%% is "
                     "unchecked" % (evidence.basin, 100 * cos),
            evidence=["basin = %s" % evidence.basin],
            suggests="add the basin's published range before comparing "
                     "prospects across basins")]
    low, high, _, _, _, wells = analogue
    if cos <= high:
        return []
    return [Flag(
        rule="chance of success above the basin's published range",
        severity="watch",
        headline="COS %.0f%% against a %s range of %.0f-%.0f%% (%s wells "
                 "drilled)" % (100 * cos, evidence.basin, 100 * low,
                               100 * high, wells),
        evidence=["chance of success = %.3f" % cos,
                  "published range %.2f-%.2f" % (low, high),
                  "analogue field: %s" % (evidence.analogue_field or "none "
                                          "named")],
        suggests="name what makes this prospect better than the basin's "
                 "drilled population")]


def _source_rock_claimed_both_ways(factors, evidence) -> list:
    """The table and the evidence disagreeing with each other.

    Cheap to check and worth checking: a basin the analogue table records
    as having no proven source rock, marked as proven on this sheet, is
    either a real new result or a tickbox nobody read.
    """
    analogue = evidence.analogue
    if analogue is None or not evidence.proven_source_rock_in_basin:
        return []
    if analogue[2]:
        return []
    return [Flag(
        rule="source rock marked proven in a basin where it is not",
        severity="watch",
        headline="%s is recorded as having no proven source rock, but this "
                 "prospect marks it proven" % evidence.basin,
        evidence=["proven_source_rock_in_basin = True",
                  "analogue table says proven = False"],
        suggests="cite the well and the geochemistry, or correct the sheet")]


RULES = (
    _charge_without_source,
    _trap_beyond_the_seismic,
    _seal_without_a_seal,
    _dry_holes_ignored,
    _outside_the_basin_envelope,
    _source_rock_claimed_both_ways,
)


def false_precision(prospect, evidence) -> list:
    """A frontier volume range that is too narrow to be believed.

    Separate from the factor rules because it reads the volumetric
    inputs rather than the probabilities, and because it is the rule
    that catches the most. On sparse data a P10/P90 ratio near two means
    the uncertainty was assumed rather than estimated, and every number
    downstream -- expected value, ranking, value of information --
    inherits that false confidence while looking rigorous.
    """
    floors = {"2d": 6.0, "3d-sparse": 4.0, "3d-modern": 2.5}
    floor = floors.get(evidence.seismic, 3.0)
    flags = []

    grv = prospect.grv_m3
    if grv.distribution != "fixed" and grv.spread < floor:
        flags.append(Flag(
            rule="gross rock volume range too narrow for the data",
            severity="act",
            headline="GRV P10/P90 is %.1fx on %s seismic; below %.1fx the "
                     "range was assumed, not estimated"
                     % (grv.spread, evidence.seismic, floor),
            evidence=["GRV P90 %.3g, P50 %.3g, P10 %.3g m3"
                      % (grv.low, grv.mid, grv.high),
                      "spread = %.2fx" % grv.spread,
                      "seismic = %s" % evidence.seismic],
            suggests="widen the GRV range to reflect the mapping "
                     "uncertainty, or say what constrains it"))

    analogue = evidence.analogue
    rf = prospect.recovery_factor
    if analogue is not None and rf.distribution != "fixed":
        _, _, _, rf_low, rf_high, _ = analogue
        if rf.mid > rf_high:
            flags.append(Flag(
                rule="recovery factor above the basin's published range",
                severity="watch",
                headline="RF P50 %.0f%% against a %s range of %.0f-%.0f%%"
                         % (100 * rf.mid, evidence.basin,
                            100 * rf_low, 100 * rf_high),
                evidence=["recovery factor P50 = %.2f" % rf.mid,
                          "published range %.2f-%.2f" % (rf_low, rf_high)],
                suggests="justify the drive mechanism and well count that "
                         "deliver it"))
    return flags


def risk(prospect, factors: Factors, evidence: Evidence) -> Risked:
    """Chance of success for one prospect, with every rule run against it."""
    flags = []
    for rule in RULES:
        flags.extend(rule(factors, evidence))
    flags.extend(false_precision(prospect, evidence))

    order = {"act": 0, "watch": 1, "note": 2}
    flags.sort(key=lambda f: order[f.severity])

    return Risked(prospect=prospect.name, factors=factors.as_dict(),
                  chance_of_success=factors.chance_of_success, flags=flags)
