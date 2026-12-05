"""Where a number came from, attached to the number.

The rule the 3D PRD set is the right rule for the whole twin, not just the
scene: **nothing animates unless a solver produced it.** A pressure colour
along a tubing is a claim about the well. If that colour came from a
learned model that the engine has not confirmed, the engineer is entitled
to know before they act on it, and a footnote on a different screen is not
knowing.

So a value in this twin cannot exist without a badge:

  solved     A solver produced it. Carries the engine fingerprint that
             produced it, so the claim is checkable by someone who does
             not trust us.
  measured   An instrument said so, and nothing has been solved. Honest,
             and not the same as understood: a frozen transmitter reads
             `measured` right up to the moment it is found latched.
  estimated  A learned model proposed it and the engine has not agreed
             yet. Fast, useful for screening, and not evidence.

`estimated` is deliberately not a lesser kind of `solved`. A surrogate's
job here is to propose; promotion happens in `confirm`, which runs the
simulator and refuses the promotion when the two disagree. That refusal is
the whole value of having two kinds: a surrogate that is quietly wrong
about one well in forty is worse than no surrogate, because it is right
often enough to be believed.

There is no `badge="trust me"`. The constructor refuses an unknown badge,
a non-finite value, a `solved` reading with no fingerprint and an
`estimated` reading with no model named -- all four at construction, so a
badgeless number cannot reach a screen by being forgotten about.
"""
import math
from dataclasses import dataclass, field

# Ordered worst-to-best as evidence, which is the order that matters when
# two readings of the same quantity disagree.
BADGES = ("estimated", "measured", "solved")


@dataclass(frozen=True)
class Reading:
    """One number about one node, with its provenance inseparable from it.

    Frozen on purpose. A reading whose badge can be edited after the fact
    is a reading whose badge means nothing -- and the edit always happens
    for a good reason, late, by someone who is sure.
    """

    node: str
    quantity: str            # oil_rate | pressure | water_cut | ...
    value: float
    unit: str
    badge: str
    source: str              # fingerprint, tag name, or model name
    day: int = 0
    note: str = ""

    def __post_init__(self):
        if self.badge not in BADGES:
            raise ValueError(
                "badge must be one of %s, got %r -- a number without a "
                "badge is not a number this twin will show"
                % (", ".join(BADGES), self.badge))
        if not isinstance(self.value, (int, float)) or \
                not math.isfinite(float(self.value)):
            raise ValueError("%s on %s is not a finite number: %r"
                             % (self.quantity, self.node, self.value))
        if not self.unit:
            raise ValueError(
                "%s on %s has no unit; this field reports in m3/d and bar "
                "and a bare number has been read as both"
                % (self.quantity, self.node))
        if not self.source:
            raise ValueError(
                "a %s reading needs its source named: %s"
                % (self.badge, {
                    "solved": "the engine fingerprint that produced it",
                    "measured": "the instrument tag it was read from",
                    "estimated": "the model that proposed it",
                }[self.badge]))

    @property
    def animates(self) -> bool:
        """Whether the scene may move on this number.

        Only a solved number earns motion. A measured one is drawn flat
        and grey; an estimated one is drawn flat and blue. The distinction
        exists because motion reads as confidence, and a rod string that
        stretches is a claim that we solved the rod load.
        """
        return self.badge == "solved"

    @property
    def evidence_rank(self) -> int:
        return BADGES.index(self.badge)

    def line(self) -> str:
        return "%-10s %-12s %10.3f %-7s [%s via %s]" % (
            self.node, self.quantity, self.value, self.unit,
            self.badge, self.source)


def unbadged(readings) -> list:
    """Anything that reached the twin without provenance.

    By construction a `Reading` cannot be unbadged, so this looks for the
    other route in: a plain dict or tuple that some loader appended to the
    reading list because it was in a hurry. That route is how provenance
    discipline is actually lost -- not by someone choosing to lie, but by
    a CSV importer that appends `(node, value)` and a renderer that is
    happy to draw it.
    """
    return [r for r in readings if not isinstance(r, Reading)]


def confirm(estimate: Reading, solved: Reading,
            tolerance: float = 0.05) -> Reading:
    """Promote a surrogate's proposal only if the simulator agrees.

    Returns the solved reading when the two agree within `tolerance` as a
    fraction of the solved value, because the solved one is the better
    evidence and keeping the estimate would be keeping the weaker number
    for no reason. Raises when they do not agree: the caller must decide
    what to do about a surrogate that is drifting, and the one thing they
    must not do is show the estimate as though the engine had blessed it.

    The tolerance is a fraction, not an absolute, with one exception that
    matters: near zero a fraction is meaningless, so a solved value within
    the tolerance of zero is compared absolutely. Without that, a
    surrogate predicting 0.4 m3/d against a solved 0.01 m3/d passes any
    fractional test you like, and a dead well reads as alive.
    """
    if estimate.badge != "estimated":
        raise ValueError("confirm() promotes an estimate; %s is %s"
                         % (estimate.quantity, estimate.badge))
    if solved.badge != "solved":
        raise ValueError("confirm() needs a solved reading to confirm "
                         "against; got %s" % solved.badge)
    if (estimate.node, estimate.quantity) != (solved.node, solved.quantity):
        raise ValueError(
            "confirming %s/%s against %s/%s -- different quantities cannot "
            "confirm each other"
            % (estimate.node, estimate.quantity, solved.node,
               solved.quantity))
    if estimate.unit != solved.unit:
        raise ValueError("%s: estimate in %s, solved in %s"
                         % (estimate.quantity, estimate.unit, solved.unit))
    if tolerance <= 0.0:
        raise ValueError("a tolerance of %r confirms nothing" % tolerance)

    scale = abs(solved.value)
    gap = abs(estimate.value - solved.value)
    agreed = gap <= tolerance * scale if scale > tolerance else gap <= tolerance
    if not agreed:
        raise ValueError(
            "the surrogate said %.3f %s and the engine said %.3f %s for %s "
            "on %s -- %.0f%% apart against a %.0f%% tolerance, so this is "
            "not confirmed and must not be shown as solved"
            % (estimate.value, estimate.unit, solved.value, solved.unit,
               estimate.quantity, estimate.node,
               100.0 * gap / max(scale, 1e-9), 100.0 * tolerance))
    return solved
