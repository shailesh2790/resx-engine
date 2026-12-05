"""The four numbers that tell a twin from a demo.

A twin is only as good as its last calibration, so the vision doc commits
to four metrics rather than to a feature list:

  Days since last calibration                      target 1
  Twin-to-field error on rates and pressures       within the agreed band,
                                                   tracked daily
  Share of recommendations engineers accept        rising month on month
  Barrels or rupees attributed to twin decisions   reported monthly

They are implemented here as one function rather than four, because the
only interesting question is the conjunction: a twin is trustworthy today
if it was calibrated today *and* it sits inside the band *and* nothing on
the screen is unbadged. Any one of those failing makes the other two
irrelevant, and reporting them as three independent green lights is how a
stale twin keeps looking healthy.

Two deliberate pieces of unfriendliness.

**Staleness is a refusal, not a caveat.** Past the agreed age,
`trustworthy_today` is False and the headline says so. Every twin that
died quietly died with a dashboard that still rendered. A caveat in a
tooltip loses to a number in a large font every single time, so the number
itself has to carry the bad news.

**Acceptance share is reported with its denominator, and gamed-rising is
called out.** A twin can drive acceptance to ninety per cent by
recommending only what the engineer had already decided to do. That is a
rising metric and a worthless product. So the acceptance trend is reported
next to the count of recommendations made, and a share that rises while
the count falls is flagged as what it is rather than celebrated.
"""
import math
from dataclasses import dataclass, field

# The default agreed band. "Agreed" is the operative word -- these are a
# starting point for a conversation with the asset, not a standard. Ten
# per cent on a rate is roughly a well test's own repeatability, and three
# bar is about what a field gauge and a transmitter disagree by on a good
# day; a band tighter than the instrument is a band that reports noise as
# error every morning until nobody reads it.
DEFAULT_RATE_FRACTION = 0.10
DEFAULT_PRESSURE_BAR = 3.0

# Target from the vision doc. One day, not seven: a twin calibrated weekly
# is a twin that is wrong for six days at a time, and the week it is wrong
# is the week something changed.
CALIBRATION_TARGET_DAYS = 1

MEASURE_KINDS = ("rate", "pressure")


@dataclass
class Band:
    """How far the model may sit from the field before it is out of band."""

    rate_fraction: float = DEFAULT_RATE_FRACTION
    pressure_bar: float = DEFAULT_PRESSURE_BAR
    agreed_with: str = ""        # who agreed it, for the audit trail

    def __post_init__(self):
        if not 0.0 < self.rate_fraction < 1.0:
            raise ValueError(
                "a rate band of %r is not a fraction between nothing and "
                "everything" % self.rate_fraction)
        if self.pressure_bar <= 0.0:
            raise ValueError("a pressure band of %r bar admits nothing"
                             % self.pressure_bar)

    def allows(self, comparison) -> float:
        """The tolerance in this comparison's own units."""
        if comparison.kind == "rate":
            return abs(comparison.measured) * self.rate_fraction
        return self.pressure_bar


@dataclass
class Comparison:
    """What the twin said against what the field said, for one quantity."""

    node: str
    quantity: str
    kind: str                 # rate | pressure
    modelled: float
    measured: float
    unit: str
    day: int = 0

    def __post_init__(self):
        if self.kind not in MEASURE_KINDS:
            raise ValueError(
                "%s on %s is a %r; the agreed band is defined for %s, and a "
                "quantity with no band cannot be tracked against one"
                % (self.quantity, self.node, self.kind,
                   " and ".join(MEASURE_KINDS)))
        for label, value in (("modelled", self.modelled),
                             ("measured", self.measured)):
            if not math.isfinite(float(value)):
                raise ValueError("%s %s on %s is %r"
                                 % (label, self.quantity, self.node, value))

    @property
    def error(self) -> float:
        return self.modelled - self.measured

    def fraction(self) -> float:
        return self.error / max(abs(self.measured), 1e-9)

    def in_band(self, band: Band) -> bool:
        return abs(self.error) <= band.allows(self)

    def line(self, band: Band) -> str:
        return "%-10s %-14s model %9.2f  field %9.2f %-6s %+7.1f%% %s" % (
            self.node, self.quantity, self.modelled, self.measured,
            self.unit, 100.0 * self.fraction(),
            "" if self.in_band(band) else "OUT OF BAND")


@dataclass
class Decision:
    """One recommendation the twin made, and what became of it.

    `verified` records whether the engine confirmed the action before it
    was offered. An accepted recommendation that a surrogate proposed and
    nothing checked still counts towards acceptance -- engineers accepted
    it, that is a fact about the month -- but it is counted separately,
    because an acceptance rate built on unverified advice is a liability
    accruing quietly.
    """

    month: str                # YYYY-MM
    node: str
    headline: str
    accepted: bool
    verified: bool = False
    value_m3: float = 0.0     # barrels, as m3, attributed after the fact
    value_inr: float = 0.0


@dataclass
class Health:
    """The four metrics, plus the conjunction that actually matters."""

    days_since_calibration: int
    calibration_target: int
    comparisons: int
    out_of_band: list = field(default_factory=list)
    band: Band = field(default_factory=Band)
    worst: object = None
    unbadged: int = 0
    acceptance: list = field(default_factory=list)   # per month, oldest first
    attributed_m3: float = 0.0
    attributed_inr: float = 0.0
    unverified_accepted: int = 0
    asset_rung: int = 0
    not_trustworthy_because: list = field(default_factory=list)

    @property
    def in_band(self) -> int:
        return self.comparisons - len(self.out_of_band)

    @property
    def in_band_share(self) -> float:
        return self.in_band / self.comparisons if self.comparisons else 0.0

    @property
    def calibrated(self) -> bool:
        return self.days_since_calibration <= self.calibration_target

    @property
    def trustworthy_today(self) -> bool:
        return not self.not_trustworthy_because

    @property
    def acceptance_rising(self) -> bool:
        """Whether the share rose from the previous month to the latest.

        Two months at a time, not a fitted trend over six. A trend line
        over a long window keeps reporting 'rising' through the two months
        it has actually been falling, and those are the two months when
        someone needed to know.
        """
        shares = [m["share"] for m in self.acceptance]
        return len(shares) >= 2 and shares[-1] > shares[-2]

    @property
    def acceptance_gamed(self) -> bool:
        """A rising share on a shrinking number of recommendations.

        Not proof of anything, and that is why it is a separate flag
        rather than folded into the trend: there are honest reasons for
        both to move together, such as a month where the field was shut
        in. It is the one shape that must never pass unremarked, because
        it is what a twin optimising its own metric looks like.
        """
        if len(self.acceptance) < 2:
            return False
        last, prior = self.acceptance[-1], self.acceptance[-2]
        return last["share"] > prior["share"] and last["made"] < prior["made"]

    def headline(self) -> str:
        if not self.trustworthy_today:
            return ("Not trustworthy today: %s"
                    % "; ".join(self.not_trustworthy_because))
        return ("Trustworthy today: calibrated %s, %d of %d within band, "
                "every number badged"
                % ("today" if not self.days_since_calibration
                   else "%d day ago" % self.days_since_calibration,
                   self.in_band, self.comparisons))

    def as_dict(self) -> dict:
        return {
            "days_since_calibration": self.days_since_calibration,
            "calibration_target": self.calibration_target,
            "calibrated": self.calibrated,
            "comparisons": self.comparisons,
            "in_band": self.in_band,
            "in_band_share": round(self.in_band_share, 4),
            "out_of_band": [
                {"node": c.node, "quantity": c.quantity, "kind": c.kind,
                 "modelled": c.modelled, "measured": c.measured,
                 "unit": c.unit, "fraction": round(c.fraction(), 4),
                 "allowed": round(self.band.allows(c), 4)}
                for c in self.out_of_band],
            "band": {"rate_fraction": self.band.rate_fraction,
                     "pressure_bar": self.band.pressure_bar,
                     "agreed_with": self.band.agreed_with},
            "unbadged": self.unbadged,
            "acceptance": self.acceptance,
            "acceptance_rising": self.acceptance_rising,
            "acceptance_gamed": self.acceptance_gamed,
            "unverified_accepted": self.unverified_accepted,
            "attributed_m3": round(self.attributed_m3, 1),
            "attributed_inr": round(self.attributed_inr, 0),
            "asset_rung": self.asset_rung,
            "trustworthy_today": self.trustworthy_today,
            "not_trustworthy_because": self.not_trustworthy_because,
            "headline": self.headline(),
        }


def _acceptance_by_month(decisions) -> list:
    months = {}
    for d in decisions:
        row = months.setdefault(d.month, {"month": d.month, "made": 0,
                                          "accepted": 0, "verified": 0})
        row["made"] += 1
        row["accepted"] += 1 if d.accepted else 0
        row["verified"] += 1 if d.verified else 0
    out = []
    for month in sorted(months):
        row = months[month]
        row["share"] = row["accepted"] / row["made"] if row["made"] else 0.0
        out.append(row)
    return out


def health(comparisons, calibrated_day: int, today: int,
           readings=(), decisions=(), band: Band = None,
           asset_rung: int = 0, in_band_floor: float = 0.9) -> Health:
    """Everything the twin knows about whether to believe itself.

    `calibrated_day` and `today` are day numbers on the asset's own clock
    rather than dates, which keeps this testable and keeps a timezone out
    of the trust decision. A twin that became untrustworthy because a
    server moved to UTC is a twin nobody will forgive twice.
    """
    from resx.twin.badge import unbadged as find_unbadged

    band = band or Band()
    if today < calibrated_day:
        raise ValueError(
            "the twin reports a calibration on day %d and today is day %d. "
            "A calibration in the future is a clock problem, and reading "
            "it as freshness would make every stale twin look current."
            % (calibrated_day, today))

    comparisons = list(comparisons)
    out = [c for c in comparisons if not c.in_band(band)]
    worst = max(comparisons, key=lambda c: abs(c.error) - band.allows(c),
                default=None)
    missing_badges = len(find_unbadged(readings))
    age = today - calibrated_day

    reasons = []
    if age > CALIBRATION_TARGET_DAYS:
        reasons.append(
            "last calibrated %d days ago against a target of %d, so the "
            "model is being compared with a field it has not seen"
            % (age, CALIBRATION_TARGET_DAYS))
    if comparisons and len(out) / len(comparisons) > (1.0 - in_band_floor):
        reasons.append(
            "%d of %d comparisons sit outside the agreed band"
            % (len(out), len(comparisons)))
    if not comparisons:
        reasons.append(
            "nothing has been compared against the field, so the twin's "
            "error is unknown rather than small")
    if missing_badges:
        reasons.append(
            "%d value%s reached the twin with no provenance"
            % (missing_badges, "" if missing_badges == 1 else "s"))

    rows = _acceptance_by_month(list(decisions))
    return Health(
        days_since_calibration=age,
        calibration_target=CALIBRATION_TARGET_DAYS,
        comparisons=len(comparisons),
        out_of_band=out,
        band=band,
        worst=worst,
        unbadged=missing_badges,
        acceptance=rows,
        attributed_m3=sum(d.value_m3 for d in decisions if d.accepted),
        attributed_inr=sum(d.value_inr for d in decisions if d.accepted),
        unverified_accepted=sum(1 for d in decisions
                                if d.accepted and not d.verified),
        asset_rung=asset_rung,
        not_trustworthy_because=reasons,
    )
