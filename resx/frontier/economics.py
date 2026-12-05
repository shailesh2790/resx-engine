"""What a deepwater well is worth, and who actually pays for it.

Samudra Manthan reimburses up to 50% of eligible deepwater exploration
drilling cost, capped at $71 million per well, against a well costing
$125-150 million. Those two numbers interact in a way the headline hides,
and the interaction is the first thing this module computes.

**The cap bites above a $142 million well.** Below that, 50% of the cost
is under $71 million and the share really is 50%. Above it the subsidy
is frozen while the well keeps getting more expensive, so the effective
share falls -- 47% at $150 million, 39% at $180 million. For the
ultra-deepwater end of the OALP-X and XI acreage, which is where the
most expensive wells are, the scheme is materially less generous than
"up to 50%" suggests. A bidder who models a flat 50% will understate the
capital at risk on exactly the wells where it matters most.

**Gross saving and operator saving are different numbers.** Better
high-grading that lifts chance of success from 15% to 20% saves about
1.67 wells per discovery. At $140 million a well that is $233 million of
*gross* saving -- but roughly half of it accrues to the exchequer, which
was paying half the dry holes. The operator sees about $117 million. Both
are real and they belong to different arguments: the $233 million is the
case for the scheme, the $117 million is the case for buying the tool.
Reporting one as the other is the kind of error that gets noticed in the
room, so both are returned, labelled.

**Expected value here is pre-tax and undiscounted on the exploration
decision only.** It is a screening number for ranking forty prospects,
not a development economics model: no fiscal terms, no production
profile, no discounting of the development cash flows. That limit is
stated because a number called "expected value" invites being used as
though it were an NPV, and this one is not.

All money is in millions of US dollars. The scheme's own terms are in
dollars and rupees both; the dollar figures are the ones the published
sources state per well, so they are what is used here.
"""
from __future__ import annotations

from dataclasses import dataclass

# The scheme, as published. Kept as named constants rather than inlined
# so that a change in the terms is one edit with a date against it.
#
# Source: Union Cabinet approval, July 2026; PIB, August 2026. Up to 50%
# of eligible deepwater exploration drilling cost, capped at USD 71
# million per well, within a programme of Rs 84,084 crore to FY2030-31.
SCHEME_SHARE = 0.50
SCHEME_CAP_MUSD = 71.0
SCHEME_NAME = "Samudra Manthan"

# Where the cap starts to bite: above this well cost the subsidy is
# frozen and the effective share falls.
CAP_BINDS_ABOVE_MUSD = SCHEME_CAP_MUSD / SCHEME_SHARE      # $142 million


@dataclass
class Terms:
    """The cost-share terms a case is run against.

    Defaults are the published scheme. They are parameters rather than
    constants in the arithmetic because a bidder will want to run the
    same prospect with no scheme at all, to see what the support is
    actually worth.
    """

    share: float = SCHEME_SHARE
    cap_musd: float = SCHEME_CAP_MUSD
    eligible: bool = True
    name: str = SCHEME_NAME

    def __post_init__(self):
        if not 0.0 <= self.share <= 1.0:
            raise ValueError("share must be a fraction, got %g" % self.share)
        if self.cap_musd < 0.0:
            raise ValueError("cap cannot be negative")

    def subsidy(self, well_cost_musd: float) -> float:
        """What the scheme pays on one well."""
        if not self.eligible:
            return 0.0
        return min(self.share * well_cost_musd, self.cap_musd)

    def operator_cost(self, well_cost_musd: float) -> float:
        return well_cost_musd - self.subsidy(well_cost_musd)

    def effective_share(self, well_cost_musd: float) -> float:
        """The share actually received, which is below `share` once capped."""
        if well_cost_musd <= 0.0:
            return 0.0
        return self.subsidy(well_cost_musd) / well_cost_musd

    def cap_binds(self, well_cost_musd: float) -> bool:
        return (self.eligible and self.share > 0.0
                and self.share * well_cost_musd > self.cap_musd)


@dataclass
class Development:
    """What a discovery is worth if it works, as a screening number.

    Value per recoverable barrel is the crude lever a frontier screen
    uses and it is honest about being crude: it rolls the oil price,
    the fiscal terms, the development cost per barrel and the discount
    into one number an exploration manager can argue about directly.
    A deepwater Indian development at $3-6 per recoverable barrel of
    net present value is the usual screening band.
    """

    value_per_bbl_usd: float = 4.0
    minimum_commercial_mmbbl: float = 150.0
    note: str = ""

    def __post_init__(self):
        if self.value_per_bbl_usd <= 0.0:
            raise ValueError("value per barrel must be positive")

    def value_musd(self, recoverable_mmbbl: float) -> float:
        """Nothing below the commercial threshold is worth anything.

        A deepwater discovery too small to justify its own facilities is
        not a small development, it is a non-development -- unless it can
        be tied back to something, which is what the tieback module is
        for. Treating sub-threshold volumes as proportionally valuable is
        the error that makes every prospect look drillable.
        """
        if recoverable_mmbbl < self.minimum_commercial_mmbbl:
            return 0.0
        return recoverable_mmbbl * self.value_per_bbl_usd


@dataclass
class WellCase:
    """The economics of drilling one prospect once."""

    prospect: str
    chance_of_success: float
    well_cost_musd: float
    subsidy_musd: float
    operator_cost_musd: float
    effective_share: float
    cap_binds: bool
    success_value_musd: float            # value if it works, risked by nothing
    expected_value_musd: float           # operator's view, after cost share
    expected_value_gross_musd: float     # before any cost share
    commercial: bool
    recoverable_mmbbl_p50: float = 0.0
    recoverable_mmbbl_mean: float = 0.0

    @property
    def worth_drilling(self) -> bool:
        return self.expected_value_musd > 0.0

    @property
    def subsidy_dependent(self) -> bool:
        """Worth drilling only because the state is paying half.

        The most consequential single output in this module. A well with
        positive expected value to the operator and negative expected
        value gross is a well the cost share has made attractive while it
        still destroys value overall -- the operator's upside comes from
        the subsidy, not from the rock.

        This is not a scandal and not necessarily wrong: lowering the
        cost of a dry hole to encourage frontier drilling is precisely
        what the scheme is for, and a programme that opens a basin may
        be worth more than any single well in it. But it is the number a
        regulator should be able to see per well and in aggregate, and
        it is invisible to any model that applies the cost share and then
        reports one expected value.
        """
        return (self.expected_value_musd > 0.0
                and self.expected_value_gross_musd <= 0.0)

    def line(self) -> str:
        return ("%s  COS %.0f%%  EV %+.0f MUSD (gross %+.0f)  %s%s"
                % (self.prospect, 100 * self.chance_of_success,
                   self.expected_value_musd, self.expected_value_gross_musd,
                   "drill" if self.worth_drilling else "do not drill",
                   "  [subsidy-dependent]" if self.subsidy_dependent else ""))


def well_case(prospect_name: str, chance_of_success: float,
              recoverable_mmbbl_mean: float, well_cost_musd: float = 140.0,
              terms: Terms = None, development: Development = None,
              recoverable_mmbbl_p50: float = 0.0) -> WellCase:
    """Expected value of one exploration well.

    The expectation uses the **mean** recoverable volume, not the P50.
    For a skewed distribution the mean sits above the median, and an
    expected value is an expectation -- using P50 because it is the
    number on the summary sheet understates every prospect, and
    understates the skewed ones most, which inverts rankings.
    """
    if not 0.0 < chance_of_success <= 1.0:
        raise ValueError("chance of success must be in (0, 1], got %g"
                         % chance_of_success)
    if well_cost_musd <= 0.0:
        raise ValueError("well cost must be positive")

    terms = terms or Terms()
    development = development or Development()

    value = development.value_musd(recoverable_mmbbl_mean)
    operator_cost = terms.operator_cost(well_cost_musd)

    # The well is paid for whether or not it finds anything; the value
    # arrives only on success. That asymmetry is the whole of exploration
    # economics and it is one line.
    expected = chance_of_success * value - operator_cost
    expected_gross = chance_of_success * value - well_cost_musd

    return WellCase(
        prospect=prospect_name,
        chance_of_success=chance_of_success,
        well_cost_musd=well_cost_musd,
        subsidy_musd=terms.subsidy(well_cost_musd),
        operator_cost_musd=operator_cost,
        effective_share=terms.effective_share(well_cost_musd),
        cap_binds=terms.cap_binds(well_cost_musd),
        success_value_musd=value,
        expected_value_musd=expected,
        expected_value_gross_musd=expected_gross,
        commercial=value > 0.0,
        recoverable_mmbbl_p50=recoverable_mmbbl_p50,
        recoverable_mmbbl_mean=recoverable_mmbbl_mean)


@dataclass
class HighGradingValue:
    """What moving the chance of success is worth, both ways round."""

    cos_before: float
    cos_after: float
    well_cost_musd: float
    wells_per_discovery_before: float
    wells_per_discovery_after: float
    wells_saved: float
    gross_saving_musd: float
    operator_saving_musd: float
    exchequer_saving_musd: float

    def line(self) -> str:
        return ("COS %.0f%% to %.0f%%: %.2f fewer wells per discovery, "
                "$%.0fM gross, $%.0fM to the operator"
                % (100 * self.cos_before, 100 * self.cos_after,
                   self.wells_saved, self.gross_saving_musd,
                   self.operator_saving_musd))


def high_grading_value(cos_before: float, cos_after: float,
                       well_cost_musd: float = 140.0,
                       terms: Terms = None) -> HighGradingValue:
    """The PRD's own value argument, computed rather than asserted.

    At 15% chance of success a discovery costs 1/0.15 = 6.67 wells. At
    20% it costs 5. The 1.67 wells saved are worth $233 million gross at
    $140 million a well -- which is the PRD's figure, and it is right.

    What the PRD does not split is who receives it. With the scheme
    paying half of each well, the operator keeps about $117 million and
    the exchequer keeps the rest. Both numbers are returned because they
    belong to different conversations, and quoting the gross figure to an
    operator as its own saving is an error someone in the room will catch.
    """
    for name, cos in (("cos_before", cos_before), ("cos_after", cos_after)):
        if not 0.0 < cos <= 1.0:
            raise ValueError("%s must be in (0, 1], got %g" % (name, cos))
    terms = terms or Terms()

    before = 1.0 / cos_before
    after = 1.0 / cos_after
    saved = before - after

    gross = saved * well_cost_musd
    operator = saved * terms.operator_cost(well_cost_musd)

    return HighGradingValue(
        cos_before=cos_before, cos_after=cos_after,
        well_cost_musd=well_cost_musd,
        wells_per_discovery_before=before,
        wells_per_discovery_after=after,
        wells_saved=saved,
        gross_saving_musd=gross,
        operator_saving_musd=operator,
        exchequer_saving_musd=gross - operator)


def cap_schedule(costs=(120.0, 130.0, 140.0, 142.0, 150.0, 165.0, 180.0),
                 terms: Terms = None) -> list:
    """The effective share across the well-cost range, as a table.

    This exists to be looked at. "Up to 50%, capped at $71 million" is
    one sentence that behaves like two different schemes either side of
    $142 million, and a bidder sizing ultra-deepwater capital needs to
    see where the line is rather than discover it in a model.
    """
    terms = terms or Terms()
    rows = []
    for cost in costs:
        rows.append({
            "well_cost_musd": cost,
            "subsidy_musd": terms.subsidy(cost),
            "operator_cost_musd": terms.operator_cost(cost),
            "effective_share": terms.effective_share(cost),
            "cap_binds": terms.cap_binds(cost),
        })
    return rows
