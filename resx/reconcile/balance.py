"""Four views of the same day, and the gaps between them.

A gathering station measures its own production four independent ways
and almost never compares them:

  tests     the sum of the wells' own test rates
  scada     the station's meters
  stock     tank opening minus closing, plus what was despatched
  sales     what the buyer's meter says arrived

In a perfect station these four agree. In a real one they never quite
do, and the pattern of *which* pair disagrees is the diagnosis. A meter
drifting moves scada away from the other three. A pump down moves stock
away from despatch while tests hold. A well quietly off drops tests
while scada holds, until somebody notices.

**A gap is only a gap if it clears the uncertainty.** Every view carries
its own error -- a station meter is a couple of per cent, a tank dip is
an absolute volume whatever the stock -- and a reconciler that flags
noise is one nobody reads by the second week. So each gap here is
reported with the band it had to clear, and `significant` is the only
field downstream rules are allowed to act on.

Nothing here diagnoses. Measuring the gaps and naming their causes are
separate jobs, kept in separate files, because the arithmetic is settled
and the rules are opinions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

VIEWS = ("tests", "scada", "stock", "sales")


@dataclass
class Gap:
    """One pair of views, and what lies between them."""

    stream: str              # oil | water | liquid | gas
    left: str                # view name
    right: str
    left_value: float
    right_value: float
    uncertainty: float       # the band it had to clear, same units

    @property
    def absolute(self) -> float:
        return self.left_value - self.right_value

    @property
    def fraction(self) -> float:
        scale = max(abs(self.left_value), abs(self.right_value), 1e-9)
        return self.absolute / scale

    @property
    def significant(self) -> bool:
        return abs(self.absolute) > self.uncertainty

    def line(self) -> str:
        return "%s: %s %.1f vs %s %.1f (%+.1f, %+.0f%%)%s" % (
            self.stream, self.left, self.left_value, self.right,
            self.right_value, self.absolute, 100 * self.fraction,
            "" if self.significant else "  [within uncertainty]")


@dataclass
class DayBalance:
    """Every view of one day, and every gap worth looking at."""

    day: int
    views: dict = field(default_factory=dict)      # stream -> view -> value
    gaps: list = field(default_factory=list)
    missing: list = field(default_factory=list)    # inputs that were blank

    @property
    def significant(self) -> list:
        return [g for g in self.gaps if g.significant]

    def closes(self) -> bool:
        return not self.significant


def _uncertainty(values: dict, meter_fraction: float,
                 tank_absolute: float) -> dict:
    """How wrong each view could be without anything being wrong.

    Meters are proportional: a two per cent meter on a bigger flow is a
    bigger absolute error. A tank dip is not -- its error is the dip's
    resolution, whatever the stock -- and treating it as proportional is
    how small stock movements get waved through.
    """
    return {
        "tests": abs(values.get("tests", 0.0)) * meter_fraction * 1.5,
        "scada": abs(values.get("scada", 0.0)) * meter_fraction,
        "stock": tank_absolute,
        "sales": abs(values.get("sales", 0.0)) * meter_fraction * 0.5,
    }


def balance_day(day, meter_fraction: float = 0.02,
                tank_absolute: float = 1.5) -> DayBalance:
    """Build every view of one day and compare them pairwise."""
    # What the tanks say was made: the stock they gained, plus what left
    # them. The sign matters and is easy to get backwards -- an earlier
    # version read `opening - closing`, which makes this view wrong by
    # twice the day's tank movement. It passed every flat day, because on
    # a day when despatch equals production the two forms agree, and the
    # dip uncertainty hid the rest. The month's total came out 1567
    # against a true 2008 and read like a tank genuinely filling.
    stock_gained = day.tank_closing_m3 - day.tank_opening_m3
    produced_by_stock = stock_gained + day.despatch_m3

    views = {
        "oil": {
            "tests": day.tests_oil_m3(),
            "scada": day.scada_oil_m3,
            "stock": produced_by_stock,
        },
        "liquid": {
            "tests": day.tests_liquid_m3(),
            "scada": day.scada_oil_m3 + day.scada_water_m3,
        },
        "gas": {
            "tests": day.tests_gas_km3(),
            "scada": day.scada_gas_km3,
            # What left the station: sold, burnt, or used as fuel.
            # Lift gas is deliberately absent. It is drawn from this same
            # stream and returned down a well, so counting it here adds a
            # volume that was never produced -- which put the month's gas
            # balance out by the whole injected volume.
            "sales": day.sales_gas_km3 + day.flare_km3 + day.fuel_gas_km3,
        },
    }

    missing = []
    for name, value in (("injection_km3", day.injection_km3),
                        ("sales_gas_km3", day.sales_gas_km3),
                        ("scada_oil_m3", day.scada_oil_m3)):
        if value == 0.0:
            missing.append(name)

    gaps = []
    for stream, measured in views.items():
        bands = _uncertainty(measured, meter_fraction, tank_absolute)
        names = [v for v in VIEWS if v in measured]
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                # Two uncertain numbers differ by more than either alone
                # could explain; adding in quadrature is the standard way
                # and is less punishing than adding them outright.
                band = math.sqrt(bands[left] ** 2 + bands[right] ** 2)
                gaps.append(Gap(stream=stream, left=left, right=right,
                                left_value=measured[left],
                                right_value=measured[right],
                                uncertainty=band))

    return DayBalance(day=day.day, views=views, gaps=gaps, missing=missing)


def balance_month(station) -> list:
    """Every day of a station's month."""
    return [balance_day(day,
                        meter_fraction=station.meter_uncertainty,
                        tank_absolute=station.tank_uncertainty_m3)
            for day in station.days]


def monthly_totals(station) -> dict:
    """The month as each view saw it, which is what the report argues about."""
    totals = {}
    for stream in ("oil", "liquid", "gas"):
        totals[stream] = {}
    for day in station.days:
        balance = balance_day(day, station.meter_uncertainty,
                              station.tank_uncertainty_m3)
        for stream, measured in balance.views.items():
            for view, value in measured.items():
                totals[stream][view] = totals[stream].get(view, 0.0) + value
    return {stream: {view: round(value, 1) for view, value in views.items()}
            for stream, views in totals.items()}
