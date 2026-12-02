"""A synthetic gathering station, with faults planted on purpose.

PRD v6's entry product reads the files a station already produces and
says what is wrong before nine in the morning. To build that honestly we
need a station whose faults we already know, because the only way to
test a diagnosis is against a truth somebody wrote down first.

So this generates one: wells on their own declines, two test tanks, a
despatch pump, gas consumers, and a set of faults injected at known
times. The reconciler is then judged on whether it finds them, which is
a harder and more useful bar than whether its arithmetic adds up.

**Every number here is invented.** Round rates, wells called W-01
upward, no operator and no field. The repository's rule is that operator
files stay on the operator's servers and the fixtures here are
synthetic; this is that rule in code. The faults planted are the shapes
that recur at any mature onshore station -- a meter drifting, an input
left blank, a pump down for a week, a well that stops -- not any
particular station's month.

The units are the ones an Indian onshore station reports in: cubic
metres a day for liquid, thousands of cubic metres for gas. Picking the
unit the sheet already uses is most of what makes a reconciler usable,
because the alternative is a conversion nobody checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Faults a station actually has, as opposed to faults that are easy to
# simulate. Each one is something the reconciler must be able to name.
FAULTS = (
    "meter-drift",          # a station meter reading high or low, drifting
    "missing-input",        # a required daily value blank or zero
    "pump-down",            # despatch pump out, stock builds
    "well-stopped",         # a well quietly off
    "watering-out",         # oil falling while liquid holds steady
)


@dataclass
class WellTest:
    """One well's last test, which is what allocation leans on."""

    name: str
    oil_m3_d: float
    water_m3_d: float
    gas_km3_d: float
    hours: float = 24.0
    test_age_days: int = 0

    @property
    def liquid_m3_d(self) -> float:
        return self.oil_m3_d + self.water_m3_d


@dataclass
class Day:
    """One daily production report, as the station would file it."""

    day: int
    tests: list = field(default_factory=list)      # WellTest per well
    scada_oil_m3: float = 0.0                      # station meters
    scada_water_m3: float = 0.0
    scada_gas_km3: float = 0.0
    tank_opening_m3: float = 0.0                   # total stock, both tanks
    tank_closing_m3: float = 0.0
    despatch_m3: float = 0.0                       # oil sent out
    sales_gas_km3: float = 0.0
    fuel_gas_km3: float = 0.0
    flare_km3: float = 0.0
    injection_km3: float = 0.0                     # gas lift returned
    remarks: str = ""

    def tests_liquid_m3(self) -> float:
        return sum(t.liquid_m3_d * t.hours / 24.0 for t in self.tests)

    def tests_oil_m3(self) -> float:
        return sum(t.oil_m3_d * t.hours / 24.0 for t in self.tests)

    def tests_gas_km3(self) -> float:
        return sum(t.gas_km3_d * t.hours / 24.0 for t in self.tests)


@dataclass
class Planted:
    """A fault the generator put in, so a test can look for it."""

    kind: str
    day_from: int
    day_to: int
    where: str = ""
    size: float = 0.0
    note: str = ""


@dataclass
class Station:
    name: str
    days: list = field(default_factory=list)
    planted: list = field(default_factory=list)
    meter_uncertainty: float = 0.02       # station meters, fraction
    tank_uncertainty_m3: float = 1.5      # dip accuracy on a full tank


def _rng(seed: int):
    """A small deterministic generator, so a fixture is a fixture."""
    state = {"x": (seed * 2862933555777941757 + 3037000493) % (2 ** 64)}

    def nxt() -> float:
        state["x"] = (state["x"] * 2862933555777941757 + 3037000493) % (2 ** 64)
        return (state["x"] >> 11) / float(1 << 53)
    return nxt


def synthetic_station(seed: int = 1, wells: int = 12, days: int = 30,
                      faults: tuple = FAULTS) -> Station:
    """Thirty days of reports with known faults planted in them."""
    rand = _rng(seed)
    name = "Synthetic GGS"

    base = []
    for i in range(wells):
        oil = 2.0 + rand() * 9.0
        cut = 0.25 + rand() * 0.55
        water = oil * cut / max(1e-9, 1.0 - cut)
        gor = 60.0 + rand() * 180.0            # m3 gas per m3 oil
        base.append({"name": "W-%02d" % (i + 1), "oil": oil, "water": water,
                     "gas": oil * gor / 1000.0,
                     "decline": 0.10 + rand() * 0.12})

    planted = []
    drift_from = 10 if "meter-drift" in faults else days + 1
    drift_size = 0.05
    if "meter-drift" in faults:
        planted.append(Planted("meter-drift", drift_from, days, "scada_oil",
                               drift_size,
                               "station oil meter reads %.0f%% high from day %d"
                               % (100 * drift_size, drift_from)))

    blank_days = (7, 19) if "missing-input" in faults else ()
    if blank_days:
        planted.append(Planted("missing-input", blank_days[0], blank_days[-1],
                               "injection_km3", 0.0,
                               "gas injection recorded as zero on days %s"
                               % ", ".join(str(d) for d in blank_days)))

    pump_from, pump_to = (12, 18) if "pump-down" in faults else (days + 1, days)
    if "pump-down" in faults:
        planted.append(Planted("pump-down", pump_from, pump_to, "despatch_pump",
                               0.0, "despatch pump down, days %d to %d"
                               % (pump_from, pump_to)))

    # Which wells carry the two well-level faults. Picked by position in
    # the list rather than by a fixed index, so a smaller station still
    # generates: hard-coded `base[3]` and `base[6]` raised IndexError on
    # any station with fewer than seven wells. They must also be two
    # different wells, or one fault would mask the other.
    stopped_well = base[len(base) // 4]["name"] if "well-stopped" in faults else ""
    stopped_from = 20
    if stopped_well:
        planted.append(Planted("well-stopped", stopped_from, days, stopped_well,
                               0.0, "%s stopped on day %d and stayed off"
                               % (stopped_well, stopped_from)))

    wet_well = base[len(base) // 2]["name"] if "watering-out" in faults else ""
    if wet_well and wet_well == stopped_well:
        raise ValueError(
            "a station of %d wells cannot carry both a stopped well and a "
            "well watering out without them being the same well; use at "
            "least 4 wells or drop one fault" % len(base))
    if wet_well:
        planted.append(Planted("watering-out", 1, days, wet_well, 0.0,
                               "%s oil falling while liquid holds steady"
                               % wet_well))

    stock = 180.0
    out = []
    for day in range(1, days + 1):
        tests = []
        for well in base:
            if well["name"] == stopped_well and day >= stopped_from:
                continue                      # off, and absent from the sheet
            fall = math.exp(-well["decline"] * day / 365.0)
            oil = well["oil"] * fall
            water = well["water"] * fall
            if well["name"] == wet_well:
                # Liquid holds, oil gives way to water.
                shift = min(0.35, 0.012 * day)
                total = oil + water
                oil = total * (oil / max(1e-9, oil + water)) * (1.0 - shift)
                water = total - oil
            wobble = 1.0 + 0.03 * (rand() * 2.0 - 1.0)
            tests.append(WellTest(
                name=well["name"], oil_m3_d=round(oil * wobble, 2),
                water_m3_d=round(water * wobble, 2),
                gas_km3_d=round(well["gas"] * fall * wobble, 3),
                hours=24.0, test_age_days=int(rand() * 20)))

        oil_made = sum(t.oil_m3_d for t in tests)
        water_made = sum(t.water_m3_d for t in tests)
        gas_made = sum(t.gas_km3_d for t in tests)

        # SCADA sees the truth, plus its own error, plus any drift.
        drift = (1.0 + drift_size) if day >= drift_from else 1.0
        noise = 1.0 + 0.012 * (rand() * 2.0 - 1.0)
        scada_oil = oil_made * drift * noise
        scada_water = water_made * (1.0 + 0.015 * (rand() * 2.0 - 1.0))
        scada_gas = gas_made * (1.0 + 0.012 * (rand() * 2.0 - 1.0))

        # Despatch: normally everything made, less a little stock movement.
        if pump_from <= day <= pump_to:
            despatch = 0.0
        else:
            catching_up = stock > 220.0
            despatch = oil_made * (1.35 if catching_up else 1.0) \
                * (0.96 + 0.07 * rand())
        opening = stock
        stock = max(0.0, opening + oil_made - despatch)

        injection = 0.0 if day in blank_days else round(4.0 + 3.0 * rand(), 2)
        fuel = round(0.9 + 0.5 * rand(), 2)
        flare = round(0.3 + 0.9 * rand(), 2)
        sales = max(0.0, gas_made - fuel - flare - injection * 0.0)

        remarks = []
        if pump_from <= day <= pump_to:
            remarks.append("despatch pump under repair")
        if day in blank_days:
            remarks.append("injection meter reading not taken")

        out.append(Day(
            day=day, tests=tests,
            scada_oil_m3=round(scada_oil, 2),
            scada_water_m3=round(scada_water, 2),
            scada_gas_km3=round(scada_gas, 3),
            tank_opening_m3=round(opening, 2),
            tank_closing_m3=round(stock, 2),
            despatch_m3=round(despatch, 2),
            sales_gas_km3=round(sales, 3),
            fuel_gas_km3=fuel, flare_km3=flare,
            injection_km3=injection,
            remarks="; ".join(remarks)))

    return Station(name=name, days=out, planted=planted)
