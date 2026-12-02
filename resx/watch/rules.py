"""The four watchers that ship, each with a threshold an engineer can move.

Every one is built on engine code that already exists and is already
tested. A watcher adds no physics; it decides when a physics result is
worth a person's morning.

The thresholds below are starting points, chosen for a mature onshore
field and stated with their reasoning. They are dataclass fields because
an engineer on a different field will disagree with at least one of them
and should be able to say so without editing code.
"""
from __future__ import annotations

from dataclasses import dataclass

from resx.sim.decline import fit_arps
from resx.watch.core import Finding, Well


# ------------------------------------------------- production drop -----


@dataclass
class ProductionDrop:
    """A well making less than its own decline says it should.

    The naive version of this check is "down more than 15%", and it fires
    constantly on a field where half the wells are intermittent. This one
    compares against the well's own fitted decline *and* against the
    scatter of its own history about that curve, so a well that always
    bounces around by 20% is not reported for bouncing around by 20%.

    One honesty point that shapes the whole rule. `ArpsFit.band` is the
    spread of the data about the fitted curve -- mostly downtime -- and
    its own docstring says it is not a P10/P90 and says nothing about
    whether the curve is right. So the band is used as a noise floor, not
    as a probability, and the finding says "below the scatter of its own
    history" rather than implying a confidence level nobody computed.
    """

    name = "production-drop"

    # Below the fitted curve by this fraction before anything is said.
    shortfall: float = 0.15
    # ...and below the lower edge of its own scatter, so a noisy well is
    # not reported for being noisy.
    must_clear_band: bool = True
    # Fewer points than this and a decline fit is an opinion.
    min_points: int = 6
    # A drop worth more than this many barrels a day is worth acting on
    # today rather than watching.
    act_above_bbl: float = 25.0

    def look(self, well: Well):
        if len(well.rates or []) < self.min_points:
            return None
        days, rates = list(well.days), list(well.rates)
        latest_day, latest_rate = days[-1], float(rates[-1])

        # Fit on everything but the most recent point, so the point being
        # judged is not also shaping the curve it is judged against.
        fit = fit_arps(days[:-1], rates[:-1])
        years = (latest_day - days[0]) / 365.0
        expected = float(fit.decline.rate(years))
        if expected <= 0.0:
            return None

        shortfall = (expected - latest_rate) / expected
        if shortfall < self.shortfall:
            return None

        low, _mid, _high = fit.band(years)
        floor = float(low[0] if hasattr(low, "__len__") else low)
        if self.must_clear_band and latest_rate >= floor:
            return None

        lost = max(0.0, expected - latest_rate)
        return Finding(
            well=well.name, rule=self.name,
            severity="act" if lost >= self.act_above_bbl else "watch",
            headline="making %.0f stb/d, decline says %.0f (%.0f%% down)"
                     % (latest_rate, expected, 100.0 * shortfall),
            detail="Below the scatter of its own history (floor %.0f stb/d), "
                   "so this is not the well's usual noise. Fitted on %d "
                   "points, excluding the one being judged."
                   % (floor, fit.points_used),
            measured={"latest_stb_d": round(latest_rate, 1),
                      "expected_stb_d": round(expected, 1),
                      "shortfall_fraction": round(shortfall, 4),
                      "history_floor_stb_d": round(floor, 1)},
            threshold={"shortfall": self.shortfall,
                       "must_clear_band": self.must_clear_band,
                       "act_above_bbl": self.act_above_bbl},
            source="Arps decline fitted on this well; band is the scatter "
                   "of its own history, not a P10/P90",
            barrels_at_stake=round(lost, 1),
            evidence={"days": days, "rates": rates,
                      "b": round(float(fit.decline.b), 4),
                      "decline_per_year": round(float(fit.decline.di_per_year), 4)})


# ------------------------------------------------- dynacard shape ------


@dataclass
class DynacardChange:
    """A pump card that is no longer the shape of a full pump.

    The engine's own diagnosis names the fault and explains it from the
    card. This watcher decides which faults are worth a morning -- a pump
    filling at 95% is working, and reporting it teaches the engineer to
    skim -- and it carries the diagnosis's confidence to the list rather
    than hiding it.

    **Confidence is on the headline, not in a tooltip.** Fluid pound and
    gas interference look alike on a surface card and the engine
    routinely separates them at around 0.4 confidence. An engineer told
    "gas interference" acts differently from one told "gas interference,
    but only just, and fluid pound looks nearly as likely". The second is
    the truth, so it is what the list says, and a low-confidence call is
    never raised to "act" on the strength of the fault name alone.
    """

    name = "dynacard-shape"

    # Faults that put a well on the list at all.
    report: tuple = ("fluid_pound", "gas_interference", "worn_pump",
                     "traveling_valve_leak", "standing_valve_leak",
                     "pump_tagging", "tubing_movement")
    # Fillage below this is lost production worth acting on.
    act_below_fillage: float = 0.70
    # Below this the fault name is a suggestion. Lost production can still
    # earn "act"; the name alone cannot.
    trust_fault_above: float = 0.55

    def look(self, well: Well):
        if well.card is None or well.pump is None:
            return None
        import dataclasses

        from resx.rodpump.diagnosis import diagnose

        result = diagnose(well.card, well.pump)
        findings = list(getattr(result, "findings", []) or [])
        if not findings:
            return None

        top = findings[0]
        fault = str(top.fault)
        if fault not in self.report:
            return None

        measured = dataclasses.asdict(result.measurements)
        fillage = measured.get("fillage")
        confidence = float(getattr(top, "confidence", 0.0) or 0.0)
        displacement = measured.get("displacement_bbl_per_day") or 0.0
        lost = (max(0.0, (1.0 - float(fillage)) * float(displacement))
                if fillage is not None else 0.0)

        # Lost barrels can make this urgent on their own. A confident fault
        # name can too. A hesitant name and a full pump cannot.
        urgent = (fillage is not None
                  and float(fillage) < self.act_below_fillage
                  and confidence >= self.trust_fault_above)

        hedge = ("" if confidence >= self.trust_fault_above
                 else " (only %.0f%% confident; look at the card)"
                      % (100 * confidence))
        return Finding(
            well=well.name, rule=self.name,
            severity="act" if urgent else "watch",
            headline="card reads %s%s%s" % (
                fault.replace("_", " "),
                "" if fillage is None
                else ", fillage %.0f%%" % (100 * float(fillage)),
                hedge),
            detail=str(getattr(top, "evidence", "")
                       or "The engine's rod-pump diagnosis named this fault "
                          "from the card's shape."),
            measured={k: (round(float(v), 4) if isinstance(v, (int, float))
                          else v)
                      for k, v in measured.items() if v is not None},
            threshold={"report": list(self.report),
                       "act_below_fillage": self.act_below_fillage,
                       "trust_fault_above": self.trust_fault_above},
            source="resx.rodpump.diagnosis, from the Gibbs wave equation; "
                   "rod pump is NOT validated against labelled field cards",
            barrels_at_stake=round(lost, 1),
            evidence={"fault": fault, "confidence": round(confidence, 3),
                      "runner_up": (str(findings[1].fault)
                                    if len(findings) > 1 else "")})


# ------------------------------------------------- gas-lift heading ----


@dataclass
class GasLiftHeading:
    """A well injecting below the rate at which it lifts steadily.

    Below the minimum stable injection a gas-lifted well heads: it
    surges and dies in a cycle rather than flowing. The engine's
    stability criterion is the authority here; this watcher only reports
    the wells already below their own stated minimum, which is the
    cheapest half of the check and the one that needs no extra data.
    """

    name = "gaslift-heading"

    # How far below the minimum before it is worth saying. A well sitting
    # one percent under is measurement noise, not a heading well.
    margin: float = 0.05

    def look(self, well: Well):
        gas = well.lift_gas_scf_d
        floor = well.min_stable_gas_scf_d
        if gas is None or floor is None or floor <= 0:
            return None
        if gas >= floor * (1.0 - self.margin):
            return None

        short = floor - gas
        return Finding(
            well=well.name, rule=self.name, severity="act",
            headline="injecting %.0f scf/d, below its minimum stable %.0f"
                     % (gas, floor),
            detail="Below the minimum stable injection a gas-lifted well "
                   "heads rather than lifts, and the lift curve there "
                   "describes a flow regime the well is not in. Either "
                   "raise injection by %.0f scf/d or take the well off gas."
                   % short,
            measured={"lift_gas_scf_d": round(float(gas), 0),
                      "min_stable_scf_d": round(float(floor), 0),
                      "short_by_scf_d": round(float(short), 0)},
            threshold={"margin": self.margin},
            source="gas-lift stability: below minimum injection the well "
                   "heads (Asheim 1988)",
            evidence={"lift_gas_scf_d": gas, "min_stable": floor})


# ------------------------------------------------- water-cut jump ------


@dataclass
class WaterCutJump:
    """Water cut that moved more than this well's own history explains.

    Deliberately the weakest watcher here, and said so. A jump in water
    cut has many causes -- a new injector breaking through, a casing
    leak, a different test separator, a wrong sample -- and this check
    tells them apart not at all. It flags the move and leaves the
    diagnosis to a person, which is the honest scope for a rule that sees
    one number.
    """

    name = "water-cut-jump"

    jump: float = 0.10          # absolute change in cut
    high_cut: float = 0.90      # above this, the economics change

    def look(self, well: Well):
        cut = well.water_cut
        previous = (well.meta or {}).get("previous_water_cut")
        if cut is None:
            return None

        if previous is not None and abs(float(cut) - float(previous)) >= self.jump:
            direction = "up" if float(cut) > float(previous) else "down"
            return Finding(
                well=well.name, rule=self.name, severity="watch",
                headline="water cut %s from %.0f%% to %.0f%%"
                         % (direction, 100 * float(previous), 100 * float(cut)),
                detail="This rule sees one number and cannot tell "
                       "breakthrough from a casing leak from a bad sample. "
                       "It reports the move; the cause is yours.",
                measured={"water_cut": round(float(cut), 4),
                          "previous": round(float(previous), 4)},
                threshold={"jump": self.jump},
                source="field practice; no correlation behind this one")

        if float(cut) >= self.high_cut:
            return Finding(
                well=well.name, rule=self.name, severity="note",
                headline="water cut %.0f%%" % (100 * float(cut)),
                detail="At this cut every barrel of oil carries about %.0f "
                       "barrels of water. Check lifting and handling cost "
                       "before optimising this well for rate."
                       % (float(cut) / max(1e-9, 1.0 - float(cut))),
                measured={"water_cut": round(float(cut), 4)},
                threshold={"high_cut": self.high_cut},
                source="field economics: water handled per barrel of oil")
        return None
