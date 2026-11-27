"""The engine, as tools an agent may call.

Seven tools, chosen because each answers a question an engineer actually
asks and each is backed by something in the engine that has tests behind
it. Nothing here computes physics: every handler marshals arguments, calls
the engine, and reports what came back together with whatever the engine
said about its own limits.

Two conventions run through all of them.

**Field units at the boundary.** The engine works in field units
internally, so the tool surface does too, and every schema states the unit
in the property description. A tool that accepted "pressure" without
saying which unit would be the single most likely source of a wrong answer
on this whole surface -- a ksc figure read as psia is out by a factor of
fourteen, and the result looks entirely plausible.

**The engine's own caveats are the tool's output.** Where a module returns
notes -- a correlation outside its range, a test with too little drawdown,
a water analysis it was never given -- those notes are passed through
rather than summarised away. They are usually the most useful part of the
answer and they are what stops an agent presenting a number with more
confidence than it has.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import time

from resx.sim.actions import (
    MEASURED,
    MIN_ACTIONS_FOR_A_RATIO,
    Action,
    Measurement,
    Scorecard,
    Window,
)
from resx.sim.decline import ArpsDecline, fit_arps
from resx.sim.fluids import GasProperties, LiquidProperties
from resx.sim.transient import (GasLine, SurgeLine, pipe_period_s,
                                      simulate_gas_transient,
                                      simulate_valve_closure)
from resx.sim.gaslift import GasLiftWell, allocate, study
from resx.sim.integrity import assess, scale_inputs
from resx.sim.dataquality import check
from resx.sim.wells import (BEGGS_BRILL, HAGEDORN_BROWN,
                                  CompositeIPR, FetkovichIPR,
                                  ProductionStream, ProductivityIndexIPR,
                                  Tubing, VogelIPR, nodal_analysis,
                                  pressure_traverse)

from .registry import Refusal, Registry, Tool

# ----------------------------------------------------------------- helpers --

PRESSURE = {"type": "number", "description": "psia (absolute, not gauge)"}
DEPTH = {"type": "number", "description": "feet"}
TEMPERATURE = {"type": "number", "description": "degrees Fahrenheit"}


def _gas(args: dict) -> GasProperties:
    return GasProperties(
        gravity=float(args.get("gas_gravity", 0.65)),
        temperature_r=float(args.get("temperature_f", 100.0)) + 459.67,
        y_co2=float(args.get("co2_fraction", 0.0)),
        y_h2s=float(args.get("h2s_fraction", 0.0)),
        y_n2=float(args.get("n2_fraction", 0.0)),
    )


def _require(args: dict, *names):
    missing = [n for n in names if args.get(n) is None]
    if missing:
        raise ValueError("missing required argument(s): %s" % ", ".join(missing))


def _correlation(args: dict) -> str:
    """Resolve the correlation name, and say when the default is a poor fit.

    The default is Beggs-Brill, which is the right general choice and the
    wrong one for a vertical dry gas well: on 150 measured gradient surveys
    it gave 13.0% median absolute error against Hagedorn-Brown's 3.9%. The
    engine does not silently switch, so the tool flags it instead.
    """
    name = str(args.get("correlation", BEGGS_BRILL)).lower()
    if name not in (BEGGS_BRILL, HAGEDORN_BROWN):
        raise ValueError("correlation must be %r or %r, got %r"
                         % (BEGGS_BRILL, HAGEDORN_BROWN, name))
    return name


# ------------------------------------------------------------ well traverse --

TRAVERSE_SCHEMA = {
    "type": "object",
    "properties": {
        "depth_ft": DEPTH,
        "tubing_id_in": {"type": "number", "description": "tubing inner diameter, inches"},
        "wellhead_pressure_psia": PRESSURE,
        "gas_rate_scf_d": {"type": "number", "description": "gas rate, scf/day"},
        "oil_rate_stb_d": {"type": "number", "description": "oil rate, stb/day"},
        "water_rate_stb_d": {"type": "number", "description": "water rate, stb/day"},
        "gas_gravity": {"type": "number", "default": 0.65,
                        "description": "air = 1.0"},
        "api_gravity": {"type": "number", "default": 35.0,
                        "description": "oil API gravity"},
        "wellhead_temperature_f": TEMPERATURE,
        "bottomhole_temperature_f": TEMPERATURE,
        "inclination_deg": {"type": "number", "default": 90.0,
                            "description": "from horizontal; 90 is vertical"},
        "correlation": {"type": "string", "enum": [BEGGS_BRILL, HAGEDORN_BROWN],
                        "default": BEGGS_BRILL,
                        "description": "Beggs-Brill unless asked otherwise"},
    },
    "required": ["depth_ft", "tubing_id_in", "wellhead_pressure_psia"],
}


def traverse(args: dict) -> dict:
    _require(args, "depth_ft", "tubing_id_in", "wellhead_pressure_psia")
    correlation = _correlation(args)
    tubing = Tubing(
        depth_ft=float(args["depth_ft"]),
        inner_diameter_in=float(args["tubing_id_in"]),
        inclination_deg=float(args.get("inclination_deg", 90.0)),
        wellhead_temperature_f=float(args.get("wellhead_temperature_f", 100.0)),
        bottomhole_temperature_f=float(args.get("bottomhole_temperature_f", 180.0)),
    )
    stream = ProductionStream(
        oil_rate_stb_d=float(args.get("oil_rate_stb_d", 0.0)),
        water_rate_stb_d=float(args.get("water_rate_stb_d", 0.0)),
        gas_rate_scf_d=float(args.get("gas_rate_scf_d", 0.0)),
        oil=LiquidProperties(api_gravity=float(args.get("api_gravity", 35.0))),
        gas=_gas(args),
    )
    if (stream.liquid_rate_stb_d <= 0.0 and stream.gas_rate_scf_d <= 0.0):
        raise Refusal(
            "the well is producing nothing -- give a gas rate, an oil rate "
            "or a water rate. A traverse at zero flow is the static "
            "gradient, which is a different calculation.")

    result = pressure_traverse(float(args["wellhead_pressure_psia"]),
                               stream, tubing, correlation=correlation)

    notes = []
    if correlation == BEGGS_BRILL and stream.liquid_rate_stb_d == 0.0:
        notes.append(
            "this is a dry gas well on Beggs-Brill, which was developed on "
            "an inclined air-water loop. On 150 measured gradient surveys "
            "Hagedorn-Brown gave 3.9% median absolute error against "
            "Beggs-Brill's 13.0% for this well type -- consider "
            "correlation='hagedorn_brown'.")
    notes.append(
        "gravity accounts for %.0f%% of the pressure drop and friction "
        "%.0f%%" % (result.elevation_fraction * 100.0,
                    result.friction_fraction * 100.0))

    return {
        "summary": ("Bottomhole pressure %.1f psia at %.0f ft, from %.1f psia "
                    "at the wellhead (%s)."
                    % (result.bottomhole_pressure_psia, tubing.depth_ft,
                       result.wellhead_pressure_psia, correlation)),
        "outputs": {
            "bottomhole_pressure_psia": result.bottomhole_pressure_psia,
            "elevation_fraction": result.elevation_fraction,
            "friction_fraction": result.friction_fraction,
            "depths_ft": list(result.depths_ft),
            "pressures_psia": list(result.pressures_psia),
            "flow_regimes": list(result.regimes),
        },
        "notes": notes,
        "correlations": [correlation, "Dranchuk-Abou-Kassem Z",
                         "Sutton pseudo-criticals"],
    }


# ----------------------------------------------------------------- nodal --

NODAL_SCHEMA = {
    "type": "object",
    "properties": {
        "reservoir_pressure_psia": PRESSURE,
        "max_rate_stb_d": {"type": "number",
                           "description": "absolute open flow, stb/day (Vogel)"},
        "productivity_index": {"type": "number",
                               "description": "stb/day/psi (straight-line IPR, alternative to max_rate_stb_d)"},
        "depth_ft": DEPTH,
        "tubing_id_in": {"type": "number", "description": "inches"},
        "wellhead_pressure_psia": PRESSURE,
        "gas_oil_ratio_scf_stb": {"type": "number", "description": "scf/stb"},
        "water_cut": {"type": "number", "default": 0.0,
                      "description": "fraction, 0 to 1"},
        "api_gravity": {"type": "number", "default": 35.0},
        "gas_gravity": {"type": "number", "default": 0.65},
        "correlation": {"type": "string", "enum": [BEGGS_BRILL, HAGEDORN_BROWN]},
    },
    "required": ["reservoir_pressure_psia", "depth_ft", "tubing_id_in",
                 "wellhead_pressure_psia"],
}


def nodal(args: dict) -> dict:
    _require(args, "reservoir_pressure_psia", "depth_ft", "tubing_id_in",
             "wellhead_pressure_psia")
    reservoir = float(args["reservoir_pressure_psia"])

    if args.get("productivity_index") is not None:
        ipr = ProductivityIndexIPR(
            reservoir_pressure_psia=reservoir,
            productivity_index=float(args["productivity_index"]))
    elif args.get("max_rate_stb_d") is not None:
        ipr = VogelIPR(reservoir_pressure_psia=reservoir,
                       max_rate=float(args["max_rate_stb_d"]))
    else:
        raise Refusal(
            "an inflow curve needs either max_rate_stb_d (Vogel) or "
            "productivity_index (straight line). Without one of them there "
            "is no inflow relation and nothing to intersect the tubing "
            "curve with.")

    result = nodal_analysis(
        ipr=ipr,
        tubing=Tubing(depth_ft=float(args["depth_ft"]),
                      inner_diameter_in=float(args["tubing_id_in"])),
        wellhead_pressure_psia=float(args["wellhead_pressure_psia"]),
        gas_oil_ratio_scf_stb=float(args.get("gas_oil_ratio_scf_stb", 0.0)),
        water_cut=float(args.get("water_cut", 0.0)),
        oil=LiquidProperties(api_gravity=float(args.get("api_gravity", 35.0))),
        gas=_gas(args),
        correlation=_correlation(args),
    )

    if not result.converged:
        raise Refusal(
            "the inflow and tubing curves do not intersect over the rate "
            "range searched, so this well has no operating point under these "
            "conditions. That is usually a real result -- the well is dead "
            "at this wellhead pressure -- rather than a numerical failure. "
            + "; ".join(result.notes))

    notes = list(result.notes)
    notes.append(
        "the traverse underlying this is validated to 2.9% median absolute "
        "error on 150 measured gradient surveys; the intersection itself -- "
        "predicting the rate -- is NOT validated, because that needs a well "
        "where inflow and outflow were measured together.")

    return {
        "summary": ("Operating point %.0f stb/d liquid (%.0f stb/d oil) at "
                    "%.1f psia bottomhole."
                    % (result.liquid_rate_stb_d, result.oil_rate_stb_d,
                       result.bottomhole_pressure_psia)),
        "outputs": {
            "liquid_rate_stb_d": result.liquid_rate_stb_d,
            "oil_rate_stb_d": result.oil_rate_stb_d,
            "bottomhole_pressure_psia": result.bottomhole_pressure_psia,
            "converged": result.converged,
        },
        "notes": notes,
        "envelopes": ["nodal intersection is verified, not validated"],
    }


# ------------------------------------------------------------- gas lift --

ALLOCATE_SCHEMA = {
    "type": "object",
    "properties": {
        "wells": {
            "type": "array",
            "description": "one entry per well, each with its lift tests",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "tests": {
                        "type": "array",
                        "description": "at least 4 [injection_rate, oil_rate] pairs",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                    "q_min": {"type": "number",
                              "description": "minimum stable injection; below it the well heads"},
                    "q_max": {"type": "number"},
                    "current": {"type": "number",
                                "description": "injection today, for the gain comparison"},
                },
                "required": ["name", "tests"],
            },
        },
        "gas_available": {"type": "number",
                          "description": "total lift gas to share out, same units as the tests"},
        "step": {"type": "number", "default": 250.0,
                 "description": "allocation increment"},
        "oil_price": {"type": "number", "default": 1.0},
        "gas_price": {"type": "number",
                      "description": "same value units as oil_price; non-zero maximises value rather than volume"},
    },
    "required": ["wells", "gas_available"],
}


def gas_lift_allocate(args: dict) -> dict:
    _require(args, "wells", "gas_available")
    raw = args["wells"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("wells must be a non-empty array")

    wells = []
    for entry in raw:
        tests = [(float(a), float(b)) for a, b in entry.get("tests", [])]
        if len(tests) < 4:
            raise Refusal(
                "%s has %d lift tests. Fitting the four-coefficient response "
                "curve needs at least 4; fewer is not a loose fit but an "
                "underdetermined system that returns a confident meaningless "
                "answer." % (entry.get("name", "?"), len(tests)))
        wells.append(GasLiftWell(
            name=str(entry["name"]), tests=tests,
            q_min=float(entry.get("q_min", 0.0)),
            q_max=float(entry.get("q_max", 30000.0)),
            current=(float(entry["current"])
                     if entry.get("current") is not None else None)))

    result = allocate(wells, float(args["gas_available"]),
                      step=float(args.get("step", 250.0)),
                      oil_price=float(args.get("oil_price", 1.0)),
                      gas_price=float(args.get("gas_price", 0.0)))

    notes = list(result.notes)
    notes.append(
        "the shadow price is the marginal oil per unit of lift gas at the "
        "optimum: every well receiving gas shares it. It is what another "
        "unit of compression is worth.")
    if not result.exactly_optimal:
        notes.append(
            "at least one response curve is not concave, so greedy "
            "allocation is a strong heuristic here rather than provably "
            "optimal.")

    return {
        "summary": ("Allocated %.0f of %.0f available gas across %d wells for "
                    "%.1f total oil (%+.1f against current). Shadow price "
                    "%.5f oil per unit gas."
                    % (result.gas_used, result.gas_available,
                       len(result.wells), result.total_oil, result.oil_gain,
                       result.shadow_price)),
        "outputs": {
            "shadow_price": result.shadow_price,
            "total_oil": result.total_oil,
            "oil_gain": result.oil_gain,
            "gas_used": result.gas_used,
            "gas_unused": result.gas_unused,
            "exactly_optimal": result.exactly_optimal,
            "wells": [{"name": w.name, "injection": w.injection,
                       "oil": w.oil,
                       "injection_change": w.injection_change,
                       "oil_change": w.oil_change,
                       "warnings": list(w.warnings)}
                      for w in result.wells],
        },
        "notes": notes,
        "correlations": ["Alarcon gas-lift response form",
                         "greedy allocation to the equal-slope condition"],
        "envelopes": ["gas-lift optimisation is not validated: no open "
                      "lift-test data exists to validate it against"],
    }


# -------------------------------------------------------------- decline --

DECLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "days": {"type": "array", "items": {"type": "number"},
                 "description": "days since first production"},
        "rates": {"type": "array", "items": {"type": "number"},
                  "description": "production rate at each day, any consistent unit"},
        "terminal_decline_per_year": {"type": "number", "default": 0.05,
                                      "description": "switch to exponential below this"},
        "abandonment_rate": {"type": "number",
                             "description": "stop EUR integration here"},
    },
    "required": ["days", "rates"],
}


def decline(args: dict) -> dict:
    _require(args, "days", "rates")
    days = [float(d) for d in args["days"]]
    rates = [float(r) for r in args["rates"]]
    if len(days) != len(rates):
        raise ValueError("days and rates must be the same length, got %d and %d"
                         % (len(days), len(rates)))

    try:
        fit = fit_arps(days, rates,
                       d_min_per_year=float(args.get("terminal_decline_per_year", 0.05)),
                       q_abandon=float(args.get("abandonment_rate", 0.0)))
    except ValueError as exc:
        raise Refusal(
            "this history cannot be fitted with Arps: %s. A flat or rising "
            "history is not a decline curve, and forcing one would produce a "
            "forecast with nothing behind it." % exc)

    notes = list(fit.notes)
    notes.append(
        "b = %.2f over the range %.2f to %.2f. The EUR spread of %.0f%% "
        "comes from that range, not from a confidence interval on the data."
        % (fit.decline.b, fit.b_low, fit.b_high,
           fit.eur_spread_fraction * 100.0))

    return {
        "summary": ("Arps fit: qi %.1f, Di %.4f/yr, b %.2f. EUR %.0f (%.0f to "
                    "%.0f), from %d points."
                    % (fit.decline.qi, fit.decline.di_per_year, fit.decline.b,
                       fit.eur, fit.eur_low, fit.eur_high, fit.points_used)),
        "outputs": {
            "qi": fit.decline.qi,
            "di_per_year": fit.decline.di_per_year,
            "b": fit.decline.b,
            "b_low": fit.b_low, "b_high": fit.b_high,
            "eur": fit.eur, "eur_low": fit.eur_low, "eur_high": fit.eur_high,
            "eur_spread_fraction": fit.eur_spread_fraction,
            "rms_log_residual": fit.rms_log_residual,
            "points_used": fit.points_used,
        },
        "notes": notes,
        "correlations": ["Arps (1945)"],
    }


# --------------------------------------------------------- data quality --

QUALITY_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "object",
            "description": "tag name to its series of values, newest last",
            "additionalProperties": {"type": "array", "items": {"type": "number"}},
        },
        "kinds": {
            "type": "object",
            "description": "optional tag name to physical kind, e.g. pressure, rate, temperature",
            "additionalProperties": {"type": "string"},
        },
    },
    "required": ["tags"],
}


def data_quality(args: dict) -> dict:
    _require(args, "tags")
    tags = args["tags"]
    if not isinstance(tags, dict) or not tags:
        raise ValueError("tags must be a non-empty object of name to series")
    series = {str(k): [float(v) for v in vals] for k, vals in tags.items()}

    report = check(series, kinds=args.get("kinds") or None)

    # `blocked` is the list of unusable tags and `may_fit` the gate. One red
    # tag stops the lot, which is the difference between a quality report
    # and a quality gate -- a report everyone may override gets switched
    # off, so the boolean an agent reads is `may_fit`.
    notes = [tag.describe() for tag in report.tags if not tag.usable]
    if report.may_fit:
        notes.append("no blocking data-quality problem found")
    else:
        notes.append(
            "do not calibrate or optimise on this data until the tags above "
            "are resolved. Fitting a well model to a latched instrument "
            "anchors it to a number the process never had.")

    return {
        "summary": report.summary(),
        "outputs": {
            "may_fit": report.may_fit,
            "blocked_tags": [tag.tag for tag in report.blocked],
            "tags": [{"tag": tag.tag,
                      "kind": tag.kind,
                      "usable": tag.usable,
                      "severity": tag.severity,
                      "samples": tag.samples,
                      "finite": tag.finite,
                      "coverage": tag.coverage,
                      "findings": [{"code": f.code, "severity": f.severity,
                                    "detail": f.detail, "samples": f.samples}
                                   for f in tag.findings]}
                     for tag in report.tags],
        },
        "notes": notes,
        "correlations": ["frozen-tag detection against each tag's own "
                         "typical run length"],
    }


# ------------------------------------------------------------- integrity --

INTEGRITY_SCHEMA = {
    "type": "object",
    "properties": {
        "depths_ft": {"type": "array", "items": {"type": "number"}},
        "temperatures_f": {"type": "array", "items": {"type": "number"}},
        "pressures_psia": {"type": "array", "items": {"type": "number"}},
        "co2_fraction": {"type": "number", "description": "mole fraction"},
        "water_cut": {"type": "number", "description": "fraction, 0 to 1"},
        "velocity_ft_s": {"type": "number"},
        "h2s_fraction": {"type": "number", "description": "mole fraction"},
    },
    "required": ["depths_ft", "temperatures_f", "pressures_psia",
                 "co2_fraction", "water_cut"],
}


def integrity(args: dict) -> dict:
    _require(args, "depths_ft", "temperatures_f", "pressures_psia",
             "co2_fraction", "water_cut")
    report = assess(
        [float(d) for d in args["depths_ft"]],
        [float(t) for t in args["temperatures_f"]],
        [float(p) for p in args["pressures_psia"]],
        co2_fraction=float(args["co2_fraction"]),
        water_cut=float(args["water_cut"]),
        velocity_ft_s=float(args.get("velocity_ft_s", 0.0)),
        h2s_fraction=float(args.get("h2s_fraction", 0.0)),
    )

    if not report.usable:
        raise Refusal(report.describe())

    worst = report.worst
    return {
        "summary": report.describe(),
        "outputs": {
            "worst_depth_ft": worst.depth_ft,
            "worst_temperature_f": worst.temperature_f,
            "worst_rate_mm_yr": worst.rate_mm_yr,
            "worst_rate_mpy": worst.rate_mpy,
            "co2_partial_bar": worst.co2_partial_bar,
            "film_factor": worst.film_factor,
            "oil_wetted_throughout": report.oil_wetted_throughout,
            "basis": worst.basis,
        },
        "notes": list(report.notes),
        "correlations": ["de Waard & Milliams (1991) with siderite film"],
        "envelopes": ["an upper bound for ranking and siting inspections, "
                      "never a remaining-life figure; never validated "
                      "against a caliper log or a coupon"],
    }


# --------------------------------------------------- what it will not do --

SCALE_SCHEMA = {"type": "object", "properties": {}}


def scale_prediction(_args: dict) -> dict:
    """Deliberately refuses, and says what it would need.

    Present as a tool because an agent asked about scale will otherwise
    reason its way to an answer from nothing. A tool that refuses in the
    agent's own vocabulary is a stronger guard than the absence of a tool.
    """
    raise Refusal(
        "scale saturation is not implemented, and deliberately so. Calcite "
        "and barite indices need a water analysis -- %s -- and no archive "
        "this engine reads carries one. A saturation index computed from "
        "assumed chemistry is a number about the assumption. Ask the "
        "operator for these values." % "; ".join(scale_inputs()))


# ------------------------------------------------- what it actually did --

MEASURE_SCHEMA = {
    "type": "object",
    "properties": {
        "well": {"type": "string"},
        "change": {"type": "string",
                   "description": "what was done, in words"},
        "forecast_gain": {
            "type": "number",
            "description": "what the optimiser expected, per producing day"},
        "approved_by": {
            "type": "string",
            "description": "the engineer who approved it. Required, and a "
                           "person rather than a role: a record saying "
                           "'approved' without saying by whom cannot answer "
                           "the question an audit asks of one."},
        "before": {
            "type": "object",
            "description": "the window before the change",
            "properties": {
                "days": {"type": "number"},
                "total_volume": {"type": "number"},
                "days_on_production": {
                    "type": "number",
                    "description": "separates a real gain from a well that "
                                   "was simply up more"},
            },
            "required": ["days", "total_volume"],
        },
        "after": {
            "type": "object",
            "description": "the window after it",
            "properties": {
                "days": {"type": "number"},
                "total_volume": {"type": "number"},
                "days_on_production": {"type": "number"},
            },
            "required": ["days", "total_volume"],
        },
        "decline": {
            "type": "object",
            "description": "the well's own fitted decline, as returned by "
                           "decline_curve_fit. Without it the baseline is "
                           "held flat, which biases the answer in a "
                           "direction that depends on the well.",
            "properties": {
                "qi": {"type": "number"},
                "di_per_year": {"type": "number"},
                "b": {"type": "number"},
            },
        },
        "other_actions_on_this_well": {
            "type": "array", "items": {"type": "string"},
            "description": "ids of any other change made to this well in "
                           "the same window",
        },
    },
    "required": ["well", "forecast_gain", "approved_by", "before", "after"],
}


def _window(raw, which: str) -> Window:
    if not isinstance(raw, dict):
        raise ValueError("%s must be an object with days and total_volume"
                         % which)
    return Window(days=float(raw.get("days", 0.0)),
                  total_volume=float(raw.get("total_volume", 0.0)),
                  days_on_production=float(raw.get("days_on_production", 0.0)))


def measure_recommendation(args: dict) -> dict:
    _require(args, "well", "forecast_gain", "approved_by", "before", "after")

    action = Action(action_id=str(args.get("action_id", "measured")),
                    well=str(args["well"]),
                    change=str(args.get("change", "")),
                    forecast_gain=float(args["forecast_gain"]),
                    proposed_by="optimiser")
    try:
        action.approve(by=str(args["approved_by"])).execute()
    except ValueError as exc:
        raise Refusal(str(exc))

    decline = None
    raw = args.get("decline")
    if isinstance(raw, dict) and raw.get("qi"):
        decline = ArpsDecline(qi=float(raw["qi"]),
                              di_per_year=float(raw.get("di_per_year", 0.0)),
                              b=float(raw.get("b", 0.0)))

    # Only their existence matters here, not their contents: the rule is
    # that a second change to the same well in the same window makes
    # neither separately creditable.
    others = [Action(action_id=str(other), well=str(args["well"]),
                     change="", forecast_gain=0.0)
              for other in (args.get("other_actions_on_this_well") or [])]

    measurement = action.measure(_window(args["before"], "before"),
                                 _window(args["after"], "after"),
                                 decline=decline,
                                 other_actions_in_window=others)

    if not measurement.usable:
        raise Refusal(measurement.describe())

    return {
        "summary": ("%s: forecast %+.1f, realised %+.1f -- %.0f%% of "
                    "forecast."
                    % (action.well, measurement.forecast_gain,
                       measurement.realised_gain,
                       measurement.realised_fraction * 100.0)),
        "outputs": {
            "forecast_gain": measurement.forecast_gain,
            "realised_gain": measurement.realised_gain,
            "realised_fraction": measurement.realised_fraction,
            "baseline_rate": measurement.baseline_rate,
            "expected_rate_without_action":
                measurement.expected_rate_without_action,
            "actual_rate": measurement.actual_rate,
            "approved_by": action.decided_by,
            "basis": measurement.basis,
        },
        "notes": list(measurement.notes),
        "correlations": (["baseline carried forward along the well's own "
                          "Arps decline"] if decline else
                         ["baseline held flat -- no decline curve supplied"]),
        "envelopes": [measurement.basis],
    }


SCORECARD_SCHEMA = {
    "type": "object",
    "properties": {
        "measured": {
            "type": "array",
            "description": "one entry per measured action",
            "items": {
                "type": "object",
                "properties": {
                    "well": {"type": "string"},
                    "forecast_gain": {"type": "number"},
                    "realised_gain": {"type": "number"},
                },
                "required": ["forecast_gain", "realised_gain"],
            },
        },
        "not_measurable": {
            "type": "integer",
            "description": "actions that could not be scored, counted so "
                           "they cannot be quietly dropped"},
        "rejected": {
            "type": "integer",
            "description": "proposals an engineer declined"},
    },
    "required": ["measured"],
}


def recommendation_scorecard(args: dict) -> dict:
    """Field arithmetic over measurements the caller already took.

    This does not re-measure anything. Each realised gain was computed by
    `measure_recommendation`, with its own decline correction and its own
    refusals; what is added here is the field total and the one rule that
    only makes sense across actions -- that too few of them is not a track
    record.
    """
    _require(args, "measured")
    entries = args["measured"]
    if not isinstance(entries, list):
        raise ValueError("measured must be an array")
    if not entries:
        raise Refusal("no measured actions were supplied, so there is "
                      "nothing to score.")

    card = Scorecard()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError("entry %d is not an object" % (index + 1))
        action = Action(action_id="A-%d" % (index + 1),
                        well=str(entry.get("well", "W-%d" % (index + 1))),
                        change="",
                        forecast_gain=float(entry["forecast_gain"]),
                        proposed_by="optimiser")
        action.approve(by="recorded").execute()
        action.measurement = Measurement(
            forecast_gain=float(entry["forecast_gain"]),
            realised_gain=float(entry["realised_gain"]),
            baseline_rate=0.0, expected_rate_without_action=0.0,
            actual_rate=0.0)
        action.state = MEASURED
        card.actions.append(action)

    # Counted rather than described, because the only thing the field
    # arithmetic needs from them is that they existed.
    for index in range(int(args.get("not_measurable") or 0)):
        blocked = Action(action_id="unmeasurable-%d" % index, well="-",
                         change="", forecast_gain=0.0)
        blocked.approve(by="recorded").execute()
        blocked.measurement = Measurement(
            forecast_gain=0.0, realised_gain=0.0, baseline_rate=0.0,
            expected_rate_without_action=0.0, actual_rate=0.0,
            usable=False,
            notes=["reported as not measurable by the caller"])
        card.actions.append(blocked)

    for index in range(int(args.get("rejected") or 0)):
        card.actions.append(
            Action(action_id="R-%d" % index, well="-", change="",
                   forecast_gain=0.0).reject(by="recorded"))

    fraction = card.realised_fraction()
    measured = [a for a in card.actions
                if a.measurement is not None and a.measurement.usable]

    notes = []
    if fraction is None:
        notes.append(
            "no field ratio is reported: there are %d measured actions, and "
            "fewer than %d is a story about individual wells rather than a "
            "track record -- it would be quoted as one."
            % (len(measured), MIN_ACTIONS_FOR_A_RATIO))
    else:
        notes.append(
            "losses are inside this total rather than excluded as outliers: "
            "%d of %d actions lost production against the well's own "
            "decline." % (card.losses, len(measured)))
    if card.rejected:
        notes.append(
            "%d of %d proposals were rejected by an engineer. How often "
            "that happens is a measure of the optimiser, which is why "
            "rejections are kept." % (card.rejected, card.proposed))

    summary = (("%.0f%% of forecast realised across %d measured actions"
                % (fraction * 100.0, len(measured))) if fraction is not None
               else ("%d measured actions -- too few for a field ratio"
                     % len(measured)))

    return {
        "summary": summary,
        "outputs": {
            "proposed": card.proposed,
            "approved": card.approved,
            "rejected": card.rejected,
            "approval_rate": card.approval_rate,
            "measured": len(measured),
            "not_measurable": len(card.actions) - len(measured)
                              - card.rejected,
            "total_forecast": card.total_forecast,
            "total_realised": card.total_realised,
            "realised_fraction": fraction,
            "losses": card.losses,
        },
        "notes": notes,
        "envelopes": ["association rather than causation: these wells did "
                      "better after the changes, which is not the same as "
                      "better because of them. Only a comparable well left "
                      "alone would support the stronger word."],
    }


# --------------------------------------------------- the reservoir itself --

RESERVOIR_SCHEMA = {
    "type": "object",
    "properties": {
        "deck": {
            "type": "string",
            "description": "path to an Eclipse-format .DATA deck with a "
                           "corner-point grid"},
        "approved_by": {
            "type": "string",
            "description": "the engineer approving the compute spend. "
                           "Required: a reservoir run is minutes to hours, "
                           "not milliseconds, and launching one is a "
                           "decision rather than a query."},
        "minutes_budget": {
            "type": "number",
            "description": "how long the run may take before it is killed. "
                           "A 9,000-cell benchmark takes about a minute "
                           "here; a 44,000-cell field model took 259 s in "
                           "the simulator's own published benchmark."},
        "out_dir": {
            "type": "string",
            "description": "where to write the results; defaults to a "
                           "temporary directory"},
    },
    "required": ["deck", "approved_by", "minutes_budget"],
}

# A reservoir run is the one tool on this surface that cannot answer inside
# a request. The others are milliseconds; this is minutes at best. So it
# needs both an approval and a budget, which is also what the product
# requirement says about launching runs above a compute budget.
MAX_MINUTES_BUDGET = 240.0


def reservoir_simulate(args: dict) -> dict:
    """Run a reservoir deck through JutulDarcy, in a subprocess.

    Refuses rather than fails where it cannot work, and the commonest such
    place is the deployed web application: JutulDarcy needs a 1.8 GB Julia
    depot and a ten-minute first-run install, so a serverless function
    cannot host it at all. Saying that plainly is more useful than a
    timeout.
    """
    _require(args, "deck", "approved_by", "minutes_budget")

    if not str(args["approved_by"]).strip():
        raise Refusal(
            "a reservoir run needs a named engineer's approval. It costs "
            "minutes to hours of compute rather than milliseconds, so "
            "launching one is a decision, and a decision nobody signed "
            "cannot answer the question an audit asks of it.")

    budget = float(args["minutes_budget"])
    if budget <= 0.0 or budget > MAX_MINUTES_BUDGET:
        raise Refusal(
            "the compute budget must be between 0 and %.0f minutes, got "
            "%.1f. An unbounded reservoir run is how someone's cluster "
            "disappears for a weekend."
            % (MAX_MINUTES_BUDGET, budget))

    if importlib.util.find_spec("jutuldarcy") is None:
        raise Refusal(
            "JutulDarcy is not installed in this deployment, and on a "
            "serverless host it cannot be: it needs a 1.8 GB Julia depot "
            "and a first-run install that took 639 s when measured. "
            "Reservoir simulation is a self-hosted capability -- an edge "
            "box or an on-premise server -- and this tool works there. "
            "Nothing is wrong with the request.")


    deck = str(args["deck"])
    if not os.path.isfile(deck):
        raise Refusal(
            "no deck at %s. This needs an Eclipse-format .DATA file with a "
            "corner-point grid; the simulator also ships SPE1, SPE9, EGG, "
            "OLYMPUS and NORNE as downloadable benchmarks." % deck)

    from resx.reservoir.jutul import simulate

    out_dir = args.get("out_dir") or tempfile.mkdtemp(prefix="resx-res-")
    try:
        run = simulate(deck, out_dir, timeout=budget * 60.0)
    except subprocess.TimeoutExpired:
        raise Refusal(
            "the run exceeded its %.0f-minute budget and was stopped. That "
            "is the budget working rather than the simulator failing; a "
            "larger model needs a larger budget, and the published "
            "benchmark for a 44,000-cell field is 259 s serial."
            % budget)
    except RuntimeError as exc:
        raise Refusal(str(exc))

    curves = run.field_curves
    summary = ["%d steps over %.0f days, %d wells, %d cells"
               % (run.steps, float(run.days[-1]) if run.steps else 0.0,
                  len(run.wells), run.cells)]
    outputs = {
        "steps": run.steps,
        "days": float(run.days[-1]) if run.steps else 0.0,
        "wells": run.wells,
        "cells": run.cells,
        "output_dir": str(out_dir),
        "solve_seconds": run.meta.get("solve_seconds"),
    }
    for key in ("FOPT", "FGPT", "FWPT", "FOPR", "FGPR", "FPR"):
        if key in curves:
            outputs[key] = float(curves[key][-1])
    if "FOPT" in outputs:
        summary.append("cumulative oil %.0f, field pressure %.0f psia at the "
                       "end" % (outputs["FOPT"], outputs.get("FPR", 0.0)))

    return {
        "summary": " -- ".join(summary),
        "outputs": outputs,
        "notes": list(run.corrections) + [
            "approved by %s against a %.0f-minute budget"
            % (args["approved_by"], budget),
            "the full result is on disk at %s: per-step field and well "
            "curves, and per-cell pressure, saturations and Rs" % out_dir],
        "correlations": ["JutulDarcy (SINTEF, MIT) black-oil / compositional "
                         "finite-volume solver"],
        "envelopes": [
            "verification only: the simulator's authors report matching "
            "AD-GPRS and MRST, which is code-to-code comparison and so says "
            "they share assumptions. Whether it describes a particular "
            "reservoir is a question only measured field data answers."],
    }


# -------------------------------------------- what compression is worth --

STUDY_SCHEMA = {
    "type": "object",
    "properties": {
        "wells": ALLOCATE_SCHEMA["properties"]["wells"],
        "gas_from": {"type": "number",
                     "description": "lowest total lift gas to try"},
        "gas_to": {"type": "number",
                   "description": "highest total lift gas to try"},
        "scenarios": {"type": "integer", "default": 25,
                      "description": "how many points across that range; "
                                     "every one is a full allocation, "
                                     "nothing is interpolated"},
        "gas_price": {
            "type": "number", "default": 0.0,
            "description": "in the same value units as oil_price. Without "
                           "it the objective is volume, and 'is more gas "
                           "worth buying' is a question that has not been "
                           "asked."},
        "oil_price": {"type": "number", "default": 1.0},
        "step": {"type": "number", "default": 250.0,
                 "description": "allocation increment"},
    },
    "required": ["wells", "gas_from", "gas_to"],
}

# A thousand scenarios on a forty-well field measured 7.0 s. Past this
# the wait stops being interactive and the caller should say so rather
# than discover it.
MAX_SCENARIOS = 2000


def gas_lift_study(args: dict) -> dict:
    """Sweep the gas available and report what each extra unit bought.

    The allocation answers where today's gas goes. This answers the
    question above it, which is the one with money attached: what is the
    next unit of compression worth, and where does buying more stop
    paying?

    No surrogate stands in for any scenario. Each is a full allocation,
    because the allocation is milliseconds and an approximated shadow
    price is a price nobody should act on.
    """
    _require(args, "wells", "gas_from", "gas_to")
    scenarios = int(args.get("scenarios", 25))
    if scenarios > MAX_SCENARIOS:
        raise Refusal(
            "%d scenarios is beyond the %d this will run in one call. A "
            "thousand on a forty-well field measured 7.0 s; past that the "
            "wait stops being interactive, and a sweep that coarse is "
            "rarely the thing that was wanted."
            % (scenarios, MAX_SCENARIOS))

    wells = []
    for entry in args["wells"]:
        tests = [(float(a), float(b)) for a, b in entry.get("tests", [])]
        if len(tests) < 4:
            raise Refusal(
                "%s has %d lift tests. Fitting the four-coefficient "
                "response curve needs at least 4; fewer is an "
                "underdetermined system that returns a confident "
                "meaningless answer." % (entry.get("name", "?"), len(tests)))
        wells.append(GasLiftWell(
            name=str(entry["name"]), tests=tests,
            q_min=float(entry.get("q_min", 0.0)),
            q_max=float(entry.get("q_max", 30000.0)),
            current=(float(entry["current"])
                     if entry.get("current") is not None else None)))

    started = time.perf_counter()
    try:
        result = study(wells,
                       float(args["gas_from"]), float(args["gas_to"]),
                       scenarios=scenarios,
                       step=float(args.get("step", 250.0)),
                       oil_price=float(args.get("oil_price", 1.0)),
                       gas_price=float(args.get("gas_price", 0.0)))
    except ValueError as exc:
        raise Refusal(str(exc))
    elapsed = time.perf_counter() - started

    first, last = result.points[0], result.points[-1]
    return {
        "summary": result.describe().split(". ")[0] + ".",
        "outputs": {
            "scenarios": len(result.points),
            "seconds": round(elapsed, 2),
            "gas_from": first.gas_available,
            "gas_to": last.gas_available,
            "oil_at_lowest": first.total_oil,
            "oil_at_highest": last.total_oil,
            "shadow_price_first": first.shadow_price,
            "shadow_price_last": last.shadow_price,
            "saturation_gas": result.saturation_gas,
            "economic_gas": result.economic_gas,
            "curve": [{"gas": p.gas_available, "oil": p.total_oil,
                       "unused": p.unused, "shadow_price": p.shadow_price}
                      for p in result.points],
        },
        "notes": [result.describe()] + [
            "%d full allocations in %.2f s -- no scenario was "
            "interpolated and no surrogate stood in for one, because an "
            "approximated shadow price is a price nobody should act on"
            % (len(result.points), elapsed)],
        "correlations": ["Alarcon gas-lift response form",
                         "greedy allocation to the equal-slope condition"],
        "envelopes": ["gas-lift optimisation is not validated: no open "
                      "lift-test data exists to validate it against, so "
                      "this is the engine's answer rather than a measured "
                      "one"],
    }


# ------------------------------------------------------------- building --

# ======================================================= transient =========
#
# The two questions a steady-state tool answers wrongly rather than slowly.
# Field units in and out -- MMscf/d, psia, hours, bbl/d -- because that is
# what the sheet on the engineer's desk is in.

LINE_PACK_SCHEMA = {
    "type": "object",
    "properties": {
        "length_mi": {"type": "number", "description": "pipe length, miles"},
        "diameter_in": {"type": "number", "description": "internal diameter, inches"},
        "inlet_pressure_psia": {
            "type": "number",
            "description": "supply pressure held at the inlet, psia"},
        "demand_before_mmscfd": {
            "type": "number", "description": "offtake before the step, MMscf/d"},
        "demand_after_mmscfd": {
            "type": "number", "description": "offtake after the step, MMscf/d"},
        "step_at_hours": {
            "type": "number", "description": "when the demand steps, hours"},
        "duration_hours": {
            "type": "number", "description": "how long to simulate, hours"},
        "gas_gravity": {"type": "number"},
        "temperature_r": {
            "type": "number", "description": "flowing temperature, Rankine"},
        "segments": {"type": "integer", "description": "grid cells along the pipe"},
    },
    "required": ["length_mi", "diameter_in", "inlet_pressure_psia",
                 "demand_before_mmscfd", "demand_after_mmscfd"],
}


def gas_line_pack(args: dict) -> dict:
    """What the line delivers through a demand step, against what steady says.

    The argument for a transient solver in one call. A steady-state model
    answers where the system ends up; it cannot say whether the line rides
    the step out, because it has no storage in it. The gas in the pipe does,
    and that is what an engineer is being asked to spend compression against.

    The steady comparison uses an AGA branch at unit efficiency deliberately.
    AGA's transmission factor is F = 2/sqrt(f), so it is the same Darcy
    friction model the transient momentum equation carries; against a
    Weymouth branch the two would differ by the correlations rather than by
    the physics, and the gap reported here would be partly an artefact.
    """
    _require(args, "length_mi", "diameter_in", "inlet_pressure_psia",
             "demand_before_mmscfd", "demand_after_mmscfd")

    from resx.sim.components import AGA, GasPipe
    from resx.sim.solver import FLOW, GAS, PRESSURE, Network, Node, solve

    length_mi = float(args["length_mi"])
    diameter_in = float(args["diameter_in"])
    inlet = float(args["inlet_pressure_psia"])
    before = float(args["demand_before_mmscfd"]) * 1e6
    after = float(args["demand_after_mmscfd"]) * 1e6
    step_at_s = float(args.get("step_at_hours", 0.5)) * 3600.0
    duration_s = float(args.get("duration_hours", 12.0)) * 3600.0
    segments = int(args.get("segments", 40))

    if length_mi <= 0.0 or diameter_in <= 0.0:
        raise ValueError("length and diameter must be positive")
    if inlet <= 0.0:
        raise Refusal("the inlet pressure holds the line up, so it has to be "
                      "a positive absolute pressure; got %g psia" % inlet)
    if duration_s <= step_at_s:
        raise ValueError("the run has to extend past the step: duration %g h "
                         "against a step at %g h"
                         % (duration_s / 3600.0, step_at_s / 3600.0))

    gas = GasProperties(gravity=float(args.get("gas_gravity", 0.65)),
                        temperature_r=float(args.get("temperature_r", 520.0)))
    line = GasLine(length_mi=length_mi, diameter_in=diameter_in,
                   segments=segments, gas=gas)

    run = simulate_gas_transient(
        line, inlet,
        lambda t: before if t < step_at_s else after,
        duration_s=duration_s, dt_s=60.0,
        profile_every=max(1, int(duration_s / 60.0 / 60)))

    net = Network(phase=GAS, fluid=gas)
    net.add_node(Node(0, PRESSURE, pressure_psia=inlet))
    net.add_node(Node(1, FLOW, withdrawal=after))
    net.add_branch(GasPipe(a=0, b=1, diameter_in=diameter_in,
                           length_mi=length_mi, equation=AGA, efficiency=1.0))
    steady = solve(net)
    if not steady.converged:
        raise Refusal("the steady solve for the post-step demand did not "
                      "converge, so there is nothing to compare the transient "
                      "against. %g MMscf/d is most likely not deliverable "
                      "down this line at %g psia."
                      % (after / 1e6, inlet))
    settled = steady.pressures[1]

    after_step = [(t, p) for t, p in zip(run.times_s, run.outlet_pressure_psia)
                  if t >= step_at_s]
    at_step = after_step[0][1] if after_step else run.outlet_pressure_psia[-1]
    held = [t for t, p in after_step if p >= settled + 25.0]
    ride_through_h = ((held[-1] - step_at_s) / 3600.0) if held else 0.0
    pack_released = run.line_pack_scf[0] - run.line_pack_scf[-1]

    # Where the line runs fastest, and whether that is survivable. Actual
    # velocity climbs toward the delivery end because the same mass occupies
    # more volume at lower pressure, so the worst point is the far end --
    # which is also the end nobody instruments.
    probe = GasPipe(a=0, b=1, diameter_in=diameter_in, length_mi=length_mi,
                    equation=AGA, efficiency=1.0)
    peak_velocity, erosional = 0.0, float("inf")
    for moment, speeds in run.velocity_profiles:
        pressures = dict(run.pressure_profiles).get(moment)
        for index, speed in enumerate(speeds):
            if abs(speed) <= peak_velocity:
                continue
            peak_velocity = abs(speed)
            if pressures:
                at = 0.5 * (pressures[index] + pressures[index + 1])
                erosional = probe.erosional_velocity_ft_s(at, gas)

    notes = list(run.notes)
    if peak_velocity > erosional:
        notes.append(
            "the line runs at %.1f ft/s at its fastest, past the API RP 14E "
            "erosional limit of %.1f ft/s for this pressure. Gas accelerates "
            "toward the delivery end because the same mass occupies more "
            "volume there, so the worst point is the far end -- which is the "
            "end nobody instruments."
            % (peak_velocity, erosional))
    else:
        notes.append(
            "peak velocity %.1f ft/s against an API RP 14E erosional limit of "
            "%.1f ft/s at that point." % (peak_velocity, erosional))
    notes.append(
        "steady-state puts delivery at %.1f psia the moment demand rises; the "
        "line actually delivers %.1f psia at the step and stays more than 25 "
        "psi above the steady answer for %.2f h, because %.2f MMscf of gas "
        "stored in the pipe comes out first."
        % (settled, at_step, ride_through_h, pack_released / 1e6))

    return {
        "summary": ("%.0f mi x %.1f in at %.0f psia, demand %.0f -> %.0f "
                    "MMscf/d: steady says %.1f psia, the line holds %.1f psia "
                    "at the step and rides through for %.2f h."
                    % (length_mi, diameter_in, inlet, before / 1e6,
                       after / 1e6, settled, at_step, ride_through_h)),
        "outputs": {
            "steady_delivery_psia": settled,
            "transient_at_step_psia": at_step,
            "gap_psi": at_step - settled,
            "ride_through_hours": ride_through_h,
            "final_delivery_psia": run.outlet_pressure_psia[-1],
            "line_pack_released_mmscf": pack_released / 1e6,
            "line_pack_start_mmscf": run.line_pack_scf[0] / 1e6,
            "times_h": [t / 3600.0 for t in run.times_s],
            "delivery_psia": list(run.outlet_pressure_psia),
            "inlet_flow_mmscfd": [q / 1e6 for q in run.inlet_flow_scfd],
            "outlet_flow_mmscfd": [q / 1e6 for q in run.outlet_flow_scfd],
            "line_pack_mmscf": [v / 1e6 for v in run.line_pack_scf],
            "profiles": [[t / 3600.0, p] for t, p in run.pressure_profiles],
            "velocity_profiles": [[t / 3600.0, v]
                                  for t, v in run.velocity_profiles],
            "peak_velocity_ft_s": peak_velocity,
            "erosional_limit_ft_s": erosional,
            "erosional_exceeded": peak_velocity > erosional,
            "floor_reached_at_h": (run.floor_reached_at_s / 3600.0
                                   if run.floor_reached_at_s > 0 else -1.0),
        },
        "notes": notes,
        "correlations": [
            "implicit staggered-grid isothermal gas transient, backward Euler",
            "Darcy friction via Swamee-Jain; the steady comparison is an AGA "
            "branch at unit efficiency, which is the same friction model",
        ],
        "envelopes": [
            "isothermal and single-phase: no liquid holdup, no Joule-Thomson "
            "cooling, and backward Euler over-damps anything faster than a "
            "few minutes, so this answers line pack and not surge",
        ],
    }


SURGE_SCHEMA = {
    "type": "object",
    "properties": {
        "length_mi": {"type": "number"},
        "diameter_in": {"type": "number"},
        "upstream_pressure_psia": {
            "type": "number", "description": "constant-pressure source, psia"},
        "flow_bpd": {"type": "number", "description": "initial flow, bbl/day"},
        "closure_time_s": {
            "type": "number",
            "description": "valve stroke time in seconds; 0 is an instant slam"},
        "wave_speed_ft_s": {"type": "number"},
        "api_gravity": {"type": "number"},
        "vapour_pressure_psia": {
            "type": "number",
            "description": "where the column separates; defaults to "
                           "atmospheric, which is conservative"},
        "segments": {"type": "integer"},
    },
    "required": ["length_mi", "diameter_in", "upstream_pressure_psia",
                 "flow_bpd", "closure_time_s"],
}


def liquid_surge(args: dict) -> dict:
    """Valve closure on a liquid line, against the Joukowsky hand calculation.

    Joukowsky is an upper bound only on a frictionless line. On a real one
    friction packs the line against the shutting valve and the peak goes
    *past* it -- measured 2.24x on a 12 mi 12 in crude line. That gap is the
    reason a hand calculation is not a surge analysis.

    Column separation is reported, not smoothed over. The method of
    characteristics assumes one continuous liquid column; once the pressure
    anywhere reaches the vapour pressure a cavity opens and the solver is
    answering a different question from that moment. Left unchecked it
    returns a negative absolute pressure, which is not a low number but an
    impossible one.
    """
    _require(args, "length_mi", "diameter_in", "upstream_pressure_psia",
             "flow_bpd", "closure_time_s")

    import math as _math

    length_mi = float(args["length_mi"])
    diameter_in = float(args["diameter_in"])
    upstream = float(args["upstream_pressure_psia"])
    flow_bpd = float(args["flow_bpd"])
    closure_s = float(args["closure_time_s"])

    if length_mi <= 0.0 or diameter_in <= 0.0:
        raise ValueError("length and diameter must be positive")
    if closure_s < 0.0:
        raise ValueError("closure time cannot be negative, got %g" % closure_s)
    if upstream <= 0.0:
        raise Refusal("the source pressure has to be a positive absolute "
                      "pressure; got %g psia" % upstream)

    oil = LiquidProperties(api_gravity=float(args.get("api_gravity", 35.0)),
                           temperature_r=560.0)
    line = SurgeLine(
        length_mi=length_mi, diameter_in=diameter_in,
        wave_speed_ft_s=float(args.get("wave_speed_ft_s", 3300.0)),
        liquid=oil, segments=int(args.get("segments", 40)),
        vapour_pressure_psia=float(args.get("vapour_pressure_psia", 14.696)))

    period = pipe_period_s(line)
    area_ft2 = _math.pi * (diameter_in / 12.0) ** 2 / 4.0
    velocity = flow_bpd * 5.614583 / 86400.0 / area_ft2
    joukowsky = line.joukowsky_rise_psi(velocity)

    run = simulate_valve_closure(line, upstream, flow_bpd,
                                 closure_time_s=closure_s,
                                 duration_s=4.0 * period)

    start = run.valve_pressure_psia[0]
    rise = run.maximum_pressure_psia - start
    ratio = rise / joukowsky if joukowsky > 0.0 else 0.0

    notes = list(run.notes)
    notes.append(
        "the hand calculation gives %.1f psi of rise; the line actually rises "
        "%.1f psi, %.2fx that, because friction packs it against the shutting "
        "valve. Closing slower than the pipe period of %.1f s is what brings "
        "it down." % (joukowsky, rise, ratio, period))
    if 0.0 < closure_s < period:
        notes.append(
            "a %.1f s stroke is faster than the %.1f s pipe period, so the "
            "relief wave cannot return from the far end before the valve is "
            "shut and the line sees effectively the full slam."
            % (closure_s, period))

    return {
        "summary": ("%.0f mi x %.1f in, %.0f bbl/d shut in %.1f s: peak %.1f "
                    "psia, %.2fx the Joukowsky estimate%s."
                    % (length_mi, diameter_in, flow_bpd, closure_s,
                       run.maximum_pressure_psia, ratio,
                       "; the column separates"
                       if run.column_separated else "")),
        "outputs": {
            "peak_psia": run.maximum_pressure_psia,
            "minimum_psia": run.minimum_pressure_psia,
            "rise_psi": rise,
            "joukowsky_rise_psi": joukowsky,
            "times_joukowsky": ratio,
            "initial_valve_psia": start,
            "pipe_period_s": period,
            "velocity_ft_s": velocity,
            "column_separated": run.column_separated,
            "cavitation_at_s": run.cavitation_at_s,
            "cavitation_at_mi": run.cavitation_at_mi,
            "times_s": list(run.times_s),
            "valve_psia": list(run.valve_pressure_psia),
            "positions_mi": list(run.node_positions_mi),
            "peak_envelope_psia": run.peak_pressure_by_node_psia(),
        },
        "notes": notes,
        "correlations": [
            "method of characteristics on the waterhammer equations, with "
            "dt = dx/a exactly",
            "Joukowsky bound dP = rho a dV for the comparison",
        ],
        "envelopes": [
            "single-phase liquid with a continuous column: a vapour cavity is "
            "detected and reported but not modelled, and a cavity that "
            "collapses can produce a second peak higher than the first",
        ],
    }


WATERFLOOD_SCHEMA = {
    "type": "object",
    "properties": {
        "nx": {"type": "integer", "description": "cells across, 3 or more"},
        "ny": {"type": "integer", "description": "cells deep, 3 or more"},
        "cell_ft": {"type": "number", "description": "cell size, feet"},
        "thickness_ft": {"type": "number"},
        "porosity": {"type": "number"},
        "permeability_md": {"type": "number"},
        "thief_permeability_md": {
            "type": "number",
            "description": "a high-permeability streak along the diagonal, if any"},
        "injection_bpd": {"type": "number", "description": "per injector"},
        "producer_bhp_psia": {"type": "number"},
        "years": {"type": "number"},
        "oil_viscosity_cp": {"type": "number"},
        "water_viscosity_cp": {"type": "number"},
        "snapshots": {
            "type": "integer",
            "description": "how many saturation maps to return, for a scrubber"},
    },
    "required": [],
}


def waterflood_simulate(args: dict) -> dict:
    """A five-spot waterflood, with the saturation field over time.

    Returns the maps a 3D view needs as well as the rates, because the
    question an engineer has about a flood -- where is the water going, and
    which producer is cycling it -- is a picture and not a number.

    Deliberately a pattern rather than an arbitrary grid: an arbitrary one
    needs a geology nobody has for a sector model, and a five-spot is what a
    mature field is actually running.
    """
    import numpy as np

    from resx.reservoir.synthetic import Grid, Well
    from resx.reservoir.waterflood import (RelativePermeability,
                                                 simulate_waterflood)

    nx = int(args.get("nx", 25))
    ny = int(args.get("ny", 25))
    if nx < 3 or ny < 3:
        raise ValueError("the grid must be at least 3 by 3")
    if nx * ny > 6000:
        raise Refusal(
            "a %d by %d grid is %d cells, and this runs inside a web request "
            "with sixty seconds to answer. Keep it under about 6,000 cells "
            "here and run larger models from the installed engine."
            % (nx, ny, nx * ny))

    permeability = float(args.get("permeability_md", 150.0))
    field = np.full((ny, nx), permeability)
    thief = float(args.get("thief_permeability_md", 0.0))
    if thief > 0.0:
        # A channel along the diagonal: the reason an optimiser exists, since
        # it short-circuits injection to whichever producer it reaches.
        for i in range(min(nx, ny)):
            lo = max(0, i - 1)
            field[lo:i + 2, lo:i + 2] = thief

    cell = float(args.get("cell_ft", 100.0))
    grid = Grid(nx=nx, ny=ny, dx_ft=cell, dy_ft=cell,
                thickness_ft=float(args.get("thickness_ft", 25.0)),
                porosity=float(args.get("porosity", 0.2)),
                permeability_md=field)

    edge = max(1, min(nx, ny) // 5)
    injectors = [
        Well(name="I-1", ix=edge, iy=edge),
        Well(name="I-2", ix=nx - 1 - edge, iy=edge),
        Well(name="I-3", ix=edge, iy=ny - 1 - edge),
        Well(name="I-4", ix=nx - 1 - edge, iy=ny - 1 - edge),
    ]
    producers = [Well(name="P-1", ix=nx // 2, iy=ny // 2)]

    rel = RelativePermeability(
        mu_water_cp=float(args.get("water_viscosity_cp", 0.5)),
        mu_oil_cp=float(args.get("oil_viscosity_cp", 3.0)))

    years = float(args.get("years", 10.0))
    wanted = max(2, min(int(args.get("snapshots", 24)), 60))
    report = max(years * 365.0 / wanted, 1.0)

    run = simulate_waterflood(
        grid, injectors, producers, rel=rel,
        injection_bpd=float(args.get("injection_bpd", 300.0)),
        producer_bhp_psia=float(args.get("producer_bhp_psia", 1500.0)),
        days=years * 365.0, report_days=report)

    if run.mass_balance_error > 1e-6:
        raise Refusal(
            "water is only conserved to %.2e on this case, so the answer is "
            "not trustworthy. A finer grid or a shorter report interval "
            "usually fixes it." % run.mass_balance_error)

    breakthrough = run.breakthrough_days(0.01)
    cut = run.water_cut
    return {
        "summary": ("%d x %d five-spot over %.0f years: %.0f bbl oil, %.0f bbl "
                    "water, breakthrough at %s, final water cut %.1f%%."
                    % (nx, ny, years, run.cumulative_oil_bbl,
                       run.cumulative_water_bbl,
                       ("%.0f days" % breakthrough) if breakthrough > 0
                       else "no breakthrough",
                       100.0 * float(cut[-1]) if len(cut) else 0.0)),
        "outputs": {
            "days": [float(t) for t in run.times_days],
            "oil_bpd": [float(v) for v in run.oil_rate.sum(axis=1)],
            "water_bpd": [float(v) for v in run.water_rate.sum(axis=1)],
            "water_cut": [float(v) for v in cut],
            "average_pressure_psia": [float(v) for v in run.average_pressure_psia],
            "cumulative_oil_bbl": run.cumulative_oil_bbl,
            "cumulative_water_bbl": run.cumulative_water_bbl,
            "cumulative_injected_bbl": run.cumulative_injected_bbl,
            "breakthrough_days": breakthrough,
            "mass_balance_error": run.mass_balance_error,
            "nx": nx,
            "ny": ny,
            "cell_ft": cell,
            "swc": rel.swc,
            "sor": rel.sor,
            "injectors": [[w.ix, w.iy, w.name] for w in injectors],
            "producers": [[w.ix, w.iy, w.name] for w in producers],
            # Row-major saturation maps, one per reported day: what a 3D view
            # and a time scrubber are drawn from.
            "saturation": [[float(t), [float(v) for v in cells.ravel()]]
                           for t, cells in run.saturation],
            "permeability_md": [float(v) for v in field.ravel()],
        },
        "notes": list(run.notes) + [
            "water conserved to %.2e; the saturation field and the well rates "
            "are accumulated independently, so agreeing is evidence rather "
            "than arithmetic." % run.mass_balance_error,
        ],
        "correlations": [
            "IMPES: implicit pressure on total mobility, explicit upwind "
            "saturation in CFL-limited substeps",
            "Corey relative permeability; Peaceman well index; harmonic face "
            "transmissibility",
        ],
        "envelopes": [
            "incompressible two phase, no gravity and no capillary pressure, "
            "one layer. A sector model for optimisation and what-ifs, not a "
            "calibrated model of a real asset -- the front position is "
            "validated against Buckley-Leverett to about 1%",
        ],
    }


OPTIMISE_SCHEMA = {
    "type": "object",
    "properties": {
        "nx": {"type": "integer"},
        "ny": {"type": "integer"},
        "cell_ft": {"type": "number"},
        "permeability_md": {"type": "number"},
        "thief_permeability_md": {"type": "number"},
        "injection_bpd": {"type": "number", "description": "per injector"},
        "producer_bhp_psia": {"type": "number"},
        "years": {"type": "number"},
        "oil_price": {"type": "number", "description": "$/bbl"},
        "water_cost": {"type": "number", "description": "$/bbl handled"},
        "injection_cost": {"type": "number", "description": "$/bbl injected"},
        "discount_rate": {"type": "number", "description": "fraction per year"},
    },
    "required": [],
}


def waterflood_optimise(args: dict) -> dict:
    """Rank what to do with a mature flood, simulating every candidate.

    The screening model proposes and the simulator decides, which is the
    whole point: a CRM connectivity fit picks the shortlist cheaply, and
    every plan on it is then run through the full two-phase simulator before
    it is shown. The ranking is by simulated NPV and never by the screening
    model's own estimate.

    Saturation maps come back only for the winner and the current plan. Every
    candidate carries its final field so the ranking can be drawn, but eight
    full snapshot series would be megabytes of payload for pictures nobody
    opens.
    """
    import numpy as np

    from resx.reservoir.optimise import (Economics, net_present_value,
                                               optimise_waterflood)
    from resx.reservoir.synthetic import Grid, Well
    from resx.reservoir.waterflood import (RelativePermeability,
                                                 simulate_waterflood)

    nx = int(args.get("nx", 17))
    ny = int(args.get("ny", 17))
    if nx < 5 or ny < 5:
        raise ValueError("optimising needs room for a pattern; use 5 by 5 or more")
    if nx * ny > 1200:
        raise Refusal(
            "a %d by %d grid is %d cells and this runs eight full simulations "
            "inside one web request with sixty seconds to answer. Keep it "
            "under about 1,200 cells here, or run the study from the "
            "installed engine where there is no clock."
            % (nx, ny, nx * ny))

    background = float(args.get("permeability_md", 150.0))
    field = np.full((ny, nx), background)
    thief = float(args.get("thief_permeability_md", 10.0 * background))
    if thief > background:
        for i in range(min(nx, ny)):
            lo = max(0, i - 1)
            field[lo:i + 2, lo:i + 2] = thief

    cell = float(args.get("cell_ft", 100.0))
    grid = Grid(nx=nx, ny=ny, dx_ft=cell, dy_ft=cell,
                thickness_ft=float(args.get("thickness_ft", 25.0)),
                porosity=float(args.get("porosity", 0.2)),
                permeability_md=field)

    edge = max(1, min(nx, ny) // 5)
    mid_x, mid_y = nx // 2, ny // 2
    injectors = [
        Well(name="I-1", ix=edge, iy=edge),
        Well(name="I-2", ix=nx - 1 - edge, iy=edge),
        Well(name="I-3", ix=edge, iy=ny - 1 - edge),
        Well(name="I-4", ix=nx - 1 - edge, iy=ny - 1 - edge),
    ]
    producers = [
        Well(name="P-1", ix=mid_x, iy=edge),
        Well(name="P-2", ix=edge, iy=mid_y),
        Well(name="P-3", ix=nx - 1 - edge, iy=mid_y),
        Well(name="P-4", ix=mid_x, iy=ny - 1 - edge),
        Well(name="P-centre", ix=mid_x, iy=mid_y),
    ]

    rel = RelativePermeability()
    econ = Economics(oil_price=float(args.get("oil_price", 70.0)),
                     water_cost=float(args.get("water_cost", 1.5)),
                     injection_cost=float(args.get("injection_cost", 0.8)),
                     discount_rate=float(args.get("discount_rate", 0.10)))
    years = float(args.get("years", 8.0))
    base_rate = float(args.get("injection_bpd", 300.0))
    bhp = float(args.get("producer_bhp_psia", 1500.0))

    report = optimise_waterflood(
        grid, injectors, producers, rel=rel, base_injection_bpd=base_rate,
        producer_bhp_psia=bhp, years=years, report_days=180.0, econ=econ)

    best, baseline = report.best, report.baseline
    if best is None:
        raise Refusal("no candidate completed, so there is nothing to rank")

    # Snapshots for the two plans anyone will actually look at.
    def with_maps(candidate):
        keep = [w for w in producers if w.name not in candidate.shut_in]
        run = simulate_waterflood(
            grid, injectors, keep, rel=rel,
            injection_bpd=candidate.injection_bpd, producer_bhp_psia=bhp,
            days=years * 365.0, report_days=max(years * 365.0 / 18.0, 1.0))
        return [[float(t), [float(v) for v in cells.ravel()]]
                for t, cells in run.saturation]

    return {
        "summary": report.describe(),
        "outputs": {
            "nx": nx,
            "ny": ny,
            "swc": rel.swc,
            "sor": rel.sor,
            "injectors": [[w.ix, w.iy, w.name] for w in injectors],
            "producers": [[w.ix, w.iy, w.name] for w in producers],
            "baseline_npv": baseline.npv,
            "best_label": best.label,
            "uplift_usd": report.uplift,
            "crm_rmse": report.crm_rmse,
            "water_cut": report.water_cut,
            "cycling_score": report.cycling_score,
            "candidates": [
                {
                    "label": c.label,
                    "why": c.why,
                    "shut_in": c.shut_in,
                    "injection_bpd": c.injection_bpd,
                    "npv": c.npv,
                    "oil_bbl": c.oil_bbl,
                    "water_bbl": c.water_bbl,
                    "injected_bbl": c.injected_bbl,
                    "mass_balance_error": c.mass_balance_error,
                    "is_best": c is best,
                    "is_baseline": c is baseline,
                }
                for c in sorted(report.candidates, key=lambda x: -x.npv)
            ],
            "best_saturation": with_maps(best),
            "baseline_saturation": (with_maps(baseline)
                                    if best is not baseline else []),
        },
        "notes": list(report.notes) + [
            "every one of the %d plans above was run through the full "
            "two-phase simulator before it was ranked; the CRM fit only chose "
            "which plans were worth trying." % len(report.candidates),
            "water conserved to better than 1e-6 on every candidate, which is "
            "checked rather than assumed -- a plan whose water does not "
            "balance was not simulated.",
        ],
        "correlations": [
            "CRM connectivity fit for screening (constrained least squares)",
            "IMPES two-phase simulation for the decision; Corey relative "
            "permeability; Peaceman wells",
            "NPV discounted per step at the stated rate",
        ],
        "envelopes": [
            "incompressible two phase, no gravity or capillary pressure, one "
            "layer, a synthetic pattern rather than a calibrated asset. The "
            "ranking is sound for choosing between these plans on this "
            "model; the absolute NPV is not a reserves statement",
        ],
    }


def build_registry() -> Registry:
    registry = Registry()
    registry.add(Tool(
        "well_pressure_traverse",
        "March the pressure down a well from the wellhead at a known rate, "
        "returning bottomhole pressure plus the pressure, holdup and flow "
        "regime at every depth. Validated to 2.9% median absolute error on "
        "150 measured gradient surveys.",
        TRAVERSE_SCHEMA, traverse))
    registry.add(Tool(
        "well_nodal_analysis",
        "Find a well's operating point where the inflow curve meets the "
        "tubing curve. Returns rate and bottomhole pressure. The traverse is "
        "validated; predicting the rate is not.",
        NODAL_SCHEMA, nodal))
    registry.add(Tool(
        "gas_lift_allocate",
        "Share a limited volume of lift gas across wells to maximise oil or "
        "value, respecting each well's stable-injection limits. Returns the "
        "allocation, the gain against current injection, and the shadow "
        "price of lift gas.",
        ALLOCATE_SCHEMA, gas_lift_allocate))
    registry.add(Tool(
        "decline_curve_fit",
        "Fit Arps to a production history and forecast EUR, with the spread "
        "that the range of admissible b exponents implies. Refuses a flat or "
        "rising history rather than forcing a fit.",
        DECLINE_SCHEMA, decline))
    registry.add(Tool(
        "data_quality_check",
        "Screen measurement series for frozen tags, impossible values, unit "
        "mismatches and gaps before any model uses them. Says whether the "
        "data may be fitted on.",
        QUALITY_SCHEMA, data_quality))
    registry.add(Tool(
        "well_integrity_assess",
        "Predict where CO2 corrosion attacks a string fastest, given the "
        "pressure and temperature traverse. Reports the depth, not just a "
        "rate, because the worst point is often not the hottest. Refuses "
        "sour gas.",
        INTEGRITY_SCHEMA, integrity))
    registry.add(Tool(
        "measure_recommendation",
        "Compare what a change actually delivered against what was "
        "forecast, with the well's own decline subtracted. Refuses "
        "when another change touched the same well, when uptime "
        "moved, or when the window is too short to mean anything.",
        MEASURE_SCHEMA, measure_recommendation))
    registry.add(Tool(
        "gas_line_pack",
        "What a gas line actually delivers through a demand step, against "
        "what a steady-state model says it delivers. Returns the delivery "
        "history, the hours of ride-through the stored gas buys, and the gap "
        "between the two answers.",
        LINE_PACK_SCHEMA, gas_line_pack))
    registry.add(Tool(
        "liquid_surge",
        "Valve closure on a liquid line by the method of characteristics, "
        "with the Joukowsky hand calculation alongside it. Returns the peak "
        "envelope along the line, and says where and when the column "
        "separates rather than returning an impossible pressure.",
        SURGE_SCHEMA, liquid_surge))
    registry.add(Tool(
        "recommendation_scorecard",
        "The field track record across measured recommendations. "
        "Losses count, refusals stay visible, and below five "
        "measured actions it reports no ratio at all.",
        SCORECARD_SCHEMA, recommendation_scorecard))
    registry.add(Tool(
        "gas_lift_study",
        "Sweep how much lift gas is available and report what each "
        "extra unit bought: the oil, the shadow price, where the "
        "field stops absorbing gas, and where buying more stops "
        "paying. Every scenario is a full allocation.",
        STUDY_SCHEMA, gas_lift_study))
    registry.add(Tool(
        "waterflood_optimise",
        "Rank what to do with a mature waterflood -- shut-ins, injection "
        "rebalancing, lower injection -- by net present value. A CRM "
        "connectivity fit picks the shortlist and every plan on it is run "
        "through the full two-phase simulator before it is ranked.",
        OPTIMISE_SCHEMA, waterflood_optimise))
    registry.add(Tool(
        "waterflood_simulate",
        "Run a five-spot waterflood on a grid and return the saturation "
        "field over time as well as the rates. Front position is validated "
        "against the Buckley-Leverett closed form to about 1%, and water is "
        "conserved to machine precision.",
        WATERFLOOD_SCHEMA, waterflood_simulate))
    registry.add(Tool(
        "reservoir_simulate",
        "Run an Eclipse-format reservoir deck through JutulDarcy "
        "(SINTEF, MIT) in a subprocess. Minutes to hours rather "
        "than milliseconds, so it needs a named approval and a "
        "compute budget. Refuses on a serverless host, where the "
        "1.8 GB Julia depot cannot be installed.",
        RESERVOIR_SCHEMA, reservoir_simulate))
    registry.add(Tool(
        "scale_saturation",
        "Not implemented. Call it to learn precisely which water-analysis "
        "values an operator must supply before scale can be predicted at "
        "all.",
        SCALE_SCHEMA, scale_prediction))
    return registry
