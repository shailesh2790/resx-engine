"""Field judgement: what a senior production engineer checks before trusting a number.

The engine answers the question it is given. Field judgement asks whether
it was the right question -- whether the inputs are physically possible,
whether the units look like the ones the field actually uses, whether a
correlation is being asked about a fluid it was never fitted on, whether a
forecast leans on too few points. Each check here encodes one such habit,
names its source, and says how sure it is.

Three severities:

* ``stop``  -- the input is physically impossible or almost certainly a
  unit error. The tool is not called; the agent is told why and must fix
  the input or ask.
* ``warn``  -- the answer will be computed but should not be acted on
  without a second look.
* ``note``  -- context an experienced engineer would add.

What this cannot do. These are screens, not proofs: a value that passes
every check can still be wrong, and a value a check flags can be right on
an unusual well. Thresholds are stated with their sources so that a
disagreeing engineer can argue with the number rather than with the code.
Checks only see what a tool was given and what it returned; they know
nothing of the well's history unless it is in the arguments.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str          # stop | warn | note
    message: str
    source: str

    def line(self) -> str:
        return "[%s] %s (%s)" % (self.severity.upper(), self.message, self.source)


# McCain, W.D. (1990) The Properties of Petroleum Fluids, 2nd ed., ch. 5:
# an initial producing GOR above about 3,300 scf/STB indicates a retrograde
# gas (condensate) rather than an oil.
CONDENSATE_GOR = 3300.0
# API 5CT tubing runs from 1.050 in to 4.500 in OD, so internal diameters
# sit between roughly 0.8 in and 4.0 in. Outside a generous band around
# that, the number is usually casing, an OD, or millimetres.
TUBING_ID_RANGE = (0.6, 6.5)

_RULES = {}


def rule(tool, rid, stage):
    def wrap(fn):
        _RULES.setdefault((tool, stage), []).append((rid, fn))
        return fn
    return wrap


def _num(args, key):
    v = args.get(key)
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------- wells: inputs --

for _tool in ("well_nodal_analysis", "well_pressure_traverse"):

    @rule(_tool, "water-cut-as-percent", "input")
    def _wc(args, _out=None):
        wc = _num(args, "water_cut")
        if wc is not None and 1.0 < wc <= 100.0:
            return Finding("water-cut-as-percent", "stop",
                           "water_cut is %g, but the engine takes a fraction "
                           "from 0 to 1. Did you mean %g?" % (wc, wc / 100.0),
                           "tool schema: water_cut is a fraction")
        if wc is not None and not 0.0 <= wc <= 1.0:
            return Finding("water-cut-range", "stop",
                           "water_cut %g is outside 0 to 1" % wc,
                           "definition of water cut")

    @rule(_tool, "tubing-id-plausible", "input")
    def _tid(args, _out=None):
        tid = _num(args, "tubing_id_in")
        lo, hi = TUBING_ID_RANGE
        if tid is not None and not lo <= tid <= hi:
            return Finding("tubing-id-plausible", "stop",
                           "tubing internal diameter %g in is outside "
                           "%.1f to %.1f in. Production tubing IDs run about "
                           "0.8 to 4 in; this looks like casing, an outside "
                           "diameter or millimetres." % (tid, lo, hi),
                           "API 5CT tubing sizes, 1.050 to 4.500 in OD")

    @rule(_tool, "condensate-gor", "input")
    def _gor(args, _out=None):
        gor = _num(args, "gas_oil_ratio_scf_stb")
        if gor is not None and gor > CONDENSATE_GOR:
            return Finding("condensate-gor", "warn",
                           "GOR %g scf/STB is above %g, where the fluid is "
                           "usually a gas condensate. Neither Hagedorn-Brown "
                           "(vertical oil wells) nor Beggs-Brill (air-water "
                           "loop) was fitted on condensate; treat the pressure "
                           "drop with caution." % (gor, CONDENSATE_GOR),
                           "McCain (1990), The Properties of Petroleum "
                           "Fluids, ch. 5")

    @rule(_tool, "api-denser-than-water", "input")
    def _api(args, _out=None):
        api = _num(args, "api_gravity")
        if api is not None and api < 10.0:
            return Finding("api-denser-than-water", "warn",
                           "API %g is heavier than water. Check the unit "
                           "(specific gravity entered as API?) or treat this "
                           "as extra-heavy oil, outside both correlations' "
                           "data." % api,
                           "API gravity definition: 10 deg API = water")


@rule("well_nodal_analysis", "no-drawdown", "input")
def _drawdown(args, _out=None):
    pr = _num(args, "reservoir_pressure_psia")
    pwh = _num(args, "wellhead_pressure_psia")
    if pr is not None and pwh is not None and pwh >= pr:
        return Finding("no-drawdown", "stop",
                       "wellhead pressure %g psia is not below reservoir "
                       "pressure %g psia, so the well cannot flow naturally. "
                       "Check gauge vs absolute pressure, or ksc vs psi."
                       % (pwh, pr),
                       "flow needs a pressure gradient (Darcy)")


@rule("well_nodal_analysis", "high-water-cut", "output")
def _hwc(args, out):
    wc = _num(args, "water_cut")
    if wc is not None and wc >= 0.95:
        return Finding("high-water-cut", "note",
                       "at %.0f%% water cut every barrel of oil brings %.0f "
                       "of water; check the lifting and water-handling cost "
                       "per barrel before optimising this well for rate."
                       % (wc * 100, wc / (1 - wc) if wc < 1 else float("inf")),
                       "field economics: water handled per barrel of oil")


@rule("well_nodal_analysis", "unspecified-correlation", "output")
def _corr(args, out):
    if not args.get("correlation"):
        gor = _num(args, "gas_oil_ratio_scf_stb") or 0.0
        if gor > CONDENSATE_GOR:
            return Finding("unspecified-correlation", "warn",
                           "no correlation was named, so Beggs-Brill was used. "
                           "On 150 measured surveys it gave 13.0% median error "
                           "on vertical gas wells against Hagedorn-Brown's 3.9%;"
                           " rerun with hagedorn_brown for a gassy vertical "
                           "well.", "ResX validation on 150 gradient surveys")


# ------------------------------------------------------------ gas lift --

@rule("gas_lift_allocate", "over-subscribed", "input")
def _over(args, _out=None):
    wells = args.get("wells") or []
    avail = _num(args, "gas_available")
    current = [float(w["current"]) for w in wells
               if isinstance(w, dict) and w.get("current") is not None]
    if avail is not None and current and sum(current) > avail * 1.001:
        return Finding("over-subscribed", "note",
                       "wells take %g today but only %g is available, so the "
                       "plan must cut gas somewhere. Tell operations which "
                       "wells lose gas before the plan goes out."
                       % (sum(current), avail),
                       "field practice")


@rule("gas_lift_allocate", "below-min-stable", "input")
def _minstable(args, _out=None):
    bad = [w.get("name", "?") for w in args.get("wells") or []
           if isinstance(w, dict) and w.get("current") is not None
           and w.get("q_min") is not None
           and float(w["current"]) < float(w["q_min"])]
    if bad:
        return Finding("below-min-stable", "warn",
                       "%s already inject below their stated minimum stable "
                       "rate; expect heading and check the q_min figures."
                       % ", ".join(bad),
                       "gas-lift stability: below minimum injection the "
                       "well heads (Asheim 1988)")


# ------------------------------------------------------------- decline --

@rule("decline_curve_fit", "few-points", "output")
def _few(args, out):
    n = (out or {}).get("points_used")
    if n is not None and n < 6:
        return Finding("few-points", "warn",
                       "the fit uses %d points. A forecast resting on fewer "
                       "than six rates moves a lot with one bad test." % n,
                       "decline-analysis practice")


@rule("decline_curve_fit", "b-above-one", "output")
def _b(args, out):
    b = (out or {}).get("b")
    if b is not None and b > 1.0:
        return Finding("b-above-one", "warn",
                       "b = %.2f is above 1, which usually means flow is still"
                       " transient and boundaries have not been felt. EUR "
                       "then depends on the terminal decline that was assumed"
                       " (%s per year)." % (b, args.get(
                           "terminal_decline_per_year", 0.05)),
                       "Fetkovich (1980); Arps b above 1 implies infinite "
                       "cumulative without a terminal decline")


# ------------------------------------------------------------- running --

def review(tool: str, args: dict, outputs: dict = None, stage: str = "input"):
    """All findings for one call at one stage, most severe first."""
    found = []
    for rid, fn in _RULES.get((tool, stage), []):
        try:
            f = fn(args or {}, outputs)
        except (TypeError, ValueError, KeyError, ZeroDivisionError):
            f = None
        if f is not None:
            found.append(f)
    order = {"stop": 0, "warn": 1, "note": 2}
    return sorted(found, key=lambda f: order[f.severity])


def catalogue():
    """Every rule, for the CLI's --checks listing."""
    return sorted("%s  (%s, %s)" % (rid, tool, stage)
                  for (tool, stage), rules in _RULES.items()
                  for rid, _ in rules)
