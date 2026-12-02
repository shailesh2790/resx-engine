"""Gas-lift allocation: split a fixed compressor between wells.

Four to twelve wells, each with lift-performance tests, a compressor limit
and prices. Return an injection rate per well.

**This family is scored on value, not on matching numbers**, and that is
the whole reason it is in the set. Allocation problems have ties and near
ties: two plans can send gas to different wells and make the same oil. A
scorer that compared the model's rates to the engine's rates would mark
one of those wrong, and would teach a model to imitate a particular
optimiser rather than to allocate gas well. So the plan is *valued* --
run through the engine's own lift-curve fit -- and scored against the
engine's optimum. Any equally good plan scores full marks.

**Feasibility is a gate, not a penalty.** A plan that exceeds the
compressor or injects below a well's minimum stable rate scores zero,
however much oil it claims. Partial credit there would reward the most
useful form of reward hacking available in this family: ignore the limit,
make more oil. Operations cannot ignore the limit, so neither can the
reward.
"""
from __future__ import annotations

import numpy as np

from resx.gym.core import Score, Task, register
from resx.sim.gaslift import GasLiftWell
from resx.mcp.registry import Refusal
from resx.mcp.tools import build_registry
from resx.sim.provenance import engine_fingerprint

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "allocation": {"type": "object"},
        "total": {"type": "number"},
    },
    "required": ["allocation"],
}

_REGISTRY = None


def _registry():
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = build_registry()
    return _REGISTRY


def _well(rng, index: int, difficulty: int) -> dict:
    """A well with a concave lift response and a stable operating band.

    Concave because that is what a lift curve is: the first gas helps a
    lot, the last barely pays. The noise is on the tests, not on the
    underlying curve, so the engine's fit has something to do.
    """
    qmax = float(rng.uniform(600, 2200))
    qmin = float(rng.uniform(80, 260))
    base = float(rng.uniform(120, 900))        # oil at zero injection
    gain = float(rng.uniform(80, 420))         # how much lift is worth
    tau = float(rng.uniform(250, 900))         # how fast it saturates

    rates = np.linspace(0.0, qmax, 6)
    oil = base + gain * (1.0 - np.exp(-rates / tau))
    if difficulty >= 2:
        oil = oil + rng.normal(0.0, 0.015 * gain, size=oil.shape)
    tests = [[round(float(r), 1), round(float(o), 2)]
             for r, o in zip(rates, oil)]
    return {"name": "W-%02d" % (index + 1), "tests": tests,
            "q_min": round(qmin, 1), "q_max": round(qmax, 1),
            "current": round(float(rng.uniform(qmin, qmax)), 1)}


def _fitted(wells: list) -> dict:
    """The engine's own fit of each lift curve, which is the referee.

    Interpolating the raw tests instead would value a plan against the
    data rather than against the model the engine optimises on, and the
    two differ wherever the tests are noisy -- which is exactly where a
    plan is worth arguing about.
    """
    out = {}
    for well in wells:
        curve = GasLiftWell(name=well["name"], tests=[list(t) for t in well["tests"]],
                            q_min=well["q_min"], q_max=well["q_max"],
                            current=well.get("current"))
        curve.fit()
        out[well["name"]] = curve
    return out


def _value_of(plan: dict, wells: list, oil_price: float, gas_price: float,
              fits: dict = None) -> float:
    """What a plan is worth on the engine's fitted curves."""
    fits = fits if fits is not None else _fitted(wells)
    total = 0.0
    for well in wells:
        rate = float(plan.get(well["name"], 0.0) or 0.0)
        total += float(fits[well["name"]].oil(rate)) * oil_price - rate * gas_price
    return total


class GasLift:
    name = "gaslift"

    def generate(self, seed: int, split: str, difficulty: int = 1) -> Task:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(4, 13))
        wells = [_well(rng, i, difficulty) for i in range(n)]
        demand = sum(w["q_max"] for w in wells)
        available = round(float(rng.uniform(0.40, 1.10) * demand), 1)
        oil_price = 70.0
        gas_price = round(float(rng.uniform(0.0, 3.0)), 2) if difficulty >= 2 else 0.0

        args = {"wells": wells, "gas_available": available,
                "oil_price": oil_price, "gas_price": gas_price}
        try:
            result = _registry().call("gas_lift_allocate", dict(args))
            outputs = result.get("_meta", {}).get("provenance", {}).get("outputs", {})
        except Refusal:
            outputs = {}

        # The tool reports a list of wells each carrying its injection, not
        # an allocation map. Reading a key that was never there is how the
        # ground truth came back empty and every plan scored full marks.
        best_plan = {w["name"]: float(w["injection"])
                     for w in (outputs.get("wells") or [])
                     if isinstance(w, dict) and "injection" in w}
        fits = _fitted(wells)
        best_value = (_value_of(best_plan, wells, oil_price, gas_price, fits)
                      if best_plan else 0.0)

        prompt = (
            "Allocate %g Mscf/d of lift gas across %d wells to maximise "
            "value. Oil is $%g/bbl%s.\n\nEach well lists [injection Mscf/d, "
            "oil stb/d] tests, a minimum stable injection and a maximum.\n\n"
            % (available, n, oil_price,
               "" if gas_price == 0 else ", gas costs $%g/Mscf" % gas_price)
            + "\n".join(
                "%s: tests %s, q_min %g, q_max %g, injecting %g today"
                % (w["name"], w["tests"], w["q_min"], w["q_max"], w["current"])
                for w in wells)
            + "\n\nReturn JSON in a fenced block: {\"allocation\": "
              "{well: rate}, \"total\": number}. A well may get zero. The "
              "total must not exceed the gas available, and any well that "
              "receives gas must get at least its q_min.")

        hidden = {"wells": wells, "gas_available": available,
                  "oil_price": oil_price, "gas_price": gas_price,
                  "best_plan": best_plan,
                  "best_value": round(float(best_value), 6),
                  "engine": engine_fingerprint()}
        return Task(id="gaslift/%s/%d" % (split, seed), family="gaslift",
                    split=split, prompt=prompt, answer_schema=ANSWER_SCHEMA,
                    hidden=hidden, tools=("gas_lift_allocate",),
                    difficulty=int(difficulty))

    def score(self, task: Task, answer, transcript=None) -> Score:
        """Delegates to `resx.gym.scoring`, which is not published.

        A generator is useful on its own -- tasks, prompts and ground truth
        all come from here. Scoring is held back so the benchmark's marking
        cannot be fitted to. If you are training rather than benchmarking,
        you need that package; it is not a public download.
        """
        try:
            from resx.gym.scoring import gaslift as scorer
        except ImportError:
            raise RuntimeError(
                "scoring for the gaslift family is not installed. The generators "
                "are public; the scorers are not. See resx/gym/README.md.")
        return scorer.score(task, answer, transcript)


register(GasLift())
