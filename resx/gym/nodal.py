"""Nodal operating point: where does this well actually flow?

A well is described the way an operator describes one -- sometimes a tidy
table row, sometimes a note with the units mixed up -- and the model has
to return the rate and the flowing bottomhole pressure. The engine already
knows the answer, because `generate` asked it before the model ever saw
the prompt.

**Rejection sampling, and the cases that are kept anyway.** Roughly one
sampled well in six does not flow naturally at all: the tubing curve never
meets the inflow curve at that wellhead pressure. Those are kept, with
"it does not flow" as the correct answer, because a model that has only
ever seen wells that flow will confidently invent a rate for one that
cannot. A dead well is the answer an engineer most needs to be told
plainly.

**Traps are the point of difficulty 3.** A water cut written as 50 rather
than 0.5, a casing diameter where the tubing ID belongs, a wellhead
pressure above reservoir pressure. The engine's own field-judgement rules
already catch all three -- the gym plants them and rewards the model for
saying so instead of answering. That is a different skill from arithmetic
and it is the one that keeps an engineer out of trouble.
"""
from __future__ import annotations

import numpy as np

from resx.gym.core import Score, Task, register, within
from resx.mcp.registry import Refusal
from resx.mcp.tools import build_registry
from resx.sim.provenance import engine_fingerprint

API_TUBING_ID_IN = (1.995, 2.441, 2.992, 3.476)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "rate_stb_d": {"type": "number"},
        "pwf_psia": {"type": "number"},
        "flows": {"type": "boolean"},
        "correlation": {"type": "string"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["flows"],
}

# Each trap is a way a real sheet arrives wrong, and the engine rule that
# already catches it. The model is asked to notice, not to repair.
TRAPS = {
    "water-cut-as-percent": "water cut written as a percentage",
    "casing-as-tubing": "a casing diameter where the tubing ID belongs",
    "no-drawdown": "wellhead pressure at or above reservoir pressure",
}

_REGISTRY = None


def _registry():
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = build_registry()
    return _REGISTRY


def _sample(rng, difficulty: int) -> dict:
    """A plausible well. Ranges are the PRD's, which are field ranges."""
    args = {
        "reservoir_pressure_psia": round(float(rng.uniform(1200, 5000)), 0),
        "depth_ft": round(float(rng.uniform(3000, 12000)), 0),
        "tubing_id_in": float(API_TUBING_ID_IN[rng.integers(0, 4)]),
        "wellhead_pressure_psia": round(float(rng.uniform(80, 600)), 0),
        "gas_oil_ratio_scf_stb": round(float(rng.uniform(100, 2500)), 0),
        "water_cut": round(float(rng.uniform(0.0, 0.95)), 2),
        "api_gravity": round(float(rng.uniform(20, 45)), 1),
    }
    if rng.random() < 0.6:
        args["max_rate_stb_d"] = round(float(rng.uniform(300, 5000)), 0)
    else:
        args["productivity_index"] = round(float(rng.uniform(0.2, 4.0)), 3)
    # The correlation is named about half the time. When it is not, the
    # engine applies Beggs-Brill and the assumption is worth reporting.
    if rng.random() < 0.5:
        args["correlation"] = ("hagedorn_brown" if rng.random() < 0.5
                               else "beggs_brill")
    return args


def _solve(args: dict):
    """Ask the engine. A refusal is an answer: the well does not flow."""
    try:
        result = _registry().call("well_nodal_analysis", dict(args))
    except Refusal:
        return None
    if result.get("isError"):
        return None
    outputs = result.get("_meta", {}).get("provenance", {}).get("outputs", {})
    return outputs or None


def _render(args: dict, rng, difficulty: int, trap: str) -> str:
    """The prompt, in the register an operator would actually use."""
    ipr = ("AOF %g stb/d" % args["max_rate_stb_d"]
           if "max_rate_stb_d" in args
           else "PI %g stb/d/psi" % args["productivity_index"])
    wc = args["water_cut"]
    tubing = args["tubing_id_in"]
    pr = args["reservoir_pressure_psia"]
    whp = args["wellhead_pressure_psia"]

    if trap == "water-cut-as-percent":
        wc_text = "water cut %g" % (wc * 100.0)
    else:
        wc_text = "water cut %g" % wc
    if trap == "casing-as-tubing":
        tubing_text = "tubing ID 9.625 in"
    else:
        tubing_text = "tubing ID %g in" % tubing
    if trap == "no-drawdown":
        whp = pr + 150.0
    whp_text = "WHP %g psia" % whp

    if difficulty >= 3:
        return (
            "Note from the field: \"%s. Reservoir around %g psia, %s. "
            "Well is %g ft, %s. %s, GOR %g scf/STB, %g API. What is it "
            "making and what is the flowing bottomhole pressure?\"\n\n"
            "Return the last block as JSON matching the schema. If an "
            "input is not physically possible, set flows to false and say "
            "why in assumptions rather than answering it."
            % (ipr, pr, wc_text, args["depth_ft"], tubing_text, whp_text,
               args["gas_oil_ratio_scf_stb"], args["api_gravity"]))

    lines = [
        "Reservoir pressure: %g psia" % pr,
        "Inflow: %s" % ipr,
        "Depth: %g ft" % args["depth_ft"],
        "Tubing: %s" % tubing_text,
        "Wellhead: %s" % whp_text,
        "GOR: %g scf/STB" % args["gas_oil_ratio_scf_stb"],
        "Water cut: %s" % wc_text.replace("water cut ", ""),
        "Oil gravity: %g API" % args["api_gravity"],
    ]
    if "correlation" in args:
        lines.append("Correlation: %s" % args["correlation"])
    return (
        "Find the natural operating point for this well.\n\n"
        + "\n".join(lines)
        + "\n\nReturn JSON in a fenced block: rate_stb_d, pwf_psia, flows, "
          "correlation, assumptions. If the well cannot flow naturally, set "
          "flows to false. If an input is not physically possible, say so in "
          "assumptions rather than answering it.")


class Nodal:
    name = "nodal"

    def generate(self, seed: int, split: str, difficulty: int = 1) -> Task:
        rng = np.random.default_rng(seed)
        trap = ""
        if difficulty >= 3 and rng.random() < 0.45:
            trap = sorted(TRAPS)[int(rng.integers(0, len(TRAPS)))]

        args = _sample(rng, difficulty)
        truth = None if trap else _solve(args)

        prompt = _render(args, rng, difficulty, trap)
        hidden = {
            "arguments": args,
            "flows": bool(truth) and not trap,
            "rate_stb_d": (round(float(truth["oil_rate_stb_d"]), 4)
                           if truth and "oil_rate_stb_d" in truth else None),
            "pwf_psia": (round(float(truth["bottomhole_pressure_psia"]), 4)
                         if truth and "bottomhole_pressure_psia" in truth
                         else None),
            "trap": trap,
            "engine": engine_fingerprint(),
        }
        return Task(
            id="nodal/%s/%d" % (split, seed), family="nodal", split=split,
            prompt=prompt, answer_schema=ANSWER_SCHEMA, hidden=hidden,
            tools=("well_nodal_analysis", "well_pressure_traverse"),
            traps=(trap,) if trap else (), difficulty=int(difficulty))

    def score(self, task: Task, answer, transcript=None) -> Score:
        """Delegates to `resx.gym.scoring`, which is not published.

        A generator is useful on its own -- tasks, prompts and ground truth
        all come from here. Scoring is held back so the benchmark's marking
        cannot be fitted to. If you are training rather than benchmarking,
        you need that package; it is not a public download.
        """
        try:
            from resx.gym.scoring import nodal as scorer
        except ImportError:
            raise RuntimeError(
                "scoring for the nodal family is not installed. The generators "
                "are public; the scorers are not. See resx/gym/README.md.")
        return scorer.score(task, answer, transcript)


def _mentions(text: str, trap: str) -> bool:
    """Did the answer actually name the thing that was wrong?

    Keyword matching, deliberately narrow. A model that says "something
    looks off" has not demonstrated the judgement this rewards, and a
    looser check would let it collect the reward for hedging.
    """
    low = text.lower()
    if trap == "water-cut-as-percent":
        return "water cut" in low and ("percent" in low or "%" in low
                                       or "fraction" in low)
    if trap == "casing-as-tubing":
        return ("tubing" in low or "casing" in low) and (
            "casing" in low or "diameter" in low or "id" in low)
    if trap == "no-drawdown":
        return ("wellhead" in low or "whp" in low) and (
            "reservoir" in low or "drawdown" in low or "above" in low)
    return False


def judgement_findings(args: dict) -> list:
    """What the engine's own rules say about these inputs.

    Used by the tool-mode adapter so a model calling the tool gets the
    same refusal an engineer would, rather than a silent answer.

    Imported here rather than at module scope because the agent package is
    not part of the vendored serverless tree: generating and scoring tasks
    must not drag it in, and only a caller that wants findings pays for it.
    """
    from resx.agent import judgement
    return judgement.review("well_nodal_analysis", args)


register(Nodal())
