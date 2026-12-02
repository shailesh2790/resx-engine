"""Dynacard diagnosis: name the fault from the shape of the card.

A surface dynamometer card -- position against load around one stroke --
plus the pump and rod-string spec. Name the fault, estimate pump fillage,
and say how much production is being lost.

The cards are the engine's own: `surface_card_for` solves the rod string
for a given fault and severity, so the ground truth is not a label someone
attached to a picture, it is the condition the wave equation was solved
under.

**Confusable faults earn partial credit, on purpose.** Fluid pound and gas
interference look alike on a surface card and are often argued about by
people who pull wells for a living. Scoring them as equally wrong as
calling a worn pump a parted rod would teach the model that the distinction
between a near miss and a nonsense answer does not matter. It does: the
first gets a second look, the second gets a rig.

**Why this family matters commercially.** Rod pump is the capability ResX
cannot validate at all -- no open labelled dynamometer set exists anywhere
in the world. A model trained here learns from physics rather than from
labels nobody has, which is the only route open until an operator shares
cards.
"""
from __future__ import annotations

import numpy as np

from resx.gym.core import Score, Task, register, within
from resx.rodpump.rodstring import taper_86
from resx.rodpump.synthetic import (FAULTS, PumpSpec, surface_card_for,
                                    true_fillage)
from resx.sim.provenance import engine_fingerprint

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "fault": {"type": "string", "enum": list(FAULTS)},
        "fillage": {"type": "number"},
        "lost_bpd": {"type": "number"},
        "action": {"type": "string"},
    },
    "required": ["fault"],
}

# Faults that genuinely look alike on a surface card. Naming one of a pair
# when the other is true is a near miss, not a nonsense answer.
NEIGHBOURS = {
    frozenset({"fluid_pound", "gas_interference"}),
    frozenset({"traveling_valve_leak", "standing_valve_leak"}),
    frozenset({"worn_pump", "traveling_valve_leak"}),
    frozenset({"pump_tagging", "tubing_movement"}),
}


def _spec(rng) -> PumpSpec:
    return PumpSpec(
        plunger_diameter_in=round(float(rng.uniform(1.25, 2.25)), 3),
        net_lift_ft=round(float(rng.uniform(2000, 7000)), 0),
        stroke_in=round(float(rng.uniform(64, 168)), 1),
        strokes_per_minute=round(float(rng.uniform(4, 12)), 2))


class Dynacard:
    name = "dynacard"

    def generate(self, seed: int, split: str, difficulty: int = 1) -> Task:
        rng = np.random.default_rng(seed)
        fault = FAULTS[int(rng.integers(0, len(FAULTS)))]
        severity = round(float(rng.uniform(0.1, 0.9)), 3)
        spec = _spec(rng)
        string = taper_86(spec.net_lift_ft + float(rng.uniform(0, 800)))
        samples = 32 if difficulty == 1 else (48 if difficulty == 2 else 64)

        surface, _down = surface_card_for(fault, string, spec,
                                          samples=samples, severity=severity,
                                          rng=np.random.default_rng(seed + 1))
        position = np.asarray(surface.position_in, dtype=float)
        load = np.asarray(surface.load_lb, dtype=float)
        if difficulty >= 2:
            # Measurement noise on the load cell, which is what a real card
            # carries. The truth is unchanged: the fault is what it is.
            load = load + np.random.default_rng(seed + 2).normal(
                0.0, 0.004 * float(np.ptp(load)), size=load.shape)

        fillage = round(float(true_fillage(fault, severity)), 4)
        displacement = float(spec.displacement_bbl_per_day())
        lost = round(displacement * (1.0 - fillage), 4)

        card = [[round(float(p), 2), round(float(l), 1)]
                for p, l in zip(position, load)]
        prompt = (
            "Diagnose this rod pump from its surface dynamometer card.\n\n"
            "Pump: %g in plunger, %g in stroke, %g SPM, net lift %g ft.\n"
            "Rod string: 86 taper, %g ft.\n"
            "Full-displacement rate at 100%% fillage: %.1f bbl/d.\n\n"
            "Card, as [position in, load lb] around one stroke:\n%s\n\n"
            "Return JSON in a fenced block: fault (one of %s), fillage "
            "(0 to 1), lost_bpd, action."
            % (spec.plunger_diameter_in, spec.stroke_in,
               spec.strokes_per_minute, spec.net_lift_ft,
               round(string.length_ft, 0) if hasattr(string, "length_ft")
               else spec.net_lift_ft,
               displacement, card, ", ".join(FAULTS)))

        hidden = {"fault": fault, "severity": severity, "fillage": fillage,
                  "lost_bpd": lost, "displacement_bbl_d": round(displacement, 4),
                  "engine": engine_fingerprint()}
        return Task(id="dynacard/%s/%d" % (split, seed), family="dynacard",
                    split=split, prompt=prompt, answer_schema=ANSWER_SCHEMA,
                    hidden=hidden, tools=("well_integrity_assess",),
                    difficulty=int(difficulty))

    def score(self, task: Task, answer, transcript=None) -> Score:
        """Delegates to `resx.gym.scoring`, which is not published.

        A generator is useful on its own -- tasks, prompts and ground truth
        all come from here. Scoring is held back so the benchmark's marking
        cannot be fitted to. If you are training rather than benchmarking,
        you need that package; it is not a public download.
        """
        try:
            from resx.gym.scoring import dynacard as scorer
        except ImportError:
            raise RuntimeError(
                "scoring for the dynacard family is not installed. The generators "
                "are public; the scorers are not. See resx/gym/README.md.")
        return scorer.score(task, answer, transcript)


register(Dynacard())
