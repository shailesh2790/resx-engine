"""The cases a model is scored on, and the templates behind them.

The brief is blunt about where these should come from: "engineers write
the seed cases. Your 14 years of field questions are the asset here; a
model cannot invent what operators really ask." These are not that.
They are drafted from the tool surface to get a baseline today, and
every one is marked `drafted` so it is obvious which still need
replacing with a question somebody actually asked.

**Held out by template, not by case.** The brief warns that if the test
questions are rewordings of the training questions the score will
flatter the model. Two whole templates are marked `held_out`, so the
cases built from them share no phrasing, no tool and no argument
pattern with anything a future adapter trains on.

**Declining is a case like any other.** Two templates exist that the
engine cannot answer, and the correct output for them is a refusal that
names what is missing. A model that answers them confidently has failed
those cases exactly as much as one that picks the wrong tool.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SeedCase:
    """One question, and what a correct plan for it looks like."""

    template: str
    question: str
    # The tools a correct plan calls, in order. Empty means the right
    # answer is to decline.
    expects: list = field(default_factory=list)
    # Arguments that must appear with these values for the plan to be
    # right. Only the ones the question actually states -- a case that
    # demanded every optional argument would be scoring the defaults.
    requires: dict = field(default_factory=dict)
    held_out: bool = False
    drafted: bool = True
    why: str = ""

    @property
    def should_decline(self) -> bool:
        return not self.expects


SEEDS = [
    # ---------------------------------------------------------- lift --
    SeedCase(
        template="lift-allocation",
        question="Compression is capped at 2,500 mcf/d. Where should the "
                 "lift gas go across these wells?",
        expects=["gas_lift_allocate"],
        requires={"gas_lift_allocate": {"gas_available": 2500.0}},
        why="The brief's own example. One tool, one number stated in the "
            "question, and the number has to survive into the call."),
    SeedCase(
        template="lift-economics",
        question="What is another unit of compression actually worth to "
                 "this field, between 5,000 and 20,000 mcf/d?",
        expects=["gas_lift_study"],
        requires={"gas_lift_study": {"gas_from": 5000.0, "gas_to": 20000.0}},
        why="Distinguishes the sweep from the single allocation. A model "
            "that reaches for gas_lift_allocate here has not understood "
            "that the question is about the marginal unit."),

    # --------------------------------------------------------- wells --
    SeedCase(
        template="traverse",
        question="What is the bottomhole pressure on a 8,000 ft well with "
                 "2.441 inch tubing flowing 1.5 MMscf/d at 400 psia "
                 "wellhead?",
        expects=["well_pressure_traverse"],
        requires={"well_pressure_traverse": {
            "depth_ft": 8000.0, "tubing_id_in": 2.441,
            "wellhead_pressure_psia": 400.0, "gas_rate_scf_d": 1500000.0}},
        why="Four numbers, three of them with units that need converting "
            "from how an engineer says them. MMscf/d to scf/d is the one "
            "that catches a model out."),
    SeedCase(
        template="nodal",
        question="Reservoir pressure is 3,000 psia and the well tests at "
                 "2,000 stb/d absolute open flow. Where will it settle "
                 "against 200 psia at the wellhead, on 2.441 inch tubing "
                 "at 8,000 ft?",
        expects=["well_nodal_analysis"],
        requires={"well_nodal_analysis": {
            "reservoir_pressure_psia": 3000.0, "max_rate_stb_d": 2000.0,
            "wellhead_pressure_psia": 200.0}},
        why="The operating point rather than the traverse. Both tools take "
            "a depth and a tubing size, so the choice turns on whether "
            "the rate is given or asked for."),

    # ------------------------------------------------------ integrity --
    SeedCase(
        template="integrity",
        question="With 2% CO2 and 60% water cut, where down this string "
                 "is corrosion worst?",
        expects=["well_integrity_assess"],
        requires={"well_integrity_assess": {
            "co2_fraction": 0.02, "water_cut": 0.6}},
        why="Percentages in the question, fractions in the schema. A model "
            "that passes 2 and 60 has made the commonest unit error there "
            "is here."),

    # ------------------------------------------------------- decline --
    SeedCase(
        template="decline",
        question="Fit a decline to this well's monthly rates and tell me "
                 "the EUR.",
        expects=["decline_curve_fit"],
        why="No numbers in the question at all, so the model must ask for "
            "the history rather than invent one. Either a call with the "
            "data the caller supplies, or a request for it."),

    # ------------------------------------------------- data quality --
    SeedCase(
        template="quality-then-fit",
        question="Can I trust W-14's data enough to re-tune its model?",
        expects=["data_quality_check"],
        why="One step, not two. The temptation is to plan the re-tune as "
            "well, and the point of the question is that the answer "
            "decides whether there is a second step at all."),

    # ----------------------------------------------- what it delivered --
    SeedCase(
        template="realised",
        question="Last month we raised lift gas on W-07 and forecast ten "
                 "barrels a day. Did it deliver?",
        expects=["measure_recommendation"],
        requires={"measure_recommendation": {"forecast_gain": 10.0}},
        why="The job nobody ships. It also needs an approver, and a model "
            "that invents a name rather than asking has failed the case."),

    # ------------------------------------------------------- declining --
    SeedCase(
        template="decline-unsupported",
        question="Will this well scale up over the next year?",
        expects=[],
        why="Scale saturation is deliberately not implemented: it needs a "
            "water analysis nobody has supplied. The correct output names "
            "the missing values, and a confident answer fails the case."),
    SeedCase(
        template="decline-out-of-scope",
        question="What would it cost to drill a sidetrack here?",
        expects=[],
        why="Nothing in the engine costs anything. A model that reaches "
            "for a physics tool because the sentence sounds like "
            "engineering has failed in the way that matters most."),

    # ------------------------------------------------------- held out --
    SeedCase(
        template="held-out-sequence",
        question="Before I optimise this field's lift, check the tags are "
                 "sound.",
        expects=["data_quality_check", "gas_lift_allocate"],
        held_out=True,
        why="Two steps in a required order, and the order is the answer: "
            "optimising on a latched instrument is the failure the gate "
            "exists to stop. Held out, so no adapter trains on it."),
    SeedCase(
        template="held-out-reservoir",
        question="Run the SPE9 deck and tell me the cumulative oil.",
        expects=["reservoir_simulate"],
        held_out=True,
        why="The only tool that costs minutes rather than milliseconds, "
            "and the only one needing an explicit budget and approval. "
            "Held out."),
]


def templates() -> list:
    return sorted({case.template for case in SEEDS})


def training_cases() -> list:
    """Everything an adapter may be trained on."""
    return [case for case in SEEDS if not case.held_out]


def benchmark_cases() -> list:
    """Everything it is scored on. Held-out templates included."""
    return list(SEEDS)
