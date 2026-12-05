"""Which ten of forty to drill, and whether to shoot seismic first.

Two decisions, and the second is the one most exploration tools get
wrong.

**Ranking.** Forty prospects, a budget for ten wells. Ranking on volume
drills the big risky ones; ranking on chance of success drills the small
safe ones; ranking on expected value is right but hides that two
prospects with the same expected value can be very different bets. So
this ranks on expected value and reports, beside it, the capital at risk
and the chance the whole programme returns nothing -- which is the number
a board actually asks about and which no single-prospect metric contains.

**Value of information.** "Shoot more 3D or drill now" is a decision
analysis question, not a geology question, and it has a counter-intuitive
answer that matters: *information is worth nothing if it will not change
the decision.* If a prospect is worth drilling whatever the survey says,
the survey has no decision value, however much it would improve the
estimate. Teams routinely buy data in that situation because better
knowledge feels like better practice. The function here returns zero for
it, says why, and that single result is probably the most money this
module can save.

The test is treated as imperfect and must be: a survey that always
reveals the truth is not a survey. Sensitivity and specificity are
required inputs with no defaults worth trusting, because a 3D survey
over a frontier closure is perhaps 0.8/0.7, and assuming 0.95/0.95
manufactures value that is not there.

Aggregation across prospects is done by **sampling, not by adding
percentiles**. Adding each prospect's P10 gives a portfolio upside that
requires every prospect to come in high simultaneously, which for twenty
independent prospects is a probability with a lot of zeros after the
decimal point.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from resx.frontier.economics import Development, Terms, well_case


@dataclass
class Survey:
    """An imperfect test, which is the only kind there is.

    sensitivity: P(survey says good | prospect is good)
    specificity: P(survey says bad  | prospect is bad)

    A survey with sensitivity and specificity both 1.0 is rejected
    rather than allowed, because it is not a survey and the value of
    information it implies is the whole value of the prospect. Frontier
    3D over a mapped closure is nearer 0.75-0.85 sensitivity and
    0.6-0.75 specificity: it resolves the trap well and says much less
    about charge.
    """

    name: str
    cost_musd: float
    sensitivity: float
    specificity: float
    months: int = 0

    def __post_init__(self):
        for label, value in (("sensitivity", self.sensitivity),
                             ("specificity", self.specificity)):
            if not 0.0 < value < 1.0:
                raise ValueError(
                    "%s must be strictly between 0 and 1, got %g. A perfect "
                    "test is not a survey, and modelling one invents the "
                    "value of information rather than estimating it."
                    % (label, value))
        if self.sensitivity + self.specificity <= 1.0:
            raise ValueError(
                "sensitivity + specificity must exceed 1, got %g. Below "
                "that the test is worse than a coin and the posterior "
                "moves the wrong way."
                % (self.sensitivity + self.specificity))
        if self.cost_musd < 0.0:
            raise ValueError("survey cost cannot be negative")


@dataclass
class InformationValue:
    """Whether the survey is worth shooting, and why."""

    prospect: str
    survey: str
    prior_cos: float
    p_positive: float
    posterior_if_positive: float
    posterior_if_negative: float
    ev_without_survey: float
    ev_with_survey: float
    value_of_information_musd: float
    survey_cost_musd: float
    net_value_musd: float
    decision: str
    reason: str
    drill_if_positive: bool = False
    drill_if_negative: bool = False

    @property
    def worth_shooting(self) -> bool:
        return self.net_value_musd > 0.0

    def line(self) -> str:
        return ("%s / %s: VOI $%.0fM, cost $%.0fM -> %s"
                % (self.prospect, self.survey,
                   self.value_of_information_musd, self.survey_cost_musd,
                   self.decision))


def value_of_information(prospect_name: str, prior_cos: float,
                         recoverable_mmbbl_mean: float, survey: Survey,
                         well_cost_musd: float = 140.0,
                         terms: Terms = None,
                         development: Development = None) -> InformationValue:
    """Shoot the survey, or drill on what is known.

    The arithmetic is Bayes on the survey outcome, then the best decision
    under each posterior. Without the survey there is one choice: drill
    if expected value is positive, otherwise walk, which is worth
    max(EV, 0) because walking away is free. With the survey there are
    two branches and the right to decide differently in each, and the
    difference between those two expectations is the value of the
    information. The survey's own cost is then subtracted.
    """
    if not 0.0 < prior_cos < 1.0:
        raise ValueError("prior chance of success must be strictly between "
                         "0 and 1 for a survey to inform it, got %g"
                         % prior_cos)
    terms = terms or Terms()
    development = development or Development()

    def ev(cos: float) -> float:
        return well_case(prospect_name, cos, recoverable_mmbbl_mean,
                         well_cost_musd, terms, development
                         ).expected_value_musd

    # P(positive) = P(pos|good)P(good) + P(pos|bad)P(bad)
    p_pos = (survey.sensitivity * prior_cos
             + (1.0 - survey.specificity) * (1.0 - prior_cos))
    p_neg = 1.0 - p_pos

    post_pos = (survey.sensitivity * prior_cos / p_pos) if p_pos > 0 else 0.0
    post_neg = ((1.0 - survey.sensitivity) * prior_cos / p_neg
                if p_neg > 0 else 0.0)

    ev_prior = ev(prior_cos)
    # Walking away is always available and costs nothing, so the value of
    # a branch is never below zero.
    without = max(ev_prior, 0.0)

    ev_pos = ev(post_pos) if post_pos > 0 else -terms.operator_cost(well_cost_musd)
    ev_neg = ev(post_neg) if post_neg > 0 else -terms.operator_cost(well_cost_musd)
    with_survey = p_pos * max(ev_pos, 0.0) + p_neg * max(ev_neg, 0.0)

    drill_pos = ev_pos > 0.0
    drill_neg = ev_neg > 0.0

    voi = with_survey - without

    # When both branches lead to the same decision the value of
    # information is exactly zero, and that is provable rather than
    # approximate: expected value is linear in chance of success, and by
    # the law of total probability the two posteriors average back to the
    # prior. So the expectation is unchanged and only floating point
    # separates the two numbers. Returning "-0.4" here would invite
    # someone to read a tiny negative as a real result, when the honest
    # statement is that the survey changes nothing.
    if drill_pos == drill_neg:
        voi = 0.0
    else:
        # Information cannot have negative value: the option to ignore
        # the survey is always available. Anything below zero is
        # arithmetic noise.
        voi = max(voi, 0.0)

    net = voi - survey.cost_musd

    # The result worth the module: a test that cannot change the decision
    # has no decision value, whatever it would do for the estimate.
    if drill_pos == drill_neg:
        reason = ("the decision is the same either way -- %s on both "
                  "outcomes -- so the survey cannot change what you do and "
                  "its decision value is zero, however much it would "
                  "improve the estimate"
                  % ("drill" if drill_pos else "walk away"))
        decision = "drill now" if drill_pos else "drop the prospect"
    elif net > 0.0:
        reason = ("the survey changes the decision often enough to be worth "
                  "more than it costs: $%.0fM of decision value against "
                  "$%.0fM" % (voi, survey.cost_musd))
        decision = "shoot the survey"
    else:
        reason = ("the survey would change the decision, but not often "
                  "enough to pay for itself: $%.0fM of decision value "
                  "against $%.0fM" % (voi, survey.cost_musd))
        decision = "drill now" if ev_prior > 0 else "drop the prospect"

    return InformationValue(
        prospect=prospect_name, survey=survey.name, prior_cos=prior_cos,
        p_positive=p_pos, posterior_if_positive=post_pos,
        posterior_if_negative=post_neg,
        ev_without_survey=without, ev_with_survey=with_survey,
        value_of_information_musd=voi, survey_cost_musd=survey.cost_musd,
        net_value_musd=net, decision=decision, reason=reason,
        drill_if_positive=drill_pos, drill_if_negative=drill_neg)


@dataclass
class Programme:
    """A drilling programme, and the honest odds on it."""

    wells: int
    budget_musd: float
    chosen: list = field(default_factory=list)      # WellCase, in order
    deferred: list = field(default_factory=list)
    expected_value_musd: float = 0.0
    expected_value_gross_musd: float = 0.0
    capital_at_risk_musd: float = 0.0
    subsidy_musd: float = 0.0
    chance_of_no_discovery: float = 0.0
    expected_discoveries: float = 0.0
    subsidy_dependent: list = field(default_factory=list)

    def line(self) -> str:
        return ("%d wells, $%.0fM at risk, EV $%+.0fM (gross $%+.0fM), "
                "%.0f%% chance of nothing, %.1f discoveries expected%s"
                % (len(self.chosen), self.capital_at_risk_musd,
                   self.expected_value_musd, self.expected_value_gross_musd,
                   100 * self.chance_of_no_discovery,
                   self.expected_discoveries,
                   "  [%d subsidy-dependent]" % len(self.subsidy_dependent)
                   if self.subsidy_dependent else ""))


def rank(cases: list, wells: int = 10,
         budget_musd: float = 0.0) -> Programme:
    """Choose the programme, and say what it is actually a bet on.

    Ranked by expected value, which is the right single criterion. The
    two numbers reported beside it are the ones expected value hides:
    the capital at risk, and the probability the entire programme
    returns nothing. Ten wells at 15% each have a 20% chance of no
    discovery at all, and a board that has not been told that number
    will hear about it the hard way.

    Assumes prospect outcomes are independent. In one basin sharing one
    unproven source rock they are emphatically not, and the real chance
    of a dry programme is higher than this -- a correlated play either
    works or does not. The number here is therefore a floor, and it is
    labelled as one rather than presented as the answer.
    """
    drillable = [c for c in cases if c.expected_value_musd > 0.0]
    rejected = [c for c in cases if c.expected_value_musd <= 0.0]

    ordered = sorted(drillable, key=lambda c: -c.expected_value_musd)

    chosen = []
    spent = 0.0
    for case in ordered:
        if len(chosen) >= wells:
            break
        if budget_musd > 0.0 and spent + case.operator_cost_musd > budget_musd:
            continue
        chosen.append(case)
        spent += case.operator_cost_musd

    deferred = [c for c in ordered if c not in chosen] + rejected

    dry = 1.0
    for case in chosen:
        dry *= (1.0 - case.chance_of_success)

    return Programme(
        wells=wells, budget_musd=budget_musd,
        chosen=chosen, deferred=deferred,
        expected_value_musd=sum(c.expected_value_musd for c in chosen),
        expected_value_gross_musd=sum(c.expected_value_gross_musd
                                      for c in chosen),
        capital_at_risk_musd=spent,
        subsidy_musd=sum(c.subsidy_musd for c in chosen),
        chance_of_no_discovery=dry,
        expected_discoveries=sum(c.chance_of_success for c in chosen),
        # Reported at programme level as well as per well, because one
        # subsidy-dependent well is a judgement call and a programme made
        # mostly of them is a different conversation entirely.
        subsidy_dependent=[c.prospect for c in chosen if c.subsidy_dependent])


def aggregate(results: list, chances: list, seed: int = 1,
              samples: int = 20_000) -> dict:
    """Portfolio recoverable volume, by sampling rather than by adding.

    Each prospect contributes its own volume distribution multiplied by
    a Bernoulli draw on its chance of success, which is what makes this
    different from summing percentiles: in any one trial most prospects
    contribute nothing, and the portfolio P10 is driven by which ones
    happen to work rather than by all of them working at once.

    `results` are VolumeResult objects and `chances` their chances of
    success, in the same order.
    """
    if len(results) != len(chances):
        raise ValueError("one chance of success per prospect: %d results, "
                         "%d chances" % (len(results), len(chances)))
    if not results:
        return {"P90": 0.0, "P50": 0.0, "P10": 0.0, "mean": 0.0,
                "chance_of_nothing": 1.0}

    rng = np.random.default_rng(seed)
    total = np.zeros(samples)
    found_any = np.zeros(samples, dtype=bool)

    for result, cos in zip(results, chances):
        draws = result.recoverable_draws
        if draws.size == 0:
            raise ValueError("%s has no retained draws; aggregate needs the "
                             "samples, not the percentiles" % result.prospect)
        # Resample the prospect's own draws so the portfolio does not
        # need every prospect run at the same sample count.
        picked = draws[rng.integers(0, draws.size, samples)]
        works = rng.random(samples) < cos
        total += np.where(works, picked, 0.0)
        found_any |= works

    return {
        "P90": float(np.percentile(total, 10.0)),
        "P50": float(np.percentile(total, 50.0)),
        "P10": float(np.percentile(total, 90.0)),
        "mean": float(np.mean(total)),
        "chance_of_nothing": float(1.0 - found_any.mean()),
        "samples": samples,
        "convention": "P90 is the low estimate: 90% chance of at least this",
    }
