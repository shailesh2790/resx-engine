"""Rank what to do with a mature waterflood, and simulate every answer.

PRD v3's rule for the whole physical-AI layer, applied to the one place
mature fields keep their money: *a learned model may propose, but only the
physics engine may confirm*. Here that is literal. A CRM connectivity fit --
cheap, already in this package, and fitted to the flood's own history --
decides which candidates are worth trying. Every candidate it proposes is
then run through the full two-phase simulator before anyone sees it, and the
ranking is by simulated NPV, never by the screening model's own estimate.

That ordering is the whole design. Screening with a model is what makes the
search affordable; deciding with a model is what makes a recommendation
unauditable. The two are often conflated and the difference is the product.

**Why connectivity and not water cut alone.** A producer at 90% water cut
might be watering out from the aquifer, in which case shutting it in saves
nothing and loses its oil. The one worth shutting is the producer that is
*cycling injected water* -- high water cut *and* strongly connected to an
injector -- because there the water is being paid for twice, once to inject
and once to handle. Water cut alone cannot tell those apart. The CRM fit can,
because connectivity is exactly the quantity it estimates.

**NPV, discounted, with water costing money.** Oil revenue minus water
handling minus injection, discounted monthly. Water handling is the term that
makes a shut-in profitable and it is the one most screening tools leave out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .crm.fit import fit_crm
from .crm.model import WellField
from .waterflood import RelativePermeability, simulate_waterflood


@dataclass
class Economics:
    """What a barrel earns and what a barrel costs to move."""

    oil_price: float = 70.0
    water_cost: float = 1.5
    injection_cost: float = 0.8
    discount_rate: float = 0.10

    def __post_init__(self):
        if self.oil_price <= 0.0:
            raise ValueError("oil has to be worth something, got %r"
                             % (self.oil_price,))
        if self.water_cost < 0.0 or self.injection_cost < 0.0:
            raise ValueError("costs cannot be negative")
        if not -0.5 < self.discount_rate < 1.0:
            raise ValueError("discount rate %r is not plausible"
                             % (self.discount_rate,))


def net_present_value(result, econ: Economics) -> float:
    """Discounted cash flow over the simulated history, in dollars.

    Trapezoidal over the reported steps rather than a single end-of-life
    figure, because a plan that front-loads oil is worth more than one that
    produces the same barrels later, and that is most of the point of
    discounting at all.
    """
    days = result.times_days
    if days.size < 2:
        return 0.0
    oil = result.oil_rate.sum(axis=1)
    water = result.water_rate.sum(axis=1)
    injected = result.injection_rate.sum(axis=1)

    value = 0.0
    for step in range(days.size - 1):
        span = days[step + 1] - days[step]
        mid_years = 0.5 * (days[step] + days[step + 1]) / 365.0
        rate = (oil[step] * econ.oil_price
                - water[step] * econ.water_cost
                - injected[step] * econ.injection_cost)
        value += rate * span / (1.0 + econ.discount_rate) ** mid_years
    return float(value)


@dataclass
class Candidate:
    """One plan, and the simulation that judged it."""

    label: str
    why: str
    shut_in: list = field(default_factory=list)       # producer names
    injection_bpd: list = field(default_factory=list)  # per injector
    npv: float = 0.0
    oil_bbl: float = 0.0
    water_bbl: float = 0.0
    injected_bbl: float = 0.0
    mass_balance_error: float = 0.0
    result: object = None

    def describe(self) -> str:
        return "%s: NPV $%.1fM, %.0f bbl oil, %.0f bbl water" % (
            self.label, self.npv / 1e6, self.oil_bbl, self.water_bbl)


@dataclass
class OptimisationReport:
    """Every candidate, the winner, and what the screening model thought."""

    candidates: list = field(default_factory=list)
    baseline: Candidate = None
    connectivity: np.ndarray = None
    cycling_score: dict = field(default_factory=dict)
    water_cut: dict = field(default_factory=dict)
    crm_rmse: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def best(self) -> Candidate:
        return max(self.candidates, key=lambda c: c.npv) if self.candidates else None

    @property
    def uplift(self) -> float:
        if not self.best or not self.baseline:
            return 0.0
        return self.best.npv - self.baseline.npv

    def describe(self) -> str:
        if not self.best:
            return "no candidate completed"
        if self.best is self.baseline or self.uplift <= 0.0:
            return ("nothing beat carrying on as you are, across %d plans "
                    "simulated" % len(self.candidates))
        return ("%s is worth $%.1fM more than the current plan, across %d "
                "plans simulated" % (self.best.label, self.uplift / 1e6,
                                     len(self.candidates)))


def _screen(result, injector_names, producer_names) -> tuple:
    """Fit CRM to the flood's own history and rank producers by cycling.

    Returns the connectivity matrix, a cycling score per producer and the
    fit's RMSE, which is reported because a screening model that fitted badly
    should not be trusted to choose candidates and the caller deserves to
    know.
    """
    liquid = result.oil_rate + result.water_rate
    observed = WellField(
        times_days=result.times_days,
        injection=result.injection_rate,
        production=liquid,
        injector_names=list(injector_names),
        producer_names=list(producer_names))
    fit = fit_crm(observed, starts=6)
    connectivity = np.asarray(fit.parameters.connectivity, dtype=float)

    final_oil = result.oil_rate[-1]
    final_water = result.water_rate[-1]
    cut = final_water / np.maximum(final_oil + final_water, 1e-9)

    # Cycling is water cut weighted by how much injection this producer is
    # connected to. A high cut with no connection is an aquifer, and shutting
    # it in saves no injected water.
    share = connectivity.sum(axis=0) if connectivity.ndim == 2 else connectivity
    score = cut * share
    return connectivity, cut, score, float(fit.rmse)


def optimise_waterflood(
    grid,
    injectors: list,
    producers: list,
    rel: RelativePermeability = None,
    base_injection_bpd: float = 300.0,
    producer_bhp_psia: float = 1500.0,
    years: float = 10.0,
    report_days: float = 180.0,
    econ: Economics = None,
    max_shut_in: int = 3,
    snapshots: bool = False,
    on_candidate=None,
) -> OptimisationReport:
    """Screen with CRM, then simulate every candidate and rank by NPV."""
    rel = rel or RelativePermeability()
    econ = econ or Economics()
    if len(producers) < 2:
        raise ValueError(
            "optimising a flood means choosing between producers, so this "
            "needs at least two; got %d" % len(producers))
    if not injectors:
        raise ValueError("a waterflood needs at least one injector")

    days = years * 365.0
    report = OptimisationReport()
    n_inj = len(injectors)
    base_rates = [float(base_injection_bpd)] * n_inj

    def run(shut_in, rates, label, why) -> Candidate:
        keep = [w for w in producers if w.name not in shut_in]
        if not keep:
            raise ValueError("a plan cannot shut in every producer")
        result = simulate_waterflood(
            grid, injectors, keep, rel=rel,
            injection_bpd=list(rates), producer_bhp_psia=producer_bhp_psia,
            days=days, report_days=report_days, snapshots=snapshots)
        candidate = Candidate(
            label=label, why=why, shut_in=list(shut_in),
            injection_bpd=[float(r) for r in rates],
            npv=net_present_value(result, econ),
            oil_bbl=result.cumulative_oil_bbl,
            water_bbl=result.cumulative_water_bbl,
            injected_bbl=result.cumulative_injected_bbl,
            mass_balance_error=result.mass_balance_error,
            result=result if snapshots else None)
        report.candidates.append(candidate)
        if on_candidate:
            on_candidate(candidate, len(report.candidates))
        return candidate

    # --- the plan you are already on --------------------------------------
    report.baseline = run([], base_rates, "Current plan",
                          "Keep today's rates and every producer open")
    history = simulate_waterflood(
        grid, injectors, producers, rel=rel, injection_bpd=base_rates,
        producer_bhp_psia=producer_bhp_psia, days=days,
        report_days=report_days, snapshots=False)

    connectivity, cut, score, rmse = _screen(
        history, [w.name for w in injectors], [w.name for w in producers])
    report.connectivity = connectivity
    report.crm_rmse = rmse
    report.water_cut = {w.name: float(cut[i]) for i, w in enumerate(producers)}
    report.cycling_score = {w.name: float(score[i])
                            for i, w in enumerate(producers)}
    if rmse > 0.25 * float(np.mean(history.oil_rate + history.water_rate)):
        report.notes.append(
            "the screening fit is poor (RMSE %.1f bbl/d), so the candidates "
            "below are a weaker shortlist than usual. Every one of them was "
            "still fully simulated, so the ranking stands on the physics "
            "rather than on the fit." % rmse)

    # --- shut in the worst cyclers, one at a time -------------------------
    ranked = sorted(range(len(producers)), key=lambda i: -score[i])
    cyclers = [i for i in ranked if cut[i] > 0.5]
    best_shut: list = []
    best_npv = report.baseline.npv
    for count in range(1, min(max_shut_in, len(cyclers), len(producers) - 1) + 1):
        names = [producers[i].name for i in cyclers[:count]]
        candidate = run(
            names, base_rates, "Shut in " + ", ".join(names),
            "Highest water cut weighted by connectivity, so the water being "
            "handled is water that was paid to inject")
        if candidate.npv > best_npv:
            best_npv = candidate.npv
            best_shut = names

    # --- move injection away from the injectors feeding the cyclers -------
    if connectivity.ndim == 2 and connectivity.shape[0] == n_inj:
        waste = np.array([
            float(np.sum(connectivity[i] * cut * cut)
                  / max(np.sum(connectivity[i]), 1e-9))
            for i in range(n_inj)
        ])
    else:
        waste = np.zeros(n_inj)

    if n_inj >= 2 and np.ptp(waste) > 0.0:
        order = np.argsort(-waste)
        rebalanced = list(base_rates)
        moved = 0.0
        for i in order[: max(1, n_inj // 2)]:
            take = rebalanced[i] * 0.5
            rebalanced[i] -= take
            moved += take
        receivers = order[max(1, n_inj // 2):]
        for i in receivers:
            rebalanced[i] += moved / max(len(receivers), 1)
        run([], rebalanced, "Rebalance injection",
            "Half the water moved off the injectors whose connectivity points "
            "at the wettest producers, onto the ones that do not")
        if best_shut:
            run(best_shut, rebalanced, "Shut-ins and rebalance",
                "The best shut-in set, with injection moved off the wasteful "
                "injectors as well")

    # --- simply inject less ------------------------------------------------
    run([], [r * 0.7 for r in base_rates], "Inject 30% less",
        "Less water in means less water to handle; worth testing because the "
        "cheapest barrel of water is the one never injected")
    if best_shut:
        run(best_shut, [r * 0.7 for r in base_rates],
            "Shut-ins and 30% less injection",
            "Both levers at once")

    return report
