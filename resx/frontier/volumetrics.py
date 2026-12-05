"""Probabilistic volumes for a prospect nobody has drilled.

A deepwater exploration well under Samudra Manthan costs $125-150 million
and is decided on sparse seismic. The number that decides it is a volume
nobody can measure, so the honest output is a distribution rather than a
figure, and the distribution has to be built from the inputs rather than
asserted.

**P90 is the low number.** In petroleum convention P90 means "90% chance
of at least this much", so it is the 10th percentile of the distribution,
and P10 is the 90th. This is the opposite of the statistical convention
and it is the single most common way a volumetrics spreadsheet ends up
reporting its range backwards. The functions here name the convention in
their output rather than leaving the reader to infer it.

**The P50 of a product is not the product of the P50s.** Volume is a
product of six uncertain inputs, and multiplying their mid cases gives a
number with no percentile at all -- usually somewhere near the mean,
which for a lognormal product sits well above the median. There is no
closed form worth trusting here, so this samples.

**Sums do not work either.** Adding the P50s of twenty prospects does
not give the portfolio P50, and adding the P10s overstates the upside
badly, because the chance of every prospect coming in high at once is
negligible. Portfolio aggregation is done by sampling in `portfolio.py`
for that reason.

What this cannot do: tell you the inputs are right. Garbage in, a
beautifully characterised distribution of garbage out. The rules in
`risking.py` exist to argue with the inputs, which is the only defence.

Units are SI throughout -- cubic metres, metres, fractions -- with
reporting helpers for MMbbl and Bscf, because the sheet an Indian
operator files is metric and the sheet a partner reads is not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from resx.sim.units import BBL_PER_FT3, SCF_PER_M3

# Derived rather than restated, so there is one source of truth for the
# conversion. 1 m3 = 35.3147 ft3 x 0.1781076 bbl/ft3 = 6.2898 bbl.
BBL_PER_M3 = SCF_PER_M3 * BBL_PER_FT3

# The petroleum percentiles, as (label, percentile of the distribution).
# P90 is the 10th percentile: "90% chance of at least this much".
PERCENTILES = (("P90", 10.0), ("P50", 50.0), ("P10", 90.0))

DISTRIBUTIONS = ("lognormal", "normal", "triangular", "uniform", "fixed")


@dataclass
class Uncertain:
    """One input, and how little is known about it.

    Given as a low/mid/high triple in the units of the quantity, where
    low and high are the P90 and P10 -- the same convention as the
    output, so an engineer does not have to switch halfway through.

    The distribution matters and the default is deliberate. Area and
    gross rock volume are bounded below by zero and have a long upside
    tail, which is lognormal; porosity and net-to-gross are fractions
    bounded at both ends, for which a triangular is the honest choice
    because nobody has the data to justify anything smoother.
    """

    name: str
    low: float                       # P90: 90% chance of at least this
    mid: float                       # P50
    high: float                      # P10: 10% chance of at least this
    distribution: str = "lognormal"
    unit: str = ""

    def __post_init__(self):
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError("%s: unknown distribution %r; known are %s"
                             % (self.name, self.distribution,
                                ", ".join(DISTRIBUTIONS)))
        if self.distribution == "fixed":
            return
        if not self.low <= self.mid <= self.high:
            raise ValueError(
                "%s: low/mid/high must be ordered, got %g/%g/%g. In "
                "petroleum convention low is P90 and high is P10, so a "
                "reversed triple usually means the percentiles were read "
                "the statistical way round."
                % (self.name, self.low, self.mid, self.high))
        if self.low < 0.0:
            raise ValueError("%s: a negative volume input is not physical"
                             % self.name)

    @property
    def spread(self) -> float:
        """P10/P90, the number that says how much is actually known.

        A frontier prospect on thin seismic does not have a spread of
        two. Anything that narrow is false precision, and `risking.py`
        flags it.
        """
        return self.high / self.low if self.low > 0 else math.inf

    def sample(self, n: int, rng) -> np.ndarray:
        if self.distribution == "fixed":
            return np.full(n, float(self.mid))
        if self.distribution == "uniform":
            return rng.uniform(self.low, self.high, n)
        if self.distribution == "triangular":
            return rng.triangular(self.low, self.mid, self.high, n)
        if self.distribution == "normal":
            # The triple's own width sets sigma: P90 and P10 are +/-
            # 1.2816 sigma from the mean for a normal.
            sigma = (self.high - self.low) / (2 * 1.2815515655446004)
            drawn = rng.normal(self.mid, sigma, n)
            # A normal on a physical quantity can go negative, which is
            # not a modelling choice anyone made on purpose. Truncate
            # rather than silently returning impossible volumes.
            return np.clip(drawn, 0.0, None)

        # Lognormal: the mid is the median, and the P10/P90 ratio fixes
        # sigma, because ln(P10/P90) spans 2 x 1.2816 sigma.
        if self.low <= 0.0 or self.mid <= 0.0:
            raise ValueError("%s: a lognormal input needs a positive low "
                             "and mid; use 'triangular' for one that can "
                             "be zero" % self.name)
        sigma = math.log(self.high / self.low) / (2 * 1.2815515655446004)
        return rng.lognormal(math.log(self.mid), sigma, n)


@dataclass
class Prospect:
    """A deepwater prospect, as a frontier team would describe one.

    Gross rock volume is given directly rather than built from area and
    thickness, because on thin seismic the two are not independently
    known -- a mapped closure gives a volume, and splitting it into area
    and height invents a correlation the data does not support.
    """

    name: str
    basin: str
    phase: str                       # "oil" or "gas"
    grv_m3: Uncertain                # gross rock volume
    net_to_gross: Uncertain
    porosity: Uncertain
    water_saturation: Uncertain
    formation_volume_factor: Uncertain   # Bo (rm3/sm3) or Bg (rm3/sm3)
    recovery_factor: Uncertain
    water_depth_m: float = 0.0
    note: str = ""

    def __post_init__(self):
        if self.phase not in ("oil", "gas"):
            raise ValueError("%s: phase must be oil or gas, got %r"
                             % (self.name, self.phase))

    def inputs(self) -> tuple:
        return (self.grv_m3, self.net_to_gross, self.porosity,
                self.water_saturation, self.formation_volume_factor,
                self.recovery_factor)


@dataclass
class VolumeResult:
    """The distribution, and the inputs that built it."""

    prospect: str
    phase: str
    samples: int
    seed: int
    in_place_m3: dict = field(default_factory=dict)      # label -> value
    recoverable_m3: dict = field(default_factory=dict)
    in_place_mean_m3: float = 0.0
    recoverable_mean_m3: float = 0.0
    # Kept so the portfolio can aggregate by sampling rather than by
    # adding percentiles, which is the error this module exists to avoid.
    recoverable_draws: np.ndarray = field(default_factory=lambda: np.array([]))
    convention: str = ("P90 is the low estimate: 90% chance of at least "
                       "this much. P10 is the high estimate.")

    @property
    def recoverable_mmbbl(self) -> dict:
        return {k: v * BBL_PER_M3 / 1e6 for k, v in self.recoverable_m3.items()}

    def line(self) -> str:
        unit = "MMbbl" if self.phase == "oil" else "MMm3"
        scale = BBL_PER_M3 / 1e6 if self.phase == "oil" else 1e-6
        return "%s %s recoverable: P90 %.1f  P50 %.1f  P10 %.1f  %s" % (
            self.prospect, self.phase,
            self.recoverable_m3["P90"] * scale,
            self.recoverable_m3["P50"] * scale,
            self.recoverable_m3["P10"] * scale, unit)


def monte_carlo(prospect: Prospect, samples: int = 20_000,
                seed: int = 1) -> VolumeResult:
    """Sample the volume distribution for one prospect.

    Every input is drawn independently, which is an assumption and not a
    small one: porosity and net-to-gross are correlated in most real
    reservoirs, and ignoring that narrows the result. It is stated here
    rather than buried, and it is the conservative direction for a
    *range* claim only in one tail -- the mean moves little, the spread
    is understated. A frontier screening tool that pretended to know the
    correlation would be worse.
    """
    if samples < 1000:
        raise ValueError("a volumetric distribution on fewer than 1000 "
                         "samples has percentiles dominated by sampling "
                         "noise; got %d" % samples)
    rng = np.random.default_rng(seed)

    grv = prospect.grv_m3.sample(samples, rng)
    ntg = np.clip(prospect.net_to_gross.sample(samples, rng), 0.0, 1.0)
    phi = np.clip(prospect.porosity.sample(samples, rng), 0.0, 1.0)
    sw = np.clip(prospect.water_saturation.sample(samples, rng), 0.0, 1.0)
    fvf = prospect.formation_volume_factor.sample(samples, rng)
    rf = np.clip(prospect.recovery_factor.sample(samples, rng), 0.0, 1.0)

    # A formation volume factor of zero would divide the reservoir volume
    # by nothing. Guard rather than emit inf, which propagates silently
    # through a percentile and comes out as a very confident large number.
    fvf = np.where(fvf <= 1e-9, np.nan, fvf)

    in_place = grv * ntg * phi * (1.0 - sw) / fvf
    recoverable = in_place * rf

    in_place = in_place[np.isfinite(in_place)]
    recoverable = recoverable[np.isfinite(recoverable)]
    if recoverable.size < samples // 2:
        raise ValueError("more than half the samples were not finite; "
                         "check the formation volume factor input")

    return VolumeResult(
        prospect=prospect.name, phase=prospect.phase,
        samples=samples, seed=seed,
        in_place_m3={label: float(np.percentile(in_place, pct))
                     for label, pct in PERCENTILES},
        recoverable_m3={label: float(np.percentile(recoverable, pct))
                        for label, pct in PERCENTILES},
        in_place_mean_m3=float(np.mean(in_place)),
        recoverable_mean_m3=float(np.mean(recoverable)),
        recoverable_draws=recoverable)


def swanson_mean(result: VolumeResult) -> float:
    """Swanson's rule applied to the recoverable distribution.

    0.3 x P90 + 0.4 x P50 + 0.3 x P10, the approximation a screening
    sheet uses when it has no sampler. It is here to be *compared* with
    the sampled mean rather than used: for a strongly skewed lognormal
    it understates the mean, and seeing by how much is the argument for
    sampling at all.
    """
    r = result.recoverable_m3
    return 0.3 * r["P90"] + 0.4 * r["P50"] + 0.3 * r["P10"]
