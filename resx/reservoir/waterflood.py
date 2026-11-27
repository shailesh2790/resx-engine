"""Two-phase waterflood on a grid, and the analytic answer it must reproduce.

PRD v3's first reservoir requirement. The app has material balance and a
coupled tank model, and nothing that moves a water front through rock -- so
the one place in production engineering where the money sits in mature fields
has no simulator behind it.

**Built on the grid that is already here.** `synthetic.py` has the harmonic
face transmissibilities, the Peaceman well index and the sparse pressure
operator, all of them already exercised by the CRM tests. This module adds
the two things a waterflood needs that single-phase flow does not: relative
permeability, and saturation transport. Reusing the pressure machinery rather
than writing a second copy is the difference between one validated grid and
two grids that disagree.

**IMPES, stated plainly.** Pressure is solved implicitly with total mobility
frozen at the current saturation; saturation is then advanced explicitly by
upwind fractional flow, in substeps short enough to satisfy the CFL limit of
the fastest-moving saturation. That is the standard scheme for this problem
and it is chosen for a reason: fully implicit would let a timestep smear the
front, and the front is the answer. The cost is that the substep count is
set by the physics rather than by the caller.

**Incompressible.** Water and oil are taken as incompressible and the rock
rigid, which is the usual waterflood assumption and the one that makes the
pressure equation elliptic rather than parabolic. `synthetic.py` keeps its
slightly-compressible single-phase solve for the CRM fixtures; this is a
different physics for a different question, and the two are not merged for
that reason.

**What makes it checkable.** Three independent tests, none of them against
this code's own output:

  * Buckley-Leverett. In one dimension with constant injection the front
    saturation and position have a closed-form answer from the Welge tangent
    construction. `buckley_leverett` computes it, and the simulator has to
    land on it.
  * Mass balance. Water in place has to change by exactly what was injected
    minus what was produced, to machine precision.
  * The single-phase limit. With linear relative permeability and equal
    viscosities the total mobility is constant, the pressure equation becomes
    the one `synthetic.py` already solves, and the two must agree.

Units are field throughout -- psi, days, bbl, ft, md, cp -- matching the rest
of the reservoir package.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from .synthetic import DARCY_FIELD, Grid, Well, _transmissibilities, _well_index

# Barrels per cubic foot, for pore volume.
BBL_PER_FT3 = 1.0 / 5.615


# ------------------------------------------------- relative permeability --


@dataclass
class RelativePermeability:
    """Corey curves, and the fractional flow they imply.

    Corey rather than a table because a table needs data nobody has for a
    sector model, and because the exponents are the two numbers an engineer
    actually argues about. A table reader belongs here later; it does not
    change anything below it.
    """

    swc: float = 0.2            # irreducible water
    sor: float = 0.2            # residual oil
    nw: float = 2.0             # water exponent
    no: float = 2.0             # oil exponent
    krw_max: float = 0.4        # water endpoint, at 1 - sor
    kro_max: float = 0.9        # oil endpoint, at swc
    mu_water_cp: float = 0.5
    mu_oil_cp: float = 3.0

    def __post_init__(self):
        if not 0.0 <= self.swc < 1.0 - self.sor <= 1.0:
            raise ValueError(
                "connate water %g and residual oil %g leave no movable range"
                % (self.swc, self.sor))
        if self.nw <= 0.0 or self.no <= 0.0:
            raise ValueError("Corey exponents must be positive")
        if self.mu_water_cp <= 0.0 or self.mu_oil_cp <= 0.0:
            raise ValueError("viscosities must be positive")

    @property
    def movable(self) -> float:
        return 1.0 - self.swc - self.sor

    def normalised(self, sw):
        """Water saturation on 0..1 across the movable range."""
        return np.clip((np.asarray(sw, dtype=float) - self.swc) / self.movable,
                       0.0, 1.0)

    def water(self, sw):
        return self.krw_max * self.normalised(sw) ** self.nw

    def oil(self, sw):
        return self.kro_max * (1.0 - self.normalised(sw)) ** self.no

    def mobility_water(self, sw):
        return self.water(sw) / self.mu_water_cp

    def mobility_oil(self, sw):
        return self.oil(sw) / self.mu_oil_cp

    def total_mobility(self, sw):
        return self.mobility_water(sw) + self.mobility_oil(sw)

    def fractional_flow(self, sw):
        """Water cut at the face, fw = lambda_w / lambda_t.

        Guarded where both phases are immobile -- below connate water and
        above residual oil the total mobility is zero and the ratio is 0/0.
        Returning the endpoint value there is what keeps a cell that has not
        yet been reached from contributing NaN to its neighbour's flux.
        """
        sw = np.asarray(sw, dtype=float)
        lw = self.mobility_water(sw)
        lt = self.total_mobility(sw)
        out = np.divide(lw, lt, out=np.zeros_like(lw, dtype=float),
                        where=lt > 0.0)
        return np.where(lt > 0.0, out, np.where(sw > 0.5, 1.0, 0.0))

    def dfw_dsw(self, sw, step: float = 1e-6):
        """Slope of fractional flow, by central difference.

        Analytic for Corey is possible and not worth it: the expression is
        long enough to get wrong, this is called on a grid of a few hundred
        points when building the analytic solution, and a central difference
        on a smooth function is accurate to the fifth decimal.
        """
        sw = np.asarray(sw, dtype=float)
        return (self.fractional_flow(sw + step)
                - self.fractional_flow(sw - step)) / (2.0 * step)


# ------------------------------------------------- Buckley-Leverett ------


@dataclass
class FrontSolution:
    """The closed-form answer a 1D waterflood has to reproduce."""

    shock_saturation: float
    shock_speed_dfw: float
    breakthrough_days: float
    front_position_ft: float

    def describe(self) -> str:
        return ("shock at Sw = %.4f, df/dS = %.4f, breakthrough at %.2f days"
                % (self.shock_saturation, self.shock_speed_dfw,
                   self.breakthrough_days))


def buckley_leverett(rel: RelativePermeability, length_ft: float,
                     area_ft2: float, porosity: float,
                     injection_bpd: float, days: float = 0.0) -> FrontSolution:
    """Welge's tangent construction, then the front it implies.

    The shock saturation is where a line from connate water is tangent to the
    fractional-flow curve: fw(Sf) / (Sf - Swc) = dfw/dS at Sf. Solved by
    scanning the movable range and refining, rather than by Newton, because
    the function is cheap and the bracket is known -- and a derivative-based
    search on a curve with an inflection can converge on the wrong side of
    it.
    """
    if length_ft <= 0.0 or area_ft2 <= 0.0 or porosity <= 0.0:
        raise ValueError("geometry and porosity must be positive")
    if injection_bpd <= 0.0:
        raise ValueError("injection rate must be positive")

    lo = rel.swc + 1e-6
    hi = 1.0 - rel.sor - 1e-6
    scan = np.linspace(lo, hi, 2001)
    secant = rel.fractional_flow(scan) / (scan - rel.swc)
    slope = rel.dfw_dsw(scan)
    # The tangent point is where the secant from Swc stops exceeding the
    # local slope. Taking the last crossing rather than the first keeps it
    # on the upper branch, which is the physical shock.
    gap = secant - slope
    crossings = np.flatnonzero(np.sign(gap[:-1]) != np.sign(gap[1:]))
    if crossings.size:
        i = int(crossings[-1])
        a, b = float(scan[i]), float(scan[i + 1])

        def gap_at(value: float) -> float:
            return float(rel.fractional_flow(value) / (value - rel.swc)
                         - rel.dfw_dsw(value))

        # Bisect on the sign at `a` rather than assuming which way the gap
        # runs. Written the other way it converged on a bracket endpoint
        # instead of the root -- 0.1% off, which looks like rounding and is
        # not, and which the tangency test is there to catch.
        ga = gap_at(a)
        for _ in range(80):
            mid = 0.5 * (a + b)
            gm = gap_at(mid)
            if (gm > 0.0) == (ga > 0.0):
                a, ga = mid, gm
            else:
                b = mid
        shock = 0.5 * (a + b)
    else:
        # No tangent inside the range: the curve is convex throughout and
        # the front is a rarefaction reaching the outlet at Sw = 1 - sor.
        shock = hi

    dfw = float(rel.dfw_dsw(shock))
    pore_volume_bbl = length_ft * area_ft2 * porosity * BBL_PER_FT3
    # Front position: x = (q t / (A phi)) * df/dS, in consistent units.
    velocity_ft_day = (injection_bpd / BBL_PER_FT3) / (area_ft2 * porosity)
    breakthrough = length_ft / (velocity_ft_day * dfw) if dfw > 0.0 else math.inf
    position = velocity_ft_day * dfw * days if days > 0.0 else 0.0

    return FrontSolution(shock_saturation=float(shock), shock_speed_dfw=dfw,
                         breakthrough_days=float(breakthrough),
                         front_position_ft=float(min(position, length_ft)))


# ----------------------------------------------------------- the solver --


@dataclass
class WaterfloodResult:
    """Rates and saturations over time, with the balance that checks them."""

    times_days: np.ndarray
    injector_names: list = field(default_factory=list)
    producer_names: list = field(default_factory=list)
    # [step, producer] in bbl/day
    oil_rate: np.ndarray = None
    water_rate: np.ndarray = None
    injection_rate: np.ndarray = None
    bottomhole_psia: np.ndarray = None
    average_pressure_psia: np.ndarray = None
    saturation: list = field(default_factory=list)   # [(t, (ny, nx))]
    pressure: list = field(default_factory=list)     # [(t, (ny, nx))]
    cumulative_oil_bbl: float = 0.0
    cumulative_water_bbl: float = 0.0
    cumulative_injected_bbl: float = 0.0
    water_in_place_change_bbl: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def mass_balance_error(self) -> float:
        """Relative closure on water. Should be at machine precision.

        Water in place has to change by injection minus production. The two
        sides are accumulated independently -- one from the saturation field,
        one from the well rates -- so this compares two numbers that were
        never derived from each other.
        """
        supplied = self.cumulative_injected_bbl - self.cumulative_water_bbl
        scale = max(abs(supplied), abs(self.water_in_place_change_bbl), 1e-12)
        return abs(self.water_in_place_change_bbl - supplied) / scale

    @property
    def water_cut(self) -> np.ndarray:
        total = self.oil_rate.sum(axis=1) + self.water_rate.sum(axis=1)
        return np.divide(self.water_rate.sum(axis=1), total,
                         out=np.zeros_like(total), where=total > 0.0)

    def breakthrough_days(self, threshold: float = 0.01) -> float:
        """When the field water cut first passes the threshold, or -1."""
        cut = self.water_cut
        hit = np.flatnonzero(cut >= threshold)
        return float(self.times_days[hit[0]]) if hit.size else -1.0


def _geometric_transmissibility(grid: Grid) -> tuple:
    """Face transmissibility with viscosity divided back out.

    `synthetic.py` folds its single viscosity into the transmissibility,
    which is right for one phase and wrong for two. Multiplying it back out
    reuses that function's harmonic averaging exactly -- the part worth
    reusing, and the part already covered by the CRM tests -- rather than
    writing a second copy of it that can drift.
    """
    tx, ty = _transmissibilities(grid)
    return tx * grid.viscosity_cp, ty * grid.viscosity_cp


def simulate_waterflood(
    grid: Grid,
    injectors: list,
    producers: list,
    rel: RelativePermeability = None,
    injection_bpd=None,
    producer_bhp_psia: float = 1500.0,
    days: float = 1825.0,
    report_days: float = 30.0,
    initial_water: float = None,
    snapshots: bool = True,
    cfl: float = 0.5,
) -> WaterfloodResult:
    """March a two-phase waterflood.

    `injection_bpd` is a rate per injector -- a scalar, a list, or a callable
    `(day) -> list` for a schedule. Producers run on a fixed bottomhole
    pressure, which is what a real mature field does and what makes the
    pressure system well-posed without a reference cell.
    """
    rel = rel or RelativePermeability()
    if not injectors:
        raise ValueError("a waterflood needs at least one injector")
    if not producers:
        raise ValueError("a waterflood needs at least one producer")
    if days <= 0.0 or report_days <= 0.0:
        raise ValueError("duration and report interval must be positive")
    if not 0.0 < cfl <= 1.0:
        raise ValueError("the CFL fraction must be in (0, 1], got %r" % (cfl,))

    n = grid.n_cells
    tx, ty = _geometric_transmissibility(grid)
    pore_volume = (grid.cell_volume_bbl * grid.porosity)

    sw = np.full(n, rel.swc if initial_water is None else float(initial_water))
    if np.any(sw < rel.swc - 1e-12) or np.any(sw > 1.0 - rel.sor + 1e-12):
        raise ValueError("initial water saturation is outside the movable range")

    inj_index = np.array([grid.index(w.ix, w.iy) for w in injectors])
    prod_index = np.array([grid.index(w.ix, w.iy) for w in producers])
    # The Peaceman index also carries a viscosity in `synthetic.py`; the same
    # correction applies, and mobility is supplied per cell below.
    inj_wi = np.array([_well_index(grid, w) * grid.viscosity_cp
                       for w in injectors])
    prod_wi = np.array([_well_index(grid, w) * grid.viscosity_cp
                        for w in producers])

    def rates_at(day: float) -> np.ndarray:
        if callable(injection_bpd):
            value = injection_bpd(day)
        elif injection_bpd is None:
            value = 500.0
        else:
            value = injection_bpd
        out = np.atleast_1d(np.asarray(value, dtype=float))
        if out.size == 1:
            out = np.repeat(out, len(injectors))
        if out.size != len(injectors):
            raise ValueError("injection rate must give one value per injector")
        return out

    # Face index pairs, built once.
    x_a, x_b, x_t = [], [], []
    for iy in range(grid.ny):
        for ix in range(grid.nx - 1):
            x_a.append(grid.index(ix, iy))
            x_b.append(grid.index(ix + 1, iy))
            x_t.append(tx[iy, ix])
    y_a, y_b, y_t = [], [], []
    for iy in range(grid.ny - 1):
        for ix in range(grid.nx):
            y_a.append(grid.index(ix, iy))
            y_b.append(grid.index(ix, iy + 1))
            y_t.append(ty[iy, ix])
    face_a = np.array(x_a + y_a, dtype=int)
    face_b = np.array(x_b + y_b, dtype=int)
    face_t = np.array(x_t + y_t, dtype=float)

    times, oil, water, injected, bhp, pbar = [], [], [], [], [], []
    result = WaterfloodResult(
        times_days=np.zeros(0),
        injector_names=[w.name for w in injectors],
        producer_names=[w.name for w in producers])

    water_in_place_0 = float(np.sum(sw) * pore_volume)
    cum_oil = cum_water = cum_inj = 0.0
    pressure = np.full(n, producer_bhp_psia)

    steps = int(round(days / report_days))
    # The largest slope of fractional flow anywhere in the movable range sets
    # how far a saturation front can travel in one substep.
    probe = np.linspace(rel.swc, 1.0 - rel.sor, 512)
    max_dfw = float(np.max(rel.dfw_dsw(probe)))

    for step in range(steps + 1):
        day = step * report_days
        q_inj = rates_at(day)

        # ---- pressure, with total mobility frozen at this saturation -----
        mobility = rel.total_mobility(sw)
        upwind = np.where(pressure[face_a] >= pressure[face_b], face_a, face_b)
        face_mobility = face_t * mobility[upwind]

        rows = np.concatenate([face_a, face_b])
        cols = np.concatenate([face_b, face_a])
        vals = np.concatenate([face_mobility, face_mobility])
        diagonal = np.zeros(n)
        np.add.at(diagonal, face_a, -face_mobility)
        np.add.at(diagonal, face_b, -face_mobility)

        rhs = np.zeros(n)
        np.add.at(rhs, inj_index, -q_inj)
        prod_mobility = prod_wi * mobility[prod_index]
        np.add.at(diagonal, prod_index, -prod_mobility)
        np.add.at(rhs, prod_index, -prod_mobility * producer_bhp_psia)

        matrix = csr_matrix((vals, (rows, cols)), shape=(n, n)) + diags(diagonal)
        pressure = spsolve(matrix, rhs)
        if not np.all(np.isfinite(pressure)):
            result.notes.append(
                "the pressure solve returned non-finite values at day %.1f, so "
                "the run stops there rather than reporting them" % day)
            break

        # ---- rates at the start of the step ------------------------------
        fw = rel.fractional_flow(sw)
        draw = prod_mobility * (pressure[prod_index] - producer_bhp_psia)
        draw = np.maximum(draw, 0.0)
        q_water = draw * fw[prod_index]
        q_oil = draw - q_water

        times.append(day)
        oil.append(q_oil.copy())
        water.append(q_water.copy())
        injected.append(q_inj.copy())
        bhp.append(pressure[prod_index].copy())
        pbar.append(float(np.mean(pressure)))
        if snapshots:
            result.saturation.append((day, sw.reshape(grid.ny, grid.nx).copy()))
            result.pressure.append(
                (day, pressure.reshape(grid.ny, grid.nx).copy()))

        if step == steps:
            break

        # ---- saturation, explicitly, in CFL-limited substeps -------------
        flux = face_mobility * (pressure[face_a] - pressure[face_b])
        outflow = np.zeros(n)
        np.add.at(outflow, face_a, np.maximum(flux, 0.0))
        np.add.at(outflow, face_b, np.maximum(-flux, 0.0))
        np.add.at(outflow, prod_index, draw)

        moving = outflow > 0.0
        dt_max = (np.min(cfl * pore_volume / (outflow[moving] * max_dfw))
                  if np.any(moving) else report_days)
        substeps = max(1, int(math.ceil(report_days / max(dt_max, 1e-12))))
        dt = report_days / substeps

        for _ in range(substeps):
            fw = rel.fractional_flow(sw)
            upwind_face = np.where(flux >= 0.0, face_a, face_b)
            water_flux = flux * fw[upwind_face]
            change = np.zeros(n)
            np.add.at(change, face_a, -water_flux)
            np.add.at(change, face_b, water_flux)
            np.add.at(change, inj_index, q_inj)          # injecting pure water
            produced_water = draw * fw[prod_index]
            np.add.at(change, prod_index, -produced_water)
            sw = np.clip(sw + dt * change / pore_volume, rel.swc,
                         1.0 - rel.sor)
            cum_water += float(np.sum(produced_water) * dt)
            cum_oil += float(np.sum(draw - produced_water) * dt)
            cum_inj += float(np.sum(q_inj) * dt)

    result.times_days = np.array(times)
    result.oil_rate = np.array(oil) if oil else np.zeros((0, len(producers)))
    result.water_rate = np.array(water) if water else np.zeros((0, len(producers)))
    result.injection_rate = (np.array(injected) if injected
                             else np.zeros((0, len(injectors))))
    result.bottomhole_psia = np.array(bhp) if bhp else np.zeros((0, len(producers)))
    result.average_pressure_psia = np.array(pbar)
    result.cumulative_oil_bbl = cum_oil
    result.cumulative_water_bbl = cum_water
    result.cumulative_injected_bbl = cum_inj
    result.water_in_place_change_bbl = (
        float(np.sum(sw) * pore_volume) - water_in_place_0)
    return result


def one_dimensional_case(cells: int = 200, length_ft: float = 1000.0,
                         width_ft: float = 100.0, thickness_ft: float = 20.0,
                         permeability_md: float = 200.0,
                         porosity: float = 0.2) -> tuple:
    """A line of cells flooded end to end, for the analytic comparison.

    `Grid` requires at least 3x3, so the case is three rows deep, and the
    wells go in **every** row at each end rather than only the middle one.
    That matters more than it looks: with a single injector in the middle
    row the water spreads sideways and the flow is not one-dimensional, so
    the cross-section carrying it is three rows rather than one and the front
    travels at a third of the speed the closed form predicts. Measured that
    way the first version of this helper broke through at 260 days against an
    analytic 98 -- a factor that looks like a bug in the solver and is
    entirely a bug in the geometry.

    Flooding the whole inlet face keeps every row identical, which is what
    makes `area_ft2 = ny * dy * thickness` the right area to hand
    `buckley_leverett`.
    """
    rows = 3
    grid = Grid(nx=cells, ny=rows, dx_ft=length_ft / cells, dy_ft=width_ft,
                thickness_ft=thickness_ft, porosity=porosity,
                permeability_md=np.full((rows, cells), permeability_md))
    injectors = [Well(name="I-%d" % (iy + 1), ix=0, iy=iy) for iy in range(rows)]
    producers = [Well(name="P-%d" % (iy + 1), ix=cells - 1, iy=iy)
                 for iy in range(rows)]
    return grid, injectors, producers


def one_dimensional_area(grid: Grid) -> float:
    """The cross-section the flood actually crosses, for the closed form."""
    return grid.ny * grid.dy_ft * grid.thickness_ft
