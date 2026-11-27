"""Transient gas flow on a network, not a single pipe.

PRD v1 M2, first requirement: "gas line pack on networks (not only one
pipe)". `transient.simulate_gas_transient` solves one line beautifully and
cannot express a header, a loop, or two offtakes on the same trunk -- which
is every real gathering system. This is the same numerical scheme on a
graph.

**It is the same scheme, deliberately.** Staggered grid (pressure at nodes,
mass flow at faces), backward Euler, friction linearised around the previous
step's flow so each step is one *linear* solve rather than a Newton
iteration. Nothing here is a new method, and that is the point: a
one-branch network reduces to `simulate_gas_transient` exactly, which is
the acceptance test. A new scheme would have needed its own validation from
scratch; a generalisation inherits one that already passes.

**The control volume is the generalisation.** In one dimension the interior
nodes own a full cell and the two ends own half a cell. On a graph the rule
that produces both is: a node owns half of every segment that touches it.
An interior 1-D node touches two segments and gets `A*dx`; a terminal node
touches one and gets `A*dx/2`; a header with five pipes on it gets half of
each. Written that way the 1-D case is not a special case in the code, it is
just a graph with two leaves.

**Friction is Darcy, so the steady limit matches AGA at efficiency 1.0.**
The momentum equation carries a Darcy friction factor, while the steady
solver's branches carry Weymouth, Panhandle or AGA correlations with an
efficiency factor. AGA's transmission factor is `F = 2/sqrt(f)`, so AGA at
efficiency 1.0 *is* the Darcy friction model, and that is the pairing
`tests/test_transient.py` already uses to agree the single-pipe transient
with the steady solver. Against a Weymouth or Panhandle branch, or any
efficiency below 1.0, this solver's steady limit will differ by whatever
those correlations differ by. `steady_limit_gap` reports that difference
rather than leaving the caller to assume it is zero.

**Sparse is not optional here.** A 50-node network at eight segments per
branch is roughly a thousand unknowns, and a dense factorisation of that,
721 times for a twelve-hour run, is minutes of pointless arithmetic on a
matrix that is over 99% zeros. scipy is used when importable, with a dense
fallback for small meshes so the module still works in the numpy-only
deployment.

**A drawdown to the pressure floor is reported, never clamped quietly.**
Same rule as the single-pipe solver: if the scheduled offtake is not
deliverable, the run says so and marks every value after that point as not
a prediction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .components import GasPipe
from .fluids import GasProperties
from .solver import FLOW, GAS, PRESSURE, Network, solve
from .transient import (
    AIR_MW_KG_KMOL,
    G_SI,
    M3_PER_FT3,
    PA_PER_PSI,
    PRESSURE_FLOOR_PA,
    R_UNIVERSAL,
    _rankine_to_kelvin,
)
from .units import FT_PER_MI, M_PER_FT, STD_PRESSURE_PSIA, STD_TEMPERATURE_R

# Sparse where it is available. Same optional-import shape as `solver`, and
# for the same reason: the vendored web bundle ships numpy alone.
try:
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve
    _HAVE_SPARSE = True
except ImportError:                                   # pragma: no cover
    _HAVE_SPARSE = False

# Above this many unknowns a dense solve stops being defensible. Below it the
# dense path is faster than building the sparse structure, exactly as in the
# steady solver.
SPARSE_THRESHOLD = 60

DEFAULT_SEGMENTS = 8


# ------------------------------------------------------------------ mesh ---


@dataclass
class _Face:
    """One segment of one branch: where the mass flow unknown lives."""

    branch: object
    upstream: int          # mesh node index
    downstream: int        # mesh node index
    dx_m: float
    area_m2: float
    diameter_m: float
    roughness_m: float
    sin_theta: float


@dataclass
class _Mesh:
    """The discretised network: mesh nodes, faces, and the map back."""

    node_of_id: dict = field(default_factory=dict)      # network id -> mesh index
    id_of_node: dict = field(default_factory=dict)      # mesh index -> network id
    faces: list = field(default_factory=list)
    volumes: np.ndarray = None
    # mesh indices of the internal nodes of each branch, in flow-neutral
    # order from branch.a to branch.b, for reporting a profile along it.
    chain_of_branch: dict = field(default_factory=dict)


def _build_mesh(net: Network, segments: int) -> _Mesh:
    mesh = _Mesh()
    index = 0
    for nid in sorted(net.nodes):
        mesh.node_of_id[nid] = index
        mesh.id_of_node[index] = nid
        index += 1

    for branch in net.branches:
        chain = [mesh.node_of_id[branch.a]]
        for _ in range(segments - 1):
            chain.append(index)
            index += 1
        chain.append(mesh.node_of_id[branch.b])
        mesh.chain_of_branch[id(branch)] = chain

    total = index
    volumes = np.zeros(total)

    for branch in net.branches:
        chain = mesh.chain_of_branch[id(branch)]
        length_m = branch.length_mi * FT_PER_MI * M_PER_FT
        dx = length_m / segments
        diameter_m = branch.diameter_in / 12.0 * M_PER_FT
        area = math.pi * diameter_m ** 2 / 4.0
        rise_ft = getattr(branch, "elevation_b_ft", 0.0) - getattr(
            branch, "elevation_a_ft", 0.0)
        sin_theta = (rise_ft * M_PER_FT) / length_m if length_m > 0.0 else 0.0
        roughness_m = branch.roughness_in / 12.0 * M_PER_FT

        for k in range(segments):
            mesh.faces.append(_Face(
                branch=branch, upstream=chain[k], downstream=chain[k + 1],
                dx_m=dx, area_m2=area, diameter_m=diameter_m,
                roughness_m=roughness_m, sin_theta=sin_theta))
            # A node owns half of every segment that touches it. In one
            # dimension this gives the interior nodes a full cell and the
            # ends a half cell, with no special case for either.
            volumes[chain[k]] += 0.5 * area * dx
            volumes[chain[k + 1]] += 0.5 * area * dx

    mesh.volumes = volumes
    return mesh


# ------------------------------------------------------------------ gas ----


def _wave_speed_squared(gas: GasProperties, p_psia: float) -> float:
    z = gas.z_at(max(p_psia, 1.0))
    t_k = _rankine_to_kelvin(gas.temperature_r)
    mw = gas.gravity * AIR_MW_KG_KMOL
    return z * R_UNIVERSAL * t_k / mw


def _standard_density(gas: GasProperties) -> float:
    t_k = _rankine_to_kelvin(STD_TEMPERATURE_R)
    mw = gas.gravity * AIR_MW_KG_KMOL
    return STD_PRESSURE_PSIA * PA_PER_PSI * mw / (R_UNIVERSAL * t_k)


def _darcy(face: _Face, w_kg_s: float, rho: float, gas: GasProperties) -> float:
    """Darcy friction factor, identical in form to the single-pipe solver."""
    if w_kg_s <= 1e-12:
        return 0.02
    velocity = w_kg_s / (rho * face.area_m2)
    mu_pa_s = gas.viscosity_cp(500.0) * 1e-3
    reynolds = rho * abs(velocity) * face.diameter_m / max(mu_pa_s, 1e-9)
    rel_rough = face.roughness_m / face.diameter_m
    if reynolds < 2100.0:
        return 64.0 / max(reynolds, 1e-6)
    denom = math.log10(rel_rough / 3.7 + 5.74 / (reynolds ** 0.9))
    return 0.25 / (denom ** 2)


# ---------------------------------------------------------------- result ---


@dataclass
class NetworkTransientResult:
    """What happened, with the diagnostics that say whether to trust it."""

    times_s: list = field(default_factory=list)
    # network node id -> pressure history in psia
    pressures_psia: dict = field(default_factory=dict)
    # network node id -> withdrawal history in scf/day, as scheduled
    withdrawals_scfd: dict = field(default_factory=dict)
    line_pack_scf: list = field(default_factory=list)
    # cumulative scf in at fixed-pressure nodes minus scf out at the rest
    net_injected_scf: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    floor_reached_at_s: float = -1.0
    mesh_nodes: int = 0
    mesh_faces: int = 0
    used_sparse: bool = False
    # branch -> [(t, [psia along it from a to b]), ...]
    branch_profiles: dict = field(default_factory=dict)

    @property
    def mass_balance_error(self) -> float:
        """Relative closure error over the whole run.

        The M2 acceptance criterion is under 0.5%. Line pack change has to
        equal everything injected minus everything withdrawn; a scheme that
        leaks mass produces pressure histories that look entirely plausible
        and mean nothing, so this is reported on every run rather than
        checked once in a test.
        """
        if len(self.line_pack_scf) < 2:
            return 0.0
        stored = self.line_pack_scf[-1] - self.line_pack_scf[0]
        supplied = self.net_injected_scf[-1]
        scale = max(abs(supplied), abs(stored), 1e-9)
        return abs(stored - supplied) / scale

    def final_pressures_psia(self) -> dict:
        return {nid: hist[-1] for nid, hist in self.pressures_psia.items()}


# -------------------------------------------------------------- schedules --


def step_schedule(base: dict, changes: dict, at_s: float):
    """A withdrawal schedule that steps once, which is the usual study.

    `base` and `changes` are node id to scf/day. Nodes absent from
    `changes` hold their base value.
    """
    def schedule(node_id: int, t: float) -> float:
        if t >= at_s and node_id in changes:
            return float(changes[node_id])
        return float(base.get(node_id, 0.0))
    return schedule


# ----------------------------------------------------------------- solver --


def simulate_network_transient(
    net: Network,
    duration_s: float,
    schedule=None,
    dt_s: float = 60.0,
    segments: int = DEFAULT_SEGMENTS,
    profile_every: int = 0,
) -> NetworkTransientResult:
    """March a gas network through time.

    `schedule(node_id, t_seconds) -> scf/day withdrawn` drives the run. With
    no schedule each node holds the withdrawal already on it, which makes
    the whole run a check that the scheme does not drift.

    Fixed-pressure nodes hold their pressure and supply whatever the network
    draws, exactly as in the steady solver. Every other node's pressure is
    solved.
    """
    if net.phase != GAS:
        raise ValueError("network transient is gas only, got phase %r" % (net.phase,))
    if not net.branches:
        raise ValueError("no branches to simulate")
    for branch in net.branches:
        if not isinstance(branch, GasPipe):
            raise ValueError(
                "every branch must be a GasPipe for a transient run; %r is %s. "
                "Valves and compressors impose a condition rather than a "
                "flow/pressure relation, and the momentum equation here has "
                "no term for them."
                % (getattr(branch, "name", "") or branch, type(branch).__name__))
    if net.controls:
        raise ValueError(
            "this solver does not carry control devices yet: %d on the network. "
            "A compressor or regulator sets a condition the staggered scheme "
            "has no unknown for." % len(net.controls))
    if segments < 1:
        raise ValueError("need at least one segment per branch, got %r" % (segments,))
    if dt_s <= 0.0:
        raise ValueError("timestep must be positive, got %r" % (dt_s,))

    problems = net.validate()
    if problems:
        raise ValueError("invalid network:\n  - " + "\n  - ".join(problems))

    gas = net.fluid
    mesh = _build_mesh(net, segments)
    n_p = len(mesh.volumes)
    n_w = len(mesh.faces)
    size = n_p + n_w

    fixed_ids = set(net.pressure_node_ids())
    fixed_rows = {mesh.node_of_id[nid]: net.nodes[nid].pressure_psia * PA_PER_PSI
                  for nid in fixed_ids}

    if schedule is None:
        static = {nid: node.withdrawal for nid, node in net.nodes.items()}
        schedule = step_schedule(static, {}, 0.0)

    reference_psia = max(net.nodes[nid].pressure_psia for nid in fixed_ids)
    a2 = _wave_speed_squared(gas, reference_psia)
    std_rho = _standard_density(gas)

    def scfd_to_kg_s(q):
        return q * M3_PER_FT3 / 86400.0 * std_rho

    def kg_s_to_scfd(w):
        return w * 86400.0 / (M3_PER_FT3 * std_rho)

    p, w = _initial_condition(net, mesh, schedule, a2, gas, scfd_to_kg_s)

    result = NetworkTransientResult(
        mesh_nodes=n_p, mesh_faces=n_w,
        used_sparse=_HAVE_SPARSE and size >= SPARSE_THRESHOLD)
    for nid in net.nodes:
        result.pressures_psia[nid] = []
        result.withdrawals_scfd[nid] = []
    for branch in net.branches:
        result.branch_profiles[id(branch)] = []

    cumulative_scf = 0.0
    n_steps = int(round(duration_s / dt_s))

    for step in range(n_steps + 1):
        t = step * dt_s
        draws = {nid: float(schedule(nid, t)) for nid in net.nodes}

        result.times_s.append(t)
        for nid in net.nodes:
            result.pressures_psia[nid].append(p[mesh.node_of_id[nid]] / PA_PER_PSI)
            result.withdrawals_scfd[nid].append(draws[nid])
        pack_kg = float(np.sum(p / a2 * mesh.volumes))
        result.line_pack_scf.append(pack_kg / std_rho / M3_PER_FT3)
        result.net_injected_scf.append(cumulative_scf)
        if profile_every and step % profile_every == 0:
            for branch in net.branches:
                chain = mesh.chain_of_branch[id(branch)]
                result.branch_profiles[id(branch)].append(
                    (t, [float(p[i] / PA_PER_PSI) for i in chain]))

        if step == n_steps:
            break

        # ---- assemble one linear system ---------------------------------
        rows, cols, vals = [], [], []
        rhs = np.zeros(size)

        def put(r, c, v):
            rows.append(r)
            cols.append(c)
            vals.append(v)

        for node in range(n_p):
            if node in fixed_rows:
                put(node, node, 1.0)
                rhs[node] = fixed_rows[node]
                continue
            storage = mesh.volumes[node] / (a2 * dt_s)
            put(node, node, storage)
            rhs[node] = storage * p[node]
            nid = mesh.id_of_node.get(node)
            if nid is not None:
                # Withdrawal leaves the node, so it sits on the right-hand
                # side with the sign the 1-D terminal node uses.
                rhs[node] -= scfd_to_kg_s(draws[nid])

        for k, face in enumerate(mesh.faces):
            # Continuity: a face takes mass out of its upstream node and
            # delivers it to its downstream node.
            if face.upstream not in fixed_rows:
                put(face.upstream, n_p + k, 1.0)
            if face.downstream not in fixed_rows:
                put(face.downstream, n_p + k, -1.0)

            # Momentum along the segment.
            row = n_p + k
            p_face = 0.5 * (p[face.upstream] + p[face.downstream])
            rho = max(p_face / a2, 1e-6)
            f = _darcy(face, abs(w[k]), rho, gas)
            resistance = f * abs(w[k]) / (
                2.0 * face.diameter_m * face.area_m2 ** 2 * rho)
            put(row, n_p + k, 1.0 / (face.area_m2 * dt_s) + resistance)
            put(row, face.upstream, -1.0 / face.dx_m)
            put(row, face.downstream, 1.0 / face.dx_m)
            rhs[row] = (w[k] / (face.area_m2 * dt_s)
                        - rho * G_SI * face.sin_theta)

        solution = _linear_solve(rows, cols, vals, rhs, size)

        raw = solution[:n_p]
        if result.floor_reached_at_s < 0.0 and float(np.min(raw)) <= PRESSURE_FLOOR_PA:
            result.floor_reached_at_s = t + dt_s
            result.notes.append(
                "network drawn down to the %.1f psia floor at t = %.2f h: the "
                "scheduled offtake is not deliverable at this supply pressure, "
                "so pressures after this point are not a prediction"
                % (PRESSURE_FLOOR_PA / PA_PER_PSI,
                   result.floor_reached_at_s / 3600.0))
        p = np.maximum(raw, PRESSURE_FLOOR_PA)
        w = solution[n_p:]

        # Mass in over this step, counted at the boundaries: supply nodes
        # deliver whatever their faces carry, everyone else draws their
        # schedule. Accumulated here so `mass_balance_error` compares two
        # quantities that were computed independently of each other.
        injected_kg_s = 0.0
        for k, face in enumerate(mesh.faces):
            if face.upstream in fixed_rows:
                injected_kg_s += w[k]
            if face.downstream in fixed_rows:
                injected_kg_s -= w[k]
        withdrawn_kg_s = sum(
            scfd_to_kg_s(draws[nid]) for nid in net.nodes if nid not in fixed_ids)
        cumulative_scf += kg_s_to_scfd(injected_kg_s - withdrawn_kg_s) * dt_s / 86400.0

    if not _HAVE_SPARSE and size >= SPARSE_THRESHOLD:
        result.notes.append(
            "solved dense: scipy is not available and this mesh has %d unknowns, "
            "so each of the %d steps factorised a matrix that is over 99%% zeros"
            % (size, n_steps))

    return result


def _linear_solve(rows, cols, vals, rhs, size):
    """One step's linear system, sparse where that is cheaper."""
    if _HAVE_SPARSE and size >= SPARSE_THRESHOLD:
        matrix = csr_matrix((vals, (rows, cols)), shape=(size, size))
        solution = spsolve(matrix, rhs)
        # spsolve signals a singular matrix by returning NaNs rather than
        # raising, the same way the steady solver has to check for.
        if np.all(np.isfinite(solution)):
            return solution
    dense = np.zeros((size, size))
    for r, c, v in zip(rows, cols, vals):
        dense[r, c] += v
    try:
        return np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(dense, rhs, rcond=None)[0]


def _initial_condition(net, mesh, schedule, a2, gas, scfd_to_kg_s):
    """Start on the network's own operating point, not a flat guess.

    The steady solver gives the branch flows; the pressures are then marched
    along each branch with the *same* Darcy momentum equation the transient
    uses, outward from the fixed-pressure nodes. Taking the pressures from
    the steady solve instead would start the run on the correlation's answer
    and spend the first steps relaxing onto the Darcy one, and on a
    one-branch network it is what would stop this reducing exactly to
    `simulate_gas_transient`.
    """
    initial = {nid: float(schedule(nid, 0.0)) for nid in net.nodes}
    probe = Network(phase=net.phase, fluid=net.fluid)
    for nid, node in net.nodes.items():
        probe.add_node(type(node)(
            id=node.id, kind=node.kind, pressure_psia=node.pressure_psia,
            withdrawal=initial[nid], elevation_ft=node.elevation_ft,
            name=node.name))
    for branch in net.branches:
        probe.add_branch(branch)

    steady = solve(probe)
    flows = {id(br): steady.flows.get(br, 0.0) for br in net.branches}

    p = np.zeros(len(mesh.volumes))
    known = set()
    for nid in net.pressure_node_ids():
        index = mesh.node_of_id[nid]
        p[index] = net.nodes[nid].pressure_psia * PA_PER_PSI
        known.add(index)

    # Breadth-first from the supply nodes, marching each branch as it is
    # reached. A loop-closing branch is marched from whichever side was
    # reached first; its far end is already known, so the two differ
    # slightly at t=0 and the first steps absorb it.
    pending = list(net.branches)
    guard = 0
    while pending and guard <= len(net.branches) + 1:
        guard += 1
        remaining = []
        for branch in pending:
            chain = mesh.chain_of_branch[id(branch)]
            head, tail = chain[0], chain[-1]
            if head in known:
                march, sign = chain, 1.0
            elif tail in known:
                march, sign = list(reversed(chain)), -1.0
            else:
                remaining.append(branch)
                continue
            face = next(f for f in mesh.faces if f.branch is branch)
            w = scfd_to_kg_s(flows[id(branch)]) * sign
            for a_idx, b_idx in zip(march, march[1:]):
                rho = max(p[a_idx] / a2, 1e-6)
                f_d = _darcy(face, abs(w), rho, gas)
                drop = face.dx_m * (
                    f_d * w * abs(w) / (2.0 * face.diameter_m * face.area_m2 ** 2 * rho)
                    + rho * G_SI * face.sin_theta * sign)
                if b_idx not in known:
                    p[b_idx] = max(p[a_idx] - drop, 1e3)
                    known.add(b_idx)
        if len(remaining) == len(pending):
            break
        pending = remaining

    # Anything an unconnected subgraph left untouched starts at the lowest
    # supply pressure rather than at zero.
    floor = min(net.nodes[nid].pressure_psia for nid in net.pressure_node_ids())
    p[p <= 0.0] = floor * PA_PER_PSI

    w_faces = np.zeros(len(mesh.faces))
    for k, face in enumerate(mesh.faces):
        chain = mesh.chain_of_branch[id(face.branch)]
        sign = 1.0 if chain[0] == mesh.node_of_id[face.branch.a] else -1.0
        w_faces[k] = scfd_to_kg_s(flows[id(face.branch)]) * sign

    return p, w_faces


def steady_limit_gap(net: Network, duration_s: float = 48 * 3600.0,
                     dt_s: float = 120.0, segments: int = DEFAULT_SEGMENTS) -> dict:
    """How far this solver's settled answer sits from the steady solver's.

    Zero is not the expected answer and a caller should not treat it as one.
    The transient momentum equation carries a Darcy friction factor; a
    branch carrying Weymouth, Panhandle, or AGA below unit efficiency is a
    different friction model, and the gap is whatever those two models
    differ by. Reported per node so a disagreement can be traced to the
    branch that caused it.
    """
    transient = simulate_network_transient(
        net, duration_s=duration_s, dt_s=dt_s, segments=segments)
    steady = solve(net)
    gap = {}
    for nid, settled in transient.final_pressures_psia().items():
        reference = steady.pressures.get(nid)
        if reference:
            gap[nid] = (settled - reference) / reference
    return {
        "relative_by_node": gap,
        "worst": max((abs(v) for v in gap.values()), default=0.0),
        "steady_converged": steady.converged,
        "mass_balance_error": transient.mass_balance_error,
    }
