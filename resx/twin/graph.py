"""The asset graph: reservoir to wells to network to station to sales.

One graph, because the questions that matter cross the boundaries that
software usually draws. "Why did the station lose twelve cubic metres" is
not answerable inside a well model or inside a facility model; it is
answerable along the path from a well to a sales meter. Every ResX module
already solves one node kind. This is the thing they hang on.

It is built from a well list with coordinates and a flowline list -- CSV
or Excel, the files a station already has. That is the point: the twins
that never ship are the ones that need a historian and a data platform
before the first number appears.

What this module is really for is the two structural errors that nobody
notices, because neither throws and both produce a plausible number:

  A well with no path to sales. Its barrels are measured, allocated to
  nothing, and quietly absent from the station total. The station balances
  slightly better than it should, which is the worst possible symptom
  because it looks like good news.

  A well with two paths to sales. Its barrels are allocated twice. The
  station over-reports, the reconciliation agent finds a gap it cannot
  explain, and an engineer spends a fortnight looking for a leak in a line
  that is fine.

Both are found here, by construction, before any physics runs.

Gas lift makes this harder than a tree. Lift gas genuinely goes round: out
of the station, down the annulus, back up with the oil, through the
separator and out again. That is a real cycle in a real asset, not an
error. So an edge may be declared `recycle=True`, and the graph requires
the declaration: an undeclared cycle is refused, a declared one is excluded
from flow accounting. This is the same mistake in structural form as
counting recycled lift gas as production, which is a gap this engine's
reconciliation tests already carry a named regression for.
"""
from dataclasses import dataclass, field

# Bottom to top, in the order product moves. The order is used for layout
# and for reporting, so it is declared once here rather than in each
# renderer.
KINDS = ("reservoir", "well", "flowline", "header", "station", "meter",
         "sales")


@dataclass(frozen=True)
class Edge:
    """Product moving from one node to the next.

    `share` is how much of the upstream node's flow takes this edge, which
    is what makes a split header expressible. It is not an allocation
    factor and not a guess: a node whose edges do not sum to one is
    refused, because "most of it goes left" is how a quarter of a field's
    oil ends up unattributed.
    """

    frm: str
    to: str
    share: float = 1.0
    recycle: bool = False
    note: str = ""

    def __post_init__(self):
        if self.frm == self.to:
            raise ValueError("%s flows to itself" % self.frm)
        if not 0.0 < self.share <= 1.0:
            raise ValueError("the share on %s -> %s is %r; a share is a "
                             "fraction above zero and at most one"
                             % (self.frm, self.to, self.share))


@dataclass
class Node:
    """One piece of the asset, and which module speaks for it."""

    id: str
    kind: str
    name: str = ""
    serves: str = ""          # the engine module that models this node
    x: float = 0.0            # easting, metres on the local grid
    y: float = 0.0
    depth_m: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("%s has kind %r; the asset graph knows %s"
                             % (self.id, self.kind, ", ".join(KINDS)))
        if not self.id:
            raise ValueError("a node needs an id")
        if not self.name:
            self.name = self.id


@dataclass
class Problem:
    """A structural error, named and placed.

    Carries `rule` so that a finding can be argued with. A twin that says
    "something is wrong with W-07" and cannot say which rule fired is a
    twin an engineer learns to dismiss.
    """

    kind: str
    severity: str             # act | watch | note
    where: str
    headline: str
    rule: str = ""
    evidence: list = field(default_factory=list)


class AssetGraph:
    """Nodes, edges, and the errors the two of them can hide."""

    def __init__(self, name: str = "asset"):
        self.name = name
        self.nodes: dict = {}
        self.edges: list = []

    # ---- building ----------------------------------------------------

    def add(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise ValueError(
                "%s is already in the graph. Two wells with one name is a "
                "merge of two spreadsheets, and the second one's rates "
                "would silently replace the first's." % node.id)
        self.nodes[node.id] = node
        return node

    def connect(self, frm: str, to: str, share: float = 1.0,
                recycle: bool = False, note: str = "") -> Edge:
        for end in (frm, to):
            if end not in self.nodes:
                raise ValueError("cannot connect %s -> %s: %s is not in the "
                                 "graph" % (frm, to, end))
        edge = Edge(frm, to, share, recycle, note)
        self.edges.append(edge)
        return edge

    # ---- reading -----------------------------------------------------

    def of_kind(self, kind: str) -> list:
        return [n for n in self.nodes.values() if n.kind == kind]

    def wells(self) -> list:
        return self.of_kind("well")

    def out_of(self, node_id: str, include_recycle: bool = False) -> list:
        return [e for e in self.edges
                if e.frm == node_id and (include_recycle or not e.recycle)]

    def into(self, node_id: str, include_recycle: bool = False) -> list:
        return [e for e in self.edges
                if e.to == node_id and (include_recycle or not e.recycle)]

    def paths_to_sales(self, node_id: str, limit: int = 64) -> list:
        """Every forward route from a node to a sales point.

        Enumerated rather than counted, because the useful report is not
        "two paths" but which two. Recycle edges are excluded: following
        them would make every gas-lifted well report infinitely many
        paths, which is true and useless.

        `limit` caps the enumeration. A graph that produces more than this
        many routes from one well is not a gathering network anyone can
        reason about, and the cap keeps a malformed import from hanging
        the morning run.
        """
        out = []
        stack = [(node_id, (node_id,))]
        while stack and len(out) < limit:
            current, path = stack.pop()
            node = self.nodes.get(current)
            if node is not None and node.kind == "sales":
                out.append(path)
                continue
            for edge in self.out_of(current):
                if edge.to in path:        # a cycle; reported elsewhere
                    continue
                stack.append((edge.to, path + (edge.to,)))
        return out

    def order(self) -> list:
        """Nodes in flow order, upstream first.

        Kahn's algorithm over the non-recycle edges. Returns what it could
        order; anything left over is in a cycle and `validate` names it.
        """
        remaining = {nid: len(self.into(nid)) for nid in self.nodes}
        ready = sorted(nid for nid, count in remaining.items() if not count)
        out = []
        while ready:
            nid = ready.pop(0)
            out.append(nid)
            for edge in self.out_of(nid):
                remaining[edge.to] -= 1
                if remaining[edge.to] == 0:
                    ready.append(edge.to)
                    ready.sort()
        return out

    # ---- the part that earns its keep --------------------------------

    def validate(self) -> list:
        """Every structural error, as findings rather than exceptions.

        Findings, not raises, because the operator's spreadsheet will have
        several of these at once on the first import and fixing them one
        exception at a time is a day nobody has. The caller decides what
        blocks.
        """
        problems = []

        if not self.of_kind("sales"):
            problems.append(Problem(
                "no-sales-point", "act", self.name,
                "the graph has no sales point, so no well can be traced to "
                "a custody transfer and nothing can be reconciled against "
                "a buyer's meter",
                rule="a twin of a producing asset ends at a sale"))

        # Dangling edges. Possible only by building Edge directly rather
        # than through connect(), which a loader reading two CSVs will do.
        for edge in self.edges:
            for end in (edge.frm, edge.to):
                if end not in self.nodes:
                    problems.append(Problem(
                        "dangling-edge", "act", end,
                        "the flowline list references %s, which is not in "
                        "the well or facility list" % end,
                        rule="every edge end is a node",
                        evidence=["%s -> %s" % (edge.frm, edge.to)]))

        # Splits that do not sum. Reported for any node that splits at
        # all; a single edge carrying 0.8 is the same error and easier to
        # miss, so the check is not restricted to multi-edge nodes.
        for nid in self.nodes:
            outgoing = self.out_of(nid)
            if not outgoing:
                continue
            total = sum(e.share for e in outgoing)
            if abs(total - 1.0) > 1e-6:
                problems.append(Problem(
                    "shares-do-not-sum", "act", nid,
                    "the %d routes out of %s carry %.3f of its flow, not "
                    "1.000, so %+.1f%% of it is %s"
                    % (len(outgoing), nid, total, 100.0 * (total - 1.0),
                       "double counted" if total > 1.0 else "lost"),
                    rule="flow out of a node sums to one",
                    evidence=["%s -> %s  %.3f" % (e.frm, e.to, e.share)
                              for e in outgoing]))

        # Undeclared cycles.
        ordered = set(self.order())
        stranded = sorted(set(self.nodes) - ordered)
        if stranded:
            problems.append(Problem(
                "undeclared-cycle", "act", stranded[0],
                "%d node%s form a loop that is not declared as recycle: "
                "%s. Lift gas really does go round, and that is fine once "
                "it is declared -- undeclared, it is counted as new "
                "production every pass."
                % (len(stranded), "" if len(stranded) == 1 else "s",
                   ", ".join(stranded[:6])),
                rule="a cycle in the asset graph is declared recycle",
                evidence=stranded))

        # The two silent ones.
        for well in self.wells():
            paths = self.paths_to_sales(well.id)
            if not paths:
                problems.append(Problem(
                    "orphan-well", "act", well.id,
                    "%s has no route to a sales point, so whatever it "
                    "makes is measured and then allocated to nothing. The "
                    "station balances better than it should, which is why "
                    "this one survives." % well.id,
                    rule="every well reaches sales exactly once"))
            elif len(paths) > 1:
                problems.append(Problem(
                    "double-counted-well", "act", well.id,
                    "%s reaches sales by %d routes, so its oil is "
                    "allocated more than once and the station over-reports "
                    "by roughly one well" % (well.id, len(paths)),
                    rule="every well reaches sales exactly once",
                    evidence=[" -> ".join(p) for p in paths[:4]]))

        # Nodes nobody models. Not an error -- a twin is allowed to mirror
        # a node it cannot yet explain -- but it caps that node's rung, so
        # it is reported as a note and the ladder reads it.
        for node in self.nodes.values():
            if not node.serves and node.kind not in ("sales", "meter"):
                problems.append(Problem(
                    "no-model", "note", node.id,
                    "%s is in the graph with no module behind it, so it can "
                    "be mirrored but not explained" % node.id,
                    rule="a node above rung 1 names the module that solves "
                         "it"))

        return problems

    def summary(self) -> dict:
        counts = {kind: len(self.of_kind(kind)) for kind in KINDS}
        return {
            "name": self.name,
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "recycle_edges": sum(1 for e in self.edges if e.recycle),
            "by_kind": counts,
        }
