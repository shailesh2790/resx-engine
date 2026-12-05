"""The twin: one asset graph, kept honest about what it actually knows.

A digital twin is not a 3D model. It is a living model of the asset, kept
in sync with reality, that answers four questions: what is happening, why,
what if, and what should we do. A 3D view is one way of looking at a twin;
it is not the twin, and most of the expensive ones in this industry are
beautiful models that answer none of the four.

Four ways they die, and what this package does about each:

  Built top down.     A visualisation project with no decision attached.
                      So the graph here is built from a well list and a
                      flowline list -- files a station already has -- and
                      `ladder` refuses to claim a rung the evidence does
                      not support, however good the render looks.

  Heavy integration.  Sensors, historians and a data platform first, so
                      the project takes years. So nothing here requires a
                      historian: a `Reading` carries its own badge and its
                      own day, and a twin with four readings is a twin.

  It goes stale.      Nobody keeps it calibrated, the model stops matching
                      the field, and engineers quietly stop trusting it.
                      This is the one that actually kills them, so
                      `health` makes staleness a refusal rather than a
                      caveat: past the agreed age the twin reports that it
                      is not trustworthy today, and says so in the number
                      an engineer sees first.

  No owner.           Nobody's daily job depends on it. Reconciliation is
                      the owner: the morning gap list is the sync loop, and
                      every gap either finds a barrel or corrects the twin.

The modules, bottom up:

  badge      A number may not be shown without saying where it came from.
  graph      The asset graph, and the structural errors that silently
             double-count or lose barrels.
  ladder     Which rung the twin has actually reached, per node.
  health     The four metrics that distinguish a twin from a demo.
  audit      Every detector in one place, scored against planted truth.
  synthetic  A twin with faults written down first, so the audit is
             marked rather than trusted.
"""
from resx.twin.badge import (BADGES, Reading, confirm, unbadged)
from resx.twin.graph import (KINDS, AssetGraph, Edge, Node, Problem)
from resx.twin.ladder import (EVIDENCE, RUNGS, Level, asset_rung, blockers,
                             ladder, level, rung_name)
from resx.twin.health import (Band, Comparison, Health, Decision, health)
from resx.twin.audit import (DETECTORS, Finding, audit, report, scorecard)
from resx.twin.synthetic import (TWIN_FAULTS, Planted, Twin, synthetic_twin)

__all__ = [
    "BADGES", "Reading", "confirm", "unbadged",
    "KINDS", "AssetGraph", "Edge", "Node", "Problem",
    "EVIDENCE", "RUNGS", "Level", "asset_rung", "blockers", "ladder",
    "level", "rung_name",
    "Band", "Comparison", "Health", "Decision", "health",
    "DETECTORS", "Finding", "audit", "report", "scorecard",
    "TWIN_FAULTS", "Planted", "Twin", "synthetic_twin",
]
