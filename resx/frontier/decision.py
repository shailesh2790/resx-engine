"""The signed record of why a $140 million well was drilled.

Public money is involved -- up to 50% of each well, inside a Rs 84,084
crore programme -- so the audit is not hypothetical. Somebody will ask,
possibly years later and possibly in front of a committee, why this
prospect was ranked above that one. The answer has to be retrievable,
and it has to be obvious whether it was edited afterwards.

**This does not build a second ledger.** `resx.sim.ledger` is already an
append-only, hash-chained, tamper-evident record with replay, written for
exactly this problem -- every record carries the digest of the one before
it, so a quiet edit stops the chain verifying from that point on. A
decision record is just a payload appended to it. Writing a parallel
store would mean a second thing to audit and a second thing to get
wrong.

**What it records is the argument, not the conclusion.** The volumes,
the four factor probabilities, every flag the rulebook raised, the
economics terms used, who reviewed it and what they decided to do about
the flags that were raised. A record saying "drilled, EV +$42M" is not
auditable; a record showing that the charge-without-source flag was
raised and consciously accepted, by a named reviewer, with a reason, is.

**What it cannot do, stated here rather than discovered in an audit.**
The chain is tamper-*evident*, not tamper-proof: anyone who can write
the file can rewrite it whole and recompute the digests. It raises the
cost of a quiet edit from changing one number to rewriting everything
after it, and makes a careless edit certain to be caught. It is not a
signature and it does not prove who wrote a record -- the reviewer field
is an assertion by whoever held the keyboard. Cryptographic signing
belongs here eventually and is not here yet, so the word "signed" in the
PRD is doing more work than this module currently delivers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from resx.sim.ledger import Ledger

CALCULATION = "frontier.prospect_decision"
SCHEMA = 1

# What a reviewer may decide about a flag. Accepting one is allowed --
# geology is judgement and a rule can be wrong -- but it must be an
# explicit act with a reason attached, because the alternative is flags
# being ignored silently, which is how a rulebook stops being read.
DISPOSITIONS = ("accepted", "resolved", "rejected", "open")


@dataclass
class FlagDisposition:
    """What a named person decided about one flag."""

    rule: str
    disposition: str
    reviewer: str
    reason: str = ""

    def __post_init__(self):
        if self.disposition not in DISPOSITIONS:
            raise ValueError("disposition must be one of %s, got %r"
                             % (", ".join(DISPOSITIONS), self.disposition))
        if self.disposition in ("accepted", "rejected") and not self.reason:
            raise ValueError(
                "a flag that is %s needs a reason. A flag waved through "
                "without one is indistinguishable from a flag nobody read, "
                "which is the failure this ledger exists to prevent."
                % self.disposition)
        if not self.reviewer:
            raise ValueError("a disposition needs a named reviewer")

    def as_dict(self) -> dict:
        return {"rule": self.rule, "disposition": self.disposition,
                "reviewer": self.reviewer, "reason": self.reason}


@dataclass
class Decision:
    """One prospect, one decision, and the whole argument behind it."""

    prospect: str
    basin: str
    outcome: str                      # drill | defer | drop | survey
    decided_by: str
    risked: object = None             # risking.Risked
    volumes: object = None            # volumetrics.VolumeResult
    case: object = None               # economics.WellCase
    information: object = None        # portfolio.InformationValue
    dispositions: list = field(default_factory=list)
    rationale: str = ""
    decided_at: str = ""

    OUTCOMES = ("drill", "defer", "drop", "survey")

    def __post_init__(self):
        if self.outcome not in self.OUTCOMES:
            raise ValueError("outcome must be one of %s, got %r"
                             % (", ".join(self.OUTCOMES), self.outcome))
        if not self.decided_by:
            raise ValueError("a decision needs a named decision maker")
        if not self.decided_at:
            self.decided_at = datetime.now(timezone.utc).isoformat(
                timespec="seconds")

    def unanswered(self) -> list:
        """Blocking flags with no disposition recorded against them.

        A drill decision with an unanswered `act` flag is the thing this
        module is for. It is not forbidden -- an exploration director may
        overrule anything -- but it cannot be invisible.
        """
        if self.risked is None:
            return []
        answered = {d.rule for d in self.dispositions
                    if d.disposition != "open"}
        return [f for f in self.risked.must_answer if f.rule not in answered]

    def as_payload(self) -> dict:
        """Everything an auditor would need, flattened for the ledger."""
        payload = {
            "schema": SCHEMA,
            "calculation": CALCULATION,
            "prospect": self.prospect,
            "basin": self.basin,
            "outcome": self.outcome,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at,
            "rationale": self.rationale,
            "dispositions": [d.as_dict() for d in self.dispositions],
            "unanswered_blocking_flags": [f.rule for f in self.unanswered()],
        }

        if self.risked is not None:
            payload["chance_of_success"] = round(
                self.risked.chance_of_success, 6)
            payload["factors"] = {k: round(v, 4)
                                  for k, v in self.risked.factors.items()}
            payload["flags"] = [
                {"rule": f.rule, "severity": f.severity,
                 "headline": f.headline, "evidence": list(f.evidence),
                 "suggests": f.suggests}
                for f in self.risked.flags]

        if self.volumes is not None:
            payload["recoverable_m3"] = {
                k: round(v, 1) for k, v in self.volumes.recoverable_m3.items()}
            payload["recoverable_mean_m3"] = round(
                self.volumes.recoverable_mean_m3, 1)
            payload["volumetrics_seed"] = self.volumes.seed
            payload["volumetrics_samples"] = self.volumes.samples
            payload["percentile_convention"] = self.volumes.convention

        if self.case is not None:
            payload["economics"] = {
                "well_cost_musd": self.case.well_cost_musd,
                "subsidy_musd": round(self.case.subsidy_musd, 2),
                "operator_cost_musd": round(self.case.operator_cost_musd, 2),
                "effective_share": round(self.case.effective_share, 4),
                "cap_binds": self.case.cap_binds,
                "expected_value_musd": round(self.case.expected_value_musd, 2),
                "expected_value_gross_musd": round(
                    self.case.expected_value_gross_musd, 2),
            }

        if self.information is not None:
            payload["value_of_information"] = {
                "survey": self.information.survey,
                "voi_musd": round(self.information.value_of_information_musd, 2),
                "survey_cost_musd": self.information.survey_cost_musd,
                "decision": self.information.decision,
                "reason": self.information.reason,
            }

        return payload

    def line(self) -> str:
        unanswered = len(self.unanswered())
        return "%s (%s): %s by %s%s" % (
            self.prospect, self.basin, self.outcome, self.decided_by,
            "  [%d unanswered blocking flag(s)]" % unanswered
            if unanswered else "")


def record(ledger: Ledger, decision: Decision):
    """Append one decision and return the ledger record.

    Deliberately does not refuse a decision with unanswered blocking
    flags. Refusing would push the real decision outside the ledger,
    which is the opposite of the goal: a record of an overruled flag is
    worth far more than a clean ledger that stops at the hard cases. The
    unanswered flags are written into the payload instead, so the record
    carries its own objection.
    """
    return ledger.append(decision.as_payload())


def decisions_in(ledger: Ledger) -> list:
    """Every frontier decision in the ledger, oldest first."""
    return [r for r in ledger.records()
            if r.payload.get("calculation") == CALCULATION]


def overruled(ledger: Ledger) -> list:
    """Decisions that went ahead with a blocking flag unanswered.

    The report an auditor asks for first, and the reason the field is in
    the payload rather than computed on the way in.
    """
    return [r for r in decisions_in(ledger)
            if r.payload.get("outcome") == "drill"
            and r.payload.get("unanswered_blocking_flags")]
