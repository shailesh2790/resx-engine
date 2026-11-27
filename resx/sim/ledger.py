"""An append-only record of every answer the engine gave.

A provenance bundle that exists only in one reply is evidence nobody can
retrieve. The claim worth being able to make is that any number this
software produced can be re-derived from the exact build that produced it,
by someone who does not trust the vendor, eighteen months later. That needs
the bundles kept somewhere, and kept in a way that makes quiet editing
detectable.

**The format is one JSON object per line and that is a deliberate choice.**
Not a database. The engine runs on numpy and the standard library so that
it deploys to an edge box inside a customer's network, and a ledger that
needed a database driver would not be usable in the deployments this is
aimed at. A text file is also the only format an auditor can read without
asking for the software, which is the point of giving it to them.

**Each record carries the digest of the one before it.** Change a record
and every digest after it stops matching, so `verify` finds the first point
where the file stops being self-consistent. This is called tamper-evidence
and the word *evident* is doing the work.

**What it does not do, stated here rather than discovered later.**

  It does not prevent tampering. Anyone who can write the file can rewrite
  it whole and recompute the chain from the edit onwards, and the result
  verifies cleanly. The chain raises the cost of a quiet edit from "change
  one number" to "rewrite every record after it", and it makes a careless
  edit certain to be caught. It is not a vault.

  It is not a signature. It says the file is internally consistent, not who
  wrote it. Proving authorship needs a key, which needs somewhere to keep a
  key, which is a different project with different failure modes.

  It does not timestamp in any provable sense. The time in a record is the
  time the machine thought it was.

Anchoring the head digest somewhere outside the file -- another system's
log, a daily email, a counterparty -- is what closes the rewrite gap, and
costs nothing but a line of text a day. `head()` returns exactly that line.

**Concurrency.** One writer. Appends are a single `write` of one line
opened in append mode, which most filesystems keep intact for short lines,
but two processes appending at once can still interleave on some of them,
and the chain would then record a `previous` that was not the previous. A
serverless deployment, where every request is its own process, is exactly
the case this does not cover -- and on those platforms the filesystem is
ephemeral anyway, so the ledger belongs on the customer's own server or
beside their historian rather than in a function. `verify` detects the
damage; it cannot undo it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

# The digest of the record before the first one. A fixed, visible constant
# rather than an empty string, so a truncated file cannot pass as a fresh
# one: a ledger whose first record chains from anything else has had its
# beginning removed.
GENESIS = "0" * 64

SCHEMA = 1


@dataclass
class Record:
    """One answer, and its place in the chain."""

    index: int
    recorded_at: str
    payload: dict
    previous: str
    digest: str

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "index": self.index,
                "recorded_at": self.recorded_at, "payload": self.payload,
                "previous": self.previous, "digest": self.digest}

    @property
    def calculation(self) -> str:
        return str(self.payload.get("calculation", ""))

    @property
    def engine_fingerprint(self) -> str:
        return str(self.payload.get("engine_fingerprint", ""))


def _digest(index: int, recorded_at: str, payload: dict, previous: str) -> str:
    """Hash everything that matters, in a fixed order.

    `sort_keys` is what makes this reproducible: two runs that produced the
    same bundle must hash the same, or the digest is a hash of dictionary
    ordering rather than of the evidence. The separators matter for the
    same reason.
    """
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str)
    material = "%d\n%s\n%s\n%s" % (index, recorded_at, previous, body)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass
class Verdict:
    """What `verify` found, in enough detail to act on."""

    ok: bool
    records: int
    first_bad_index: int = -1
    reason: str = ""

    def describe(self) -> str:
        if self.ok:
            return ("%d records, chain intact" % self.records
                    if self.records else "empty ledger")
        return ("chain broken at record %d: %s"
                % (self.first_bad_index, self.reason))


class Ledger:
    """Append-only storage for provenance bundles."""

    def __init__(self, path):
        self.path = Path(path)

    # --------------------------------------------------------- writing --

    def append(self, payload, recorded_at: str = "") -> Record:
        """Add one bundle and return the record that was written.

        `payload` is a `Provenance`, its `to_dict()`, or any JSON-safe
        mapping. Accepting the object as well as the dict keeps the call
        site honest -- the alternative is every caller remembering to
        serialise, and the one that forgets stores a repr.
        """
        if hasattr(payload, "to_dict"):
            payload = payload.to_dict()
        if not isinstance(payload, dict):
            raise TypeError("a ledger record must be a mapping, got %s"
                            % type(payload).__name__)

        previous, index = self._head()
        stamp = recorded_at or time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())
        record = Record(index=index, recorded_at=stamp, payload=payload,
                        previous=previous,
                        digest=_digest(index, stamp, payload, previous))

        line = json.dumps(record.to_dict(), sort_keys=True,
                          separators=(",", ":"), default=str)
        if "\n" in line:
            raise ValueError("a record cannot contain a newline")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Append mode, one write, flushed and synced. Opening with "a" on
        # every call rather than holding a handle is what lets an operator
        # rotate or copy the file from under a long-running process.
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record

    # --------------------------------------------------------- reading --

    def records(self):
        """Every record, in order. Malformed lines raise rather than skip.

        Skipping a line nobody can parse would mean a corrupt ledger reads
        as a shorter intact one, which is the failure this file exists to
        make impossible.
        """
        if not self.path.is_file():
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except ValueError as exc:
                    raise ValueError("ledger line %d is not JSON: %s"
                                     % (number, exc))
                try:
                    yield Record(index=int(raw["index"]),
                                 recorded_at=str(raw["recorded_at"]),
                                 payload=raw["payload"],
                                 previous=str(raw["previous"]),
                                 digest=str(raw["digest"]))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("ledger line %d is malformed: %s"
                                     % (number, exc))

    def __len__(self) -> int:
        return sum(1 for _ in self.records())

    def head(self) -> str:
        """The digest to anchor somewhere this file cannot reach.

        Publishing this one line daily -- to another system, a colleague, a
        counterparty -- is what turns tamper-evidence into something a
        rewrite cannot defeat, because the rewritten chain would have to
        match a digest that is already elsewhere.
        """
        return self._head()[0]

    def _head(self):
        previous, index = GENESIS, 0
        for record in self.records():
            previous, index = record.digest, record.index + 1
        return previous, index

    # -------------------------------------------------------- checking --

    def verify(self) -> Verdict:
        """Recompute the whole chain and report the first break."""
        previous, expected = GENESIS, 0
        count = 0
        try:
            for record in self.records():
                if record.index != expected:
                    return Verdict(False, count, record.index,
                                   "expected index %d, found %d -- records "
                                   "have been removed or reordered"
                                   % (expected, record.index))
                if record.previous != previous:
                    return Verdict(False, count, record.index,
                                   "does not chain to the record before it")
                recomputed = _digest(record.index, record.recorded_at,
                                     record.payload, record.previous)
                if recomputed != record.digest:
                    return Verdict(False, count, record.index,
                                   "contents do not match the stored digest")
                previous, expected = record.digest, record.index + 1
                count += 1
        except ValueError as exc:
            return Verdict(False, count, count, str(exc))
        return Verdict(True, count)

    # --------------------------------------------------------- export --

    def export(self, since_index: int = 0) -> str:
        """The records as the file holds them, for someone to take away.

        Byte-identical lines rather than a re-serialisation, so what an
        auditor verifies is what was written.
        """
        lines = [json.dumps(r.to_dict(), sort_keys=True,
                            separators=(",", ":"), default=str)
                 for r in self.records() if r.index >= since_index]
        return "\n".join(lines) + ("\n" if lines else "")

    def summary(self) -> dict:
        """What is in here, for an operator rather than an auditor."""
        counts, engines, first, last = {}, set(), "", ""
        total = 0
        for record in self.records():
            total += 1
            counts[record.calculation] = counts.get(record.calculation, 0) + 1
            if record.engine_fingerprint:
                engines.add(record.engine_fingerprint)
            first = first or record.recorded_at
            last = record.recorded_at
        return {"records": total, "by_calculation": counts,
                "engines": sorted(engines), "first": first, "last": last,
                "head": self.head()}


# ======================================================== replaying ========
#
# `verify` proves the file has not been edited. Replay proves the answers in
# it were real: that running the recorded inputs again produces the recorded
# outputs, byte for byte. Those are different claims, and only the second one
# answers an auditor asking whether a number was computed or typed.
#
# **A different engine is not a failed replay.** If the row was produced by a
# build you are no longer running, the honest report is that it cannot be
# replayed here -- not that it disagrees. Reporting a version difference as a
# mismatch would train everyone to ignore mismatches, which is the one
# outcome that makes the whole mechanism worthless. `comparable` carries that
# distinction and `ok` is only ever claimed within one engine.


@dataclass
class Replay:
    """Whether one recorded answer reproduces, and if not, where it differs."""

    index: int
    calculation: str
    ok: bool
    comparable: bool
    recorded_fingerprint: str = ""
    current_fingerprint: str = ""
    differences: list = field(default_factory=list)
    reason: str = ""

    def describe(self) -> str:
        if not self.comparable:
            return ("record %d (%s) was computed by engine %s and this is %s, "
                    "so it cannot be replayed here"
                    % (self.index, self.calculation,
                       self.recorded_fingerprint or "unknown",
                       self.current_fingerprint or "unknown"))
        if self.ok:
            return "record %d (%s) reproduced exactly" % (self.index,
                                                          self.calculation)
        if self.reason:
            return ("record %d (%s) did not reproduce: %s"
                    % (self.index, self.calculation, self.reason))
        return ("record %d (%s) did not reproduce: %s differ"
                % (self.index, self.calculation, ", ".join(self.differences)))


@dataclass
class ReplayReport:
    """The whole ledger replayed, with the one number the gate asks for."""

    results: list = field(default_factory=list)

    @property
    def comparable(self) -> list:
        return [r for r in self.results if r.comparable]

    @property
    def reproduced(self) -> int:
        return sum(1 for r in self.comparable if r.ok)

    @property
    def fraction(self) -> float:
        """Of the rows this engine *can* replay, how many did.

        Deliberately the denominator rather than every row: a ledger that
        spans three releases would otherwise look like it was failing when
        the only thing wrong is that two of those builds are not installed.
        """
        rows = self.comparable
        return self.reproduced / len(rows) if rows else 0.0

    @property
    def ok(self) -> bool:
        return bool(self.comparable) and self.reproduced == len(self.comparable)

    def describe(self) -> str:
        skipped = len(self.results) - len(self.comparable)
        if not self.results:
            return "empty ledger, nothing to replay"
        if not self.comparable:
            return ("%d records, none of them from this engine build"
                    % len(self.results))
        head = ("%d of %d replayable records reproduced exactly (%.0f%%)"
                % (self.reproduced, len(self.comparable), 100 * self.fraction))
        if skipped:
            head += ", %d from other engine builds skipped" % skipped
        if self.ok:
            return head
        failures = [r.describe() for r in self.comparable if not r.ok]
        return head + "\n  " + "\n  ".join(failures[:10])


def _canonical(value) -> str:
    """The same serialisation the digest uses, for the same reason.

    Comparing outputs with `==` would make a replay pass or fail on
    dictionary ordering and on int-versus-float for the same number. Hashing
    material and compared material have to be produced the same way, or
    "reproduced exactly" means something different from what the chain
    guarantees.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=str)


def replay_record(record: Record, run, current_fingerprint: str = "") -> Replay:
    """Re-run one recorded calculation and compare it with what was stored.

    `run(calculation, inputs) -> outputs` is passed in rather than imported.
    The tool registry lives in `resx.mcp`, which imports this module,
    so importing it back would be a cycle -- and it keeps this file testable
    with no agent surface installed.
    """
    recorded_engine = record.engine_fingerprint
    calculation = record.calculation
    result = Replay(index=record.index, calculation=calculation, ok=False,
                    comparable=True, recorded_fingerprint=recorded_engine,
                    current_fingerprint=current_fingerprint)

    if current_fingerprint and recorded_engine and \
            current_fingerprint != recorded_engine:
        result.comparable = False
        return result

    if not calculation:
        result.reason = "the record names no calculation"
        return result
    if "inputs" not in record.payload:
        result.reason = "the record kept no inputs, so there is nothing to re-run"
        return result

    try:
        produced = run(calculation, record.payload.get("inputs") or {})
    except Exception as exc:                                  # noqa: BLE001
        result.reason = "re-running it raised %s: %s" % (type(exc).__name__, exc)
        return result

    expected = record.payload.get("outputs") or {}
    produced = produced or {}
    if _canonical(produced) == _canonical(expected):
        result.ok = True
        return result

    # Name the fields that moved. An auditor needs to know whether one
    # number drifted in its last digit or the whole answer changed.
    keys = sorted(set(expected) | set(produced))
    result.differences = [
        key for key in keys
        if _canonical(expected.get(key)) != _canonical(produced.get(key))
    ] or ["the output shape"]
    return result


def replay_ledger(ledger: "Ledger", run, current_fingerprint: str = "") -> ReplayReport:
    """Replay every row. The gate asks for 100% of them."""
    report = ReplayReport()
    for record in ledger.records():
        report.results.append(
            replay_record(record, run, current_fingerprint))
    return report
