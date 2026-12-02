"""Where artifacts live, and the two calls a user makes.

    from resx.hub import load, push
    card = load("resx/dynacard-baseline")
    push(card, files={"model.json": blob})

A directory on disk, content-addressed, with a card and a verification
report beside every artifact. That is enough to be useful offline and on
an air-gapped site, which is the deployment that matters most here, and
it is the same shape a served hub would expose over HTTP later.

**Push verifies before it writes.** An artifact with an incomplete card
or a flagged upload does not land and then get reviewed; it does not
land. The alternative -- publish now, check later -- is how a hub ends
up with operator data in its history, and history is the part you cannot
take back.

**Nothing is overwritten.** A version that exists is immutable, because
a leaderboard that cites `v0.2.0` has to mean the same thing next month.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
from dataclasses import asdict

from resx.hub.card import Card, check
from resx.hub.scan import scan_upload
from resx.hub.verify import Report, verify


def root() -> pathlib.Path:
    """Where the local hub lives. One environment variable, no config."""
    return pathlib.Path(os.environ.get("RESX_HUB", pathlib.Path.home()
                                       / ".resx" / "hub"))


class Refused(RuntimeError):
    """An artifact that will not be published, and why."""


def _slug(name: str) -> pathlib.Path:
    owner, _, item = name.partition("/")
    return root() / owner / item


def push(card: Card, files: dict = None, model=None, force_review: bool = False,
         verify_model: bool = True) -> Report:
    """Publish one artifact, if it passes.

    Returns the verification report, which is written beside the card so
    a reader sees the badge and the evidence for it together.
    """
    problems = check(card)
    if problems:
        raise Refused("the card is incomplete:\n  - "
                      + "\n  - ".join(problems))

    files = dict(files or {})
    scan = scan_upload(files.items())
    if scan.needs_review and not force_review:
        raise Refused(
            "the upload needs review before it can be published:\n"
            + scan.describe()
            + "\n\nIf every flag is expected -- a public benchmark well, a "
              "synthetic coordinate -- push again with force_review=True and "
              "the flags are recorded with the artifact.")

    report = (verify(card, model=model) if verify_model
              else Report(name=card.name))

    target = _slug(card.name) / card.version
    if target.exists():
        raise Refused(
            "%s version %s is already published. A version that exists is "
            "immutable, because a leaderboard citing it has to mean the same "
            "thing next month. Bump the version."
            % (card.name, card.version))

    target.mkdir(parents=True)
    (target / "card.json").write_text(card.to_json(), encoding="utf-8")
    (target / "verification.json").write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True, default=str),
        encoding="utf-8")
    if scan.flags:
        (target / "review.json").write_text(
            json.dumps([asdict(f) for f in scan.flags], indent=2),
            encoding="utf-8")

    digests = {}
    for name, content in files.items():
        blob = content.encode("utf-8") if isinstance(content, str) else content
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        digests[name] = hashlib.sha256(blob).hexdigest()[:16]
    (target / "files.json").write_text(json.dumps(digests, indent=2,
                                                  sort_keys=True),
                                       encoding="utf-8")
    _write_latest(card)
    return report


def _write_latest(card: Card) -> None:
    (_slug(card.name) / "latest.json").write_text(
        json.dumps({"version": card.version}), encoding="utf-8")


def load(name: str, version: str = "") -> dict:
    """An artifact's card, its verification report and its file digests."""
    base = _slug(name)
    if not version:
        pointer = base / "latest.json"
        if not pointer.is_file():
            raise KeyError("nothing published at %r" % name)
        version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
    target = base / version
    if not target.is_dir():
        raise KeyError("%r has no version %s" % (name, version))
    out = {
        "card": Card.from_json((target / "card.json").read_text(encoding="utf-8")),
        "path": str(target),
    }
    for extra in ("verification", "files", "review"):
        path = target / ("%s.json" % extra)
        if path.is_file():
            out[extra] = json.loads(path.read_text(encoding="utf-8"))
    return out


def items(item_type: str = "", badge: str = "") -> list:
    """Everything published locally, newest version of each."""
    base = root()
    if not base.is_dir():
        return []
    found = []
    for pointer in sorted(base.glob("*/*/latest.json")):
        name = "%s/%s" % (pointer.parent.parent.name, pointer.parent.name)
        try:
            entry = load(name)
        except (KeyError, OSError, ValueError):
            continue
        card = entry["card"]
        if item_type and card.item_type != item_type:
            continue
        earned = (entry.get("verification") or {}).get("tiers") or {}
        highest = "none"
        for tier in ("card", "physics", "benchmark", "field"):
            if earned.get(tier) is True:
                highest = tier
            else:
                break
        if badge and highest != badge:
            continue
        found.append({"name": name, "type": card.item_type,
                      "version": card.version, "badge": highest,
                      "licence": card.licence, "summary": card.summary})
    return found


def remove(name: str) -> None:
    """Take an artifact down. Used by the 24-hour takedown rule."""
    target = _slug(name)
    if target.is_dir():
        shutil.rmtree(target)
