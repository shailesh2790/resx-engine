"""What an upload is checked for before it is published.

The PRD's hard rule is that no operator data is ever published without a
written release, and the realistic threat is not a deliberate leak. It
is a spreadsheet committed by reflex: a well list with real names, a
survey with real coordinates, an API key in a notebook.

So this checks shapes rather than a list of secrets. A list of real
field names would itself be the thing it protects, and publishing the
guard alongside the names is how that fails. What is enforceable in the
open is structural: coordinates that resolve to a real place, well
identifiers in the formats operators actually use, credentials, and the
file types that only ever carry measurements.

**It flags rather than deletes.** An upload that trips a check goes to
review, because a well called `NORNE-F-1H` is a public benchmark and a
well called `A-07` is probably nothing. A scanner that silently stripped
either would destroy work and teach people to route around it.

Extends the same idea as `test_nothing_private_ships`, which guards the
repository. This guards what strangers upload.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Formats that only ever carry measurements, and which an author almost
# never means to publish on a first upload.
MEASUREMENT_SUFFIXES = {".las", ".dlis", ".lis", ".segy", ".sgy", ".witsml",
                        ".ecl", ".unrst", ".smspec", ".unsmry"}

# Latitude/longitude pairs precise enough to put a rig on a map. Three
# decimal places is about a hundred metres.
_COORD = re.compile(
    r"[-+]?\b(?:[0-8]?\d|90)\.\d{3,}\s*[,;]\s*[-+]?\b(?:1[0-7]\d|[0-9]?\d)\.\d{3,}")

# Credentials, which are the other thing that escapes by reflex.
_SECRETS = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "an AWS access key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "a private key"),
    (re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"), "an API token"),
    (re.compile(r"(?i)\b(password|passwd|secret)\s*[:=]\s*\S{6,}"),
     "a password in plain text"),
)

# Self-labelled confidential material has already told us what it is.
_LABELS = (
    (re.compile(r"(?i)operator[- ]derived"), "it labels itself operator-derived"),
    (re.compile(r"(?i)\bnot for publication\b"), "it says not for publication"),
    (re.compile(r"(?i)\bconfidential\b"), "it says confidential"),
    (re.compile(r"(?i)\bunder NDA\b"), "it says it is under NDA"),
    (re.compile(r"(?i)\bdo not distribute\b"), "it says do not distribute"),
)

# Well identifiers in the shapes operators actually use. Deliberately
# narrow: this catches a pasted well list, not every hyphenated word.
_WELL_ID = re.compile(
    r"\b(?:[A-Z]{2,6}[- ]?\d{1,4}[- ]?[A-Z]?\d{0,2}[HSTV]?)\b")
# API well numbers, which are unambiguous and public-record in the US
# but still identify an asset.
_API_NUMBER = re.compile(r"\b\d{2}-?\d{3}-?\d{5}\b")


@dataclass
class Flag:
    kind: str
    where: str
    why: str
    sample: str = ""


@dataclass
class ScanResult:
    flags: list = field(default_factory=list)
    scanned: int = 0

    @property
    def clean(self) -> bool:
        return not self.flags

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)

    def describe(self) -> str:
        if self.clean:
            return "%d files scanned, nothing flagged." % self.scanned
        lines = ["%d files scanned, %d flagged for review:"
                 % (self.scanned, len(self.flags))]
        for flag in self.flags:
            lines.append("  %-18s %s -- %s" % (flag.kind, flag.where, flag.why))
        return "\n".join(lines)


def scan_text(name: str, text: str, well_id_threshold: int = 8) -> list:
    """Everything worth a human's attention in one file."""
    flags = []

    for pattern, why in _LABELS:
        found = pattern.search(text)
        if found:
            flags.append(Flag("self-labelled", name, why, found.group(0)[:40]))
            break

    for pattern, why in _SECRETS:
        found = pattern.search(text)
        if found:
            flags.append(Flag("credential", name, why))
            break

    coords = _COORD.findall(text)
    if coords:
        flags.append(Flag(
            "coordinates", name,
            "%d coordinate pairs precise enough to locate a wellsite"
            % len(coords), coords[0][:40]))

    api_numbers = _API_NUMBER.findall(text)
    if len(api_numbers) >= 3:
        flags.append(Flag("well-identifier", name,
                          "%d API well numbers" % len(api_numbers),
                          api_numbers[0]))

    # A handful of well-shaped strings is a code sample. A column of them
    # is a well list.
    identifiers = set(_WELL_ID.findall(text))
    if len(identifiers) >= well_id_threshold:
        flags.append(Flag(
            "well-identifier", name,
            "%d distinct well-shaped identifiers, which looks like a well "
            "list rather than an example" % len(identifiers)))
    return flags


def scan_upload(files, well_id_threshold: int = 8) -> ScanResult:
    """Check an upload. `files` is an iterable of (name, bytes-or-str).

    Nothing is rejected here. The result says what a reviewer should look
    at, because the difference between a public benchmark well and
    somebody's asset is context this cannot see.
    """
    result = ScanResult()
    for name, content in files:
        result.scanned += 1
        lower = str(name).lower()

        for suffix in MEASUREMENT_SUFFIXES:
            if lower.endswith(suffix):
                result.flags.append(Flag(
                    "measurement-file", str(name),
                    "%s files carry measurements and are rarely meant for a "
                    "first upload" % suffix))
                break

        if isinstance(content, bytes):
            try:
                content = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
        if not isinstance(content, str):
            continue
        result.flags.extend(scan_text(str(name), content,
                                      well_id_threshold))
    return result
