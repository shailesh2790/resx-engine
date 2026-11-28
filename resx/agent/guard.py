"""The number guard: an agent may only show numbers that something produced.

The registry makes sure every tool answer carries its provenance. That is
half the rule. The other half is the final answer the model writes, which
no tool touches, and where a language model will happily round, convert,
add up or simply invent. This module checks that answer mechanically:
every number in it must trace to the question, a tool input or a tool
output, allowing for the rounding and percent conversions a careful
engineer would do when writing the figure down.

What it cannot do. It checks that a number exists somewhere in the
evidence, not that it is used in the right sentence: "oil rate 504" where
504 was actually the gas rate passes. Small integers are let through
because they are mostly counts ("3 wells", "step 2"); a model that
invents a small integer is not caught. Derived arithmetic -- a sum or a
difference the model worked out itself -- is flagged, by design: if the
figure matters, a tool should compute it.
"""
from __future__ import annotations

import json
import re

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
SMALL_INT = 12        # counts and list numbers below this pass unchecked


def numbers_in(text: str):
    """(value, decimals, raw) for each number written in the text."""
    out = []
    for m in _NUM.finditer(text or ""):
        raw = m.group(0)
        clean = raw.replace(",", "")
        try:
            val = float(clean)
        except ValueError:
            continue
        dec = len(clean.split(".")[1]) if "." in clean and "e" not in clean.lower() else 0
        out.append((val, dec, raw))
    return out


def evidence_values(obj, acc=None):
    """Every number anywhere inside a nested structure."""
    acc = [] if acc is None else acc
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            evidence_values(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            evidence_values(v, acc)
    elif isinstance(obj, str):
        acc.extend(v for v, _, _ in numbers_in(obj))
    return acc


def _close(x, dec, g):
    # Written to `dec` decimals, x stands for anything that rounds to it;
    # also allow a 0.6% relative slack for "about" figures.
    half = 0.5 * 10 ** (-dec)
    return abs(x - g) <= max(half + 1e-9, 0.006 * abs(g))


def ungrounded(answer: str, evidence) -> list:
    """Numbers in `answer` that no evidence value accounts for."""
    pool = evidence_values(evidence)
    bad = []
    for x, dec, raw in numbers_in(answer):
        if dec == 0 and abs(x) < SMALL_INT:
            continue
        if 1900 <= x <= 2100 and dec == 0:      # years, citations
            continue
        if any(_close(x, dec, g) or _close(x / 100.0, dec + 2, g)
               or _close(x * 100.0, max(dec - 2, 0), g) for g in pool):
            continue
        bad.append(raw)
    return bad


def as_evidence(text: str):
    """Pull the JSON block out of a registry answer, falling back to text."""
    m = re.search(r"```json\n(.*?)\n```", text or "", re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return text or ""
