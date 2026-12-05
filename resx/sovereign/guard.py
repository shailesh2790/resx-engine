"""No figure reaches an engineer that the engine did not compute.

This is S7, and the PRD makes it the one hard gate: zero failures, not a
percentage. The reason it is a gate rather than a target is in the prior
work the PRD cites -- EnergyGPT lifted multiple-choice accuracy from
0.73 to 0.89 by fine-tuning and reported that **invented numbers
persisted anyway**. Training reduces the rate. It does not reach zero,
and a pressure that is wrong by a factor of ten looks exactly like a
pressure that is right.

So the guard is mechanical. Every numeric literal in a draft answer is
extracted and matched against what the engine actually returned, the
numbers the engineer supplied, and any cited passage. Anything left over
blocks the answer.

**Matching has to understand rounding, or it is useless.** The engine
returns 510.7952; a readable answer says 510.8, and a guard that
demanded exact equality would block every well-written sentence and be
switched off within a day. So a figure matches if any permitted number
agrees with it *to the precision the text itself used*. 510.8 matches
510.7952 because 510.7952 rounds to 510.8; so does 511, which is the
same number stated to three figures. What does not match is a figure
claiming precision the engine never produced -- 510.79999 is a
different number from 510.7952 and is reported as one.

**What is deliberately allowed through.** Numbers the engineer put in
the question, because repeating the input back is not an invention.
Small integers used as ordinals -- step 2, the third well -- because
they are structure, not measurement. Years. Anything else is an
invention until proved otherwise, and the burden sits that way round on
purpose.

**What this does not do.** It cannot tell whether a number is the
*right* one: an answer that quotes the wellhead pressure where the
bottomhole pressure was asked for passes, because both came from the
engine. That is a correctness question for the benchmark's end-to-end
suite, not for a guard that runs on every answer.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Integers at or below this, written without a decimal point, are read as
# ordinals or counts rather than measurements. "step 3" and "all 4 wells"
# are structure. Set low: a reservoir pressure is never 7.
ORDINAL_CEILING = 12

# Four-digit integers in this range are read as years.
YEAR_RANGE = (1900, 2100)

# The comma branch requires an actual comma group. Written with `*` it
# matched at most three digits of any plain number, so "2026" came out as
# 202 and 6 and "1240" as 124 and 0 -- which is not a cosmetic bug in a
# gate: a fabricated figure chopped into small pieces passes, because
# each piece is small enough to read as an ordinal.
NUMBER = re.compile(r"""
    (?<![\w.])                             # not mid-identifier
    (?:
        -?\d{1,3}(?:,\d{3})+(?:\.\d+)?     # 1,240  19,741,876.4
      | -?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?   # 510.8  2026  1.5e6
    )
""", re.X)


@dataclass
class Figure:
    """One number found in a draft answer."""

    text: str
    value: float
    significant: int
    grounded_in: str = ""         # where it was found, if it was

    @property
    def grounded(self) -> bool:
        return bool(self.grounded_in)


@dataclass
class GuardReport:
    """Whether the answer may be shown, and which figures failed."""

    figures: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def invented(self) -> list:
        return [f for f in self.figures if not f.grounded]

    @property
    def passed(self) -> bool:
        return not self.invented

    def describe(self) -> str:
        if self.passed:
            return ("%d figure%s in this answer, every one traced to the "
                    "engine or a cited source"
                    % (len(self.figures),
                       "" if len(self.figures) == 1 else "s"))
        return ("blocked: %s %s in no engine output and no cited source. "
                "A number an engineer cannot trace is worse than no answer."
                % (", ".join(f.text for f in self.invented),
                   "appears" if len(self.invented) == 1 else "appear"))


def significant_digits(text: str) -> int:
    """How precisely the text stated this number.

    "510.8" claims four significant figures; "510" claims three. That is
    the precision the match is held to, so a well-rounded answer passes
    and a spuriously precise one does not.
    """
    digits = text.replace(",", "").replace("-", "").lstrip("0")
    if "." in digits:
        whole, _, fraction = digits.partition(".")
        whole = whole.lstrip("0")
        if whole:
            return len(whole) + len(fraction)
        return len(fraction.lstrip("0")) or 1
    return len(digits.rstrip("0")) or 1


def _round_to(value: float, digits: int) -> float:
    if value == 0.0 or not math.isfinite(value):
        return value
    magnitude = math.floor(math.log10(abs(value)))
    return round(value, -(magnitude - digits + 1))


def agrees(stated: float, candidate: float, digits: int) -> bool:
    """Whether a permitted number supports a figure as written."""
    if not math.isfinite(stated) or not math.isfinite(candidate):
        return False
    if stated == candidate:
        return True
    return _round_to(candidate, digits) == _round_to(stated, digits)


def numbers_in(value, found=None) -> list:
    """Every number anywhere inside a nested structure."""
    found = [] if found is None else found
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            found.append(float(value))
    elif isinstance(value, dict):
        for item in value.values():
            numbers_in(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            numbers_in(item, found)
    elif isinstance(value, str):
        for match in NUMBER.finditer(value):
            try:
                found.append(float(match.group(0).replace(",", "")))
            except ValueError:
                continue
    return found


def check(answer: str, engine_outputs=None, asked: str = "",
          citations=None) -> GuardReport:
    """Run the gate over a draft answer.

    `engine_outputs` is whatever the tools returned -- the provenance
    bundles, the outputs dict, a list of them; it is walked for every
    number it contains. `asked` is the engineer's own question, because
    repeating an input is not an invention. `citations` are passages the
    answer claims to rest on.
    """
    report = GuardReport()

    permitted = numbers_in(engine_outputs or [])
    from_question = set(numbers_in(asked or ""))
    for passage in (citations or []):
        permitted.extend(numbers_in(passage))

    if not permitted:
        report.notes.append(
            "no engine output was supplied to check against, so every "
            "figure below is unsupported by construction. A guard with "
            "nothing to compare to must fail closed, not wave the answer "
            "through.")

    for match in NUMBER.finditer(answer or ""):
        text = match.group(0)
        try:
            value = float(text.replace(",", ""))
        except ValueError:
            continue
        digits = significant_digits(text)

        if "." not in text and abs(value) <= ORDINAL_CEILING:
            continue                      # step 2, the third well
        if ("." not in text and float(value).is_integer()
                and YEAR_RANGE[0] <= value <= YEAR_RANGE[1]):
            continue                      # a year

        # The engine reports fractions and a readable answer reports
        # percentages. Accepting value/100 as well is a specific rule for
        # a specific notation -- it is not a tolerance, and it applies
        # only where the text actually wrote a per-cent sign.
        wrote_percent = answer[match.end():match.end() + 1] == "%"
        candidates_for = [value] + ([value / 100.0] if wrote_percent else [])

        figure = Figure(text=text, value=value, significant=digits)
        for stated in candidates_for:
            if any(agrees(stated, candidate, digits)
                   for candidate in from_question):
                figure.grounded_in = "the question"
                break
            if any(agrees(stated, candidate, digits)
                   for candidate in permitted):
                figure.grounded_in = "engine output"
                break
        report.figures.append(figure)

    return report
