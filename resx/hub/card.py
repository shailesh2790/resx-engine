"""The card: what an artifact must say about itself before anyone uses it.

A model page on a general hub can get away with a paragraph and a
download count. An engineer deciding whether to run a dynacard
classifier on their own wells cannot. They need to know what it was
trained on, what range it was tested across, what units it expects, and
what licence they are accepting -- and if any of those is missing, the
honest answer is that the model is not usable rather than that it is
undocumented.

So the card is a schema with required fields per item type, and an
artifact with an incomplete card does not get a badge. That is tier one
of verification and it is entirely mechanical, which is the point: it
costs the author ten minutes and saves every reader an afternoon.

**Units are required on every input.** Not because a schema looks
tidier that way, but because the single commonest failure in this domain
is a number in the wrong unit, and a model that does not say whether it
wants a fraction or a percentage will be given both.

**Known gaps are required on datasets.** Every real dataset has them --
a channel that reads zero, a period where the meter was out, wells that
were renamed. A dataset card that claims none is either lying or has not
been looked at, and both are worth knowing before you train on it.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

ITEM_TYPES = ("model", "dataset", "environment", "benchmark", "tool", "app")

# What each kind of item must state. Everything here is a thing a reader
# needs in order to decide whether to use the artifact at all.
REQUIRED = {
    "model": ("task", "inputs", "training_data", "tested_range", "licence"),
    "dataset": ("source", "licence", "units", "size", "known_gaps"),
    "environment": ("task", "reward", "difficulty_range", "anti_cheating"),
    "benchmark": ("version", "splits", "scoring", "rules"),
    "tool": ("correlations", "validity_limits", "test_coverage", "licence"),
    "app": ("uses_model", "uses_tools", "licence"),
}

# Licences the hub will accept without a human reading them. Anything
# else is allowed but routed to review, because "custom" is where
# redistribution problems live.
KNOWN_LICENCES = (
    "apache-2.0", "mit", "bsd-3-clause", "cc-by-4.0", "cc-by-sa-4.0",
    "cc0-1.0", "odbl-1.0", "gpl-3.0", "lgpl-3.0", "proprietary",
    "equinor-open-data", "research-only",
)

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}/[a-z0-9][a-z0-9._-]{1,62}$")


@dataclass
class Card:
    """One artifact's declaration of itself."""

    name: str                       # "owner/item"
    item_type: str
    summary: str = ""
    licence: str = ""
    fields: dict = field(default_factory=dict)   # the type's required facts
    authors: list = field(default_factory=list)
    version: str = "0.1.0"
    engine_fingerprint: str = ""    # the engine this was verified against
    tags: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Card":
        data = json.loads(text)
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def check(card: Card) -> list:
    """Everything wrong with this card, in the order a reader would hit it.

    Returns a list of problems. Empty means the card is complete, which
    is tier one of verification -- not that the artifact is any good.
    """
    problems = []

    if not _NAME.match(card.name or ""):
        problems.append(
            "name must be 'owner/item' in lowercase, got %r" % (card.name,))
    if card.item_type not in ITEM_TYPES:
        problems.append("item_type must be one of %s, got %r"
                        % (", ".join(ITEM_TYPES), card.item_type))
        return problems
    if len((card.summary or "").split()) < 5:
        problems.append("summary must be a sentence, not a label")
    if not card.authors:
        problems.append("at least one author is required; an artifact "
                        "nobody will answer for is not usable")

    licence = (card.licence or "").strip().lower()
    if not licence:
        problems.append("licence is required")
    elif licence not in KNOWN_LICENCES:
        problems.append("licence %r is not one the hub recognises, so it "
                        "needs a human to read it before publication"
                        % card.licence)

    for required in REQUIRED[card.item_type]:
        value = card.fields.get(required)
        if value in (None, "", [], {}):
            problems.append("%s cards must state %r"
                            % (card.item_type, required))

    problems.extend(_check_inputs(card))
    problems.extend(_check_range(card))
    return problems


def _check_inputs(card: Card) -> list:
    """Every declared input needs a unit, or it will be fed the wrong one."""
    if card.item_type not in ("model", "tool"):
        return []
    inputs = card.fields.get("inputs")
    if not isinstance(inputs, dict):
        return [] if inputs in (None, "", [], {}) else [
            "inputs must be an object of {name: unit}"]
    problems = []
    for name, unit in inputs.items():
        if not str(unit or "").strip():
            problems.append(
                "input %r has no unit. The commonest failure in this domain "
                "is a number in the wrong unit, and a model that does not "
                "say whether it wants a fraction or a percentage will be "
                "given both." % name)
    return problems


def _check_range(card: Card) -> list:
    """A tested range must be a range, with both ends, the right way round."""
    if card.item_type != "model":
        return []
    tested = card.fields.get("tested_range")
    if not isinstance(tested, dict):
        return [] if tested in (None, "", [], {}) else [
            "tested_range must be an object of {quantity: [low, high]}"]
    problems = []
    for quantity, span in tested.items():
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or not all(isinstance(x, (int, float)) for x in span)):
            problems.append("tested_range[%r] must be [low, high]" % quantity)
            continue
        if span[0] >= span[1]:
            problems.append("tested_range[%r] is %r, which is not a range"
                            % (quantity, list(span)))
    return problems


def template(item_type: str, name: str = "you/your-item") -> Card:
    """A card with every required field present and empty, to fill in.

    Handing somebody an empty file and a schema error is how a hub gets
    no uploads.
    """
    if item_type not in ITEM_TYPES:
        raise ValueError("item_type must be one of %s" % ", ".join(ITEM_TYPES))
    hints = {
        "inputs": {"example_input_name": "psia"},
        "tested_range": {"example_quantity": [0.0, 1.0]},
        "known_gaps": ["say what is missing; every real dataset has gaps"],
        "anti_cheating": ["what a model cannot do to earn reward"],
        "units": {"column_name": "stb/d"},
        "splits": {"train": 0, "dev": 0, "test": 0},
        "validity_limits": {"example_quantity": [0.0, 1.0]},
    }
    return Card(
        name=name, item_type=item_type,
        summary="", licence="",
        fields={key: hints.get(key, "") for key in REQUIRED[item_type]},
        authors=[])
