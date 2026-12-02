"""Task, Score, and the rules every family obeys.

ResX Gym turns the engine into training tasks whose reward is *computed*
rather than judged. That is the whole reason this exists: the two hard
problems in RL environments are reward hacking and making enough good
tasks, and a deterministic physics engine answers both. The reward is a
number the engine produced, and tasks are generated rather than written.

Four rules hold everywhere, and the tests enforce each one:

**`generate` is pure.** The same `(seed, split, difficulty)` gives a
byte-identical task, forever. A benchmark whose tasks drift is not a
benchmark, and a training run that cannot be replayed cannot be debugged.
Splits take disjoint seed ranges so a test task can never be generated
during training by accident.

**Ground truth comes from the engine, inside `generate`.** Not from a
table someone typed, and not recomputed later against a different build.
The engine fingerprint goes into `hidden` with the answer, so a score
computed against a different engine can be detected rather than silently
trusted.

**`score` never calls a language model.** It may call the engine again.
A model judging a model is the mechanism this whole package exists to
avoid.

**Every reward part is in [0, 1], and `reward` is a documented weighted
sum.** A trainer reads one number; an engineer reads the parts and the
reasons. Both have to be true at once.

The core deliberately imports no training library. Adapters wrap it, so
that when a trainer's API changes the environments do not.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

# Disjoint seed ranges, so a test task cannot be drawn during training.
SPLIT_BASE = {"train": 0, "dev": 10_000_000, "test": 20_000_000}


@dataclass(frozen=True)
class Task:
    """One problem, its schema, and the answer the engine already knows."""

    id: str                      # "<family>/<split>/<seed>", stable forever
    family: str
    split: str
    prompt: str                  # what the model sees, in field units
    answer_schema: dict          # JSON Schema of the structured answer
    hidden: dict                 # ground truth + metadata, never shown
    tools: tuple = ()            # engine tools allowed in tool mode
    traps: tuple = ()            # trap ids planted here, if any
    difficulty: int = 1          # 1 easy .. 3 hard

    def public(self) -> dict:
        """Everything the model may see. `hidden` is not in it."""
        return {"id": self.id, "family": self.family, "split": self.split,
                "prompt": self.prompt, "answer_schema": self.answer_schema,
                "tools": list(self.tools), "difficulty": self.difficulty}

    def canonical(self) -> str:
        """A stable serialisation, which is what 'byte-identical' means."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                          default=_plain)

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()[:12]


@dataclass
class Score:
    """What a trainer reads, and what an engineer reads, from one answer."""

    reward: float                        # 0..1
    parts: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)

    def __post_init__(self):
        for name, value in self.parts.items():
            if not 0.0 - 1e-9 <= float(value) <= 1.0 + 1e-9:
                raise ValueError("reward part %r is %r, outside [0, 1]"
                                 % (name, value))
        self.reward = max(0.0, min(1.0, float(self.reward)))


def _plain(obj):
    """Make numpy scalars and arrays serialise the same way every time."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(repr(obj))


# ------------------------------------------------------------ registry ---

_FAMILIES = {}


def register(family) -> None:
    _FAMILIES[family.name] = family


def families() -> list:
    return sorted(_FAMILIES)


def get(name: str):
    if name not in _FAMILIES:
        raise KeyError("no task family %r (have %s)"
                       % (name, ", ".join(families()) or "none"))
    return _FAMILIES[name]


def _one(job):
    """Generate a single task. Module level, so it can cross a process."""
    family, seed, split, difficulty = job
    return get(family).generate(seed, split, difficulty)


def make_tasks(family: str, n: int, split: str = "train",
               start_seed: int = 0, difficulty: int = 1,
               workers: int = 1) -> list:
    """`n` tasks from one family, seeded from the split's own range.

    `workers` above 1 generates across processes. Every task is a pure
    function of its own seed, so the result is identical either way --
    which is what makes parallelism safe here and is worth stating,
    because a generator with shared state would silently produce a
    different corpus on a different machine.

    Worth knowing before raising it: a nodal task costs about 65 ms, and
    essentially all of that is the engine bisecting for the operating
    point rather than any overhead this package adds. Ten thousand of
    them is eleven minutes on one core and about forty seconds on
    sixteen. Dynacard and gas lift are roughly four milliseconds each and
    need no help.
    """
    if split not in SPLIT_BASE:
        raise ValueError("split must be one of %s, got %r"
                         % (", ".join(sorted(SPLIT_BASE)), split))
    get(family)                      # fail now if the family is unknown
    base = SPLIT_BASE[split] + int(start_seed)
    jobs = [(family, base + i, split, difficulty) for i in range(int(n))]

    if int(workers) <= 1 or len(jobs) < 32:
        return [_one(job) for job in jobs]

    from concurrent.futures import ProcessPoolExecutor

    # One BLAS thread per worker. Without this each child starts its own
    # thread pool, and on a box carrying both OpenBLAS and MKL twelve of
    # them contend for memory rather than cores: measured here, twelve
    # workers were no faster than one and OpenBLAS reported failed
    # allocations. The work per task is small matrix algebra, so a single
    # thread inside each process is what it wanted anyway.
    import os
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")

    try:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            # Ordered, so task i is always the same task.
            return list(pool.map(_one, jobs, chunksize=max(1, len(jobs) // (int(workers) * 4))))
    except (OSError, RuntimeError, ImportError):
        # A sandbox that forbids subprocesses should still produce tasks,
        # just more slowly, rather than failing the run.
        return [_one(job) for job in jobs]


# -------------------------------------------------------- answer parsing -

_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


def parse_answer(text: str, schema: dict):
    """The last fenced JSON block, validated against the schema.

    The last rather than the first: a model that reasons aloud and then
    answers has its answer at the end, and taking the first block rewards
    whichever JSON it happened to mention while thinking.

    Returns None when there is no valid answer, which scores zero rather
    than raising -- an unparseable completion is a bad answer, not a
    broken environment.
    """
    if not text:
        return None
    blocks = _FENCE.findall(text)
    if not blocks:
        # Some models answer with a bare object and no fence.
        start, end = text.find("{"), text.rfind("}")
        blocks = [text[start:end + 1]] if 0 <= start < end else []
    for raw in reversed(blocks):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if validate(value, schema) == []:
            return value
    return None


def validate(value, schema: dict) -> list:
    """A small JSON-Schema check: enough for these schemas, no dependency.

    Supports object/number/integer/string/boolean/array, `enum`,
    `required` and nested `properties`. Anything else is accepted, because
    a validator that silently rejects a schema feature nobody used is a
    worse failure than one that is narrow and says so.
    """
    problems = []
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return ["expected an object"]
        for name in schema.get("required", []):
            if name not in value:
                problems.append("missing %r" % name)
        for name, sub in schema.get("properties", {}).items():
            if name in value and value[name] is not None:
                problems += ["%s: %s" % (name, p)
                             for p in validate(value[name], sub)]
        return problems
    if kind == "array":
        if not isinstance(value, list):
            return ["expected an array"]
        item = schema.get("items")
        if isinstance(item, dict):
            for i, element in enumerate(value):
                problems += ["[%d]: %s" % (i, p) for p in validate(element, item)]
        return problems
    if kind == "number":
        # bool is an int in Python, and "true" is not a rate.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ["expected a number"]
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return ["expected an integer"]
    elif kind == "string":
        if not isinstance(value, str):
            return ["expected a string"]
    elif kind == "boolean":
        if not isinstance(value, bool):
            return ["expected a boolean"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append("%r is not one of %s" % (value, schema["enum"]))
    return problems


# --------------------------------------------------------- scoring aids -

def within(predicted, truth, exact: float, zero: float) -> float:
    """1.0 inside `exact` relative error, falling linearly to 0 at `zero`.

    Partial credit on purpose: an answer 3% out is not as good as an exact
    one and is not as bad as a guess, and a step function teaches a model
    nothing about which direction it was wrong in.
    """
    if predicted is None or truth is None:
        return 0.0
    try:
        p, t = float(predicted), float(truth)
    except (TypeError, ValueError):
        return 0.0
    if p != p or t != t:                      # NaN
        return 0.0
    scale = abs(t) if abs(t) > 1e-9 else 1.0
    error = abs(p - t) / scale
    if error <= exact:
        return 1.0
    if error >= zero:
        return 0.0
    return float((zero - error) / (zero - exact))
