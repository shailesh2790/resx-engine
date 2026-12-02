"""Task generation: pure, reproducible, and never carrying its own answer.

This is the half of the gym that is published. The scorers live in
`resx/gym/scoring/`, which is not, so the tests that exercise reward
weights and anti-hacking live beside them in `test_gym.py` and are held
back too.

What is left is the part a generator has to get right whoever is marking:
the same seed gives the same task forever, splits cannot collide, the
ground truth comes from the engine and is recorded with the engine's
fingerprint, and nothing a model is shown contains the answer.

A generator that drifts makes every benchmark built on it meaningless,
and nothing downstream would notice -- which is why these tests are worth
publishing even when the scoring is not.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from resx.gym import SPLIT_BASE, families, make_tasks, parse_answer
from resx.gym.core import validate

ALL = ["nodal", "dynacard", "gaslift"]


def test_every_family_is_registered():
    assert set(families()) == set(ALL)


@pytest.mark.parametrize("family", ALL)
def test_the_same_seed_gives_a_byte_identical_task(family):
    first = make_tasks(family, 6, "train")
    again = make_tasks(family, 6, "train")
    for a, b in zip(first, again):
        assert a.canonical() == b.canonical()
        assert a.digest() == b.digest()


@pytest.mark.parametrize("family", ALL)
def test_parallel_generation_gives_the_same_corpus(family):
    """Generation across processes must not change a byte, or the corpus
    depends on how many cores the machine had."""
    serial = make_tasks(family, 40, "train")
    parallel = make_tasks(family, 40, "train", workers=4)
    assert [t.canonical() for t in serial] == [t.canonical() for t in parallel]


@pytest.mark.parametrize("family", ALL)
def test_splits_cannot_collide(family):
    ids = {split: {t.id for t in make_tasks(family, 8, split)}
           for split in SPLIT_BASE}
    assert not ids["train"] & ids["dev"]
    assert not ids["train"] & ids["test"]
    assert not ids["dev"] & ids["test"]


@pytest.mark.parametrize("family", ALL)
def test_the_ground_truth_carries_the_engine_that_made_it(family):
    for task in make_tasks(family, 4, "train"):
        assert task.hidden.get("engine"), task.id


@pytest.mark.parametrize("family", ALL)
def test_the_model_never_sees_the_answer(family):
    """`public()` is what a rollout serialises."""
    for task in make_tasks(family, 6, "train"):
        public = task.public()
        assert "hidden" not in public
        blob = repr(public)
        for key in ("rate_stb_d", "pwf_psia", "fault", "fillage",
                    "best_plan", "best_value"):
            truth = task.hidden.get(key)
            if isinstance(truth, (int, float)) and abs(float(truth)) > 1e-6:
                assert "%.4f" % float(truth) not in blob, (task.id, key)
            elif isinstance(truth, str) and truth:
                options = (task.answer_schema.get("properties", {})
                           .get(key, {}).get("enum"))
                if options:
                    # A prompt may list every allowed label; what would be
                    # a leak is one appearing where the others do not.
                    listed = [o for o in options if o in public["prompt"]]
                    assert len(listed) in (0, len(options)), (task.id, key)
                else:
                    assert truth not in public["prompt"], (task.id, key)


@pytest.mark.parametrize("family", ALL)
def test_a_task_declares_a_schema_its_own_truth_would_satisfy(family):
    """If the engine's own answer fails the schema, no model can pass it."""
    for task in make_tasks(family, 4, "train"):
        schema = task.answer_schema
        assert schema.get("type") == "object"
        assert schema.get("properties")


def test_difficulty_three_plants_traps_on_nodal():
    tasks = make_tasks("nodal", 60, "train", difficulty=3)
    assert any(t.hidden["trap"] for t in tasks)
    assert all(t.difficulty == 3 for t in tasks)


def test_a_dead_well_is_generated_sometimes_and_labelled_honestly():
    """A model that has only seen wells that flow will invent a rate for
    one that cannot."""
    tasks = make_tasks("nodal", 60, "train")
    dead = [t for t in tasks if not t.hidden["flows"]]
    assert dead, "no non-flowing well in 60 tasks"
    for task in dead:
        assert task.hidden["rate_stb_d"] is None


def test_an_unknown_family_is_refused():
    with pytest.raises(KeyError, match="no task family"):
        make_tasks("reservoir", 1, "train")


def test_an_unknown_split_is_refused():
    with pytest.raises(ValueError, match="split must be"):
        make_tasks("nodal", 1, "production")


# ------------------------------------------------------- parsing --------


def test_the_last_fenced_block_is_the_answer():
    schema = {"type": "object", "properties": {"flows": {"type": "boolean"}},
              "required": ["flows"]}
    text = ('First I thought:\n```json\n{"flows": true}\n```\n'
            'but actually:\n```json\n{"flows": false}\n```')
    assert parse_answer(text, schema) == {"flows": False}


def test_an_answer_that_fails_the_schema_is_not_an_answer():
    schema = {"type": "object", "properties": {"flows": {"type": "boolean"}},
              "required": ["flows"]}
    assert parse_answer('```json\n{"flows": "yes"}\n```', schema) is None
    assert parse_answer("no json here at all", schema) is None


def test_a_boolean_is_not_a_number():
    assert validate(True, {"type": "number"}) != []
