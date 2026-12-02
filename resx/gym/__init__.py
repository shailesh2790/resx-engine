"""ResX Gym: physics-verified training tasks for oil and gas.

The engine scores every answer exactly, which is what makes this
different from an environment judged by another model. The reward is
computed from the same solver an engineer would check the answer with,
and the tasks are generated rather than written, so there are as many as
a training run needs.

    from resx.gym import make_tasks, score
    tasks = make_tasks("nodal", 100, split="train")
    result = score(tasks[0], {"flows": True, "rate_stb_d": 812.0, ...})

From the shell:

    python -m resx.gym families
    python -m resx.gym generate nodal --n 1000 --split train --out tasks.jsonl
    python -m resx.gym demo gaslift

Three families today: `nodal`, `dynacard`, `gaslift`. Each one has a
seeded generator whose ground truth came from the engine, and a scorer
that never calls a language model.
"""
from resx.gym.core import (SPLIT_BASE, Score, Task, families, get,
                           make_tasks, parse_answer, register, validate,
                           within)

# Importing the families is what registers them.
from resx.gym import dynacard as _dynacard   # noqa: F401
from resx.gym import gaslift as _gaslift     # noqa: F401
from resx.gym import nodal as _nodal         # noqa: F401


def score(task: Task, answer, transcript=None) -> Score:
    """Score one answer against the task's own family."""
    return get(task.family).score(task, answer, transcript or [])


def score_completion(task: Task, completion: str) -> Score:
    """Parse a model's raw completion, then score it."""
    return score(task, parse_answer(completion, task.answer_schema))


__all__ = ["Task", "Score", "make_tasks", "families", "get", "register",
           "parse_answer", "validate", "within", "score", "score_completion",
           "SPLIT_BASE"]
