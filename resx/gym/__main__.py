"""Generate, inspect and score ResX Gym tasks from the shell.

    python -m resx.gym families
    python -m resx.gym demo nodal --difficulty 3
    python -m resx.gym generate nodal --n 1000 --split train --out tasks.jsonl
    python -m resx.gym score tasks.jsonl completions.jsonl
    python -m resx.gym bench --n 200

`generate` writes one task per line as JSON, with `hidden` kept in a
second file unless `--with-truth` is given: a corpus handed to a trainer
should not carry its own answers, and the easiest way to leak a benchmark
is to ship the ground truth beside it by default.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from resx.gym import families, make_tasks, parse_answer, score
from resx.gym.core import get


def _generate(a) -> int:
    start = time.perf_counter()
    tasks = make_tasks(a.family, a.n, a.split, a.start_seed, a.difficulty,
                       workers=a.workers)
    elapsed = time.perf_counter() - start

    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    truth = open(a.truth, "w", encoding="utf-8") if a.truth else None
    try:
        for task in tasks:
            row = task.public()
            if a.with_truth:
                row["hidden"] = task.hidden
            out.write(json.dumps(row, sort_keys=True) + "\n")
            if truth is not None:
                truth.write(json.dumps({"id": task.id, "hidden": task.hidden},
                                       sort_keys=True) + "\n")
    finally:
        if a.out:
            out.close()
        if truth is not None:
            truth.close()

    print("%d %s tasks in %.1fs (%.1f ms each)%s"
          % (len(tasks), a.family, elapsed, 1000 * elapsed / max(1, len(tasks)),
             "" if a.with_truth else "; ground truth withheld"),
          file=sys.stderr)
    return 0


def _demo(a) -> int:
    task = make_tasks(a.family, 1, a.split, a.start_seed, a.difficulty)[0]
    print("# %s   digest %s   difficulty %d" % (task.id, task.digest(),
                                                task.difficulty))
    if task.traps:
        print("# traps planted: %s" % ", ".join(task.traps))
    print()
    print(task.prompt)
    print()
    print("# answer schema")
    print(json.dumps(task.answer_schema, indent=2))
    print()
    print("# ground truth (not shown to the model)")
    print(json.dumps(task.hidden, indent=2, default=str)[:1400])
    return 0


def _score(a) -> int:
    tasks = {}
    for line in open(a.tasks, encoding="utf-8"):
        row = json.loads(line)
        if "hidden" not in row:
            print("task file has no ground truth; generate it with "
                  "--with-truth or pass --truth", file=sys.stderr)
            return 2
        tasks[row["id"]] = row

    total, n = 0.0, 0
    for line in open(a.completions, encoding="utf-8"):
        row = json.loads(line)
        task_row = tasks.get(row.get("id"))
        if task_row is None:
            continue
        task = get(task_row["family"]).generate(
            int(task_row["id"].rsplit("/", 1)[1]), task_row["split"],
            task_row.get("difficulty", 1))
        answer = parse_answer(row.get("completion", ""), task.answer_schema)
        result = score(task, answer)
        total += result.reward
        n += 1
        if a.verbose:
            print("%-28s %.3f  %s" % (task.id, result.reward,
                                      "; ".join(result.reasons)[:110]))
    print("mean reward %.4f over %d completions" % (total / n if n else 0.0, n))
    return 0


def _bench(a) -> int:
    """How fast tasks are made, which is a property of the physics."""
    print("%-10s %8s %10s %12s" % ("family", "n", "per task", "10,000 would be"))
    for name in families():
        start = time.perf_counter()
        make_tasks(name, a.n, "train", workers=a.workers)
        elapsed = time.perf_counter() - start
        print("%-10s %8d %8.1f ms %10.0f s" % (name, a.n,
                                               1000 * elapsed / a.n,
                                               elapsed / a.n * 10000))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m resx.gym",
                                description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("families", help="list the task families")

    for name, fn in (("generate", _generate), ("demo", _demo)):
        q = sub.add_parser(name)
        q.add_argument("family", choices=families())
        q.add_argument("--split", default="train",
                       choices=["train", "dev", "test"])
        q.add_argument("--difficulty", type=int, default=1, choices=[1, 2, 3])
        q.add_argument("--start-seed", type=int, default=0)
        if name == "generate":
            q.add_argument("--n", type=int, default=100)
            q.add_argument("--out", default="")
            q.add_argument("--truth", default="",
                           help="write ground truth to this file instead")
            q.add_argument("--with-truth", action="store_true",
                           help="inline the answers; keeps nothing hidden")
            q.add_argument("--workers", type=int, default=1)
        q.set_defaults(fn=fn)

    q = sub.add_parser("score")
    q.add_argument("tasks")
    q.add_argument("completions")
    q.add_argument("--verbose", action="store_true")
    q.set_defaults(fn=_score)

    q = sub.add_parser("bench")
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--workers", type=int, default=1)
    q.set_defaults(fn=_bench)

    a = p.parse_args(argv)
    if a.cmd in (None, "families"):
        print("\n".join(families()))
        return 0
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
