"""Run the benchmark against any model, from the command line.

Three commands, and the shape of them is the point: **this never calls a
model.** It hands you the questions and the tool schema, and it marks
whatever came back. Which model, running where, through whose API, on
what hardware, is yours to decide and ours not to know.

    python -m resx.sovereign cases   > cases.jsonl
    ... run your model however you like, writing answers.jsonl ...
    python -m resx.sovereign score  answers.jsonl

That middle step is deliberately missing. A harness that ships an
integration for one runtime quietly becomes a benchmark for that
runtime: the people who can run it are the people who already use that
stack, and the numbers stop being comparable the first time somebody
swaps a sampler. Writing a loop that reads JSONL and calls your own
model is ten lines, and those ten lines are the ones that have to be
yours for the score to mean anything about your deployment.

**What the score is, and is not.** The expected calls are in this
repository, so a self-reported score is reproducible and checkable, and
it is not refereed. Anyone willing to read `seeds.py` can score 100%.
That is a property of every open benchmark and it is not a reason to
close this one -- the value here is the specification and the harness,
not a ranking to be defended. Treat a published number as a claim with
its working shown, in the way a validation report is, and if a number
needs to be trusted rather than inspected, ask for the run to be done by
somebody who did not want a particular answer.

    python -m resx.sovereign schema

prints the frozen tool surface the plans are validated against: every
function the agent may call, with argument names, types and units. The
brief calls freezing it the first task of the first week, because a
benchmark whose target moves measures nothing.
"""
import argparse
import json
import sys
import time

from resx.sovereign import bakeoff, seeds


def _registry():
    from resx.mcp.tools import build_registry
    return build_registry()


def cmd_cases(args) -> int:
    """Emit the benchmark cases as JSONL, one object per line.

    The expected calls are included. Hiding them here would buy nothing
    -- they are in `seeds.py` in the same repository -- and omitting
    them would stop anybody debugging their own harness.
    """
    # Ids are always the index into the full case list, whatever subset
    # is being printed. A filter that renumbers produces an answers file
    # that scores against the wrong questions and still looks valid.
    for index, case in enumerate(seeds.SEEDS):
        if args.held_out and not case.held_out:
            continue
        sys.stdout.write(json.dumps({
            "id": index,
            "template": case.template,
            "question": case.question,
            "expected_tools": list(case.expects),
            "held_out": bool(case.held_out),
            "why": case.why,
        }) + "\n")
    return 0


def cmd_schema(args) -> int:
    """Print the tool surface a plan is validated against."""
    registry = _registry()
    if args.compact:
        sys.stdout.write(bakeoff.catalogue(registry, compact=True) + "\n")
    else:
        sys.stdout.write(json.dumps(registry.schemas(), indent=2) + "\n")
    return 0


def cmd_score(args) -> int:
    """Mark a file of model answers and print a scorecard.

    Each line of the answers file is `{"id": 0, "plan": "..."}` where
    `plan` is the model's raw output, exactly as it produced it. Raw,
    not cleaned: half of what this measures is whether a model can emit
    a plan the engine would accept without a human tidying it first, and
    a harness that strips code fences before scoring has measured the
    harness.
    """
    registry = _registry()
    cases = list(enumerate(seeds.SEEDS))
    if args.held_out:
        cases = [(i, c) for i, c in cases if c.held_out]

    answers = {}
    with open(args.answers, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SystemExit("line %d of %s is not JSON: %s"
                                 % (number, args.answers, exc))
            if "id" not in row:
                raise SystemExit("line %d has no `id`; it must name the "
                                 "case it answers" % number)
            answers[int(row["id"])] = str(row.get("plan", ""))

    missing = [i for i, _case in cases if i not in answers]
    if missing and not args.partial:
        raise SystemExit(
            "no answer for case%s %s. A score on a subset is not "
            "comparable with one on the whole benchmark, so this refuses "
            "rather than quietly averaging over what it was given; pass "
            "--partial if you meant it."
            % ("" if len(missing) == 1 else "s",
               ", ".join(str(i) for i in missing[:12])))

    results = []
    for index, case in cases:
        if index not in answers:
            continue
        started = time.perf_counter()
        result = bakeoff.score_plan(answers[index], case, registry)
        # The caller's own timing if they recorded it; ours is the time
        # to mark, which is not what anybody wants to know.
        result.seconds = float(args.seconds or 0.0) or (
            time.perf_counter() - started)
        results.append(result)

    card = bakeoff.Scorecard(model=args.model, results=results)
    if args.json:
        sys.stdout.write(json.dumps(_card_json(card, partial=bool(missing)),
                                    indent=2) + "\n")
    else:
        sys.stdout.write(card.describe() + "\n")
        if missing:
            sys.stdout.write("  scored %d of %d cases (partial)\n"
                             % (len(results), len(cases)))
    return 0


def _card_json(card, partial: bool) -> dict:
    """The submission format, which is also the reading format."""
    from resx.sim.provenance import engine_fingerprint
    return {
        "model": card.model,
        "cases": len(card.results),
        "partial": partial,
        # The fingerprint pins the tool surface the score was earned
        # against. Two scores from different engine builds are not
        # comparable and this is what says so.
        "engine_fingerprint": engine_fingerprint(),
        "rates": {
            name: round(card.rate(name), 4)
            for name in ("parsed", "valid", "found_the_tool", "tools_right",
                         "passed")
        },
        # Reported with its denominator: a decline has no arguments to
        # get wrong, so averaging it in makes a model that declines
        # everything look perfect on this line.
        "arguments_correct": round(card.arguments_rate()[0], 4),
        "arguments_correct_of": card.arguments_rate()[1],
        "passed_held_out": round(card.rate("passed", held_out=True), 4),
        "median_seconds": round(card.median_seconds, 3),
        "per_case": [
            {"template": r.template, "passed": r.passed,
             "parsed": r.parsed, "valid": r.valid,
             "tools_right": r.tools_right, "arguments_ok": r.arguments_ok,
             "expected": list(r.expected), "got": list(r.got),
             "problems": r.problems}
            for r in card.results
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m resx.sovereign",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_cases = sub.add_parser("cases", help="print the benchmark as JSONL")
    p_cases.add_argument("--held-out", action="store_true",
                         dest="held_out",
                         help="only the held-out templates, whose phrasing, "
                              "tools and arguments appear in no training "
                              "case")
    p_cases.set_defaults(func=cmd_cases)

    p_schema = sub.add_parser("schema", help="print the frozen tool surface")
    p_schema.add_argument("--compact", action="store_true",
                          help="the short form a prompt would carry")
    p_schema.set_defaults(func=cmd_schema)

    p_score = sub.add_parser("score", help="mark a file of model answers")
    p_score.add_argument("answers", help="JSONL: {\"id\": 0, \"plan\": \"...\"}")
    p_score.add_argument("--model", default="unnamed",
                         help="what to call this in the scorecard")
    p_score.add_argument("--json", action="store_true",
                         help="emit the submission format")
    p_score.add_argument("--held-out", action="store_true",
                         dest="held_out",
                         help="score only the held-out templates")
    p_score.add_argument("--partial", action="store_true",
                         help="allow a score over a subset of the cases")
    p_score.add_argument("--seconds", type=float, default=0.0,
                         help="your own median generation time, in seconds")
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
