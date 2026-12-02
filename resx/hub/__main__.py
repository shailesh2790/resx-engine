"""The hub from the shell.

    python -m resx.hub template model > card.json
    python -m resx.hub check card.json
    python -m resx.hub scan ./upload
    python -m resx.hub verify card.json --model mypkg.mymodel:Model
    python -m resx.hub push card.json --files ./upload
    python -m resx.hub list --badge benchmark
    python -m resx.hub show resx/nodal-baseline

The gate for phase zero is that a stranger can load a model and
reproduce its badge score from the README alone. `verify` is that
command: point it at a card and a model and it prints the same report
the hub would.

**`--model` imports and runs code.** That is fine on your own machine
and is not how a served hub may ever do it; see the warning in
verify.py. Nothing here sandboxes anything.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys

from resx.hub import (Card, Refused, check, items, load, push, scan_upload,
                      template, verify)


def _load_model(spec: str):
    """`package.module:Attribute` -- imported and called with no arguments."""
    module_name, _, attribute = spec.partition(":")
    if not attribute:
        raise SystemExit("--model must be 'package.module:Attribute'")
    module = importlib.import_module(module_name)
    target = getattr(module, attribute)
    model = target() if isinstance(target, type) else target
    if not hasattr(model, "predict"):
        raise SystemExit("%s has no predict(prompt, task) method" % spec)
    return model


def _read_card(path: str) -> Card:
    return Card.from_json(pathlib.Path(path).read_text(encoding="utf-8"))


def _files_in(directory: str) -> dict:
    base = pathlib.Path(directory)
    if not base.is_dir():
        raise SystemExit("no directory at %s" % directory)
    out = {}
    for path in sorted(base.rglob("*")):
        if path.is_file():
            out[path.relative_to(base).as_posix()] = path.read_bytes()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m resx.hub",
                                     description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("template", help="print a card to fill in")
    p.add_argument("item_type")
    p.add_argument("--name", default="you/your-item")

    p = sub.add_parser("check", help="is this card complete")
    p.add_argument("card")

    p = sub.add_parser("scan", help="what a reviewer should look at")
    p.add_argument("directory")

    p = sub.add_parser("verify", help="run the model and report its badge")
    p.add_argument("card")
    p.add_argument("--model", default="")
    p.add_argument("--tasks", type=int, default=24)
    p.add_argument("--benchmark-tasks", type=int, default=40)

    p = sub.add_parser("push", help="publish to the local hub")
    p.add_argument("card")
    p.add_argument("--files", default="")
    p.add_argument("--model", default="")
    p.add_argument("--force-review", action="store_true")

    p = sub.add_parser("list", help="what is published locally")
    p.add_argument("--type", default="")
    p.add_argument("--badge", default="")

    p = sub.add_parser("show", help="one artifact")
    p.add_argument("name")
    p.add_argument("--version", default="")

    args = parser.parse_args(argv)

    if args.cmd == "template":
        print(template(args.item_type, args.name).to_json())
        return 0

    if args.cmd == "check":
        problems = check(_read_card(args.card))
        if not problems:
            print("the card is complete")
            return 0
        print("\n".join("- " + p for p in problems))
        return 1

    if args.cmd == "scan":
        result = scan_upload(_files_in(args.directory).items())
        print(result.describe())
        return 0 if result.clean else 1

    if args.cmd == "verify":
        model = _load_model(args.model) if args.model else None
        report = verify(_read_card(args.card), model=model, tasks=args.tasks,
                        benchmark_tasks=args.benchmark_tasks)
        print(report.describe())
        return 0 if report.badge != "none" else 1

    if args.cmd == "push":
        try:
            report = push(_read_card(args.card),
                          files=_files_in(args.files) if args.files else None,
                          model=_load_model(args.model) if args.model else None,
                          force_review=args.force_review)
        except Refused as exc:
            print(exc, file=sys.stderr)
            return 2
        print(report.describe())
        return 0

    if args.cmd == "list":
        rows = items(item_type=args.type, badge=args.badge)
        if not rows:
            print("nothing published yet")
            return 0
        for row in rows:
            print("%-28s %-11s %-10s %-14s %s"
                  % (row["name"], row["type"], row["badge"], row["licence"],
                     row["summary"][:46]))
        return 0

    if args.cmd == "show":
        entry = load(args.name, args.version)
        print(entry["card"].to_json())
        if "verification" in entry:
            print(json.dumps(entry["verification"], indent=2, default=str))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
