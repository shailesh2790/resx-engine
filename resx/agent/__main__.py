"""Ask the ResX agent a question from the shell.

    python -m resx.agent --model ollama:qwen3:8b "your question"
    python -m resx.agent --model qwen3-8b@http://gpu-box:8000/v1 "..."
    python -m resx.agent --checks          # list the field-judgement rules
    python -m resx.agent --ledger audit.jsonl --model ... "..."

The model is whatever you point it at. Nothing leaves the machine unless
the endpoint you give is outside it.
"""
from __future__ import annotations

import argparse
import sys

from resx.agent import ResXAgent, catalogue, from_spec
from resx.agent.models import ModelError


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m resx.agent",
                                description=__doc__.split("\n")[1])
    p.add_argument("question", nargs="?", help="what to ask")
    p.add_argument("--model", default="",
                   help="ollama:<model>, <model>@<base_url> or openai:<model>;"
                        " defaults to $RESX_MODEL")
    p.add_argument("--ledger", default="",
                   help="append every tool answer to this audit file")
    p.add_argument("--checks", action="store_true",
                   help="list the field-judgement rules and exit")
    p.add_argument("--max-steps", type=int, default=10)
    a = p.parse_args(argv)

    if a.checks:
        print("\n".join(catalogue()))
        return 0
    if not a.question:
        p.error("a question is required (or --checks)")

    from resx.mcp.tools import build_registry
    registry = build_registry()
    if a.ledger:
        from resx.sim.ledger import Ledger
        registry.ledger = Ledger(a.ledger)
    try:
        model = from_spec(a.model)
    except ModelError as exc:
        print(exc, file=sys.stderr)
        return 2
    t = ResXAgent(model, registry, max_steps=a.max_steps).run(a.question)
    print(t.render())
    return 1 if t.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
