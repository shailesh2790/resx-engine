"""The ResX agent: a model plans, the engine computes, judgement and the guard check.

One loop, four rules, each enforced in code rather than asked for in a
prompt:

1. **The model never computes.** It may only call engine tools; every
   number it reports must survive the number guard (`guard.py`), which
   sends the answer back once for revision and then marks whatever is
   still unaccounted for.
2. **Every assumption is written down.** When a tool runs on a default
   the caller did not give -- a correlation, a temperature, a gas gravity
   -- the transcript says so. The SINTEF JutulGPT study (Lie et al. 2026)
   found exactly these silent simulator defaults to be what agents miss;
   here they are listed from the tool schemas and from the handlers'
   documented defaults, not from the model's memory.
3. **Field judgement runs on every call** (`judgement.py`). A ``stop``
   finding keeps the tool from running on an impossible input; ``warn``
   and ``note`` travel with the answer to the model and the user.
4. **Every call is evidence.** Tool answers carry the registry's
   provenance block, and with a `Ledger` they are appended to the audit
   file as well.

What it cannot do: decide anything in the field. It answers, ranks and
explains; acting on that is an engineer's signature, which is why the
transcript is written to be read by one.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from resx.agent import guard, judgement
from resx.agent.models import ModelError

SYSTEM = """You are the ResX production-engineering agent, working for an
oil and gas engineer.

Rules you must follow:
- Never calculate physics or arithmetic yourself. Every number you report
  must come from a tool result or from the user's own message. If you need
  a number no tool gave you, call a tool or say it is not available.
- Use field units exactly as the tool schemas state (psia, ft, stb/d, scf/stb,
  water cut as a fraction).
- If an input is missing, ask for it or state the assumption plainly.
- Pass on the tool's caveats, validation status and any field-judgement
  findings in your answer. Do not soften them.
- Keep the answer short: the result, why, what to check, and the next step.
"""

# Defaults the tool handlers apply that are not visible in the schemas.
# Kept here, beside the agent, so the transcript can name them; a test
# checks each against the handler source so this list cannot drift.
HANDLER_DEFAULTS = {
    "well_nodal_analysis": {"correlation": "beggs_brill",
                            "temperature_f": 100.0,
                            "gas_oil_ratio_scf_stb": 0.0,
                            "co2_fraction": 0.0, "h2s_fraction": 0.0,
                            "n2_fraction": 0.0},
    "well_pressure_traverse": {"correlation": "beggs_brill",
                               "temperature_f": 100.0,
                               "co2_fraction": 0.0, "h2s_fraction": 0.0,
                               "n2_fraction": 0.0},
    "gas_lift_allocate": {"gas_price": 0.0},
}


def assumptions_for(tool_name: str, schema: dict, args: dict) -> list:
    """Defaults this call relied on, as sentences."""
    applied = {}
    for prop, spec in (schema or {}).get("properties", {}).items():
        if "default" in spec and args.get(prop) is None:
            applied[prop] = spec["default"]
    for prop, val in HANDLER_DEFAULTS.get(tool_name, {}).items():
        if args.get(prop) is None:
            applied.setdefault(prop, val)
    return ["%s not given; the engine assumed %s" % (k, v)
            for k, v in sorted(applied.items())]


@dataclass
class Step:
    tool: str
    arguments: dict
    ran: bool
    is_error: bool
    digest: str = ""
    findings: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)


@dataclass
class Transcript:
    question: str
    answer: str = ""
    endpoint: str = ""
    steps: list = field(default_factory=list)
    ungrounded: list = field(default_factory=list)
    revised: bool = False
    stopped: str = ""

    @property
    def findings(self):
        return [f for s in self.steps for f in s.findings]

    @property
    def assumptions(self):
        seen, out = set(), []
        for s in self.steps:
            for a in s.assumptions:
                if a not in seen:
                    seen.add(a)
                    out.append(a)
        return out

    def render(self) -> str:
        parts = [self.answer.strip() or "(no answer)"]
        if self.assumptions:
            parts.append("Assumptions the engine applied:\n" + "\n".join(
                "- " + a for a in self.assumptions))
        if self.findings:
            parts.append("Field judgement:\n" + "\n".join(
                "- " + f.line() for f in self.findings))
        if self.ungrounded:
            parts.append("Unverified numbers (no tool produced these; do not "
                         "act on them): " + ", ".join(self.ungrounded))
        trail = ["%s%s%s" % (s.tool, " -> bundle " + s.digest if s.digest else "",
                             "" if s.ran else " (not run: field judgement stop)")
                 for s in self.steps]
        if trail:
            parts.append("Evidence: " + "; ".join(trail))
        parts.append("Model: %s" % self.endpoint)
        if self.stopped:
            parts.append("Stopped early: %s" % self.stopped)
        return "\n\n".join(parts)


class ResXAgent:
    """Wire a model to the engine registry.

    `registry` is `resx.mcp.tools.build_registry()` (optionally with a
    ledger). `model` is anything with ``chat(messages, tools) -> Reply``
    and an ``endpoint`` attribute.
    """

    def __init__(self, model, registry=None, max_steps: int = 10,
                 revisions: int = 1):
        if registry is None:
            from resx.mcp.tools import build_registry
            registry = build_registry()
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.revisions = revisions
        self._schemas = {s["name"]: s for s in registry.schemas()}

    def tools(self) -> list:
        return [{"type": "function",
                 "function": {"name": s["name"],
                              "description": s["description"],
                              "parameters": s["inputSchema"]}}
                for s in self._schemas.values()]

    def _run_tool(self, name, args, evidence, t: Transcript) -> str:
        schema = self._schemas.get(name, {}).get("inputSchema", {})
        pre = judgement.review(name, args, stage="input")
        stops = [f for f in pre if f.severity == "stop"]
        step = Step(tool=name, arguments=args, ran=not stops, is_error=False,
                    findings=list(pre))
        t.steps.append(step)
        if stops:
            step.is_error = True
            return ("NOT RUN. Field judgement stopped this call:\n"
                    + "\n".join("- " + f.line() for f in stops)
                    + "\nFix the input or ask the user, then call again.")
        step.assumptions = assumptions_for(name, schema, args)
        result = self.registry.call(name, args)
        text = result["content"][0]["text"]
        step.is_error = bool(result.get("isError"))
        meta = result.get("_meta", {})
        prov = meta.get("provenance", {})
        # The registry prints the bundle digest beside the answer; that is
        # the id an auditor looks up, so the transcript quotes the same one.
        m = re.search(r"bundle ([0-9a-f]{6,})", text)
        step.digest = m.group(1) if m else ""
        if prov:
            evidence.append(prov)
        else:
            evidence.append(guard.as_evidence(text))
        post = judgement.review(name, args, prov.get("outputs", {}),
                                stage="output")
        step.findings.extend(post)
        extra = []
        if step.assumptions:
            extra.append("Assumptions applied: " + "; ".join(step.assumptions))
        if step.findings:
            extra.append("Field judgement:\n" + "\n".join(
                "- " + f.line() for f in step.findings))
        return text + ("\n\n" + "\n\n".join(extra) if extra else "")

    def run(self, question: str) -> Transcript:
        t = Transcript(question=question,
                       endpoint=getattr(self.model, "endpoint", "?"))
        evidence = [question]
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question}]
        revisions_left = self.revisions
        for _ in range(self.max_steps):
            try:
                reply = self.model.chat(messages, self.tools())
            except ModelError as exc:
                t.stopped = str(exc)
                return t
            if reply.calls:
                messages.append({
                    "role": "assistant", "content": reply.content or "",
                    "tool_calls": [{"id": c.id, "type": "function",
                                    "function": {"name": c.name,
                                                 "arguments": json.dumps(c.arguments)}}
                                   for c in reply.calls]})
                for c in reply.calls:
                    if c.name not in self._schemas:
                        out = "no such tool: %s" % c.name
                    else:
                        out = self._run_tool(c.name, c.arguments, evidence, t)
                    messages.append({"role": "tool", "tool_call_id": c.id,
                                     "content": out})
                continue
            bad = guard.ungrounded(reply.content, evidence)
            if bad and revisions_left > 0:
                revisions_left -= 1
                t.revised = True
                messages.append({"role": "assistant", "content": reply.content})
                messages.append({"role": "user", "content": (
                    "Your answer contains numbers that no tool produced: %s. "
                    "Remove them, or call a tool that computes them, and "
                    "answer again." % ", ".join(bad))})
                continue
            t.answer = reply.content
            t.ungrounded = bad
            return t
        t.stopped = "reached %d steps without a final answer" % self.max_steps
        return t
