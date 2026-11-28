"""A small HTTP front for the agent, for the Studio or an intranet page.

    python -m resx.agent.server --model ollama:qwen3:8b --port 8765

    GET  /health   -> {"ok": true, "model": ..., "engine": ...}
    GET  /checks   -> the field-judgement rules
    GET  /tools    -> the engine tools the agent can call
    POST /ask      {"question": "..."} -> the transcript as JSON
    POST /tool     {"name": "...", "arguments": {...}} -> one engine call,
                   with field judgement, no model involved

Standard library only, single-threaded, and bound to 127.0.0.1 unless
told otherwise: it is meant to sit behind the operator's own reverse
proxy and login, not to face a network by itself. It has no
authentication of its own, which is why the default host is loopback.
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

from resx.agent import ResXAgent, catalogue, from_spec, review
from resx.agent.loop import assumptions_for
from resx.sim.provenance import engine_fingerprint

MAX_BODY = 2_000_000


def transcript_json(t) -> dict:
    return {"question": t.question, "answer": t.answer,
            "rendered": t.render(), "model": t.endpoint,
            "ungrounded": t.ungrounded, "revised": t.revised,
            "stopped": t.stopped, "assumptions": t.assumptions,
            "findings": [f.__dict__ for f in t.findings],
            "steps": [{"tool": s.tool, "arguments": s.arguments,
                       "ran": s.ran, "is_error": s.is_error,
                       "bundle": s.digest,
                       "findings": [f.__dict__ for f in s.findings],
                       "assumptions": s.assumptions} for s in t.steps]}


def make_handler(agent: ResXAgent):
    schemas = {s["name"]: s for s in agent.registry.schemas()}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            data = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request body over %d bytes" % MAX_BODY)
            raw = self.rfile.read(n) if n else b"{}"
            value = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(value, dict):
                raise ValueError("body must be a JSON object")
            return value

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True,
                                        "model": getattr(agent.model, "endpoint", "?"),
                                        "engine": engine_fingerprint()})
            if self.path == "/checks":
                return self._send(200, {"checks": catalogue()})
            if self.path == "/tools":
                return self._send(200, {"tools": list(schemas.values())})
            self._send(404, {"error": "no such path"})

        def do_POST(self):
            try:
                body = self._body()
            except (ValueError, json.JSONDecodeError) as exc:
                return self._send(400, {"error": str(exc)})
            if self.path == "/ask":
                q = str(body.get("question", "")).strip()
                if not q:
                    return self._send(400, {"error": "question is required"})
                return self._send(200, transcript_json(agent.run(q)))
            if self.path == "/tool":
                name, args = body.get("name"), body.get("arguments") or {}
                if name not in schemas or not isinstance(args, dict):
                    return self._send(400, {"error": "unknown tool or bad arguments",
                                            "tools": sorted(schemas)})
                pre = review(name, args)
                if any(f.severity == "stop" for f in pre):
                    return self._send(422, {"ran": False,
                                            "findings": [f.__dict__ for f in pre]})
                result = agent.registry.call(name, args)
                post = review(name, args,
                              result.get("_meta", {}).get("provenance", {})
                              .get("outputs", {}), stage="output")
                return self._send(200, {
                    "ran": True, "result": result,
                    "assumptions": assumptions_for(
                        name, schemas[name]["inputSchema"], args),
                    "findings": [f.__dict__ for f in pre + post]})
            self._send(404, {"error": "no such path"})

        def log_message(self, fmt, *args):
            sys.stderr.write("resx-agent %s\n" % (fmt % args))

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m resx.agent.server")
    p.add_argument("--model", default="")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ledger", default="")
    a = p.parse_args(argv)
    from resx.mcp.tools import build_registry
    registry = build_registry()
    if a.ledger:
        from resx.sim.ledger import Ledger
        registry.ledger = Ledger(a.ledger)
    agent = ResXAgent(from_spec(a.model), registry)
    srv = HTTPServer((a.host, a.port), make_handler(agent))
    print("resx agent on http://%s:%d (model %s)"
          % (a.host, a.port, agent.model.endpoint), file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
