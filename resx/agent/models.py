"""The language model behind the agent, kept behind one small interface.

ResX does not ship a model and does not call one by default. The operator
brings their own: an open-weight model served inside their network
(Ollama, vLLM, llama.cpp's server, LM Studio) or, where their policy
allows it, a hosted API. Everything that matters for correctness -- the
physics, the provenance, the judgement checks, the number guard -- lives
outside the model, so swapping one model for another changes how well
the agent plans, not whether its numbers can be trusted.

Every server named above speaks the OpenAI chat-completions dialect, so
one client covers them. It is written on the standard library alone,
because each dependency added here is something an operator's security
review has to clear, and an HTTP POST does not justify one.

What this cannot do: stream, run a model in-process, or check that the
endpoint really is inside the operator's network. The last one is a
deployment decision; `ResXAgent` records the endpoint it used in every
transcript so it can be audited.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Call:
    """One tool call the model asked for."""
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    """What the model said this turn: words, tool calls, or both."""
    content: str = ""
    calls: list = field(default_factory=list)


class ModelError(RuntimeError):
    """The model endpoint could not be reached or answered nonsense."""


def _parse_arguments(raw):
    # Most servers send a JSON string; some local ones send the object.
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelError("the model sent tool arguments that are not JSON: "
                         "%r (%s)" % (raw[:200], exc))
    if not isinstance(value, dict):
        raise ModelError("the model sent tool arguments that are not an "
                         "object: %r" % (value,))
    return value


class OpenAICompatible:
    """A chat-completions endpoint: Ollama, vLLM, llama.cpp, LM Studio, ...

    `base_url` is the part before `/chat/completions`, for example
    ``http://localhost:11434/v1`` for Ollama.
    """

    def __init__(self, model: str, base_url: str, api_key: str = "",
                 timeout: float = 300.0, temperature: float = 0.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature

    @property
    def endpoint(self) -> str:
        return "%s@%s" % (self.model, self.base_url)

    def chat(self, messages: list, tools: list) -> Reply:
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     **({"Authorization": "Bearer " + self.api_key}
                        if self.api_key else {})},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ModelError("the model endpoint %s answered HTTP %d: %s"
                             % (self.base_url, exc.code, detail))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ModelError("could not reach the model endpoint %s: %s. Is "
                             "the model server running?"
                             % (self.base_url, exc))
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ModelError("the model endpoint returned no message: %r"
                             % (payload,))
        calls = []
        for n, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function", {})
            calls.append(Call(id=str(tc.get("id") or "call_%d" % n),
                              name=str(fn.get("name", "")),
                              arguments=_parse_arguments(fn.get("arguments"))))
        return Reply(content=message.get("content") or "", calls=calls)


class Scripted:
    """A stand-in model that replays a fixed script. For tests and demos.

    Each entry is a `Reply`, or a callable taking the conversation so far
    and returning one, so a test can react to what the tools returned.
    """

    def __init__(self, replies, endpoint: str = "scripted"):
        self._replies = list(replies)
        self.endpoint = endpoint
        self.seen = []

    def chat(self, messages: list, tools: list) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if not self._replies:
            raise ModelError("the scripted model has run out of replies")
        nxt = self._replies.pop(0)
        return nxt(messages) if callable(nxt) else nxt


def from_spec(spec: str = "") -> OpenAICompatible:
    """Build a client from a short spec, so the CLI needs one flag.

    ``ollama:qwen3:8b``                 local Ollama on port 11434
    ``qwen3-8b@http://gpu-box:8000/v1`` any OpenAI-compatible server
    ``openai:gpt-4.1``                  a hosted API, key from OPENAI_API_KEY

    With no spec, ``RESX_MODEL`` is read. There is deliberately no default
    model: which model sees an operator's data is their decision.
    """
    spec = spec or os.environ.get("RESX_MODEL", "")
    if not spec:
        raise ModelError(
            "no model given. Pass --model, or set RESX_MODEL, for example "
            "'ollama:qwen3:8b' for a model served locally by Ollama.")
    key = os.environ.get("RESX_MODEL_KEY", "")
    if spec.startswith("ollama:"):
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        return OpenAICompatible(spec[len("ollama:"):], host.rstrip("/") + "/v1",
                                api_key=key)
    if spec.startswith("openai:"):
        return OpenAICompatible(spec[len("openai:"):],
                                "https://api.openai.com/v1",
                                api_key=key or os.environ.get("OPENAI_API_KEY", ""))
    if "@" in spec:
        model, base = spec.rsplit("@", 1)
        return OpenAICompatible(model, base, api_key=key)
    raise ModelError("cannot read model spec %r. Use ollama:<model>, "
                     "<model>@<base_url> or openai:<model>." % spec)
