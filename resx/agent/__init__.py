"""A sovereign engineering agent over the ResX engine.

Bring any model -- an open-weight one served inside your network by
Ollama, vLLM or llama.cpp, or a hosted API where policy allows -- and the
agent plans with it while the engine does every calculation:

    from resx.agent import ResXAgent, from_spec
    agent = ResXAgent(from_spec("ollama:qwen3:8b"))
    print(agent.run("Well A: Pr 3000 psia, AOF 1500 stb/d, 8000 ft, "
                    "2.441 in tubing, WHP 200 psia, GOR 500, WC 0.5. "
                    "Operating point?").render())

or from the shell: ``python -m resx.agent --model ollama:qwen3:8b "..."``.

See `loop.py` for the four rules the agent enforces in code.
"""
from resx.agent.judgement import Finding, catalogue, review
from resx.agent.loop import ResXAgent, Transcript, assumptions_for
from resx.agent.models import (Call, ModelError, OpenAICompatible, Reply,
                               Scripted, from_spec)

__all__ = ["ResXAgent", "Transcript", "assumptions_for", "Finding",
           "review", "catalogue", "Call", "Reply", "Scripted",
           "OpenAICompatible", "ModelError", "from_spec"]
