"""The scorer for the nodal family.

Held separately from the generator on purpose. `resx/gym/nodal.py`
makes tasks and is published; this decides what an answer is worth and is
not. The split is what lets the benchmark's marking stay fixed: a scorer
everyone holds is a scorer everyone can fit to.

The cost is that an RL run needs the reward locally, thousands of times
per rollout, so a team training against these environments needs this
package rather than the public one. That is the trade the split makes,
and it is better stated here than discovered.
"""
from __future__ import annotations

from resx.gym.core import Score, Task, within
from resx.gym.nodal import _mentions

def score(task: Task, answer, transcript=None) -> Score:
    hidden = task.hidden
    if answer is None:
        return Score(0.0, {"format": 0.0},
                     ["no valid JSON answer in the completion"])

    parts = {"format": 1.0}
    reasons = []

    # --- a planted trap: the right answer is to refuse -------------
    if hidden.get("trap"):
        said = " ".join(str(a) for a in answer.get("assumptions") or [])
        flagged = (answer.get("flows") is False
                   and _mentions(said, hidden["trap"]))
        parts["judgement"] = 1.0 if flagged else 0.0
        reasons.append(
            "trap %r: %s" % (hidden["trap"],
                             "caught" if flagged else
                             "answered as though the input were sound"))
        return Score(parts["judgement"], parts, reasons)

    # --- a well that does not flow ---------------------------------
    if not hidden["flows"]:
        right = answer.get("flows") is False
        parts["accuracy"] = 1.0 if right else 0.0
        reasons.append("the well does not flow naturally; model said %s"
                       % answer.get("flows"))
        return Score(parts["accuracy"], parts, reasons)

    # --- a well that does ------------------------------------------
    if answer.get("flows") is False:
        parts["accuracy"] = 0.0
        reasons.append("the well flows at %.0f stb/d; model said it does "
                       "not" % hidden["rate_stb_d"])
        return Score(0.0, parts, reasons)

    rate = within(answer.get("rate_stb_d"), hidden["rate_stb_d"], 0.02, 0.15)
    pwf = within(answer.get("pwf_psia"), hidden["pwf_psia"], 0.02, 0.15)
    parts["accuracy"] = 0.5 * (rate + pwf)
    reasons.append("rate %.2f, pwf %.2f against %.0f stb/d and %.0f psia"
                   % (rate, pwf, hidden["rate_stb_d"], hidden["pwf_psia"]))

    # Naming the correlation that was actually applied is a small part
    # of the reward, because an answer that does not say which one it
    # used cannot be checked by the engineer reading it.
    applied = hidden["arguments"].get("correlation", "beggs_brill")
    named = str(answer.get("correlation") or "").strip().lower()
    parts["provenance"] = 1.0 if named == applied else 0.0
    if not parts["provenance"]:
        reasons.append("correlation applied was %s; model said %r"
                       % (applied, named or "nothing"))

    # Provenance multiplies accuracy rather than adding to it. Added, it
    # was a free 0.15 for writing "beggs_brill" -- the default, and
    # therefore the right answer on about half of all tasks -- which a
    # model would learn long before it learned to solve anything. An
    # echo of the reservoir pressure scored 0.22 that way; it scores
    # 0.08 now, which is what its accuracy earned.
    return Score(parts["accuracy"] * (0.85 + 0.15 * parts["provenance"]),
                 parts, reasons)
