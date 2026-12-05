# Results

Scores on the ResX tool-calling benchmark. See `README.md` for how to
run it and — more importantly — for what a number here is and is not
worth. In short: the expected calls are in this repository, so these are
**self-reported and reproducible, not refereed.** Read them the way you
read a validation report, not a league table.

Report `passed` as the headline. Report `held-out` next to it: if you
tuned on anything in this benchmark, the held-out templates are the only
part of your score that still means something.

Two scores earned against different **engine fingerprints** are not
comparable. The tool surface is what the plans are validated against,
and it moves when the engine does.

| Model | Setup | passed | held-out | found the tool | args | median s | engine | Submitted |
|---|---|---|---|---|---|---|---|---|
| null baseline — declines everything | n/a | **17%** | 0% | 17% | n/a (0 cases) | 0.00 | `874a8218d313` | ResX, Dec 2026 |

## The floor

The null baseline is not a joke entry. It declines every question and
scores 17%, because 2 of the 12 cases are decline cases where the empty
plan is correct. **Any score below about 17% is worse than saying
nothing**, and a score of 30% is not "30% of the way there" — it is
roughly 13 points of actual tool selection.

It is also the reason the `args` column can read "n/a": a model that
declines everything has no arguments to get wrong. Averaging that in
made this same row report "arguments correct 100%". The column now
carries its denominator.

## No real model has been run yet

This table has one synthetic row. Nobody has yet published an untuned
Qwen3-4B, Phi-4-mini or anything else against it, including us — that
needs a GPU and a decision about which base models to commit to, and
neither is a reason to delay opening the harness.

**If you run any model against this, send the result.** An untuned
baseline from a 4B open model is the single most useful number this
table could have, and it costs whoever has the hardware about an hour.

## Submitting

Open a pull request adding one row, with the JSON from:

```bash
python -m resx.sovereign score answers.jsonl --json --model "your model"
```

attached in the PR body or added under `results/`. Say in the PR:

- the base model and exact revision, and whether it was tuned — if so,
  on what;
- quantisation, context length, sampler settings and temperature;
- the hardware, if you are reporting the time column;
- the prompt you used. A score is not reproducible without it, and
  prompt differences move these numbers more than people expect.

A row whose prompt is not published is still welcome; it will be marked
as such, because somebody else cannot reproduce it.
