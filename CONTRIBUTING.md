# Contributing

This project is for people who have run wells, read the papers, or both.
Domain knowledge is worth more here than Python fluency, and a well-argued
issue that says "Hagedorn-Brown will mislead you for condensate above
this GLR, here is the paper" is a real contribution even with no code
attached.

## The most valuable contribution is data

Look at the *not validated* rows in the [README](README.md) table. Each is
a capability this engine has and cannot prove. Closing one is worth more
than any feature:

* **Gas-network hydraulics.** Needs a topology paired with measured node
  pressures. GasLib carries nominations rather than measurements, so it
  cannot do this. An operator's SCADA extract could.
* **The nodal intersection.** Needs a well where inflow and outflow were
  measured together — simultaneous downhole pressure, wellhead pressure
  and rate. Equinor's Volve dataset has exactly this shape.
* **Rod pump diagnosis.** No open labelled dynamometer set exists
  anywhere in the world. A few hundred cards with an engineer's
  classification would be the first.
* **Gas lift.** No open lift-test data: injection rate against production
  rate on a real well.
* **Pressure transients.** Pressure against time at any usable sampling
  rate. Most archives reduce a gauge record to three numbers before
  anyone sees it, which is why this is not built yet.

If you can release such data, or point at a public source that was
missed, open an issue. Anonymised is fine; so is "I can share this under
these conditions".

## Good first issues, in physics

Marked `physics` in the tracker. A sample of the kind of thing that
belongs there:

* **NORSOK M-506 alongside de Waard & Milliams.** The two disagree, and
  reporting both with the disagreement visible is more honest than
  picking one. `resx/sim/integrity.py`
* **The Jones IPR**, which adds a turbulence term Vogel and Fetkovich
  lack. `resx/sim/wells.py` already has Vogel, Fetkovich,
  productivity-index, composite and gas back-pressure forms, so this
  slots in beside them.
* **The Gray correlation**, which is absent. It is the usual choice for
  gas condensate, where the two correlations here were developed on
  something else -- Hagedorn-Brown on vertical oil wells and Beggs-Brill
  on an inclined air-water loop.
* **Flow-regime transition criteria** other than Beggs–Brill's, for
  example Taitel–Dukler.
* **Temperature prediction.** The thermal model is given measured
  temperature rather than asked to predict it, which is a real gap:
  see `resx/sim/thermal.py`.

## The benchmark wants real questions

`resx/sovereign/` is an open benchmark for a different skill: can a
language model turn an engineer's question into calls this engine would
actually run? No model is involved in the benchmark itself — it is a
plan contract, a guard, a set of cases and a scorer.

```bash
python -m resx.sovereign schema --compact   # the frozen tool surface
python -m resx.sovereign cases > cases.jsonl
python -m resx.sovereign score answers.jsonl --model "your model"
```

Two things are wanted, in this order.

**A question a real engineer actually asked.** All twelve cases are
marked `drafted` — written from the tool surface to get a baseline, not
taken from a control room. Somebody who has worked a field can write a
better case in five minutes than we can in a day. Realistic numbers,
invented ones; no operator's data, per house rule 5.

**A score for any real model.** Nobody has run an untuned open 4B model
against this yet, including us, because it needs a GPU we have not
pointed at it. That number costs whoever has the hardware about an hour
and is the most useful row the table could have. See
`resx/sovereign/LEADERBOARD.md` for what to report and
`resx/sovereign/README.md` for what a score is and is not worth — the
expected calls are in the repository, so these are reproducible and
self-reported, not refereed.

## House rules

These are unusual, and they are the point of the project.

**1. State what a method cannot do, next to what it can.** Every module
docstring here names the assumptions that break it. A contribution that
adds a correlation without naming its validity range will be sent back,
not because of style but because an unlabelled correlation is how people
get hurt.

**2. Measure, do not assert.** If you claim a method is more accurate or
faster, include the comparison that shows it. Against a real alternative,
not against nothing. The three declined ML layers in the README are there
because they were measured and lost; that is a normal outcome.

**3. Cite the source.** Author, year, and what the correlation was fitted
on. "Beggs & Brill 1973, fitted on a 1 in and 1.5 in inclined air-water
loop" tells a reader more than any amount of code commentary.

**4. Tests sweep, they do not sample.** A correlation that is right at one
pressure and wrong at another passes a single-point test. Several tests
here deliberately sweep a range for this reason.

**5. No operator data, ever.** Not in code, not in fixtures, not in test
names, not in comments. `tests/test_nothing_private_ships.py` enforces
this against the whole tracked tree and will fail the build. If you need a
realistic fixture, generate one — `resx/reservoir/synthetic.py` and
`resx/rodpump/synthetic.py` exist for this.

## Mechanics

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

Contributions are accepted under Apache 2.0 via the
[Developer Certificate of Origin](https://developercertificate.org/).
Sign off your commits:

```bash
git commit -s -m "Add Taitel-Dukler transition criteria"
```

There is no CLA to sign. You keep your copyright; the DCO is you
confirming you have the right to submit the work.

## Scope

This repository is the physics kernel. The commercial product built on it
(a workspace UI, trained surrogates, a data factory, operator validation)
is a separate closed codebase, and the boundary is stated in the README so
nobody contributes under a misunderstanding. Pull requests that move
physics *into* the open kernel are welcome. The physics stays open.
