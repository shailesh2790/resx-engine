# ResX Gym

Training tasks for oil and gas, where the physics engine scores every
answer exactly.

The two hard problems in RL environments are reward hacking and making
enough good tasks. A deterministic engine answers both: the reward is
computed by the same solver an engineer would check the answer with, and
tasks are generated rather than written, so there are as many as a run
needs.

```bash
python -m resx.gym families
python -m resx.gym demo nodal --difficulty 3
python -m resx.gym generate nodal --n 1000 --out tasks.jsonl --truth truth.jsonl --workers 12
python -m resx.gym bench --n 200 --workers 12
```

```python
from resx.gym import make_tasks, score_completion

tasks = make_tasks("nodal", 1000, split="train", workers=12)
result = score_completion(tasks[0], model_output)
result.reward        # 0..1, what a trainer reads
result.parts         # what an engineer reads
result.reasons       # plain language, per part
```

## Three families

| Family | Task | Engine behind it |
|---|---|---|
| `nodal` | Where does this well flow, and at what bottomhole pressure? | `well_nodal_analysis` |
| `dynacard` | Name the pump fault from the card; estimate fillage and lost production | `surface_card_for`, `true_fillage` |
| `gaslift` | Split a fixed compressor across 4–12 wells | `gas_lift_allocate` |

Difficulty 1 is clean inputs. Difficulty 2 adds measurement noise. At
difficulty 3 `nodal` writes the well up as a field note and plants a trap
in about half of them.

## Four rules, each enforced by a test

**`generate` is pure.** The same `(seed, split, difficulty)` gives a
byte-identical task, forever, including across processes. A benchmark
whose tasks drift is not a benchmark.

**Splits cannot collide.** Train starts at seed 0, dev at 10,000,000,
test at 20,000,000, so a test task is never drawn during training by
accident.

**Ground truth comes from the engine, inside `generate`**, and the engine
fingerprint is stored with it. A score computed against a different build
can be detected rather than silently trusted.

**`score` never calls a language model.** It may call the engine again. A
model judging a model is the thing this package exists to avoid.

## The generators are public. The scorers are not.

`resx/gym/{nodal,dynacard,gaslift}.py` generate tasks, carry the prompts
and hold the engine's ground truth. They are published.
`resx/gym/scoring/` decides what an answer is worth -- the weights, the
partial-credit curves, the feasibility gates, the trap matching -- and is
not.

The reason is that a benchmark whose marking everybody holds is a
benchmark everybody can fit to. The trap check, for instance, is keyword
matching, and a model told to always write "water cut as a fraction"
would collect that reward without the judgement it is meant to measure.

**The cost is real and falls on the use case this package was built for.**
An RL run needs the reward locally, thousands of times per rollout. A team
training against these environments needs the scorers; the public package
lets them generate tasks and benchmark against a held scorer, not train.
If you are training rather than benchmarking, that is an arrangement to
ask about rather than a download.

Calling `score()` without them raises and says so, rather than returning a
plausible number from nowhere.

## What a model cannot do to earn reward

Each of these is a test in `tests/test_gym.py`, which is held back with
the scorers. `tests/test_gym_generation.py` is published and covers what a
generator must get right whoever is marking: purity, split disjointness,
and that no task carries its own answer.

Each of the following scores zero:

- return valid JSON with nothing in it;
- echo an input back as the answer (reservoir pressure is in the prompt
  and is not the flowing bottomhole pressure);
- claim every well is dead;
- allocate past the compressor limit, or below a well's minimum stable
  injection, or to a well that is not in the field;
- say "something looks off" on a trapped task without naming what.

Two of these used to pay out, and the tests are why they do not. An
earlier version gave a tenth of the reward for a well-formed answer
regardless of content, which is the cheapest hack available and would
have been learned first. Another gave 0.15 for naming the correlation —
and since the default is Beggs-Brill, writing `beggs_brill` was free money
on about half of all tasks. Format is a gate now, and provenance
multiplies accuracy rather than adding to it.

**Partial credit where the field is genuinely uncertain.** Fluid pound
and gas interference look alike on a surface card and are argued about by
people who pull wells for a living. Naming one when the other is true
earns a third of the fault score; naming a parted rod earns nothing. The
distinction between a near miss and a nonsense answer is one a model
should learn.

**Gas lift is scored on value, not on matching numbers.** Allocation
problems have ties: two plans can send gas to different wells and make the
same oil. Comparing rates to the engine's rates would mark one of them
wrong and teach imitation of a particular optimiser. The plan is valued on
the engine's own fitted lift curves and scored against the engine's
optimum, so any equally good plan scores full marks.

## How fast tasks are made

Measured on 16 cores, generating 2,000 tasks and scaling:

| Family | Per task | 10,000 tasks, 14 workers |
|---|---|---|
| `dynacard` | 0.7 ms | **7 s** |
| `gaslift` | 1.3 ms | **12 s** |
| `nodal` | 9.8 ms | **98 s** |

The PRD's target is 10,000 per family under 60 seconds. Two families meet
it; `nodal` does not, and the reason is worth stating rather than tuning
away: a nodal task costs about 65 ms on one core because the engine
bisects for the operating point, running a full pressure traverse at each
step. Essentially all of it is physics — the tool layer around it measures
2% — so the only way to hit 60 s would be to lower the fidelity of the
ground truth, which would make the benchmark cheaper and worthless.

**Set `workers` above 1 for `nodal`.** It is a six-fold speedup here.
Parallel generation also pins BLAS to one thread per process: without
that, twelve workers were no faster than one and OpenBLAS reported failed
allocations, because each child was starting its own thread pool on a box
that carries both OpenBLAS and MKL.

## Ground truth is withheld by default

`generate` writes the public task to one file and the answers to another,
only if asked. A corpus handed to a trainer should not carry its own
answers, and the easiest way to leak a benchmark is to ship the truth
beside it because that was the default.

## Not here yet

Waterflood and reservoir families, which are slow enough per task to need
the surrogate first. A `verifiers` adapter. ResX-Bench baselines, which
need models run against the test split — the environment is ready for
them, the numbers are not claimed until they exist.
