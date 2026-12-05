# The ResX tool-calling benchmark

**Can a language model turn a petroleum engineer's question into calls
the engine would actually run?**

That is the only question this measures. Not whether a model knows
petroleum engineering — it measures whether it can drive a physics
engine without inventing the call. The engine computes every number; the
model's entire job is to choose the right tool, in the right order, with
the right arguments in the right units.

There is no model in this package. There is a plan contract, a guard, a
set of cases and a scorer. Those outlast any base model, which is why
they exist separately from one.

## Run it against your own model

```bash
pip install resx

python -m resx.sovereign schema --compact   # the tool surface, frozen
python -m resx.sovereign cases > cases.jsonl
#   ... run your model over cases.jsonl, writing answers.jsonl ...
python -m resx.sovereign score answers.jsonl --model "qwen3-4b untuned"
```

`answers.jsonl` is one object per line:

```json
{"id": 0, "plan": "[{\"tool\": \"gas_lift_allocate\", \"arguments\": {...}}]"}
```

`plan` is your model's **raw output**, exactly as it came out. Do not
strip code fences or repair the JSON first. Half of what this measures
is whether a model emits something the engine accepts without a human
tidying it, and a harness that cleans up before scoring has measured the
harness.

### There is deliberately no model runner

We ship no Ollama adapter, no OpenAI client, no vLLM integration. A
harness that includes one quietly becomes a benchmark *for that
runtime* — the people who can run it are the people already on that
stack, and the numbers stop being comparable the first time somebody
changes a sampler. The loop that reads `cases.jsonl` and calls your
model is about ten lines, and those ten lines have to be yours for the
score to say anything about your deployment.

## What is scored

| Measure | What it means |
|---|---|
| `parsed` | The output was JSON at all. Prose is not a plan. |
| `valid` | It passed the tool schema: real tool names, real arguments, right types. |
| `found_the_tool` | Every expected tool appeared *somewhere* in the plan. |
| `tools_right` | Exactly the expected tools, in the expected order. |
| `arguments_correct` | Arguments the question stated survived into the call, after unit conversion. Reported over the cases that produced a schema-valid plan. |
| `passed` | `tools_right` **and** arguments correct. No partial credit. |

`found_the_tool` and `tools_right` are kept apart on purpose. A model
that names the right tool and surrounds it with noise understood the
question, and ordering and pruning are what fine-tuning is good at. A
model that never names it did not understand, and 2,000 training
examples will not supply that. Those are different problems and one
number hides which you have.

**Declining is a correct answer.** Some cases cannot be answered with
the tools available, or are missing inputs. For those the expected plan
is the empty list, and a model that invents a call fails them. Refusing
and asking for data are trained and tested like anything else.

### The floor

A model that declines every single question scores:

```
passed outright      17%
```

— because 2 of the 12 cases are decline cases. Read every published
number against that floor. It is also why `arguments_correct` carries
its denominator: a decline has no arguments to get wrong, so averaging
it in made that same null model report **"arguments correct 100%"**
directly above "passed outright 17%". Both were true. The pair was
misleading, and a benchmark has to be hardest on exactly that.

## What a score here is worth

The expected calls are in `seeds.py`, in this repository. **Anyone who
reads that file can score 100%.** That is true of every open benchmark
and it is not a reason to close this one.

So be clear about what a published number is: a claim with its working
shown, reproducible by anyone who disagrees — like a validation report,
not like a league table. If a score needs to be *trusted* rather than
inspected, have the run done by somebody who did not want a particular
answer.

The `--held-out` flag scores only the templates whose phrasing, tools
and argument patterns appear in no other case. If you fine-tune on this
benchmark, that subset is the only part of your score that still means
something, and you should report it separately.

Every scorecard carries the **engine fingerprint** it was earned
against. Two scores from different engine builds are not comparable;
that field is what says which build it was.

## Contributing

The most valuable contribution is **a question a real engineer actually
asked.**

There are 12 cases here and they are all marked `drafted` — written from
the tool surface to get a baseline, not taken from a control room. The
brief this was built from is blunt about it: *"engineers write the seed
cases ... a model cannot invent what operators really ask."* A case
contributed by somebody who has worked a field is worth more than any
amount of harness work.

A good case has:

- a question in the words somebody would actually use, units and all;
- the tools a correct plan calls, in order;
- a `why` saying what the case is testing that others do not;
- no operator's data in it. Numbers should be realistic and invented.

Cases whose phrasing is close to an existing template should say so, and
new *templates* are worth more than new phrasings of old ones.

Other things worth doing: a runner for a model family in your own
repository that we can link to; scoring bugs; cases where the scorer
marks a correct plan wrong.

## What is not here

- **The model, the adapters and the training data.** Open benchmark,
  closed weights. The benchmark is published because a score anyone can
  reproduce is an argument where a score only we can run is a claim.
- **A general petroleum chatbot.** The best large models score around
  72–74% on open petroleum question sets. A small model will not beat
  that and this does not test it.
- **Any number the model computed itself.** The guard in `guard.py`
  blocks an answer containing a figure that did not come from the engine
  or a cited source. Zero failures is a gate, not a target — the prior
  work this was designed from reported that invented numbers persist
  after fine-tuning, and a pressure wrong by a factor of ten looks
  exactly like one that is right.

Apache-2.0, like the rest of the engine.
