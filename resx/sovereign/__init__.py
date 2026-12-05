"""The parts that make a local model safe to put in front of an engineer.

The model is not here. These are: the plan contract it must produce, the
guard every answer passes, and the benchmark that decides whether an
adapter ships. The PRD is explicit that those outlast any base model --
"retraining an adapter on a new base is then days of work" -- so they are
built first and separately, and they work with no model at all.
"""
