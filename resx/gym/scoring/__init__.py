"""Scorers for the ResX Gym families. Not part of the public package.

Each module here decides what an answer is worth: the weights, the
partial-credit curves, the feasibility gates and the trap matching. They
live apart from the generators so that the marking of a benchmark cannot
be fitted to by the models being marked.
"""
