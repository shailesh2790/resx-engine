"""The wheel may not contain what the public repository withholds.

There are two ways source leaves this project. `scripts/publish_public.py`
copies an allowlisted set of trees into the public repository and refuses
anything it has not been told about. `pip install resx` ships whatever
setuptools happens to find. Those are two publication paths with two sets
of rules, and the careful one is worthless if the other one is open.

It had already happened. Before this test existed the wheel shipped
`resx.model` -- the entire learned layer, DeepONet, the graph surrogate,
active learning and the training loop -- along with `resx.factory`,
`resx.validation`, and all three of the gym's scorers, every one of them
deliberately held back from the public repository. Nothing was
misconfigured; the exclude list in `pyproject.toml` simply predated those
packages, and adding a package to the engine is not a moment at which
anybody thinks about PyPI.

So the invariant is asserted here rather than remembered: **nothing in
the distribution may fall outside the publish allowlist.** Deliberately
one-directional. The allowlist is allowed to contain things the wheel
omits -- the gym's scorer for one family is published in the repository
so that contributions can be marked, and still does not belong in a
wheel, because `pip install resx` would then be the way it escapes to
everyone. The reverse is never allowed.

If this test fails, do not widen it. Decide whether the new package is
public, and say so in both places.
"""
import importlib.util
from pathlib import Path

import pytest

# `tomllib` is 3.11 and up; this project supports 3.9, and the CI matrix
# tests it on two jobs. `setuptools` is a build dependency rather than a
# test one, so it is not in requirements.txt and need not be installed
# to run the suite.
#
# Both are only needed to read the packaging configuration, which is a
# property of the repository rather than of the interpreter running the
# tests -- so where either is missing the file skips rather than failing.
# The 3.11 and 3.12 jobs still run it, which is enough to catch drift:
# it is the configuration being checked, and that is the same whichever
# Python reads it.
try:
    import tomllib
except ModuleNotFoundError:                       # Python 3.9 and 3.10
    # pytest itself needs a TOML reader to parse pyproject.toml, so on
    # the versions without `tomllib` it depends on `tomli` -- which
    # means that on exactly the interpreters where the standard library
    # lacks one, a compatible one is already installed. So this runs
    # everywhere rather than skipping on the oldest supported version,
    # which is the one most likely to package differently.
    tomllib = pytest.importorskip(
        "tomli", reason="no TOML reader: tomllib is 3.11+ and tomli is "
                        "absent")
find_packages = pytest.importorskip(
    "setuptools",
    reason="setuptools is a build dependency, not a test one").find_packages

ROOT = Path(__file__).resolve().parent.parent

# Two of the tests below compare this distribution against the publish
# allowlist, which lives in a script the public repository does not
# carry -- publishing the publisher would be odd, and it names the
# things it withholds. In the published copy there is nothing to compare
# against, so they skip rather than fail. The rest of the file still
# runs there, because the rest is about `pyproject.toml`, which ships.
IN_THE_CANONICAL_TREE = (ROOT / "scripts" / "publish_public.py").is_file()
needs_the_publisher = pytest.mark.skipif(
    not IN_THE_CANONICAL_TREE,
    reason="scripts/publish_public.py is not part of the published copy")


def _publisher():
    """Load the publish script without running it."""
    path = ROOT / "scripts" / "publish_public.py"
    spec = importlib.util.spec_from_file_location("_publish_public", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pyproject() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)


def _packages_in_distribution() -> set:
    """Exactly what setuptools would put in the wheel.

    Computed from the real configuration rather than from a copy of it,
    so the test cannot pass against a list that has stopped matching
    `pyproject.toml`.
    """
    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    return set(find_packages(
        where=str(ROOT),
        include=find.get("include", ["*"]),
        exclude=find.get("exclude", []),
    ))


def _allowlisted_trees() -> set:
    """The import paths the public repository is allowed to carry."""
    out = set()
    for source, _destination in _publisher().TREES:
        if source.startswith("resx/"):
            out.add(source.replace("/", "."))
    return out


@needs_the_publisher
def test_every_shipped_package_is_on_the_publish_allowlist():
    allowed = _allowlisted_trees()
    stray = []
    for package in sorted(_packages_in_distribution()):
        if package == "resx":
            continue                      # the root, which carries no code
        if not any(package == tree or package.startswith(tree + ".")
                   for tree in allowed):
            stray.append(package)
    assert not stray, (
        "these packages would ship in the wheel but are not on the public "
        "allowlist: %s. Either add them to TREES in "
        "scripts/publish_public.py because they are public, or add them to "
        "the exclude list in pyproject.toml because they are not. Do not "
        "widen this test." % ", ".join(stray))


def test_the_learned_layer_and_the_field_data_readers_stay_out():
    # Named explicitly as well as caught by the rule above, because these
    # are the four that actually shipped once and a named test says why
    # rather than only that.
    shipped = _packages_in_distribution()
    for package, reason in (
            ("resx.model", "the surrogate training code"),
            ("resx.factory", "it generates the training sets"),
            ("resx.validation", "it reads field data"),
            ("resx.gym.scoring", "a benchmark whose marking everyone holds "
                                 "is one everyone can fit to")):
        assert package not in shipped, "%s would ship: %s" % (package, reason)


@needs_the_publisher
def test_the_exclusions_name_packages_that_exist():
    # Only meaningful in the canonical tree: the published copy does not
    # contain the packages the exclusions name, which is the point of
    # them, so every exclusion would read as stale there.
    #
    # A stale exclusion is worse than none: it reads as protection and
    # protects nothing, and the package it was meant to cover may have
    # been renamed into the distribution.
    excludes = _pyproject()["tool"]["setuptools"]["packages"]["find"]["exclude"]
    on_disk = {p.parent.name for p in ROOT.glob("resx/*/__init__.py")}
    for pattern in excludes:
        if not pattern.startswith("resx."):
            continue
        name = pattern[len("resx."):].rstrip("*").rstrip(".").split(".")[0]
        assert name in on_disk, (
            "pyproject excludes resx.%s, which is not a package in this "
            "tree any more -- a stale exclusion that reads as protection "
            "and gives none" % name)


def test_the_engine_itself_does_ship():
    # The mirror image: an exclusion broad enough to empty the wheel would
    # pass every test above.
    shipped = _packages_in_distribution()
    for package in ("resx.sim", "resx.physics", "resx.reconcile",
                    "resx.twin", "resx.frontier"):
        assert package in shipped, "%s is missing from the wheel" % package


def test_the_fingerprint_stamp_is_packaged():
    # Every result claims the hash of the source that produced it, and
    # that claim is unverifiable without the stamp travelling with the
    # engine.
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert any("_fingerprint" in entry
               for entries in data.values() for entry in entries)


def test_the_distribution_declares_a_licence_and_the_repository():
    project = _pyproject()["project"]
    assert project["license"] == "Apache-2.0"
    assert project["name"] == "resx", (
        "the distribution name and the import name are the same word on "
        "purpose: `pip install resx` then `import resx`, with nothing to "
        "explain in between")
    assert "Repository" in project["urls"]


@pytest.mark.parametrize("package", ["numpy"])
def test_the_base_install_stays_thin(package):
    # The engine is meant to run air-gapped inside an operator's network,
    # and every dependency here is something a security review clears.
    deps = _pyproject()["project"]["dependencies"]
    assert any(d.startswith(package) for d in deps)
    assert len(deps) == 1, (
        "the base install is numpy and the standard library; heavier "
        "things belong in an optional extra: %s" % deps)
