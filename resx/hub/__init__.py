"""ResX Hub: where an oil and gas model earns trust before anyone runs it.

A general model hub tells you a model is popular. Here a model is run by
the physics engine and told what it got wrong.

    from resx.hub import Card, verify, push, load, items

    report = verify(card, model=my_model)
    print(report.describe())          # badge: physics

Four tiers, in the order they get expensive: the card is complete, the
model's outputs are physically possible, it scores on a benchmark split
its author never saw, and -- the only one that is not automatic -- a
named operator has hindcast it on real wells.

The local registry is a directory, so this works offline and on an
air-gapped site, which is the deployment that matters most in this
industry.
"""
from resx.hub.card import (ITEM_TYPES, KNOWN_LICENCES, REQUIRED, Card, check,
                           template)
from resx.hub.registry import Refused, items, load, push, remove, root
from resx.hub.scan import Flag, ScanResult, scan_text, scan_upload
from resx.hub.verify import TIERS, Report, verify

__all__ = ["Card", "check", "template", "ITEM_TYPES", "REQUIRED",
           "KNOWN_LICENCES", "verify", "Report", "TIERS", "push", "load",
           "items", "remove", "root", "Refused", "scan_upload", "scan_text",
           "ScanResult", "Flag"]
