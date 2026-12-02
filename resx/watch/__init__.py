"""The morning list: what the field would tell you at seven.

    from resx.watch import Well, morning_list, describe

    wells = [Well(name="W-12", days=days, rates=rates, water_cut=0.62)]
    print(describe(morning_list(wells)))

Each entry names the rule that fired, the threshold it crossed, the
number the engine computed and where the threshold came from. Thresholds
are dataclass fields on the watchers, so an engineer who disagrees with
one can change it rather than argue with it.

This is autonomy level one in PRD v5: the agent has already looked, and
a person decides. Nothing here acts, pages anyone, or writes a setpoint.
"""
from resx.watch.core import (SEVERITY, Finding, Well, default_watchers,
                             describe, morning_list)
from resx.watch.rules import (DynacardChange, GasLiftHeading, ProductionDrop,
                              WaterCutJump)

__all__ = ["Well", "Finding", "morning_list", "describe", "default_watchers",
           "SEVERITY", "ProductionDrop", "DynacardChange", "GasLiftHeading",
           "WaterCutJump"]
