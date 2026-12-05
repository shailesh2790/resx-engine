"""Frontier: deciding which deepwater well to drill, and defending it.

India's Samudra Manthan programme puts Rs 84,084 crore behind deepwater
exploration to FY2030-31 and pays up to half of each well, capped at $71
million, against wells costing $125-150 million. The money is plentiful;
the data is thin. Every well is an expensive bet on sparse seismic, made
partly with public funds, and so every well needs a case that is
consistent with the other thirty-nine and auditable years later.

That is what this module does. It does **not** interpret seismic -- that
needs data and GPUs ResX does not have and a crowded market ResX would
lose in -- and it does not touch real-time drilling. It takes the
subsurface interpretation as an input and does the part that is physics,
arithmetic and judgement:

    volumetrics   probabilistic volumes, sampled rather than asserted
    risking       chance of success, and the rules that argue with it
    economics     the scheme's real terms, including where the cap bites
    portfolio     which ten of forty, and whether to shoot seismic first
    decision      the audit record, on the engine's existing ledger

Three things in here are worth more than the rest.

**P90 is the low number.** Petroleum convention is the opposite of
statistical convention, and reporting a volumetric range backwards is
the commonest error in the genre. Every output names its convention.

**A narrow range on thin data is false precision.** The rule that flags
a frontier prospect whose P10/P90 ratio is two catches more bad cases
than any other here, because that single assumption makes every number
downstream look rigorous while being arbitrary.

**Information is worth nothing if it will not change the decision.** If
a prospect is worth drilling whatever a survey says, the survey has no
decision value however much it would improve the estimate. Teams buy
data in that situation routinely, because better knowledge feels like
better practice. `value_of_information` returns zero and says why.

On data. No operator's prospect inventory, seismic or well results are
in this repository, and none will be. The analogue ranges are published
basin-level figures and the fixtures are generated from a seed. The
scheme's terms come from the Cabinet approval and the August 2026 PIB
release. Anyone using this against a former employer's acreage should
check their own post-employment and conflict-of-interest position first;
the tool cannot do that for them.
"""
from resx.frontier.decision import (CALCULATION, DISPOSITIONS, Decision,
                                    FlagDisposition, decisions_in, overruled,
                                    record)
from resx.frontier.economics import (CAP_BINDS_ABOVE_MUSD, SCHEME_CAP_MUSD,
                                     SCHEME_NAME, SCHEME_SHARE, Development,
                                     HighGradingValue, Terms, WellCase,
                                     cap_schedule, high_grading_value,
                                     well_case)
from resx.frontier.portfolio import (InformationValue, Programme, Survey,
                                     aggregate, rank, value_of_information)
from resx.frontier.risking import (FACTORS, FRONTIER_ANALOGUES, Evidence,
                                   Factors, Flag, Risked, false_precision,
                                   risk)
from resx.frontier.volumetrics import (BBL_PER_M3, PERCENTILES, Prospect,
                                       Uncertain, VolumeResult, monte_carlo,
                                       swanson_mean)

__all__ = [
    "Uncertain", "Prospect", "VolumeResult", "monte_carlo", "swanson_mean",
    "PERCENTILES", "BBL_PER_M3",
    "Factors", "Evidence", "Flag", "Risked", "risk", "false_precision",
    "FACTORS", "FRONTIER_ANALOGUES",
    "Terms", "Development", "WellCase", "well_case", "HighGradingValue",
    "high_grading_value", "cap_schedule", "SCHEME_SHARE", "SCHEME_CAP_MUSD",
    "CAP_BINDS_ABOVE_MUSD", "SCHEME_NAME",
    "Survey", "InformationValue", "value_of_information", "Programme", "rank",
    "aggregate",
    "Decision", "FlagDisposition", "record", "decisions_in", "overruled",
    "CALCULATION", "DISPOSITIONS",
]
