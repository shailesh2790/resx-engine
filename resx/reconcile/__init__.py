"""Reconciliation: what the station's own files already know.

PRD v6's entry product. Every morning it reads the files a gathering
station already produces, balances them four independent ways, and says
what is wrong, what it cost and what to do -- with no new sensors and no
integration project.

    from resx.reconcile import synthetic_station, balance_month, diagnose_month

    station = synthetic_station(seed=1)
    causes = diagnose_month(station)

The station here is synthetic and always will be: operator files stay on
the operator's servers, and the fixtures in this repository are
generated. What the generator reproduces is the *shape* of the faults
that recur at any mature onshore station -- a meter drifting, an input
left blank, a pump down for a week, a well quietly off -- so the
reconciler can be judged on finding faults somebody planted rather than
on whether its arithmetic adds up.

Standard library and numpy only, like the rest of the engine. Reading
.xlsx is an optional adapter that imports its dependency lazily, so a
site without it still reconciles from CSV.
"""
from resx.reconcile.balance import (VIEWS, DayBalance, Gap, balance_day,
                                    balance_month, monthly_totals)
from resx.reconcile.causes import (SEVERITY, Cause, diagnose_day,
                                   diagnose_month, summarise)
from resx.reconcile.station import (FAULTS, Day, Planted, Station, WellTest,
                                    synthetic_station)

__all__ = ["synthetic_station", "Station", "Day", "WellTest", "Planted",
           "FAULTS", "balance_day", "balance_month", "monthly_totals",
           "DayBalance", "Gap", "VIEWS", "diagnose_day", "diagnose_month",
           "summarise", "Cause", "SEVERITY"]
