"""2015 entry points retained for the separate scoring registration."""

from functools import partial
from us_market_data.us_earlier_source import CACHE, REGISTRY, EARLY_BY_YEAR, load_book, ready, collect_start
from us_market_data.us_earlier_source import audit as audit_year, planned_starts as year_starts, stream as stream_year

YEAR = 2015
BASE = CACHE / str(YEAR)
EARLY = EARLY_BY_YEAR[YEAR]
REGISTERED = REGISTRY[YEAR]
audit = partial(audit_year, YEAR)
planned_starts = partial(year_starts, YEAR)
stream = partial(stream_year, YEAR)
__all__ = [
    "YEAR",
    "BASE",
    "EARLY",
    "REGISTERED",
    "stream",
    "load_book",
    "ready",
    "collect_start",
    "audit",
    "planned_starts",
]
