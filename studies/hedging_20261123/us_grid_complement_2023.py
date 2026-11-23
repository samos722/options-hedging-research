"""2023 grid complement. Load and verify source records only."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from split_policy import HERE
from us_later_source_2023 import (
    BASE,
    YEAR,
    audit_sources,
    book_from_receipt,
    collect_closes,
    collect_date,
    planned_starts as first_cohort,
    signed_receipt,
)
from us_long_pool import calendar, dates_for, starts
from us_long_validation import EARLY_BY_YEAR

REGISTERED = tuple(
    "2023-" + day
    for day in (
        "01-18",
        "02-15",
        "03-16",
        "03-30",
        "04-28",
        "05-26",
        "06-27",
        "07-26",
        "08-23",
        "09-21",
        "10-19",
        "11-16",
    )
)
SPECIAL = {}


def planned_starts():
    first = set(first_cohort())
    days = tuple(s for s in starts(YEAR) if s not in first)
    assert days == REGISTERED and len(first | set(days)) == 24
    return days


def calendar_overlap():
    source = [d for d in calendar(YEAR) if d.startswith("2023-")]
    monthly = [next(d for d in source if d[5:7] == f"{m:02}") for m in range(1, 13)]
    grids = [[dates_for(s)[0] for s in group] for group in (planned_starts(), first_cohort())]
    complete = [{d for window in group for d in window} for group in grids]
    decisions = [{d for window in group for d in window[1:]} for group in grids]
    old = {d for start in monthly for d in source[source.index(start) + 1 : source.index(start) + 11]}
    counts = dict(
        complement=len(decisions[0]),
        first=len(decisions[1]),
        shared_decisions=len(decisions[0] & decisions[1]),
        shared_valuations=len(complete[0] & complete[1]),
        old_monthly_decisions=len(decisions[0] & old),
        old_monthly_opens=len(set(planned_starts()) & set(monthly)),
    )
    assert tuple(counts.values()) == (120, 120, 0, 22, 44, 0)
    assert decisions[0] & EARLY_BY_YEAR[YEAR] == {"2023-07-03", "2023-11-24"}
    return counts


def ready(start):
    if start not in REGISTERED:
        raise ValueError(f"Unregistered complement opening date {start}")
    return signed_receipt(start)


def load_book(start, n, supplemental=True):
    """Return panel, listing, 10%-previous-OI lots, status metadata, including early-close fallback counts."""
    z, b, lots, meta = book_from_receipt(start, n, supplemental, ready(start), SPECIAL)
    half = [day for day in dates_for(start)[0][1:] if day in EARLY_BY_YEAR[YEAR]]
    meta.update(early_close_dates="|".join(half), early_closes=len(half))
    if z is not None:
        for day in half:
            idx = z.dates.get_loc(day)
            assert not z.regular_session.iloc[idx] and z.regular_session.iloc[idx - 1]
            assert z.stock_preclose_mid.iloc[idx].isna().all() and z.etf_preclose_mid.iloc[idx].isna().all()
            assert not z.preclose_used.iloc[idx].any()
            np.testing.assert_array_equal(z.signal_preclose.iloc[idx], z.signal_lag.iloc[idx])
            assert not (BASE / start / "taq" / ("nbbo_" + day.replace("-", "") + ".json")).exists()
        meta.update(early_previous_delta_cells=len(half) * n, early_previous_etf_cells=len(half) * 2)
    return z, b, lots, meta


def stream(supplemental=True, only_ready=False):
    """Yield every registered (start,n,panel,lots,meta) or only the dates already signed."""
    for start in planned_starts():
        if only_ready and ready(start) is None:
            continue
        for n in (50, 100):
            z, _, lots, meta = load_book(start, n, supplemental)
            yield start, n, z, lots, meta


def audit(*, only_ready=False, write=True):
    calendar_overlap()
    books, receipts = audit_sources(planned_starts(), ready, load_book, only_ready=only_ready)
    if not only_ready:
        assert len(books) == 24 and len(receipts) == 12
        assert books.loc[books.names.eq(50), "early_closes"].sum() == 2
        if books.source_stage.eq("pending_close_audit").any():
            raise FileNotFoundError("Closing evidence pending; run --fetch-closes")
        if write:
            books.to_csv(HERE / "us_grid_complement_2023_coverage.csv", index=False)
            receipts.to_csv(HERE / "us_grid_complement_2023_snapshots.csv", index=False)
    return books, receipts


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--fetch-closes", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--start", choices=REGISTERED)
    args = parser.parse_args()
    dates = (args.start,) if args.start else planned_starts()
    if args.fetch:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(collect_date, dates):
                pass
    if args.fetch or args.fetch_closes:
        for d in dates:
            collect_closes(d)
    with patch("us_option_pilot.connect", side_effect=RuntimeError("offline audit: uncached source request")):
        books, tapes = audit(only_ready=args.progress or args.start is not None)
    print(f"{len(tapes)}/12 signatures; {len(books)}/24 book statuses")
    if len(books):
        print(books.groupby(["names", "status"]).size().to_string())
