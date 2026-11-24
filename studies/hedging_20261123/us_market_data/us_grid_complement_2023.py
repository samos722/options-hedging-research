"""2023 grid complement. Load and verify source records only."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd

from split_policy import HERE
from us_market_data.us_later_source_2023 import (
    BASE,
    YEAR,
    audit_sources,
    book_from_receipt,
    collect_closes,
    collect_date,
    planned_starts as first_cohort,
    signed_receipt,
    source_fingerprint,
)
from us_market_data.us_long_pool import calendar, dates_for, opening, starts
from us_market_data.us_long_validation import EARLY_BY_YEAR, raw
from us_market_data.us_style_checks import source_csv
from us_option_pilot import cached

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
        if start == "2023-06-27" and 12062 in z.names:
            meta["reason"] = check_labcorp(z, b)
            meta["adjusted_series_sha256"] = source_fingerprint(
                BASE / "contract_evidence", ["LH_FTRE_20230703"]
            )
    elif meta["formation_status"] == "insufficient_issuers":
        candidates, _ = opening(start)
        ranks = candidates.dropna(subset=["adv", "dlycap"]).sort_values("adv", kind="stable")
        counts = [len(v) // 2 for v in np.array_split(np.arange(len(ranks)), 10)[5:]]
        assert min(counts) < n // 5
        meta.update(
            large_half_counts="|".join(map(str, counts)),
            required_each=n // 5,
            reason="fewer eligible issuers than required in a registered ADV/cap cell",
        )
    return z, b, lots, meta


def labcorp_series():
    return cached(
        "LH_FTRE_20230703",
        "SELECT date,optionid,symbol,ss_flag,contract_size,strike_price FROM optionm_all.opprcd2023 WHERE optionid=%s AND date BETWEEN %s AND %s ORDER BY date",
        (151435333, "2023-06-27", "2023-07-12"),
        BASE / "contract_evidence",
    )


def collect_extra(start):
    collect_closes(start)
    if start == "2023-06-27":
        labcorp_series()


def check_labcorp(z, b):
    """OCC 52666 changes the deliverable to both LH and FTRE on July 3."""
    i = 12062
    assert b.at[i, "ticker"] == "LH" and b.at[i, "optionid"] == 151435333
    opts = raw(z.start)[2]
    r = opts[opts.optionid.eq(151435333)].set_index("date").reindex(z.dates.strftime("%Y-%m-%d"))
    after = r.index >= "2023-07-03"
    assert r.contract_size.eq(100).all() and r.strike_price.eq(240000).all()
    symbol = labcorp_series().set_index("date").sort_index()
    assert symbol.index.tolist() == r.index.tolist()
    np.testing.assert_array_equal(symbol.symbol, np.where(after, "LH1 230818C240000", "LH 230818C240000"))
    np.testing.assert_array_equal(symbol.strike_price, r.strike_price)
    np.testing.assert_array_equal(r.ss_flag.astype(int), after.astype(int))
    ev = z.distributions[z.distributions.asset.eq(i) & z.distributions.ex_date.eq("2023-07-03")]
    assert len(ev) == 1 and ev.iloc[0].dispaymenttype == "OS" and ev.iloc[0].distype == "SP"
    assert ev.iloc[0].pay_date == pd.Timestamp("2023-06-30")
    assert "contract_or_row" in z.market_status and "unverified_payment" in z.market_status
    return "LH/FTRE share distribution; OCC 52666; two-stock option deliverable from 2023-07-03"


def stream(supplemental=True, only_ready=False):
    """Yield every registered (start,n,panel,lots,meta) or only the dates already signed."""
    for start in planned_starts():
        if only_ready and ready(start) is None:
            continue
        for n in (50, 100):
            z, _, lots, meta = load_book(start, n, supplemental)
            yield start, n, z, lots, meta


def boundary_checks(receipts):
    """Cross-check common observations at shared inception/terminal closes against the locked first cohort."""
    first = {day: start for start in first_cohort() for day in (start, dates_for(start)[0][-1])}
    sizes = {}
    for row in receipts.itertuples():
        asset_rows = option_rows = checked_days = 0
        for day in (row.start, row.terminal):
            if day not in first:
                continue
            own = BASE / row.start / "market"
            other = BASE / first[day] / "market"
            if not (own / "options.json").exists() or not (other / "options.json").exists():
                continue
            for name, key in (("asset_quotes_history", "permno"), ("options", "optionid")):
                left = source_csv(own, name)
                right = source_csv(other, name)
                left = left[left.date.eq(day)].set_index(key).sort_index()
                right = right[right.date.eq(day)].set_index(key).sort_index()
                assert left.index.is_unique and right.index.is_unique
                shared = left.index.intersection(right.index)
                pd.testing.assert_frame_equal(
                    left.loc[shared], right.loc[shared], check_dtype=False, check_exact=True, check_names=True
                )
                if name == "options":
                    option_rows += len(shared)
                else:
                    assert {84398, 86755} <= set(shared)
                    asset_rows += len(shared)
            checked_days += 1
        sizes[row.start] = (checked_days, asset_rows, option_rows)
    return sizes


def audit(*, only_ready=False, write=True):
    calendar_overlap()
    books, receipts = audit_sources(planned_starts(), ready, load_book, only_ready=only_ready)
    if len(receipts):
        overlaps = boundary_checks(receipts)
        for j, key in enumerate(("first_cohort_boundary_dates", "matched_asset_rows", "matched_option_rows")):
            receipts[key] = receipts.start.map(lambda date: overlaps[date][j])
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
            collect_extra(d)
    with patch("us_option_pilot.connect", side_effect=RuntimeError("offline audit: uncached source request")):
        books, tapes = audit(only_ready=args.progress or args.start is not None)
    print(f"{len(tapes)}/12 signatures; {len(books)}/24 book statuses")
    if len(books):
        print(books.groupby(["names", "status"]).size().to_string())
