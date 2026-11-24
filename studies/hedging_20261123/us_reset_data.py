"""Dated cash entitlements for the fixed US hedge study, from verified CRSP distributions."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from provider_audit import OUT
from us_option_pilot import cached
from us_risk.us_structural_data import books

SQL = """SELECT permno, disexdt AS ex_date, dispaydt AS pay_date, disdeclaredt AS announced,
       disseqnbr AS seq, disdivamt AS amount, dispaymenttype AS payment, distype AS kind,
       disordinaryflg AS ordinary, disdetailtype AS detail
       FROM crsp.stkdistributions WHERE permno=ANY(%s) AND disexdt BETWEEN %s AND %s
       ORDER BY permno, disexdt, disseqnbr"""


def panels(cohort):
    if cohort == "complement":
        from us_market_data.us_grid_complement_2023 import stream

        for start, n, z, lots, status in stream():
            if (
                not status["source_ready"]
                or status["source_stage"] == "pending_close_audit"
            ):
                raise ValueError(f"{start} {n} has an unsigned or unaudited source")
            yield (
                dict(
                    year=2023,
                    start=start,
                    names=n,
                    terminal=status["terminal"],
                    status=status["status"],
                    original_status=status["strict_status"],
                    portfolio="high_large",
                    funds="SPY_QQQ",
                    size_rule="oi_10pct",
                    shared_fallback=False,
                ),
                z,
                lots,
            )
    else:
        yield from books(int(cohort))


def distribution_source(cohort, items):
    complete = [z for meta, z, _ in items if meta["status"] == "complete"]
    ids = sorted({int(pid) for z in complete for pid in [*z.names, *z.etf_permno]})
    first = min(pd.Timestamp(z.dates[0]) for z in complete).date().isoformat()
    last = max(pd.Timestamp(z.dates[-1]) for z in complete).date().isoformat()
    frame = cached(
        "public_dates",
        SQL,
        (ids, first, last),
        OUT / "us_reset_dividends" / str(cohort),
    )
    for col in ("ex_date", "pay_date", "announced"):
        frame[col] = pd.to_datetime(frame[col])
    assert not frame.duplicated(["permno", "ex_date", "seq"]).any()
    return {int(key): g for key, g in frame.groupby("permno")}


def schedule(z, by_issuer):
    assets = list(z.names) + list(z.funds)
    dates = pd.DatetimeIndex(z.dates)
    equity_count = len(z.names)
    verified = Counter(
        (
            assets.index(e.asset),
            pd.Timestamp(e.ex_date),
            pd.Timestamp(e.pay_date),
            round(e.amount, 7),
        )
        for e in z.distributions.itertuples()
        if dates[0] < pd.Timestamp(e.ex_date) <= dates[-1]
    )
    cash = defaultdict(list)
    changes = defaultdict(list)
    counts = dict(
        account_cash_rows=sum(verified.values()),
        dated_cash_rows=0,
        missing_announcement=0,
    )
    for i, pid in enumerate([*z.names, *z.etf_permno]):
        if int(pid) not in by_issuer:
            continue
        for row in by_issuer[int(pid)].itertuples():
            if not dates[0] < row.ex_date <= dates[-1]:
                continue
            key = (i, row.ex_date, row.pay_date, round(row.amount, 7))
            if verified[key] and row.payment == "USD":
                verified[key] -= 1
                if pd.notna(row.announced) and row.announced < row.ex_date:
                    cash[row.ex_date].append(
                        (row.announced, i, row.pay_date, float(row.amount))
                    )
                    counts["dated_cash_rows"] += 1
                else:
                    counts["missing_announcement"] += 1
            # A disclosed nonordinary distribution on the call underlying may alter future contract terms.
            if (
                i < equity_count
                and (row.kind != "CD" or row.ordinary != "Y")
                and pd.notna(row.announced)
            ):
                changes[row.ex_date].append(row.announced)
    if any(verified.values()):
        raise ValueError("a fixed-book cash entitlement disagrees with its CRSP source")
    return cash, changes, counts


def eligible_cash(schedule, day, cutoff, size):
    rates = np.zeros(size)
    payments = []
    for announced, i, due, rate in schedule.get(day, ()):
        if announced < cutoff:
            rates[i] += rate
            payments.append((i, due, rate))
    return rates, payments
