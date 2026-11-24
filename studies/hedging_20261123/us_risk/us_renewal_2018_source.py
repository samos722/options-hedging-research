"""Acquire and independently sign the four registered 2018 15:45 stock/ETF windows."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import sleep
from unittest.mock import patch

import pandas as pd
import psycopg2
from delta_bands import DATA
from us_risk.us_renewal_2018_classes import snapshot
from us_portfolios.us_joint_data import panel
from us_portfolios.us_joint_data_taq import collect, read_snapshot
from us_market_data.us_long_pool import CACHE, calendar, starts, dates_for
from us_market_data.us_long_validation import raw, sized
from us_market_data.us_style_checks import source_csv, verify_sources
from us_risk.us_tail_fee_source_2019 import strict_status, verify_clock, verify_initial_oi
from split_policy import HERE

BASE = CACHE / "2018"
EARLY = {"2018-07-03", "2018-11-23", "2018-12-24"}
DATES = ("2018-01-02", "2018-04-13", "2018-07-10", "2018-10-03")


def planned():
    ds = pd.Series(pd.to_datetime(starts(2018)))
    result = tuple(ds.groupby(ds.dt.quarter).first().dt.strftime("%Y-%m-%d"))
    assert result == DATES
    return result


def universe(start):
    if start not in planned():
        raise ValueError(start)
    days, history = dates_for(start)
    assert len(days) == 11 and len(history) == 120 and history[-1] == start
    assert not EARLY.intersection(days)
    pool, draw, op, om, funds, market, events = raw(start)
    assert set(draw[50]) <= set(draw[100]) and sorted(funds.ticker) == ["QQQ", "SPY"]
    return days, history, pool, draw, op, om, funds, market, events


def obtain(start):
    days, hist, pool, books, _, _, funds, market, _ = universe(start)
    for attempt in range(3):
        try:
            if read_snapshot(start, BASE) is None:
                collect(
                    start,
                    days,
                    pool.loc[books[100]],
                    funds,
                    market,
                    BASE,
                    EARLY,
                    complete_grid=True,
                )
            break
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled):
            if attempt == 2:
                raise
            sleep(2**attempt)
    print("Source ready", start, flush=True)


def available_clock(start, tape, market, funds, ids):
    verify_sources(start, tape, BASE, (funds, market))
    days, _ = dates_for(start)
    grid = pd.MultiIndex.from_product(
        [days[1:], list(ids) + funds.permno.to_list()], names=["date", "permno"]
    )
    assert (
        tape.set_index(["date", "permno"])
        .index.sort_values()
        .equals(grid.sort_values())
    )
    meta = json.loads((BASE / start / "preclose.json").read_text())
    assert meta["rows"] == len(grid) and meta["regular_days"] == 10
    for d in days[1:]:
        tag = d.replace("-", "")
        prefix = BASE / start / "taq"
        for file, table in [
            (f"nbbo_{tag}", f"complete_nbbo_{tag}"),
            (f"master_{tag}", f"mastm_{tag}"),
        ]:
            sql = json.loads((prefix / (file + ".json")).read_text())["sql"]
            assert f"taqm_2018.{table}" in sql
        qt = source_csv(prefix, f"nbbo_{tag}")
        if not qt.empty:
            t = pd.to_timedelta(qt.time_m) + pd.to_timedelta(qt.time_m_nano, unit="ns")
            assert (
                t.dropna()
                .between(pd.Timedelta("15:44:00"), pd.Timedelta("15:45:00"))
                .all()
            )
    return meta


def file_receipts(start):
    folder = BASE / start
    roots = [
        folder,
        folder / "market",
        folder / "taq",
        folder / "renewal_class",
        folder / "renewal_missing",
    ]
    signatures = {}
    for root in roots:
        for p in sorted(root.glob("*.json")):
            src = p.with_suffix(".csv")
            if not src.exists():
                continue
            meta = json.loads(p.read_text())
            val = sha256(src.read_bytes()).hexdigest()
            assert val == meta["sha256"]
            signatures[str(src.relative_to(folder))] = (
                val,
                sha256(p.read_bytes()).hexdigest(),
            )
    return sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()


def source_book(start, n):
    ds, hist, p, draw, op, om, funds, market, events = universe(start)
    b = p.loc[draw[n]]
    z = panel(
        start,
        n,
        ds,
        hist,
        p,
        b,
        op,
        om,
        funds,
        market,
        events,
        calendar(2018),
        EARLY,
        snapshot,
    )
    _, qty, status = next(r for r in sized(z, b) if r[0] == "oi_10pct")
    verify_initial_oi(start, b, hist[-2], BASE)
    verify_clock(z)
    assert z.preclose_ready and z.etf_preclose_ready and z.regular_session.all()
    state = strict_status(z)
    if qty is None or status != "formed":
        state += "|" + status
    t = z.stock_preclose_mid.iloc[1:]
    f = z.etf_preclose_mid.iloc[1:]
    if not t.notna().all().all() or not f.notna().all().all():
        state = (
            "missing_verified_1545"
            if state == "complete"
            else state + "|missing_verified_1545"
        )
    z.block_unknown_capacity = True
    info = dict(
        start=start,
        terminal=ds[-1],
        names=n,
        status=state,
        prior_oi_date=hist[-2],
        stock_quotes=int(t.count().sum()),
        stock_slots=t.size,
        etf_quotes=int(f.count().sum()),
        etf_slots=f.size,
        updated_greeks=int(z.preclose_used.iloc[1:].sum().sum()),
        history_complete=z.history_complete,
        prior_oi_capped_lots=int(qty.sum()) if qty is not None else None,
    )
    return z, b, qty, info


def audit():
    rows = []
    prior = pd.read_csv(HERE / "us_long_2018_prior_coverage.csv").set_index(
        ["start", "names"]
    )
    for start in planned():
        days, hist, p, draw, op, om, funds, market, ev = universe(start)
        tape = read_snapshot(start, BASE)
        if tape is None:
            raise FileNotFoundError(start)
        meta = available_clock(start, tape, market, funds, draw[100])
        augmented = snapshot(start)
        stale_age = None
        if start == "2018-07-10":
            from us_risk.us_renewal_2018_gaps import july_boundary

            gap = july_boundary()
            assert len(gap) == 1 and gap.iloc[0].qu_cond == "R"
            time = pd.Timedelta(gap.iloc[0].time_m) + pd.Timedelta(
                int(gap.iloc[0].time_m_nano), unit="ns"
            )
            stale_age = (pd.Timedelta("15:45:00").value - time.value) / 1e9
            assert 60 < stale_age <= 65
        digest = file_receipts(start)
        for n in (50, 100):
            z, b, qty, info = source_book(start, n)
            ids = set(draw[n]) | set(funds.permno)
            sub = tape[tape.permno.isin(ids)]
            plus = augmented[augmented.permno.isin(ids)]
            info.update(
                strict_market_status=strict_status(z),
                older_fizz_age_sec=stale_age,
                fixed_option_quotes=(z.option_bid.notna() & z.option_ask.notna())
                .to_numpy()
                .sum(),
                option_slots=len(z.dates) * n,
                missing_history_names=(z.history_counts.iloc[:n] < 120).sum(),
                prior_status=prior.loc[(start, n), "status"],
                source_sha256=meta["sha256"],
                bundle_sha256=digest,
                regular_days=len(days) - 1,
                identity_failed_plain=int((~sub.verified_map).sum()),
                missing_quotes_plain=int(sub.mid.isna().sum()),
                class_usable=int(plus.class_source.sum()),
                missing_quotes=int(plus.mid.isna().sum()),
                max_age_sec=plus.loc[plus.mid.notna(), "age_sec"].max(),
                master_only_usable=int((~sub.strict_map & sub.mid.notna()).sum()),
                nonpositive_gamma=int(z.gamma.iloc[:-1].le(0).sum().sum()),
            )
            rows.append(info)
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "us_renewal_2018_coverage.csv", index=False)
    print(
        frame[["start", "names", "status", "stock_quotes", "etf_quotes"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("mode", choices=["acquire", "classes", "audit"])
    ap.add_argument("--dates", nargs="+", choices=planned(), default=planned())
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    args = ap.parse_args()
    if args.mode == "acquire":
        with ThreadPoolExecutor(args.workers) as exe:
            list(exe.map(obtain, args.dates))
    elif args.mode == "classes":
        with ThreadPoolExecutor(args.workers) as exe:
            list(exe.map(snapshot, args.dates))
    else:
        with patch(
            "us_option_pilot.connect", side_effect=AssertionError("offline audit")
        ):
            audit()
