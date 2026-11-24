"""Read the three registered books. Dates/rows include the inception close and ten later closes."""

from functools import lru_cache
import json

import numpy as np
import pandas as pd

from china_market_data.china_early_clock import HERE, ROOT, STARTS, book
from china_market_data.china_early_clock_probe import HOST, checked


def _verified_file(path, meta):
    if not checked(path, meta):
        raise FileNotFoundError(path)
    return path


def _direct(symbol, date, close, full_halt):
    day = date.strftime("%Y%m%d")
    folder = ROOT / "clock" / day
    meta = dict(host=HOST, port=7709, code=symbol, day=day)
    mp = _verified_file(
        folder / (symbol + ".parquet"), meta | dict(endpoint="historical_minute_240")
    )
    tp = _verified_file(
        folder / (symbol + "_ticks.parquet"),
        meta | dict(endpoint="historical_transactions", limit=2000),
    )
    minute, ticks = (
        pd.read_parquet(mp, use_threads=False),
        pd.read_parquet(tp, use_threads=False),
    )
    receipt = json.loads(tp.with_suffix(".json").read_text())
    if full_halt:
        assert not ticks.vol.gt(0).any() and not minute.vol.gt(0).any(), (day, symbol)
        return close, "full_halt_carry", np.nan
    if len(minute) != 240 or not len(ticks):
        return np.nan, "direct_missing", np.nan
    if abs(minute.iloc[-1].price - close) >= 0.005:
        return np.nan, "close_disagrees", np.nan
    # Include a complete minute of executions. An earlier minute is allowed only
    # when every later, completed minute through 14:29 has zero reported volume.
    if not receipt["earliest"] or receipt["earliest"] >= "14:00":
        return np.nan, "truncated_trade_history", np.nan
    before = ticks[ticks.time.lt("14:30") & ticks.vol.gt(0)]
    if before.empty:
        return np.nan, "no_recent_print", np.nan
    last = before.iloc[-1]
    hour, minute_of_hour = map(int, last.time.split(":"))
    age = 14 * 60 + 29 - (hour * 60 + minute_of_hour)
    pos = 209 - age
    at = before[before.time.eq(last.time)]
    if not (
        abs(minute.price.iloc[pos] - last.price) < 0.005
        and at.vol.sum() == minute.vol.iloc[pos]
        and not minute.vol.iloc[pos + 1 : 210].gt(0).any()
    ):
        return np.nan, "minute_trade_disagrees", age
    return float(last.price), "direct_trade", age


def _checked_corporate(start, events):
    columns = ["symbol", "announcement", "record", "ex", "pay", "cash"]
    if start != "2011-03-01":
        assert events.empty
        return pd.DataFrame(columns=columns)
    assert len(events) == 1
    e = events.iloc[0]
    assert (e.stkcd, e.disttyp, str(e.annodt), str(e.paydt), str(e.exdistdt)) == (
        "002249",
        "CA",
        "20110223",
        "20110302",
        "2011-03-02",
    )
    _verified_file(
        ROOT / start / "issuer.pdf",
        dict(url="https://static.cninfo.com.cn/finalpage/2011-02-23/59032706.PDF"),
    )
    assert abs(e.amount - 0.28) < 1e-10
    # Dated original implementation notice, section 四; CNY gross per registered share.
    return pd.DataFrame(
        [
            [
                "002249",
                pd.Timestamp("2011-02-23"),
                pd.Timestamp("2011-03-01"),
                pd.Timestamp("2011-03-02"),
                pd.Timestamp("2011-03-02"),
                0.28,
            ]
        ],
        columns=columns,
    )


@lru_cache(None)
def strict(start):
    """Private source panels; unverified clocks on live issuers stay NaN.

    Return a dict of date-indexed pandas DataFrames, symbols in formation order.
    raw_close is actual traded statutory close; valuation_close includes certified
    unchanged full halts. buy/sell describe closing execution. known_halts and
    funding/rights processing must not be used for earlier-time selection.
    """
    start = str(pd.Timestamp(start).date())
    ds, members, bars, ev, funds, listing, _ = book(start)
    dates = ds[120:]

    def panel(col):
        return bars.pivot(index="trddt", columns="stkcd", values=col).reindex(
            index=ds, columns=members
        )

    trade = panel("filling").eq(0) & panel("dnshrtrd").gt(0)
    close = panel("clsprc")
    shares = panel("dnshrtrd")
    amount = panel("dnvaltrd")
    direction_up, direction_down = panel("limitup"), panel("limitdown")
    active = trade.loc[dates]
    assert (
        close.notna().all().all()
        and direction_up.loc[dates].gt(0).all().all()
        and direction_down.loc[dates].gt(0).all().all()
    )
    verified = ROOT / f"suspend_{dates[0].year}.parquet"
    susp = pd.read_parquet(_verified_file(verified, {}), use_threads=False)
    s = susp[susp.suspend_type.eq("S")].copy()
    s["day"] = pd.to_datetime(s.trade_date.astype(str))
    flagged = {(d, c[:6]) for d, c in zip(s.day, s.ts_code)}
    halt = (
        ~trade
        & panel("filling").eq(1)
        & shares.eq(0)
        & amount.eq(0)
        & close.eq(close.shift())
        & panel("dretwd").abs().lt(1e-8)
    ).loc[dates]
    for d, c in halt.stack().loc[lambda x: x].index:
        assert (d, c) in flagged
    assert (halt | active).all().all()
    marks = pd.DataFrame(np.nan, index=dates, columns=members)
    status = pd.DataFrame("", index=dates, columns=members)
    age = marks.copy()
    for d in dates:
        for c in members:
            marks.at[d, c], status.at[d, c], age.at[d, c] = _direct(
                c, d, close.at[d, c], halt.at[d, c]
            )

    hist = panel("adjprcwd").pct_change(fill_method=None)
    assert np.nanmax(np.abs(hist.iloc[1:] - panel("dretwd").iloc[1:])) < 2e-6
    assert hist.iloc[1:121].notna().all().all()
    cap = panel("dsmvtll").loc[dates]
    assert funds.empty and (cap > 0).all().all()
    market = ROOT / start / "exchange.raw"
    _verified_file(
        market,
        {
            "url": f"https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate={start}"
        },
    )
    official = json.loads(market.read_bytes())[0]["data"]
    byboard = {
        row["lbmc"].replace("&nbsp;", ""): int(row["zqsl"].replace(",", ""))
        for row in official
    }
    assert len(listing) == sum(byboard[k] for k in ("主板A股", "中小板", "创业板"))
    events = _checked_corporate(start, ev)
    cash = close.loc[dates] * 0.0
    for e in events.itertuples():
        cash.at[e.ex, e.symbol] += e.cash
    implied = (close.loc[dates] + cash) / close.shift().loc[dates] - 1
    assert np.max(np.abs(implied - panel("dretwd").loc[dates])) < 2e-6

    z = dict(
        dates=dates,
        members=members,
        raw_close=close.loc[dates].where(active),
        valuation_close=close.loc[dates],
        preclose=marks,
        preclose_tradable=status.eq("direct_trade"),
        clock_verified=marks.notna(),
        clock_status=status,
        clock_age_minutes=age,
        known_halts=halt,
        turnover=amount.loc[dates],
        share_volume=shares.loc[dates],
        adv=amount.rolling(20, min_periods=20).mean().loc[dates],
        buy=(trade & close.lt(direction_up - 0.005 - 1e-9)).loc[dates],
        sell=(trade & close.gt(direction_down + 0.005 + 1e-9)).loc[dates],
        limit_up=direction_up.loc[dates],
        limit_down=direction_down.loc[dates],
        events=events,
        history_returns=hist.iloc[1:121],
        sigma=hist.iloc[1:121].std(),
        daily_returns=hist.loc[dates],
        market_cap_thousands=cap,
        strict_complete=bool(marks.notna().all().all()),
    )
    return z


@lru_cache(None)
def load(start):
    """Complete source API. Partial native archive labels are separate from the verified clock."""
    from china_market_data.china_early_clock_support import (
        alternatives,
        market_range,
        independent_actions,
    )

    start = str(pd.Timestamp(start).date())
    z = strict(start)
    independent_actions(start, z["members"], z["dates"][-1])
    lo, hi = market_range(start)
    active = ~z["known_halts"]
    spots = z["raw_close"]
    assert (
        ((lo.gt(0) & lo.le(spots + 0.00001) & hi.ge(spots - 0.00001)) | ~active)
        .all()
        .all()
    )
    assert (
        (
            (z["preclose"].ge(lo - 0.00001) & z["preclose"].le(hi + 0.00001))
            | ~z["preclose_tradable"]
        )
        .all()
        .all()
    )
    missing = ~z["clock_verified"]
    alt = alternatives(start, missing, spots, lo, hi)
    assert (alt["alternate_previous"].notna() & alt["alternate_at"].notna()).equals(
        missing
    )
    assert (alt["alternate_same_day_close_matches"].eq(1) == missing).all().all()
    return (
        z
        | dict(
            missing_clock=missing, day_low=lo.where(active), day_high=hi.where(active)
        )
        | alt
    )


def coverage():
    rows = []
    for start in STARTS:
        z = load(start)
        status = z["clock_status"]
        r = dict(
            start=start,
            expected=status.size,
            certified_halts=int(z["known_halts"].sum().sum()),
            verified_with_halts=int(z["clock_verified"].sum().sum()),
            complete_live_names=int(z["clock_verified"].all().sum()),
            missing_names="|".join(status.columns[~z["clock_verified"].all()]),
            strict_complete=z["strict_complete"],
        )
        missing = z["missing_clock"]
        q = z["alternate_vendor"]
        r.update(
            missing_with_legal_low_high=int(
                (missing & z["day_low"].gt(0) & z["day_high"].ge(z["day_low"]))
                .sum()
                .sum()
            ),
            adjacent_unadjusted=int(
                q.apply(lambda col: col.str.startswith("neigezhu")).sum().sum()
            ),
            adjacent_adjusted=int(
                q.apply(lambda col: col.str.startswith("q1232990")).sum().sum()
            ),
            adjacent_two_labels=int(
                (z["alternate_previous"].notna() & z["alternate_at"].notna())
                .sum()
                .sum()
            ),
            adjacent_two_positive_volume=int(
                (z["alternate_previous_volume"].gt(0) & z["alternate_at_volume"].gt(0))
                .sum()
                .sum()
            ),
            adjacent_close_reconciled=int(
                z["alternate_same_day_close_matches"].eq(1).sum().sum()
            ),
            historical_returns=int(z["history_returns"].notna().sum().sum()),
            adv_eval=int(z["adv"].notna().sum().sum()),
            max_print_minutes_before_1429=int(z["clock_age_minutes"].max().max()),
        )
        r.update(status.stack().value_counts().to_dict())
        rows.append(r)
    return pd.DataFrame(rows).fillna(0)


if __name__ == "__main__":
    out = coverage()
    print(out.to_string(index=False))
    out.to_csv(HERE / "china_early_clock_coverage.csv", index=False)
