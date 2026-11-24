"""Form exactly three stock-only audit books. Raw WRDS extracts remain private."""

from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from provider_audit import OUT
from size_execution import matched_groups
from split_policy import HERE
from us_option_pilot import cached, source_connection

ROOT = OUT / "china_early_clock"
STARTS = ("2010-03-01", "2010-09-01", "2011-03-01")
TABLE = "csmar_trade.trdnew_dalyr"


def audited_calls():
    root = HERE.parents[1] / "outputs/stocks/grid711/p3"
    result = []
    for folder, part in [
        ("final_pre313b", "h11"),
        ("final_pre313", "h12"),
        ("final_book292", "h1315"),
    ]:
        with (
            np.load(root / folder / f"arr_{part}.npz", allow_pickle=True) as a,
            np.load(root / folder / f"cal_{part}.npz") as c,
        ):
            dates = c["dm"][a["mask"] > 0]
            result.append(
                dict(
                    cohort=part,
                    contracts=a["mask"].shape[0],
                    first=int(dates.min()),
                    last=int(dates.max()),
                    distinct_scored_sessions=len(np.unique(dates)),
                )
            )
    return pd.DataFrame(result)


def read(day, tag, sql, params):
    return cached(tag, sql, params, ROOT / day)


@lru_cache(None)
def book(start):
    if start not in STARTS:
        raise ValueError(start)
    t = pd.Timestamp(start)
    cal = read(
        start,
        "days",
        f"""SELECT trddt FROM {TABLE} WHERE markettype IN (4,16)
        AND trddt BETWEEN %s AND %s AND filling='0' AND dnshrtrd>0 GROUP BY trddt ORDER BY trddt""",
        (
            str((t - pd.Timedelta(days=240)).date()),
            str((t + pd.Timedelta(days=28)).date()),
        ),
    )
    dates = pd.DatetimeIndex(pd.to_datetime(cal.trddt))
    pos = dates.get_loc(t)
    days = dates[pos - 120 : pos + 11]
    assert len(days) == 131 and days[120] == t
    hist = days[:121].strftime("%Y-%m-%d").tolist()
    # Aggregate the historical full market on the server, return one row per date-t issuer.
    aggregate = read(
        start,
        "formation",
        f"""WITH marks AS (
       SELECT stkcd,trddt,adjprcwd,dsmvtll,dnvaltrd,filling='0' AND dnshrtrd>0 AS active,
              lag(adjprcwd) OVER (PARTITION BY stkcd ORDER BY trddt) AS lag_close
       FROM {TABLE} WHERE markettype IN (4,16) AND trddt BETWEEN %s AND %s AND trddt::text=ANY(%s)
       ) SELECT stkcd,count(*) AS observations,count(*) FILTER (WHERE adjprcwd>0) AS positive,
           count(*) FILTER (WHERE active AND trddt>%s) AS active120,
           bool_or(active AND trddt=%s) AS active_now,
           stddev_samp(adjprcwd/nullif(lag_close,0)-1) AS sigma,
           count(*) FILTER (WHERE trddt>=%s AND dnvaltrd>=0) AS adv_obs,
           avg(dnvaltrd) FILTER (WHERE trddt>=%s AND dnvaltrd>=0) AS adv,
           max(dsmvtll) FILTER (WHERE trddt=%s) AS cap
       FROM marks GROUP BY stkcd HAVING max(trddt)=%s ORDER BY stkcd""",
        (hist[0], start, hist, hist[0], start, hist[-20], hist[-20], start, start),
    )
    aggregate["stkcd"] = aggregate.stkcd.astype(str).str.zfill(6)
    aggregate = aggregate.set_index("stkcd")
    assert (
        aggregate.index.is_unique and aggregate.index.str.match(r"^(00|30)\d{4}$").all()
    )
    active = aggregate.active_now.map({False: False, True: True, "f": False, "t": True})
    assert active.notna().all()
    elig = aggregate[
        aggregate.positive.eq(121)
        & aggregate.active120.ge(108)
        & active
        & aggregate.sigma.gt(1e-7)
        & aggregate.adv_obs.eq(20)
        & aggregate.adv.gt(0)
        & aggregate.cap.gt(0)
    ]
    picks = next(
        g[3]
        for g in matched_groups(elig.adv, elig.cap, t)
        if g[:3] == ("high", "large", 50)
    )
    assert len(set(picks)) == 50
    names = list(picks)
    bars = read(
        start,
        "market",
        f"""SELECT stkcd,trddt,markettype,filling,dnshrtrd,dnvaltrd,
       adjprcwd,clsprc,limitdown,limitup,dretwd,dretnd,dsmvtll FROM {TABLE}
       WHERE markettype IN (4,16) AND stkcd=ANY(%s) AND trddt BETWEEN %s AND %s AND trddt::text=ANY(%s)
       ORDER BY trddt,stkcd""",
        (names, hist[0], str(days[-1].date()), days.strftime("%Y-%m-%d").tolist()),
    )
    bars.stkcd = bars.stkcd.astype(str).str.zfill(6)
    bars.trddt = pd.to_datetime(bars.trddt)
    assert not bars.duplicated(["stkcd", "trddt"]).any()
    ev = read(
        start,
        "actions",
        """SELECT stkcd,disttyp,annodt,exdistdt,paydt,amount,roprc
         FROM csmar_trade.trdnew_cptl WHERE markettype IN (4,16) AND stkcd=ANY(%s)
         AND exdistdt BETWEEN %s AND %s ORDER BY exdistdt,stkcd,disttyp""",
        (names, start, str(days[-1].date())),
    )
    ev.stkcd = ev.stkcd.astype(str).str.zfill(6)
    end = str(days[-1].date())
    funds = read(
        start,
        "funds",
        """SELECT symbol, min(tradingdate) AS start,count(*) AS rows
        FROM csmar_funds.fund_mkt_quotation WHERE symbol=ANY(%s) AND tradingdate BETWEEN %s AND %s
        AND filling='0' AND volume>0 GROUP BY symbol""",
        (["159915", "510500"], hist[0], end),
    )
    return days, names, bars, ev, funds, aggregate, elig


def evidence():
    rows = []
    for start in STARTS:
        ds, names, b, ev, f, univ, eligible = book(start)
        t = pd.Timestamp(start)
        b = b[b.trddt.ge(t)].copy()
        live = b.filling.eq(0) & b.dnshrtrd.gt(0)
        marked = b.clsprc.gt(0)
        up = b.limitup.gt(0)
        down = b.limitdown.gt(0)
        r = dict(
            start=start,
            end=str(ds[-1].date()),
            history_first=str(ds[0].date()),
            listed_daily_rows=len(univ),
            eligible=len(eligible),
            fixed=50,
            roster_hash=sha256("\n".join(names).encode()).hexdigest(),
            issuer_dates=len(b),
            reported_close=int(marked.sum()),
            natural_live=int(live.sum()),
            joint_limits=int((up & down).sum()),
            buy_ok=int((live & up & b.clsprc.lt(b.limitup - 0.005 - 1e-9)).sum()),
            sell_ok=int((live & down & b.clsprc.gt(b.limitdown + 0.005 + 1e-9)).sum()),
            rights="|".join(
                f"{k}={v}" for k, v in ev.disttyp.value_counts().sort_index().items()
            ),
            fund_rows=int(f.rows.sum()),
        )
        (ROOT / start / "roster.json").write_text(json.dumps(names))
        rows.append(r)
    pd.DataFrame(rows).to_csv(HERE / "china_early_clock_books.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with source_connection():
        print(evidence().to_string(index=False))
