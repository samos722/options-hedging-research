"""One batch near-close TAQ check for the known 2019-08-12 crossed CRSP quotes. No orders or P&L."""

import numpy as np
import pandas as pd

from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import raw
from us_option_pilot import cached
from us_market_data.us_preclose import LINK

START, DAY = "2019-08-07", "2019-08-12"
ROOT = CACHE / "2019" / "special_close_20190812"


def checks():
    _, draw, _, _, _, market, _ = raw(START)
    cr = market.loc[
        market.date.eq(DAY) & market.permno.isin(draw[100]) & market.dlybid.gt(market.dlyask)
    ].copy()
    cr = cr.sort_values("permno").set_index("permno")
    assert len(cr) == 33 and cr.ticker.is_unique and cr.cusip.is_unique
    ids = cr.index.astype(int).tolist()
    symbols = sorted(cr.ticker.tolist())
    master = cached(
        "master",
        """SELECT symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag
        FROM taqm_2019.mastm_20190812 WHERE left(cusip,8)=ANY(%s) OR symbol_15=ANY(%s) ORDER BY symbol_15""",
        (cr.cusip.to_list(), symbols),
        ROOT,
    )
    links = cached("link", LINK, (DAY, DAY, ids), ROOT)
    qt = cached(
        "last_clock_states",
        """WITH recent AS (
        SELECT sym_root,time_m,time_m_nano,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
          trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
          dense_rank() OVER (PARTITION BY sym_root ORDER BY time_m DESC,time_m_nano DESC NULLS FIRST) AS r
        FROM taqm_2019.complete_nbbo_20190812 WHERE sym_root=ANY(%s) AND sym_suffix IS NULL AND
          time_m>='15:59:00' AND (time_m<'16:00:00' OR (time_m='16:00:00' AND time_m_nano=0)))
        SELECT sym_root,max(time_m) time_m,max(time_m_nano) time_m_nano,min(best_bid) bid,min(best_ask) ask,
          min(best_bidsizeshares) bid_size,min(best_asksizeshares) ask_size,min(qu_cond) qu_cond,
          min(nbbo_qu_cond) nbbo_qu_cond,count(*) records,count(distinct row(best_bid,best_ask,
          best_bidsizeshares,best_asksizeshares,qu_cond,nbbo_qu_cond,qu_source,natbbo_ind)) states
        FROM recent WHERE r=1 GROUP BY sym_root ORDER BY sym_root""",
        (symbols,),
        ROOT,
        timeout_seconds=300,
    ).set_index("sym_root")
    out = []
    for i, stock in cr.iterrows():
        t = stock.ticker
        reference = master.loc[master.cusip.str[:8].eq(stock.cusip) | master.symbol_15.eq(t)]
        found = links.loc[links.permno.eq(i)]
        matched = (
            len(reference) == 1
            and reference.cusip.str.len().eq(9).all()
            and reference.cusip.str[:8].eq(stock.cusip).all()
            and reference.symbol_15.eq(t).all()
            and reference.cta_symbol.eq(t).all()
            and reference.sec_type.eq("A").all()
            and reference.test_symbol_flag.eq("N").all()
        )
        linked = found.empty or (
            len(found) == 1
            and found.ticker.eq(t).all()
            and found.sym_root.eq(t).all()
            and found.sym_suffix.isna().all()
            and found.ncusip.eq(stock.cusip).all()
        )
        row = dict(
            permno=i,
            ticker=t,
            mapped=matched and linked,
            usable=False,
            cross_match=False,
            bid=np.nan,
            ask=np.nan,
            age_sec=np.nan,
            regular=False,
            unique_state=False,
        )
        if row["mapped"] and t in qt.index:
            q = qt.loc[t]
            at = pd.Timestamp(DAY + " " + q.time_m) + pd.to_timedelta(q.time_m_nano, unit="ns")
            age = (pd.Timestamp(DAY + " 16:00:00") - at).value / 1e9
            regular = q.qu_cond == "R" and (pd.isna(q.nbbo_qu_cond) or q.nbbo_qu_cond in ("R", "RR"))
            valid = (
                regular
                and q.states == 1
                and 0 <= age <= 60
                and q.bid_size > 0
                and q.ask_size > 0
                and q.bid > 0
                and q.ask > 0
            )
            row.update(
                bid=q.bid,
                ask=q.ask,
                age_sec=age,
                regular=regular,
                unique_state=q.states == 1,
                usable=valid and q.ask >= q.bid and 2 * (q.ask - q.bid) / (q.ask + q.bid) <= 0.02,
                cross_match=valid
                and q.ask < q.bid
                and np.isclose(q.ask, stock.dlyask, atol=1e-8, rtol=0)
                and np.isclose(q.bid, stock.dlybid, atol=1e-8, rtol=0),
            )
        out.append(row)
    return pd.DataFrame(out).set_index("permno")


def apply(z, report):
    assert z.start == START
    day = pd.Timestamp(DAY)
    affected = report.loc[report.index.isin(z.names)].copy()
    assert len(affected) == z.issue_counts["stock_quote_activity"]
    independently_verified = (
        (z.stock_close.loc[day, affected.index] - z.om_stock_close.loc[day, affected.index])
        .abs()
        .le(0.01000001)
    )
    affected["blocked_with_mark"] = (
        affected.cross_match & independently_verified & z.stock_close.loc[day, affected.index].gt(0)
    )
    affected["unresolved"] = ~(affected.blocked_with_mark | affected.usable)
    if affected.unresolved.any():
        return affected
    bids = pd.concat([z.stock_bid, z.etf_bid], axis=1).copy()
    asks = pd.concat([z.stock_ask, z.etf_ask], axis=1).copy()
    originally_bad = asks.lt(bids)
    assert originally_bad.to_numpy().sum() == len(affected)
    blocked = pd.DataFrame(False, index=bids.index, columns=bids.columns)
    for i, r in affected.iterrows():
        assert originally_bad.at[day, i] and z.stock_volume.at[day, i] > 0
        if r.usable:
            bids.at[day, i], asks.at[day, i] = r.bid, r.ask
        else:
            blocked.at[day, i] = True
    mids = (asks + bids) / 2
    for i in affected.index[affected.blocked_with_mark]:
        mids.at[day, i] = z.stock_close.at[day, i]
    z.stock_bid, z.stock_ask, z.stock_mid = bids[z.names], asks[z.names], mids[z.names]
    z.tradeable = ~blocked
    z.crossed_marks = mids.where(blocked, 0.0)
    z.half_forecast = ((asks - bids) / (asks + bids)).where(~blocked).ffill()
    assert z.half_forecast.ge(0).all().all()
    z.issue_counts["stock_quote_activity"] = 0
    for label in ("market_status", "status"):
        setattr(
            z,
            label,
            "|".join(s for s in getattr(z, label).split("|") if s != "stock_quote_activity") or "complete",
        )
    return affected


if __name__ == "__main__":
    from us_market_data.us_long_validation import load

    proof = checks()
    for size in (50, 100):
        panel, _ = load(START, size)
        selected = apply(panel, proof)
        print(size, selected[["usable", "blocked_with_mark", "unresolved"]].sum().to_dict())
