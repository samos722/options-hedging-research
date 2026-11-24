"""Same opposite-order rule in the frozen four US 2022 styles, with independently sized fixed calls."""
from functools import lru_cache
from argparse import ArgumentParser
import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from paired_orders import us_policy
from split_policy import HERE
from us_portfolios.us_capacity_sizing import lots_for
from us_bands.us_guard_study import allocations,registered,risks
from us_joint_hedge import Market
from us_joint_run import replay
from us_option_pilot import cached
from us_market_data.us_style_data import CACHE,market_days,raw


@lru_cache(maxsize=1)
def prior_oi(start):
    pool,books,*_=raw(start)
    selected=pool.loc[sorted({int(i) for ids in books.values() if ids is not None for i in ids})]
    previous=market_days()[market_days().index(start)-1]
    records=cached("style_prior_oi",f"""SELECT optionid,secid,exdate,cp_flag,ss_flag,strike_price,
        contract_size,open_interest FROM optionm_all.opprcd{previous[:4]} WHERE date=%s AND optionid=ANY(%s)
        ORDER BY optionid""",(previous,selected.optionid.astype(int).tolist()),CACHE/start/"market")
    assert records.optionid.is_unique
    fields=records.set_index("optionid").reindex(selected.optionid)
    fields.index=selected.index
    same=(fields.secid.eq(selected.secid)&fields.exdate.eq(selected.exdate)&
          fields.strike_price.eq(selected.strike_price)&fields.cp_flag.eq("C")&
          fields.ss_flag.isin([0,"0"])&fields.contract_size.eq(100)&fields.open_interest.ge(0))
    return fields.open_interest.where(same)


@lru_cache(maxsize=1)
def older_returns(start):
    days=cached("calendar_180","SELECT date FROM crsp.dsi WHERE date BETWEEN %s AND %s ORDER BY date",
                ("2021-01-01","2022-12-31"),CACHE).date.tolist()
    assert [d for d in days if d>=market_days()[0]]==market_days()
    j=days.index(start)
    dates=days[j-179:j+1]
    _,books,_,_,funds,_,_=raw(start)
    ids=sorted({int(i) for fixed in books.values() if fixed is not None for i in fixed}|set(funds.permno.astype(int)))
    records=cached("risk_180","""SELECT permno,dlycaldt AS date,dlyprevdt,dlyret FROM crsp.dsf_v2
        WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s ORDER BY date,permno""",
        (ids,dates[0],start),CACHE/start/"market")
    previous=pd.Series(days[j-180:j],index=dates)
    observed=records.dlyprevdt.eq(records.date.map(previous))
    panel=records.assign(single=records.dlyret.where(observed)).pivot(index="date",columns="permno",values="single")
    panel=panel.reindex(index=dates)
    panel.index=pd.to_datetime(panel.index)
    return panel


def synchronize(start,data):
    assert data.regular_session.iloc[1:].all()
    panel=older_returns(start)
    funds=data.etf_permno.reindex(data.funds)
    r=panel.reindex(columns=data.names+list(funds)).rename(columns=dict(zip(funds,data.funds)))
    pd.testing.assert_frame_equal(r.reindex(data.history_returns.index),data.history_returns,check_names=False,
                                  check_dtype=False,atol=1e-12,rtol=1e-12)
    usable=r.where(np.isfinite(r)).dropna().tail(120)
    if len(usable)==120:
        if data.history_complete:
            np.testing.assert_array_equal(usable.index,data.history_returns.index)
        data.history_returns=usable
        data.history_complete=True
    return len(usable)


def main(extended=False):
    coverage,windows=[],[]
    for start,adv,cap,n,data in registered(2022,reconciled=True):
        meta=dict(start=start,adv_band=adv,cap_band=cap,names=n)
        if data is None:
            coverage.append(meta|dict(status="market_or_contract_unverified"))
            continue
        strict_fallback=not data.history_complete
        synchronized_days=synchronize(start,data) if extended else None
        fallback=not data.history_complete
        data.block_unknown_capacity=strict_fallback or getattr(data,"block_unknown_capacity",False)
        assert data.preclose_ready and data.etf_preclose_ready
        interest=prior_oi(start).reindex(data.names).to_numpy()
        types={size:(market.contracts[0],"formed") for size,market in allocations(data)}
        unit=100*data.stock_mid.iloc[0].to_numpy()
        types["oi_10pct"]=lots_for(unit,interest,.10)
        for size,(counts,status) in types.items():
            report=meta|dict(size_rule=size,status=status,fallback=fallback,
                             strict_fallback=strict_fallback,synchronized_days=synchronized_days)
            if counts is not None:
                report.update(known_prior_oi=int(np.isfinite(interest).sum()),
                              names_over_prior_oi=int((counts>interest).sum()),
                              names_over_tenth_prior_oi=int((counts>.10*interest).sum()))
            coverage.append(report)
            if counts is None:
                continue
            m=Market(data,initial_lots=counts,existing_mark=True)
            w,j,trace=replay(m,"preclose",debug=True,fallback=fallback,additional={"paired_orders":us_policy},
                             method_budgets={"daily":0,"paired_orders":0})
            w=w.merge(risks(m,j,trace),on="method",validate="one_to_one")
            pairs=j.groupby("method").pairs.sum() if "pairs" in j else pd.Series(dtype=float)
            windows.append(w.assign(**report,deferred_pairs=w.method.map(pairs).fillna(0)))
    w=pd.concat(windows,ignore_index=True)
    assert not w.duplicated(["start","adv_band","cap_band","names","size_rule","method"]).any()
    np.testing.assert_allclose(w.alt_pnl_bp-w.daily_pnl_bp,w.net_gain_bp,atol=1e-8)
    np.testing.assert_allclose(w[w.fallback].net_gain_bp,0.,atol=1e-8)
    prefix="us_paired_style_synchronized" if extended else "us_paired_style"
    if extended:
        old=pd.read_csv(HERE/"us_paired_style_windows.csv.gz")
        keys=["start","adv_band","cap_band","names","size_rule","method"]
        match=w.merge(old,on=keys,validate="one_to_one",suffixes=("_new","_old"))
        assert len(match)==len(w)==len(old)
        same=~match.fallback_old | match.fallback_new
        for field in ("daily_pnl_bp","alt_pnl_bp","tickets","common_relative","cost_saved_bp"):
            np.testing.assert_allclose(match.loc[same,field+"_new"],match.loc[same,field+"_old"],atol=1e-7)
        # Changing the risk estimator cannot change the independent daily benchmark.
        np.testing.assert_allclose(match.daily_pnl_bp_new,match.daily_pnl_bp_old,atol=1e-7)
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    rows=[]
    keys=["adv_band","cap_band","names","size_rule"]
    for key,g in w[w.method.eq("paired_orders")].groupby(keys):
        for sample,group in [("eligible",g),("full_history",g[~g.fallback])]:
            if group.empty:
                continue
            base,alt=top_mean(-np.stack([group.daily_pnl_bp,group.alt_pnl_bp]))
            rows.append(dict(zip(keys,key))|dict(sample=sample,windows=len(group),fallback=int(group.fallback.sum()),
                gain_bp=group.net_gain_bp.mean(),cost_saved_bp=group.cost_saved_bp.mean(),
                gross_bp=group.gross_holding_gain_bp.mean(),daily_es95_bp=base,alt_es95_bp=alt,
                es_change_bp=alt-base,daily_tickets=group.daily_tickets.mean(),alt_tickets=group.tickets.mean(),
                deferred_pairs=group.deferred_pairs.mean()))
    pd.DataFrame(rows).to_csv(HERE/f"{prefix}_summary.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--synchronized",action="store_true")
    main(parser.parse_args().synchronized)
