"""Independent same-clock cash-equity audit and causality tests at the day-ten boundary."""
from copy import copy
from functools import partial

import numpy as np
import pandas as pd

from china_portfolios.china_band_forward import evaluate, reader
from china_portfolios.china_band_forward_source import load
from china_market_data.china_forward_source_tape import frozen
from china_preclose_pilot import intraday_window
from delta_bands import DATA
from size_execution import FUNDS
from split_policy import CMS


def independent_clock():
    names={s for a in ("high","low") for h in ("large","small") for s in frozen(a,h,100)}
    root=CMS/"data/minute30_bs"
    available={p.stem:p for p in root.glob("*.csv") if p.stat().st_size>100}
    rows=[]
    for code in sorted(names&available.keys()):
        bs=pd.read_csv(available[code],parse_dates=["day"]).set_index("day")
        minute=reader(code)[1].set_index("timestamp")
        panel=bs.loc["2026-01-06":"2026-02-02",["close","volume"]].join(
            minute[["close","volume"]],rsuffix="_minute")
        for label,start,end in [("first10","2026-01-06","2026-01-19"),("last10","2026-01-20","2026-02-02")]:
            for time in ("14:30","15:00"):
                observations=panel.loc[start:end].at_time(time)
                valid=observations.volume.gt(0)&observations.volume_minute.gt(0)
                match=(observations.close-observations.close_minute).abs().lt(.005)
                rows.append(dict(symbol=code,period=label,clock=time,expected=10,positive_in_both=int(valid.sum()),
                                 same_price=int((valid&match).sum())))
    out=pd.DataFrame(rows)
    assert len(out)==28 and out.positive_in_both.eq(10).all() and out.same_price.eq(10).all()
    out.to_csv(DATA/"china_band_forward_clock_checks.csv",index=False)


def boundary_causality():
    e,c,p,src=load("low","small",100)
    original=pd.read_csv(DATA/"china_band_forward_tape.csv.gz").query(
        "horizon==20 and names==100 and adv_band=='low' and cap_band=='small'")
    records=[]
    for k in (10,11):
        pp=copy(p);day=p.dates[k]
        mult=pd.Series(np.linspace(.83,1.17,len(p.sigma)),index=p.members+FUNDS)
        pp.raw_prices=p.raw_prices.copy();pp.raw_prices[k:]*=mult.to_numpy()
        pp.buy=p.buy.copy();pp.buy[k:]=~p.buy[k:]
        pp.sell=p.sell.copy();pp.sell[k:]=~p.sell[k:]
        pp.adv=p.adv.copy();pp.adv[k:]*=4
        raw=src["panels"][6].copy();raw.loc[day:]*=mult
        carry=src["valuation_close"].copy();carry.loc[day:]*=mult
        def altered(code,last_trade=False):
            _,df=reader(code,last_trade)
            df=df.copy()
            df.loc[df.timestamp.ge(day+pd.Timedelta(hours=15)),"close"]*=mult[code]
            return code,df
        new_src=src|dict(panels={6:raw},valuation_close=carry,minute_reader=altered)
        tape=intraday_window(e,c,pp,new_src,True,partial(evaluate,source=new_src))
        for m,f in tape.groupby("method"):
            old=original.loc[original.method.eq(m)&original.k.le(k)].sort_values("k")
            fit=f.loc[f.k.le(k)].sort_values("k")
            np.testing.assert_array_equal(fit.submitted_lots_hash,old.submitted_lots_hash)
            np.testing.assert_array_equal(fit.gate,old.gate)
            records.append(dict(k=k,method=m,same_orders=len(fit),same_decision_states=len(fit)))
    pd.DataFrame(records).to_csv(DATA/"china_band_forward_causal_checks.csv",index=False)


if __name__=="__main__":
    independent_clock()
    boundary_causality()
