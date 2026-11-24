"""Run the registered source-only checks and write book-level coverage."""
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from china_market_data.china_independent_source import ASSETS,BASE,CACHE,CALENDAR,HERE,NAMES,FUNDS,TICK,OFFICIAL,bound_days,events,fetch,load,reader,sector,tables
from china_market_data.china_independent_source_docs import PUBLIC,clean,day_list,prose
from china_preclose_pilot import intraday_window


@lru_cache(None)
def notices():
    fund=fetch("fund_510500_july.html","https://vip.stock.finance.sina.com.cn/fund/go.php/vAkFundInfo_JJGKXX/q/5355354.phtml")
    text=clean(BeautifulSoup(fund.read_bytes(),"html.parser").get_text())
    assert {"2026-07-08","2026-07-14","2026-07-15","2026-07-20"}<=set(day_list(text)) and "1.4900" in text
    for url,tokens in {
        "https://static.cninfo.com.cn/finalpage/2026-04-29/1225239125.PDF":["2026年4月29日","停牌一天","4月30日","开市起复牌"],
        "https://static.cninfo.com.cn/finalpage/2026-02-06/1224969514.PDF":["2026年2月6日","开市","停牌"],
        "https://static.cninfo.com.cn/finalpage/2026-02-14/1224982016.PDF":["2026年2月24日","开市起复牌"]
    }.items():
        text=prose(url)
        assert all(s in text for s in tokens)
    return True


def checks():
    assert notices()
    t=tables()
    bars={s:reader(s)[1].set_index("timestamp") for s in ASSETS}
    rows=[]
    assets_hash=sha256("\n".join(ASSETS).encode()).hexdigest()
    for start in CALENDAR[:-1]:
        e,c,p,s=load(start);ds=s["dates"]
        prior=t["raw"].index[t["raw"].index<=start][-120:]
        days=prior.union(ds)
        def matrix(field,minutes):
            idx=days+pd.Timedelta(minutes=minutes)
            return pd.DataFrame({a:b[field].reindex(idx).to_numpy() for a,b in bars.items()},index=days)
        pre,volume,last=matrix("close",870),matrix("volume",870),matrix("close",900)
        equal=(last-t["raw"].reindex(days)).abs().lt(TICK/2)
        historical=(equal.loc[prior[:-1]].all(axis=1)&pre.loc[prior[:-1]].gt(0).all(axis=1)).sum()
        halt=s["known_halts"]
        # On a full-day halt, only the existing stock position can be valued.
        assert ((equal.loc[ds]|halt).all().all() and not (halt&volume.loc[ds].gt(0)).any().any())
        assert (s["buy"]&halt).sum().sum()==0 and (s["sell"]&halt).sum().sum()==0
        assert s["industry"].notna().all() and len(s["events"])==len(s["actions"])
        # The independently printed theoretical ex reference can differ from the
        # gross shareholder amount when treasury shares do not participate. Only
        # declared cash goes to the investor. Recognize unexplained reset separately.
        prev=t["legal"].shift().loc[ds]
        shift=(prev/s["reference"]-1).abs().gt(.000001)
        resets={(a,d) for a in ASSETS for d in ds[shift[a]]}
        k=s["actions"].copy()
        dated_events={(r.symbol,r.ex) for r in events(bound_days()).itertuples()}
        assert resets<=dated_events,sorted(resets-dated_events)
        direct=volume.loc[ds[1:],NAMES].gt(0)
        recover=0;ages=[]
        for name in NAMES:
            lack=ds[1:][~direct[name]&~halt.loc[ds[1:],name]]
            if not len(lack):continue
            inside=reader(name,True)[1].copy()
            inside.index=inside.timestamp.dt.normalize()
            for day in lack:
                if day in inside.index:
                    record=inside.loc[day];age=(day+pd.Timedelta(minutes=870)-record.timestamp)/pd.Timedelta(minutes=1)
                    assert record.volume>0 and 0<age<=30
                    recover+=1;ages.append(int(age))
        hcount=int(halt.loc[ds[1:],NAMES].sum().sum())
        missing=500-int(direct.to_numpy().sum())-recover-hcount
        if p is not None:
            def capture(entry,cov,path,scenes,next_signal,execution,rate):
                return len(scenes),len(scenes[0].price1) if hasattr(scenes[0],"price1") else next_signal.shape[0]
            observed=intraday_window(e,c,p,s,last_trade=True,evaluator=capture)
            assert observed==(9,historical),observed
        rows.append(e|dict(official_industries=s["industry"].nunique(),roster_sha256=assets_hash,hist_scenarios=historical,
            verified_stock_auctions=int(equal.loc[ds,NAMES].sum().sum()),halt_stock_dates=int(halt.sum().sum()),
            verified_etf_auctions=int(equal.loc[ds,FUNDS].sum().sum()),positive_stock_1430=int(direct.sum().sum()),restored= recover,
            max_minutes=max(ages,default=0),unresolved_stock_signals=missing,positive_fund_1430=int(volume.loc[ds[1:],FUNDS].gt(0).sum().sum()),
            cash_stock=int((k.symbol.isin(NAMES)&k.cash.gt(0)).sum()),cash_etf=int(k.symbol.isin(FUNDS).sum()),share_events=int(k.bonus.gt(0).sum()),
            halted_decisions=hcount,blocked_buy=int((~s["buy"].loc[ds[1:],NAMES]).sum().sum()),blocked_sell=int((~s["sell"].loc[ds[1:],NAMES]).sum().sum())))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"china_independent_source_coverage.csv",index=False)
    return out


if __name__=="__main__":
    print(checks()[["signal","status","hist_scenarios","positive_stock_1430","restored","halted_decisions"]].to_string(index=False))
