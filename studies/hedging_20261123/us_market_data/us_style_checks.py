"""Validate each frozen sleeve, data panel and dated signal without computing P&L."""
import hashlib
import json

import numpy as np
import pandas as pd

from us_market_data.us_style_actions import spy_close
from us_market_data.us_style_data import TAPE, GROUPS, dates_for, load_reconciled, opening, raw, starts
from us_portfolios.us_joint_data_taq import read_snapshot
from us_option_pilot import IDENTIFIER_TYPES


def source_csv(root,name):
    data=root/(name+".csv")
    meta=json.loads((root/(name+".json")).read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest()==meta["sha256"]
    return pd.read_csv(data,dtype=IDENTIFIER_TYPES)


def verify_sources(start,tape,base=TAPE,market_data=None):
    """Independently reconstruct accepted prices and SIP ages from raw daily records."""
    from us_market_data.us_style_shared_taq import SHARED
    meta=json.loads((base/start/"preclose.json").read_text())
    joint=meta.get("source")=="style_and_industry_taq"
    source=(SHARED if joint else base)/start
    if joint:
        assert meta["source_sha256"]==json.loads((source/"preclose.json").read_text())["sha256"]
    root=source/"taq"
    if market_data is None:
        _,_,_,_,funds,dc,_=raw(start)
    else:
        funds,dc=market_data
    links=source_csv(root,"link")
    ambiguous=links.duplicated(["date","permno"],keep=False)
    links=links.assign(ambiguous=ambiguous).drop_duplicates(["date","permno"])
    ids=tape.permno.unique()
    for day,rows in tape.groupby("date"):
        tag=day.replace("-","")
        stocks=dc[dc.date.eq(day)].set_index("permno").reindex(ids)
        reference=source_csv(root,"master_"+tag)
        c8=reference.cusip.str[:8]
        reference=reference.assign(c8=c8,unique_mapping=~(c8.duplicated(keep=False)|reference.symbol_15.duplicated(keep=False)))
        m=reference.drop_duplicates("c8").set_index("c8").reindex(stocks.cusip)
        m.index=stocks.index
        link=links[links.date.eq(day)].set_index("permno").reindex(ids)
        eligible_stock=(m.unique_mapping.eq(True)&m.cusip.str.len().eq(9)&m.test_symbol_flag.eq("N")&
            m.symbol_15.eq(stocks.ticker)&m.cta_symbol.eq(stocks.ticker)&stocks.ticker.str.fullmatch("[A-Z]+")&
            ~stocks.cusip.duplicated(keep=False)&m.sec_type.eq(np.where(stocks.index.isin(funds.permno),"ETF","A")))
        valid_link=(link.ambiguous.eq(False)&link.sym_root.eq(m.symbol_15)&link.sym_suffix.fillna("").eq("")&
                    link.ncusip.eq(stocks.cusip)&link.ticker.eq(stocks.ticker))
        strict=eligible_stock&valid_link
        verified=eligible_stock&(valid_link|link.sym_root.isna())
        source_quote=source_csv(root,"nbbo_"+tag).set_index("sym_root")
        assert source_quote.index.is_unique
        q=source_quote.reindex(m.symbol_15)
        q.index=stocks.index
        midday=(q.bid+q.ask)/2
        age=(pd.Timedelta(hours=15,minutes=45)-pd.to_timedelta(q.time_m)).dt.total_seconds()-q.time_m_nano*1e-9
        valid=(verified&q.states.eq(1)&age.between(0,60)&q.qu_cond.eq("R")&
               q.nbbo_qu_cond.fillna("").isin(["","R","RR"])&q.ask.ge(q.bid)&q.bid.gt(0)&
               q.bid_size.gt(0)&q.ask_size.gt(0)&((q.ask-q.bid)/midday).le(.02))
        got=rows.set_index("permno").reindex(ids)
        absent=~pd.Index(ids).isin(rows.permno)
        assert stocks.loc[absent,"cusip"].isna().all()
        np.testing.assert_array_equal(got.verified_map.eq(True),verified)
        np.testing.assert_array_equal(got.strict_map.eq(True),strict)
        np.testing.assert_allclose(got.mid,midday.where(valid),equal_nan=True)
        np.testing.assert_allclose(got.loc[valid,"age_sec"],age[valid],atol=1e-10)


def main(selected=None):
    books=0
    updates=0
    for start in (starts() if selected is None else selected):
        pool=opening(start)
        valid=pool.dropna(subset=["adv","dlycap"]).sort_values("adv",kind="stable")
        blocks=[valid.iloc[rows].sort_values("dlycap",kind="stable") for rows in np.array_split(np.arange(len(valid)),10)]
        taken=set()
        tape=read_snapshot(start,TAPE)
        assert tape is not None and not tape.duplicated(["permno","date"]).any()
        assert tape.loc[tape.mid.notna(),"age_sec"].between(0,60).all()
        assert (tape.mid.isna()|tape.verified_map).all()
        verify_sources(start,tape)
        if start in starts()[5:8]:
            from us_portfolios.us_industry_study import TAPE as industry_tape, raw as industry_raw
            _,sector,control,_,_,funds,market,_=industry_raw(start)
            observed=read_snapshot(start,industry_tape)
            assert len(observed)==10*(len(sector)+len(control)+3)
            verify_sources(start,observed,industry_tape,(funds,market))
            old=tape.set_index(["date","permno"]).sort_index()
            new=observed.set_index(["date","permno"]).sort_index()
            shared=old.index.intersection(new.index)
            pd.testing.assert_frame_equal(old.loc[shared],new.loc[shared],check_dtype=False,atol=1e-10)
        for adv,cap in GROUPS:
            smaller=None
            for n in (50,100):
                z=load_reconciled(start,n,adv,cap)
                k=n//5
                for j in range(5):
                    block=blocks[j+(5 if adv=="high" else 0)]
                    half=len(block)//2
                    expected=block.index[-half:] if cap=="large" else block.index[:half]
                    actual=z.names[k*j:k*(j+1)]
                    assert len(set(actual))==k and set(actual).issubset(expected)
                if n==50:
                    smaller=z.names
                else:
                    assert smaller==[i for j in range(5) for i in z.names[20*j:20*j+10]]
                    assert not taken.intersection(z.names)
                    taken.update(z.names)
                assert z.optionid.is_unique and len(z.names)==n
                assert z.history_returns.shape==(120,n+2) and z.history_returns.columns.tolist()==z.names+z.funds
                assert z.preclose_ready and z.etf_preclose_ready and z.regular_session.all()
                assert z.history_returns.index[-1]==z.dates[0] and list(z.dates.strftime("%Y-%m-%d"))==dates_for(start)[0]
                first=pool.loc[z.names]
                np.testing.assert_allclose(first.dlyclose,z.stock_close.iloc[0])
                np.testing.assert_allclose(first.adv,z.history_dollar_volume.iloc[-20:,:n].mean(axis=0))
                np.testing.assert_allclose(first.best_bid,z.option_bid.iloc[0])
                np.testing.assert_allclose(first.best_offer,z.option_ask.iloc[0])
                np.testing.assert_allclose(first.delta,z.delta.iloc[0])
                np.testing.assert_allclose(first.strike_price/1000,z.strike_path.iloc[0])
                assert (z.expiry-z.dates[0]).dt.days.between(30,60).all()
                assert z.stock_preclose_mid.iloc[0].isna().all() and z.etf_preclose_mid.iloc[0].isna().all()
                base=z.delta.where(z.delta.ge(0)&z.delta.le(1)).ffill().shift()
                base.iloc[0]=z.delta.iloc[0]
                pd.testing.assert_frame_equal(base,z.signal_lag)
                old=z.delta.shift()
                gamma=z.gamma.shift()
                close=z.stock_close.shift()
                use=z.stock_preclose_mid.notna() & old.ge(0) & old.le(1) & gamma.ge(0) & np.isfinite(gamma) & close.gt(0)
                expected=(old+gamma*(z.stock_preclose_mid-close)).clip(0,1).where(use,base)
                pd.testing.assert_frame_equal(z.signal_preclose,expected)
                pd.testing.assert_frame_equal(z.preclose_used,use)
                if z.reconciled_ready:
                    assert np.isfinite(z.strike_path).all().all()
                    assert z.strike_path.gt(0).all().all()
                    assert (z.tradeable|z.crossed_marks.gt(0)).all().all()
                books+=1
                updates+=int(use.sum().sum())
    assert spy_close()["status"]=="latest_nbbo_crossed"
    print("Verified",books,"books; proxy updates across both nested sizes",updates)


if __name__=="__main__":
    main()
