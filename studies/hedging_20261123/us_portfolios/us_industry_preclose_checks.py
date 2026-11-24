"""Independent input-first clock validation and paired ledger/output reconciliation."""
from argparse import ArgumentParser
import hashlib
import json

import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_industry_study import PAIRS, TAPE, instruments, raw
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_style_checks import verify_sources
from us_market_data.us_style_data import TAPE as STYLE, dates_for, starts


def provenance(start,days):
    counts=dict(shared_partition_days=0,previous_industry_days=0,incremental_days=0,reused_symbol_days=0,new_symbol_days=0)
    meta=json.loads((TAPE/start/"preclose.json").read_text())
    if meta.get("source")=="style_and_industry_taq":
        counts["shared_partition_days"]=len(days)
        return counts
    root=TAPE/start/"taq"
    for day in days:
        base="nbbo_"+day.replace("-","")
        entry=json.loads((root/(base+".json")).read_text())
        if entry.get("source")!="verified_style_plus_industry_remainder":
            counts["previous_industry_days"]+=1
            continue
        counts["incremental_days"]+=1
        counts["reused_symbol_days"]+=entry["reused_requested"]
        counts["new_symbol_days"]+=entry["remaining_requested"]
        prior=STYLE/start/"taq"/(base+".csv")
        extra=root/"remaining"/(base+".csv")
        assert entry["style_sha256"]==hashlib.sha256(prior.read_bytes()).hexdigest()
        assert entry["remaining_sha256"]==hashlib.sha256(extra.read_bytes()).hexdigest()
        n=pd.read_csv(extra).set_index("sym_root").sort_index()
        combined=pd.read_csv(root/(base+".csv")).set_index("sym_root").sort_index()
        old=pd.read_csv(prior).set_index("sym_root")
        use_old=combined.index.difference(n.index)
        assert len(use_old)==entry["reused_rows"] and len(n)==entry["remaining_rows"]
        pd.testing.assert_frame_equal(combined.loc[n.index],n,check_dtype=False,atol=1e-10)
        pd.testing.assert_frame_equal(combined.loc[use_old],old.loc[use_old],check_dtype=False,atol=1e-10)
    return counts


def inputs(selected=None,save=True):
    records=[]
    for start in (starts() if selected is None else selected):
        _,sector,control,_,_,funds,market,_=raw(start)
        q=read_snapshot(start,TAPE)
        assert q is not None, f"Incomplete 15:45 tape for {start}"
        verify_sources(start,q,TAPE,(funds,market))
        days=dates_for(start)[0][1:]
        assert sorted(q.date.unique())==days and q.loc[q.mid.notna(),"age_sec"].between(0,60).all()
        source=provenance(start,days)
        fundids=funds.set_index("ticker").permno
        for label,members in (("concentrated",sector),("matched",control)):
            d1,d2=[instruments(start,members,pair,"preclose") for pair in PAIRS]
            assert d1.preclose_ready and d2.preclose_ready
            assert list(d1.names)==list(d2.names)==list(members) and d1.regular_session.all()
            for f in ("stock_preclose_mid","preclose_used","signal_preclose","option_bid","option_ask","delta","gamma"):
                pd.testing.assert_frame_equal(getattr(d1,f),getattr(d2,f))
            last=d1.delta.where(d1.delta.ge(0)&d1.delta.le(1))
            fallback=last.ffill().shift()
            fallback.iloc[0]=d1.delta.iloc[0]
            pd.testing.assert_frame_equal(d1.signal_lag,fallback)
            old=last.shift()
            g=d1.gamma.shift()
            s0=d1.stock_close.shift()
            valid=d1.stock_preclose_mid.notna()&old.notna()&g.ge(0)&np.isfinite(g)&s0.gt(0)
            target=(old+g*(d1.stock_preclose_mid-s0)).clip(0,1).where(valid,fallback)
            pd.testing.assert_frame_equal(target,d1.signal_preclose)
            pd.testing.assert_frame_equal(valid,d1.preclose_used)
            rec=dict(start=start,book=label,names=len(members),expected_stock_days=len(days)*len(members),
                     valid_stock_1545=d1.stock_preclose_mid.count().sum(),actual_proxy_updates=valid.sum().sum(),
                     stock_source_max_age_sec=q.loc[q.permno.isin(members)&q.mid.notna(),"age_sec"].max(),
                     market_status="|".join(sorted({d1.market_status,d2.market_status})),
                     full_history=d1.history_complete and d2.history_complete,**source)
            for sym in ("SPY","QQQ","IGV"):
                panel=d2 if sym=="IGV" else d1
                mask=q.permno.eq(fundids[sym])&q.mid.notna()
                rec[sym.lower()+"_valid_days"]=int(mask.sum())
                rec[sym.lower()+"_max_age_sec"]=q.loc[mask,"age_sec"].max()
                assert int(mask.sum())==int(panel.etf_preclose_mid[sym].count())
            records.append(rec)
    df=pd.DataFrame(records)
    if save:
        df.to_csv(HERE/"us_industry_preclose_source_checks.csv",index=False)
    return df


def results():
    prior=pd.read_csv(HERE/"us_industry_coverage.csv")
    new=pd.read_csv(HERE/"us_industry_preclose_coverage.csv")
    keys=["start","book","names"]
    a,b=(x.set_index(keys).sort_index() for x in (prior,new))
    pd.testing.assert_frame_equal(a.drop(columns="clock"),b.drop(columns="clock"))
    assert a.clock.eq("prior").all() and b.clock.eq("preclose").all()
    keys+=["size_rule","method"]
    old=pd.read_csv(HERE/"us_industry_windows.csv.gz").set_index(keys).sort_index()
    w=pd.read_csv(HERE/"us_industry_preclose_windows.csv.gz").set_index(keys).sort_index()
    pd.testing.assert_index_equal(old.index,w.index)
    pd.testing.assert_series_equal(old.nominal_usd,w.nominal_usd)
    pd.testing.assert_series_equal(old.fallback,w.fallback)
    np.testing.assert_allclose(w.net_gain_bp,w.alt_pnl_bp-w.daily_pnl_bp,atol=1e-7)
    np.testing.assert_allclose(w.net_gain_bp,w.gross_holding_gain_bp+w.cost_saved_bp,atol=1e-7)
    np.testing.assert_allclose(w.loc[w.fallback,"net_gain_bp"],0,atol=1e-7)
    s=pd.read_csv(HERE/"us_industry_preclose_summary.csv")
    out=w.reset_index()
    for _,r in s.iterrows():
        g=out[out.book.eq(r.book)&out.method.eq(r.method)&out.names.eq(r.names)&out.size_rule.eq(r.size_rule)]
        if r["sample"]=="common_dates":
            both=set.intersection(*[set(v.start) for _,v in out.groupby("book")])
            g=g[g.start.isin(both)]
        np.testing.assert_allclose([r.windows,r.net_gain_bp,r.cost_saved_bp,r.absolute_worst_loss_bp,r.down_stress_loss_bp],
            [len(g),g.net_gain_bp.mean(),g.cost_saved_bp.mean(),-g.alt_pnl_bp.min(),g.market_down_iv_up.max()],atol=1e-7)
    impact=pd.read_csv(HERE/"us_industry_preclose_impact.csv.gz")
    zero=impact.loc[impact.eta.eq(0)].set_index(keys).sort_index()
    pd.testing.assert_index_equal(w.index,zero.index)
    for f in ("alt_pnl_bp","daily_pnl_bp","net_gain_bp"):
        np.testing.assert_allclose(w[f],zero[f],atol=1e-7)
    assert impact.verified.all() and len(impact)==3*len(w)
    # Historical static-beta fit and fixed initial-weight out-of-sample tracking have no clock input.
    p_basis=pd.read_csv(HERE/"us_industry_basis.csv").set_index(keys).sort_index()
    b_basis=pd.read_csv(HERE/"us_industry_preclose_basis.csv").set_index(keys).sort_index()
    invariant=["train_residual_sd_bp","train_unhedged_sd_bp","test_residual_rms_bp","spy_weight","second_weight"]
    pd.testing.assert_frame_equal(p_basis[invariant],b_basis[invariant],atol=1e-9)
    old_cap=pd.read_csv(HERE/"us_industry_capacity_prior_coverage.csv").drop(columns="clock")
    new_cap=pd.read_csv(HERE/"us_industry_capacity_preclose_coverage.csv").drop(columns="clock")
    pd.testing.assert_frame_equal(old_cap,new_cap)
    cap=pd.read_csv(HERE/"us_industry_capacity_preclose_windows.csv.gz")
    np.testing.assert_allclose(cap.net_gain_bp,cap.alt_pnl_bp-cap.daily_pnl_bp,atol=1e-7)
    assert not set.intersection(*[set(g.start) for _,g in cap.groupby("book")])
    print("Validated",len(w),"paired paths,",len(s),"summary rows,",len(impact),
          "impact paths,",len(b_basis),"basis rows and",len(cap),"capacity paths")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--results",action="store_true")
    args=parser.parse_args()
    if args.results:
        results()
    else:
        print(inputs().groupby("book")[["expected_stock_days","valid_stock_1545","actual_proxy_updates"]].sum())
