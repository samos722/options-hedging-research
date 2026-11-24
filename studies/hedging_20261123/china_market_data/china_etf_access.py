"""Identify realized fund P&L separately from the stock-policy response to ETF availability."""
import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_intraday_styles import KEY
from china_preclose_pilot import intraday_window
from conditional_tail_policy import Selector,top_mean
from size_execution import BP,CAPITALS,account,compare,prepared_books
from split_policy import HERE


def comparison(entry,cov,path,scenes,_,execution,taxes):
    capital=CAPITALS["fixed_total"]
    args=(path,capital,1,np.zeros((2,len(path.members))),"lag_limits_long")
    common=dict(sell_tax=taxes,execution=execution)
    ref,ordered=[],[]
    daily=account(*args,state_history=ref,**common)
    choose=Selector(cov,capital,scenes,ref,"local_guard_etf")
    with_fund=account(*args,joint_policy=choose,audit=ordered,**common)
    no_fund=Selector(cov,capital,scenes,ref,"local_guard_etf",allow_funds=False)
    stocks=account(*args,joint_policy=no_fund,**common)
    def fixed(k,T,spot,held,delta,capacity,adv,cash):
        return np.r_[ordered[k-1][0][:-2],0.,0.]
    fixed_audit=[]
    same_stocks=account(*args,joint_policy=fixed,audit=fixed_audit,**common)
    for (_,filled),(_,restricted) in zip(ordered,fixed_audit):
        np.testing.assert_array_equal(filled[:-2],restricted[:-2])
        assert np.all(restricted[-2:]==0)
    original=compare(daily,with_fund)
    direct=compare(same_stocks,with_fund)
    decisions=compare(stocks,same_stocks)
    total=compare(stocks,with_fund)
    for col in ["net_gain_bp","cost_saved_bp","D_bp","commission_saved_bp","spread_saved_bp","impact_saved_bp","funding_saved_bp"]:
        np.testing.assert_allclose(total[col],direct[col]+decisions[col],atol=1e-8)
    traded=sum(np.count_nonzero(abs(filled[-2:])>1e-14) for _,filled in ordered)
    if traded==0:
        np.testing.assert_allclose(direct["net_gain_bp"],0.,atol=1e-9)
    return dict(original_net_bp=original["net_gain_bp"],daily_loss_bp=-daily["net"]*BP,
        etf_loss_bp=-with_fund["net"]*BP,fixed_stock_loss_bp=-same_stocks["net"]*BP,stock_only_loss_bp=-stocks["net"]*BP,
        access_gain_bp=total["net_gain_bp"],access_saved_bp=total["cost_saved_bp"],etf_order_fills=traded,
        direct_etf_net_bp=direct["net_gain_bp"],direct_etf_gross_bp=-direct["D_bp"],
        direct_etf_saved_bp=direct["cost_saved_bp"],stock_decision_net_bp=decisions["net_gain_bp"])


def main():
    rows=[]
    cash=CashDistributions.load()
    for year in (2024,2025):
        original=pd.read_csv(HERE/f"china_intraday_styles_{year}_windows.csv.gz").query("method=='local_guard_etf'").set_index(KEY)
        source=inputs(year)
        for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=sorted(original.index.unique("signal")),**source):
            key=tuple(entry[f] for f in KEY)
            if key not in original.index:
                continue
            assert cash.reconcile(path)[0]=="complete"
            r=intraday_window(entry,cov,path,source,True,comparison)
            base=original.loc[key]
            np.testing.assert_allclose([r["original_net_bp"],r["daily_loss_bp"],r["etf_loss_bp"]],
                [base.net_gain_bp,base.daily_loss_bp,base.alt_loss_bp],atol=1e-8)
            rows.append(dict(zip(KEY,key))|dict(year=year)|r)
        print("Reconciled fixed books through",year,len(rows),flush=True)
    w=pd.DataFrame(rows)
    assert not w.duplicated(KEY).any()
    w.to_csv(HERE/"china_etf_access_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    labels=["names","adv_band","cap_band"]
    summaries=[]
    for period,data in [(str(y),g) for y,g in w.groupby("year")]+[("pooled",w)]:
        for key,g in data.groupby(labels):
            b,e,s,f=top_mean(g[["daily_loss_bp","etf_loss_bp","stock_only_loss_bp","fixed_stock_loss_bp"]].to_numpy().T)
            summaries.append(dict(zip(labels,key))|dict(period=period,windows=len(g),etf_active=(g.etf_order_fills>0).sum(),
                original_net_bp=g.original_net_bp.mean(),stock_only_net_bp=(g.daily_loss_bp-g.stock_only_loss_bp).mean(),
                access_gain_bp=g.access_gain_bp.mean(),direct_etf_net_bp=g.direct_etf_net_bp.mean(),
                stock_decision_net_bp=g.stock_decision_net_bp.mean(),original_es_diff_bp=e-b,
                stock_only_es_diff_bp=s-b,access_es_diff_bp=e-s,direct_etf_es_diff_bp=e-f))
    out=pd.DataFrame(summaries)
    out.to_csv(HERE/"china_etf_access_summary.csv",index=False)
    print(out.query("period=='pooled'").round(2).to_string(index=False))


if __name__=="__main__":
    main()
