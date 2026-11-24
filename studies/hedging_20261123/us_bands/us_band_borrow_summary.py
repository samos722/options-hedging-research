"""Within-year, co-dated comparisons of entire marked short-call seller books."""
import numpy as np
import pandas as pd

from delta_bands import DATA
from us_bands.us_band_borrow import CASES, PRIMARY, SPECS
from conditional_tail_policy import top_mean
from us_market_data.us_reentry_summary import calendar
from style_calendar_bounds import simultaneous

PAIRS=([(m,"daily") for m in SPECS]+[(m,"none") for m in SPECS if m!="none"]+
       [(m,"long") for m in SPECS if m not in ("long","none")])
KEY=["start","names"]


def main():
    w=pd.read_csv(DATA/"us_band_borrow_windows.csv.gz")
    j=pd.read_csv(DATA/"us_band_borrow_orders.csv.gz")
    summaries=[];bounds=[]
    for y,year in w.groupby("year"):
        co=[]
        for m,ref in PAIRS:
            a=year[year.method.eq(m)].set_index(KEY).sort_index()
            b=year[year.method.eq(ref)].set_index(KEY).sort_index()
            assert a.index.equals(b.index)
            h=pd.DataFrame(dict(alt_loss_bp=a.loss_bp,daily_loss_bp=b.loss_bp,net_gain_bp=a.pnl_bp-b.pnl_bp,
                etf_holding_gain_bp=a.etf_gross_bp-b.etf_gross_bp,stock_holding_gain_bp=a.stock_holding_bp-b.stock_holding_bp,
                cost_saved_bp=b.cost_bp-a.cost_bp,tickets_saved=b.trading_tickets-a.trading_tickets))
            np.testing.assert_allclose(h.net_gain_bp,h.stock_holding_gain_bp+h.etf_holding_gain_bp+h.cost_saved_bp,atol=1e-7,rtol=0)
            for c in ["spread","commission","slippage","funding","borrow"]:
                h["overlay_"+c+"_saved_bp"]=b["overlay_"+c+"_bp"]-a["overlay_"+c+"_bp"]
            h=h.reset_index().rename(columns={"start":"signal"}).assign(method=m,reference=ref)
            co.append(h)
            for n,g in h.groupby("names"):
                pos=a.xs(n,level="names");bench=b.xs(n,level="names")
                es0,es1=top_mean(g[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
                orders=j.query("year==@y and names==@n and method==@m")
                out=dict(year=y,names=n,method=m,reference=ref,windows=len(g),tail_mass=.05*len(g),
                    reference_es95_bp=es0,policy_es95_bp=es1,es_change_bp=es1-es0,mean_net_bp=g.net_gain_bp.mean(),
                    positive=int(g.net_gain_bp.gt(1e-8).sum()),worst_relative_bp=g.net_gain_bp.min(),
                    worst_absolute_bp=pos.loss_bp.max(),worst_loss_start=pos.loss_bp.idxmax(),
                    etf_tickets_total=int(pos.etf_tickets.sum()),etf_rejected=int(pos.etf_rejected.sum()),
                    short_calendar_days=int(pos.short_calendar_days.sum()),short_decisions=int(orders.short_mv_bp.gt(0).sum()),
                    attempted_supply_recall=int(orders.supply_forced_cover.sum()),
                    max_short_pct=orders.short_mv_bp.max()/100,max_collateral_pct=orders.collateral_bp.max()/100,
                    end_uncovered_books=int(pos.ending_etf_shares_abs.ne(0).sum()),
                    mean_signed_etf_dividend_bp=pos.etf_dividend_bp.mean(),
                    short_dividend_owed_bp_total=pos.short_dividend_owed_bp.sum(),
                    modeled_borrow_fee_bp=pos.overlay_borrow_bp.mean())
                for c in h:
                    if c.endswith("_saved_bp") or c.endswith("_holding_gain_bp") or c=="tickets_saved":out[c]=g[c].mean()
                for case in CASES:
                    field=case+"_worst_bp"
                    out[field]=pos[field].max()
                    out[case+"_excess_worst_bp"]=pos[field].max()-bench[field].max()
                summaries.append(out)
        co=pd.concat(co,ignore_index=True)
        inp=co[co.method.isin(PRIMARY)&co.reference.isin(["daily","none","long"])]
        # Primary three methods give six ordered contrasts against daily, none and long.
        assert inp.groupby(["names","method","reference"]).ngroups==12
        for block in (3,6):
            bounds.append(simultaneous(inp,pd.DataFrame({"signal":calendar(y)}),block,["names","method","reference"],
                                       require_joint_coverage=True).assign(year=y))
    pd.DataFrame(summaries).to_csv(DATA/"us_band_borrow_summary.csv",index=False)
    pd.concat(bounds).to_csv(DATA/"us_band_borrow_bounds.csv",index=False)


if __name__=="__main__":
    main()
