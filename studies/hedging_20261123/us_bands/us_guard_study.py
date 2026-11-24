"""Freeze portfolio composition and compare whole-share controls on the same US tape."""
from argparse import ArgumentParser
from time import sleep

import numpy as np
import pandas as pd

from split_policy import HERE
from us_bands.us_guard_optimizer import RULES, SHOCK
from us_portfolios.us_joint_data_close import close_quotes
from us_joint_hedge import BP, Market
from us_portfolios.us_joint_reconciled import reconcile
from us_joint_run import Account, replay
from us_portfolios.us_joint_stress import CASES, shock

METHODS = dict.fromkeys(["daily","joint",*RULES],0)
INDEX = ["year","adv_band","cap_band","names","size_rule"]
SIZES = ("one_contract","fixed_total","per_name")


def allocations(data):
    base = Market(data)
    yield "one_contract",base
    cache = {}
    for rule, dollars in [("fixed_total",5e6/base.n),("per_name",100e3)]:
        lots = np.maximum(1,np.floor(dollars/(100*base.mid[0,:base.n])+.5))
        key = tuple(lots)
        if key not in cache:
            cache[key] = Market(data,initial_lots=lots)
        yield rule,cache[key]


def risks(m, journal, trace):
    methods = journal.method.unique()
    filled = {key: Account(m).held for key in methods}
    orders = {(k,method):order for k,method,order in trace}
    h = journal.set_index(["k","method"]).wealth_bp
    init = Account(m).pnl*BP/m.net_notional
    worst = {key:dict.fromkeys(CASES+("common_relative",),0.) for key in methods}
    # Stressed P&L is signed, so start absolute-loss maxima at minus infinity.
    for r in worst.values():
        r.update(dict.fromkeys(CASES,-np.inf))
    for k in range(len(m.dates)-1):
        for method in methods:
            if k:
                filled[method] = filled[method]*m.splits[k] + orders[k,method]*m.tradeable[k]
        base = h.loc[k,"daily"] if k else init
        for case in CASES:
            move, option = shock(m,k,case)
            for method in methods:
                wealth = h.loc[k,method] if k else init
                stress_gain = (filled[method]@move-option)*BP/m.net_notional
                worst[method][case]=max(worst[method][case],-wealth-stress_gain)
                if case=="market_up_iv_up":
                    gap = float((filled[method]-filled["daily"])@m.mid[k])*BP/m.net_notional
                    cap = max(0., base-wealth+SHOCK*abs(gap))
                    worst[method]["common_relative"] = max(worst[method]["common_relative"],cap)
    return pd.DataFrame(worst).T.rename_axis("method").reset_index()


def run_one(m, fallback):
    w,j,trace = replay(m,"preclose",debug=True,fallback=fallback,additional=RULES,method_budgets=METHODS)
    w = w.merge(risks(m,j,trace),on="method",validate="one_to_one")
    for col in ["relaxed_objective_gap_bp","relaxation_breach_bp","exact_combined_breach_bp","forecast_common_adverse_bp"]:
        if col not in j:
            j[col]=np.nan
    active = j[j.stock.ne("full") | j.forecast_common_adverse_bp.notna()]
    for name in ["relaxed_objective_gap_bp","relaxation_breach_bp","exact_combined_breach_bp"]:
        w[name] = w.method.map(active.groupby("method")[name].mean())
    w["lp_orders"] = w.method.map(j.stock.eq("quantity_lp").groupby(j.method).sum())
    weights = m.contracts[0]*m.mid[0,:m.n]*100/m.net_notional
    w["effective_names"]=1/(weights@weights)
    w["initial_contracts"]=m.contracts[0].sum()
    return w


def summarize(w):
    rows = []
    for key, g in w.groupby(INDEX+["method"]):
        r = dict(zip(INDEX+["method"],key))
        for label,x in [("eligible",g),("full_history",g[~g.fallback])]:
            if x.empty:
                continue
            worst = -x.alt_pnl_bp.min()
            base = -x.daily_pnl_bp.min()
            v = dict(**r,sample=label,windows=len(x),fallback_windows=int(x.fallback.sum()),
                     positive=int((x.net_gain_bp>1e-7).sum()),negative=int((x.net_gain_bp < -1e-7).sum()),
                     net_gain_bp=x.net_gain_bp.mean(),cost_saved_bp=x.cost_saved_bp.mean(),
                     gross_gain_bp=x.gross_holding_gain_bp.mean(),worst_daily_loss_bp=base,
                     worst_loss_bp=worst,worst_loss_change_bp=worst-base,
                     worst_relative_bp=x.net_gain_bp.min(),tracking_rms_bp=np.sqrt((x.gross_holding_gain_bp**2).mean()),
                     infeasible_share=x.infeasible.sum()/x.decisions.sum() if x.decisions.sum() else np.nan)
            for col in ["daily_tickets","tickets","etf_tickets","daily_avg_debt_pct","alt_avg_debt_pct",
                        "daily_peak_debt_pct","alt_peak_debt_pct","stock_gain_bp","etf_gain_bp",
                        "equity_spread_saved_bp","commission_saved_bp","slippage_saved_bp","funding_saved_bp",
                        "relaxed_objective_gap_bp","exact_combined_breach_bp","lp_orders","effective_names","nominal_usd"]:
                v[col]=x[col].mean()
            for col in CASES+("common_relative",):
                v[col+"_worst_bp"]=x[col].max()
            rows.append(v)
    out=pd.DataFrame(rows)
    for col in CASES:
        b=out[out.method.eq("daily")].set_index(INDEX+["sample"])[col+"_worst_bp"]
        out[col+"_change_bp"]=out[col+"_worst_bp"]-out.set_index(INDEX+["sample"]).index.map(b)
    return out


def registered(year, reconciled=False, wait_for_tape=False):
    if year==2024:
        from us_portfolios.us_joint_data import starts
        proof=close_quotes()
        for start in starts():
            for n in (50,100):
                data, _=reconcile(start,n,proof)
                yield start,"mixed","mixed",n,data
    else:
        from us_market_data.us_style_data import GROUPS,TAPE,load,load_reconciled,starts
        for start in starts():
            if wait_for_tape:
                manifest=TAPE/start/"preclose.json"
                if not manifest.exists():
                    print("Awaiting the verified 15:45 tape for",start,flush=True)
                while not manifest.exists():
                    sleep(10)
            print("Replaying",start,flush=True)
            for adv,cap in GROUPS:
                for n in (50,100):
                    if reconciled:
                        data=load_reconciled(start,n,adv,cap)
                        valid=data.reconciled_ready
                    else:
                        data=load(start,n,adv,cap)
                        valid=data.market_status=="complete"
                    if not valid:
                        data=None
                    yield start,adv,cap,n,data


def main(year, reconciled=False, wait_for_tape=False):
    if year==2024 and reconciled:
        raise ValueError("2024 uses the previously reconciled universe by default")
    prefix=f"us_guard_{year}" + ("_adjusted" if reconciled else "")
    rows,coverage=[],[]
    for start,adv,cap,n,data in registered(year,reconciled,wait_for_tape):
        meta=dict(year=year,start=start,adv_band=adv,cap_band=cap,names=n)
        if data is None:
            coverage.append(dict(**meta,status="market_or_contract_unverified"))
            continue
        if not (data.preclose_ready and data.etf_preclose_ready):
            raise RuntimeError(f"Pending TAQ batch on {start}")
        fallback=not data.history_complete
        if fallback:
            data.block_unknown_capacity=True
        coverage.append(dict(**meta,status="daily_fallback" if fallback else "complete",
                             notes="|".join(getattr(data,"reconciled_notes",[]))))
        for rule,m in allocations(data):
            result=run_one(m,fallback)
            rows.append(result.assign(**meta,size_rule=rule,fallback=fallback))
    w=pd.concat(rows,ignore_index=True)
    assert not w.duplicated(INDEX+["start","method"]).any()
    assert w.loc[w.fallback,"net_gain_bp"].abs().max()<1e-7 or not w.fallback.any()
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    s=summarize(w)
    s.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    cols=["adv_band","cap_band","names","method","windows","net_gain_bp","cost_saved_bp",
          "worst_loss_change_bp","market_down_iv_up_change_bp","common_relative_worst_bp"]
    print(s.query("size_rule=='one_contract' and adv_band in ['mixed','high'] and cap_band in ['mixed','large'] and sample=='eligible'")[cols].round(2).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("year",type=int,choices=[2022,2024])
    parser.add_argument("--reconciled",action="store_true")
    parser.add_argument("--wait-for-tape",action="store_true")
    args=parser.parse_args()
    main(args.year,args.reconciled,args.wait_for_tape)
