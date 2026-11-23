"""Carry identical portfolio risk logic into A-share ledgers with dated seller taxes."""
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np
import pandas as pd

from conditional_tail_policy import RATE,replay,scenarios,top_mean
from order_walkforward import resamples
from size_execution import CAPITALS,prepared_books
from split_policy import HERE

METHODS=["mean_etf","local_guard_etf","zero_drift_etf"]
CUTOFF="2018-12-13"


def summary(w):
    rows=[]
    for key,g in w.groupby(["phase","adv_band","cap_band","names","method"]):
        g=g.sort_values("signal")
        base,alt=g.daily_loss_bp.to_numpy(),g.alt_loss_bp.to_numpy()
        gain=g.net_gain_bp.to_numpy()
        np.testing.assert_allclose(gain,base-alt,atol=1e-7)
        sample=resamples(len(g))
        lo,hi=np.quantile(gain[sample].mean(axis=1),[.025,.975])
        elo,ehi=np.quantile(top_mean(alt[sample])-top_mean(base[sample]),[.025,.975])
        a,b=top_mean(np.stack([base,alt]))
        rows.append(dict(zip(["phase","adv_band","cap_band","names","method"],key))|dict(windows=len(g),
            gain_bp=gain.mean(),saved_bp=g.cost_saved_bp.mean(),stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
            gross_bp=-g.D_bp.mean(),base_es95_bp=a,alt_es95_bp=b,es_change_bp=b-a,
            gain_lo=lo,gain_hi=hi,es_lo=elo,es_hi=ehi,positive=int((gain>1e-7).sum()),
            daily_tickets=g.daily_fills.mean(),alt_tickets=g.alt_fills.mean(),
            infeasible_share=g.infeasible.sum()/g.decisions.sum()))
    return pd.DataFrame(rows)


def main(phase):
    rows=[]
    for entry,cov,path in prepared_books(phase=phase):
        if path is None or entry["signal"]<CUTOFF:
            continue
        dates=pd.Timestamp(entry["signal"])+pd.to_timedelta(np.r_[0,np.cumsum(path.calendar_days)],unit="D")
        rate=np.where(dates>=pd.Timestamp("2023-08-28"),.0005,.001)
        n=entry["names"]; original=scenarios(path)
        predicted=[replace(s,sell_tax=np.r_[np.full(n,rate[k]),0.,0.],
                   first_rate=RATE*path.calendar_days[k],second_rate=RATE*path.calendar_days[k+1])
                   for k,s in enumerate(original)]
        for r in replay(cov,path,CAPITALS["fixed_total"],METHODS,scenes=predicted,sell_tax=rate):
            r.setdefault("stamp_tax_saved_bp",0.)
            rows.append(entry|r|dict(phase=phase,terminal=dates[-1].date().isoformat()))
    w=pd.DataFrame(rows)
    prefix=f"china_transfer_phase{phase}"
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    s=summary(w)
    s.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    print(s.query("adv_band=='high' and cap_band=='large'")[["phase","names","method","windows","gain_bp","saved_bp","es_change_bp","gain_lo","gain_hi","es_lo","es_hi"]].round(2).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("phase",type=int,choices=[0,10])
    args=parser.parse_args()
    main(args.phase)
