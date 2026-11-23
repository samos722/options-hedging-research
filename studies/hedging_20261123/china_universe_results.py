"""Pool frozen calendar cohorts only after coverage, source calendar and cash identities pass."""
import numpy as np
import pandas as pd

from china_transfer import summary
from split_policy import HERE

YEARS=range(2018,2026)
GROUP=["phase","adv_band","cap_band","names"]
KEY=GROUP+["signal"]


def aggregate():
    coverage=pd.concat([pd.read_csv(HERE/f"china_universe_{y}_coverage.csv") for y in YEARS],ignore_index=True)
    frames=[]
    for y in YEARS:
        if coverage.signal.str.startswith(str(y)).where(coverage.status.eq("complete"),False).any():
            frames.append(pd.read_csv(HERE/f"china_universe_{y}_windows.csv.gz"))
    w=pd.concat(frames,ignore_index=True)
    assert not coverage.duplicated(KEY).any() and not w.duplicated(KEY+["method"]).any()
    assert len(coverage)==171*8
    for phase,group in coverage.groupby("phase"):
        original=pd.read_csv(HERE/f"china_transfer_phase{phase}_windows.csv.gz")
        assert set(group.signal)==set(original.signal) and group.groupby("signal").size().eq(8).all()
    allowed=coverage.loc[coverage.status.eq("complete"),KEY]
    assert len(w)==4*len(allowed) and w.groupby(KEY).method.nunique().eq(4).all()
    assert len(w.merge(allowed,on=KEY,validate="many_to_one"))==len(w)
    for _,g in w.groupby(KEY):
        np.testing.assert_allclose(g.daily_loss_bp,g.daily_loss_bp.iloc[0],atol=1e-8)
    np.testing.assert_allclose(w.net_gain_bp,w.cost_saved_bp-w.D_bp,atol=1e-7)
    dates=coverage.groupby(GROUP,as_index=False).size().rename(columns={"size":"formed"})
    s=summary(w).merge(dates,on=GROUP,validate="many_to_one")
    s["coverage_fraction"]=s.windows/s.formed
    s["tail_mass"]=.05*s.windows
    # Mean unknown relative P&L on omitted windows that would reduce the whole-calendar mean to zero.
    missed=s.formed-s.windows
    s["missing_gain_for_zero_bp"]=(-s.windows*s.gain_bp/missed.where(missed.gt(0)))
    s.to_csv(HERE/"china_universe_summary.csv",index=False)
    coverage.groupby(GROUP+["status"],as_index=False).size().to_csv(HERE/"china_universe_coverage_summary.csv",index=False)
    prior=pd.concat([pd.read_csv(HERE/f"china_transfer_lot_cash{suffix}_windows.csv.gz") for suffix in ("","_paired")])
    match=w.merge(prior,on=KEY+["method"],suffixes=("_all","_711"),validate="one_to_one")
    pairs=[]
    from conditional_tail_policy import top_mean
    for key,g in match.groupby(GROUP+["method"]):
        a,b,da,db=top_mean(np.stack([g.alt_loss_bp_all,g.alt_loss_bp_711,g.daily_loss_bp_all,g.daily_loss_bp_711]))
        pairs.append(dict(zip(GROUP+["method"],key))|dict(windows=len(g),
            net_all=g.net_gain_bp_all.mean(),net_711=g.net_gain_bp_711.mean(),
            es_change_all=a-da,es_change_711=b-db))
    pd.DataFrame(pairs).to_csv(HERE/"china_universe_common_dates.csv",index=False)
    from order_walkforward import resamples
    group=w.query("adv_band=='low' and cap_band=='small' and names==100 and method=='paired_orders'").sort_values("signal")
    spans=group[["signal","terminal"]].to_numpy()
    assert np.all(spans[:-1,1]<=spans[1:,0])
    # Debit the candidate's terminal wealth; all orders and baseline prices are fixed.
    # At equal mass, an arbitrary nonnegative surcharge can put its entire budget in
    # the worst window. The finite-sample ES increase is exactly min(n, 1/p) times
    # its mean. Verify both extremes by rebuilding the terminal losses.
    fee_limits=[]
    for label, part in [("pooled",group),*group.groupby("phase")]:
        candidate=part.alt_loss_bp.to_numpy()
        benchmark=part.daily_loss_bp.to_numpy()
        benchmark_es,candidate_es=top_mean(np.stack([benchmark,candidate]))
        risk_headroom=benchmark_es-candidate_es
        net_gain=part.net_gain_bp.mean()
        k=min(len(part),20)
        feasible_at_zero=(risk_headroom>=0 and net_gain>0)
        worst=np.argmax(candidate)
        concentrated=candidate.copy()
        concentrated[worst]+=len(part)
        np.testing.assert_allclose(top_mean(concentrated)-top_mean(candidate),k)
        np.testing.assert_allclose(top_mean(candidate+1.)-top_mean(candidate),1.)
        fee_limits.append(dict(phase=label,windows=len(part),mean_net_bp=net_gain,
            es_headroom_bp=risk_headroom,
            constant_debit_limit_bp=min(net_gain,risk_headroom) if feasible_at_zero else np.nan,
            adversarial_mean_debit_limit_bp=min(net_gain,risk_headroom/k) if feasible_at_zero else np.nan))
    pd.DataFrame(fee_limits).to_csv(HERE/"china_universe_fee_limits.csv",index=False)
    sensitivity=[]
    for omit in [None,*YEARS]:
        sample=group if omit is None else group[~group.signal.str.startswith(str(omit))]
        daily,alt=sample.daily_loss_bp.to_numpy(),sample.alt_loss_bp.to_numpy()
        b,a=top_mean(np.stack([daily,alt]))
        ix=resamples(len(sample))
        gain_interval=np.quantile(sample.net_gain_bp.to_numpy()[ix].mean(axis=1),[.025,.975])
        es_interval=np.quantile(top_mean(alt[ix])-top_mean(daily[ix]),[.025,.975])
        sensitivity.append(dict(omitted_start_year="none" if omit is None else str(omit),windows=len(sample),
            gain_bp=sample.net_gain_bp.mean(),cost_saved_bp=sample.cost_saved_bp.mean(),
            gross_bp=-sample.D_bp.mean(),es_change_bp=a-b,daily_es95_bp=b,alt_es95_bp=a,
            gain_lo=gain_interval[0],gain_hi=gain_interval[1],es_lo=es_interval[0],es_hi=es_interval[1],
            daily_tickets=sample.daily_fills.mean(),alt_tickets=sample.alt_fills.mean()))
    pd.DataFrame(sensitivity).to_csv(HERE/"china_universe_paired_sensitivity.csv",index=False)
    return s


if __name__=="__main__":
    result=aggregate()
    print(result[result.method.isin(["paired_orders","local_guard_etf"])]
          [GROUP+["method","formed","windows","gain_bp","es_change_bp"]].round(2).to_string(index=False))
