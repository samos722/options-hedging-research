"""Joint date-block confidence limits for net P&L and absolute ES across portfolio styles."""
import numpy as np
import pandas as pd

from china_intraday_styles import GROUP,KEY
from conditional_tail_policy import top_mean
from split_policy import HERE


def ragged_es(loss):
    valid=np.isfinite(loss)
    counts=valid.sum(axis=1)
    if not counts.all():
        raise ValueError("Resample contains no valued window for a portfolio")
    ranked=np.sort(np.where(valid,loss,-np.inf),axis=1)[:,::-1]
    mass=counts*.05
    weights=np.clip(mass[:,None]-np.arange(loss.shape[1]),0,1)
    return (np.where(weights>0,ranked,0)*weights).sum(axis=1)/mass


def simultaneous(w,c,block,group_columns=GROUP,require_joint_coverage=False,*,strata_column=None):
    dates=np.array(sorted(c.signal.unique()))
    n=len(dates)
    rng=np.random.default_rng(23112026+block)
    if strata_column is None:
        starts=rng.integers(n,size=(10000,int(np.ceil(n/block))))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
    else:
        calendar = c[["signal", strata_column]].drop_duplicates().set_index("signal").reindex(dates)
        if calendar[strata_column].isna().any():
            raise ValueError("every scheduled date must belong to one stratum")
        indices = []
        for _, stratum in calendar.groupby(strata_column, sort=True):
            positions = np.flatnonzero(np.isin(dates, stratum.index))
            count = len(positions)
            starts = rng.integers(count, size=(10000, int(np.ceil(count/block))))
            local = ((starts[:, :, None] + np.arange(block)) % count).reshape(len(starts), -1)[:, :count]
            indices.append(positions[local])
        ix = np.concatenate(indices, axis=1)
        assert ix.shape == (10000, n)
    requested=len(ix)
    if require_joint_coverage:
        keep=np.ones(len(ix),dtype=bool)
        for _,group in w.groupby(group_columns):
            keep &= np.isin(dates,group.signal.unique())[ix].any(axis=1)
        ix=ix[keep]
        if len(ix)<2:
            raise ValueError("Too few draws with coverage for every comparison")
    rows,draws=[],[]
    for key,g in w.groupby(group_columns):
        g=g.set_index("signal").reindex(dates)
        base,alt=g.daily_loss_bp.to_numpy(),g.alt_loss_bp.to_numpy()
        gain=g.net_gain_bp.to_numpy()
        valid=np.isfinite(base)&np.isfinite(alt)
        assert np.array_equal(valid,np.isfinite(gain))
        es=top_mean(alt[valid])[0]-top_mean(base[valid])[0]
        b=ragged_es(alt[ix])-ragged_es(base[ix])
        a=np.nanmean(gain[ix],axis=1)
        est=np.nanmean(gain)
        rows.append(dict(zip(group_columns,key))|dict(windows=valid.sum(),calendar=n,tail_mass=.05*valid.sum(),
            net_gain_bp=est,es_change_bp=es,block=block,raw_net_lo=np.quantile(a,.05),raw_es_hi=np.quantile(b,.95)))
        if require_joint_coverage:
            rows[-1].update(bootstrap_requested=requested,bootstrap_retained=len(ix))
        # Invert the joint sampling pivot for a lower mean bound and an upper risk bound.
        draws.append(np.stack([a-est,es-b],axis=1))
    samples=np.concatenate(draws,axis=1)
    sd=samples.std(axis=0,ddof=1)
    centered=samples/np.where(sd>1e-10,sd,1.)
    centered[:,sd<=1e-10]=0.
    critical=np.quantile(np.max(centered,axis=1),.95)
    for j,row in enumerate(rows):
        row.update(joint_critical=critical,net_joint_lo=row["net_gain_bp"]-critical*sd[2*j],
                   es_joint_hi=row["es_change_bp"]+critical*sd[2*j+1],net_boot_se=sd[2*j],es_boot_se=sd[2*j+1])
        row["point_pass"]=row["net_gain_bp"]>1e-8 and row["es_change_bp"]<=1e-8
        row["joint_pass"]=row["net_joint_lo"]>1e-8 and row["es_joint_hi"]<=1e-8
    return pd.DataFrame(rows)


def main():
    years=(2024,2025)
    c=pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_coverage.csv") for y in years])
    w=pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_windows.csv.gz") for y in years])
    assert len(w.groupby(GROUP))==32 and not w.duplicated(KEY+["method"]).any()
    checked=pd.read_csv(HERE/"china_intraday_styles_pooled_summary.csv").set_index(GROUP)
    out=pd.concat([simultaneous(w,c,block) for block in (6,3)])
    for _,g in out.groupby("block"):
        g=g.set_index(GROUP).reindex(checked.index)
        np.testing.assert_allclose(g.es_change_bp,checked.es_change_bp,atol=1e-8)
        np.testing.assert_allclose(g.net_gain_bp,checked.net_gain_bp,atol=1e-8)
    out.to_csv(HERE/"style_calendar_bounds.csv",index=False)
    print(out.groupby("block")[["point_pass","joint_pass"]].sum().to_string())
    forward=[]
    first_2025=c.loc[c.year.eq(2025),"signal"].min()
    for key,g in w.groupby(GROUP[:-1]):
        earlier=g[g.year.eq(2024)&g.terminal.le(first_2025)]
        test=g[g.year.eq(2025)]
        def record(part,method):
            scores=part[part.method.eq(method)]
            b,a=top_mean(np.stack([scores.daily_loss_bp,scores.alt_loss_bp]))
            return dict(method=method,windows=len(scores),net_gain_bp=scores.net_gain_bp.mean(),
                es_change_bp=a-b,cost_saved_bp=scores.cost_saved_bp.mean(),tickets=scores.alt_fills.mean())
        ranking=pd.DataFrame([record(earlier,m) for m in sorted(g.method.unique())])
        feasible=ranking[ranking.net_gain_bp.gt(1e-8)&ranking.es_change_bp.le(1e-8)].sort_values(
            ["net_gain_bp","tickets","method"],ascending=[False,True,True])
        if feasible.empty:
            train=dict(method="daily",windows=earlier.signal.nunique(),net_gain_bp=0.,es_change_bp=0.)
            result=dict(windows=test.signal.nunique(),net_gain_bp=0.,es_change_bp=0.,cost_saved_bp=0.)
        else:
            train=feasible.iloc[0]
            result=record(test,train["method"])
        forward.append(dict(zip(GROUP[:-1],key))|dict(selected=train["method"],
            train_windows=train["windows"],train_net_gain_bp=train["net_gain_bp"],train_es_change_bp=train["es_change_bp"],
            test_windows=result["windows"],test_net_gain_bp=result["net_gain_bp"],test_es_change_bp=result["es_change_bp"],
            test_cost_saved_bp=result["cost_saved_bp"],outperformed_within_budget=(result["net_gain_bp"]>1e-8 and result["es_change_bp"]<=1e-8)))
    pd.DataFrame(forward).to_csv(HERE/"style_year_transfer.csv",index=False)


if __name__=="__main__":
    main()
