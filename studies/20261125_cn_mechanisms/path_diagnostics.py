"""Decompose real stock P&L by inherited versus newly changed shares; diagnose netting before trade."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_book_cases"))
import stock_paths as sp

SAMPLE = np.arange(0, 500, 100)
FIELDS = ("stock", "inherited", "changed", "reversal", "continuation", "other_new", "aligned_value",
          "reversal_value", "continuation_value")
REFERENCE = HERE.parent / "20261125_cn_book_cases"


def prices(z):
    close = pd.DataFrame(z.close.T)
    prior = close.ffill().shift(1).to_numpy().T
    following = close.bfill().shift(-1).to_numpy().T
    valid = np.isfinite(z.close) & (np.arange(z.close.shape[1]) < z.last[:, None]) & np.isfinite(following)
    move = np.where(valid, following - z.close, 0)
    signal = np.sign(z.mid - prior)
    return move, signal, prior


def split_inventory(held, daily, move, signal, price):
    gap = held - daily
    inherited = np.pad(gap[..., :-1], [(0, 0)]*(gap.ndim-1)+[(1, 0)])
    changed = gap - inherited
    cash = changed * move
    opposed = changed * signal < 0
    reversal = opposed & (signal * move < 0)
    continuation = opposed & (signal * move > 0)
    value = np.abs(changed) * np.nan_to_num(price)
    def total(x):
        return np.sum(x, axis=(-2,-1))
    return np.column_stack([total(gap*move),total(inherited*move),total(cash),
                            total(np.where(reversal,cash,0)),total(np.where(continuation,cash,0)),
                            total(np.where(reversal|continuation,0,cash)),total(np.where(opposed, value, 0)),
                            total(np.where(reversal,value,0)),total(np.where(continuation,value,0))])


def netting(z, ids, held, daily, prior, beta, refs):
    # Risks at 14:30 use the preliminary weekend band before the net trigger. Outcomes
    # use the position after actual close execution and the next market day's booked mark.
    T = min(z.dt-z.start, held.shape[-1]-1)
    old = held[..., :T-1]
    target = z.delta[ids, 1:T]
    width = z.width[ids, 1:T]
    mid = z.mid[ids, 1:T]
    valid = np.isfinite(target) & np.isfinite(z.close[ids, 1:T])
    opened = np.maximum.accumulate(held != 0, axis=-1)[...,:T-1]
    weekend = z.p.week[z.ii[1:T]]
    preliminary = np.where(opened, np.where(weekend, np.clip(old, target-width, target+width), old),target)
    e = np.where(valid, (target-preliminary)*mid,0.)
    beta_gap = e*beta[:,:,None]
    n = ids.shape[1]
    net = beta_gap.sum(axis=1)/n
    gross = abs(beta_gap).sum(axis=1)/n
    maximum = np.abs(e).max(axis=1)/n
    # Differences at t+1 use the last available marked close. A newly resumed stock can
    # recognise multiple days' movement; a still-suspended stock has no new booked mark.
    dx = np.nan_to_num(z.close[ids,2:T+1] - prior[ids,2:T+1])
    realised = ((held[...,1:T] - daily[...,1:T])*dx).sum(axis=1)*1e4/n
    assert np.isfinite(realised).all() and (gross+1e-12 >= abs(net)).all()
    case = refs[refs.month.eq(z.m)]
    for row in case.itertuples():
        if row.book_number-1 not in SAMPLE:
            continue
        day = z.p.dates[z.ii].get_loc(row.date)
        b = list(SAMPLE).index(row.book_number-1)
        np.testing.assert_allclose(net[b,day-1]*100,row.beta_net_pct,atol=1e-8)
    asof = np.tile(z.p.dates[z.ii[1:T]].values, len(ids))
    end = np.tile(z.p.dates[z.ii[2:T+1]].values, len(ids))
    return pd.DataFrame(dict(month=z.m, asof=asof, end=end, net_pct=net.ravel()*100, gross_pct=gross.ravel()*100,
                             max_name_pct=maximum.ravel()*100, next_bp=realised.ravel()))


def run():
    rows, diagnostic, cases = [], [], []
    refs = pd.read_csv(REFERENCE/"case_signals.csv",dtype={"code":str}).query("group=='lowvol'")
    panel = sp.load_panel()
    for m in panel.starts:
        if m == 201601:
            continue
        z = sp.cohorts.prepare(panel,m)
        q, _ = sp.standard(z)
        move, signal, prior = prices(z)
        risk_inputs = sp.risk_inputs(z,q[:,0],prior)
        with np.load(sp.OUT/f"{m}.npz") as ref:
            for g in sp.GROUPS:
                ids = z.books[g][SAMPLE]
                daily = q[ids,0]
                if g == "lowvol":
                    beta = sp.book_beta(z.hist,ids)
                    _, held = sp.risk_book(ids,beta,risk_inputs,z.p.week[z.ii],z.dt-z.start,True)
                    diagnostic.append(netting(z,ids,held,daily,prior,beta,refs))
                    # Evaluate the same indicators on both independently selected 27 case days.
                    for item in refs[refs.month.eq(m)].itertuples():
                        one = z.books[g][[item.book_number-1]]
                        b = sp.book_beta(z.hist,one)
                        _,h = sp.risk_book(one,b,risk_inputs,z.p.week[z.ii],z.dt-z.start,True)
                        one_df = netting(z,one,h,q[one,0],prior,b,refs.iloc[:0])
                        t = z.p.dates[z.ii].get_loc(item.date)-1
                        result = one_df.iloc[t].to_dict()
                        np.testing.assert_allclose(result["net_pct"],item.beta_net_pct,atol=1e-8)
                        cases.append(dict(**result,case=item.case,code=item.code,date=item.date,book_number=item.book_number))
                else:
                    held = q[ids,sp.assignments(z,g,ids)]
                values = split_inventory(held,daily,move[ids],signal[ids],z.close[ids])
                unit = 1e4 / ids.shape[1]
                values *= unit
                expected = ref[g][SAMPLE,:2].sum(axis=1)/(sp.N/unit)
                np.testing.assert_allclose(values[:,0],expected,rtol=0,atol=1e-7)
                np.testing.assert_allclose(values[:,0],values[:,1]+values[:,2],atol=1e-7,rtol=0)
                np.testing.assert_allclose(values[:,2],values[:,3:6].sum(axis=1),atol=1e-7,rtol=0)
                avg = values.mean(axis=0)
                rows.append(dict(group=g,month=m,**dict(zip(FIELDS,avg))))
    monthly = pd.DataFrame(rows)
    summary = monthly.groupby("group",sort=False)[list(FIELDS)].mean()
    summary["reversal_net_bp"] = summary.reversal+summary.continuation
    summary["reversal_net_positive_months"] = monthly.assign(net=monthly.reversal+monthly.continuation).groupby("group").net.agg(lambda x:(x>0).sum())
    summary["reversal_exposure_share"] = summary.reversal_value/(summary.reversal_value+summary.continuation_value)
    monthly.to_csv(HERE/"path_months.csv",index=False,float_format="%.8f",lineterminator="\n")
    summary.to_csv(HERE/"path_summary.csv",float_format="%.8f",lineterminator="\n")
    day = pd.concat(diagnostic, ignore_index=True)
    nrows=[]
    def record(name, f):
        v=f.next_bp.to_numpy()
        k=len(v)//20
        nrows.append(dict(segment=name, book_days=len(f),mean_abs_net_pct=f.net_pct.abs().mean(),mean_gross_pct=f.gross_pct.mean(),
                          min_gross_pct=f.gross_pct.min(), max_gross_pct=f.gross_pct.max(),mean_max_name_pct=f.max_name_pct.mean(),
                          next_mean_bp=v.mean(),next_sd_bp=v.std(),next_es_bp=np.sort(v)[:k].mean()))
    record("all",day)
    record("triggered",day[day.net_pct.abs()>1.5])
    for bound in (1.5,0.75):
        f=day[day.net_pct.abs()<=bound]
        record(f"net_le_{bound}",f)
        bins=pd.qcut(f.gross_pct,4,labels=False)
        for j in range(4):
            record(f"net_le_{bound}_gross_q{j+1}",f[bins==j])
        # Fix thresholds on early calendar dates and apply them without re-estimation
        # in the later period. Use the mark date to keep the training outcomes pre-2020.
        train = f[f.end < "2020-01-01"]
        later = f[f["asof"] >= "2021-01-01"]
        lo, hi = train.gross_pct.quantile([.25,.75])
        for label, select, cut in [("low",later.gross_pct <= lo,lo),("high",later.gross_pct >= hi,hi)]:
            record(f"post2020_net_le_{bound}_{label}",later[select])
            nrows[-1]["pre2020_cut_pct"] = cut
    pd.DataFrame(nrows).to_csv(HERE/"netting.csv",index=False,float_format="%.8f",lineterminator="\n")
    pd.DataFrame(cases).to_csv(HERE/"netting_cases.csv",index=False,float_format="%.8f",lineterminator="\n")


if __name__ == "__main__":
    set_num_threads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        run()
