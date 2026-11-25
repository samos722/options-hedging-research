"""Score the three policies from their own book distributions at each requested horizon."""
import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/"outputs"/HERE.name
PREVIOUS = HERE.parent/"20261124_cn_low_turnover_monthly"
TOL = 1e-8
ATTR = ["stock_change","funding_change","extra_shares_pnl","fewer_shares_pnl"]


def metrics(books, names=("daily","old","retry")):
    pnl, fee, linear = books.transpose(2,0,1)
    n = len(books)//20
    tail = np.partition(pnl,n-1,axis=0)[:n].mean(axis=0)
    mean = pnl.mean(axis=0)
    row = dict(books=len(books), tail_books=n, daily_mean=mean[0], daily_tail=tail[0])
    for i,name in enumerate(names):
        row[name+"_cost"] = fee[:,i].mean()
        row[name+"_linear_cost"] = linear[:,i].mean()
        if i==0:
            continue
        saved = (fee[:,0]-fee[:,i]).mean()
        saved_linear = (linear[:,0]-linear[:,i]).mean()
        gain = (pnl[:,i]-pnl[:,0]).mean()
        row.update({name+"_mean":mean[i], name+"_tail":tail[i], name+"_gain":gain,
                    name+"_tail_gain":tail[i]-tail[0], name+"_saved":saved, name+"_saved_linear":saved_linear,
                    name+"_saved_impact":saved-saved_linear, name+"_pre_cost_gain":gain-saved})
    candidate = names[-1]
    row["mean_change"] = row[candidate+"_gain"]-row["old_gain"]
    row["tail_change"] = row[candidate+"_tail_gain"]-row["old_tail_gain"]
    row["savings_change"] = row[candidate+"_saved"]-row["old_saved"]
    return row


def save(df, name, check, folder=HERE):
    data = df.to_csv(index=False,float_format="%.9f",lineterminator="\n")
    if check:
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(data)),pd.read_csv(folder/f"{name}.csv"),rtol=0,atol=TOL)
    else:
        (folder/f"{name}.csv").write_text(data,encoding="utf-8",newline="\n")


def score(check):
    months = [int(p.strftime("%Y%m")) for p in pd.period_range("2013-01","2025-11",freq="M")]
    assert sorted(int(p.stem) for p in CACHE.glob("??????.npz"))==months
    rows, pools, years = [], {}, []
    for month in months:
        with np.load(CACHE/f"{month}.npz") as z:
            books = z["books"]
            assert books.shape==(500,3,3)
            pools.setdefault(month//100,[]).append(books)
            counts = z["counts"]
            assert counts[0]==counts[2:].sum()
            rows.append(dict(issued=month, **metrics(books), **dict(zip(ATTR,z["attribution"],strict=True)), **dict(zip(
                ["blocked_fridays","blocked_again","catchup_fills","cancelled","expired"],map(int,counts),strict=True))))
            if month==202308:
                ticket = pd.DataFrame(z["ticket"],columns=["date","limit","event","delta_signal","close","daily_shares","old_shares","retry_shares"])
                ticket[["date","limit","event"]] = ticket[["date","limit","event"]].astype(int)
                save(ticket,"ticket_300641",check)
    table = pd.DataFrame(rows)
    ref = pd.read_csv(PREVIOUS/"monthly.csv")
    np.testing.assert_array_equal(table.issued,ref.issued)
    np.testing.assert_allclose(table[["old_gain","old_tail_gain","old_saved","daily_mean","daily_tail"]],
                              ref[["mean_gain","tail_gain","saved","daily_mean","daily_tail"]],rtol=0,atol=TOL)
    for y, blocks in pools.items():
        years.append(dict(year=y,**metrics(np.concatenate(blocks))))
    annual = pd.DataFrame(years)
    summary = pd.DataFrame([metrics(np.concatenate([b for blocks in pools.values() for b in blocks]))])
    annual = annual.join(table.groupby(table.issued//100)[ATTR].mean(),on="year")
    summary[ATTR] = table[ATTR].mean().to_numpy()[None,:]
    for df in (table,annual,summary):
        np.testing.assert_allclose(df.stock_change+df.funding_change+df.savings_change,df.mean_change,atol=TOL,rtol=0)
    save(table,"monthly",check)
    save(annual,"annual",check)
    save(summary,"pooled",check)
    orig_bad = table.old_tail_gain<=0
    print(table.loc[orig_bad|(table.retry_tail_gain<=0)|(table.retry_gain<0),
                    ["issued","old_gain","retry_gain","old_tail_gain","retry_tail_gain","retry_saved"]].round(4).to_string(index=False))
    for desc,sub in [("other",table[~orig_bad]),("all",table)]:
        print(desc,len(sub))
        for col in ("mean_change","tail_change","savings_change"):
            s = sub[col]
            print(col,"down/flat/up",sum(s < -TOL),sum(abs(s)<=TOL),sum(s>TOL),"mean",s.mean(),
                  "worst",sub.loc[s.idxmin(),"issued"],s.min(),"highest",sub.loc[s.idxmax(),"issued"],s.max())
    print("pooled",summary.T.to_string(header=False))
    print("counts",table[["blocked_fridays","blocked_again","catchup_fills","cancelled","expired"]].sum().to_dict())
    print("annual",annual[["year","retry_gain","retry_tail_gain","retry_saved"]].round(3).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    score(p.parse_args().check)
