"""Compare four fixed hedges month by month and re-rank complete books within each year."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "20261124_cn_friday_limit_retry"
sys.path.insert(0,str(HERE.parent))
previous = import_module(FULL.name+".score")
CACHE = HERE.parents[1] / "outputs" / HERE.name
NAMES = ("daily","old","full","edge")
COUNTS = ["blocked_fridays","blocked_again","catchup_fills","cancelled","expired"]
TICKET = ["date","limit","event","delta_signal","close","daily_shares","old_shares","edge_shares",
          "half_width","lower_edge","edge_order_shares","full_shares"]


def summary(books):
    row = previous.metrics(books,NAMES)
    for key in NAMES[1:]:
        row[key+"_pass"] = row[key+"_gain"]>=0 and row[key+"_tail_gain"]>0
    return row


def verify_controls(df,name):
    ref = pd.read_csv(FULL/(name+".csv"))
    cols = [c for c in df if c.startswith(("old_","daily_","full_")) and not c.endswith("_pass")]
    keys = [c for c in ("issued","year","books","tail_books") if c in df]
    np.testing.assert_array_equal(df[keys],ref[keys])
    np.testing.assert_allclose(df[cols],ref[[c.replace("full_","retry_") for c in cols]],rtol=0,atol=1e-8)
    np.testing.assert_allclose(df.stock_change+df.funding_change+df.savings_change,df.mean_change,rtol=0,atol=1e-8)


def score(check):
    months = [int(p.strftime("%Y%m")) for p in pd.period_range("2013-01","2025-11",freq="M")]
    assert sorted(int(p.stem) for p in CACHE.glob("??????.npz")) == months
    rows, pools = [], {}
    for m in months:
        with np.load(CACHE/f"{m}.npz") as z:
            books = z["books"]
            assert books.shape==(500,4,3) and np.isfinite(books).all()
            pools.setdefault(m//100,[]).append(books)
            row = dict(issued=m,**summary(books))
            row.update(zip(previous.ATTR,z["attribution"],strict=True))
            row.update(zip(COUNTS,z["counts"],strict=True))
            row["no_shortfall"],row["rounded_to_zero"] = z["cancel_reasons"]
            assert row["blocked_fridays"]==row["catchup_fills"]+row["cancelled"]+row["expired"]
            assert row["cancelled"]==row["no_shortfall"]+row["rounded_to_zero"]
            rows.append(row)
            if m==202308:
                ticket = pd.DataFrame(z["ticket"],columns=TICKET)
                ticket[["date","limit","event"]]=ticket[["date","limit","event"]].astype(int)
                previous.save(ticket,"ticket_300641",check,HERE)
    monthly = pd.DataFrame(rows)
    annual = pd.DataFrame([dict(year=y,**summary(np.concatenate(parts))) for y,parts in pools.items()])
    annual = annual.join(monthly.groupby(monthly.issued//100)[previous.ATTR].mean(),on="year")
    pooled = pd.DataFrame([summary(np.concatenate([b for parts in pools.values() for b in parts]))])
    pooled[previous.ATTR] = monthly[previous.ATTR].mean().to_numpy()[None,:]
    for df,name in ((monthly,"monthly"),(annual,"annual"),(pooled,"pooled")):
        verify_controls(df,name)
        previous.save(df,name,check,HERE)
    was_bad = monthly.old_tail_gain<=0
    now_bad = monthly.edge_tail_gain<=0
    print(monthly.loc[was_bad|now_bad|~monthly.edge_pass,["issued","edge_gain","old_tail_gain","full_tail_gain","edge_tail_gain","edge_saved"]].round(4).to_string(index=False))
    print("Recovered, newly lost, monthly joint passes, annual joint passes:",(was_bad&~now_bad).sum(),(~was_bad&now_bad).sum(),monthly.edge_pass.sum(),annual.edge_pass.sum())
    print(annual[["year","edge_gain","edge_tail_gain","edge_saved"]].round(3).to_string(index=False))
    print(pooled.T.to_string(header=False))
    print(monthly[COUNTS+["no_shortfall","rounded_to_zero"]].sum().to_string())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    score(parser.parse_args().check)
