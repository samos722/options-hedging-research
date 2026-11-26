"""Rank existing stock-only settings in the repaired book caches and the 30-period grid."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
LIB = STUDIES / "20261124_cn_full_library"
GRID = STUDIES / "20261125_cn_random100_grid"
sys.path.insert(0, str(STUDIES / "20261125_cn_factor_fix"))
from diff25 import folder, months, place

UNIT = 30_000.


def tail(values):
    count = len(values) // 20
    assert count * 20 == len(values)
    return np.partition(values, count - 1, axis=0)[:count].mean(axis=0)


def main():
    cat = pd.read_csv(LIB / "catalog.csv")
    name, stage = cat.rule, cat.stage
    stock_only = ((stage.eq(20) & ~name.str.startswith("ETF")) |
                  (stage.eq(21) & name.str.contains("_none_")) |
                  (stage.eq(22) & name.str.endswith("-none")))
    cat = cat[stock_only]
    columns = cat.set_index(["stage", "rule"]).sid.to_dict()
    stages = [(20, "20261124_cn_963_intraday/" + store) for store in ("books_final","risk","retry")]
    stages += [(k, folder(k,"r100")) for k in (21,22)]
    yr = []
    for year in range(2013,2026):
        base = None
        for stage,store in stages:
            blocks = []
            for m in months(year):
                with np.load(place(store,m)) as f:
                    names = f["names"].tolist()
                    ix = [j for j,k in enumerate(names) if (stage,k) in columns]
                    blocks.append(f["r100"][:, ix, :2])
            v = np.concatenate(blocks)
            ids = [columns[stage,names[j]] for j in ix]
            if base is None:
                base = v[:,ids.index("R20-311")]
            avg = v.mean(axis=0)
            bottom = tail(v[:,:,0])
            yr.append(pd.DataFrame(dict(year=year,books=len(v),sid=ids,
                       gain=(avg[:,0]-base[:,0].mean())/UNIT,
                       fee=(base[:,1].mean()-avg[:,1])/UNIT,
                       margin=(bottom-tail(base[:,0]))/UNIT)))
    annual = pd.concat(yr,ignore_index=True)
    assert len(annual)==len(cat)*13 and not annual.duplicated(["year","sid"]).any()
    data = []
    for sid, v in annual.groupby("sid"):
        # Strict inequality, four-column baseline computed on a separately laid-out array.
        if sid=="R20-311":
            v=v.assign(gain=0.,margin=0.,fee=0.)
        data.append(dict(sid=sid,source="library",gain_bp=np.average(v.gain,weights=v.books),
                         saved_bp=np.average(v.fee,weights=v.books),joint_years=((v.gain>=0)&(v.margin>0)).sum(),
                         min_margin_bp=v.margin.min()))
    grid=pd.read_csv(GRID/"grid_summary.csv").query("etf==0")
    for r in grid.itertuples():
        if pd.notna(r.original_ids):
            for sid in r.original_ids.split("/"):
                old=next(a for a in data if a["sid"]==sid)
                np.testing.assert_allclose([old["gain_bp"],old["saved_bp"],old["joint_years"],old["min_margin_bp"]],
                                           [r.net,r.fee,r.dual_years,r.min_margin],atol=2e-7,rtol=0)
            continue
        data.append(dict(sid=f"29/{r.period}/WW{r.ww}",source="grid",gain_bp=r.net,saved_bp=r.fee,
                         joint_years=r.dual_years,min_margin_bp=r.min_margin))
    ranked=pd.DataFrame(data).sort_values(["gain_bp","sid"],ascending=[False,True])
    ranked.to_csv(HERE/"stock_only.csv",index=False,float_format="%.8f",lineterminator="\n")
    passed=ranked[ranked.joint_years==13]
    print(len(cat),len(grid),len(ranked),len(passed))
    print(passed.head(8).to_string(index=False))
    finalists=passed[np.isclose(passed.gain_bp,passed.gain_bp.max(),atol=1e-7,rtol=0)]
    print("Equivalent highest ranked labels:", sorted(finalists.sid))


if __name__=="__main__":
    main()
