"""Score paired cash ledgers for the pre-registered cadence and weekend grid."""

from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
CACHE = STUDIES.parent / "outputs" / HERE.name
UNIT = 30_000.
LABELS = ("stock", "stock_funding", "stock_linear_saved", "stock_impact_saved",
          "etf_gross", "etf_funding", "etf_linear_paid", "etf_impact_paid")
LOAD = ("p95_names", "max_names", "p95_turnover_cny", "max_turnover_cny")
CELLS = list(product(range(1, 31), range(2), range(2)))


def lower5(x):
    a = np.asarray(x)
    n = a.shape[-1] // 20
    assert n > 0 and n * 20 == a.shape[-1]
    return np.partition(a, n-1, axis=-1)[..., :n].mean(axis=-1)


def write(rows, name):
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / name, index=False, float_format="%.8f", lineterminator="\n")
    return frame


def source_ids(cell, catalog):
    p, w, e = cell
    names = ["daily"] if p == 1 else []
    if p > 1 and w:
        suffix = "159915_long" if e else "none"
        names += [f"all-{p}-base-{suffix}"]
        if not e:
            names += [f"A{p}W_100_none_0_none"]
    if p > 1 and not w and not e:
        names += [f"every{p}"]
    return "/".join(catalog[key] for key in names if key in catalog)


def resample_weights(months):
    period = pd.PeriodIndex([str(m) for m in months], freq="M").asi8
    blocks = np.lib.stride_tricks.sliding_window_view(np.arange(len(months)), 12)
    blocks = blocks[period[blocks[:, -1]] - period[blocks[:, 0]] == 11]
    rng = np.random.default_rng(291125)
    sample = blocks[rng.integers(len(blocks), size=(10000, 13))].reshape(10000, -1)[:, :len(months)]
    weights = np.zeros((len(sample), len(months)), np.int16)
    np.add.at(weights, (np.arange(len(sample))[:, None], sample), 1)
    return weights.astype(float) / len(months)


def main():
    files = sorted(CACHE.glob("[0-9][0-9][0-9][0-9][0-9][0-9].npz"))
    months = np.array([int(f.stem) for f in files])
    assert len(months) == 154 and min(months)==201301 and max(months)==202511 and 201601 not in months
    nmonth, ncell = len(files), len(CELLS)
    diffs = np.empty((ncell, nmonth, 500))
    day = np.empty((nmonth, 500))
    cash = np.empty((nmonth, ncell, 8))
    loads = np.empty((nmonth, 30, 2, 4))
    for m, path in enumerate(files):
        with np.load(path) as file:
            day[m] = file["daily"] / UNIT
            bridge = np.concatenate([file["money"], file["etf_cost"]], axis=-1).reshape(500,ncell,8) / UNIT
            assert np.isfinite(bridge).all() and np.isfinite(day[m]).all()
            cash[m] = bridge.mean(axis=0)
            diffs[:,m] = (bridge[:,:,:6].sum(axis=-1) - bridge[:,:,6:].sum(axis=-1)).T
            loads[m] = file["exec_load"]
    np.testing.assert_allclose(diffs[:4], 0, atol=1.e-8, rtol=0)
    diffs[:4] = 0  # Four equivalent daily controls; exact zero for strict tail comparisons.
    by_month = diffs.mean(axis=2)
    annual, rows = [], []
    month_dual = (by_month>=0) & (lower5(day[None,:,:]+diffs) > lower5(day)[None,:])
    catalog = pd.read_csv(STUDIES/"20261124_cn_full_library/catalog.csv").set_index("rule").sid.to_dict()
    for j,(p,w,e) in enumerate(CELLS):
        key = dict(period=p, ww=w, etf=e)
        stats = []
        x = diffs[j]
        for year in np.unique(months//100):
            mask = months//100 == year
            base = day[mask].ravel()
            change = x[mask].ravel()
            ds, es = lower5(base), lower5(base+change)
            avg = change.mean()
            rec = dict(**key, year=year, books=len(base), daily_mean=base.mean(),
                       mean_gain=avg, cand_mean=base.mean()+avg, daily_es=ds,
                       cand_es=es, es_margin=es-ds, paired_es=lower5(change),
                       passed=int(avg>=0 and es>ds))
            annual.append(rec)
            stats.append(rec)
        ab = min(stats,key=lambda v:v["cand_es"])
        weak = min(stats,key=lambda v:v["es_margin"])
        c = cash[:,j].mean(axis=0)
        rows.append(dict(**key, original_ids=source_ids((p,w,e),catalog), net=x.mean(),
                         fee=c[2]+c[3]-c[6]-c[7], **dict(zip(LABELS,c)),
                         dual_years=sum(v["passed"] for v in stats),
                         mean_years=sum(v["mean_gain"]>=0 for v in stats),
                         tail_years=sum(v["es_margin"]>0 for v in stats),
                         worst_abs_year=ab["year"], worst_cand_es=ab["cand_es"], same_daily_es=ab["daily_es"],
                         weak_year=weak["year"], min_margin=weak["es_margin"], paired_es=lower5(x.ravel()),
                         positive_books=np.mean(x>0), positive_months=np.sum(by_month[j]>0),
                         dual_months=month_dual[j].sum(), **dict(zip(LOAD,loads[:,p-1,w].mean(axis=0)))))
    table = write(rows,"grid_summary.csv")
    write(annual,"grid_years.csv")
    good = table[table.dual_years==13].sort_values(["net","period","ww","etf"],ascending=[False,True,True,True])
    winner = int(good.index[0]) if len(good) else 0
    old = CELLS.index((15,1,1))
    pwin, wwin, ewin = CELLS[winner]
    weights = resample_weights(months)
    compare = []
    for j,k in sorted({(winner,old), *[(winner,CELLS.index((p,wwin,ewin))) for p in range(1,31)],
                       *[(CELLS.index((p,1,e)),CELLS.index((p,0,e))) for p in range(1,31) for e in range(2)],
                       *[(CELLS.index((p,w,1)),CELLS.index((p,w,0))) for p in range(1,31) for w in range(2)]}):
        delta = diffs[j]-diffs[k]
        vals = delta.mean(axis=1)
        lo, hi = np.quantile(weights @ vals, [.025,.975])
        a,b,c = CELLS[j]
        d,f,g = CELLS[k]
        compare.append(dict(period=a,ww=b,etf=c,ref_period=d,ref_ww=f,ref_etf=g,
                            mean_bp=vals.mean(),positive_months=(vals>0).sum(),positive_books=(delta>0).mean(),
                            paired_es=lower5(delta.ravel()),boot_low=lo,boot_high=hi))
    write(compare,"switches.csv")
    selected_months = []
    selected_years = []
    for j in sorted({winner,old,*[CELLS.index((p,w,e)) for p in {15,pwin} for w,e in product(range(2),repeat=2)]}):
        p,w,e = CELLS[j]
        for i,m in enumerate(months):
            selected_months.append(dict(month=m,period=p,ww=w,etf=e,net=by_month[j,i],
                                        **dict(zip(LABELS,cash[i,j])), paired_es=lower5(diffs[j,i])))
    write(selected_months,"selected_months.csv")
    # Decompose the worst paired ledgers before averaging. All components use the same book set.
    for j in sorted({winner, old}):
        p,w,e = CELLS[j]
        x = diffs[j].ravel()
        ix = np.argsort(x,kind="stable")[:len(x)//20]
        accum = np.zeros(8)
        for i,f in enumerate(files):
            selected = ix[ix//500==i] % 500
            if len(selected):
                with np.load(f) as v:
                    bridge = np.column_stack((v["money"][selected,p-1,w,e],v["etf_cost"][selected,p-1,w,e]))
                    accum += bridge.sum(axis=0)/UNIT
        accum /= len(ix)
        np.testing.assert_allclose(accum[:6].sum()-accum[6:].sum(), lower5(x),rtol=0,atol=1e-8)
        selected_years.append(dict(period=p,ww=w,etf=e,books=len(ix),paired_es=lower5(x),**dict(zip(LABELS,accum))))
    write(selected_years,"paired_tail_cash.csv")
    print(good[["period","ww","etf","net","fee","paired_es","min_margin"]].head(12).to_string(index=False))


if __name__=="__main__":
    main()
