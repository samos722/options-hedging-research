"""第 225 步：call 三层（单份 / 行业 / 整本账），每层过风险门槛的里面平均多赚最大的那条（研究日志"第 225 步登记"）。
不跑新的对冲，只读第 217 步存的逐份损益（2021 年以后，711 只三组，跟每日 delta｜收盘比）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_levels225
→ outputs/stocks/grid711/p3/final_levels225/levels.csv、industry.csv、meta.csv
"""
import numpy as np
import pandas as pd

from . import final_obj217 as O

OUT = O.OUTD / "final_levels225"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ml, Pl, ndl, sll, own, Tl = O.load_all("late")
    m711 = (ml["sample"].astype(str) == "711").values
    lab = pd.read_csv(O.OUTD / "final_split186" / "labels.csv", dtype={"code": str, "window": str, "sample": str})
    key = lambda d_: d_["sample"].astype(str) + "|" + d_.kind.astype(str) + "|" + d_.code.astype(str) + "|" + d_.window.astype(str)
    ind = pd.Series(lab["行业 6 类"].values, index=key(lab)).reindex(key(ml)).values
    assert pd.notna(ind).all()
    G = pd.read_csv(O.OUT / "grid_late.csv").set_index("rule")
    J = pd.read_csv(O.OUT / "judge.csv")
    cost = float(J.cost_base711.iloc[0])
    rules = list(dict.fromkeys(list(J.rule) + [f"每 {n} 天（随机相位）｜收盘" for n in O.NS]))
    b = Pl[O.BASE][m711]
    w, ii, code = ml.window.values[m711], ind[m711], ml.code.astype(str).values[m711]
    rows, irows = [], []
    for h in rules:
        x = Pl[h][m711]
        d = x - b
        g = G.loc[h]
        r = dict(rule=h, version=h.split("｜")[1], mean=d.mean(), q05=float(np.quantile(d, 0.05)), better=(d > 0).mean(), sd_own=x.std() - b.std(), c1=bool(g.c1))
        D = pd.DataFrame(dict(i=ii, w=w, d=d)).groupby(["i", "w"]).d.mean()
        im = pd.Series(d).groupby(ii).mean()
        iw = D.groupby(level=0).min()
        r.update(ind_mean_min=im.min(), ind_mean_max=im.max(), ind_worst=iw.min(), ind_worst_name=iw.idxmin(), ind_n_pass=int(((im >= 0) & (iw >= -cost)).sum()))
        for c in im.index:
            irows.append(dict(rule=h, industry=c, mean=im[c], worst_batch=iw[c]))
        r.update(book_worst=float(g.book_worst), years_pos=int(g.years_pos), new=bool(g.new))
        r["pass_single"] = bool(r["c1"] and r["mean"] > 0 and r["q05"] >= -cost)
        r["pass_ind"] = bool(r["c1"] and r["ind_mean_min"] >= 0 and r["ind_worst"] >= -cost)
        r["pass_book"] = bool(r["new"])
        rows.append(r)
    R = pd.DataFrame(rows)
    assert abs(R.set_index("rule").loc["WW γ1000｜盘中", "mean"] - G.loc["WW γ1000｜盘中", "mean711"]) < 1e-9
    for lv in ("single", "ind", "book"):
        ok = R[R[f"pass_{lv}"]]
        R[f"pick_{lv}"] = R.rule == ok.loc[ok["mean"].idxmax(), "rule"]
        oc = ok[ok.version == "收盘"]
        R[f"pick_close_{lv}"] = R.rule == oc.loc[oc["mean"].idxmax(), "rule"] if len(oc) else False
    R.to_csv(OUT / "levels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(irows).to_csv(OUT / "industry.csv", index=False, encoding="utf-8-sig")
    ns = pd.Series(code).groupby(ii).nunique()
    meta = dict(cost=cost, n_contract=int(m711.sum()), n_batch=int(pd.Series(w).nunique()), n_stock=int(pd.Series(code).nunique()),
                sd_base_contract=float(b.std()), **{f"n_stock|{k}": int(v) for k, v in ns.items()})
    pd.Series(meta).to_csv(OUT / "meta.csv", header=["value"], encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(pd.Series(meta).to_string())
    cols = ["rule", "mean", "q05", "better", "sd_own", "ind_mean_min", "ind_worst", "ind_worst_name", "book_worst", "pass_single", "pass_ind", "pass_book",
            "pick_single", "pick_ind", "pick_book", "pick_close_single", "pick_close_ind", "pick_close_book"]
    print(R[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
