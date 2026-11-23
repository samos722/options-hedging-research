# -*- coding: utf-8 -*-
"""简化版报告的数：从第 272 步存的逐份结果（p3/final_design272/contract_<part>.npz）和 report/simple_book_fee.py 拆出的手续费 / 冲击，
按第 272 步同样的抽账、随机相位、种子（同一个 _picks、同样按 P 的顺序抽相位）算每种账、每条规则的分布和指标。
平均 / 标准差 / 最差 5% / 次数 / 成本比例 / 省下的成本应该跟 p3/final_design272/summary.csv 一样（脚本最后自查）。
另加：手续费、冲击（规则和每日对冲各自，bp / 份）、最差 5% 的账的平均（CVaR5）、最差 1%、最差一本、少赚超过 41.5bp 的比例。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/simple_book_calc.py
    → outputs/report_simple/tail.csv（规则 × 账 × 段，各相位组的平均）、tail_seeds.csv、dist_<part>.npz（种子 0 的逐本账 d）
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import final_design272 as G
from src import final_etf236 as X
from src.final_opt255 import _lab

OUT = ROOT / "outputs" / "report_simple"
SKIP = ("随机 60",)                                                             # 不进报告的抽法（照样要走一遍，随机数顺序才对）
NAME_X = {"N2|H∞": "每 2 天", "N3|H∞": "每 3 天", "N5|H∞": "每 5 天", "N7|H∞": "每 7 天", "N20|H∞": "每 20 天", "N30|H∞": "每 30 天",
          "N60|H∞": "每 60 天", "N30|H0.1": "每 30 天 + 0.10", "N60|H0.1": "每 60 天 + 0.10", "N∞|H∞": "期初对冲后不动"}     # report/simple_book_extra.py 补跑的
BUDGET_ANCHOR = "随机 50"                                                        # 11-21 用户："改成每段各自卡线"：额度 = 这一段随机 50 只的账每日对冲一年的交易成本（同一段所有账同一条线）


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, budgets = [], {}
    for part in X.PARTS:
        meta, _, _, _ = X.load(part)
        z = dict(np.load(G.OUT / f"contract_{part}.npz"))
        f = dict(np.load(OUT / f"fee_{part}.npz"))
        ex = dict(np.load(OUT / f"extra_{part}.npz"))
        for k, v in ex.items():                                                # 补跑的规则并进同一套键：d、x、cost、ntr 进 z，fee、imp 进 f
            (f if k.split("|")[0] in ("fee", "imp") else z)[k] = v
        P, wins = G._picks(part, meta)
        c0, days, p0 = z["c0"] * 1e4, z["days"], z["p0"] * 1e4                  # p0 = 每日对冲每份合约的绝对损益（权利金 − 赔付 + 对冲盈亏 − 成本 − 资金）
        labs = [_lab(n, h) for n, h in G.RULES] + ["band"] + list(NAME_X)
        NAME = {**G.NAME, **NAME_X}
        dist = {}
        bud = float(np.concatenate([c0[pl].mean(1) for _, pl in P[BUDGET_ANCHOR]]).mean())
        budgets[part] = bud
        for lab in labs:
            K = z[f"d|{lab}"].shape[1]
            for seed in range(6 if K > 1 else 1):
                r = np.random.default_rng(9000 + seed)
                for des, lst in P.items():
                    V = {c: [] for c in ("d", "x", "cost", "c0", "tr", "fee", "imp", "fee0", "imp0", "p0")}
                    for wv, pl in lst:
                        ph = r.integers(0, K, size=pl.shape)
                        if des in SKIP:
                            continue
                        V["d"].append(z[f"d|{lab}"][pl, ph].mean(1))
                        V["cost"].append(z[f"cost|{lab}"][pl, ph].mean(1))
                        V["c0"].append(c0[pl].mean(1))
                        V["tr"].append(((z[f"ntr|{lab}"][pl, ph] - 1).clip(min=0) / days[pl] * 252).mean(1))
                        V["fee"].append(f[f"fee|{lab}"][pl, ph].mean(1))
                        V["imp"].append(f[f"imp|{lab}"][pl, ph].mean(1))
                        V["fee0"].append(f["fee0"][pl].mean(1))
                        V["imp0"].append(f["imp0"][pl].mean(1))
                        V["p0"].append(p0[pl].mean(1))
                        if lab != "band":
                            V["x"].append(z[f"x|{lab}"][pl, ph].mean(1))
                    if des in SKIP:
                        continue
                    V = {c: np.concatenate(v).astype(np.float64) for c, v in V.items() if v}
                    d = V["d"]
                    q05 = np.quantile(d, 0.05)
                    row = dict(part=part, rule=NAME[lab], design=des, seed=seed, n_books=len(d), mean=d.mean(), sd=d.std(), q05=q05,
                               cvar05=d[d <= q05].mean(), q01=np.quantile(d, 0.01), worst=d.min(), p_fail=float((d < -bud).mean()), budget=bud,
                               tr=V["tr"].mean(), cost=V["cost"].mean(), c0=V["c0"].mean(), cost_ratio=V["cost"].mean() / V["c0"].mean(),
                               saved=V["c0"].mean() - V["cost"].mean(), fee=V["fee"].mean(), imp=V["imp"].mean(), fee0=V["fee0"].mean(), imp0=V["imp0"].mean())
                    a0, a1 = V["p0"], V["p0"] + d                                          # 每日对冲、这条规则的绝对 PnL（每本账）
                    for k_, v_ in (("abs0", a0), ("abs", a1)):
                        q_ = np.quantile(v_, 0.05)
                        row.update({f"{k_}_mean": v_.mean(), f"{k_}_q05": q_, f"{k_}_cvar05": v_[v_ <= q_].mean(), f"{k_}_q01": np.quantile(v_, 0.01), f"{k_}_sd": v_.std()})
                    if "x" in V:
                        row["mean_x"] = V["x"].mean() if part != "h1617" else row["mean"]
                        row["q05_x"] = np.quantile(V["x"], 0.05) if part != "h1617" else q05
                        qx = np.quantile(V["x"], 0.05)
                        row["cvar05_x"] = V["x"][V["x"] <= qx].mean() if part != "h1617" else row["cvar05"]
                    rows.append(row)
                    if seed == 0:
                        dist[f"{NAME[lab]}|{des}"] = d.astype(np.float32)
        np.savez_compressed(OUT / f"dist_{part}.npz", **dist)
        print(part, "done", flush=True)
    T = pd.DataFrame(rows)
    pd.Series(budgets, name="budget").rename_axis("part").to_csv(OUT / "budget.csv", encoding="utf-8-sig")
    print("额度（每段随机 50 只的账每日对冲一年的成本，bp）", {k: round(v, 2) for k, v in budgets.items()})
    # 11-21 用户："用尾部平均吧"：判定用最差 5% 的账的平均（cvar05），额度照旧每段各自（每日对冲一年的成本）；按分位数的判定另存 ok_q / okx_q
    T["ok_q"] = (T["mean"] >= 0) & (T.q05 >= -T.budget)
    T["okx_q"] = T.ok_q & ((T.part == "h1617") | (T.mean_x.fillna(0) >= 0) & (T.q05_x.fillna(-1e9) >= -T.budget))
    T["ok"] = (T["mean"] >= 0) & (T.cvar05 >= -T.budget)
    T["okx"] = T.ok & ((T.part == "h1617") | (T.mean_x.fillna(0) >= 0) & (T.cvar05_x.fillna(-1e9) >= -T.budget))
    T.to_csv(OUT / "tail_seeds.csv", index=False, encoding="utf-8-sig")
    num = ["budget", "n_books", "mean", "sd", "q05", "cvar05", "q01", "worst", "p_fail", "tr", "cost", "c0", "cost_ratio", "saved", "fee", "imp", "fee0", "imp0", "q05_x", "cvar05_x", "mean_x"]
    num += [f"{k}_{c}" for k in ("abs0", "abs") for c in ("mean", "q05", "cvar05", "q01", "sd")]
    S = T.groupby(["rule", "design", "part"])[num].mean().reset_index()
    pz = T.groupby(["rule", "design", "seed"])[["ok", "okx", "ok_q", "okx_q"]].all().groupby(["rule", "design"]).sum().reset_index()
    pz["n_seed"] = pz.rule.map(T.groupby("rule").seed.nunique())
    S = S.merge(pz, on=["rule", "design"])
    S.to_csv(OUT / "tail.csv", index=False, encoding="utf-8-sig")
    # 自查：跟第 272 步 summary.csv 比；手续费 + 冲击 = 成本
    R = pd.read_csv(G.OUT / "summary.csv")
    R = R[~R.design.isin(SKIP)]
    worst = 0.0
    for _, t in R.iterrows():
        for part in X.PARTS:
            s = S[(S.rule == t.rule) & (S.design == t.design) & (S.part == part)].iloc[0]
            for c in ("mean", "sd", "q05", "tr", "cost_ratio", "saved"):
                worst = max(worst, abs(float(s[c]) - float(t[f"{c}_{part}"])))
            if part != "h1617" and np.isfinite(t[f"q05_x_{part}"]):
                worst = max(worst, abs(float(s["q05_x"]) - float(t[f"q05_x_{part}"])))
    print("自查：跟第 272 步 summary.csv 的最大差", worst, "；抽法数", R.design.nunique())
    print("自查：手续费 + 冲击 − 成本 最大差", float((S.fee + S.imp - S.cost).abs().max()), "；每日对冲", float((S.fee0 + S.imp0 - S.c0).abs().max()))


if __name__ == "__main__":
    main()
