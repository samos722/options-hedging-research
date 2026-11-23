"""雪球专项第 48 步：按手续费设不交易带，带外照 γ6 的速度往带边靠（2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。

依据 Liu–Muhle-Karbe–Weber (2017)：比例成本（手续费）定不交易带，二次成本（冲击）定带外的速度。
带半宽 = (3λSΓ²/(2γ_b))^{1/3}，λ 只用手续费、按方向（卖万 7 / 买万 2）；越出带后每天走"到带边距离"的 a_γ6；其余照 R。

python -m src.p3 run src.p3_step48 step48 && python -m src.p3_step48 sum && python -m src.p3_step48 pick
python -m src.p3_step48 frontier
python -m src.p3_spa build_x _s48 src.p3_step48 && python -m src.p3_step48 oos
"""
import sys

import numpy as np
import pandas as pd

from .backtest import Rule
from .p3 import OUTD, COND_S
from . import p3_dl4 as D4
from .p3_dl4 import features  # noqa: F401  （features 供框架调用）
from .p3_step41 import BASE, summ as _summ

GAMMAS = (100, 300, 1000, 3000)
LETTER = dict(zip(GAMMAS, "abcd"))


def name(g, sym=False):
    if sym:
        return f"对照：对称手续费带 γ_b{g}（两侧万 4.5）+ 带外按 γ6 往带边靠"
    return f"48{LETTER[g]} 手续费带 γ_b{g}（按方向）+ 带外按 γ6 往带边靠"


NAMES = [name(g) for g in GAMMAS]
SYMS = [name(g, True) for g in GAMMAS]


def rule(g, sym=False):
    return Rule(f"fb{'s' if sym else ''}{g}", kind="ww", gamma_ra=float(g), band_fee_only=True, fee_band="sym" if sym else "asym",
                adj_col="adj_t", risk_limit=0.10, freeze_col="fz", **COND_S)


def specs():
    out = [(BASE, "snowball", D4.REC_RULE, D4.rec_prep)]
    for g in GAMMAS:
        out.append((name(g), "snowball", rule(g), D4.rec_prep))
        out.append((name(g, True), "snowball", rule(g, True), D4.rec_prep))
    return out


def pick():
    """事先定的主选：711 只 1 月起息 2018–2020、主口径下，平均对冲误差相对 R 最接近 +1% 的 γ_b。"""
    d = pd.read_parquet(OUTD / "step48_contracts.parquet")
    d = d[(d.structure == "snowball") & (d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == "主口径") & d.window.isin(["2018", "2019", "2020"])]
    key = ["code", "window"]
    b = d[d.rule == BASE][key + ["pnl", "err", "n_trades"]].rename(columns={"pnl": "pnl_b", "err": "err_b", "n_trades": "nt_b"})
    d = d.merge(b, on=key)
    rows = []
    for r, h in d.groupby("rule"):
        if r in (BASE, "每日对冲") or r not in NAMES + SYMS:
            continue
        w = h.groupby("window").apply(lambda g: pd.Series(dict(vs=(g.pnl - g.pnl_b).mean(), err=g.err.mean() / g.err_b.mean() - 1, nt=g.n_trades.mean() / g.nt_b.mean() - 1)))
        rows.append(dict(rule=r, vs_R=w.vs.mean(), err=w.err.mean(), trades=w.nt.mean()))
    t = pd.DataFrame(rows).set_index("rule")
    c = t.loc[NAMES]
    main = (c.err - 0.01).abs().idxmin()
    print("2018–2020（711 只 1 月起息，主口径，相对 R）"); print(t.round(4).to_string())
    print("主选：", main)
    return main


def frontier():
    """检验窗口、主口径：每多 1% 对冲误差多赚多少，跟第 42 步固定拆单比例那条线比。"""
    rows = []
    for tag in ("step48", "step42"):
        s = pd.read_csv(OUTD / f"{tag}_summary.csv")
        s = s[s.scenario == "主口径"]
        s["tag"] = tag
        rows.append(s)
    s = pd.concat(rows)
    s["bp_per_1pct_err"] = s.vs_inc / (s.err * 100)
    s["case"] = s["sample"] + "·" + s.kind
    pd.set_option("display.width", 250)
    for k in ("vs_inc", "err", "d_cvar5", "bp_per_1pct_err"):
        print("==", k); print(s.pivot_table(index=["tag", "rule"], columns="case", values=k).round(3 if k == "err" else 1).to_string())


def oos(tag="_s48"):
    """样本外（2021-01 起）逐日序列：相对 R 的 SPA / StepM、逐年、因子归因（同第 37 步）。"""
    import statsmodels.api as sm
    from .call_spa import spa_stepm
    from .p3_step37 import FAC
    d = pd.read_parquet(OUTD / f"spa_daily_snowball{tag}.parquet").loc["2021-01-01":]
    cols = [c for c in d.columns if c in NAMES + SYMS]
    X = d[cols].values - d[[BASE]].values
    rows = []
    for fam in (NAMES, SYMS):                          # SPA / StepM 的家族只含 4 条候选；对照另算
        j_ = [j for j, c in enumerate(cols) if c in fam]
        for mb in (5, 20, 60):
            r = spa_stepm(X[:, j_], mean_block=mb)
            for k, j in enumerate(j_):
                rows.append(dict(rule=cols[j], mean_block=mb, ann=r["dbar"][k] * 245, t=r["tstat"][k], stepm=bool(r["rejected"][k]), spa_p=r["p_c"]))
    t = pd.DataFrame(rows)
    y = pd.DataFrame(X, index=d.index, columns=cols)
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    att = []
    for c in cols:
        z = pd.concat([y[c].rename("y"), f[FAC] * 100], axis=1, join="inner")
        r = sm.OLS(z.y, sm.add_constant(z[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
        row = dict(rule=c, raw=z.y.mean() * 245, alpha=r.params["const"] * 245, alpha_t=r.tvalues["const"], r2=r.rsquared, beta_mkt=r.params["大盘"], t_mkt=r.tvalues["大盘"])
        for k in FAC:
            row["c_" + k] = r.params[k] * z[k].mean() * 245
            row["t_" + k] = r.tvalues[k]
        att.append(row)
    att = pd.DataFrame(att)
    yr = y.groupby(y.index.year).sum().T.round(1)
    t.to_csv(OUTD / f"spa_oos{tag}.csv", index=False, encoding="utf-8-sig")
    att.to_csv(OUTD / f"factor_attr{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.pivot(index="rule", columns="mean_block", values="t").round(2).join(t[t.mean_block == 5].set_index("rule")[["ann", "stepm", "spa_p"]].round(3)).to_string())
    print("逐年（bp）"); print(yr.to_string())
    print("因子归因"); print(att.round(2).to_string(index=False))


if __name__ == "__main__":
    {"sum": lambda: _summ("step48"), "sumall": lambda: _summ("step48", test=False), "pick": pick, "frontier": frontier, "oos": oos}[sys.argv[1]]()
