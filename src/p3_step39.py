"""call 专项第 36d/36e、39 步在引擎里评价（2026-11-03，事先定，见 docs/第三阶段_研究日志.md）。
36d、36e：只管风险的目标偏移；39a–c：只学不交易带（目标不动）。两折同第二版，检验窗口 = 起息在 2021 年以后。

python -m src.p3_dl3 train 36d 36e 39a 39b 39c
python -m src.p3 run src.p3_step39 step39 && python -m src.p3_step39 sum
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import Rule
from .final_rules import RULES
from . import p3
from .p3 import OUTD, INCUMBENT, cvar
from . import p3_dl3 as D3
from .p3_dl2 import features, dl2_features  # noqa: F401
from .p3_step27 import TEST, mk as mk27
from .p3_step35 import mk as mk_tilt, ab_fold

_W = {}
NAMES = {"36d": "36d 只管风险的偏移（19 个特征）", "36e": "36e 只管风险的偏移（期权状态）",
         "39a": "39a 不交易带（期权状态，风险不增加）", "39b": "39b 不交易带（+ 当天信息，风险不增加）", "39c": "39c 不交易带（+ 当天信息，均值 + 尾部）"}


def mk_band(variant):
    def prep(p, F):
        if variant not in _W:
            _W[variant] = dict(np.load(OUTD / f"dl3_{variant}.npz"))
        l, u = D3.band_np(dl2_features(p, F), p.S.values, ab_fold(p), _W[variant])
        p["dl_c"] = 0.5 * (u - l)
        p["dl_h"] = 0.5 * (u + l)
    return prep


def specs():
    inc = RULES["call"][2]
    out = [("deep hedging M1（目标偏移）", "call", replace(inc, name="dl_m1", tilt_col="dl_tilt"), mk27("M1"))]
    out += [(NAMES[v], "call", replace(inc, name=f"dl_{v}", tilt_col="dl_tilt"), mk_tilt(v, ab_fold)) for v in ("36d", "36e")]
    band = Rule("dl_band", kind="ww", gamma_ra=1.0, tilt_col="dl_c", hw_col="dl_h", state_col="dir", state_mode="freeze", risk_limit=0.05)
    out += [(NAMES[v], "call", replace(band, name=f"dl_{v}"), mk_band(v)) for v in ("39a", "39b", "39c")]
    return out


def summ(tag="step39", base_rule=None, out=None):
    base_rule = base_rule or INCUMBENT["call"]
    d = pd.read_parquet(OUTD / f"{tag}_contracts.parquet")
    d = d[d.structure == "call"]
    key = ["sample", "kind", "code", "window", "scenario"]
    base = d[d.rule == base_rule][key + ["pnl", "err", "n_trades", "cost"]].rename(columns={"pnl": "pnl_b", "err": "err_b", "n_trades": "nt_b", "cost": "cost_b"})
    d = d.merge(base, on=key)
    rows = []
    for (smp, kd), wins in TEST.items():
        for (sc, rule), h in d[(d["sample"] == smp) & (d.kind == kd) & d.window.isin(wins)].groupby(["scenario", "rule"]):
            if rule in (base_rule, "每日对冲"):
                continue
            wm = h.groupby("window").apply(lambda g: pd.Series(dict(vs=(g.pnl - g.pnl_b).mean(), dc=cvar(g.pnl) - cvar(g.pnl_b), err=g.err.mean() / g.err_b.mean() - 1,
                                                                     nt=g.n_trades.mean() / g.nt_b.mean() - 1, dcost=(g.cost - g.cost_b).mean())))
            n = len(wm)
            q = stats.t.ppf(0.975, n - 1)
            rows.append(dict(sample=smp, kind=kd, scenario=sc, rule=rule, n_win=n, vs_inc=wm.vs.mean(), lo=wm.vs.mean() - q * wm.vs.std(ddof=1) / np.sqrt(n),
                             win_pos=int((wm.vs > 1e-9).sum()), d_cvar5=wm.dc.mean(), err=wm.err.mean(), trades=wm.nt.mean(), d_cost=wm.dcost.mean()))
    s = pd.DataFrame(rows)
    ok = []
    for (sc, rule), h in s.groupby(["scenario", "rule"]):
        m = h[(h["sample"] == "711") & (h.kind == "1 月起息")].iloc[0]
        ok.append(dict(scenario=sc, rule=rule, better=bool((h.vs_inc > 0).all() and m.lo > 0 and m.win_pos >= 5 and (h.d_cvar5 >= -5).all() and (h.err <= 0.02).all()),
                       less_same_risk=bool((h.trades < 0).all() and (h.err <= 0).all() and (h.d_cvar5 >= -5).all() and (h.vs_inc >= 0).all())))
    s = s.merge(pd.DataFrame(ok), on=["scenario", "rule"])
    s.to_csv(OUTD / f"{out or tag + '_summary'}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    s["c"] = (s.vs_inc.map("{:+.1f}".format) + "(" + s.d_cvar5.map("{:+.0f}".format) + ";" + s.win_pos.astype(str) + "/" + s.n_win.astype(str)
              + ";err" + (s.err * 100).map("{:+.1f}%".format) + ";交易" + (s.trades * 100).map("{:+.0f}%".format) + ";成本" + s.d_cost.map("{:+.1f}".format) + ")")
    s["case"] = s["sample"] + "·" + s.kind
    for sc, y in s.groupby("scenario"):
        t = y.pivot(index="rule", columns="case", values="c")
        z = y.drop_duplicates("rule").set_index("rule")
        t["lo_711"] = y[(y["sample"] == "711") & (y.kind == "1 月起息")].set_index("rule").lo.round(1)
        t["better"], t["少调不增风险"] = z.better, z.less_same_risk
        print("==", sc, f"（相对 {base_rule}；检验窗口：起息 2021 以后）")
        print(t.to_string())


def bands(tag="dl3"):
    """检验期学到的带宽：按特征分档的平均 l、u（名义本金 %），看网络在什么情况下放宽。"""
    from . import p3_dl2 as DL
    D = dict(np.load(OUTD / "dl2_data.npz"))
    meta = pd.read_csv(OUTD / "dl2_meta.csv", dtype={"code": str, "window": str})
    j = ((meta["sample"] == "711") & (meta.kind == "1 月起息") & meta.window.isin(TEST[("711", "1 月起息")])).values
    rows = []
    for v in ("39a", "39b", "39c"):
        W = dict(np.load(OUTD / f"dl3_{v}.npz"))
        for i in np.where(j)[0]:
            m = D["mask"][i] > 0
            X, S = D["X"][i][m], D["S"][i][m]
            fold = "A" if meta.window[i] in ("2021", "2022") else "B"
            l, u = D3.band_np(X, S, fold, W)
            f = lambda k: X[:, DL.FEATS.index(k)]
            rows.append(pd.DataFrame(dict(v=v, l=l * S * 100, u=u * S * 100, delta=f("delta"), gam=f("gam_day"), lam=f("lam"), lim=f("lim"), dir=f("dir"), sg=f("sg"))))
    b = pd.concat(rows)
    b.to_parquet(OUTD / "dl3_bands.parquet")
    pd.set_option("display.width", 220)
    print(b.groupby("v")[["l", "u"]].describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
    for k, bins in (("delta", [0, 0.2, 0.4, 0.6, 0.8, 1.01]), ("gam", None)):
        g = pd.cut(b[k], bins) if bins else pd.qcut(b[k], 5)
        print(b.groupby(["v", g])[["l", "u"]].mean().round(3).unstack(0).to_string())
    for k in ("lim", "dir", "sg"):
        print(b.groupby(["v", k])[["l", "u"]].mean().round(3).unstack(0).to_string())


def oos(tag="_s39"):
    """样本外（2021-01 起）逐日序列：相对现任的 SPA / StepM、逐年，以及因子归因（同第 37 步）。"""
    import statsmodels.api as sm
    from .call_spa import spa_stepm
    from .p3_step37 import FAC
    d = pd.read_parquet(OUTD / f"spa_daily_call{tag}.parquet").loc["2021-01-01":]
    cols = [c for c in d.columns if c not in ("每日对冲", INCUMBENT["call"])]
    X = d[cols].values - d[[INCUMBENT["call"]]].values
    rows = []
    for mb in (5, 20, 60):
        r = spa_stepm(X, mean_block=mb)
        for j, c in enumerate(cols):
            rows.append(dict(rule=c, mean_block=mb, ann=r["dbar"][j] * 245, t=r["tstat"][j], stepm=bool(r["rejected"][j]), spa_p=r["p_c"]))
    t = pd.DataFrame(rows)
    y = pd.DataFrame(X, index=d.index, columns=cols)
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    att = []
    for c in cols:
        z = pd.concat([y[c].rename("y"), f[FAC] * 100], axis=1, join="inner")
        r = sm.OLS(z.y, sm.add_constant(z[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
        row = dict(rule=c, alpha=r.params["const"] * 245, alpha_t=r.tvalues["const"], r2=r.rsquared, beta_mkt=r.params["大盘"], t_mkt=r.tvalues["大盘"])
        for k in FAC:
            row["c_" + k] = r.params[k] * z[k].mean() * 245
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
    {"sum": summ, "bands": bands, "oos": oos}[sys.argv[1]]()
