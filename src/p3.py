"""第三阶段通用回测框架（2026-11-02）。规程见 docs/第三阶段_研究日志.md。

每个研究问题写一个模块，里面定义：
  features(code, close, amount) -> dict[str, pd.Series]   额外信号（与 close.index 对齐），可以没有；
  specs() -> list[(规则名, 合约, Rule, prep)]              prep(p, F) 给 path 加列（如 p["dir"]），可以是 None。
框架负责：三种设定 × 三种成本 × 两种合约跑回测，每份合约记一行；汇总时对每日对冲、对现任规则配对比。

成本：主口径 = 手续费 + 文献校准冲击（config.IMPACT_CAL：每份 300 万、Y = 0.2）；敏感性 = 只算手续费。
（2026-11-04 用户要求去掉"整本账 3000 万"情景：名义本金只用 300 万。）
现任规则：卖出 call = 最终规则；卖出雪球 = 最终规则 + 所有涨跌停日推迟。
涨跌停用改正过 ST 的 limits.limit_dir。

python -m src.p3 run <模块> [标签]     例：python -m src.p3 run src.p3_base base
python -m src.p3 sum <标签>
python -m src.p3 sumrec <标签>          跟第三阶段推荐规则比
"""
import importlib
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .backtest import Rule, run_rule, option_path, impact_rate
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init
from .final_rules import RULES, strong_dir
from .call_compare import _windows
from .clv_holdout import holdout_codes

OUTD = G.OUT / "p3"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
CASES = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]
SCEN = [("主口径", C.IMPACT_LAM, C.IMPACT_CAL), ("只算手续费", C.COST_BASE, None)]
DROPPED = ("整本账 3000 万",)   # 旧结果里还有这个情景的行；汇总时去掉（2026-11-04 用户要求）
LAM_AVG = (C.FEE_BUY + C.FEE_SELL) / 2
INCUMBENT = {"call": "最终规则", "snowball": "最终规则 + 涨跌停推迟"}
# 第三阶段推荐规则（第三阶段续的新规则跟它比：python -m src.p3 sumrec <标签>）
REC = {"call": "Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）", "snowball": "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板"}
COND_F = dict(state_col="dir", state_mode="freeze")
COND_S = dict(state_col="dir", state_mode="force")


def base_specs():
    """每个研究模块都带上的对照：每日对冲、现任规则。"""
    return [("每日对冲", "call", Rule("daily"), None), ("最终规则", "call", RULES["call"][2], None),
            ("每日对冲", "snowball", Rule("daily"), None),
            ("最终规则 + 涨跌停推迟", "snowball", replace(RULES["snowball"][2], freeze_col="fz"), None)]


def base_features(code, close, amount):
    r = np.log(close).diff().fillna(0.0)
    lim = pd.Series(np.asarray(P._limit_dir(code, r), dtype=float), index=close.index)
    sg = pd.Series(np.sign(r.values), index=close.index)
    d = strong_dir(code, close, amount)
    return {"lim": lim, "sg": sg, "dir_call": d["call"], "dir_snowball": d["snowball"],
            "fz": pd.Series(np.where(lim.values != 0, sg.values, 0.0), index=close.index),
            "adv": amount.rolling(20, min_periods=5).mean().shift(1)}


def zak_cols(p, lam, gammas=(300, 333, 500, 1000, 2000, 3000)):
    from .pricing import bs_call_greeks
    x, sig = p.S.values, p.vol.values
    tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
    gx = bs_call_greeks(x, tau, sig)[2]
    for g in gammas:
        h0 = lam / (g * x * sig ** 2 * tau)
        hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (gx / g) ** 0.5
        hs = 6.85 * lam ** 0.78 / sig ** 0.25 * (g * x ** 2 * gx) ** 0.15
        p[f"zc{g}"] = bs_call_greeks(x, tau, sig * np.sqrt(1 + hs))[1] - p.q_target.values
        p[f"zh{g}"] = hw + h0


def _initw():
    _init()
    C.IMPACT.update(C.IMPACT_CAL)


def process(args):
    code, sample, kind, mod = args
    M = importlib.import_module(mod)
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = base_features(code, close, amount)
    if hasattr(M, "features"):
        F.update(M.features(code, close, amount, F))
    specs = base_specs() + M.specs()
    need_zak = any(rule.hw_col for _, _, rule, _ in specs)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in ["2016", "2017"] + W18:
            continue
        if w in ("2016", "2017") and sample == "711" and kind == "1 月起息":
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        Fw = {k: v.reindex(widx) for k, v in F.items()}
        for st in ("call", "snowball"):
            ss = [s for s in specs if s[1] == st]
            if not ss:
                continue
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["adv"] = Fw["adv"].bfill().values
            p["fz"] = Fw["fz"].fillna(0.0).values
            pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]] if st == "call" else np.zeros(len(p))
            for sc, lam, prm in SCEN:
                if prm is not None:
                    C.IMPACT.update(prm)
                if need_zak and st == "call":
                    lam_x = LAM_AVG + (impact_rate(0.02 * C.IMPACT["notional"] / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
                                       if prm is not None else 0.0)
                    zak_cols(p, lam_x)
                a = None
                for name, _, rule, prep in ss:
                    p["dir"] = Fw[f"dir_{st}"].fillna(0.0).values
                    if prep is not None:
                        prep(p, Fw)
                    b = run_rule(p, rule, lam)
                    if a is None:
                        a = b
                    pb = b.pnl.values + pi
                    out.append(dict(sample=sample, kind=kind, code=code, window=w, structure=st, scenario=sc, rule=name,
                                    pnl=pb.sum() * 1e4, pnl_daily=(a.pnl.values + pi).sum() * 1e4, dpnl=(b.pnl.sum() - a.pnl.sum()) * 1e4,
                                    cost=b.cost.sum() * 1e4, n_trades=int(b.traded.sum()), err=float(pb.std(ddof=1)) * np.sqrt(len(pb)) * 1e4))
            C.IMPACT.update(C.IMPACT_CAL)
    return out


def run(mod, tag):
    OUTD.mkdir(exist_ok=True)
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息", mod) for c in main] + [(c, "711", "7 月起息", mod) for c in main] + \
           [(c, "另外249", "1 月起息", mod) for c in holdout_codes()]
    with Pool(12, initializer=_initw) as pool:
        d = pd.DataFrame([r for rr in pool.imap_unordered(process, jobs, chunksize=4) for r in rr])
    d.to_parquet(OUTD / f"{tag}_contracts.parquet")
    print(tag, len(d), "行")


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


def summarize(tag, show=True, base=None):
    """base=None：跟现任比，写 {tag}_summary.csv；base=REC：跟第三阶段推荐比，写 {tag}_summary_rec.csv（列名仍叫 vs_inc 等）。"""
    d = pd.read_parquet(OUTD / f"{tag}_contracts.parquet")
    d = d[~d.scenario.isin(DROPPED)]
    inc = []
    for st, nm in (base or INCUMBENT).items():
        inc.append(d[(d.structure == st) & (d.rule == nm)][["sample", "kind", "code", "window", "structure", "scenario", "pnl", "err"]])
    inc = pd.concat(inc).rename(columns={"pnl": "pnl_inc", "err": "err_inc"})
    d = d.merge(inc, on=["sample", "kind", "code", "window", "structure", "scenario"])
    wm = []
    for key, h in d.groupby(["sample", "kind", "structure", "scenario", "rule", "window"]):
        wm.append(dict(zip(["sample", "kind", "structure", "scenario", "rule", "window"], key), dpnl=h.dpnl.mean(), vs_inc=(h.pnl - h.pnl_inc).mean(),
                       d_cvar5=cvar(h.pnl) - cvar(h.pnl_daily), d_cvar5_inc=cvar(h.pnl) - cvar(h.pnl_inc), err=h.err.mean(), err_inc=h.err_inc.mean(),
                       cost=h.cost.mean(), n_trades=h.n_trades.mean()))
    wm = pd.DataFrame(wm)
    j711 = (wm["sample"] == "711") & (wm.kind == "1 月起息")
    parts = [wm[~(j711 & wm.window.isin(["2016", "2017"]))].assign(period="主样本"), wm[j711 & wm.window.isin(["2016", "2017"])].assign(period="2016–2017")]
    rows = []
    for key, h in pd.concat(parts).groupby(["sample", "kind", "structure", "scenario", "rule", "period"]):
        n = len(h)
        q = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
        se = lambda v: v.std(ddof=1) / np.sqrt(n)
        rows.append(dict(zip(["sample", "kind", "structure", "scenario", "rule", "period"], key), n_win=n, dpnl=h.dpnl.mean(),
                         lo=h.dpnl.mean() - q * se(h.dpnl), win_pos=int((h.dpnl > 1e-9).sum()), vs_inc=h.vs_inc.mean(),
                         vs_lo=h.vs_inc.mean() - q * se(h.vs_inc), vs_hi=h.vs_inc.mean() + q * se(h.vs_inc), vs_pos=int((h.vs_inc > 1e-9).sum()),
                         d_cvar5=h.d_cvar5.mean(), d_cvar5_inc=h.d_cvar5_inc.mean(), err_vs_inc=h.err.mean() / h.err_inc.mean() - 1,
                         cost=h.cost.mean(), n_trades=h.n_trades.mean()))
    s = pd.DataFrame(rows)
    # 比现任好：三条（只在主口径、主样本上判断）
    m = (s.period == "主样本")
    ok = []
    for (st, sc, rule), h in s[m].groupby(["structure", "scenario", "rule"]):
        hm = h[(h["sample"] == "711") & (h.kind == "1 月起息")]
        if hm.empty or len(h) < 3:
            continue
        hm = hm.iloc[0]
        ok.append(dict(structure=st, scenario=sc, rule=rule, c1=bool((h.vs_inc > 0).all()), c2=bool(hm.vs_lo > 0 and hm.vs_pos >= 7),
                       c3=bool((h.d_cvar5_inc >= -5).all() and (h.err_vs_inc <= 0.02).all())))
    ok = pd.DataFrame(ok)
    ok["better"] = ok.c1 & ok.c2 & ok.c3
    s = s.merge(ok, on=["structure", "scenario", "rule"], how="left")
    s.to_csv(OUTD / (f"{tag}_summary_rec.csv" if base else f"{tag}_summary.csv"), index=False, encoding="utf-8-sig")
    if show:
        pd.set_option("display.width", 260)
        for st in ("call", "snowball"):
            x = s[(s.structure == st) & (s.period == "主样本")]
            x = x.assign(c=x.dpnl.map("{:+.1f}".format) + "/" + x.vs_inc.map("{:+.1f}".format) + "(" + x.d_cvar5_inc.map("{:+.0f}".format) + ";"
                         + x.vs_pos.astype(str) + "/" + x.n_win.astype(str) + ")")
            for sc in [a for a, _, _ in SCEN]:
                y = x[x.scenario == sc]
                if y.empty:
                    continue
                t = y.pivot(index="rule", columns=["sample", "kind"], values="c")
                b = y.drop_duplicates("rule").set_index("rule").better
                t["比现任好"] = b.reindex(t.index)
                print(f"== {st} · {sc}：多赚 / 比现任（最差 5% 相对现任；比现任好的窗口）")
                print(t.to_string())
        e = s[(s.period == "2016–2017") & (s.scenario == "主口径")][["structure", "rule", "dpnl", "vs_inc"]]
        print("== 2016–2017（主口径）"); print(e.round(1).to_string(index=False))
    return s


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else sys.argv[2].split(".")[-1])
    elif sys.argv[1] == "sumrec":
        summarize(sys.argv[2], base=REC)
    else:
        summarize(sys.argv[2])
