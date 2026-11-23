"""卖出 call：Zakamouline (2005) 近似最优对冲带，和 WW、最终规则比（2026-11-02，用户要求）。

近似解（论文式 20–22，卖出欧式 call；价格按期初归一、名义本金 1，γ 与引擎里 WW 的 γ 同一单位）：
  Δ = ∂V(σ_m)/∂S ± (H_w + H_0)
  H_0 = λ / (γ·x·σ²·τ)                     （常数项，临近到期才明显）
  H_w = 1.08·λ^0.31 / σ^0.25 · (Γ/γ)^0.5     （Γ 项，WW 的对应物）
  σ_m² = σ²(1 + H_σ)，H_σ = 6.85·λ^0.78 / σ^0.25 · (γ·x²·Γ)^0.15   （带中心用调高的波动率）
λ 按论文的对称假设取买卖平均费率（4.5bp）；有冲击成本时加上"典型一笔（2% 名义本金）"的冲击，与引擎里 WW 的做法相同。
超出带时调到带边。公式已按论文第 5 节的模拟核对过（src/zak_sim.py）。
论文的适用范围：λ ∈ [0.1%, 2%]、γS ∈ [5, 1500]；我们的 λ（0.045%）在范围以下，属于外推（论文称 γ 可外推）。

对照：每日对冲、最终规则、WW γ10–1000（引擎默认，按方向费率）、Zakamouline 不调波动率（诊断），以及两种带 + 强收条件。
成本：只算手续费；冲击 300 万 η 减半 / 300 万 / 3000 万（同 src/impact_check.py）。三种设定：711 只 1 月起息、7 月起息、另外 249 只。

python -m src.zak_band run
python -m src.zak_band sum
"""
import sys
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
from .pricing import bs_call_greeks

OUTD = G.OUT / "zak"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
SCEN = [("只算手续费", None), ("冲击·300 万 η 减半", 7.5e5), ("冲击·300 万", 3e6), ("冲击·3000 万", 3e7)]
OLD = dict(eta=0.7, form="sqrt", q_star=1e-3)
CAL = dict(eta=0.5, form="crossover", q_star=1e-3)          # 文献校准版：小单线性、大单平方根（Bucci 等 2019）
SCEN_CAL = [("只算手续费", None, None), ("文献校准·300 万", 3e6, CAL), ("文献偏高·300 万", 3e6, dict(eta=0.7, form="crossover", q_star=1e-4)),
            ("文献校准·3000 万", 3e7, CAL)]
GAMMAS = (10, 30, 100, 300, 1000)
COND = dict(state_col="dir", state_mode="freeze")
LAM_AVG = (C.FEE_BUY + C.FEE_SELL) / 2


def rules():
    out = [("每日对冲", Rule("daily"), None), ("最终规则", RULES["call"][2], None)]
    out += [(f"WW γ{g}", Rule(f"ww{g}", kind="ww", gamma_ra=g), None) for g in GAMMAS]
    out += [(f"Zakamouline γ{g}", Rule(f"zk{g}", kind="ww", gamma_ra=g, tilt_col=f"zc{g}", hw_col=f"zh{g}"), g) for g in GAMMAS]
    out += [(f"Zakamouline 不调波动率 γ{g}", Rule(f"zkn{g}", kind="ww", gamma_ra=g, hw_col=f"zh{g}"), g) for g in (30, 100, 300)]
    out += [(f"Zakamouline γ{g} + 上限 5% + 强收条件", Rule(f"zkc{g}", kind="ww", gamma_ra=g, tilt_col=f"zc{g}", hw_col=f"zh{g}", risk_limit=0.05, **COND), g)
            for g in (100, 300)]
    out += [(f"WW γ{g} + 上限 5% + 强收条件", Rule(f"wwc{g}", kind="ww", gamma_ra=g, risk_limit=0.05, **COND), None) for g in (100, 300)]
    return out


def zak_cols(p, lam):
    """给 path 加 Zakamouline 的中心偏移（zc，股数）和半宽（zh，股数）。lam 可以是逐日数组。"""
    x = p.S.values
    sig = p.vol.values
    tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
    gam_x = bs_call_greeks(x, tau, sig)[2]
    for g in GAMMAS:
        h0 = lam / (g * x * sig ** 2 * tau)
        hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (gam_x / g) ** 0.5
        hs = 6.85 * lam ** 0.78 / sig ** 0.25 * (g * x ** 2 * gam_x) ** 0.15
        sm = sig * np.sqrt(1 + hs)
        dm = bs_call_greeks(x, tau, sm)[1]
        p[f"zc{g}"] = dm - p.q_target.values
        p[f"zh{g}"] = hw + h0


def process(args):
    code, sample, kind, mode = args
    scen = [(a, b, OLD) for a, b in SCEN] if mode == "main" else SCEN_CAL
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    dv = strong_dir(code, close, amount)["call"]
    adv = amount.rolling(20, min_periods=5).mean().shift(1)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in W18:
            continue
        if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"] = dv.reindex(widx).fillna(0.0).values
        p["adv"] = adv.reindex(p.index).bfill().values
        pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
        for sc, N, prm in scen:
            if N is None:
                lam, lam_x = C.COST_BASE, LAM_AVG
            else:
                C.IMPACT.update(prm, notional=N)
                lam = C.IMPACT_LAM
                lam_x = LAM_AVG + impact_rate(0.02 * N / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
            zak_cols(p, lam_x)
            a = None
            for name, rule, _ in rules():
                b = run_rule(p, rule, lam)
                if a is None:
                    a = b
                pb = b.pnl.values + pi
                out.append(dict(sample=sample, kind=kind, code=code, window=w, scenario=sc, rule=name, pnl=pb.sum() * 1e4,
                                pnl_daily=(a.pnl.values + pi).sum() * 1e4, dpnl=(b.pnl.sum() - a.pnl.sum()) * 1e4, cost=b.cost.sum() * 1e4,
                                n_trades=int(b.traded.sum()), err=float(pb.std(ddof=1)) * np.sqrt(len(pb)) * 1e4,
                                nd=float(b.net_delta.abs().mean()) * 100))
    return out


def run(mode="main"):
    OUTD.mkdir(exist_ok=True)
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息", mode) for c in main] + [(c, "711", "7 月起息", mode) for c in main] + [(c, "另外249", "1 月起息", mode) for c in holdout_codes()]
    with Pool(12, initializer=_init) as pool:
        d = pd.DataFrame([r for rr in pool.imap_unordered(process, jobs, chunksize=4) for r in rr])
    d.to_csv(OUTD / ("contracts.csv" if mode == "main" else "contracts_cal.csv"), index=False, encoding="utf-8-sig")
    print(len(d), "行")


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


def summarize(mode="main"):
    tag = "" if mode == "main" else "_cal"
    d = pd.read_csv(OUTD / f"contracts{tag}.csv", dtype={"code": str, "window": str, "sample": str})
    fin = d[d.rule == "最终规则"][["sample", "kind", "code", "window", "scenario", "pnl"]].rename(columns={"pnl": "pnl_fin"})
    d = d.merge(fin, on=["sample", "kind", "code", "window", "scenario"])
    wm = []
    for (smp, kd, sc, rule, w), h in d.groupby(["sample", "kind", "scenario", "rule", "window"]):
        wm.append(dict(sample=smp, kind=kd, scenario=sc, rule=rule, window=w, dpnl=h.dpnl.mean(), vs_fin=(h.pnl - h.pnl_fin).mean(),
                       d_cvar5=cvar(h.pnl) - cvar(h.pnl_daily), err=h.err.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(), nd=h.nd.mean()))
    wm = pd.DataFrame(wm)
    rows = []
    for (smp, kd, sc, rule), h in wm.groupby(["sample", "kind", "scenario", "rule"]):
        n = len(h)
        q = stats.t.ppf(0.975, n - 1)
        se = lambda v: v.std(ddof=1) / np.sqrt(n)
        rows.append(dict(sample=smp, kind=kd, scenario=sc, rule=rule, n_win=n, dpnl=h.dpnl.mean(), lo=h.dpnl.mean() - q * se(h.dpnl),
                         hi=h.dpnl.mean() + q * se(h.dpnl), win_pos=int((h.dpnl > 1e-9).sum()), vs_fin=h.vs_fin.mean(),
                         vs_fin_lo=h.vs_fin.mean() - q * se(h.vs_fin), vs_fin_hi=h.vs_fin.mean() + q * se(h.vs_fin), d_cvar5=h.d_cvar5.mean(),
                         err=h.err.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(), nd=h.nd.mean()))
    s = pd.DataFrame(rows)
    e0 = s[s.rule == "每日对冲"][["sample", "kind", "scenario", "err"]].rename(columns={"err": "err_d"})
    s = s.merge(e0, on=["sample", "kind", "scenario"])
    s["err_pct"] = s.err / s.err_d - 1
    s["no_extra_risk"] = (s.err_pct <= 0.02) & (s.d_cvar5 >= 0)
    s.to_csv(OUTD / f"summary{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    order = [x for x, _ in SCEN] if mode == "main" else [x[0] for x in SCEN_CAL]
    for smp, kd in (("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")):
        x = s[(s["sample"] == smp) & (s.kind == kd)]
        print("==", smp, kd, "多赚（最差 5% 变化；对冲误差变化；为正窗口）")
        cell = x.assign(c=x.dpnl.map("{:+.1f}".format) + "(" + x.d_cvar5.map("{:+.0f}".format) + ";" + (x.err_pct * 100).map("{:+.1f}%".format)
                        + ";" + x.win_pos.astype(str) + "/" + x.n_win.astype(str) + ")")
        print(cell.pivot(index="rule", columns="scenario", values="c")[order].to_string())


if __name__ == "__main__":
    {"run": run, "sum": summarize, "run_cal": lambda: run("cal"), "sum_cal": lambda: summarize("cal")}[sys.argv[1]]()
