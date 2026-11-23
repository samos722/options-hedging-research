"""第 198 步（研究日志第 198 步登记，11-16 19:50）：call 上的 Leland 1985 调整波动率对冲。

规则：每个检查点调到 BS delta(σ̂)，σ̂² = σ²·[1 + √(2/π)·(k/σ)/√Δt]（Leland 1985 式 (13)）。引擎 = 第 178b 步（final_intraday178 的 kind "leland"）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_leland198 paper    # 检查 1：对上原文表 III–V
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_leland198 rate     # 冲击版的 k（早期样本）
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_leland198 check    # 检查 2、3
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_leland198 eval     # 2021 年以后四组、判定
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from . import config as C
from . import final_intraday178 as E
from .p3 import OUTD

assert not E.SPREAD, "要用第 178b 步的口径：S178_SPREAD=0"
OUT = OUTD / "final_leland198"
OUT.mkdir(exist_ok=True)
K_FEE = C.FEE_BUY + C.FEE_SELL                     # 买卖一个来回 = 万 9
DT_CLOSE, DT_30 = 1.0 / C.DAYS, 1.0 / (9 * C.DAYS)  # 只在收盘：1 天；每 30 分钟：一天 9 次、按原文等间隔
BASE, D30 = "每日 delta｜收盘", "每 30 分钟调到 delta｜盘中"
GRP = {("711", "1 月起息"): "711 1 月起息", ("711", "7 月起息"): "711 7 月起息", ("另外249", "1 月起息"): "另外 249 只 1 月起息"}
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]


# ─────────────────────────── 检查 1：原文表 III–V ───────────────────────────
TAB = {  # (调仓间隔，周)：{k: (总成本 Z, 换手 %)}，K = 80, 90, 100, 110, 120；σ = 20%，T = 1，年利率 10%
    1: {0.0025: ([.070, .156, .240, .280, .267], [28.15, 62.45, 95.81, 112.20, 106.89]),
        0.01: ([.300, .621, .922, 1.069, 1.027], [29.96, 62.12, 92.18, 106.91, 102.68]),
        0.04: ([1.352, 2.377, 3.259, 3.694, 3.616], [33.80, 59.43, 81.47, 92.34, 90.40])},
    4: {0.0025: ([.035, .078, .121, .141, .135], [13.90, 31.24, 48.23, 56.59, 53.83]),
        0.01: ([.144, .312, .473, .552, .527], [14.40, 31.19, 47.27, 55.16, 52.71]),
        0.04: ([.634, 1.227, 1.761, 2.023, 1.958], [15.86, 30.68, 44.03, 50.57, 48.96])},
    8: {0.0025: ([.024, .055, .085, .100, .095], [9.79, 22.09, 34.17, 40.11, 38.14]),
        0.01: ([.101, .221, .337, .394, .376], [10.05, 22.07, 33.69, 39.39, 37.57]),
        0.04: ([.435, .874, 1.278, 1.476, 1.423], [10.88, 21.86, 31.96, 36.90, 35.57])},
}
PRICE = [27.67, 19.68, 12.99, 7.97, 4.55]


def _bs(S, K, T, r, v):
    d1 = (np.log(S / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - v * np.sqrt(T))


def paper():
    r = np.log(1.10)
    Ks = np.array([80, 90, 100, 110, 120.0])
    rows = []
    c0 = _bs(100.0, Ks, 1.0, r, 0.2)
    for K, a, b in zip(Ks, c0, PRICE):
        rows.append(dict(item=f"call 价格 K{K:g}", ours=a, paper=b, diff=a - b))
    for wk, dd in TAB.items():
        for k, (Z, TO) in dd.items():
            vh = E.leland_vol(np.array(0.2), k, wk / 52.0)
            z = _bs(100.0, Ks, 1.0, r, float(vh)) - c0
            for K, a, b, to in zip(Ks, z, Z, TO):
                rows.append(dict(item=f"每 {wk} 周、k {k:.2%}、K{K:g}：总成本 Z", ours=a, paper=b, diff=a - b))
                rows.append(dict(item=f"每 {wk} 周、k {k:.2%}、K{K:g}：换手 %", ours=a / (k * 100) * 100, paper=to, diff=a / (k * 100) * 100 - to))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_paper.csv", index=False, encoding="utf-8-sig")
    zr, tr, pr = (R[R.item.str.contains(s)] for s in ("总成本", "换手", "价格"))
    print(R.to_string(index=False))
    print(f"call 价格最大差 {pr['diff'].abs().max():.4f}；Z 最大差 {zr['diff'].abs().max():.4f}（≤ 0.001 过）；换手最大差 {tr['diff'].abs().max():.3f} 个百分点（≤ 0.01 过）")


# ─────────────────────────── 冲击版的 k（早期样本） ───────────────────────────
def _daily_costs(D, kind, prm, intra):
    """逐日成本（手续费 + 冲击）和成交额：同一份数据跑三遍——正常、没有成本、手续费率都设成 1 且没有冲击。交易路径不变（目标跟成本无关），涨跌停照旧。"""
    from . import final_core as FC
    eta0, fb, fs, fm = C.IMPACT_CAL["eta"], C.FEE_BUY, C.FEE_SELL, FC.FEE_MULT
    try:
        a = E.pnl(D, kind, prm, intra=intra, ret_daily=True)
        C.IMPACT_CAL["eta"], FC.FEE_MULT = 0.0, 0.0
        b = E.pnl(D, kind, prm, intra=intra, ret_daily=True)
        FC.FEE_MULT, C.FEE_BUY, C.FEE_SELL = 1.0, 1.0, 1.0
        u = E.pnl(D, kind, prm, intra=intra, ret_daily=True)
    finally:
        C.IMPACT_CAL["eta"], C.FEE_BUY, C.FEE_SELL, FC.FEE_MULT = eta0, fb, fs, fm
    cost = (b["pd"] - a["pd"]).double().numpy()
    turn = (b["pd"] - u["pd"]).double().numpy()
    assert np.allclose(cost.sum(1), a["c"].double().numpy(), atol=1e-6), "逐日成本加总 ≠ 引擎总成本"
    assert np.array_equal(a["ntr"].numpy(), u["ntr"].numpy())
    return cost, turn, a


def rate():
    torch.set_num_threads(4)
    out = {}
    rows = []
    for nm, kind, intra in (("每日 delta｜收盘", "daily", False), ("每 30 分钟调到 delta｜盘中", "d30", True)):
        Cs, Ts, C0, T0, CE, TE = (0.0,) * 6
        for name in E.SETS["call"]["early"]:
            D = E.load("call", name, "early")
            B = D["B"]
            with torch.no_grad():
                cost, turn, a = _daily_costs(D, kind, {}, intra)
            m = B["mask"].numpy() > 0
            roll = B["roll"].numpy() > 0
            roll[:, 0] = False
            end = np.where(roll.any(1), roll.argmax(1), m.shape[1] - 1 - np.argmax(m[:, ::-1], 1))
            keep = m.copy()
            keep[:, 0] = False
            keep[np.arange(len(end)), end] = False
            Cs += cost[keep].sum(); Ts += turn[keep].sum()
            C0 += cost[:, 0].sum(); T0 += turn[:, 0].sum()
            CE += cost[np.arange(len(end)), end].sum(); TE += turn[np.arange(len(end)), end].sum()
            rows.append(dict(rule=nm, set=name, n=len(end), check_total_cost=float(a["c"].double().sum()), sum_daily=float(cost.sum())))
            del D
        out[nm] = dict(rate=Cs / Ts, k=2 * Cs / Ts, rate_with_ends=(Cs + C0 + CE) / (Ts + T0 + TE), rate_first=C0 / T0, rate_end=CE / max(TE, 1e-12),
                       turnover_share_ends=(T0 + TE) / (Ts + T0 + TE))
        print(nm, {k: (round(v * 1e4, 3) if "share" not in k else round(v, 3)) for k, v in out[nm].items()}, flush=True)
    json.dump(out, open(OUT / "rate.json", "w"), ensure_ascii=False, indent=1)
    pd.DataFrame(rows).to_csv(OUT / "check_rate.csv", index=False, encoding="utf-8-sig")


def rules():
    R = json.load(open(OUT / "rate.json"))
    kd, k30 = R["每日 delta｜收盘"]["k"], R["每 30 分钟调到 delta｜盘中"]["k"]
    return {BASE: ("daily", {}, False), D30: ("d30", {}, True),
            "Leland（手续费）｜收盘": ("leland", dict(k=K_FEE, dt=DT_CLOSE), False),
            "Leland（手续费）｜每 30 分钟": ("leland", dict(k=K_FEE, dt=DT_30), True),
            "Leland（冲击折成比例）｜收盘": ("leland", dict(k=kd, dt=DT_CLOSE), False),
            "Leland（冲击折成比例）｜每 30 分钟": ("leland", dict(k=k30, dt=DT_30), True)}


# ─────────────────────────── 检查 2、3 ───────────────────────────
def check():
    torch.set_num_threads(4)
    rows = []
    name = E.SETS["call"]["late"][0]
    D = E.load("call", name, "late")
    B, Z, I = D["B"], D["Z"], D["I"]
    with torch.no_grad():
        for kind_ref, intra in (("daily", False), ("d30", True)):
            a = E.pnl(D, "leland", dict(k=0.0, dt=DT_30 if intra else DT_CLOSE), intra=intra)["p"]
            b = E.pnl(D, kind_ref, {}, intra=intra)["p"]
            rows.append(dict(check=f"k = 0：Leland{'每 30 分钟' if intra else '收盘'} vs {kind_ref}（逐份最大差，bp）", value=float((a - b).abs().max()) * 1e4))
    rng = np.random.default_rng(0)
    m = B["mask"].numpy() > 0
    after = (B["roll"].numpy() > 0) & (np.arange(m.shape[1])[None, :] > 0)
    i, t = np.where(m & ~after)
    s = rng.choice(len(i), 20000, replace=False)
    i, t = i[s], t[s]
    zc = E.leland_close(D, K_FEE, DT_CLOSE).numpy()[i, t]
    x = B["S"].numpy().astype(np.float64)[i, t]
    tau = C.CALL_T - Z["day"][i, t] / C.DAYS
    v = np.maximum(Z["vol"][i, t], 0.05)
    vh = v * np.sqrt(1 + np.sqrt(2 / np.pi) * K_FEE / (v * np.sqrt(DT_CLOSE)))
    d1 = lambda vv: norm.cdf((np.log(x / C.CALL_K) + (C.R - C.Q + 0.5 * vv * vv) * tau) / (vv * np.sqrt(tau))) * np.exp(-C.Q * tau)
    direct = d1(vh)
    got = B["delta"].numpy()[i, t] + zc
    rows.append(dict(check="收盘：数据 delta + 移动 vs 直接按 σ̂ 算的 BS delta（抽 2 万，最大差）", value=float(np.abs(got - direct).max())))
    rows.append(dict(check="收盘：σ̂/σ 的中位数 / 最小 / 最大（手续费、收盘）", value=f"{np.median(vh / v):.4f} / {np.min(vh / v):.4f} / {np.max(vh / v):.4f}"))
    rows.append(dict(check="收盘：移动的中位数 / 5% / 95% 分位（股数，占名义本金能买的股数）", value=f"{np.median(zc):+.4f} / {np.quantile(zc, .05):+.4f} / {np.quantile(zc, .95):+.4f}"))
    hv = I["have"].numpy()
    ii, tt = np.where(hv)
    s = rng.choice(len(ii), 20000, replace=False)
    ii, tt = ii[s], tt[s]
    kk = rng.integers(0, E.FI.NK, len(ii))
    got, direct = [], []
    for day in np.unique(tt):
        sel = tt == day
        zci = E.leland_intra(D, int(day), K_FEE, DT_30).numpy()
        tgt = I["D"].numpy()[ii[sel], day, kk[sel]] + zci[ii[sel], kk[sel]]
        pv = day - 1
        xk = B["S"].numpy().astype(np.float64)[ii[sel], day] * I["R"].numpy()[ii[sel], day, kk[sel]]
        tau = C.CALL_T - np.clip(Z["day"][ii[sel], pv], 0, 10 ** 6) / C.DAYS
        v = np.maximum(Z["vol"][ii[sel], pv], 0.05)
        vh = v * np.sqrt(1 + np.sqrt(2 / np.pi) * K_FEE / (v * np.sqrt(DT_30)))
        got.append(tgt)
        direct.append(norm.cdf((np.log(xk / C.CALL_K) + (C.R - C.Q + 0.5 * vh * vh) * tau) / (vh * np.sqrt(tau))) * np.exp(-C.Q * tau))
    rows.append(dict(check="检查点：盘中数组 D + 移动 vs 直接按 σ̂ 算的 BS delta（抽 2 万，最大差）", value=float(np.abs(np.concatenate(got) - np.concatenate(direct)).max())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_engine.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


# ─────────────────────────── 评价 ───────────────────────────
def evaluate():
    from . import final_core as FC
    from . import final_eval as FE
    torch.set_num_threads(4)
    H = rules()
    rows, pooled, own711, chk = [], {h: [] for h in H}, [], []
    for name in E.SETS["call"]["late"]:
        D = E.load("call", name, "late")
        B, meta = D["B"], D["meta"]
        own = FE.own_ret(B)
        grp = np.array([GRP.get((str(s), k), "711 其余月份") for s, k in zip(meta["sample"], meta.kind)])
        old = np.load(E.OUT / f"pnl_call_late_{name}.npz")
        res = {}
        t0 = time.time()
        with torch.no_grad():
            for h, (kind, prm, intra) in H.items():
                o = E.pnl(D, kind, prm, intra=intra)
                res[h] = {k: v.double().numpy() for k, v in o.items()}
                print(name, h, f"{time.time() - t0:.0f}s", flush=True)
        for h in (BASE, D30):
            chk.append(dict(set=name, rule=h, max_diff_vs_178b_bp=float(np.abs(res[h]["p"] - old[h].astype(np.float64)).max()) * 1e4))
        np.savez_compressed(OUT / f"pnl_{name}.npz", **{h: r["p"].astype(np.float32) for h, r in res.items()})
        for g in G4:
            idx = np.where(grp == g)[0]
            ok = np.isfinite(own[idx])
            for h, o in res.items():
                x = o["p"][idx] * 1e4
                rows.append(dict(set=name, group=g, rule=h, n=len(idx), sum=x.sum(), sumsq=(x ** 2).sum(),
                                 cost=o["c"][idx].sum() * 1e4, fee=o["c_fee"][idx].sum() * 1e4, imp=o["c_imp"][idx].sum() * 1e4,
                                 turnover=o["v_all"][idx].sum(), over=o["dev"][idx].sum() * 100, ntr=o["ntr"][idx].sum()))
        sel711 = (meta["sample"].astype(str) == "711").values
        for h, o in res.items():
            pooled[h].append(dict(x=o["p"] * 1e4, grp=grp, own=own))
        own711.append(own[sel711])
        del D, res
    pd.DataFrame(chk).to_csv(OUT / "check_vs178b.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(chk).to_string(index=False))
    # 四组：把两个数据集接起来（同 final_report30c 的口径：一组的合约来自两个数据集）
    T = []
    for h in H:
        X = np.concatenate([p["x"] for p in pooled[h]])
        Gr = np.concatenate([p["grp"] for p in pooled[h]])
        Ow = np.concatenate([p["own"] for p in pooled[h]])
        for g in G4 + ["711 只三组合起来"]:
            sel = (Gr != "另外 249 只 1 月起息") if g == "711 只三组合起来" else (Gr == g)
            x, ow = X[sel], Ow[sel]
            ok = np.isfinite(ow)
            r = [w for w in rows if w["rule"] == h and (w["group"] == g or (g == "711 只三组合起来" and w["group"] != "另外 249 只 1 月起息"))]
            n = sum(w["n"] for w in r)
            T.append(dict(rule=h, group=g, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - FE.C_SD * x.std(), cvar5=FC.cvar(x),
                          slope=float(np.polyfit(ow[ok], x[ok], 1)[0]), cost=sum(w["cost"] for w in r) / n, fee=sum(w["fee"] for w in r) / n,
                          imp=sum(w["imp"] for w in r) / n, turnover=sum(w["turnover"] for w in r) / n, over_pct=sum(w["over"] for w in r) / n,
                          trade_days=sum(w["ntr"] for w in r) / n))
    T = pd.DataFrame(T)
    T.to_csv(OUT / "table.csv", index=False, encoding="utf-8-sig")
    b = T[T.rule == BASE].set_index("group")
    J = []
    for h in H:
        if h == BASE:
            continue
        x = T[T.rule == h].set_index("group")
        ds = (x.score - b.score).loc[G4].values
        c1 = bool((ds > 0).all())
        c2 = bool((x.slope.abs() <= b.slope.abs()).loc[G4].all())
        J.append(dict(rule=h, d_score=" ".join(f"{v:+.1f}" for v in ds), d_mean=" ".join(f"{v:+.1f}" for v in (x["mean"] - b["mean"]).loc[G4]),
                      d_sd=" ".join(f"{v:+.1f}" for v in (x.sd - b.sd).loc[G4]), d_cvar5=" ".join(f"{v:+.1f}" for v in (x.cvar5 - b.cvar5).loc[G4]),
                      d_cost=" ".join(f"{v:+.1f}" for v in (x.cost - b.cost).loc[G4]), d_turnover_pct=" ".join(f"{v:+.2%}" for v in (x.turnover / b.turnover - 1).loc[G4]),
                      over_pct=" ".join(f"{v:+.2f}" for v in x.over_pct.loc[G4]), slope=" ".join(f"{v:.1f}" for v in x.slope.loc[G4]),
                      slope_base=" ".join(f"{v:.1f}" for v in b.slope.loc[G4]), crit1=c1, crit2=c2, both=c1 and c2,
                      d_score_711=float(x.score["711 只三组合起来"] - b.score["711 只三组合起来"]), d_mean_711=float(x["mean"]["711 只三组合起来"] - b["mean"]["711 只三组合起来"])))
    J = pd.DataFrame(J)
    J.to_csv(OUT / "judge.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    print(J.to_string(index=False))


def split():
    """看了结果以后加的描述（独立核对第 1 条）：比每日 delta 的逐份均值差，按涨跌、起息年、按存续期涨跌的五分位拆；
    再看"逐日涨跌加起来是不是比整段涨跌大"（方差比 = 整段对数涨跌² 的均值 ÷ 逐日对数涨跌² 之和的均值，随机游走约为 1）。"""
    from . import final_core as FC
    from . import final_eval as FE
    X, OWN, GR, YR, QV = {}, [], [], [], []
    for name in E.SETS["call"]["late"]:
        B, meta = FC.load(name)
        idx = np.load(E.FI.OUT / f"intra_{name}.npz")["idx"]
        B = FC.sub(B, torch.from_numpy(idx))
        meta = meta.iloc[idx].reset_index(drop=True)
        own = FE.own_ret(B)
        S, roll, m = B["S"].numpy().astype(np.float64), B["roll"].numpy().copy(), B["mask"].numpy()
        roll[:, 0] = 0
        end = np.where(roll.max(1) > 0, roll.argmax(1), m.sum(1).astype(int) - 1)
        r = np.diff(np.log(S), axis=1)
        live = np.arange(1, S.shape[1])[None, :] <= end[:, None]
        QV.append(np.where(live, r * r, 0.0).sum(1))
        z = np.load(OUT / f"pnl_{name}.npz")
        for h in z.files:
            X.setdefault(h, []).append(z[h].astype(np.float64) * 1e4)
        OWN.append(own)
        GR.append(np.array([GRP.get((str(s), k), "711 其余月份") for s, k in zip(meta["sample"], meta.kind)]))
        YR.append(meta.window.astype(str).str[:4].values)
        del B
    X = {h: np.concatenate(v) for h, v in X.items()}
    own, gr, yr, qv = (np.concatenate(v) for v in (OWN, GR, YR, QV))
    b, s711 = X[BASE], gr != "另外 249 只 1 月起息"
    U, Y, Q = [], [], []
    qs = pd.qcut(own[s711], 5, labels=False)
    for h in X:
        if h == BASE:
            continue
        d = X[h] - b
        for half, sel in (("上涨", own > 0), ("下跌", own <= 0), ("全部", np.ones_like(own, bool))):
            for g, gs in (("711 三组", s711), ("另外 249 只", ~s711)):
                k = sel & gs
                U.append(dict(rule=h, half=half, group=g, n=int(k.sum()), d_mean=d[k].mean(), se=d[k].std() / np.sqrt(k.sum())))
        Y.append(dict(rule=h, **{y: round(d[(yr == y) & s711].mean(), 2) for y in sorted(set(yr))}))
        dd = d[s711]
        Q.append(dict(rule=h, **{f"Q{q + 1}": dd[qs == q].mean() for q in range(5)}, corr_with_qv_minus_own2=float(np.corrcoef(dd, qv[s711] - own[s711] ** 2)[0, 1])))
    pd.DataFrame(U).to_csv(OUT / "updown.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(Y).to_csv(OUT / "by_year.csv", index=False, encoding="utf-8-sig")
    Qd = pd.DataFrame(Q)
    Qd.to_csv(OUT / "by_own_quintile.csv", index=False, encoding="utf-8-sig")
    lo = [round(float(own[s711][qs == q].min()), 3) for q in range(5)]
    vr = {g: float((own[gr == g] ** 2).mean() / qv[gr == g].mean()) for g in G4}
    json.dump(dict(quintile_lower_edge=lo, variance_ratio=vr), open(OUT / "by_own_quintile_info.json", "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(Y).to_string(index=False))
    print(Qd.round(2).to_string(index=False))
    print("五分位下沿（存续期对数涨跌）", lo)
    print("方差比（整段² ÷ 逐日² 之和）", {k: round(v, 3) for k, v in vr.items()})


if __name__ == "__main__":
    {"paper": paper, "rate": rate, "check": check, "eval": evaluate, "split": split}[sys.argv[1]]()
