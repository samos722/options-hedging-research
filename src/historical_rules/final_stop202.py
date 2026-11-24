"""第 202 步（研究日志第 202 步登记，11-17 15:49）：推荐规则 + 止损线（我设计的，用户 11-17"你想办法设计一下规则"）。
底下的带 = 两条推荐的 WW 带（雪球每 30 分钟 γ100、只在收盘 γ1000；call 两个版本 γ1000），γ 不重选；
A 的累加同第 199 步，A ≤ −L 就调到 δ，否则照 WW 带；A 只在持仓回到 δ 时清零（引擎 final_intraday178 的 kind "ww_stop"）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_stop202 check PROD
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_stop202 eval PROD
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_stop202 split PROD
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_intraday178 as E
from .p3 import OUTD

assert not E.SPREAD, "要用第 178b 步的口径：S178_SPREAD=0"
OUT = OUTD / "final_stop202"
OUT.mkdir(exist_ok=True)
P199 = OUTD / "final_stop199"
LS = (2, 5, 10, 20, 50, 100, 200, 500)                          # 止损线，bp（按名义本金），同第 199 步
BASE, D30 = "每日 delta｜收盘", "每 30 分钟调到 delta｜盘中"
GAM = {"sb": {"收盘": 1000.0, "每 30 分钟": 100.0}, "call": {"收盘": 1000.0, "每 30 分钟": 1000.0}}     # 两条推荐规则的 γ（最终方案第七节 11-14 22:41；call 报告）
GRP = {("711", "1 月起息"): "711 1 月起息", ("711", "7 月起息"): "711 7 月起息", ("另外249", "1 月起息"): "另外 249 只 1 月起息"}
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
C_SD = 1.5
VERS = (("收盘", False), ("每 30 分钟", True))


def rec_name(prod, ver):
    return f"推荐 WW γ{GAM[prod][ver]:g}｜{ver}"


def rules(prod):
    H = {BASE: ("daily", {}, False), D30: ("d30", {}, True)}
    for ver, intra in VERS:
        g = GAM[prod][ver]
        H[rec_name(prod, ver)] = ("ww", dict(ww_gamma=g), intra)
        for L in LS:
            H[f"推荐 + 止损线 {L}bp｜{ver}"] = ("ww_stop", dict(ww_gamma=g, L=L * 1e-4), intra)
    return H


# ─────────────────────────── 检查 ───────────────────────────
def _np_close(D, L, gam, idx):
    """检查 3：numpy 逐日独立重算只在收盘的 WW 带 + 止损线（主口径），照 final_core.pnl 的记账：期权损益 + 股票损益 − 融资 − 手续费 − 冲击；
    涨跌停、2 倍上限、7 天规则、结束日；A 只在持仓回到 δ 时清零。返回逐份损益、调仓天数。"""
    from . import final_core as FC
    B = D["B"]
    g = lambda k: B[k].numpy().astype(np.float64)[idx]
    S, d, lim, sd, adv, m, roll, opt, hs = (g(k) for k in ("S", "delta", "lim", "sd", "adv", "mask", "roll", "opt", "hs"))
    n, T = S.shape
    cap, Y, qs, NOT = C.DELTA_CAP, C.IMPACT_CAL["eta"], C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"]
    scale = (FC.LAM_BAR / C.FEE_SELL * 1000.0 / gam) ** (1.0 / 3.0)
    out, ntr = np.zeros(n), np.zeros(n)
    for i in range(n):
        q_prev, last, A, tref, sref, P = 0.0, 0.0, 0.0, 0.0, S[i, 0], 0.0
        for t in range(T):
            tgt = min(max(d[i, t], -cap), cap)
            if t == 0:
                q = tgt
            else:
                if m[i, t] > 0:
                    A += (q_prev - tref) * (S[i, t] - sref)
                if A <= -L:
                    q = tgt
                else:
                    h = hs[i, t] * scale
                    q = min(max(q_prev, tgt - h), tgt + h)
                if FC.MAX_IDLE and t - last >= FC.MAX_IDLE:
                    q = tgt
                if roll[i, t] > 0:
                    q = tgt
            q = min(max(q, -cap), cap)
            if FC.LIMITS:
                if lim[i, t] > 0:
                    q = min(q, q_prev)
                if lim[i, t] < 0:
                    q = max(q, q_prev)
            if not m[i, t] > 0:
                q = q_prev
            tr = q - q_prev
            if tr != 0 and m[i, t] > 0:
                last = float(t)
                ntr[i] += 1
            if m[i, t] > 0:
                if q == tgt:
                    A = 0.0
                tref, sref = tgt, S[i, t]
            notl = abs(tr) * S[i, t]
            phi = notl * NOT / adv[i, t]
            imp = Y * sd[i, t] * np.sqrt(phi + 1e-10) * min(np.sqrt((phi + 1e-10) / qs), 1.0)
            fee = C.FEE_BUY if tr > 0 else C.FEE_SELL
            c = (fee + imp) * notl * m[i, t]
            hed = (q_prev * (S[i, t] - S[i, t - 1]) - C.R * FC.DT * q_prev * S[i, t - 1]) if t > 0 else 0.0
            P += (opt[i, t] + hed) * m[i, t] - c
            q_prev = q
        out[i] = P
    return out, ntr


def check(prod):
    torch.set_num_threads(4)
    rows = []
    name = E.SETS[prod]["late"][0]
    D = E.load(prod, name, "late")
    B = D["B"]
    n0 = B["S"].shape[0]
    with torch.no_grad():
        # 1. L 很大 = 推荐规则本身
        for ver, intra in VERS:
            g = GAM[prod][ver]
            a = E.pnl(D, "ww_stop", dict(ww_gamma=g, L=1e10), intra=intra)
            b = E.pnl(D, "ww", dict(ww_gamma=g), intra=intra)
            rows.append(dict(check=f"检查 1：L 很大 vs 推荐 WW γ{g:g}｜{ver}（逐份最大差，bp）", value=float((a["p"] - b["p"]).abs().max()) * 1e4))
            rows.append(dict(check=f"检查 1：L 很大｜{ver} 止损成交次数（应为 0）", value=float((a["n_stop_open"] + a["n_stop_in"] + a["n_stop_close"]).sum())))
            rows.append(dict(check=f"检查 1：L 很大｜{ver} 调仓天数差（应为 0）", value=float((a["ntr"] - b["ntr"]).abs().max())))
        # 2. 原有规则不变：每日 delta、第 199 步两条
        z = np.load(P199 / f"pnl_{prod}_late.npz")
        for h, kind, prm, intra in ((BASE, "daily", {}, False), ("止损线 20bp｜收盘", "stop", dict(L=20e-4), False), ("止损线 10bp｜每 30 分钟", "stop", dict(L=10e-4), True)):
            o = E.pnl(D, kind, prm, intra=intra)
            rows.append(dict(check=f"检查 2：{h} vs 第 199 步存下的（第一批 {n0} 份，逐份最大差，bp）", value=float(np.abs(o["p"].double().numpy() * 1e4 - z[h][:n0].astype(np.float64)).max())))
        o = E.pnl(D, "ww_stop", dict(ww_gamma=GAM[prod]["收盘"], L=20e-4), intra=False)
    # 3. numpy 独立重算只在收盘版
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n0, 200, replace=False))
    ref, ntr = _np_close(D, 20e-4, GAM[prod]["收盘"], idx)
    got = o["p"].double().numpy()[idx]
    rows.append(dict(check="检查 3：numpy 独立重算只在收盘 L = 20bp（抽 200 份，逐份最大差，bp）", value=float(np.abs(got - ref).max()) * 1e4))
    rows.append(dict(check="检查 3：调仓天数逐份最大差", value=float(np.abs(o["ntr"].numpy()[idx] - ntr).max())))
    rows.append(dict(check="描述：只在收盘 L = 20bp 每份止损成交次数（第一批）", value=float(o["n_stop_close"].mean())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"check_{prod}.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


# ─────────────────────────── 评价 ───────────────────────────
KEYS = (("p", "p"), ("c", "c"), ("fee", "c_fee"), ("imp", "c_imp"), ("ntr", "ntr"), ("nin", "n_in"), ("so", "n_stop_open"), ("si", "n_stop_in"), ("sc", "n_stop_close"))


def _run(prod, part):
    from . import final_eval as FE
    H = rules(prod)
    res = {h: {k: [] for k, _ in KEYS} | dict(grp=[], own=[]) for h in H}
    for name in E.SETS[prod][part]:
        D = E.load(prod, name, part)
        B, meta = D["B"], D["meta"]
        own = FE.own_ret(B)
        grp = (np.array([GRP.get((str(s), k), "711 其余月份") for s, k in zip(meta["sample"], meta.kind)]) if part == "late"
               else np.full(len(meta), "早期"))
        t0 = time.time()
        with torch.no_grad():
            for h, (kind, prm, intra) in H.items():
                o = E.pnl(D, kind, prm, intra=intra)
                for k_, v in KEYS:
                    res[h][k_].append(o[v].double().numpy() * (1e4 if k_ in ("p", "c", "fee", "imp") else 1))
                res[h]["grp"].append(grp)
                res[h]["own"].append(own)
                print(prod, part, name, h, f"{time.time() - t0:.0f}s", flush=True)
        del D
    return {h: {k: np.concatenate(v) for k, v in r.items()} for h, r in res.items()}


def _stats(r, sel):
    x, ow = r["p"][sel], r["own"][sel]
    ok = np.isfinite(ow)
    xs = np.sort(x)
    return dict(n=int(sel.sum()), mean=x.mean(), sd=x.std(), score=x.mean() - C_SD * x.std(), cvar5=xs[: max(1, int(round(0.05 * len(xs))))].mean(),
                slope=float(np.polyfit(ow[ok], x[ok], 1)[0]), cost=r["c"][sel].mean(), fee=r["fee"][sel].mean(), imp=r["imp"][sel].mean(),
                trade_days=r["ntr"][sel].mean(), intra_days=r["nin"][sel].mean(),
                stop_open=r["so"][sel].mean(), stop_in=r["si"][sel].mean(), stop_close=r["sc"][sel].mean())


def evaluate(prod):
    torch.set_num_threads(4)
    H = rules(prod)
    Er = _run(prod, "early")
    Es = pd.DataFrame([dict(rule=h, **_stats(r, np.ones(len(r["p"]), bool))) for h, r in Er.items()])
    Es["version"] = Es.rule.str.split("｜").str[1]
    Es["selected"] = False
    st = Es[Es.rule.str.startswith("推荐 + 止损线")]
    for v, g in st.groupby("version"):
        Es.loc[g.score.idxmax(), "selected"] = True
    Es.to_csv(OUT / f"early_{prod}.csv", index=False, encoding="utf-8-sig")
    Lr = _run(prod, "late")
    np.savez_compressed(OUT / f"pnl_{prod}_late.npz", **{h: r["p"].astype(np.float32) for h, r in Lr.items()},
                        _grp=Lr[BASE]["grp"], _own=Lr[BASE]["own"].astype(np.float32))
    np.savez_compressed(OUT / f"cost_{prod}_late.npz", **{f"{h}#{k}": r[k].astype(np.float32) for h, r in Lr.items() for k in ("fee", "imp", "ntr", "so", "si", "sc")})
    T = []
    for h, r in Lr.items():
        for g in G4 + ["711 只三组合起来"]:
            sel = (r["grp"] != "另外 249 只 1 月起息") if g == "711 只三组合起来" else (r["grp"] == g)
            T.append(dict(rule=h, group=g, **_stats(r, sel)))
    T = pd.DataFrame(T)
    b = T[T.rule == BASE].set_index("group")
    for c in ("mean", "sd", "score", "cvar5", "cost", "fee", "imp"):
        T[f"d_{c}"] = T[c].values - b.loc[T.group, c].values
    T["dev_pnl"] = T.d_mean + T.d_cost                                 # 多出来的偏离盈亏 = 均值差 + 多付的成本（同第 199 步）
    T.to_csv(OUT / f"table_{prod}.csv", index=False, encoding="utf-8-sig")
    judged = list(Es[Es.selected].rule) + [rec_name(prod, v) for v, _ in VERS]
    J = []
    for h in dict.fromkeys(judged):
        x = T[T.rule == h].set_index("group")
        ds = (x.score - b.score).loc[G4].values
        c1 = bool((ds > 0).all())
        c2 = bool((x.slope.abs() <= b.slope.abs()).loc[G4].all())
        f = lambda s_: " ".join(f"{v:+.1f}" for v in s_.loc[G4])
        J.append(dict(rule=h, selected=h in set(Es[Es.selected].rule), d_score=f(x.score - b.score), d_mean=f(x["mean"] - b["mean"]), d_sd=f(x.sd - b.sd),
                      d_cvar5=f(x.cvar5 - b.cvar5), d_cost=f(x.cost - b.cost), dev_pnl=f(x.dev_pnl), trade_days=f(x.trade_days),
                      slope=f(x.slope), slope_base=f(b.slope), crit1=c1, crit2=c2, both=c1 and c2,
                      d_score_711=float(x.score["711 只三组合起来"] - b.score["711 只三组合起来"])))
    J = pd.DataFrame(J)
    J.to_csv(OUT / f"judge_{prod}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    print(Es[["rule", "score", "mean", "sd", "trade_days", "stop_open", "stop_in", "stop_close", "selected"]].round(2).to_string(index=False))
    print(J.to_string(index=False))
    t7 = T[T.group == "711 只三组合起来"][["rule", "d_mean", "d_cost", "d_fee", "d_imp", "dev_pnl", "d_sd", "d_cvar5", "d_score", "trade_days", "intra_days", "stop_open", "stop_in", "stop_close"]]
    print(t7.round(2).to_string(index=False))


def split(prod):
    """涨跌拆开、按起息年拆开（711 只三组合起来，比每日 delta）：判定的规则 + 推荐规则本身。"""
    z = np.load(OUT / f"pnl_{prod}_late.npz")
    grp, own = z["_grp"], z["_own"].astype(np.float64)
    J = pd.read_csv(OUT / f"judge_{prod}.csv")
    s711 = grp != "另外 249 只 1 月起息"
    b = z[BASE].astype(np.float64)
    rows = []
    for h in list(J.rule):
        x = z[h].astype(np.float64)
        for half, sel in (("上涨", own > 0), ("下跌", own <= 0)):
            k = sel & s711
            rows.append(dict(rule=h, half=half, n=int(k.sum()), d_mean=(x[k] - b[k]).mean(), d_sd=x[k].std() - b[k].std()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"updown_{prod}.csv", index=False, encoding="utf-8-sig")
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    {"check": check, "eval": evaluate, "split": split}[sys.argv[1]](sys.argv[2])
