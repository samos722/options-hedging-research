"""第 180 步（研究日志第 180 步登记，11-12 02:27）：call 上补做 B 路线的 5 个回归（Ruf & Wang 2022；final_b.METHODS 原样），
只在收盘 / 每 30 分钟两种频率、各自加不加 WW 带（同第 178c 步）。成本同第 178b 步（盘中不加半个价差）。

S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 build [进程数] [名字 ...]   # 逐日 BS 敏感度 + 日期 → greeks_{real,fresh,hist}.npz
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 check0    # 开跑前：重建的 S、期权损益、delta 跟 dl9_call172_* 一致；vega、vanna 跟数值差分一致
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 fit       # 滚动窗口拟合 → coef.csv、mshe.csv、targets_{real,fresh}.npz
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 intra     # 盘中检查点上的目标 → intra_{set}.npz
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 check     # 登记的检查 (a)–(c)
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 eval SET  # 评价（SET = call172_real / call172_fresh）→ table_{set}.csv、pnl_{set}.npz
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 summary   # 判定、换目标的效果、涨跌拆开
S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_callb180 sens SET  # 敏感性 → sens_{set}.csv

改动（相对第 148b 步，见登记）：敏感度用 BS 解析式（vanna = −φ(d1)·d2/σ）；只有一种状态，不分敲入；τ = 1 − 已过交易日 / 252。
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from . import config as C
from . import final_intraday176 as FI
from . import final_intraday178 as F8
from .p3 import OUTD

OUT = OUTD / "final_callb180"
SETS = ("call172_real", "call172_fresh")
ARR = ("S", "opt", "delta", "roll", "dx", "gx", "vg", "va", "d", "vol", "x")
HIST_MONTHS = [f"{y}-{m:02d}" for y in (2016, 2017) for m in range(1, 13)] + ["2018-01", "2018-07", "2019-01", "2019-07", "2020-01", "2020-07"]
VERS = {"收盘": ("daily", {}, False), "每 30 分钟": ("d30", {}, True),
        "+ WW 带｜收盘": ("ww", dict(ww_gamma=1000.0), False), "+ WW 带｜盘中": ("ww", dict(ww_gamma=1000.0), True)}
REF = {"收盘": "每日 delta｜收盘", "每 30 分钟": "每 30 分钟调到 delta｜盘中", "+ WW 带｜收盘": "WW γ1000｜收盘", "+ WW 带｜盘中": "WW γ1000｜盘中"}


def methods():
    from . import final_b as FB
    return FB.METHODS


def rule_name(m, v):
    return f"B {m}｜{v}" if v in ("收盘", "每 30 分钟") else f"B {m} {v}"


# ─────────────────────────── BS 敏感度 ───────────────────────────
def tau_of(d):
    return np.maximum(C.DAYS * C.CALL_T - np.asarray(d, np.float64), 1.0) / C.DAYS


def bs_all(x, tau, vol):
    """BS（同 pricing.bs_call_greeks）：价格、delta、gamma、vega，加 vanna = ∂delta/∂σ = −e^{−qτ}·φ(d1)·d2/σ。"""
    from .pricing import bs_call_greeks
    v, d, g, vg = bs_call_greeks(x, tau, vol)
    tau = np.maximum(tau, 1e-8)
    sq = vol * np.sqrt(tau)
    d1 = (np.log(x / C.CALL_K) + (C.R - C.Q + 0.5 * vol ** 2) * tau) / sq
    va = -np.exp(-C.Q * tau) * norm.pdf(d1) * (d1 - sq) / vol
    return np.asarray(v, float), np.asarray(d, float), np.asarray(g, float), np.asarray(vg, float), va


# ─────────────────────────── 重建真实路径（同 final_b._rec_b，换成 call） ───────────────────────────
def _rec_c(p, F, lim, real, meta):
    """替换 p3_dl9._rec：只留一步对冲要用的列。结束以后（roll 且 t > 0）敏感度记 0（_call_path 已把 delta_x、gamma_x、vega 从结束日起清零）。"""
    n = len(p)
    after = p.roll.values.astype(bool) & (np.arange(n) > 0)
    tau = C.CALL_T - p.d.values / C.DAYS
    va = np.zeros(n)
    ok = ~after
    va[ok] = bs_all(p.x.values[ok], tau[ok], p.vol.values[ok])[4]
    f = lambda v: np.asarray(v, np.float32)
    return dict(meta, S=f(p.S.values), opt=f(p.opt_pnl.values), delta=f(p.q_target.values), roll=f(p.roll.values.astype(float)),
                dx=f(np.where(after, 0.0, p.delta_x.values)), gx=f(np.where(after, 0.0, p.gamma_x.values)), vg=f(np.where(after, 0.0, p.vega.values)),
                va=f(va), d=f(p.d.values), vol=f(p.vol.values), x=f(p.x.values),
                date=np.asarray(p.index.strftime("%Y%m%d").astype(int), np.int32))


def _init(hist=False):
    from . import final_call172 as F172
    from . import p3_dl9 as D9
    F172._init_real()
    D9._rec = _rec_c
    if hist:
        from . import p3_step60 as S60
        S60.MONTHS = HIST_MONTHS


def _init_hist():
    _init(True)


def _save(recs, name):
    from . import p3_dl4 as D4
    T = D4.TMAX
    n = len(recs)
    arr = {k: np.zeros((n, T), np.float32) for k in ARR}
    arr["mask"] = np.zeros((n, T), np.float32)
    arr["date"] = np.zeros((n, T), np.int32)
    for i, r in enumerate(recs):
        m = min(len(r["S"]), T)
        for k in ARR + ("date",):
            arr[k][i, :m] = r[k][:m]
        arr["mask"][i, :m] = 1
    meta = pd.DataFrame([{k: r[k] for k in ("sample", "kind", "code", "window", "seed", "market", "end")} for r in recs])
    np.savez_compressed(OUT / f"greeks_{name}.npz", **arr)
    meta.to_csv(OUT / f"greeks_{name}_meta.csv", index=False)
    print(name, n, meta.groupby(["sample", "kind"]).size().to_dict(), flush=True)


def build(procs=6, only=None):
    from . import final_call172 as F172
    from . import grid711 as G
    from .clv_holdout import holdout_codes
    from .p3_step55 import TEST
    OUT.mkdir(parents=True, exist_ok=True)
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    hold = holdout_codes()
    phases = [("real", [(c, "711", "1 月起息", "real", -1, TEST[("711", "1 月起息")]) for c in main] +
               [(c, "711", "7 月起息", "real", -1, TEST[("711", "7 月起息")]) for c in main] +
               [(c, "另外249", "1 月起息", "real", -1, TEST[("另外249", "1 月起息")]) for c in hold], _init),
              ("fresh", [(c, "711", "其余月份", "real", -1, None) for c in main], _init),
              ("hist", [(c, "711", "其余月份", "real", -1, None) for c in main], _init_hist)]
    for name, js, ini in phases:
        if only and name not in only:
            continue
        if (OUT / f"greeks_{name}.npz").exists():
            print(name, "已有，跳过", flush=True)
            continue
        t0 = time.time()
        with Pool(procs, initializer=ini) as pool:
            recs = [r for rr in pool.imap_unordered(F172._one, js, chunksize=4) for r in rr]
        if name == "hist":
            for r in recs:
                r["kind"] = "拟合用"
        _save(recs, name)
        del recs
        print("  ", name, round(time.time() - t0), "秒", flush=True)


def load(name):
    z = dict(np.load(OUT / f"greeks_{name}.npz"))
    meta = pd.read_csv(OUT / f"greeks_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    return z, meta


def _key(mm):
    return mm["sample"].astype(str) + "|" + mm["kind"] + "|" + mm["code"].astype(str) + "|" + mm["window"].astype(str)


def _align(name):
    """greeks_{name} 的第 j[r] 份 = dl9_call172_{name} 的第 r 份。"""
    z, meta = load(name)
    rm = pd.read_csv(OUTD / f"dl9_call172_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    pos = pd.Series(np.arange(len(meta)), index=_key(meta))
    assert pos.index.is_unique and len(meta) == len(rm)
    return z, meta, rm, pos.loc[_key(rm).values].values


def check0():
    """开跑前的检查：1. S、期权损益、delta、mask 跟 dl9_call172_* 逐份一致；dx 截断后 = dl9 delta；
    2. vega 跟 BS 价格对 σ 的中心差分、vanna 跟 BS delta 对 σ 的中心差分一致；存的 dx、gx、vg 跟 BS 式子现算一致；3. hist 各起息月份数。"""
    from .pricing import bs_call_greeks
    rows = []
    for name in ("real", "fresh"):
        z, meta, rm, j = _align(name)
        with np.load(OUTD / f"dl9_call172_{name}.npz") as w:
            ref = {k: w[k] for k in ("S", "opt", "delta", "mask")}
        for k in ("S", "opt", "delta", "mask"):
            rows.append(dict(check=f"{name}：{k} 跟 dl9_call172 最大差", value=float(np.abs(z[k][j] - ref[k]).max())))
        live = (z["mask"] > 0) & ~((z["roll"] > 0) & (np.arange(z["S"].shape[1])[None, :] > 0))
        rows.append(dict(check=f"{name}：存续日 dx 截断后 − dl9 delta（最大差）",
                         value=float(np.abs(np.clip(z["dx"][j], -C.DELTA_CAP, C.DELTA_CAP) - ref["delta"])[live[j]].max())))
        rows.append(dict(check=f"{name}：dl9 delta 有截断（>2）的存续日占比", value=float((np.abs(z["dx"]) > C.DELTA_CAP)[live].mean())))
    z, meta = load("fresh")
    rng = np.random.default_rng(0)
    live = (z["mask"] > 0) & ~((z["roll"] > 0) & (np.arange(z["S"].shape[1])[None, :] > 0))
    a, b = np.where(live)
    s = rng.choice(len(a), 20000, replace=False)
    a, b = a[s], b[s]
    x, tau, vol = z["x"][a, b].astype(np.float64), tau_of(z["d"][a, b]), z["vol"][a, b].astype(np.float64)
    v, d, g, vg, va = bs_all(x, tau, vol)
    h = 1e-4
    fd_v = (bs_call_greeks(x, tau, vol + h)[0] - bs_call_greeks(x, tau, vol - h)[0]) / (2 * h)
    fd_va = (bs_call_greeks(x, tau, vol + h)[1] - bs_call_greeks(x, tau, vol - h)[1]) / (2 * h)
    rel = lambda e, r: float(np.max(np.abs(e - r)) / max(np.max(np.abs(r)), 1e-12))
    rows.append(dict(check="vega − 价格对 σ 的中心差分（最大差 / 最大 |vega|）", value=rel(vg, fd_v)))
    rows.append(dict(check="vanna − delta 对 σ 的中心差分（最大差 / 最大 |vanna|）", value=rel(va, fd_va)))
    for k, r in (("dx", d), ("gx", g), ("vg", vg), ("va", va)):
        rows.append(dict(check=f"存的 {k} − BS 式子现算（最大差 / 最大绝对值）", value=rel(z[k][a, b].astype(np.float64), r)))
    rows.append(dict(check="vanna 的 1% / 50% / 99% 分位", value=str(np.round(np.quantile(va, [0.01, 0.5, 0.99]), 3))))
    zh, mh = load("hist")
    rows.append(dict(check="hist 份数（按起息月）", value=str(mh.window.astype(str).value_counts().sort_index().to_dict())))
    rows.append(dict(check="hist 最早 / 最晚日期", value=f"{int(zh['date'][zh['mask'] > 0].min())} / {int(zh['date'][zh['mask'] > 0].max())}"))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "check0.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.max_colwidth", 200)
    print(K.to_string(index=False))


# ─────────────────────────── 一步样本、滚动窗口、回归（同 final_b.samples / fit，去掉敲入的分开估计） ───────────────────────────
def samples(name, z=None, meta=None):
    if z is None:
        z, meta = load(name)
    S, m, roll = z["S"], z["mask"] > 0, z["roll"] > 0
    N, TT = S.shape
    t = np.arange(TT)
    after = roll & (t[None, :] > 0)
    end = np.where(after.any(1), after.argmax(1), m.sum(1) - 1)
    ok = (t[None, :] < end[:, None]) & m & np.roll(m, -1, 1)
    ok[:, -1] = False
    i, tt = np.where(ok)
    tau = tau_of(z["d"][i, tt])
    s0 = S[i, tt].astype(np.float64)
    out = dict(i=i, t=tt, y=z["opt"][i, tt + 1].astype(np.float64), x=(S[i, tt + 1] - s0 * (1 + C.R / C.DAYS)).astype(np.float64),
               dx=z["dx"][i, tt].astype(np.float64), vg=z["vg"][i, tt].astype(np.float64), gx=z["gx"][i, tt].astype(np.float64),
               va=z["va"][i, tt].astype(np.float64), S=s0, tau=tau, date=z["date"][i, tt], date1=z["date"][i, tt + 1],
               hold=(meta["sample"].astype(str).values[i] == "另外249"), ev=(tt + 1 == end[i]),
               late=(meta.window.astype(str).values[i] >= "2021"))
    k = out["vg"] / (np.sqrt(tau) * s0)
    out.update(hw0=k, hw1=k * out["dx"], hw2=k * out["dx"] ** 2)
    return out


def fit():
    from . import final_b as FB
    M = methods()
    D = {n: samples(n) for n in ("real", "fresh", "hist")}
    dates = np.unique(np.concatenate([d["date"] for d in D.values()] + [d["date1"] for d in D.values()]))
    pos = {d: k for k, d in enumerate(dates)}
    first = min(int(d["date"].min()) for d in D.values())
    s_star = pos[first] + FB.IS_DAYS
    starts = list(range(s_star, len(dates), FB.OOS_DAYS))
    sb = pd.read_csv(FB.OUT / "coef.csv")
    sb_starts = sorted(sb.start.unique())
    print("交易日", len(dates), "最早", first, "；第一个样本外窗口从", dates[s_star], "开始，共", len(starts), "个窗口；雪球第 148b 步：",
          sb_starts[0], "开始，共", len(sb_starts), "个；窗口起始日相同：", [int(dates[s]) for s in starts] == [int(v) for v in sb_starts], flush=True)
    for d in D.values():
        d["p"] = np.vectorize(pos.get)(d["date"])
        d["p1"] = np.vectorize(pos.get)(d["date1"])
    coefs, ms = [], []
    pred = {n: {m: np.full(len(D[n]["y"]), np.nan) for m in M} for n in ("real", "fresh")}
    for k, st in enumerate(starts):
        en = st + FB.OOS_DAYS
        ins = {n: (d["p1"] < st) & (d["p"] >= st - FB.IS_DAYS) & ~d["hold"] for n, d in D.items()}
        cat = lambda col: np.concatenate([D[n][col][ins[n]] for n in D])
        y, x, dx = cat("y"), cat("x"), cat("dx")
        for mth, (cols, fix1) in M.items():
            X = np.column_stack([cat(c) * x for c in cols])
            tgt = -y - (dx * x if fix1 else 0.0)
            c = FB._ols(tgt, X)
            coefs.append(dict(window=k, start=int(dates[st]), method=mth, n=len(y), n_contracts=sum(len(np.unique(D[n]["i"][ins[n]])) for n in D),
                              **{f"b_{cn}": v for cn, v in zip(cols, c)}))
            for n in pred:
                d = D[n]
                sel = (d["p"] >= st) & (d["p"] < en)
                pred[n][mth][sel] = (d["dx"][sel] if fix1 else 0.0) + np.column_stack([d[cn][sel] for cn in cols]) @ c
        print("窗口", k, dates[st], "样本内", len(y), flush=True)
    CF = pd.DataFrame(coefs)
    CF.to_csv(OUT / "coef.csv", index=False)
    # 一步误差（论文指标）：样本外窗口里的全部天；另报只看 2021 年以后起息的评价合约
    for n in pred:
        d = D[n]
        for part, extra in (("全部样本外", np.ones(len(d["y"]), bool)), ("2021 年以后起息", d["late"])):
            ok = ~np.isnan(pred[n]["Delta-only"]) & extra
            e0 = ((d["y"] + d["dx"] * d["x"]) ** 2)[ok]
            base = e0.mean()
            for mth in M:
                e = ((d["y"] + pred[n][mth] * d["x"]) ** 2)[ok].mean()
                ms.append(dict(set=n, part=part, method=mth, n=int(ok.sum()), mshe=e, mshe_delta=base, pct_vs_delta=(e - base) / base * 100,
                               ev_share_days=float(d["ev"][ok].mean()), ev_share_err=float(e0[d["ev"][ok]].sum() / e0.sum())))
    MS = pd.DataFrame(ms)
    MS.to_csv(OUT / "mshe.csv", index=False)
    print(MS.round(4).to_string(index=False))
    print(CF.round(4).to_string(index=False))
    for n in pred:
        z, meta, rm, j = _align(n)
        with np.load(OUTD / f"dl9_call172_{n}.npz") as w:
            ref_delta = w["delta"]
        out = {}
        d = D[n]
        for mth in M:
            T = np.array(z["dx"], np.float64)
            v = pred[n][mth]
            good = ~np.isnan(v)
            T[d["i"][good], d["t"][good]] = v[good]
            out[mth] = T[j].astype(np.float32)
        out["check_dx"] = np.array(z["dx"], np.float32)[j]
        out["date"] = z["date"][j]
        np.savez_compressed(OUT / f"targets_{n}.npz", **out)
        print(n, "对冲比例写好；查表 delta 截断后跟 dl9 的 delta 最大差", float(np.abs(np.clip(out["check_dx"], -C.DELTA_CAP, C.DELTA_CAP) - ref_delta).max()), flush=True)


# ─────────────────────────── 系数、盘中目标（同 final_mv178c） ───────────────────────────
def coefs():
    """coef.csv → {方法: dict(start=(K,), B=(K, 回归项数), cols, fix1)}。"""
    cf = pd.read_csv(OUT / "coef.csv")
    out = {}
    for m, (cols, fix1) in methods().items():
        c = cf[cf.method == m].sort_values("window")
        assert (c.window.values == np.arange(len(c))).all()
        out[m] = dict(start=c.start.values.astype(np.int64), B=c[[f"b_{cn}" for cn in cols]].values.astype(np.float64), cols=cols, fix1=fix1)
    return out


def window_of(date, start):
    return np.searchsorted(start, date, side="right") - 1


def target(m, CF, w, dx, gx, vg, va, S, tau):
    """回归的对冲比例：(δ if 固定为 1) + Σ 系数 × 回归项；w < 0（没有系数）时 = δ（同 final_b.fit）。"""
    c = CF[m]
    ww = np.clip(w, 0, None)
    k = vg / (np.sqrt(tau) * S)
    F = dict(dx=dx, vg=vg, gx=gx, va=va, hw0=k, hw1=k * dx, hw2=k * dx ** 2)
    t = dx if c["fix1"] else np.zeros_like(dx)
    for jj, cn in enumerate(c["cols"]):
        t = t + c["B"][ww, jj] * F[cn]
    return np.where(w >= 0, t, dx)


def targets_aligned(name, idx):
    with np.load(OUT / f"targets_{name.replace('call172_', '')}.npz") as z:
        return {k: z[k][idx] for k in z.files}


def intra():
    """每个数据集（第 178 步的 late 部分）：盘中检查点上的目标（N × T × NK，状态 = 昨天，窗口 = 今天的日期）。"""
    CF = coefs()
    M = methods()
    for name in SETS:
        t0 = time.time()
        D = F8.load("call", name, "late")
        B, I, Z, idx = D["B"], D["I"], D["Z"], D["idx"]
        tg = targets_aligned(name, idx)
        date = tg["date"].astype(np.int64)
        N, T = B["S"].shape
        K = FI.NK
        S = B["S"].numpy().astype(np.float64)
        R = I["R"].numpy().astype(np.float64)
        Dk = I["D"].numpy()
        have = I["have"].numpy()
        ii, tt = np.where(have)
        assert (tt > 0).all()
        p = tt - 1
        tau = tau_of(Z["day"][ii, p])
        vol = Z["vol"][ii, p]
        w = window_of(date[ii, tt], CF["Delta-only"]["start"])
        for m in M:
            assert (CF[m]["start"] == CF["Delta-only"]["start"]).all()
        out = {m: Dk.copy() for m in M}                                         # 没有盘中检查的日子不用；先放盘中 delta
        dd = np.zeros(K)
        for k in range(K):
            Sk = S[ii, tt] * R[ii, tt, k]
            x = Sk / Z["s0"][ii, p]
            _, d_, g_, vg_, va_ = bs_all(x, tau, vol)
            dd[k] = float(np.abs(d_ - Dk[ii, tt, k]).max())
            dk = Dk[ii, tt, k].astype(np.float64)
            for m in M:
                out[m][ii, tt, k] = target(m, CF, w, dk, g_, vg_, va_, Sk, tau).astype(np.float32)
        out["cov"] = np.array([float((w >= 0).mean())])
        out["delta_recalc_maxdiff"] = dd
        np.savez_compressed(OUT / f"intra_{name}.npz", **out)
        print(name, N, "份；有盘中检查的合约日", len(ii), "；有系数的比例", float(out["cov"][0]), "；盘中 delta 现算 − 存的（每个检查点最大差）", dd.round(8),
              f"{time.time() - t0:.0f}s", flush=True)
        del D, out


def load_eval(name):
    D = F8.load("call", name, "late")
    tg = targets_aligned(name, D["idx"])
    with np.load(OUT / f"intra_{name}.npz") as z:
        D["mv_intra"] = {m: torch.from_numpy(z[m]) for m in methods()}
    D["mv_close"] = {m: torch.from_numpy(np.clip(tg[m], -C.DELTA_CAP, C.DELTA_CAP).astype(np.float32)) for m in methods()}
    D["check_dx"] = tg["check_dx"]
    D["date"] = tg["date"]
    return D


def with_target(D, m):
    return dict(D, B=dict(D["B"], delta=D["mv_close"][m]), I=dict(D["I"], D=D["mv_intra"][m]))


# ─────────────────────────── 检查 ───────────────────────────
def check():
    """登记的检查 (a)–(c)。"""
    torch.set_num_threads(int(os.environ.get("T178", "3")))
    CF = coefs()
    M = methods()
    rows = []
    rng = np.random.default_rng(0)
    for name in SETS:
        n = name.replace("call172_", "")
        D = load_eval(name)
        B, I, Z, idx = D["B"], D["I"], D["Z"], D["idx"]
        z, meta, rm, j = _align(n)
        g = {k: v[j][idx] for k, v in z.items()}
        tg = targets_aligned(name, idx)
        # (a) 收盘目标现算 = 存的（样本日：结束日之前、明天也在存续期）
        S, m_, roll = g["S"].astype(np.float64), g["mask"] > 0, g["roll"] > 0
        TT = S.shape[1]
        t_ = np.arange(TT)
        after = roll & (t_[None, :] > 0)
        end = np.where(after.any(1), after.argmax(1), m_.sum(1) - 1)
        ok = (t_[None, :] < end[:, None]) & m_ & np.roll(m_, -1, 1)
        ok[:, -1] = False
        i, t = np.where(ok)
        w = window_of(g["date"][i, t].astype(np.int64), CF["Delta-only"]["start"])
        rows.append(dict(set=name, check="(a) 2021 年以后四组的样本日里有系数的比例", value=float((w >= 0).mean())))
        for mm in M:
            v = target(mm, CF, w, g["dx"][i, t].astype(np.float64), g["gx"][i, t].astype(np.float64), g["vg"][i, t].astype(np.float64),
                       g["va"][i, t].astype(np.float64), S[i, t], tau_of(g["d"][i, t]))
            rows.append(dict(set=name, check=f"(a) {mm}：收盘目标现算 vs 存的（样本日，最大差）", value=float(np.abs(v - tg[mm][i, t]).max())))
            nos = ~ok & m_
            rows.append(dict(set=name, check=f"(a) {mm}：非样本日（结束日等）目标 = BS delta（最大差）", value=float(np.abs(tg[mm][nos] - g["dx"][nos]).max())))
            rows.append(dict(set=name, check=f"(a) {mm}：目标 − BS delta（样本日：中位数 / 1% / 99% 分位）",
                             value=str(np.round(np.quantile(tg[mm][i, t] - g["dx"][i, t], [0.5, 0.01, 0.99]), 4))))
        rows.append(dict(set=name, check="dl9 delta = 截断后的 BS delta（最大差）", value=float(np.abs(B["delta"].numpy() - np.clip(D["check_dx"], -C.DELTA_CAP, C.DELTA_CAP)).max())))
        # (b) 盘中目标逐点重算（抽 5000 点）
        with np.load(OUT / f"intra_{name}.npz") as zi:
            rows.append(dict(set=name, check="(b) 盘中 delta 现算 − 第 176 步存的（8 个检查点里最大差）", value=float(zi["delta_recalc_maxdiff"].max())))
            hv = I["have"].numpy()
            ii, tt = np.where(hv)
            s = rng.choice(len(ii), min(5000, len(ii)), replace=False)
            ii, tt = ii[s], tt[s]
            kk = rng.integers(0, FI.NK, len(ii))
            Sk = B["S"].numpy().astype(np.float64)[ii, tt] * I["R"].numpy().astype(np.float64)[ii, tt, kk]
            xk = Sk / Z["s0"][ii, tt - 1]
            tau = tau_of(Z["day"][ii, tt - 1])
            _, d2, g2, v2, a2 = bs_all(xk, tau, Z["vol"][ii, tt - 1])
            wk = window_of(D["date"][ii, tt].astype(np.int64), CF["Delta-only"]["start"])
            dk = I["D"].numpy().astype(np.float64)[ii, tt, kk]
            for mm in M:
                v3 = target(mm, CF, wk, dk, g2, v2, a2, Sk, tau)
                rows.append(dict(set=name, check=f"(b) {mm}：盘中目标逐点重算 vs 存的（最大差）", value=float(np.abs(v3 - zi[mm][ii, tt, kk]).max())))
                rows.append(dict(set=name, check=f"(b) {mm}：盘中目标 − 盘中 delta（中位数 / 1% / 99% 分位）", value=str(np.round(np.quantile(zi[mm][ii, tt, kk] - dk, [0.5, 0.01, 0.99]), 4))))
        # (c) 引擎：目标 = BS delta 时 = 每日 delta；只在收盘的每日 delta = 第 172 步存的；目标换回 delta 时 = 第 178b 步存的
        with torch.no_grad():
            a0 = F8.pnl(D, "daily", intra=False)["p"].numpy()
            Dd = dict(D, B=dict(D["B"], delta=torch.from_numpy(np.clip(D["check_dx"], -C.DELTA_CAP, C.DELTA_CAP).astype(np.float32))))
            a1 = F8.pnl(Dd, "daily", intra=False)["p"].numpy()
            rows.append(dict(set=name, check="(c) 目标 = 截断后的 BS delta 时 vs 每日 delta（bp）", value=float(np.abs(a1 - a0).max()) * 1e4))
            f172 = OUTD / "final_call172" / f"pnl_{name}.npz"
            if f172.exists():
                st = np.load(f172)["每日 delta"][idx]
                rows.append(dict(set=name, check="(c) 每日 delta｜收盘 vs 第 172 步存的（bp）", value=float(np.abs(a0 - st).max()) * 1e4))
            p8 = F8.OUT / f"pnl_call_late_{name}.npz"
            if p8.exists():
                r8 = dict(np.load(p8))
                for kind, prm, ref in (("d30", {}, "每 30 分钟调到 delta｜盘中"), ("ww", dict(ww_gamma=1000.0), "WW γ1000｜盘中"), ("daily", {}, "每日 delta｜收盘")):
                    if ref in r8:
                        a = F8.pnl(D, kind, prm, intra=kind != "daily")["p"].numpy()
                        rows.append(dict(set=name, check=f"(c) 目标 = delta：{ref} vs 第 178b 步存的（bp）", value=float(np.abs(a - r8[ref]).max()) * 1e4))
            else:
                rows.append(dict(set=name, check="(c) 第 178b 步 call 的 pnl 还没有", value=np.nan))
        print(pd.DataFrame(rows).tail(25).to_string(index=False), flush=True)
        del D
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


# ─────────────────────────── 评价 ───────────────────────────
def rules():
    return {rule_name(m, v): dict(m=m, ver=v, kind=k, prm=prm, intra=it) for m in methods() for v, (k, prm, it) in VERS.items()}


def evaluate(name, variants=None):
    """主口径（第 178b 步）+ 对照（同一个引擎现算）。variants：{名字: pnl 的关键字参数}；spread = True 加回半个价差；nolim = True 去掉涨跌停限制。"""
    from . import final_core as FC
    from . import final_eval as FE
    torch.set_num_threads(int(os.environ.get("T178", "3")))
    variants = variants or {"主口径": {}}
    RU = rules()
    rows = []
    D0 = load_eval(name)
    meta, B = D0["meta"], D0["B"]
    own = FE.own_ret(B)
    subsets = [(s, FE.LATE if k == "其余月份" else k, np.where(((meta["sample"].astype(str) == s) & (meta.kind == k)).values)[0])
               for s, k in sorted({(str(a), b) for a, b in zip(meta["sample"], meta.kind)})]
    store = {}
    t0 = time.time()
    for vn, kw in variants.items():
        kw = dict(kw)
        spread = kw.pop("spread", False)
        nolim = kw.pop("nolim", False)
        if spread:
            with np.load(FI.OUT / f"intra_{name}.npz") as z:
                D = dict(D0, I=dict(D0["I"], SP=torch.from_numpy(np.ascontiguousarray(z["SP"]))))
        else:
            D = D0
        res = {}
        FC.LIMITS = not nolim
        try:
            with torch.no_grad():
                for v, ref in REF.items():
                    kind, prm, it = VERS[v]
                    res[ref] = F8.pnl(D, kind, prm, intra=it, **kw)
                for h, spec in RU.items():
                    res[h] = F8.pnl(with_target(D, spec["m"]), spec["kind"], spec["prm"], intra=spec["intra"], **kw)
                    print(name, vn, h, f"{time.time() - t0:.0f}s", flush=True)
        finally:
            FC.LIMITS = True
        for h, o in res.items():
            o = {k: v.numpy() for k, v in o.items()}
            if vn == "主口径":
                store[h] = o["p"].astype(np.float32)
            for smp, knd, ix in subsets:
                x = o["p"][ix] * 1e4
                okk = np.isfinite(own[ix])
                beta = np.polyfit(own[ix][okk], x[okk], 1)[0]
                rows.append(dict(variant=vn, set=name, sample=smp, kind=knd, rule=h, n=len(ix), mean=x.mean(), sd=x.std(), cvar5=FC.cvar(x),
                                 score=x.mean() - FE.C_SD * x.std(), cost=o["c"][ix].mean() * 1e4, cost_in=o["c_in"][ix].mean() * 1e4,
                                 cost_spread=o["c_sp"][ix].mean() * 1e4, cost_fee=o["c_fee"][ix].mean() * 1e4, cost_imp=o["c_imp"][ix].mean() * 1e4,
                                 trade_days=o["ntr"][ix].mean(), intra_days=o["n_in"][ix].mean(),
                                 intra_share=float(o["v_in"][ix].sum() / max(o["v_all"][ix].sum(), 1e-12)), over_delta_pct=o["dev"][ix].mean() * 100,
                                 slope=float(beta), se=float(o["se"][ix].astype(np.float64).sum())))
    if store:
        np.savez_compressed(OUT / f"pnl_{name}.npz", **store)
    print(name, "完成", f"{time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_eval(name):
    T = evaluate(name)
    T.to_csv(OUT / f"table_{name}.csv", index=False, encoding="utf-8-sig")
    print(T.round(1).to_string(index=False))


def summary():
    """判定（四组，比每日 delta｜收盘）；盘中有没有用（对自己的收盘版）；换目标的效果（同频率、同带，对 delta）；711 合起来；涨跌拆开；Gain。"""
    from . import final_core as FC
    from . import final_eval as FE
    T = pd.concat([pd.read_csv(OUT / f"table_{n}.csv", dtype={"sample": str}) for n in SETS], ignore_index=True)
    T = T[T.variant == "主口径"]
    X = T.set_index(["sample", "kind"])
    grp = FE.GROUPS_LATE
    BASE = REF["收盘"]
    b = X[X.rule == BASE].loc[grp]
    fmt = lambda v: " ".join(f"{a:+.1f}" for a in v)
    P, owns = {}, []
    for name in SETS:
        z = dict(np.load(OUT / f"pnl_{name}.npz"))
        D = F8.load("call", name, "late")
        k = (D["meta"]["sample"].astype(str) == "711").values
        for h, v in z.items():
            P.setdefault(h, []).append(v[k].astype(np.float64) * 1e4)
        owns.append(FE.own_ret(D["B"])[k])
        del D
    P = {h: np.concatenate(v) for h, v in P.items()}
    own = np.concatenate(owns)
    sc = lambda x: x.mean() - FE.C_SD * x.std()
    J = []
    for h in [r for r in T.rule.unique() if r != BASE]:
        x = X[X.rule == h].loc[grp]
        ds = (x.score - b.score).values
        r = dict(rule=h, d_score=fmt(ds), d_score_711=sc(P[h]) - sc(P[BASE]), d_mean=fmt((x["mean"] - b["mean"]).values), d_sd=fmt((x.sd - b.sd).values),
                 d_cvar5=fmt((x.cvar5 - b.cvar5).values), gain_pct=fmt((1 - x.se.values / b.se.values) * 100), cost=fmt(x.cost.values),
                 cost_fee=fmt(x.cost_fee.values), cost_imp=fmt(x.cost_imp.values), intra_days=fmt(x.intra_days.values), over_delta_pct=fmt(x.over_delta_pct.values),
                 slope=fmt(x.slope.values), slope_base=fmt(b.slope.values),
                 crit1=bool((ds > 0).all()), crit2=bool((x.slope.abs().values <= b.slope.abs().values).all()))
        for m in methods():
            for v in VERS:
                if h == rule_name(m, v):
                    ref = REF[v]
                    y = X[X.rule == ref].loc[grp]
                    r.update(vs_delta_same_rule=fmt((x.score - y.score).values), vs_delta_711=sc(P[h]) - sc(P[ref]))
                    if v in ("每 30 分钟", "+ WW 带｜盘中"):
                        twin = rule_name(m, "收盘" if v == "每 30 分钟" else "+ WW 带｜收盘")
                        y = X[X.rule == twin].loc[grp]
                        r.update(vs_own_close=fmt((x.score - y.score).values), vs_own_close_711=sc(P[h]) - sc(P[twin]))
        for half, sel in (("上涨", own > 0), ("下跌", own <= 0)):
            r[f"d_mean_{half}"] = (P[h][sel] - P[BASE][sel]).mean()
            r[f"d_cvar5_{half}"] = FC.cvar(P[h][sel]) - FC.cvar(P[BASE][sel])
        r.update(n_up=int((own > 0).sum()), n_down=int((own <= 0).sum()))
        J.append(r)
    J = pd.DataFrame(J)
    J.to_csv(OUT / "judge.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 45)
    print(J.round(1).to_string(index=False))


def sens(name):
    """敏感性（登记）：盘中每笔另加 10、20bp；加回半个价差（第 178 步口径）；只算手续费；去掉涨跌停限制。"""
    T = evaluate(name, {"滑点 +10bp": dict(extra=10e-4), "滑点 +20bp": dict(extra=20e-4), "加回半个价差": dict(spread=True),
                        "只算手续费": dict(main=False), "去掉涨跌停": dict(nolim=True)})
    T.to_csv(OUT / f"sens_{name}.csv", index=False, encoding="utf-8-sig")
    print(T.round(1).to_string(index=False))


if __name__ == "__main__":
    assert not F8.SPREAD, "第 180 步按第 178b 步的口径：要设 S178_SPREAD=0"
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 6, sys.argv[3:] or None)
    elif cmd in ("eval", "sens"):
        {"eval": run_eval, "sens": sens}[cmd](sys.argv[2])
    else:
        {"check0": check0, "fit": fit, "intra": intra, "check": check, "summary": summary}[cmd]()
