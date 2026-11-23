"""第 176 步（研究日志第 176 步登记）：带 + 盘中检查。带教 11-11"如果当天触碰到了某个规则，那我们盘中就可以去提前对冲避免损失扩大"；用户选"两个都测"。

文献：Whalley–Wilmott 1993 的 delta 容忍带是连续盯盘的（Luoma 2010 第 16 页："the market is continuously monitored"），一出带就调；
WW 1997 的渐近最优带也在连续时间里推。最终设定只在收盘检查（带教 11-01"盘末对冲"）；这里加 8 个盘中检查点（开盘 + 7 根 30 分钟线收盘），其余同 final_core.pnl。

S122_MODEL=lv S122_CAP=1 python -m src.final_intraday176 build PROD [进程数]   # PROD = sb / call → p3/final_intraday176/intra_{name}.npz
S122_MODEL=lv S122_CAP=1 python -m src.final_intraday176 check PROD           # 重建对得上、盘中全关时等于 final_core.pnl
S122_MODEL=lv S122_CAP=1 python -m src.final_intraday176 eval PROD            # 表、判定 → p3/final_intraday176/{table,judge,diag}_{PROD}.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from .p3 import OUTD

OUT = OUTD / "final_intraday176"
HM = ("10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30")
NK = 1 + len(HM)                          # 开盘 + 7 根收盘
TICK = 0.01
LIM_EPS = 0.005
LATE0 = "2021-01"
PROD = {"sb": ("sb_final_real", "sb_final_fresh"), "call": ("call172_real", "call172_fresh")}
BASE, WW = "每日 delta", "对称 WW 带"
I1, I2 = "I1 WW 带 + 盘中", "I2 每日 delta + 盘中"
KEY = ["sample", "kind", "code", "window"]


# ─────────────────────────── 分钟线 ───────────────────────────
def _read(code, src):
    from . import p3_timing as PT
    m = PT._read30(code, src)
    if not len(m):
        return pd.DataFrame()
    m["day"] = pd.to_datetime(m["day"])
    m["date"] = m.day.dt.normalize()
    m["hm"] = m.day.dt.strftime("%H:%M")
    m = m.drop_duplicates(["date", "hm"], keep="last")
    cl = m.pivot(index="date", columns="hm", values="close")
    need = list(HM) + ["15:00"]
    if not set(need) <= set(cl.columns):
        return pd.DataFrame()
    n = m.groupby("date").size()
    cl = cl.loc[(n == 8).reindex(cl.index).values & cl[need].notna().all(1).values, need]
    op = m[m.hm == "10:00"].set_index("date").open.reindex(cl.index)
    out = pd.concat([op.rename("open"), cl], axis=1)
    return out[(out > 0).all(1)]


def bars(code):
    """每天 9 个不复权价：开盘、7 根 30 分钟线收盘、15:00 收盘。新浪有完整日子的用新浪，其余 HF（同 p3_timing.bars 的 hf+sina）。"""
    from . import p3_timing as PT
    s, h = _read(code, PT.M30), _read(code, PT.HF)
    if not len(s):
        return h
    return pd.concat([h[~h.index.isin(s.index)], s]).sort_index()


# ─────────────────────────── 查表（向量化，同 pricing.GreekTable.lookup） ───────────────────────────
def _vlook(gt, key, vol, day, x):
    """vol、day：(T,)；x：(T, K)。vol 线性插值（越界截断）、day 取整、x 线性插值（越界截断）。"""
    vols, xs, a = gt.vols, gt.xs, gt.data[key]
    v = np.clip(vol, vols[0], vols[-1])
    j = np.clip(np.searchsorted(vols, v) - 1, 0, len(vols) - 2)
    w = (v - vols[j]) / (vols[j + 1] - vols[j])
    xc = np.clip(x, xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, xc) - 1, 0, len(xs) - 2)
    u = (xc - xs[i]) / (xs[i + 1] - xs[i])
    jj, dd = j[:, None], day[:, None]
    lo = a[jj, dd, i] * (1 - u) + a[jj, dd, i + 1] * u
    hi = a[jj + 1, dd, i] * (1 - u) + a[jj + 1, dd, i + 1] * u
    return (1 - w)[:, None] * lo + w[:, None] * hi


def _greeks(prod, vol, day, x, ki, cp):
    """盘中价格上的 delta、gamma（每行一天、每列一个检查点），状态 = 昨天收盘的。"""
    if prod == "call":
        from .pricing import bs_call_greeks
        tau = C.CALL_T - day[:, None] / C.DAYS
        _, d, g, _ = bs_call_greeks(x, tau, vol[:, None])
        return np.asarray(d, float), np.asarray(g, float)
    from . import stock_pipeline as P
    tab = P._G["tables"]["snowball"]
    out = []
    for k in ("delta", "gamma"):
        r = np.zeros_like(x, dtype=float)
        for tag, sel in (("pre", ~ki), ("post", ki)):
            if sel.any():
                a = _vlook(tab.t0, f"{tag}_{k}", vol[sel], day[sel], x[sel])
                b = _vlook(tab.t1, f"{tag}_{k}", vol[sel], day[sel], x[sel])
                r[sel] = a + (cp[sel] / tab.c_ref)[:, None] * (b - a)
        out.append(r)
    return out[0], out[1]


# ─────────────────────────── 建数据 ───────────────────────────
def _init(prod):
    if prod == "sb":
        from . import final_dh as FD
        FD._init_real()
    else:
        from . import final_call172 as F172
        F172._init_real()
    _G["prod"] = prod


_G = {}


def _intra(prod, p, e, code):
    """一份合约的盘中数组（T × NK）：价格比 R（盘中价 / 当天收盘）、目标 D、WW 半宽 H（同 p3_dl6.halfwidths，γ1000、万 7）、涨跌停 L、半个价差 SP；have（T,）。"""
    from . import limits
    from . import p3_dl6 as D6
    T = min(len(p), _TMAX())
    idx = p.index[:T]
    b = bars(code).reindex(idx)
    px = b[["open"] + list(HM)].values
    c15 = b["15:00"].values
    have = np.isfinite(px).all(1) & np.isfinite(c15)
    have[0] = False                                                    # 起息日只在收盘建仓
    have &= np.arange(T) <= e                                          # 结束以后目标 = 0，不再检查
    lp = limits.limit_prices(code)
    up = lp.up.reindex(idx).values if lp is not None else np.full(T, np.inf)
    dn = lp.dn.reindex(idx).values if lp is not None else np.full(T, -np.inf)
    up, dn = np.where(np.isfinite(up), up, np.inf), np.where(np.isfinite(dn), dn, -np.inf)
    R = np.where(have[:, None], px / np.where(np.isfinite(c15), c15, 1.0)[:, None], 1.0)
    S = p.S.values[:T]
    prev = np.maximum(np.arange(T) - 1, 0)
    vol, day = p.vol.values[prev], p.d.values[prev].astype(int)
    ki = p.ki.values[prev].astype(bool) if "ki" in p else np.zeros(T, bool)
    s0 = p.s0.values[prev]
    cp = p.coupon.values[prev] if "coupon" in p else np.zeros(T)
    Sk = S[:, None] * R
    d, g = _greeks(prod, vol, day, Sk / s0[:, None], ki, cp)
    D = np.clip(d, -C.DELTA_CAP, C.DELTA_CAP) / s0[:, None]            # side = −1：q_target = clip(delta) / s0
    gc = -g / s0[:, None] ** 2
    H, _ = D6.halfwidths(Sk, gc)
    L = np.where(px >= up[:, None] - LIM_EPS, 1, np.where(px <= dn[:, None] + LIM_EPS, -1, 0)).astype(np.int8)
    SP = 0.5 * TICK / np.where(np.isfinite(px), px, 1.0)
    # 自查：昨天收盘价上查出来的 = 路径里昨天的 delta_x / gamma_x（只查没有事件的日子）
    ok = np.zeros(T, bool)
    ok[1:] = (p.event.values[:T - 1] == "") & (np.arange(1, T) <= e)
    chk = np.nan
    if ok.any():
        dx, gx = _greeks(prod, vol[ok], day[ok], (S[prev][ok] / s0[ok])[:, None], ki[ok], cp[ok])
        chk = float(max(np.abs(dx[:, 0] - p.delta_x.values[prev][ok]).max(), np.abs(gx[:, 0] - p.gamma_x.values[prev][ok]).max()))
    z = lambda a: np.where(have[:, None], a, 0.0)
    return dict(R=R.astype(np.float32), D=z(D).astype(np.float32), H=z(H).astype(np.float32), L=np.where(have[:, None], L, 0).astype(np.int8),
                SP=z(SP).astype(np.float32), have=have, S=S.astype(np.float32), delta=p.q_target.values[:T].astype(np.float32),
                hs=D6.halfwidths(S, p.gamma_cash.values[:T])[0].astype(np.float32), chk=chk)


def _TMAX():
    from . import p3_dl4 as D4
    return D4.TMAX


def _one(args):
    """同 p3_dl9._one（雪球）/ final_call172._one（call）的起息日取法；其余月份只留 2021 年以后起息的。"""
    from . import p3_dl9 as D9
    from . import p3_step60 as S60
    from . import report_snowball as RS
    from .call_compare import _windows
    prod = _G["prod"]
    _, code, sample, kind, market, seed, wins = args
    m = D9._market(code, market, seed)
    if m is None:
        return []
    cl, F, lim, vol = m
    rr = np.log(cl).diff().dropna()
    if kind == "其余月份":
        dates = {w: t for w, t in S60.issue_dates(cl, vol, rr).items() if str(w) >= LATE0}
    else:
        dates = {}
        for w, widx in _windows(cl, sample, kind).items():
            if w in wins:
                widx = RS._ok_window(w, widx, sample, kind, vol, cl, rr)
                if widx is not None:
                    dates[w] = widx[0]
    out = []
    for w, t0 in dates.items():
        if prod == "sb":
            p, Fe, e, end = RS._contract_path(cl, vol, F, t0)
        else:
            from . import final_call172 as F172
            p, Fe, e, end = F172._call_path(cl, vol, F, t0)
        r = _intra(prod, p, e, code)
        r.update(sample=sample, kind=kind, code=code, window=str(w))
        out.append(r)
    return out


def build(prod, procs=4):
    from . import p3_dl9 as D9
    OUT.mkdir(parents=True, exist_ok=True)
    jobs_all = D9._jobs("sb", "real")
    for name, jn in zip(PROD[prod], ("real", "fresh")):
        if (OUT / f"intra_{name}.npz").exists():                     # 11-11 17:15 会话退出打断过：已建好的不重建
            print(f"{name}：已有，跳过", flush=True)
            continue
        t0 = time.time()
        meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        if jn == "fresh":
            keep = np.where(meta.window.astype(str) >= LATE0)[0]
        else:
            keep = np.arange(len(meta))
        pos = {tuple(r): i for i, r in enumerate(meta.iloc[keep][KEY].astype(str).itertuples(index=False, name=None))}
        N, T = len(keep), _TMAX()
        A = {k: np.zeros((N, T, NK), np.float32) for k in ("R", "D", "H", "SP")}
        A["R"][:] = 1.0
        A["L"] = np.zeros((N, T, NK), np.int8)
        A["have"] = np.zeros((N, T), bool)
        Q = {k: np.zeros((N, T), np.float32) for k in ("S", "delta", "hs")}
        chk, seen = [], np.zeros(N, bool)
        with Pool(procs, initializer=_init, initargs=(prod,)) as pool:
            for recs in pool.imap_unordered(_one, jobs_all[jn], chunksize=2):
                for r in recs:
                    i = pos.get((str(r["sample"]), r["kind"], r["code"], r["window"]))
                    if i is None:
                        continue
                    seen[i] = True
                    n = len(r["have"])
                    for k in ("R", "D", "H", "SP", "L"):
                        A[k][i, :n] = r[k]
                    A["have"][i, :n] = r["have"]
                    for k in Q:
                        Q[k][i, :n] = r[k]
                    chk.append(r["chk"])
        np.savez_compressed(OUT / f"intra_{name}.npz", idx=keep, seen=seen, **A, **{f"re_{k}": v for k, v in Q.items()})
        c = np.array(chk, float)
        print(f"{name}：{seen.sum()} / {N} 份对上；查表自查最大差 {np.nanmax(c):.2e}；有盘中检查的天 {A['have'].sum():,}；{time.time() - t0:.0f} 秒", flush=True)


# ─────────────────────────── 损益 ───────────────────────────
def load(name):
    B, meta = FC.load(name)
    z = np.load(OUT / f"intra_{name}.npz")
    idx = z["idx"]
    B = FC.sub(B, torch.from_numpy(idx))
    meta = meta.iloc[idx].reset_index(drop=True)
    I = {k: torch.from_numpy(np.ascontiguousarray(z[k])) for k in ("R", "D", "H", "SP", "L")}
    I["have"] = torch.from_numpy(z["have"])
    I["L"] = I["L"].float()
    re_ = {k: z[f"re_{k}"] for k in ("S", "delta", "hs")}
    return B, meta, I, re_, z["seen"]


def pnl(B, I, kind="daily", main=True, intra=True, extra=0.0, use_open=True, idle=FC.MAX_IDLE, ww_gamma=1000.0, t1=False):
    """kind：daily（收盘调到 delta；盘中出 WW 带就调回 delta）/ ww（收盘、盘中都是出带调到带边）。
    intra = False：盘中不检查，逐行同 final_core.pnl 的 daily / ww。extra：盘中每笔另加的滑点（按成交额）。
    盘中成本 = 手续费 + 冲击（同一公式、当天 sd 和成交额，main = False 时 0）+ 半个价差 + extra；盘中价格在涨停价买不进、跌停价卖不出（main = False 时不限）。
    t1 = True（11-11 18:30 加，稳健性）：A 股 T+1，当天卖出的多头部分不超过昨天收盘的多头持仓（当天买的当天不能卖）；卖到 0 以下算融券，不受这条限制。"""
    S, d, lim, sd, adv, m, roll = (B[k] for k in ("S", "delta", "lim", "sd", "adv", "mask", "roll"))
    N, T = S.shape
    Y = C.IMPACT_CAL["eta"] if main else 0.0
    qs, NOT = C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"]
    scale = (FC.LAM_BAR / C.FEE_SELL * 1000.0 / ww_gamma) ** (1.0 / 3.0)
    cap = C.DELTA_CAP

    def cost(tr, px, t, extra_rate):
        notl = tr.abs() * px
        phi = notl * NOT / adv[:, t]
        imp = Y * sd[:, t] * torch.sqrt(phi + 1e-10) * torch.clamp(torch.sqrt((phi + 1e-10) / qs), max=1.0)
        fee = torch.where(tr > 0, torch.full_like(tr, C.FEE_BUY * FC.FEE_MULT), torch.full_like(tr, C.FEE_SELL * FC.FEE_MULT))
        return (fee + imp + extra_rate) * notl

    q_prev = torch.zeros(N)
    last = torch.zeros(N)
    P, Cc, Ci, dev, nd, ntr, nin, t1v, vin, vall, t1l = (torch.zeros(N) for _ in range(11))
    daily = []
    for t in range(T):
        tgt = d[:, t].clamp(-cap, cap)
        hed = torch.zeros(N)
        cin = torch.zeros(N)
        qin = q_prev
        sold = torch.zeros(N)
        sold_l = torch.zeros(N)                                         # 当天已卖出的多头部分（T+1 用）
        did_in = torch.zeros(N, dtype=torch.bool)
        if t > 0 and intra:
            s_ref = S[:, t - 1]
            act0 = I["have"][:, t] & (m[:, t] > 0)
            for k in range(NK):
                if k == 0 and not use_open:
                    continue
                sk = S[:, t] * I["R"][:, t, k]
                tk = I["D"][:, t, k].clamp(-cap, cap)
                hk = I["H"][:, t, k] * scale
                if kind == "ww":
                    qk = torch.minimum(torch.maximum(qin, tk - hk), tk + hk)
                else:
                    qk = torch.where((qin - tk).abs() > hk, tk, qin)
                qk = qk.clamp(-cap, cap)
                if main and FC.LIMITS:
                    qk = torch.where(I["L"][:, t, k] > 0, torch.minimum(qk, qin), qk)
                    qk = torch.where(I["L"][:, t, k] < 0, torch.maximum(qk, qin), qk)
                if t1:
                    lower = torch.clamp(qin, min=0.0) - torch.clamp(torch.clamp(q_prev, min=0.0) - sold_l, min=0.0)
                    qk = torch.where(lower > 0, torch.maximum(qk, lower), qk)
                qk = torch.where(act0, qk, qin)
                sold_l = sold_l + torch.clamp(torch.clamp(qin, min=0.0) - torch.clamp(qk, min=0.0), min=0.0)
                tr = qk - qin
                hed = hed + torch.where(act0, qin * (sk - s_ref), torch.zeros(N))
                s_ref = torch.where(act0, sk, s_ref)
                ck = cost(tr, sk, t, I["SP"][:, t, k] + extra) * m[:, t]
                cin = cin + ck
                sold = sold + torch.clamp(-tr, min=0.0)
                vin = vin + tr.abs() * sk * m[:, t]
                did_in = did_in | ((tr != 0) & act0)
                qin = qk
            hed = hed + qin * (S[:, t] - s_ref)
            last = torch.where(did_in, torch.full_like(last, float(t)), last)
        elif t > 0:
            hed = q_prev * (S[:, t] - S[:, t - 1])
        # 收盘：同 final_core.pnl，"昨天持仓"换成盘中最后的持仓 qin
        if t == 0:
            q = tgt
        else:
            if kind == "ww":
                h = B["hs"][:, t] * scale
                q = torch.minimum(torch.maximum(qin, tgt - h), tgt + h)
            else:
                q = tgt
            if idle:
                q = torch.where(t - last >= idle, tgt, q)
            q = torch.where(roll[:, t] > 0, tgt, q)
        q = q.clamp(-cap, cap)
        if main and FC.LIMITS:
            q = torch.where(lim[:, t] > 0, torch.minimum(q, qin), q)
            q = torch.where(lim[:, t] < 0, torch.maximum(q, qin), q)
        if t1:
            lower = torch.clamp(qin, min=0.0) - torch.clamp(torch.clamp(q_prev, min=0.0) - sold_l, min=0.0)
            q = torch.where(lower > 0, torch.maximum(q, lower), q)
        q = torch.where(m[:, t] > 0, q, qin)
        sold_l = sold_l + torch.clamp(torch.clamp(qin, min=0.0) - torch.clamp(q, min=0.0), min=0.0)
        t1l = t1l + ((sold_l > torch.clamp(q_prev, min=0.0) + 1e-6) & (m[:, t] > 0)).float()
        tr = q - qin
        did = ((tr != 0) & (m[:, t] > 0)) | did_in
        last = torch.where(did, torch.full_like(last, float(t)), last)
        sold = sold + torch.clamp(-tr, min=0.0)
        t1v = t1v + ((sold > torch.clamp(q_prev, min=0.0) + 1e-6) & (m[:, t] > 0)).float()
        c = cost(tr, S[:, t], t, 0.0) * m[:, t]
        if t > 0:
            hed = hed - C.R * FC.DT * q_prev * S[:, t - 1]
        e = (B["opt"][:, t] + hed) * m[:, t]
        g = e - c - cin
        P = P + g
        Cc = Cc + c + cin
        Ci = Ci + cin
        vall = vall + tr.abs() * S[:, t] * m[:, t]
        dev = dev + (q - tgt) * S[:, t] * m[:, t]
        nd = nd + m[:, t]
        ntr = ntr + did.float()
        nin = nin + did_in.float()
        daily.append(g)
        q_prev = q
    return dict(p=P, c=Cc, c_in=Ci, dev=dev / nd.clamp(min=1), ntr=ntr, n_in=nin, t1=t1v, t1_long=t1l, v_in=vin, v_all=vall + vin, pd=torch.stack(daily, 1))


# ─────────────────────────── 检查 ───────────────────────────
def check(prod):
    rows = []
    for name in PROD[prod]:
        B, meta, I, re_, seen = load(name)
        mk = B["mask"].numpy() > 0
        for k in ("S", "delta", "hs"):
            a = B[k].numpy()
            rows.append(dict(set=name, check=f"重建的 {k} vs dl9（最大差，存续日）", value=float(np.abs(a - re_[k])[mk].max()), n=int(seen.sum()), N=len(seen)))
        with torch.no_grad():
            for kind in ("daily", "ww"):
                for main in (True, False):
                    a = FC.pnl(B, kind, main=main)["p"]
                    b = pnl(B, I, kind, main=main, intra=False)["p"]
                    rows.append(dict(set=name, check=f"盘中全关 = final_core.pnl（{kind}，{'主口径' if main else '只算手续费'}，bp）", value=float((a - b).abs().max()) * 1e4))
        hv = I["have"].numpy() & mk
        rows.append(dict(set=name, check="存续日里有盘中检查的比例", value=float(hv[:, 1:].sum() / mk[:, 1:].sum())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"check_{prod}.csv", index=False)
    print(R.to_string())


# ─────────────────────────── 评价 ───────────────────────────
def hedgers():
    H = {BASE: ("daily", dict(intra=False)), WW: ("ww", dict(intra=False)), I1: ("ww", {}), I2: ("daily", {})}
    for x in (10, 20):
        H[f"{I1}，滑点 +{x}bp"] = ("ww", dict(extra=x * 1e-4))
        H[f"{I2}，滑点 +{x}bp"] = ("daily", dict(extra=x * 1e-4))
    H[f"{I1}，不含开盘"] = ("ww", dict(use_open=False))
    H[f"{I2}，不含开盘"] = ("daily", dict(use_open=False))
    return H


def evaluate(prod):
    from . import final_eval as FE
    rows, ud, dg = [], [], []
    H = hedgers()
    for name in PROD[prod]:
        B, meta, I, _, _ = load(name)
        own = FE.own_ret(B)
        res = {}
        with torch.no_grad():
            for conv, main in (("主口径", True), ("只算手续费", False)):
                for h, (kind, kw) in H.items():
                    if conv == "只算手续费" and ("滑点" in h or "不含开盘" in h):
                        continue
                    res[(conv, h)] = pnl(B, I, kind, main=main, **kw)
        np.savez_compressed(OUT / f"pnl_{name}.npz", **{f"{c}|{h}": o["p"].numpy().astype(np.float32) for (c, h), o in res.items()})
        subsets = [(smp, knd, np.where(((meta["sample"].astype(str) == smp) & (meta.kind == knd)).values)[0])
                   for smp, knd in sorted({(str(a), b) for a, b in zip(meta["sample"], meta.kind)})]
        subsets = [(s, FE.LATE if k == "其余月份" else k, i) for s, k, i in subsets if len(i)]
        for smp, knd, idx in subsets:
            ok = np.isfinite(own[idx])
            for (conv, h), o in res.items():
                x = o["p"].numpy()[idx] * 1e4
                b = res[(conv, BASE)]["p"].numpy()[idx] * 1e4
                beta = np.polyfit(own[idx][ok], x[ok], 1)[0]
                rows.append(dict(conv=conv, set=name, sample=smp, kind=knd, rule=h, n=len(idx), mean=x.mean(), sd=x.std(), cvar5=FC.cvar(x),
                                 score=x.mean() - FE.C_SD * x.std(), cost=o["c"].numpy()[idx].mean() * 1e4, cost_in=o["c_in"].numpy()[idx].mean() * 1e4,
                                 trade_days=o["ntr"].numpy()[idx].mean(), intra_days=o["n_in"].numpy()[idx].mean(),
                                 intra_share=float(o["v_in"].numpy()[idx].sum() / max(o["v_all"].numpy()[idx].sum(), 1e-12)),
                                 t1_viol=o["t1"].numpy()[idx].mean(), over_delta_pct=o["dev"].numpy()[idx].mean() * 100, slope=float(beta),
                                 slope_daily=FE._daily_slope(o, B, idx)))
                for half, sel in (("上涨", own[idx] > 0), ("下跌", own[idx] <= 0)):
                    ud.append(dict(conv=conv, sample=smp, kind=knd, half=half, rule=h, n=int(sel.sum()), d_mean=(x[sel] - b[sel]).mean(),
                                   d_cvar=FC.cvar(x[sel]) - FC.cvar(b[sel]), d_sd=x[sel].std() - b[sel].std()))
        print(name, "完成", flush=True)
        del B, I, res
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"table_{prod}.csv", index=False)
    pd.DataFrame(ud).to_csv(OUT / f"updown_{prod}.csv", index=False)
    J = []
    for conv in ("主口径", "只算手续费"):
        Tm = T[T.conv == conv]
        rules = [h for h in Tm.rule.unique() if h not in (BASE, WW)]
        j = FE.judge(Tm, FE.GROUPS_LATE, rules=rules).assign(conv=conv)
        X = Tm.set_index(["sample", "kind"])
        for ref, rs in ((WW, [r for r in rules if r.startswith("I1")]), (BASE, [r for r in rules if r.startswith("I2")])):
            r0 = X[X.rule == ref].loc[FE.GROUPS_LATE]
            for r in rs:
                x = X[X.rule == r].loc[FE.GROUPS_LATE]
                dsc = (x.score - r0.score).values
                k = j.rule == r
                j.loc[k, "vs"] = ref
                j.loc[k, "d_score_vs_ref"] = " ".join(f"{a:+.1f}" for a in dsc)
                j.loc[k, "d_cvar5_vs_ref"] = " ".join(f"{a:+.1f}" for a in (x.cvar5 - r0.cvar5).values)
                j.loc[k, "d_mean_vs_ref"] = " ".join(f"{a:+.1f}" for a in (x["mean"] - r0["mean"]).values)
                j.loc[k, "intra_useful"] = bool((dsc > 0).all() and (x.slope.abs().values <= r0.slope.abs().values + 1e-12).all())
        J.append(j)
    J = pd.concat(J, ignore_index=True)
    J.to_csv(OUT / f"judge_{prod}.csv", index=False)
    pd.set_option("display.width", 250)
    print(J[["conv", "rule", "d_score", "d_score_vs_ref", "d_cvar5_vs_ref", "slope", "slope_base", "crit1_score", "crit2_direction", "both", "intra_useful"]].to_string())


def nolim(prod):
    """11-11 18:40 加（读结果用，只描述）：主口径去掉涨跌停限制（冲击照旧，FC.LIMITS = False；盘中、收盘都不限），I1 / I2 相对各自对照的得分；另报主口径下按存续期股票涨 / 跌拆开。"""
    from . import final_eval as FE
    rows = []
    for name in PROD[prod]:
        B, meta, I, _, _ = load(name)
        own = FE.own_ret(B)
        R = {}
        with torch.no_grad():
            for conv in ("主口径", "去涨跌停"):
                FC.LIMITS = conv == "主口径"
                try:
                    for h, (kind, kw) in ((BASE, ("daily", dict(intra=False))), (WW, ("ww", dict(intra=False))), (I1, ("ww", {})), (I2, ("daily", {}))):
                        R[(conv, h)] = pnl(B, I, kind, **kw)["p"].numpy()
                finally:
                    FC.LIMITS = True
        grp = np.array([f"{a}|{FE.LATE if b == '其余月份' else b}" for a, b in zip(meta["sample"].astype(str), meta.kind)])
        for g in sorted(set(grp)):
            idx = np.where(grp == g)[0]
            for (conv, h), v in R.items():
                ref = WW if h == I1 else BASE
                x, b = v[idx] * 1e4, R[(conv, ref)][idx] * 1e4
                up = own[idx] > 0
                rows.append(dict(group=g, conv=conv, rule=h, vs=ref, score=x.mean() - FE.C_SD * x.std(), d_score=(x.mean() - FE.C_SD * x.std()) - (b.mean() - FE.C_SD * b.std()),
                                 d_mean=x.mean() - b.mean(), d_cvar5=FC.cvar(x) - FC.cvar(b), d_mean_up=(x[up] - b[up]).mean(), d_mean_down=(x[~up] - b[~up]).mean()))
        print(name, "完成", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"nolim_{prod}.csv", index=False)
    pd.set_option("display.width", 250)
    print(D[D.rule.isin([I1, I2])].round(1).to_string(index=False))


def t1run(prod):
    """T+1 稳健性（只描述，11-11 18:30 加）：I1、I2 主口径下加 T+1，四组得分相对各自对照（I1 对对称 WW 带、I2 对每日 delta）；对照只在收盘调一次，不受 T+1 影响。"""
    from . import final_eval as FE
    rows = []
    for name in PROD[prod]:
        B, meta, I, _, _ = load(name)
        with torch.no_grad():
            R = {BASE: pnl(B, I, "daily", intra=False), WW: pnl(B, I, "ww", intra=False), I1: pnl(B, I, "ww"), I2: pnl(B, I, "daily"),
                 BASE + "（T+1）": pnl(B, I, "daily", intra=False, t1=True), WW + "（T+1）": pnl(B, I, "ww", intra=False, t1=True),
                 I1 + "（T+1）": pnl(B, I, "ww", t1=True), I2 + "（T+1）": pnl(B, I, "daily", t1=True)}
        grp = [(str(a), FE.LATE if b == "其余月份" else b) for a, b in zip(meta["sample"], meta.kind)]
        for g in sorted(set(grp)):
            idx = np.where([x == g for x in grp])[0]
            for h, o in R.items():
                x = o["p"].numpy()[idx] * 1e4
                rows.append(dict(sample=g[0], kind=g[1], rule=h, mean=x.mean(), sd=x.std(), cvar5=FC.cvar(x), score=x.mean() - FE.C_SD * x.std(),
                                 t1_long=o["t1_long"].numpy()[idx].mean()))
        print(name, "完成", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"t1_{prod}.csv", index=False)
    X = T.set_index(["sample", "kind"])
    out = []
    for r, ref in ((I1, WW), (I2, BASE), (I1 + "（T+1）", WW), (I2 + "（T+1）", BASE), (BASE + "（T+1）", BASE), (WW + "（T+1）", WW)):
        x, b = X[X.rule == r].loc[FE.GROUPS_LATE], X[X.rule == ref].loc[FE.GROUPS_LATE]
        out.append(dict(rule=r, vs=ref, d_score=" ".join(f"{v:+.1f}" for v in (x.score - b.score).values), d_mean=" ".join(f"{v:+.1f}" for v in (x["mean"] - b["mean"]).values),
                        d_cvar5=" ".join(f"{v:+.1f}" for v in (x.cvar5 - b.cvar5).values), t1_long=" ".join(f"{v:.2f}" for v in x.t1_long.values)))
    O = pd.DataFrame(out)
    O.to_csv(OUT / f"t1_judge_{prod}.csv", index=False)
    pd.set_option("display.width", 250)
    print(O.to_string())


# ─────────────────────────── 分钟线抽查、手算（11-11 17:24 会话目录被清空后从草稿搬进来） ───────────────────────────
def barcheck(n=60, seed=0):
    """2021 年以后抽 n 只：完整日子的比例，15:00 那根收盘 vs 新浪不复权日线收盘。"""
    codes = sorted(p.stem for p in (C.DATA_DIR / "minute30_hf").glob("*.parquet"))
    rows = []
    for c in np.random.default_rng(seed).choice(codes, n, replace=False):
        b = bars(c)
        raw = pd.read_csv(C.DATA_DIR / "stocks_raw" / f"{c}.csv", parse_dates=["date"]).set_index("date").close
        raw = raw[raw.index >= "2021-01-01"]
        x = b["15:00"].reindex(raw.index)
        have = x.notna()
        rel = (x[have] / raw[have] - 1).abs()
        rows.append(dict(code=c, days=len(raw), have=have.mean(), mism_1bp=(rel > 1e-4).mean(), maxrel=rel.max()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "barcheck.csv", index=False)
    print(R.describe().round(4).to_string())


def _hand_one(B, I, meta, i, kind, show):
    """纯 Python、float64、标量，逐日逐检查点重算一份合约（独立于 pnl 的写法）。"""
    import math
    scale = (FC.LAM_BAR / C.FEE_SELL) ** (1 / 3)
    Y, qs, NOT, cap = C.IMPACT_CAL["eta"], C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"], C.DELTA_CAP
    S, d, lim, sd, adv, m, roll, opt, hs = (B[k][i].double().numpy() for k in ("S", "delta", "lim", "sd", "adv", "mask", "roll", "opt", "hs"))
    R, D, H, SP, L, have = (I[k][i].double().numpy() for k in ("R", "D", "H", "SP", "L", "have"))

    def cost(tr, px, t, extra):
        notl = abs(tr) * px
        phi = notl * NOT / adv[t]
        imp = Y * sd[t] * math.sqrt(phi + 1e-10) * min(math.sqrt((phi + 1e-10) / qs), 1.0)
        return ((C.FEE_BUY if tr > 0 else C.FEE_SELL) + imp + extra) * notl

    clip = lambda v, lo, hi: min(max(v, lo), hi)
    q_prev, last, P, shown = 0.0, 0, 0.0, False
    for t in range(len(S)):
        tgt = clip(d[t], -cap, cap)
        qin, hed, cin, traded, lines = q_prev, 0.0, 0.0, False, []
        if t > 0:
            ref = S[t - 1]
            if have[t] > 0 and m[t] > 0:
                for k in range(NK):
                    sk, tk, hk = S[t] * R[t, k], clip(D[t, k], -cap, cap), H[t, k] * scale
                    qk = clip(qin, tk - hk, tk + hk) if kind == "ww" else (tk if abs(qin - tk) > hk else qin)
                    qk = clip(qk, -cap, cap)
                    if L[t, k] > 0:
                        qk = min(qk, qin)
                    if L[t, k] < 0:
                        qk = max(qk, qin)
                    hed += qin * (sk - ref)
                    ref = sk
                    cin += cost(qk - qin, sk, t, SP[t, k]) * m[t]
                    if qk != qin:
                        traded = True
                        lines.append(f"  检查点 {k}：价 {sk:.4f} 目标 {tk:.4f} 半宽 {hk:.4f} 持仓 {qin:.4f} → {qk:.4f}")
                    qin = qk
            hed += qin * (S[t] - ref)
            if traded:
                last = t
            q = clip(qin, tgt - hs[t] * scale, tgt + hs[t] * scale) if kind == "ww" else tgt
            if t - last >= FC.MAX_IDLE or roll[t] > 0:
                q = tgt
        else:
            q = tgt
        q = clip(q, -cap, cap)
        if lim[t] > 0:
            q = min(q, qin)
        if lim[t] < 0:
            q = max(q, qin)
        if m[t] <= 0:
            q = qin
        tr = q - qin
        if (tr != 0 and m[t] > 0) or traded:
            last = t
        c = cost(tr, S[t], t, 0.0) * m[t]
        if t > 0:
            hed -= C.R * FC.DT * q_prev * S[t - 1]
        g = (opt[t] + hed) * m[t] - c - cin
        if show and traded and not shown:
            print(f"合约 {i}（{meta.code[i]} {meta.window[i]}）第 {t} 天，{kind}：昨收 {S[t-1]:.4f} 今收 {S[t]:.4f}，昨天持仓 {q_prev:.4f}")
            print("\n".join(lines))
            print(f"  收盘：目标 {tgt:.4f} 持仓 {qin:.4f} → {q:.4f}；股票 {hed*1e4:+.2f}bp 期权 {opt[t]*1e4:+.2f}bp 盘中成本 {cin*1e4:.2f}bp 收盘成本 {c*1e4:.2f}bp 当天 {g*1e4:+.2f}bp")
            shown = True
        P += g
        q_prev = q
    return P


def hand(name, n=4, seed=1):
    B, meta, I, _, _ = load(name)
    pick = list(np.random.default_rng(seed).choice(len(meta), n, replace=False))
    rows = []
    with torch.no_grad():
        for kind in ("ww", "daily"):
            v = pnl(B, I, kind)["p"].double().numpy()
            for j, i in enumerate(pick):
                h = _hand_one(B, I, meta, int(i), kind, j == 0)
                rows.append(dict(set=name, kind=kind, i=int(i), hand_bp=h * 1e4, vec_bp=v[i] * 1e4, diff_bp=abs(h - v[i]) * 1e4))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"hand_{name}.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    prod = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "build":
        build(prod, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "check":
        check(prod)
    elif cmd == "eval":
        evaluate(prod)
    elif cmd == "nolim":
        nolim(prod)
    elif cmd == "t1":
        t1run(prod)
    elif cmd == "barcheck":
        barcheck()
    elif cmd == "hand":
        hand(prod)                       # 这里 prod 位置传数据集名，如 sb_final_real
