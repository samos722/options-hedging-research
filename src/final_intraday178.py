"""第 178 步（研究日志第 178 步登记，11-11 19:51）：新主口径"每 30 分钟可以对冲一次"，call 和雪球的非网络方法全部重跑。

检查点、盘中成交方式同第 176 步（src/final_intraday176.py）：开盘 + 7 根 30 分钟线收盘 + 收盘；盘中查表用昨天收盘的状态；
盘中涨停价买不进、跌停价卖不出；盘中每笔 = 手续费 + 冲击（同公式）+ 半个价差。

S122_MODEL=lv S122_CAP=1 python -m src.final_intraday178 build_early PROD [进程数]   # 早期样本的盘中数组（雪球 h1617 + fresh 2021 以前；call fresh 2021 以前）
S122_MODEL=lv S122_CAP=1 python -m src.final_intraday178 coverage PROD                # 早期样本按年数有盘中检查的比例

第 178b 步（研究日志第 178b 步登记，11-11 23:49）：S178_SPREAD=0 时盘中不加半个价差（只算手续费 + 冲击），结果写到 p3/final_intraday178b/，
盘中数组仍读第 178 步的（ARR）。S178_SPREAD=0 ... python -m src.final_intraday178 check_spread PROD   # 价差只进成本、不改交易路径
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_intraday176 as FI
from .p3 import OUTD

ARR = OUTD / "final_intraday178"                                   # 早期样本的盘中数组（第 178 步建的）
SPREAD = os.environ.get("S178_SPREAD", "1") != "0"                # 11-11 23:48 用户："你不要考虑什么价差了" → 第 178b 步 S178_SPREAD=0
OUT = ARR if SPREAD else OUTD / "final_intraday178b"
LATE0 = FI.LATE0
EARLY = {"sb": ("sb_final_h1617", "sb_final_fresh"), "call": ("call172_fresh", "call172_h1617")}      # 第 229 步加 call172_h1617
JOBKEY = {"sb_final_h1617": "h1617", "sb_final_fresh": "fresh", "call172_fresh": "fresh", "call172_h1617": "h1617"}


# ─────────────────────────── 早期样本的盘中数组 ───────────────────────────
def _one_early(args):
    """同 p3_dl9._one / final_call172._one 的起息日取法：2016–2017 组用 p3_step64._issue(…, 22)，其余月份只留 2021 年以前起息的。"""
    from . import p3_dl9 as D9
    from . import p3_step60 as S60
    from . import p3_step64 as S64
    from . import report_snowball as RS
    prod = FI._G["prod"]
    _, code, sample, kind, market, seed, wins = args
    m = D9._market(code, market, seed)
    if m is None:
        return []
    cl, F, lim, vol = m
    rr = np.log(cl).diff().dropna()
    if kind == "其余月份":
        dates = {w: t for w, t in S60.issue_dates(cl, vol, rr).items() if str(w) < LATE0}
    elif kind == "2016–2017":
        dates = S64._issue(cl, vol, rr, 22)
    else:
        raise ValueError(kind)
    out = []
    for w, t0 in dates.items():
        if prod == "sb":
            p, Fe, e, end = RS._contract_path(cl, vol, F, t0)
        else:
            from . import final_call172 as F172
            p, Fe, e, end = F172._call_path(cl, vol, F, t0)
        r = FI._intra(prod, p, e, code)
        r.update(sample=sample, kind=kind, code=code, window=str(w))
        out.append(r)
    return out


def build_early(prod, procs=4):
    from . import p3_dl9 as D9
    OUT.mkdir(parents=True, exist_ok=True)
    jobs_all = D9._jobs("sb", "real")
    for name in EARLY[prod]:
        f = ARR / f"intra_{name}_early.npz"
        if f.exists():
            print(f"{name}：已有，跳过", flush=True)
            continue
        t0 = time.time()
        meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        keep = np.arange(len(meta)) if name.endswith("h1617") else np.where(meta.window.astype(str) < LATE0)[0]
        pos = {tuple(r): i for i, r in enumerate(meta.iloc[keep][FI.KEY].astype(str).itertuples(index=False, name=None))}
        N, T = len(keep), FI._TMAX()
        A = {k: np.zeros((N, T, FI.NK), np.float32) for k in ("R", "D", "H", "SP")}
        A["R"][:] = 1.0
        A["L"] = np.zeros((N, T, FI.NK), np.int8)
        A["have"] = np.zeros((N, T), bool)
        Q = {k: np.zeros((N, T), np.float32) for k in ("S", "delta", "hs")}
        chk, seen = [], np.zeros(N, bool)
        with Pool(procs, initializer=FI._init, initargs=(prod,)) as pool:
            for recs in pool.imap_unordered(_one_early, jobs_all[JOBKEY[name]], chunksize=2):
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
        np.savez_compressed(f, idx=keep, seen=seen, **A, **{f"re_{k}": v for k, v in Q.items()})
        c = np.array(chk, float)
        print(f"{name}（早期）：{seen.sum()} / {N} 份对上；查表自查最大差 {np.nanmax(c):.2e}；有盘中检查的天 {A['have'].sum():,}；{time.time() - t0:.0f} 秒", flush=True)


def coverage(prod):
    """早期样本：存续日（不含起息日、结束以后）里有盘中检查的比例，按起息年份、按日历年。"""
    from . import final_core as FC
    rows = []
    for name in EARLY[prod]:
        z = np.load(ARR / f"intra_{name}_early.npz")
        B, meta = FC.load(name)
        idx = z["idx"]
        m = (B["mask"].numpy()[idx] > 0)
        roll = B["roll"].numpy()[idx] > 0
        live = m & ~roll
        live[:, 0] = False
        have = z["have"]
        win = meta.iloc[idx].window.astype(str).str[:4].values
        for y in np.unique(win):
            s = win == y
            rows.append(dict(set=name, 起息年=y, 份数=int(s.sum()), 存续日=int(live[s].sum()), 有盘中检查=float((have[s] & live[s]).sum() / max(live[s].sum(), 1)),
                             重建对上=float(z["seen"][s].mean())))
        rows.append(dict(set=name, 起息年="全部", 份数=len(idx), 存续日=int(live.sum()), 有盘中检查=float((have & live).sum() / max(live.sum(), 1)), 重建对上=float(z["seen"].mean())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"coverage_{prod}.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


# ─────────────────────────── 读数据：dl9 + 盘中数组 + 昨天收盘的状态 ───────────────────────────
SETS = {"sb": {"late": ("sb_final_real", "sb_final_fresh"), "early": ("sb_final_h1617", "sb_final_fresh")},
        "call": {"late": ("call172_real", "call172_fresh"), "early": ("call172_fresh",), "h1617": ("call172_h1617",)}}      # 第 229 步加 h1617 段


def _state_sb(name, meta_all):
    """雪球：final_b 的逐日状态（vol、d、ki、cp、x），按（sample、kind、code、window）对齐到 dl9 的顺序。"""
    from . import final_b as FB
    g, mg = FB.load(name.replace("sb_final_", ""))
    key = lambda mm: mm["sample"].astype(str) + "|" + mm["kind"] + "|" + mm["code"].astype(str) + "|" + mm["window"].astype(str)
    pos = pd.Series(np.arange(len(mg)), index=key(mg))
    assert pos.index.is_unique and len(mg) == len(meta_all)
    j = pos.loc[key(meta_all).values].values
    x = g["x"][j].astype(np.float64)
    S = g["S"][j].astype(np.float64)
    s0 = np.where(np.abs(x) > 1e-12, S / np.where(np.abs(x) > 1e-12, x, 1.0), 1.0)
    return dict(vol=g["vol"][j].astype(np.float64), day=g["d"][j].astype(np.int64), ki=g["ki"][j] > 0, cp=g["cp"][j].astype(np.float64), s0=s0)


def _state_call(B):
    """call：dl9 的输入特征 ln_x、剩余期限（= 1 − age）、vol（第 178 步核对过：BS delta ÷ s0 跟数据里的 delta 最大差 1e-6）。"""
    F = B["F"].numpy().astype(np.float64)
    S = B["S"].numpy().astype(np.float64)
    s0 = S / np.exp(F[..., 0])
    day = np.rint((1.0 - F[..., 1]) * C.DAYS).astype(np.int64)
    return dict(vol=F[..., 2], day=day, ki=np.zeros(S.shape, bool), cp=np.zeros(S.shape), s0=s0)


def load(prod, name, part, spread=None):
    from . import final_core as FC
    spread = SPREAD if spread is None else spread
    B, meta = FC.load(name)
    f = (FI.OUT / f"intra_{name}.npz") if part == "late" else (ARR / f"intra_{name}_early.npz")
    z = np.load(f)
    idx = z["idx"]
    Z = _state_sb(name, meta) if prod == "sb" else _state_call(B)
    Z = {k: v[idx] for k, v in Z.items()}
    B = FC.sub(B, torch.from_numpy(idx))
    meta = meta.iloc[idx].reset_index(drop=True)
    I = {k: torch.from_numpy(np.ascontiguousarray(z[k])) for k in ("R", "D", "H", "SP", "L")}
    I["have"] = torch.from_numpy(z["have"])
    I["L"] = I["L"].float()
    if not spread:                                                     # 第 178b 步：盘中不加半个价差
        I["SP"] = torch.zeros_like(I["SP"])
    zk = None
    if prod == "sb":
        from . import final_eval as FE
        za = FE.zak_arrays(name)
        if za:
            zk = {k: v[idx] for k, v in za.items()}
    return dict(prod=prod, name=name, part=part, B=B, meta=meta, I=I, Z=Z, zak_close=zk, idx=idx)


# ─────────────────────────── 查表、Zakamouline、LMKW ───────────────────────────
def _tables():
    if "tab" not in _G:
        from . import final_dh as FD
        from . import stock_pipeline as P
        FD._init_real()
        _G["tab"] = P._G["tables"]["snowball"]
    return _G["tab"]


_G = {}


def greeks_pts(prod, vol, day, x, ki, cp):
    """逐点（一维数组）的 delta、gamma：雪球按倾斜局部波动表（同 FI._greeks），call 按 BS。"""
    if prod == "call":
        from .pricing import bs_call_greeks
        tau = C.CALL_T - day / C.DAYS
        _, d, g, _ = bs_call_greeks(x, tau, vol)
        return np.asarray(d, float), np.asarray(g, float)
    d, g = FI._greeks("sb", vol, day, x[:, None], ki, cp)
    return d[:, 0], g[:, 0]


def delta_pts(prod, vol, day, x, ki, cp):
    if prod == "call":
        from .pricing import bs_call_greeks
        _, d, _, _ = bs_call_greeks(x, C.CALL_T - day / C.DAYS, vol)
        return np.asarray(d, float)
    from . import final_rulefam as FR
    return FR.sb_delta(_tables(), ki, vol, day, x, cp)


def zak_pts(prod, vol, day, x, ki, cp, S, d, g, gam):
    """Zakamouline 2005 式 20–22（同 src/final_rulefam.zak；call 就是原式）：返回（中心 − 截过的 delta，半宽），逐点。"""
    from . import final_core as FC
    LAM = 0.5 * (C.FEE_BUY + C.FEE_SELL) * FC.WIDTH_FEE_MULT                    # 第 220 步：默认 1
    T_ = C.SB_T if prod == "sb" else C.CALL_T
    v = np.maximum(vol, 0.05)
    Gm = np.abs(g)
    tau = np.maximum((T_ * C.DAYS - day) / C.DAYS, 1.0 / C.DAYS)
    zh = 1.08 * LAM ** 0.31 / v ** 0.25 * (Gm / gam) ** 0.5 + LAM / (gam * S * v ** 2 * tau)
    K = 6.85 * LAM ** 0.78 / v ** 0.25 * (gam * S ** 2 * Gm) ** 0.15
    vm = np.where(g < 0, v * np.sqrt(np.maximum(1 - K, 0.25)), v * np.sqrt(1 + K))      # 雪球：gx < 0 时对冲者多 gamma（同 final_rulefam）；call 的 gx > 0：卖方少 gamma，调高波动（原式）
    dm = delta_pts(prod, vm, day, x, ki, cp)
    zc = np.clip(dm, -C.DELTA_CAP, C.DELTA_CAP) - np.clip(d, -C.DELTA_CAP, C.DELTA_CAP)
    return zc, zh


def zak_close(D, gam):
    """收盘时的 zc、zh（今天的状态）：雪球用第 151b 步存的数组（逐份同 final_eval）；call 现算（同一个公式）。"""
    if D["zak_close"] is not None:
        return torch.from_numpy(D["zak_close"][f"zc{gam}"]), torch.from_numpy(D["zak_close"][f"zh{gam}"])
    return zak_close_calc(D, gam)


def zak_close_calc(D, gam):
    B, Z, prod = D["B"], D["Z"], D["prod"]
    m = (B["mask"].numpy() > 0)
    after = (B["roll"].numpy() > 0) & (np.arange(m.shape[1])[None, :] > 0)
    live = m & ~after
    i, t = np.where(live)
    S = B["S"].numpy().astype(np.float64)[i, t]
    x = S / Z["s0"][i, t]
    d, g = greeks_pts(prod, Z["vol"][i, t], Z["day"][i, t], x, Z["ki"][i, t], Z["cp"][i, t])
    zc_, zh_ = zak_pts(prod, Z["vol"][i, t], Z["day"][i, t], x, Z["ki"][i, t], Z["cp"][i, t], S, d, g, gam)
    zc = np.zeros(m.shape, np.float32)
    zh = np.zeros(m.shape, np.float32)
    zc[i, t], zh[i, t] = zc_, zh_
    return torch.from_numpy(zc), torch.from_numpy(zh)


def _day_max(prod):
    if prod == "call":
        return 10 ** 6
    return _tables().t0.data["pre_delta"].shape[1] - 1


def zak_intra(D, t, gam):
    """第 t 天各盘中检查点的 zc、zh（N × NK）：状态 = 昨天收盘的，价格 = 盘中价。"""
    B, Z, I, prod = D["B"], D["Z"], D["I"], D["prod"]
    N = B["S"].shape[0]
    Sk = (B["S"][:, t:t + 1] * I["R"][:, t]).numpy().astype(np.float64)
    pv = t - 1
    s0 = Z["s0"][:, pv][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Sk / s0
    rep = lambda a: np.repeat(a[:, pv][:, None], FI.NK, 1).ravel()
    vol, day, ki, cp = rep(Z["vol"]), rep(Z["day"]), rep(Z["ki"]), rep(Z["cp"])
    day = np.clip(day, 0, _day_max(prod))
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, 0.3)
    x = np.where(np.isfinite(x) & (x > 0), x, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d, g = greeks_pts(prod, vol, day, x.ravel(), ki, cp)
        zc, zh = zak_pts(prod, vol, day, x.ravel(), ki, cp, Sk.ravel(), d, g, gam)
    ok = I["have"][:, t].numpy()[:, None] & np.isfinite(zc.reshape(N, -1)) & np.isfinite(zh.reshape(N, -1))
    zc = np.where(ok, zc.reshape(N, -1), 0.0)
    zh = np.where(ok, zh.reshape(N, -1), 0.0)
    return torch.from_numpy(zc.astype(np.float32)), torch.from_numpy(zh.astype(np.float32))


K2PI = np.sqrt(2.0 / np.pi)


def leland_vol(vol, k, dt):
    """第 198 步：Leland 1985 式 (13)，σ̂² = σ²·[1 + √(2/π)·(k/σ)/√Δt]；k = 买卖一个来回的成本率，Δt = 调仓间隔（年）。σ 下限 5%（同 zak_pts）。"""
    v = np.maximum(vol, 0.05)
    return v * np.sqrt(1.0 + K2PI * k / (v * np.sqrt(dt)))


def leland_pts(prod, vol, day, x, k, dt):
    """第 198 步：Leland 目标相对现在目标的移动 = BS delta(σ̂) − BS delta(σ)（只做 call：卖方复制凸的收益，σ 调高，原文脚注 15）。"""
    assert prod == "call", "Leland 只用在 call 上（雪球 gamma 变号，见第 167 步 HWW）"
    d0 = delta_pts(prod, vol, day, x, None, None)
    d1 = delta_pts(prod, leland_vol(vol, k, dt), day, x, None, None)
    return np.clip(d1, -C.DELTA_CAP, C.DELTA_CAP) - np.clip(d0, -C.DELTA_CAP, C.DELTA_CAP)


def leland_close(D, k, dt):
    """收盘时的移动（今天的状态，同 zak_close_calc 的取点）。"""
    B, Z, prod = D["B"], D["Z"], D["prod"]
    m = (B["mask"].numpy() > 0)
    after = (B["roll"].numpy() > 0) & (np.arange(m.shape[1])[None, :] > 0)
    i, t = np.where(m & ~after)
    x = B["S"].numpy().astype(np.float64)[i, t] / Z["s0"][i, t]
    zc = np.zeros(m.shape, np.float32)
    zc[i, t] = leland_pts(prod, Z["vol"][i, t], Z["day"][i, t], x, k, dt)
    return torch.from_numpy(zc)


def leland_intra(D, t, k, dt):
    """第 t 天各盘中检查点的移动（N × NK）：状态 = 昨天收盘的，价格 = 盘中价（同 zak_intra）。"""
    B, Z, I, prod = D["B"], D["Z"], D["I"], D["prod"]
    N = B["S"].shape[0]
    Sk = (B["S"][:, t:t + 1] * I["R"][:, t]).numpy().astype(np.float64)
    pv = t - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Sk / Z["s0"][:, pv][:, None]
    rep = lambda a: np.repeat(a[:, pv][:, None], FI.NK, 1).ravel()
    vol, day = rep(Z["vol"]), np.clip(rep(Z["day"]), 0, _day_max(prod))
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, 0.3)
    x = np.where(np.isfinite(x) & (x > 0), x, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        zc = leland_pts(prod, vol, day, x.ravel(), k, dt).reshape(N, -1)
    ok = I["have"][:, t].numpy()[:, None] & np.isfinite(zc)
    return torch.from_numpy(np.where(ok, zc, 0.0).astype(np.float32))


def lmkw_intra(D, t, eta, main):
    """第 t 天各盘中检查点的 LMKW 数组（N × NK）：S、半宽按盘中价格、盘中 gamma（I["H"]），sd、成交额用当天的（同收盘）。"""
    from . import final_lmkw as LM
    B, I = D["B"], D["I"]
    K = FI.NK
    Sk = B["S"][:, t:t + 1] * I["R"][:, t]
    A = LM._arrays(dict(S=Sk, sd=B["sd"][:, t:t + 1].expand(-1, K), adv=B["adv"][:, t:t + 1].expand(-1, K), hs=I["H"][:, t]), eta, main)
    return A


def step_frac(q_prev, tgt, A, mode, frac, n_sub=None):
    """final_lmkw.step 的"积分 frac 天"版：frac = 1 时逐行同 LM.step（子步长 1/N_SUB 天，共 N_SUB·frac 步）。A 里是这一个时点的一维数组。
    frac 可以是数，也可以是每份合约一个的张量（11-11 20:25 按独立核对改：当天没有盘中检查的合约，收盘积分 1 天）。frac = 0 时不动，
    不再算 ∞ × 0（只算手续费时速度是 ∞，原来会出 NaN）。"""
    from . import final_lmkw as LM
    n_sub = n_sub or LM.N_SUB
    x = (q_prev - tgt).double()
    h = (A["lww"] if mode == "ww_mms" else A["lh"]).double()
    d0 = (x.abs() - h).clamp(min=0.0)
    fr = torch.as_tensor(frac, dtype=torch.float64).expand_as(d0)
    on = fr > 0
    if mode == "edge":
        d = torch.zeros_like(d0)
    elif mode == "ww_mms":
        d = torch.where(on, d0 * torch.exp(-A["lkap"].double() * torch.where(on, fr, torch.ones_like(fr))), d0)
    else:
        L, kt, v = A["lL"].double(), A["lk"].double(), A["lv"].double()
        kap = A["lkap"].double()
        lin = (L <= 1e-12) | ~torch.isfinite(v) | (kt <= 0)
        d = d0.clone()
        dt = 1.0 / n_sub
        Ls = L.clamp(min=1e-300)
        steps = torch.round(n_sub * fr).long()
        for s in range(int(steps.max()) if steps.numel() else 0):
            pos = (d > 0) & (steps > s)
            if not bool(pos.any()):
                break
            u = v * LM.R_of(kt, d / Ls)
            rate = torch.where(pos, u / d.clamp(min=1e-300), torch.zeros_like(d))
            d = torch.where(pos, d * torch.exp(-rate * dt), d)
        d_lin = torch.where(on, d0 * torch.exp(-(kap * torch.where(on, fr, torch.ones_like(fr))).clamp(max=700.0)), d0)
        d = torch.where(lin, d_lin, d)
    q = torch.where(x.abs() > h, tgt.double() + torch.sign(x) * (h + d), q_prev.double())
    return q.float()


# ─────────────────────────── 损益 ───────────────────────────
LMK = {"lmkw": "flow", "lmkw_edge": "edge", "ww_mms": "ww_mms"}
INTRA_KINDS = ("d30", "ww", "dtol", "dtol_ww", "fband", "atol", "zak", "lmkw", "lmkw_edge", "ww_mms", "leland", "stop", "ww_stop")
FRAC_INTRA = 1.0 / 8.0


def pnl(D, kind, prm=None, intra=True, main=True, extra=0.0, idle=None, ret_daily=False, force_close=None, force_open=None, mult=None, ret_trades=False, allow_close=None, band_close=None):
    """一份合约逐日的对冲损益。kind：
    daily（收盘调到 δ）/ d30（每个检查点都调到 δ）/ every（每 n 天，只在收盘）/ ww（γ）/ dtol（H）/ dtol_ww（出 WW 带调回 δ，收盘调到 δ = 第 176 步 I2）/
    fband（H）/ atol（h）/ zak（γ）/ lmkw、lmkw_edge、ww_mms（η）/ leland（k、dt；第 198 步，只做 call：每个检查点调到 BS delta(σ̂)）/
    every_r（n、phase；第 201 步按独立核对加：每 n 天，相位可逐份给，计划日被涨跌停挡住就接着调）/
    stop（L；第 199 步，带教的止损线：自上次调仓以来累加 (持仓 − 上一个检查点的 δ) × 股价变化，≤ −L 就调到 δ；
    dd = True 时第 200 步的回撤版：从自上次调仓以来的最高点回落 L 就调，默认关 = 第 199 步）/
    ww_stop（ww_gamma、L；第 202 步：WW 带 + 止损线。A 的累加同 stop，A ≤ −L 就调到 δ，否则照 WW 带；A 只在持仓回到 δ 时清零，调到带边不清零）。
    intra = False：只在收盘，逐行同 final_core.pnl；intra = True：开盘 + 7 根 30 分钟线收盘各检查一次（同第 176 步），然后收盘。
    LMKW 的速度：只在收盘时收盘积分 1 天；加盘中时 7 根线收盘和收盘各积分 1/8 天、开盘不积分（第 178 步登记）。
    第 189 步加的可选参数（默认 None = 跟原来逐行一样）：force_close[N, T]（当天收盘调回 δ）、force_open[N, T]（当天开盘检查点调回 δ）、
    mult[N, T]（当天带宽倍数，盘中和收盘都乘；只对 ww 起作用）。都照旧受涨跌停、2 倍上限、7 天规则约束。
    第 253e 步加：allow_close[N, T]（bool；给了就只有这些日子允许在收盘按规则调仓，其余日子持仓不动；force_close、到期照旧；默认 None = 跟原来一样）。
    第 253h 步加：band_close = (mask[N, T], H)：mask 为真的那天收盘，按规则调完以后 |q − δ| 仍 > H 就调回 δ（默认 None = 跟原来一样）。"""
    from . import final_core as FC
    from . import final_lmkw as LM
    prm = prm or {}
    idle = FC.MAX_IDLE if idle is None else idle
    B, I, prod = D["B"], D["I"], D["prod"]
    S, d, lim, sd, adv, m, roll = (B[k] for k in ("S", "delta", "lim", "sd", "adv", "mask", "roll"))
    N, T = S.shape
    Y = C.IMPACT_CAL["eta"] if main else 0.0
    qs, NOT = C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"]
    cap = C.DELTA_CAP
    scale = (FC.LAM_BAR * FC.WIDTH_FEE_MULT / C.FEE_SELL * 1000.0 / float(prm.get("ww_gamma", 1000.0))) ** (1.0 / 3.0)     # 第 220 步：WIDTH_FEE_MULT 默认 1
    h_ = float(prm.get("h", 0.0))
    use_intra = intra and kind in INTRA_KINDS
    if kind == "zak":
        zc_c, zh_c = zak_close(D, prm["g"])
    if kind == "leland":
        zc_c = leland_close(D, prm["k"], prm["dt"])
    if kind in LMK:
        LA = LM.arrays(B, prm.get("eta", 1000.0), main)
    frac_c = FRAC_INTRA if use_intra else 1.0
    stp = dict(A=torch.zeros(N), tref=torch.zeros(N), sref=S[:, 0].clone())         # 第 199 步：止损线的累计偏离盈亏、上一个检查点的 δ 和股价
    stp["M"] = torch.zeros(N)                                                       # 第 200 步：自上次调仓以来 A 的最高值（起点 0）
    L_stop = float(prm.get("L", 0.0))
    DD = bool(prm.get("dd", False))
    TP = float(prm["tp"]) if "tp" in prm else None                                 # 第 205 步：止盈，A ≥ tp 也调回 δ（不给 tp 时跟原来一样）
    STOPK = kind in ("stop", "ww_stop")                                             # 第 202 步：两种止损共用 A 的累加
    nst = dict(open=torch.zeros(N), intra=torch.zeros(N), close=torch.zeros(N))     # 第 202 步：止损成交次数（开盘 / 盘中 7 根线 / 收盘），只计数
    # 第 201 步（按独立核对改）：every_r = 每 N 天调到 δ，每份合约自己的起点相位，计划日被涨跌停挡住就第二天接着调
    evr = dict(pend=torch.zeros(N, dtype=torch.bool), ph=torch.as_tensor(prm.get("phase", 0)).long().expand(N).clone(),
               n=torch.as_tensor(prm.get("n", 1)).long().expand(N).clone()) if kind == "every_r" else None   # 第 246 步：n 可以逐份给（传整数时跟原来一样）

    acc = dict(fee=torch.zeros(N), imp=torch.zeros(N))

    def cost(tr, px, t, extra_rate):
        notl = tr.abs() * px
        phi = notl * NOT / adv[:, t]
        imp = Y * sd[:, t] * torch.sqrt(phi + 1e-10) * torch.clamp(torch.sqrt((phi + 1e-10) / qs), max=1.0)
        fee = torch.where(tr > 0, torch.full_like(tr, C.FEE_BUY * FC.FEE_MULT), torch.full_like(tr, C.FEE_SELL * FC.FEE_MULT))
        acc["fee"] = acc["fee"] + fee * notl * m[:, t]                      # 只用于报告：手续费、冲击分开（核对第 3 条）
        acc["imp"] = acc["imp"] + imp * notl * m[:, t]
        return (fee + imp + extra_rate) * notl

    def apply(qin, tk, hk, sk, s_last, zc, zh, A, frac, t, at_close):
        if kind in ("daily", "d30"):
            return tk
        if kind == "every":
            return tk if t % int(prm["n"]) == 0 else qin
        if kind == "every_r":
            return torch.where((((t + evr["ph"]) % evr["n"]) == 0) | evr["pend"], tk, qin)
        if kind == "ww":
            return torch.minimum(torch.maximum(qin, tk - hk * scale), tk + hk * scale)
        if kind == "dtol":
            return torch.where((qin - tk).abs() > h_, tk, qin)
        if kind == "dtol_ww":
            return tk if at_close else torch.where((qin - tk).abs() > hk * scale, tk, qin)
        if kind == "fband":
            return torch.minimum(torch.maximum(qin, tk - h_), tk + h_)
        if kind == "atol":
            return torch.where((sk / s_last - 1).abs() > h_, tk, qin)
        if kind == "zak":
            c0 = (tk + zc).clamp(-cap, cap)
            return torch.minimum(torch.maximum(qin, c0 - zh), c0 + zh)
        if kind in LMK:
            return step_frac(qin, tk, A, LMK[kind], frac)
        if kind == "leland":
            return (tk + zc).clamp(-cap, cap)
        if kind == "stop":
            if DD:                                                                  # 第 200 步：A − max(M, A) ≤ −L
                return torch.where(stp["A"] - torch.maximum(stp["M"], stp["A"]) <= -L_stop, tk, qin)
            if TP is not None:
                return torch.where((stp["A"] <= -L_stop) | (stp["A"] >= TP), tk, qin)
            return torch.where(stp["A"] <= -L_stop, tk, qin)
        if kind == "ww_stop":                                                       # 第 202 步
            return torch.where(stp["A"] <= -L_stop, tk, torch.minimum(torch.maximum(qin, tk - hk * scale), tk + hk * scale))
        raise ValueError(kind)

    q_prev = torch.zeros(N)
    last = torch.zeros(N)
    s_last = S[:, 0].clone()
    P, Cc, Ci, dev, nd, ntr, nin, vin, vall, se, csp = (torch.zeros(N) for _ in range(11))
    nidle = torch.zeros(N)                                                          # 第 201 步：7 天规则（上限）把持仓改了的天数，只计数，不改损益
    daily = []
    trs = []                                                                        # 第 234 步：ret_trades = True 时存每天收盘的成交（份数，只在收盘调的规则就是全部成交）
    tib, tis = [], []                                                               # 第 235 步：每天盘中各检查点的买入、卖出金额（按检查点价格，占名义本金）
    for t in range(T):
        tgt = d[:, t].clamp(-cap, cap)
        hed = torch.zeros(N)
        cin = torch.zeros(N)
        qin = q_prev
        did_in = torch.zeros(N, dtype=torch.bool)
        ib_t, is_t = torch.zeros(N), torch.zeros(N)
        if t > 0 and use_intra:
            s_ref = S[:, t - 1]
            act0 = I["have"][:, t] & (m[:, t] > 0)
            if kind == "zak":
                zci, zhi = zak_intra(D, t, prm["g"])
            if kind == "leland":
                zci = leland_intra(D, t, prm["k"], prm["dt"])
            if kind in LMK:
                Ai = lmkw_intra(D, t, prm.get("eta", 1000.0), main)
            for k in range(FI.NK):
                sk = S[:, t] * I["R"][:, t, k]
                tk = I["D"][:, t, k].clamp(-cap, cap)
                hk = I["H"][:, t, k] if mult is None else I["H"][:, t, k] * mult[:, t]
                zc = zci[:, k] if kind in ("zak", "leland") else None
                zh = zhi[:, k] if kind == "zak" else None
                A = {a: v[:, k] for a, v in Ai.items()} if kind in LMK else None
                fr = 0.0 if k == 0 else FRAC_INTRA
                if STOPK:
                    stp["A"] = stp["A"] + torch.where(act0, (qin - stp["tref"]) * (sk - stp["sref"]), torch.zeros(N))
                trig = stp["A"] <= -L_stop
                qk = apply(qin, tk, hk, sk, s_last, zc, zh, A, fr, t, False)
                if force_open is not None and k == 0:
                    qk = torch.where(force_open[:, t], tk, qk)
                qk = qk.clamp(-cap, cap)
                if main and FC.LIMITS:
                    qk = torch.where(I["L"][:, t, k] > 0, torch.minimum(qk, qin), qk)
                    qk = torch.where(I["L"][:, t, k] < 0, torch.maximum(qk, qin), qk)
                qk = torch.where(act0, qk, qin)
                tr = qk - qin
                hed = hed + torch.where(act0, qin * (sk - s_ref), torch.zeros(N))
                s_ref = torch.where(act0, sk, s_ref)
                cin = cin + cost(tr, sk, t, I["SP"][:, t, k] + extra) * m[:, t]
                csp = csp + I["SP"][:, t, k] * tr.abs() * sk * m[:, t]
                vin = vin + tr.abs() * sk * m[:, t]
                if ret_trades:
                    ib_t = ib_t + torch.clamp(tr, min=0) * sk * m[:, t]
                    is_t = is_t + torch.clamp(-tr, min=0) * sk * m[:, t]
                moved = (tr != 0) & act0
                if kind == "stop":
                    stp["M"] = torch.where(moved, torch.zeros(N), torch.maximum(stp["M"], stp["A"]))
                    stp["A"] = torch.where(moved, torch.zeros(N), stp["A"])
                    stp["tref"] = torch.where(act0, tk, stp["tref"])
                    stp["sref"] = torch.where(act0, sk, stp["sref"])
                if kind == "ww_stop":                                               # 第 202 步：持仓回到 δ 才清零（调到带边不清零）
                    ex = act0 & trig & moved & (qk == tk)
                    nst["open" if k == 0 else "intra"] = nst["open" if k == 0 else "intra"] + ex.float()
                    stp["A"] = torch.where(act0 & (qk == tk), torch.zeros(N), stp["A"])
                    stp["tref"] = torch.where(act0, tk, stp["tref"])
                    stp["sref"] = torch.where(act0, sk, stp["sref"])
                did_in = did_in | moved
                s_last = torch.where(moved, sk, s_last)
                qin = qk
            hed = hed + qin * (S[:, t] - s_ref)
            last = torch.where(did_in, torch.full_like(last, float(t)), last)
        elif t > 0:
            hed = q_prev * (S[:, t] - S[:, t - 1])
        # 收盘：同 final_core.pnl，"昨天持仓"换成盘中最后的持仓 qin
        if t == 0:
            q = tgt
        else:
            hc = B["hs"][:, t] if mult is None else B["hs"][:, t] * mult[:, t]
            A = {a: v[:, t] for a, v in LA.items()} if kind in LMK else None
            fc = frac_c
            if use_intra and kind in LMK:                                      # 11-11 20:25 按独立核对改：当天没有盘中检查的合约收盘积分 1 天，一天合计仍是 1 天
                fc = torch.where(I["have"][:, t] & (m[:, t] > 0), torch.full((N,), FRAC_INTRA), torch.ones(N))
            if STOPK:
                stp["A"] = stp["A"] + torch.where(m[:, t] > 0, (qin - stp["tref"]) * (S[:, t] - stp["sref"]), torch.zeros(N))
            trig_c = stp["A"] <= -L_stop
            q = apply(qin, tgt, hc, S[:, t], s_last, zc_c[:, t] if kind in ("zak", "leland") else None, zh_c[:, t] if kind == "zak" else None, A, fc, t, True)
            if allow_close is not None:                                            # 第 253e 步：只在允许的日子按规则调
                q = torch.where(allow_close[:, t], q, qin)
            if band_close is not None:                                             # 第 253h 步：指定日子的额外容忍带
                hb = band_close[1][:, t] if torch.is_tensor(band_close[1]) else float(band_close[1])     # 第 265 步：H 可以逐份逐日给
                q = torch.where(band_close[0][:, t] & ((q - tgt).abs() > hb), tgt, q)
            if force_close is not None:
                q = torch.where(force_close[:, t], tgt, q)
            if idle:
                nidle = nidle + ((t - last >= idle) & (q != tgt) & (m[:, t] > 0)).float()
                q = torch.where(t - last >= idle, tgt, q)
            q = torch.where(roll[:, t] > 0, tgt, q)
        q = q.clamp(-cap, cap)
        if main and FC.LIMITS:
            q = torch.where(lim[:, t] > 0, torch.minimum(q, qin), q)
            q = torch.where(lim[:, t] < 0, torch.maximum(q, qin), q)
        q = torch.where(m[:, t] > 0, q, qin)
        tr = q - qin
        if ret_trades:
            trs.append((tr * m[:, t]).clone())
            tib.append(ib_t)
            tis.append(is_t)
        if kind == "every_r" and t > 0:
            due = (((t + evr["ph"]) % evr["n"]) == 0) | evr["pend"]
            evr["pend"] = torch.where(m[:, t] > 0, due & (q != tgt), evr["pend"])
        if kind == "stop":
            live_t = m[:, t] > 0
            stp["M"] = torch.where((tr != 0) & live_t, torch.zeros(N), torch.maximum(stp["M"], stp["A"]))
            stp["A"] = torch.where((tr != 0) & live_t, torch.zeros(N), stp["A"])
            stp["tref"] = torch.where(live_t, tgt, stp["tref"])
            stp["sref"] = torch.where(live_t, S[:, t], stp["sref"])
        if kind == "ww_stop":                                                       # 第 202 步：收盘持仓回到 δ（止损、7 天规则、起息、结束日）才清零
            live_t = m[:, t] > 0
            if t > 0:
                nst["close"] = nst["close"] + (live_t & trig_c & (tr != 0) & (q == tgt)).float()
            stp["A"] = torch.where(live_t & (q == tgt), torch.zeros(N), stp["A"])
            stp["tref"] = torch.where(live_t, tgt, stp["tref"])
            stp["sref"] = torch.where(live_t, S[:, t], stp["sref"])
        did =((tr != 0) & (m[:, t] > 0)) | did_in
        last = torch.where(did, torch.full_like(last, float(t)), last)
        s_last = torch.where((tr != 0) & (m[:, t] > 0), S[:, t], s_last)
        c = cost(tr, S[:, t], t, 0.0) * m[:, t]
        if t > 0:
            hed = hed - C.R * FC.DT * q_prev * S[:, t - 1]
        e = (B["opt"][:, t] + hed) * m[:, t]
        g = e - c - cin
        se = se + (e.double() ** 2).float()
        P = P + g
        Cc = Cc + c + cin
        Ci = Ci + cin
        vall = vall + tr.abs() * S[:, t] * m[:, t]
        dev = dev + (q - tgt) * S[:, t] * m[:, t]
        nd = nd + m[:, t]
        ntr = ntr + did.float()
        nin = nin + did_in.float()
        if ret_daily:
            daily.append(g)
        q_prev = q
    out = dict(p=P, c=Cc, c_in=Ci, c_sp=csp, c_fee=acc["fee"], c_imp=acc["imp"], dev=dev / nd.clamp(min=1), ntr=ntr, n_in=nin, v_in=vin, v_all=vall + vin, se=se, n_idle=nidle,
               n_stop_open=nst["open"], n_stop_in=nst["intra"], n_stop_close=nst["close"])
    if ret_daily:
        out["pd"] = torch.stack(daily, 1)
    if ret_trades:
        out["tr"] = torch.stack(trs, 1)
        out["tib"], out["tis"] = torch.stack(tib, 1), torch.stack(tis, 1)
    return out


# ─────────────────────────── 评价 ───────────────────────────
BOTH = ("收盘", "盘中")
H_GRID = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)
FAMS = {                                                           # 同 final_eval.RULE_FAMS（第 151b 步）；LMKW 的 η 网格同 final_eval.lmkw_hedgers
    "每 N 天": [(f"每 {n} 天", "every", dict(n=n), ("收盘",)) for n in (2, 3, 4, 5, 6, 7)],
    "delta 容忍带": [(f"delta 容忍带 H{h:g}", "dtol", dict(h=h), BOTH) for h in H_GRID],
    "固定带宽": [(f"固定带宽 H{h:g}", "fband", dict(h=h), BOTH) for h in H_GRID],
    "股价容忍带": [(f"股价容忍带 h{h:g}", "atol", dict(h=h), BOTH) for h in (0.01, 0.02, 0.03, 0.05, 0.075, 0.1)],
    "WW 带": [(f"WW γ{g:g}", "ww", dict(ww_gamma=float(g)), BOTH) for g in (10, 30, 100, 300, 1000, 3000, 10000)],
    "Zakamouline 带": [(f"Zakamouline γ{g}", "zak", dict(g=g), BOTH) for g in (30, 100, 300, 1000, 3000, 10000)],
    "LMKW 带 + 有限速度": [(f"LMKW η{e:g}", "lmkw", dict(eta=float(e)), BOTH) for e in (10, 30, 100, 300, 1000, 3000, 10000)],
}
SEL_FAMS = ("每 N 天", "delta 容忍带", "固定带宽", "股价容忍带", "WW 带", "Zakamouline 带")      # 第 151b 步登记的、按早期样本选参数的族
EXTRA = [("每日 delta", "daily", {}, ("收盘",)), ("每 30 分钟调到 delta", "d30", {}, ("盘中",)),
         ("LMKW 带，调到带边", "lmkw_edge", dict(eta=1000.0), BOTH), ("WW 带 + MMS 速度", "ww_mms", dict(eta=1000.0), BOTH),
         ("出 WW 带调回 delta（= 第 176 步 I2）", "dtol_ww", dict(ww_gamma=1000.0), ("盘中",))]
PRESET = ("WW γ1000", "LMKW η1000")                                # 事先定的（不用选）
BASE178 = "每日 delta｜收盘"


def hedgers():
    out = {}
    for fam, lst in list(FAMS.items()) + [("对照", EXTRA)]:
        for nm, kind, prm, vers in lst:
            for v in vers:
                out[f"{nm}｜{v}"] = dict(family=fam if nm != "每日 delta" else "基准", base=nm, version=v, kind=kind, prm=prm)
    return out


def evaluate(prod, part, only=None):
    """一个产品、一段样本（late = 2021 年以后四组；early = 选参数用的早期样本）的全部规则 → pnl_{prod}_{part}_{name}.npz、table_{prod}_{part}.csv。"""
    from . import final_core as FC
    from . import final_eval as FE
    torch.set_num_threads(int(__import__("os").environ.get("T178", "3")))
    OUT.mkdir(parents=True, exist_ok=True)
    H = hedgers()
    if only:
        H = {k: v for k, v in H.items() if any(o in k for o in only)}
    rows = []
    for name in SETS[prod][part]:
        D = load(prod, name, part)
        B, meta = D["B"], D["meta"]
        own = FE.own_ret(B)
        fp = OUT / f"pnl_{prod}_{part}_{name}.npz"
        old = dict(np.load(fp)) if fp.exists() else {}
        res = {}
        t0 = time.time()
        with torch.no_grad():
            for h, spec in H.items():
                o = pnl(D, spec["kind"], spec["prm"], intra=spec["version"] == "盘中")
                res[h] = {k: v.numpy() for k, v in o.items()}
                old[h] = res[h]["p"].astype(np.float32)
                print(f"{name} {h} {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(fp, **old)
        if part == "late":
            subsets = [(s, FE.LATE if k == "其余月份" else k, np.where(((meta["sample"].astype(str) == s) & (meta.kind == k)).values)[0])
                       for s, k in sorted({(str(a), b) for a, b in zip(meta["sample"], meta.kind)})]
        else:
            subsets = [("早期", name, np.arange(len(meta)))]
        for smp, knd, idx in subsets:
            if not len(idx):
                continue
            ok = np.isfinite(own[idx])
            for h, o in res.items():
                x = o["p"][idx] * 1e4
                beta = np.polyfit(own[idx][ok], x[ok], 1)[0]
                rows.append(dict(set=name, sample=smp, kind=knd, rule=h, **{k: H[h][k] for k in ("family", "base", "version")}, n=len(idx),
                                 mean=x.mean(), sd=x.std(), cvar5=FC.cvar(x), score=x.mean() - FE.C_SD * x.std(),
                                 cost=o["c"][idx].mean() * 1e4, cost_in=o["c_in"][idx].mean() * 1e4, cost_spread=o["c_sp"][idx].mean() * 1e4,
                                 cost_fee=o["c_fee"][idx].mean() * 1e4 if "c_fee" in o else np.nan, cost_imp=o["c_imp"][idx].mean() * 1e4 if "c_imp" in o else np.nan,
                                 trade_days=o["ntr"][idx].mean(), intra_days=o["n_in"][idx].mean(),
                                 intra_share=float(o["v_in"][idx].sum() / max(o["v_all"][idx].sum(), 1e-12)),
                                 over_delta_pct=o["dev"][idx].mean() * 100, slope=float(beta)))
        print(name, "完成", f"{time.time() - t0:.0f}s", flush=True)
        del D, res
    T = pd.DataFrame(rows)
    f = OUT / f"table_{prod}_{part}.csv"
    if only and f.exists():                                                   # 只重跑一部分规则时，替换主表里这些规则的行（11-11 20:25 加）
        T0 = pd.read_csv(f, dtype={"sample": str})
        T = pd.concat([T0[~T0.rule.isin(set(T.rule))], T], ignore_index=True)
    T.to_csv(f, index=False, encoding="utf-8-sig")
    return T


# ─────────────────────────── 选参数、判定 ───────────────────────────
def _pooled(prod, part, sel=None):
    """把一段样本里所有数据集的逐份损益（bp）接起来；sel(meta) → 布尔，挑合约（late 时用来挑 711 只三组）。"""
    out = {}
    for name in SETS[prod][part]:
        z = dict(np.load(OUT / f"pnl_{prod}_{part}_{name}.npz"))
        meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        f = (FI.OUT / f"intra_{name}.npz") if part == "late" else (ARR / f"intra_{name}_early.npz")
        idx = np.load(f)["idx"]
        meta = meta.iloc[idx].reset_index(drop=True)
        k = np.ones(len(meta), bool) if sel is None else sel(meta)
        for h, v in z.items():
            out.setdefault(h, []).append(v[k].astype(np.float64) * 1e4)
    ns = len(SETS[prod][part])
    bad = [h for h, v in out.items() if len(v) != ns]
    if bad:                                                                    # 核对第 4 条：每条规则都要在所有数据集里有，才接起来
        print("这些规则不是每个数据集都有，跳过：", bad, flush=True)
    return {h: np.concatenate(v) for h, v in out.items() if len(v) == ns}


def summarize(prod):
    """1. 早期样本上每族、每个版本（收盘 / 盘中）按均值 − 1.5 × 标准差选一个参数（第 151b 步的族）；雪球的收盘版本应跟 final/rules/select.csv 选得一样。
    2. 选出的 + 事先定的（WW γ1000、LMKW η1000）+ 每 30 分钟调到 delta，在"2021 年以后"四组判定（比"每日 delta｜收盘"）。
    3. 盘中有没有用：同一条规则、同一个参数，盘中版本比收盘版本四组都高、方向斜率不变大。
    4. 711 只三组合起来的得分差（同 table_main 的口径）。"""
    from . import final_eval as FE
    H = hedgers()
    sc = lambda x: x.mean() - FE.C_SD * x.std()
    E = _pooled(prod, "early")
    rows = []
    for h, x in E.items():
        rows.append(dict(rule=h, **{k: H[h][k] for k in ("family", "base", "version")}, n_early=len(x), mean_early=x.mean(), sd_early=x.std(), score_early=sc(x)))
    S_ = pd.DataFrame(rows)
    S_["selected"] = False
    for (fam, ver), g in S_[S_.family.isin(SEL_FAMS)].groupby(["family", "version"]):
        S_.loc[g.score_early.idxmax(), "selected"] = True
    S_.to_csv(OUT / f"select_{prod}.csv", index=False, encoding="utf-8-sig")
    if prod == "sb":
        old = pd.read_csv(FE.OUT / "rules" / "select.csv")
        o = old[old.selected].set_index("family").rule
        mine = S_[S_.selected & (S_.version == "收盘")].set_index("family").base
        cmp_ = pd.DataFrame(dict(第151b步=o, 这次收盘版=mine)).dropna(how="all")
        print("收盘版本的选择 vs 第 151b 步：\n", cmp_.to_string())
    T = pd.read_csv(OUT / f"table_{prod}_late.csv", dtype={"sample": str})
    X = T.set_index(["sample", "kind"])
    grp = FE.GROUPS_LATE
    b = X[X.rule == BASE178].loc[grp]
    judged = list(S_[S_.selected].rule) + [f"{p}｜{v}" for p in PRESET for v in BOTH] + ["每 30 分钟调到 delta｜盘中"]
    fmt = lambda v: " ".join(f"{a:+.1f}" for a in v)
    P711 = _pooled(prod, "late", sel=lambda m: m["sample"].astype(str) == "711")
    pb = sc(P711[BASE178])
    J = []
    for h in dict.fromkeys(judged):
        x = X[X.rule == h].loc[grp]
        ds = (x.score - b.score).values
        c1 = bool((ds > 0).all())
        c2 = bool((x.slope.abs().values <= b.slope.abs().values).all())
        r = dict(rule=h, family=H[h]["family"], selected=h in set(S_[S_.selected].rule), d_score=fmt(ds), d_mean=fmt((x["mean"] - b["mean"]).values),
                 d_sd=fmt((x.sd - b.sd).values), d_cvar5=fmt((x.cvar5 - b.cvar5).values), cost=fmt(x.cost.values), cost_in=fmt(x.cost_in.values),
                 cost_spread=fmt(x.cost_spread.values), trade_days=fmt(x.trade_days.values), intra_days=fmt(x.intra_days.values),
                 slope=fmt(x.slope.values), slope_base=fmt(b.slope.values), crit1_score=c1, crit2_direction=c2, both=c1 and c2,
                 d_score_711=sc(P711[h]) - pb)
        twin = f"{H[h]['base']}｜{'收盘' if H[h]['version'] == '盘中' else '盘中'}"
        if H[h]["version"] == "盘中" and twin in set(T.rule):
            y = X[X.rule == twin].loc[grp]
            dv = (x.score - y.score).values
            r.update(vs_close=fmt(dv), intra_useful=bool((dv > 0).all() and (x.slope.abs().values <= y.slope.abs().values + 1e-12).all()),
                     d_score_711_vs_close=sc(P711[h]) - sc(P711[twin]))
        J.append(r)
    J = pd.DataFrame(J)
    J.to_csv(OUT / f"judge_{prod}.csv", index=False, encoding="utf-8-sig")
    # 同一参数的盘中 vs 收盘（全部网格，描述）
    U = []
    for base in sorted({H[h]["base"] for h in H}):
        a, c = f"{base}｜盘中", f"{base}｜收盘"
        if a in P711 and c in P711:
            xa, xc = X[X.rule == a].loc[grp], X[X.rule == c].loc[grp]
            U.append(dict(base=base, family=H[a]["family"], d_score_vs_close=fmt((xa.score - xc.score).values), d_711_vs_close=sc(P711[a]) - sc(P711[c]),
                          d_711_vs_base_close=sc(P711[c]) - pb, d_711_vs_base_intra=sc(P711[a]) - pb,
                          useful=bool(((xa.score - xc.score).values > 0).all() and (xa.slope.abs().values <= xc.slope.abs().values + 1e-12).all())))
    U = pd.DataFrame(U)
    U.to_csv(OUT / f"intra_vs_close_{prod}.csv", index=False, encoding="utf-8-sig")
    # 上涨 / 下跌拆开（登记的"另报"，核对第 3 条补）：判定的规则，按合约存续期股价涨跌，均值差、最差 5% 差（比每日 delta｜收盘），711 只三组合起来
    from . import final_core as FC
    UD = []
    owns = []
    for name in SETS[prod]["late"]:
        B, meta = FC.load(name)
        idx = np.load(FI.OUT / f"intra_{name}.npz")["idx"]
        o_ = FE.own_ret(FC.sub(B, torch.from_numpy(idx)))
        owns.append(o_[(meta.iloc[idx]["sample"].astype(str) == "711").values])
        del B
    own711 = np.concatenate(owns)
    for h in dict.fromkeys(judged + [BASE178]):
        for half, sel in (("上涨", own711 > 0), ("下跌", own711 <= 0)):
            x, b0 = P711[h][sel], P711[BASE178][sel]
            UD.append(dict(rule=h, half=half, n=int(sel.sum()), d_mean=(x - b0).mean(), d_sd=x.std() - b0.std(), d_cvar5=FC.cvar(x) - FC.cvar(b0)))
    pd.DataFrame(UD).to_csv(OUT / f"updown_{prod}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 40)
    print(S_[S_.selected][["family", "version", "base", "score_early"]].to_string(index=False))
    print(J[["rule", "d_score", "d_score_711", "crit1_score", "crit2_direction", "vs_close" if "vs_close" in J else "rule", "intra_useful" if "intra_useful" in J else "rule"]].to_string(index=False))
    print(U.round(1).to_string(index=False))


def sens(prod):
    """判定的盘中规则的敏感性（登记的第 1 条反思）：盘中每笔另加 10、20bp 滑点；只算手续费（盘中仍收半个价差）。只跑 late。"""
    from . import final_eval as FE
    J = pd.read_csv(OUT / f"judge_{prod}.csv")
    H = hedgers()
    todo = [h for h in J.rule if H[h]["version"] == "盘中"] + [h for h in J.rule if H[h]["version"] == "收盘"] + [BASE178]
    rows = []
    for name in SETS[prod]["late"]:
        D = load(prod, name, "late")
        meta = D["meta"]
        subsets = [(s, FE.LATE if k == "其余月份" else k, np.where(((meta["sample"].astype(str) == s) & (meta.kind == k)).values)[0])
                   for s, k in sorted({(str(a), b) for a, b in zip(meta["sample"], meta.kind)})]
        with torch.no_grad():
            for h in dict.fromkeys(todo):
                spec = H[h]
                variants = [("主口径", {}), ("只算手续费", dict(main=False))]
                if spec["version"] == "盘中":
                    variants += [("滑点 +10bp", dict(extra=10e-4)), ("滑点 +20bp", dict(extra=20e-4))]
                for vn, kw in variants:
                    oo = pnl(D, spec["kind"], spec["prm"], intra=spec["version"] == "盘中", **kw)
                    o = oo["p"].numpy() * 1e4
                    for s, k, idx in subsets:
                        x = o[idx]
                        cst = {c: float(oo[c].numpy()[idx].mean() * 1e4) for c in ("c", "c_fee", "c_imp", "c_sp", "c_in")}
                        rows.append(dict(set=name, sample=s, kind=k, rule=h, variant=vn, n=len(idx), mean=x.mean(), sd=x.std(), score=x.mean() - FE.C_SD * x.std(), **cst))
                print(name, h, "完成", flush=True)
        del D
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"sens_{prod}.csv", index=False, encoding="utf-8-sig")
    print(R.round(1).to_string(index=False))


# ─────────────────────────── 检查 ───────────────────────────
def check(prod, name=None, part="late"):
    """1. 状态：今天的状态查出来的 δ ÷ s0 = 数据里的 delta；检查点上用昨天状态查出来的 = 盘中数组 D。
    2. 盘中全关时每条规则 = final_core.pnl（主口径、只算手续费）。
    3. 盘中开时 ww γ1000、dtol_ww = 第 176 步的 I1、I2（FI.pnl）。
    4. 雪球：zak_close_calc（同一个公式现算）= 第 151b 步存的 zak 数组。"""
    from . import final_core as FC
    from . import final_lmkw as LM
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    name = name or SETS[prod][part][0]
    D = load(prod, name, part)
    B, I, Z = D["B"], D["I"], D["Z"]
    rows = []
    m = B["mask"].numpy() > 0
    live = m & ~((B["roll"].numpy() > 0) & (np.arange(m.shape[1])[None, :] > 0))
    i, t = np.where(live)
    rng = np.random.default_rng(0)
    s = rng.choice(len(i), min(20000, len(i)), replace=False)
    i, t = i[s], t[s]
    x = B["S"].numpy().astype(np.float64)[i, t] / Z["s0"][i, t]
    dd = delta_pts(prod, Z["vol"][i, t], Z["day"][i, t], x, Z["ki"][i, t], Z["cp"][i, t])
    rows.append(dict(check="今天状态查的 δ ÷ s0 vs 数据 delta（存续日，抽 2 万）", value=float(np.abs(np.clip(dd, -2, 2) / Z["s0"][i, t] - B["delta"].numpy()[i, t]).max())))
    hv = I["have"].numpy()
    ii, tt = np.where(hv)
    s = rng.choice(len(ii), min(20000, len(ii)), replace=False)
    ii, tt = ii[s], tt[s]
    kk = rng.integers(0, FI.NK, len(ii))
    Sk = B["S"].numpy().astype(np.float64)[ii, tt] * I["R"].numpy()[ii, tt, kk]
    pv = tt - 1
    xk = Sk / Z["s0"][ii, pv]
    dk = delta_pts(prod, Z["vol"][ii, pv], np.clip(Z["day"][ii, pv], 0, _day_max(prod)), xk, Z["ki"][ii, pv], Z["cp"][ii, pv])
    rows.append(dict(check="检查点：昨天状态查的 δ ÷ s0 vs 盘中数组 D（抽 2 万）", value=float(np.abs(np.clip(dk, -2, 2) / Z["s0"][ii, pv] - I["D"].numpy()[ii, tt, kk]).max())))
    rows.append(dict(check="s0 的范围（最小 / 最大，存续日）", value=f"{np.nanmin(Z['s0'][live]):.4f} / {np.nanmax(Z['s0'][live]):.4f}"))
    if D["zak_close"] is not None:
        for gam in (100, 1000):
            a, b = zak_close_calc(D, gam)
            za, zb = torch.from_numpy(D["zak_close"][f"zc{gam}"]), torch.from_numpy(D["zak_close"][f"zh{gam}"])
            rows.append(dict(check=f"Zakamouline γ{gam}：现算 vs 第 151b 步存的（zc、zh 最大差）", value=f"{float((a - za).abs().max()):.2e} / {float((b - zb).abs().max()):.2e}"))
    specs = [("daily", {}), ("ww", dict(ww_gamma=1000.0)), ("ww", dict(ww_gamma=300.0)), ("every", dict(n=3)), ("dtol", dict(h=0.05)), ("fband", dict(h=0.03)),
             ("atol", dict(h=0.05)), ("zak", dict(g=100)), ("lmkw", dict(eta=1000.0)), ("lmkw_edge", dict(eta=1000.0)), ("ww_mms", dict(eta=1000.0))]
    with torch.no_grad():
        for kind, prm in specs:
            for main in (True, False):
                if kind in LMK:
                    ref = FC.pnl(dict(B, **LM.arrays(B, prm["eta"], main)), kind, main=main)["p"]
                elif kind == "zak":
                    zc, zh = zak_close(D, prm["g"])
                    ref = FC.pnl(dict(B, zc=zc, zh=zh), "zak", main=main)["p"]
                elif kind in ("every",):
                    ref = FC.pnl(B, kind, main=main, n=prm["n"])["p"]
                elif kind in ("dtol", "fband", "atol"):
                    ref = FC.pnl(B, kind, main=main, h=prm["h"])["p"]
                else:
                    ref = FC.pnl(B, kind, main=main, **prm)["p"]
                got = pnl(D, kind, prm, intra=False, main=main)["p"]
                rows.append(dict(check=f"盘中全关 = final_core.pnl：{kind} {prm}（{'主口径' if main else '只算手续费'}，bp）", value=float((got - ref).abs().max()) * 1e4))
        for main in (True, False):
            for mine, ref_kind in (("ww", "ww"), ("dtol_ww", "daily")):
                got = pnl(D, mine, dict(ww_gamma=1000.0), intra=True, main=main)["p"]
                ref = FI.pnl(B, I, ref_kind, main=main)["p"]
                rows.append(dict(check=f"盘中开：{mine} = 第 176 步 {'I1' if ref_kind == 'ww' else 'I2'}（{'主口径' if main else '只算手续费'}，bp）", value=float((got - ref).abs().max()) * 1e4))
        D0 = dict(D, I=dict(I, have=torch.zeros_like(I["have"])))           # 11-11 20:25 按独立核对加：没有盘中检查的日子，LMKW 收盘积分 1 天
        for kind in ("lmkw", "ww_mms", "lmkw_edge"):
            a = pnl(D0, kind, dict(eta=1000.0), intra=True)["p"]
            b = pnl(D, kind, dict(eta=1000.0), intra=False)["p"]
            rows.append(dict(check=f"盘中数组全标成没有检查时：{kind} 盘中版 = 收盘版（bp）", value=float((a - b).abs().max()) * 1e4))
            c = pnl(D, kind, dict(eta=1000.0), intra=True, main=False)["p"]
            rows.append(dict(check=f"{kind} 盘中、只算手续费：非有限值的份数", value=int((~torch.isfinite(c)).sum())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"check_{prod}_{name}_{part}.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


def check_spread(prod, name=None):
    """第 178b 步登记的检查 (a)：半个价差只进成本、不进交易决定。同一份数据加 / 不加价差各跑一遍（主口径、盘中开），
    逐份核对 不加价差的损益 = 加价差的损益 + 它付的价差，成交天数、盘中成交天数逐份相同。"""
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    name = name or SETS[prod]["late"][0]
    D1 = load(prod, name, "late", spread=True)
    D0 = dict(D1, I=dict(D1["I"], SP=torch.zeros_like(D1["I"]["SP"])))
    specs = [("ww", dict(ww_gamma=1000.0)), ("zak", dict(g=100)), ("lmkw", dict(eta=1000.0)), ("dtol", dict(h=0.05)),
             ("fband", dict(h=0.03)), ("atol", dict(h=0.05)), ("d30", {})]
    rows = []
    with torch.no_grad():
        for kind, prm in specs:
            a, b = pnl(D1, kind, prm), pnl(D0, kind, prm)
            rows.append(dict(set=name, kind=kind, prm=str(prm), n=len(a["p"]),
                             max_diff_bp=float(((b["p"].double() - a["p"].double()) - a["c_sp"].double()).abs().max()) * 1e4,
                             mean_spread_bp=float(a["c_sp"].double().mean()) * 1e4, spread0_max_bp=float(b["c_sp"].abs().max()) * 1e4,
                             same_ntr=bool(torch.equal(a["ntr"], b["ntr"])), same_n_in=bool(torch.equal(a["n_in"], b["n_in"])),
                             same_v_all=float((a["v_all"] - b["v_all"]).abs().max())))
            print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"check_spread_{prod}_{name}.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_early":
        build_early(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "coverage":
        coverage(sys.argv[2])
    elif cmd == "check":
        check(sys.argv[2], *(sys.argv[3:5]))
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    elif cmd == "summary":
        summarize(sys.argv[2])
    elif cmd == "sens":
        sens(sys.argv[2])
    elif cmd == "check_spread":
        check_spread(sys.argv[2], *(sys.argv[3:4]))
