"""第 146 步：第 79 步曲面的风险中性化从"整体平移"改成 Stutzer 1996 的最大熵倾斜，其余不变（见 docs/第三阶段_研究日志.md 第 146 步）。

python -m src.p3_step146 smile           # 微笑形状：平移 vs 倾斜（vol 40% 的水平，同第 79 步）
python -m src.p3_step146 build [进程数]   # 倾斜曲面的局部波动表 → data/tables/snowball_lvtilt_c{0,20}.npz（再补 gamma、vega）
python -m src.p3_step146 coupon          # 公允票息：BS、平移、倾斜
python -m src.p3_step146 data            # 真实路径数据集按倾斜表重建 → dl9_sb_lvtilt_{real,fresh,h1617}
S122_MODEL=lv S122_CAP=1 python -m src.p3_step146 hedge   # 同一批合约、同样的期权估值，只换对冲一侧的输入（目标 delta、WW 带宽）；每日 + 对称 WW 带，旧口径判定 + 主口径另报
"""
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config as C
from . import p3_lv as L
from .p3 import OUTD

OUT = OUTD / "step146"
_ORIG_SUFFIX = L._suffix
_ORIG_SMILE = L.smile_iv


def smile_iv_tilt(z, scale, T, kgrid):
    """Stutzer 1996：x_i = exp(scale·z_i)（含历史漂移），π_i ∝ exp(γ·x_i)，γ 使 Σ π_i·x_i = 远期 e^{(r−q)T}；在 kgrid（log K/F）上的隐含波动率。"""
    x = np.exp(scale * z)
    F = math.exp((C.R - C.Q) * T)

    def wts(g):
        a = g * x
        w = np.exp(a - a.max())
        return w / w.sum()

    f = lambda g: float((wts(g) * x).sum()) - F
    lo, hi = -1.0, 1.0
    while f(lo) > 0:
        lo *= 2
    while f(hi) < 0:
        hi *= 2
    g = brentq(f, lo, hi, xtol=1e-12)
    p = wts(g)
    xn = x / F                                           # 按远期归一，E_π[xn] = 1（同 smile_iv 的 F = 1 口径）
    df = math.exp(-C.R * T)
    out = []
    for k in kgrid:
        Kk = math.exp(k)
        call = k >= 0
        pay = np.maximum(xn - Kk, 0.0) if call else np.maximum(Kk - xn, 0.0)
        out.append(L._bs_iv(df * float((p * pay).sum()), 1.0, Kk, T, df, call))
    return np.array(out)


def patch():
    """进程里换成倾斜版：曲面用倾斜的微笑，表名后缀 tilt。"""
    L.smile_iv = smile_iv_tilt
    L._suffix = lambda period=None: "tilt"


def unpatch():
    L.smile_iv = _ORIG_SMILE
    L._suffix = _ORIG_SUFFIX


def smile():
    OUT.mkdir(parents=True, exist_ok=True)
    Z = L._zs("2016–2020")
    pts = [-3.0, -1.5, 0.0, 1.5, 3.0]
    rows = []
    for lab, fn in (("平移（第 79 步）", _ORIG_SMILE), ("倾斜（Stutzer 1996）", smile_iv_tilt)):
        L.smile_iv = fn
        for j, k in enumerate(L.K):
            kk, iv = L.tenor_smile(Z[k], 0.40 * L.SHAPE[j], L.TY[j])
            atm = iv[len(iv) // 2]
            r = dict(method=lab, days=int(k))
            for p_ in pts:
                i = int(np.argmin(np.abs(L.KAPPA - p_)))
                r[f"κ{p_:+.1f}"] = iv[i] / atm
            rows.append(r)
    L.smile_iv = _ORIG_SMILE
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "step146_smile.csv", index=False, encoding="utf-8-sig")
    print(S.round(3).to_string(index=False))


def _init_tilt():
    patch()


def _task(args):
    patch()
    return L._task(args)


def build(procs=8):
    from multiprocessing import Pool
    patch()
    vols = np.array(C.VOL_GRID)
    tasks = [(v, c, "2016–2020") for c in (0.0, C.SB_C_REF) for v in vols]
    res = {}
    t0 = time.time()
    with Pool(procs, initializer=_init_tilt) as pool:
        for v, c, out, sec in pool.imap_unordered(_task, tasks):
            res[(v, c)] = out
            print(f"  vol {v:.2f} 票息 {c:.2f}：{sec:.0f} 秒（累计 {time.time() - t0:.0f} 秒）", flush=True)
    for c in (0.0, C.SB_C_REF):
        arr = {k: np.stack([res[(v, c)][k] for v in vols]) for k in L.KEYS}
        path = C.TABLE_DIR / f"snowball_lvtilt_c{int(round(c * 100))}.npz"
        np.savez_compressed(path, vols=vols, days=L.DAYS, xs=L.XS, coupon=c, **arr)
        print("saved", path, flush=True)
    L.add_greeks()


def coupon():
    from .pricing import SnowballTable
    bs = SnowballTable()
    unpatch()
    sh = L.LVTable()
    patch()
    ti = L.LVTable()
    rows = []
    for v in C.VOL_GRID:
        rows.append(dict(vol=v, BS=bs.fair_coupon(v) if hasattr(bs, "fair_coupon") else np.nan, 平移=sh.fair_coupon(v), 倾斜=ti.fair_coupon(v)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "step146_coupon.csv", index=False, encoding="utf-8-sig")
    print(T.round(4).to_string(index=False))


def _initw_data():
    unpatch()
    sh = L.LVTable()                 # 平移表，只用来定票息
    patch()
    L.initw_lv()                     # LVTable() 按后缀 tilt 读倾斜表
    # 登记："同一批合约、同样的票息"：票息照平移曲面的公允票息定，delta、gamma（→ 带宽）按倾斜表在这个票息上查；这里的期权估值不用
    L.P._G["tables"]["snowball"].fair_coupon = sh.fair_coupon


def data():
    from multiprocessing import Pool
    from . import p3_dl9 as D9
    with Pool(8, initializer=_initw_data) as pool:
        for name, jobs in D9._jobs("sb", "real").items():
            t0 = time.time()
            D9._save([r for rr in pool.imap_unordered(D9._one, jobs, chunksize=4) for r in rr], f"sb_lvtilt_{name}")
            print("  ", name, round(time.time() - t0), "秒", flush=True)


GROUPS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份"), ("711", "2016–2017")]   # 同第 122–142 步


def hedge():
    """同一批合约、同样的期权估值和价格（平移数据集 dl9_sb_lvreal_*），对冲目标 delta 和 WW 带宽换成倾斜的（dl9_sb_lvtilt_*）。
    规则：每日 delta、对称 WW 带（万 4.5、γ1000、调到带边）。口径：只算手续费、不加限制（判定）；主口径（另报）。损益循环用 p3_step143_dh.pnl_full。"""
    import torch
    import statsmodels.api as sm
    from . import p3_dl4 as D4
    from . import p3_dl9 as D9
    from . import p3_dl10 as D10
    from . import p3_step122 as M
    from . import p3_step143_dh as H
    torch.set_num_threads(4)
    key = ["code", "window", "sample", "kind"]
    rows, ud, chk = [], [], []
    for name in ("real", "fresh", "h1617"):
        Ds, ms = D9._load(f"sb_lvreal_{name}")
        Dt, mt = D9._load(f"sb_lvtilt_{name}")
        J = ms[key].reset_index().merge(mt[key].reset_index(), on=key, how="outer", suffixes=("_s", "_t"), indicator=True)
        both = J[J._merge == "both"]
        i_s, i_t = both.index_s.values.astype(int), both.index_t.values.astype(int)
        own = ms[["code", "window"]].merge(D10._own_ret(f"sb_lvreal_{name}"), on=["code", "window"], how="left").own.values[i_s]
        msk = Ds["mask"][i_s] > 0
        chk.append(dict(set=name, n_shift=len(ms), n_tilt=len(mt), matched=len(both), only_shift=int((J._merge == "left_only").sum()), only_tilt=int((J._merge == "right_only").sum()),
                        max_dS=float(np.abs(np.where(msk, Ds["S"][i_s] - Dt["S"][i_t], 0)).max()), mask_same=bool((Ds["mask"][i_s] == Dt["mask"][i_t]).all()),
                        roll_same=bool((Ds["roll"][i_s] == Dt["roll"][i_t]).all()), lim_same=bool((Ds["lim"][i_s] == Dt["lim"][i_t]).all())))
        z = np.zeros(len(D4.FEATS), np.float32)
        Bs = D9._tensors(torch, Ds, i_s, z, z + 1)
        Bt = dict(Bs)
        for k in ("delta", "hs", "hb"):
            Bt[k] = torch.from_numpy(np.ascontiguousarray(Dt[k][i_t]))
        S_ = Bs["S"].numpy()
        dd = np.where(msk, (Dt["delta"][i_t] - Ds["delta"][i_s]) * S_, 0).sum(1) / np.maximum(msk.sum(1), 1)    # 倾斜 delta − 平移 delta，占名义本金
        meta = ms.iloc[i_s].reset_index(drop=True)
        res = {}
        with torch.no_grad():
            for main in (False, True):
                cv = "主口径" if main else "只算手续费"
                for surf, B in (("平移", Bs), ("倾斜", Bt)):
                    for rule in ("daily", "ww"):
                        p, c, _ = H.pnl_full(B, None, rule, main=main)
                        res[(cv, surf, rule)] = (p.numpy() * 1e4, c.numpy() * 1e4)
                ps, _ = D9.sim(torch, Bs, "daily") if main else (None, None)
                if main:
                    chk[-1]["main_daily_vs_dl9sim_bp"] = float(np.abs(ps.sum(1).numpy() * 1e4 - res[(cv, "平移", "daily")][0]).max())
        for smp, knd in GROUPS:
            idx = np.where(((meta["sample"].astype(str) == smp) & (meta.kind == knd)).values)[0]
            if len(idx) == 0:
                continue
            ok = np.isfinite(own[idx])
            for (cv, surf, rule), (P_, Cc) in res.items():
                x = P_[idx]
                r = sm.OLS(x[ok], sm.add_constant(own[idx][ok])).fit()
                rows.append(dict(conv=cv, surface=surf, rule=rule, sample=smp, kind=knd, n=len(idx), mean=x.mean(), sd=x.std(), cvar5=M._cvar(x), cost=Cc[idx].mean(),
                                 slope=float(r.params[1]), tilt_minus_shift_delta_pct=dd[idx].mean() * 100))
                if surf == "倾斜":
                    b = res[(cv, "平移", rule)][0][idx]
                    for half, sel in (("上涨", own[idx] > 0), ("下跌", own[idx] <= 0)):
                        ud.append(dict(conv=cv, rule=rule, sample=smp, kind=knd, half=half, n=int(sel.sum()), d_mean=(x[sel] - b[sel]).mean(),
                                       d_cvar=M._cvar(x[sel]) - M._cvar(b[sel]), d_sd=x[sel].std() - b[sel].std()))
        D9._D.clear()
        print(name, "完成", flush=True)
    T, U, K = pd.DataFrame(rows), pd.DataFrame(ud), pd.DataFrame(chk)
    T.to_csv(OUT / "step146_hedge_summary.csv", index=False, encoding="utf-8-sig")
    U.to_csv(OUT / "step146_hedge_updown.csv", index=False, encoding="utf-8-sig")
    K.to_csv(OUT / "step146_hedge_check.csv", index=False, encoding="utf-8-sig")
    out = []
    for cv in ("只算手续费", "主口径"):
        for rule in ("daily", "ww"):
            g = lambda surf: T[(T.conv == cv) & (T.surface == surf) & (T.rule == rule)].set_index(["sample", "kind"]).loc[GROUPS]
            a, b = g("倾斜"), g("平移")
            dc, dsd, dm = (a.cvar5 - b.cvar5).values, (a.sd - b.sd).values, (a["mean"] - b["mean"]).values
            out.append(dict(conv=cv, rule=rule, d_mean=" ".join(f"{v:+.1f}" for v in dm), d_sd=" ".join(f"{v:+.1f}" for v in dsd), d_cvar5=" ".join(f"{v:+.1f}" for v in dc),
                            d_cost=" ".join(f"{v:+.1f}" for v in (a.cost - b.cost).values), slope_tilt=" ".join(f"{v:+.0f}" for v in a.slope.values),
                            slope_shift=" ".join(f"{v:+.0f}" for v in b.slope.values), delta_pct=" ".join(f"{v:+.2f}" for v in a.tilt_minus_shift_delta_pct.values),
                            passed=bool((dc >= -5).all() and (dsd <= 5).all())))
    O = pd.DataFrame(out)
    O.to_csv(OUT / "step146_hedge_compare.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 400)
    pd.set_option("display.max_colwidth", 80)
    print(K.to_string(index=False))
    print(O.T.to_string())
    print("判定（只算手续费，每日和 WW 带都过）：", bool(O[O.conv == "只算手续费"].passed.all()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        {"smile": smile, "coupon": coupon, "data": data, "hedge": hedge}[cmd]()
