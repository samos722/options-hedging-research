"""第 167 步：雪球上的 Hoggard–Whalley–Wilmott（HWW 1994；Leland 1985 的推广；都据 Chen 2010 第 3.1 节转述），见研究日志第 167 步登记。

卖方的组合 = −雪球。代进 HWW 的方程，雪球（持有人口径）的价值 U 满足
    U_t + ½σ²S²U_SS + κσS²|U_SS| + rSU_S − rU = 0，κ = ½(λb + λs)√(2/(πδ))，
即 σ_eff² = σ² + 2κσ·sign(U_SS)（Chen 式 3.1 之后的 σ_M，卖方是空头所以符号反过来）。对冲持仓 = ∂U/∂S。
σ 用最终设定的局部波动（倾斜曲面）σ_loc(S, t)。敲入前 U、敲入后 W 两个状态一起解：op 的表是四条腿分开解再相加，非线性时不能这样。
观察日、障碍、记录日照 op（engines/finite_difference.py、products.py）：敲出 S ≥ 100%，第 21、42、…、231 天（第 252 天是到期）；
敲入 S ≤ 75%，第 1–251 天每天；第 d 天的值在当天观察之后记录；每个观察日之后重做 2 步全隐式（Rannacher）。
对冲目标 = 现在的局部波动 delta + [本求解器 κ 时的 delta − 本求解器 κ = 0 时的 delta]，所以 κ = 0 时就是每日 delta。

S122_MODEL=lv S122_CAP=1 python -m src.final_hww check              # 登记的检查 1–6 → final/hww/check.csv
S122_MODEL=lv S122_CAP=1 python -m src.final_hww build [进程数] [tag]  # 票息网格 × vol 网格的调整量 → final/hww/adj_{tag}.npz（tag = fee / imp）
S122_MODEL=lv S122_CAP=1 python -m src.final_hww rate               # 变体用的"每日 delta 主口径下实际平均成本率"→ final/hww/rate.json
S122_MODEL=lv S122_CAP=1 python -m src.final_hww targets            # 每份合约逐日的 HWW 目标 → final/hww/hww_targets_{set}.npz
S122_MODEL=lv S122_CAP=1 python -m src.final_hww evaluate           # 统一评价 → final/hww/{summary,judge_*}.csv，逐份损益 final/hww/pnl/
"""
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.stats import norm

from . import config as C
from .p3 import OUTD

OUT = OUTD.parent / "final" / "hww"
SETS = ("real", "fresh", "h1617")
DELTA_T = 1.0 / C.DAYS                     # δ：每天调一次
LAM_SUM = C.FEE_BUY + C.FEE_SELL           # λb + λs = 万 9（带教给的手续费）
KAPPA_FEE = 0.5 * LAM_SUM * math.sqrt(2.0 / (math.pi * DELTA_T))
COUPONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.1)
PER_DAY = 32                               # 每天 32 步（op 的表是 16 步）：检查 1 在 16 步、DS = 0.001 时价值差 0.003 没过，加密一倍后差减半（研究日志第 167 步）
DS = 0.0005
SMAX = 4.0
N_ITER = 3
N_RAN = 2
NDAY = int(C.SB_T * C.DAYS)                # 252
KO_DAYS = set(range(21, NDAY, 21))         # 21 … 231；第 252 天在终值里
NAME = "HWW delta"
NAME_IMP = "HWW delta（冲击折成比例）"


# ───────────────────────── 求解器 ─────────────────────────
def _grid(ds=DS, smax=SMAX):
    n = int(round(smax / ds))
    return np.arange(n + 1) * ds, n


def _bands(S, ds, sig2, dt_w):
    """返回 (I − dt_w·L) 的三对角带（solve_banded 的 ab 格式）和 L 本身的三条对角线（给右边用）。
    内点：L V_j = (α − β)V_{j−1} + (−2α − r)V_j + (α + β)V_{j+1}，α = ½σ²S²/dS²，β = ½rS/dS；
    S = 0：L V = −rV；S = S_max：Γ = 0，L V = rS(V_N − V_{N−1})/dS − rV（一阶迎风）。"""
    r = C.R
    a = 0.5 * sig2 * S * S / (ds * ds)
    b = 0.5 * r * S / ds
    lo, di, up = a - b, -2.0 * a - r, a + b
    lo[0], di[0], up[0] = 0.0, -r, 0.0
    lo[-1], di[-1], up[-1] = -r * S[-1] / ds, r * S[-1] / ds - r, 0.0
    ab = np.zeros((3, len(S)))
    ab[0, 1:] = -dt_w * up[:-1]
    ab[1] = 1.0 - dt_w * di
    ab[2, :-1] = -dt_w * lo[1:]
    return ab, (lo, di, up)


def _apply_L(V, Ld):
    lo, di, up = Ld
    out = di * V
    out[1:] += lo[1:] * V[:-1]
    out[:-1] += up[:-1] * V[1:]
    return out


S_NEG_REPORT = 0.2        # 检查 6：只数 S ≥ 20% 的截断（数据里 x 最低 0.13，99.9% 在 0.3 以上；S < 15% 时 Dupire 外推到 op 的下限 0.5%）


def _sig2_eff(sig, V, kap_signed, S=None):
    """σ_eff² = σ² + 2·kap_signed·σ·sign(Γ)，截在 0（登记检查 6）。返回 (σ_eff², S ≥ 20% 处截掉的格点数)。"""
    if kap_signed == 0.0:
        return sig * sig, 0
    g = np.zeros_like(V)
    g[1:-1] = V[2:] - 2.0 * V[1:-1] + V[:-2]
    s2 = sig * sig + 2.0 * kap_signed * sig * np.sign(g)
    neg = int(((s2 < 0) & (S >= S_NEG_REPORT)).sum()) if S is not None else int((s2 < 0).sum())
    return np.maximum(s2, 0.0), neg


def march(states, kap, sig_fn, obs=None, T=1.0, per_day=PER_DAY, ds=DS, smax=SMAX, record=None, n_iter=N_ITER, stats=None):
    """向后推进。states：{名字: 到期日的值（S 网格上）}；kap：{名字: 带符号的 κ（卖方空头 +κ，多头 −κ，0 = 线性）}；
    sig_fn(S, t)：局部波动；obs(day, S, V)：第 day 天观察（就地改 V，返回 True 表示施加了观察）；record：要记录的天（当天观察之后）。
    返回 {天: {名字: 值}}（record 为 None 时只返回第 0 天）。"""
    S, n = _grid(ds, smax)
    V = {k: np.asarray(v, float).copy() for k, v in states.items()}
    N = int(round(T * C.DAYS * per_day))
    dt = 1.0 / (C.DAYS * per_day)
    rec = set(record) if record is not None else {0}
    out = {}
    if NDAY in rec and abs(T - 1.0) < 1e-12:
        out[NDAY] = {k: v.copy() for k, v in V.items()}
    left = N_RAN
    neg_total = 0
    flips, gtot = 0.0, 0.0
    for i in range(1, N + 1):
        t_mid = max(T - (i - 0.5) * dt, 0.0)
        sig = np.asarray(sig_fn(S, t_mid), float)
        impl = left > 0
        if impl:
            left -= 1
        for k in V:
            v_old = V[k]
            ks = kap[k]
            if impl:
                s2, ng = _sig2_eff(sig, v_old, ks, S)
                ab, _ = _bands(S, ds, s2, dt)
                v = solve_banded((1, 1), ab, v_old)
                for it in range(n_iter - 1 if ks != 0.0 else 0):
                    s2n, ng = _sig2_eff(sig, v, ks, S)
                    ab, _ = _bands(S, ds, s2n, dt)
                    v_new = solve_banded((1, 1), ab, v_old)
                    if it == n_iter - 2:
                        gn, go = np.diff(v_new, 2), np.diff(v, 2)
                        flips += float(np.abs(gn)[np.sign(gn) != np.sign(go)].sum())
                        gtot += float(np.abs(gn).sum())
                    v = v_new
            else:
                s2o, ng = _sig2_eff(sig, v_old, ks, S)
                _, Lo = _bands(S, ds, s2o, 0.5 * dt)
                rhs = v_old + 0.5 * dt * _apply_L(v_old, Lo)
                ab, _ = _bands(S, ds, s2o, 0.5 * dt)
                v = solve_banded((1, 1), ab, rhs)
                for it in range(n_iter - 1 if ks != 0.0 else 0):
                    s2n, ng = _sig2_eff(sig, v, ks, S)
                    ab, _ = _bands(S, ds, s2n, 0.5 * dt)
                    v_new = solve_banded((1, 1), ab, rhs)
                    if it == n_iter - 2:
                        gn, go = np.diff(v_new, 2), np.diff(v, 2)
                        flips += float(np.abs(gn)[np.sign(gn) != np.sign(go)].sum())
                        gtot += float(np.abs(gn).sum())
                    v = v_new
            neg_total += ng
            V[k] = v
        k_from_start = N - i
        if k_from_start % per_day == 0:
            day = k_from_start // per_day
            if obs is not None and 0 < day < NDAY and obs(day, S, V):
                left = N_RAN
            if day in rec:
                out[day] = {k: v.copy() for k, v in V.items()}
    if stats is not None:
        stats["neg_sig2_nodes"] = stats.get("neg_sig2_nodes", 0) + neg_total
        stats["flip_abs_gamma"] = stats.get("flip_abs_gamma", 0.0) + flips      # 最后一轮还在变号的格点的 |Γ| 之和
        stats["abs_gamma"] = stats.get("abs_gamma", 0.0) + gtot
    return out


def snowball(sig_fn, c, kap, ds=DS, smax=SMAX, per_day=PER_DAY, days=range(NDAY), stats=None):
    """雪球（持有人口径，名义本金 1，不含本金）：敲入前 U、敲入后 W。kap = 卖方的 κ（两个状态都是卖方空头，+κ）。"""
    S, n = _grid(ds, smax)
    j_ki, j_ko = int(round(C.SB_KI / ds)), int(round(C.SB_KO / ds))
    idx = np.arange(n + 1)
    T = C.SB_T
    W = np.where(idx >= j_ko, c * T, -(C.SB_STRIKE - S))
    U = np.where(idx > j_ki, c * T, W)
    ko, ki = idx >= j_ko, idx <= j_ki

    def obs(day, S_, V):
        if day in KO_DAYS:
            V["U"][ko] = c * day / C.DAYS
            V["W"][ko] = c * day / C.DAYS
        V["U"][ki] = V["W"][ki]                    # 每天观察敲入（第 1–251 天）
        return True

    return march({"U": U, "W": W}, {"U": kap, "W": kap}, sig_fn, obs, T=T, per_day=per_day, ds=ds, smax=smax, record=days, stats=stats), S


def _tables_from(res, S):
    """同 p3_lv.slice_tables：插到 S_REF 上求导、插回 XS、去掉障碍处的尖刺。"""
    from . import p3_lv as L
    from .pricing import _strip
    XS, S_REF = L.XS, L.S_REF
    days = sorted(res)
    out = {k: np.zeros((len(days), len(XS)), np.float32) for k in ("pre_value", "pre_delta", "post_value", "post_delta")}
    for i, d in enumerate(days):
        for tag, key, lv in (("pre", "U", (C.SB_KI, C.SB_KO)), ("post", "W", (C.SB_KO,))):
            Vr = np.interp(S_REF, S, res[d][key])
            dS = np.interp(XS, S_REF, np.gradient(Vr, S_REF))
            for l_ in lv:
                dS = _strip(XS, dS, l_)
            out[f"{tag}_value"][i] = np.interp(XS, S_REF, Vr)
            out[f"{tag}_delta"][i] = dS
    return out


# ───────────────────────── 局部波动（倾斜曲面，同最终设定） ─────────────────────────
_LV = {}


def _init_tilt():
    from . import p3_step146 as S146
    S146.patch()


def lv_fn(vol):
    """倾斜曲面的局部波动 σ_loc(S, t)（op 的 LocalVolSurface，同 p3_lv.local_vol）。"""
    from . import p3_lv as L
    if vol not in _LV:
        lv, _ = L.local_vol(vol)
        _LV[vol] = lv
    lv = _LV[vol]
    return lambda s, t: lv(np.maximum(s, 1e-6), t)


def _task(args):
    vol, c, kap, ds, per_day = args
    t0 = time.time()
    st = {}
    f = lv_fn(vol)
    r1, S = snowball(f, c, kap, ds=ds, per_day=per_day, stats=st)
    r0, _ = snowball(f, c, 0.0, ds=ds, per_day=per_day)
    a1, a0 = _tables_from(r1, S), _tables_from(r0, S)
    adj = {k: (a1[k] - a0[k]).astype(np.float32) for k in a1}
    return vol, c, adj, a0, st, time.time() - t0


# ───────────────────────── 检查（登记的 1–6） ─────────────────────────
def _bs_call(S, K, T, sig):
    d1 = (np.log(S / K) + (C.R + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    return S * norm.cdf(d1) - K * math.exp(-C.R * T) * norm.cdf(d1 - sig * math.sqrt(T))


def _euro(sig, K, kap_signed, T=1.0, ds=DS, per_day=PER_DAY):
    S, _ = _grid(ds)
    res = march({"V": np.maximum(S - K, 0.0)}, {"V": kap_signed}, lambda s, t: np.full_like(s, sig), None, T=T, per_day=per_day, ds=ds)
    return S, res[0]["V"]


def _euro_port(sig, legs, kap_signed, T=1.0, ds=DS, per_day=PER_DAY):
    S, _ = _grid(ds)
    pay = sum(w * np.maximum(S - K, 0.0) for w, K in legs)
    res = march({"V": pay}, {"V": kap_signed}, lambda s, t: np.full_like(s, sig), None, T=T, per_day=per_day, ds=ds)
    return S, res[0]["V"]


def check(procs=6):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    add = lambda chk, val, ok=None: rows.append(dict(check=chk, value=val, passed=ok)) or print(chk, val, ok, flush=True)
    k = KAPPA_FEE
    add("κ = ½(λb + λs)√(2/(πδ))", round(k, 6))
    # 检查 2：Leland 闭式解（平的波动、单个 call）
    for sig in (0.25, 0.41, 0.60):
        sL = sig * math.sqrt(1.0 + LAM_SUM / sig * math.sqrt(2.0 / (math.pi * DELTA_T)))
        sM = sig * math.sqrt(1.0 - LAM_SUM / sig * math.sqrt(2.0 / (math.pi * DELTA_T)))
        S, v_short = _euro(sig, 1.0, +k)
        _, v_long = _euro(sig, 1.0, -k)
        j = int(round(1.0 / DS))
        e1 = float(v_short[j] - _bs_call(1.0, 1.0, 1.0, sL))
        e2 = float(v_long[j] - _bs_call(1.0, 1.0, 1.0, sM))
        add(f"检查 2：σ = {sig}，卖出 call 的 HWW 价格 − BS(σ_L = {sL:.4f})", e1, abs(e1) < 1e-4)
        add(f"检查 2：σ = {sig}，买入 call 的 HWW 价格 − BS(σ_M = {sM:.4f})", e2, abs(e2) < 1e-4)
        _, v0 = _euro(sig, 1.0, 0.0)
        add(f"检查 2：σ = {sig}，卖方每日对冲的含成本价值 − BS 价值（= HWW 估的成本，占名义本金 bp）", float((v_short[j] - v0[j]) * 1e4))
    # 检查 3：gamma 变号的组合合起来对冲更省（买 K = 0.9、卖 K = 1.1）
    sig = 0.41
    j = int(round(1.0 / DS))
    _, vj = _euro_port(sig, [(1.0, 0.9), (-1.0, 1.1)], -k)           # 持有价差 = 多头组合，−κ
    _, v0 = _euro_port(sig, [(1.0, 0.9), (-1.0, 1.1)], 0.0)
    _, a_long = _euro(sig, 0.9, -k)
    _, a0 = _euro(sig, 0.9, 0.0)
    _, b_short = _euro(sig, 1.1, +k)
    _, b0 = _euro(sig, 1.1, 0.0)
    joint = float(v0[j] - vj[j])
    sep = float((a0[j] - a_long[j]) + (b_short[j] - b0[j]))
    add("检查 3：价差合起来对冲的成本（bp）", joint * 1e4)
    add("检查 3：两条腿分开对冲的成本之和（bp）", sep * 1e4, joint < sep)
    # 检查 1：κ = 0 跟 snowball_lvtilt 表比；检查 4：网格加密；检查 6：σ_M² 截断
    from . import p3_lv as L
    from .pricing import GreekTable
    t0, t1 = GreekTable.load("snowball_lvtilt_c0"), GreekTable.load("snowball_lvtilt_c20")
    days = [0, 21, 100, 230]
    xs_chk = np.round(np.arange(0.78, 1.2001, 0.02), 4)
    jx = [int(np.argmin(np.abs(L.XS - x))) for x in xs_chk]
    tasks = [(v, c, k, DS, PER_DAY) for v in C.VOL_GRID for c in (0.0, 0.2)]
    with Pool(procs, initializer=_init_tilt) as pool:
        res = pool.map(_task, tasks)
    dv, dd, negs, flips, gt = [], [], 0, 0.0, 0.0
    for vol, c, adj, a0, st, sec in res:
        tab = t0 if c == 0.0 else t1
        iv = list(tab.vols).index(vol)
        for di, d in enumerate(days):
            for tag in ("pre", "post"):
                dv.append(np.abs(a0[f"{tag}_value"][d, jx] - tab.data[f"{tag}_value"][iv, d, jx]).max())
                dd.append(np.abs(a0[f"{tag}_delta"][d, jx] - tab.data[f"{tag}_delta"][iv, d, jx]))
        negs += st.get("neg_sig2_nodes", 0)
        flips += st.get("flip_abs_gamma", 0.0)
        gt += st.get("abs_gamma", 0.0)
    dd = np.concatenate(dd)
    add("检查 1：κ = 0 vs snowball_lvtilt 表，价值最大差", float(max(dv)), max(dv) < 1e-3)
    add("检查 1：κ = 0 vs 表，delta 差的中位数 / 90% / 最大", f"{np.median(dd):.5f} / {np.quantile(dd, .9):.5f} / {dd.max():.5f}", bool(np.median(dd) < 0.01))
    add("检查 6：S ≥ 20% 处 σ_M² < 0 被截在 0 的格点·步数（24 个 vol × 票息）", int(negs), True)
    add("检查（非线性）：最后一轮迭代还在变号的格点占 |Γ| 的比例", flips / max(gt, 1e-30))
    # 检查 4：vol 40%、票息 0.2，网格加密一倍（价格、时间各一倍）
    _init_tilt()
    f = lv_fn(0.40)
    base = _task((0.40, 0.2, k, DS, PER_DAY))[2]
    fine = _task((0.40, 0.2, k, DS / 2, PER_DAY * 2))[2]
    for tag in ("pre", "post"):
        a, b = base[f"{tag}_delta"][:, jx], fine[f"{tag}_delta"][:, jx]
        rel = float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-12))
        add(f"检查 4：{tag} 调整量，网格加密后的相对变化（Σ|差| ÷ Σ|调整量|）", rel, rel < 0.10)
        add(f"检查 4：{tag} 调整量的大小（加密后，|Δdelta| 中位数 / 最大）", f"{np.median(np.abs(b)):.5f} / {np.abs(b).max():.5f}")
    # 检查 5：不在网格上的票息
    for cq in (0.35, 0.65):
        direct = _task((0.40, cq, k, DS, PER_DAY))[2]
        lo_c = max(c for c in COUPONS if c <= cq)
        hi_c = min(c for c in COUPONS if c >= cq)
        A = _task((0.40, lo_c, k, DS, PER_DAY))[2]
        B = _task((0.40, hi_c, k, DS, PER_DAY))[2]
        w = (cq - lo_c) / (hi_c - lo_c)
        e = max(float(np.abs(direct[f"{tag}_delta"] - ((1 - w) * A[f"{tag}_delta"] + w * B[f"{tag}_delta"]))[:, 200:500].max()) for tag in ("pre", "post"))
        add(f"检查 5：票息 {cq} 直接解 vs 网格插值，|delta 差| 最大（x 0.6–1.35）", e, e < 0.005)
    pd.DataFrame(rows).to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")


# ───────────────────────── 建表：票息网格 × vol 网格 ─────────────────────────
def kappa_of(tag):
    if tag == "fee":
        return KAPPA_FEE
    r = json.load(open(OUT / "rate.json"))
    return 0.5 * r["lam_sum_eff"] * math.sqrt(2.0 / (math.pi * DELTA_T))


def build(procs=8, tag="fee"):
    """每个 (vol, 票息)：本求解器 κ 时 − κ = 0 时的价值、delta（都按 slice_tables 去尖刺）→ adj_{tag}.npz，形状 (票息, vol, 天, x)。"""
    from . import p3_lv as L
    OUT.mkdir(parents=True, exist_ok=True)
    k = kappa_of(tag)
    vols = list(C.VOL_GRID)
    tasks = [(v, c, k, DS, PER_DAY) for v in vols for c in COUPONS]
    keys = ("pre_value", "pre_delta", "post_value", "post_delta")
    arr = {kk: np.zeros((len(COUPONS), len(vols), NDAY, len(L.XS)), np.float32) for kk in keys}
    base0 = np.zeros((len(COUPONS), len(vols)), np.float64)
    neg, fl, gt = 0, 0.0, 0.0
    t0 = time.time()
    with Pool(procs, initializer=_init_tilt) as pool:
        for vol, c, adj, a0, st, sec in pool.imap_unordered(_task, tasks, chunksize=len(COUPONS)):
            i, j = COUPONS.index(c), vols.index(vol)
            for kk in keys:
                arr[kk][i, j] = adj[kk]
            base0[i, j] = float(np.interp(1.0, L.XS, a0["pre_value"][0]))
            neg += st.get("neg_sig2_nodes", 0)
            fl += st.get("flip_abs_gamma", 0.0)
            gt += st.get("abs_gamma", 0.0)
            print(f"  vol {vol:.2f} 票息 {c:.1f}：{sec:.0f} 秒；起息日 HWW 调整 {float(np.interp(1.0, L.XS, adj['pre_value'][0])) * 1e4:+.2f}bp", flush=True)
    np.savez_compressed(OUT / f"adj_{tag}.npz", coupons=np.array(COUPONS), vols=np.array(vols), days=np.arange(NDAY), xs=L.XS, kappa=k,
                        base_value0=base0, **arr)
    json.dump(dict(tag=tag, kappa=k, neg_sig2_nodes_S_ge_0p2=int(neg), flip_share_abs_gamma=fl / max(gt, 1e-30), minutes=(time.time() - t0) / 60),
              open(OUT / f"build_{tag}.json", "w"), ensure_ascii=False, indent=1)
    print("saved", OUT / f"adj_{tag}.npz", flush=True)


def _wgt(grid, v):
    grid = np.asarray(grid, float)
    v = np.clip(v, grid[0], grid[-1])
    j = np.clip(np.searchsorted(grid, v) - 1, 0, len(grid) - 2)
    return j, (v - grid[j]) / (grid[j + 1] - grid[j])


def adj_lookup(A, grids, cp, vol, day, x, chunk=2_000_000):
    """A：(票息, vol, 天, x)；票息、vol、x 线性插值（越界截断，同 GreekTable.lookup），天取整。"""
    cps, vols, xs = grids
    out = np.empty(len(cp))
    for a in range(0, len(cp), chunk):
        sl = slice(a, a + chunk)
        jc, wc = _wgt(cps, cp[sl])
        jv, wv = _wgt(vols, vol[sl])
        jx, wx = _wgt(xs, x[sl])
        d = day[sl].astype(int)
        acc = np.zeros(len(jc))
        for dc, fc in ((0, 1 - wc), (1, wc)):
            for dv, fv in ((0, 1 - wv), (1, wv)):
                for dx, fx in ((0, 1 - wx), (1, wx)):
                    acc += fc * fv * fx * A[jc + dc, jv + dv, d, jx + dx]
        out[sl] = acc
    return out


# ───────────────────────── 变体用的实际平均成本率 ─────────────────────────
def rate():
    """每日 delta、主口径（手续费 + 冲击 Y = 0.2、涨跌停、2 倍 cap）在真实路径三组上：成本 ÷ 成交额。
    登记后、算之前补的口径：HWW 的 κ 只管存续期内的逐日调仓，所以去掉起息（第 0 天）和结束（roll > 0）那两笔；含这两笔的也报。"""
    import torch
    from . import final_core as FC
    tot = dict(cost=0.0, fee=0.0, notl=0.0, cost_all=0.0, fee_all=0.0, notl_all=0.0)
    for n in SETS:
        B, meta = FC.load(f"sb_final_{n}")
        with torch.no_grad():
            o = FC.pnl(B, "daily", main=True, ret_pos=True)
        q = o["q"].double().numpy()
        S = B["S"].double().numpy()
        m = B["mask"].double().numpy() > 0
        roll = B["roll"].double().numpy() > 0
        qp = np.concatenate([np.zeros((q.shape[0], 1)), q[:, :-1]], 1)
        tr = (q - qp) * m
        notl = np.abs(tr) * S
        fee = np.where(tr > 0, C.FEE_BUY, C.FEE_SELL) * notl
        mid = np.ones_like(m)
        mid[:, 0] = False
        mid &= ~roll
        # 成本逐日：按 final_core 的公式重算冲击（Y、q*、名义本金、成交额同主口径）
        adv, sd = B["adv"].double().numpy(), B["sd"].double().numpy()
        phi = notl * C.IMPACT_CAL["notional"] / adv
        imp = C.IMPACT_CAL["eta"] * sd * np.sqrt(phi + 1e-10) * np.minimum(np.sqrt((phi + 1e-10) / C.IMPACT_CAL["q_star"]), 1.0) * notl
        tot_c = float((fee + imp)[m].sum())
        assert abs(tot_c - float(o["c"].double().sum())) < 1e-6 * max(tot_c, 1), (tot_c, float(o["c"].double().sum()))
        tot["cost"] += float((fee + imp)[m & mid].sum())
        tot["fee"] += float(fee[m & mid].sum())
        tot["notl"] += float(notl[m & mid].sum())
        tot["cost_all"] += tot_c
        tot["fee_all"] += float(fee[m].sum())
        tot["notl_all"] += float(notl[m].sum())
        print(n, "完成", flush=True)
    r = dict(rate_mid=tot["cost"] / tot["notl"], fee_rate_mid=tot["fee"] / tot["notl"], rate_all=tot["cost_all"] / tot["notl_all"],
             fee_rate_all=tot["fee_all"] / tot["notl_all"])
    r["lam_sum_eff"] = 2.0 * r["rate_mid"]
    json.dump(r, open(OUT / "rate.json", "w"), indent=1)
    print(r)


# ───────────────────────── 每份合约的目标 ─────────────────────────
def targets(tags=("fee", "imp")):
    """同 final_macro.targets 的对齐：greeks_{set}（final_b）的顺序 → dl9_sb_final_{set} 的顺序。目标 = clip(dx + 调整量, ±2 倍 cap)。"""
    from . import final_dh as DH
    from . import final_b as FB
    from . import stock_pipeline as P
    from .final_rulefam import sb_delta
    DH._init_real()
    tab = P._G["tables"]["snowball"]
    A = {t: dict(np.load(OUT / f"adj_{t}.npz")) for t in tags if (OUT / f"adj_{t}.npz").exists()}
    chk = []
    for n in SETS:
        g, meta = FB.load(n)
        rm = pd.read_csv(OUTD / f"dl9_sb_final_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        key = lambda mm: mm["sample"] + "|" + mm["kind"] + "|" + mm["code"] + "|" + mm["window"]
        jj = pd.Series(np.arange(len(meta)), index=key(meta)).loc[key(rm)].values
        T = g["S"].shape[1]
        after = (g["roll"] > 0) & (np.arange(T)[None, :] > 0)
        live = (g["mask"] > 0) & ~after
        i, t = np.where(live)
        ki, dd, xx, cp, vo = g["ki"][i, t] > 0, g["d"][i, t], g["x"][i, t].astype(np.float64), g["cp"][i, t].astype(np.float64), g["vol"][i, t].astype(np.float64)
        base = np.clip(g["dx"], -C.DELTA_CAP, C.DELTA_CAP).astype(np.float64)
        rec = np.clip(sb_delta(tab, ki, vo, dd, xx, cp), -C.DELTA_CAP, C.DELTA_CAP)
        chk.append(dict(set=n, check="自查：向量查表 vs 数据里的 delta（dx），最大差", value=float(np.abs(rec - base[i, t]).max())))
        chk.append(dict(set=n, check="合约日数", value=int(len(i))))
        save = dict(check_dx=base[jj].astype(np.float32))
        for tg, Z in A.items():
            adj = np.empty(len(i))
            for flag, pre in ((False, "pre"), (True, "post")):
                s_ = ki == flag
                adj[s_] = adj_lookup(Z[f"{pre}_delta"], (Z["coupons"], Z["vols"], Z["xs"]), cp[s_], vo[s_], dd[s_], xx[s_])
            raw = g["dx"][i, t].astype(np.float64) + adj
            tgt = base.copy()
            tgt[i, t] = np.clip(raw, -C.DELTA_CAP, C.DELTA_CAP)
            eff = tgt[i, t] - base[i, t]
            lab = "手续费" if tg == "fee" else "冲击折成比例"
            chk.append(dict(set=n, check=f"{lab}：调整量（截 cap 前）平均 / |·| 中位数 / |·| 90% / |·| 最大", value=f"{adj.mean():+.5f} / {np.median(np.abs(adj)):.5f} / {np.quantile(np.abs(adj), .9):.5f} / {np.abs(adj).max():.4f}"))
            chk.append(dict(set=n, check=f"{lab}：截 cap 后目标 − 每日 delta，平均 / |·| 平均", value=f"{eff.mean():+.5f} / {np.abs(eff).mean():.5f}"))
            chk.append(dict(set=n, check=f"{lab}：|调整量| > 0.01 的合约日占比", value=float((np.abs(adj) > 0.01).mean())))
            save["fee" if tg == "fee" else "imp"] = tgt[jj].astype(np.float32)
        np.savez_compressed(OUT / f"hww_targets_{n}.npz", **save)
        print(pd.DataFrame([c for c in chk if c["set"] == n]).to_string(index=False), flush=True)
    pd.DataFrame(chk).to_csv(OUT / "check_targets.csv", index=False, encoding="utf-8-sig")


def evaluate():
    import torch
    from . import final_eval as FE
    torch.set_num_threads(4)
    (OUT / "b").mkdir(parents=True, exist_ok=True)
    for n in SETS:                                              # 去停牌的敏感性要用 final/b/susp_*.npy
        lk = OUT / "b" / f"susp_{n}.npy"
        if not lk.exists():
            lk.symlink_to(FE.OUT / "b" / f"susp_{n}.npy")

    def bt(name):
        f = OUT / f"hww_targets_{name.replace('sb_final_', '')}.npz"
        if not f.exists():
            return {}
        with np.load(f) as z:
            out = {"B check：查表 delta": z["check_dx"]}
            if "fee" in z.files:
                out[NAME] = z["fee"]
            if "imp" in z.files:
                out[NAME_IMP] = z["imp"]
            return out

    FE.b_targets = bt
    FE.OUT = OUT                                                  # 每份合约的损益写到 final/hww/pnl/，不碰 final/pnl/
    H = {FE.BASE: ("daily", None, {}), FE.WW: ("ww", None, {})}
    Ts, Us = [], []
    for cv, eta in FE.CONVS:
        T, U = FE.evaluate(FE.REAL, H, eta)
        Ts.append(T.assign(conv=cv, data="真实"))
        Us.append(U.assign(conv=cv, data="真实"))
    T, U = pd.concat(Ts, ignore_index=True), pd.concat(Us, ignore_index=True)
    T.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    U.to_csv(OUT / "updown.csv", index=False, encoding="utf-8-sig")
    rules = [r for r in (NAME, NAME_IMP) if r in set(T.rule)]
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 60)
    for cv in T.conv.unique():
        for gname, groups in (("late", FE.GROUPS_LATE), ("five", FE.GROUPS)):
            J = FE.judge(T[(T.conv == cv) & (T.data == "真实")], groups, rules=rules)
            J.to_csv(OUT / f"judge_{gname}_{'main' if cv == '主口径' else 'Y05'}.csv", index=False, encoding="utf-8-sig")
            print(cv, gname)
            print(J.set_index("rule")[["d_score", "d_mean", "d_sd", "d_cvar5", "cost", "slope", "slope_base", "over_delta_pct", "crit1_score", "crit2_direction"]].T.to_string())
    X = T[T.conv == "主口径"].set_index(["sample", "kind"])
    b = X[X.rule == FE.BASE].loc[FE.GROUPS]
    ck = X[X.rule == "B check：查表 delta"].loc[FE.GROUPS]
    print("自查：对冲目标 = 查表 delta 时跟每日 delta 的分数差（五组最大）", float((ck.score - b.score).abs().max()))


# ───────────────────────── A + B + D 合起来（同 final_table）、多重检验另存 ─────────────────────────
PRE166 = OUTD.parent / "final" / "_backup_166pre"          # 第 166 步重跑之前的结果（详细版报告第 1–7、9–11 章用的就是这一份）


def _mt_base_load(pnl_dir):
    """同 final_mt.load，只是逐份损益从 pnl_dir 读（HAR 仍从 final/macro/pnl/ 读，第 166 步没动它）。"""
    from . import final_mt as MT
    Xs, ms, keys = [], [], None
    zs = {}
    for n in MT.SETS:
        zs[n] = np.load(pnl_dir / f"{n}.npz")
        k = [h for h in zs[n].files if not h.startswith(MT.SKIP)]
        keys = k if keys is None else [h for h in keys if h in k]
    for n in MT.SETS:
        fm = MT.OUT / "macro" / "pnl" / f"{n}.npz"
        if fm.exists():
            zm = np.load(fm)
            zs[n] = {**{h: zs[n][h] for h in zs[n].files}, **{h: zm[h] for h in zm.files if h.startswith("HAR")}}
    keys = [h for h in keys if all(h in zs[n] for n in MT.SETS)] + sorted(set.intersection(*[{h for h in zs[n] if h.startswith("HAR")} for n in MT.SETS]))
    for n in MT.SETS:
        meta = pd.read_csv(OUTD / f"dl9_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        mo = MT.issue_month(meta)
        sel = (meta["sample"].astype(str) == "711").values & (mo >= "2021-01")
        Xs.append(np.stack([zs[n][h][sel].astype(np.float64) * 1e4 for h in keys], 1))
        ms.append(mo[sel])
    return np.concatenate(Xs), np.concatenate(ms), keys


def _load_mt(pre166=False):
    """final_mt.load 的样本和方法 + final/hww/pnl/ 里的两个 HWW（同一批合约、同一个顺序）。pre166：方法全集用第 166 步之前的那一份。"""
    from . import final_mt as MT
    X, mon, keys = _mt_base_load(PRE166 / "pnl") if pre166 else MT.load()
    add, cols = [], []
    for h in (NAME, NAME_IMP):
        parts = []
        for n in MT.SETS:
            f = OUT / "pnl" / f"{n}.npz"
            if not f.exists():
                break
            z = np.load(f)
            if h not in z.files:
                break
            meta = pd.read_csv(OUTD / f"dl9_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
            sel = (meta["sample"].astype(str) == "711").values & (MT.issue_month(meta) >= "2021-01")
            parts.append(z[h][sel].astype(np.float64) * 1e4)
            zb = np.load(OUT / "pnl" / f"{n}.npz")[MT.BASE][sel].astype(np.float64) * 1e4      # 自查：本次的每日 delta = 主结果里的每日 delta
            zm = np.load(MT.OUT / "pnl" / f"{n}.npz")[MT.BASE][sel].astype(np.float64) * 1e4
            assert np.abs(zb - zm).max() < 1e-6, ("每日 delta 跟 final/pnl 不一致", n, float(np.abs(zb - zm).max()))
        if len(parts) == len(MT.SETS):
            add.append(np.concatenate(parts))
            cols.append(h)
    if add:
        X = np.concatenate([X, np.stack(add, 1)], 1)
        keys = keys + cols
    return X, mon, keys


def pooled():
    """A + B + D 合起来（711 只、2021 年以后起息，同报告主表）：HWW、每日 delta、对称 WW 带的均值、标准差、得分、CVaR5、成本 → table_hww.csv。"""
    from . import final_core as FC
    from . import final_mt as MT
    X, mon, keys = _load_mt()
    S = pd.read_csv(OUT / "summary.csv")
    S = S[(S.conv == "主口径") & (S.data == "真实")]
    S["sample"] = S["sample"].astype(str)
    g711 = [("711", "1 月起息"), ("711", "7 月起息"), ("711", "其余月份（2021 起）")]
    S = S[[(a, b) in g711 for a, b in zip(S["sample"], S.kind)]]
    rows = []
    for h in [MT.BASE, "对称 WW 带", NAME, NAME_IMP]:
        if h not in keys:
            continue
        x = X[:, keys.index(h)]
        r = S[S.rule == h]
        w = r.n.values
        rows.append(dict(method=h, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), cvar5=FC.cvar(x),
                         cost=float((r.cost.values * w).sum() / w.sum()), trade_days=float((r.trade_days.values * w).sum() / w.sum()),
                         over_delta_pct=float((r.over_delta_pct.values * w).sum() / w.sum()), slope=float((r.slope.values * w).sum() / w.sum())))
    T = pd.DataFrame(rows)
    b = T[T.method == MT.BASE].iloc[0]
    for c in ("score", "mean", "sd", "cvar5"):
        T[f"d_{c}"] = T[c] - b[c]
    T["sav"] = b.cost - T.cost
    T["gross"] = T.d_mean - T.sav
    T["vol"] = -1.5 * T.d_sd
    T.to_csv(OUT / "table_hww.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))


def mt(pre166=False):
    """第 152 步的 SPA / StepM / MCS，方法全集 = final_mt.load 的 + 两个 HWW；同块长、同种子、同次数，输出 final/hww/mt/（不碰 final/mt/）。
    pre166：方法全集用第 166 步之前的（同详细版报告其余各章），输出 final/hww/mt_pre166/。"""
    from arch.bootstrap import MCS, SPA, StepM
    from . import final_mt as MT
    X, mon, keys0 = _load_mt(pre166)
    X, keys = MT.dedupe(X, keys0)
    L = MT.linearize(X, mon)
    O = OUT / ("mt_pre166" if pre166 else "mt")
    O.mkdir(parents=True, exist_ok=True)
    j = keys.index(MT.BASE)
    print(f"合并样本 {len(X)} 份，{len(L['months'])} 个起息月，配置 {len(keys0)} 个，去重后方法 {len(keys)} 个", flush=True)
    S = pd.DataFrame(dict(method=keys, mean=L["m"], sd=L["sd"], score=L["score"], d_score=L["score"] - L["score"][j]))
    others = [h for h in keys if h != MT.BASE]
    Lp = pd.DataFrame(L["y"], columns=keys)
    yb, ym = Lp[MT.BASE], Lp[others]
    for block in MT.BLOCKS:
        b0, m0, om = MT.studentized(yb, ym, block)
        tstat = np.sqrt(len(yb)) * (yb.values[:, None] - ym.values).mean(0) / om
        S[f"t_l{block}"] = np.insert(tstat, j, np.nan)
        spa = SPA(b0, m0, block_size=block, reps=MT.REPS, bootstrap="stationary", studentize=False, seed=0)
        spa.compute()
        pd.DataFrame([dict(block=block, n_models=len(others), max_t=float(tstat.max()), **{f"p_{k}": float(v) for k, v in spa.pvalues.items()})]).to_csv(O / f"spa_l{block}.csv", index=False)
        st = StepM(b0, m0, size=0.05, block_size=block, reps=MT.REPS, bootstrap="stationary", studentize=False, seed=0)
        st.compute()
        sup = set(st.superior_models or [])
        pd.DataFrame(dict(method=others, t=tstat, superior=[h in sup for h in others])).to_csv(O / f"stepm_l{block}.csv", index=False)
        res = {}
        for meth in ("R", "max"):
            mc = MCS(Lp, size=0.10, reps=MT.REPS, block_size=block, method=meth, bootstrap="stationary", seed=0)
            mc.compute()
            res[meth] = mc.pvalues["Pvalue"]
        M = pd.DataFrame(dict(method=keys)).set_index("method")
        M["p_R"], M["p_max"] = res["R"], res["max"]
        M["in_R"], M["in_max"] = M.p_R > 0.10, M.p_max > 0.10
        M.reset_index().to_csv(O / f"mcs_l{block}.csv", index=False)
        hw = [h for h in (NAME, NAME_IMP) if h in keys]
        print(f"块长 {block}：SPA p = {dict((k, round(float(v), 4)) for k, v in spa.pvalues.items())}；StepM 显著 {len(sup)} 个；"
              + "；".join(f"{h}：t = {float(S.set_index('method').loc[h, f't_l{block}']):.2f}，StepM {'显著' if h in sup else '不显著'}，MCS(T_R) {'在' if M.loc[h, 'in_R'] else '不在'}" for h in hw), flush=True)
    S.to_csv(O / "scores.csv", index=False)


def trade_split():
    """A + B + D（711 只、2021 年以后起息）逐合约日：卖方 long / short gamma（持有人 gamma_x < 0 / ≥ 0）的天数占比，
    HWW 目标 vs 每日 delta 的成交额之比（Σ|Δq|·x，只算目标、不加执行约束）、平均调整量 → trade_split.csv。描述性。"""
    from . import final_b as FB
    tot, absd = {}, []
    for n in ("real", "fresh"):
        g, meta = FB.load(n)
        rm = pd.read_csv(OUTD / f"dl9_sb_final_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        key = lambda mm: mm["sample"] + "|" + mm["kind"] + "|" + mm["code"] + "|" + mm["window"]
        jj = pd.Series(np.arange(len(meta)), index=key(meta)).loc[key(rm)].values
        inv = np.empty(len(jj), int)
        inv[jj] = np.arange(len(jj))
        z = np.load(OUT / f"hww_targets_{n}.npz")
        H, D = z["fee"][inv].astype(float), z["check_dx"][inv].astype(float)
        T = g["S"].shape[1]
        live = (g["mask"] > 0) & ~((g["roll"] > 0) & (np.arange(T)[None, :] > 0))
        sel = (meta["sample"].astype(str) == "711").values
        if n == "fresh":
            sel &= (meta.window.astype(str) >= "2021-01").values
        L = live & sel[:, None]
        prev = np.zeros_like(L)
        prev[:, 1:] = L[:, :-1]
        use = L & prev
        x = g["x"]
        dH, dD = np.abs(np.diff(H, axis=1, prepend=0)) * x, np.abs(np.diff(D, axis=1, prepend=0)) * x
        lg = g["gx"] < 0
        absd.append(np.abs(H - D)[use])
        for k, m in (("卖方 long gamma", use & lg), ("卖方 short gamma", use & ~lg), ("全部", use)):
            a = tot.setdefault(k, [0, 0.0, 0.0, 0.0])
            a[0] += int(m.sum())
            a[1] += float(dH[m].sum())
            a[2] += float(dD[m].sum())
            a[3] += float((H - D)[m].sum())
    n_all = tot["全部"][0]
    R = pd.DataFrame([dict(subset=k, days=v[0], share=v[0] / n_all, turnover_ratio=v[1] / v[2], mean_adj=v[3] / v[0]) for k, v in tot.items()])
    R.to_csv(OUT / "trade_split.csv", index=False, encoding="utf-8-sig")
    x = np.concatenate(absd)
    Q = pd.DataFrame([dict(n=len(x), median=float(np.median(x)), q90=float(np.quantile(x, 0.9)), gt001=float((x > 0.01).mean()), gt005=float((x > 0.05).mean()),
                           gt02=float((x > 0.2).mean()), max=float(x.max()))])
    Q.to_csv(OUT / "adj_abd.csv", index=False)                      # A + B + D 逐合约日，|HWW 目标 − 每日 delta|，都截过 2 倍 cap
    print(R.to_string(index=False))
    print(Q.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 8, sys.argv[3] if len(sys.argv) > 3 else "fee")
    elif cmd == "rate":
        rate()
    elif cmd == "targets":
        targets()
    elif cmd == "evaluate":
        evaluate()
    elif cmd == "pooled":
        pooled()
    elif cmd == "trade_split":
        trade_split()
    elif cmd == "mt":
        mt(len(sys.argv) > 2 and sys.argv[2] == "pre166")
