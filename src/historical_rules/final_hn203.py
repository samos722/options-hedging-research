"""第 203 步（研究日志"第 203 步登记"，11-17 15:52）：雪球上的效用最优带（Hodges–Neuberger 1989 / Davis–Panas–Zariphopoulou 1993 的精确数值解，
照 Clewlow–Hodges 1997 按持仓做动态规划），再照 Zakamouline 2005 第 4 节在精确带上用雪球重新回归带宽公式。

动态规划（卖方、指数效用 −exp(−γW)、比例成本 λ）：
  W(t, x, y, ki) = −(1/γ) log E[exp(−γ (y(x' − x) − r·dt·y·x + 结束 ? (−付款·e^{−r·d·dt} − 平仓成本) : V(t+1, x', y, ki')))]
  V(t, x, y_prev, ki) = max_y [W(t, x, y, ki) − λ_b·x·(y − y_prev)⁺ − λ_s·x·(y_prev − y)⁺]
  带 = {∂W/∂y = λ_b·x} 到 {∂W/∂y = −λ_s·x}。
数值：x 按 ln x 等距（0.75、1 在节点上）；y = 查表 δ + z，z 按 sinh 非均匀网格；期望在障碍临界点处分段，每段在概率尺度上 Gauss–Legendre；
延续价值在 x、z 上线性插值，带外按斜率 +λ_b·x / −λ_s·x 线性外推（带外 V 本来就是线性的）；对数域（logsumexp）。

S122_MODEL=lv S122_CAP=1 python -m src.final_hn203 repro          # 检查 1：call（几何布朗运动）上对 Zakamouline 2005 式 20–22、WW 渐近式
S122_MODEL=lv S122_CAP=1 python -m src.final_hn203 check0         # 检查 2：λ = 0 时持仓 vs 查表 δ；线性期望 vs 查表价值
S122_MODEL=lv S122_CAP=1 python -m src.final_hn203 conv           # 检查 3：网格加倍
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy.special import roots_legendre
from scipy.stats import norm

from . import config as C
from .p3 import OUTD

OUT = OUTD / "final_hn203"
LAM = 0.5 * (C.FEE_BUY + C.FEE_SELL)
NDAY = int(C.SB_T * C.DAYS)                                     # 252
DT = 1.0 / C.DAYS
KO_DAYS = set(range(21, NDAY + 1, 21))
GRID_T = OUTD / "dl16_lvgrid_tilt.npz"
DTYPE = torch.float64


# ─────────────────────────── 网格 ───────────────────────────
def xgrid(x_lo=0.2, x_hi=2.2, n_ki=96):
    """ln x 等距，ln 0.75 和 0 都在节点上：步长 h = ln(1/0.75) / n_ki。"""
    h = math.log(1.0 / C.SB_KI) / n_ki
    k0, k1 = int(math.floor(math.log(x_lo) / h)), int(math.ceil(math.log(x_hi) / h))
    lnx = np.arange(k0, k1 + 1) * h
    return lnx, h


def zgrid(nz=241, zmax=0.5, a=0.003):
    """z = a·sinh(u)，u 等距、对称，z = 0 在节点上。"""
    assert nz % 2 == 1
    U = math.asinh(zmax / a)
    u = np.linspace(-U, U, nz)
    return a * np.sinh(u), dict(a=a, U=U, du=u[1] - u[0])


class Grid:
    def __init__(self, lnx, h, z, zinfo, n_gl):
        self.lnx = torch.tensor(lnx, dtype=DTYPE)
        self.x = torch.exp(self.lnx)
        self.h = h
        self.z = torch.tensor(z, dtype=DTYPE)
        self.zi = zinfo
        self.Nx, self.Nz = len(lnx), len(z)
        xi, wi = roots_legendre(n_gl)
        self.gl_x = torch.tensor(0.5 * (xi + 1.0), dtype=DTYPE)       # [0, 1]
        self.gl_w = torch.tensor(0.5 * wi, dtype=DTYPE)


# ─────────────────────────── 插值 ───────────────────────────
def _zidx(G, zq):
    """非均匀 z 网格上的格子下标和权重（解析求，不用 searchsorted）。超出网格的按端点格子算权重（之后线性外推）。"""
    u = torch.asinh(zq / G.zi["a"])
    p = (u + G.zi["U"]) / G.zi["du"]
    j = torch.clamp(torch.floor(p), 0, G.Nz - 2).long()
    z0, z1 = G.z[j], G.z[j + 1]
    w = (zq - z0) / (z1 - z0)
    return j, w


def interp_V(G, V, dref, lam_b, lam_s, xq, y):
    """V（Nx × Nz，相对 dref 的 z 网格）在 (xq, y) 处的值。xq：(Nx, Nq)；y：(Nx, 1, Nz)。x 方向线性（越界截断），z 方向线性、越界按 ±λx 外推。"""
    p = (torch.log(xq) - G.lnx[0]) / G.h
    m = torch.clamp(torch.floor(p), 0, G.Nx - 2).long()
    wx = torch.clamp(p - m, 0.0, 1.0)
    out = 0.0
    for mm, ww in ((m, 1.0 - wx), (m + 1, wx)):
        zq = y - dref[mm].unsqueeze(-1)                                 # (Nx, Nq, Nz)
        j, wz = _zidx(G, zq)
        Vm = V[mm]                                                      # (Nx, Nq, Nz) 行
        v0 = torch.gather(Vm, 2, j)
        v1 = torch.gather(Vm, 2, j + 1)
        val = v0 + wz * (v1 - v0)
        xm = G.x[mm].unsqueeze(-1)
        lo = zq < G.z[0]
        hi = zq > G.z[-1]
        val = torch.where(lo, Vm[..., :1] + lam_b * xm * (zq - G.z[0]), val)
        val = torch.where(hi, Vm[..., -1:] - lam_s * xm * (zq - G.z[-1]), val)
        out = out + ww.unsqueeze(-1) * val
    return out


def nodes(G, x, sig, dt, r, cuts):
    """每个 x 节点的积分点 x'（Nx × Nq）和对数权重。cuts：x' 的临界水平列表（敲入 0.75、敲出 1），在 Z 的概率尺度上分段，每段 n_gl 个 Gauss–Legendre 点。"""
    m = (r - 0.5 * sig ** 2) * dt
    s = sig * math.sqrt(dt)
    us = []
    for lev in cuts:
        zc = (math.log(lev) - torch.log(x) - m) / s
        us.append(torch.tensor(norm.cdf(zc.numpy()), dtype=DTYPE))
    us = sorted(us, key=lambda a: float(a.mean())) if us else []
    bounds = [torch.zeros_like(x)] + ([torch.sort(torch.stack(us, 1), 1).values[:, k] for k in range(len(us))] if us else []) + [torch.ones_like(x)]
    Z, LW = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        wid = (b - a).clamp(min=0.0)
        u = a.unsqueeze(1) + wid.unsqueeze(1) * G.gl_x.unsqueeze(0)
        u = u.clamp(1e-16, 1 - 1e-16)
        Z.append(torch.tensor(norm.ppf(u.numpy()), dtype=DTYPE))
        w = wid.unsqueeze(1) * G.gl_w.unsqueeze(0)
        LW.append(torch.log(w.clamp(min=1e-300)) + torch.where(w > 0, torch.zeros_like(w), torch.full_like(w, -float("inf"))))
    Z = torch.cat(Z, 1)
    LW = torch.cat(LW, 1)
    xq = x.unsqueeze(1) * torch.exp(m.unsqueeze(1) + s.unsqueeze(1) * Z) if torch.is_tensor(m) else x.unsqueeze(1) * torch.exp(m + s * Z)
    return xq, LW


def band_from_W(G, W, x, lam_b, lam_s):
    """W（Nx × Nz，凹）→ 下沿 z_b（∂W/∂z = λ_b·x）、上沿 z_s（∂W/∂z = −λ_s·x），以及新的 V（同网格）。λ = 0 时 z_b = z_s = 最大点。"""
    z = G.z
    dz = z[1:] - z[:-1]
    D = (W[:, 1:] - W[:, :-1]) / dz                                     # 中点的导数（Nx × Nz−1）
    zm = 0.5 * (z[1:] + z[:-1])

    def cross(level):
        """D 从大到小穿过 level 的位置（线性插值）；全在上面 → 网格右端（标记），全在下面 → 左端。"""
        below = D < level.unsqueeze(1)
        has = below.any(1)
        j = torch.where(has, below.float().argmax(1), torch.full_like(has, G.Nz - 2, dtype=torch.long))
        jp = (j - 1).clamp(min=0)
        d1, d0 = D.gather(1, j[:, None])[:, 0], D.gather(1, jp[:, None])[:, 0]
        z1, z0 = zm[j], zm[jp]
        t = torch.where((d0 - d1).abs() > 0, (d0 - level) / (d0 - d1), torch.zeros_like(d0)).clamp(0, 1)
        zc = torch.where(j == 0, zm[0], z0 + t * (z1 - z0))
        flag = (~has) | (j == 0)
        return zc, flag

    zb, fb = cross(lam_b * x)
    zs, fs = cross(-lam_s * x)
    zs = torch.maximum(zs, zb)

    def W_at(zq):
        j, w = _zidx(G, zq.unsqueeze(1))
        v0, v1 = W.gather(1, j), W.gather(1, j + 1)
        return (v0 + w * (v1 - v0))[:, 0]

    Wb, Ws = W_at(zb), W_at(zs)
    zz = z.unsqueeze(0)
    V = torch.where(zz < zb[:, None], Wb[:, None] - lam_b * x[:, None] * (zb[:, None] - zz),
                    torch.where(zz > zs[:, None], Ws[:, None] - lam_s * x[:, None] * (zz - zs[:, None]), W))
    return zb, zs, V, fb | fs


def lse(a, lw, dim):
    return torch.logsumexp(a + lw, dim)


# ─────────────────────────── 通用的倒推 ───────────────────────────
def solve(G, steps, dt, r, gamma, lam_b, lam_s, sig_fn, dref_fn, cut_fn, end_fn, states=(0,), keep_W=False, linear=False, verbose=False):
    """从最后一步往前推。states：要解的敲入状态（call 只有 0）。sig_fn(n) → σ（Nx）；dref_fn(n, ki) → 查表 δ（Nx）；
    cut_fn(n, ki) → x' 的临界水平；end_fn(n, xq, y, ki) → (ki', 结束与否, 结束时的价值)（xq: Nx×Nq，y: Nx×1×Nz）。
    返回 dict(zb, zs: steps × len(states) × Nx，flag，W0 = 第 0 步的 W（Nx × Nz）)。linear = True：线性期望（γ → 0 的极限，检查 2）。"""
    x = G.x
    V = {}
    zb_all = torch.zeros(steps, len(states), G.Nx, dtype=DTYPE)
    zs_all = torch.zeros_like(zb_all)
    fl_all = torch.zeros(steps, len(states), G.Nx, dtype=torch.bool)
    W0 = {}
    Wc = torch.zeros(steps, len(states), G.Nx, dtype=DTYPE) if keep_W else None        # keep_W：每一步 z = 0 处的 W（检查 2）
    t0 = time.time()
    order = sorted(states, reverse=True)                                # 先算敲入以后（1），敲入以前（0）要用到它
    for n in range(steps - 1, -1, -1):
        sig = sig_fn(n)
        newV = {}
        for ki in order:
            xq, LW = nodes(G, x, sig, dt, r, cut_fn(n, ki))
            y = (dref_fn(n, ki).unsqueeze(1) + G.z.unsqueeze(0)).unsqueeze(1)      # (Nx, 1, Nz)
            ki1, end, endval = end_fn(n, xq, y, ki)
            cont = torch.zeros(xq.shape + (G.Nz,), dtype=DTYPE)
            if n + 1 < steps:
                for k2 in set(states):
                    sel = (ki1 == k2) & ~end
                    if bool(sel.any()):
                        Vi = interp_V(G, V[k2], dref_fn(n + 1, k2), lam_b, lam_s, xq, y)
                        cont = torch.where(sel.unsqueeze(-1), Vi, cont)
            g = y * (xq.unsqueeze(-1) - x[:, None, None]) - r * dt * y * x[:, None, None] + torch.where(end.unsqueeze(-1), endval, cont)
            if linear:
                Wn = (torch.exp(LW).unsqueeze(-1) * g).sum(1)
            else:
                Wn = -lse(-gamma * g, LW.unsqueeze(-1), 1) / gamma
            zb, zs, Vn, flag = band_from_W(G, Wn, x, lam_b, lam_s)
            if linear:
                Vn = Wn
            i = states.index(ki)
            if keep_W:
                Wc[n, i] = Wn[:, G.Nz // 2]
            zb_all[n, i], zs_all[n, i], fl_all[n, i] = zb, zs, flag
            newV[ki] = Vn
            if n == 0:
                W0[ki] = Wn
        V = newV
        if verbose and n % 50 == 0:
            print(f"  第 {n} 步 {time.time() - t0:.0f}s", flush=True)
    return dict(zb=zb_all, zs=zs_all, flag=fl_all, W0=W0, V0=V, Wc=Wc)


# ─────────────────────────── call（几何布朗运动）：检查 1 ───────────────────────────
def bs_delta(x, tau, sig, r=0.0):
    tau = np.maximum(tau, 1e-12)
    d1 = (np.log(x) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    return norm.cdf(d1), norm.pdf(d1) / (x * sig * np.sqrt(tau))


def solve_call(sig, lam, gamma, T=1.0, n_year=2520, r=0.0, nz=241, zmax=0.5, a=0.003, n_gl=24, x_lo=0.4, x_hi=2.5, n_ki=96, verbose=False):
    """卖出 1 年期平值欧式 call（K = 1），常数 σ，期末现金交割、不计平仓成本（同 Zakamouline 2005 第 5 节的设定）。"""
    lnx, h = xgrid(x_lo, x_hi, n_ki)
    z, zi = zgrid(nz, zmax, a)
    G = Grid(lnx, h, z, zi, n_gl)
    steps = int(round(T * n_year))
    dt = T / steps
    xs = G.x.numpy()
    D = [torch.tensor(bs_delta(xs, T - n * dt, sig, r)[0], dtype=DTYPE) for n in range(steps)]
    sig_t = torch.full((G.Nx,), sig, dtype=DTYPE)

    def end_fn(n, xq, y, ki):
        end = torch.full(xq.shape, n + 1 == steps, dtype=torch.bool)
        val = -torch.clamp(xq - 1.0, min=0.0).unsqueeze(-1) * math.exp(-r * (n + 1) * dt) + 0.0 * y
        return torch.zeros_like(end, dtype=torch.long), end, val

    res = solve(G, steps, dt, r, gamma, lam, lam, lambda n: sig_t, lambda n, ki: D[n], lambda n, ki: [], end_fn, states=(0,), verbose=verbose)
    res.update(G=G, D=D, dt=dt, steps=steps)
    return res


def zak_formula(x, tau, sig, lam, gamma):
    """Zakamouline 2005 式 20–22（按名义本金归一的单位，同 final_intraday178.zak_pts；call 的卖方少 gamma → σ_m = σ√(1 + K)）。"""
    d, g = bs_delta(x, tau, sig)
    Hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (g / gamma) ** 0.5
    H0 = lam / (gamma * x * sig ** 2 * tau)
    K = 6.85 * lam ** 0.78 / sig ** 0.25 * (gamma * x ** 2 * g) ** 0.15
    sm = sig * np.sqrt(1 + K)
    dm = bs_delta(x, tau, sm)[0]
    return dict(delta=d, gamma=g, half=Hw + H0, Hw=Hw, H0=H0, center=dm, K=K, sigma_m=sm)


def ww_formula(x, tau, sig, lam, gamma, r=0.0):
    d, g = bs_delta(x, tau, sig, r)
    return (1.5 * math.exp(-r * tau) * lam * x * g ** 2 / gamma) ** (1.0 / 3.0)


def repro():
    """检查 1。σ = 0.25（原文第 5 节），λ = 1% / 0.1%，γS（S = 100）= 10、100、1000（即原文 γ = 0.1、1、10），看第 0 天（T − t = 1）和第 0.5 年（T − t = 0.5）。"""
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("T203", "6")))
    rows = []
    sig = 0.25
    for lam in (0.01, 0.001):
        for gam in (10.0, 100.0, 1000.0):
            for ny in (252, 2520):
                t0 = time.time()
                R = solve_call(sig, lam, gam, n_year=ny)
                G, D, dt = R["G"], R["D"], R["dt"]
                for tt in (0.0, 0.5):
                    n = int(round(tt / dt))
                    for x0 in (0.9, 1.0, 1.1):
                        i = int(np.argmin(np.abs(G.x.numpy() - x0)))
                        xi = float(G.x[i])
                        zb, zs = float(R["zb"][n, 0, i]), float(R["zs"][n, 0, i])
                        dref = float(D[n][i])
                        zf = zak_formula(xi, 1.0 - tt, sig, lam, gam)
                        rows.append(dict(lam=lam, gamma_S=gam, n_year=ny, tau=1.0 - tt, x=xi, delta=dref, dp_lo=dref + zb, dp_hi=dref + zs,
                                         dp_half=0.5 * (zs - zb), dp_center=dref + 0.5 * (zb + zs), zak_half=zf["half"], zak_center=zf["center"],
                                         ww_half=ww_formula(xi, 1.0 - tt, sig, lam, gam), flag=bool(R["flag"][n, 0, i]),
                                         half_ratio_zak=0.5 * (zs - zb) / zf["half"], shift_ratio_zak=(0.5 * (zb + zs)) / (zf["center"] - zf["delta"])))
                print(f"λ {lam} γS {gam:g} 每年 {ny} 步：{time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(OUT / "repro_call.csv", index=False, encoding="utf-8-sig")
    X = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(X[["lam", "gamma_S", "tau", "x", "delta", "dp_half", "zak_half", "ww_half", "half_ratio_zak", "dp_center", "zak_center", "shift_ratio_zak", "flag"]].round(4).to_string())


# ─────────────────────────── 雪球 ───────────────────────────
_TAB = {}


def tables():
    if not _TAB:
        from .pricing import GreekTable
        _TAB["t0"] = GreekTable.load("snowball_lvtilt_c0")
        _TAB["t1"] = GreekTable.load(f"snowball_lvtilt_c{int(round(C.SB_C_REF * 100))}")
        _TAB["g"] = dict(np.load(GRID_T))
    return _TAB


def tab_slice(key, vol, cp, xs, days=range(NDAY)):
    """查表（vol 线性、x 线性，同 GreekTable.lookup；票息线性组合，同 LVTable）→ days × len(xs)。"""
    T = tables()
    out = np.zeros((len(days), len(xs)))
    for t, c in ((T["t0"], 0.0), (T["t1"], 1.0)):
        v = float(np.clip(vol, t.vols[0], t.vols[-1]))
        j = int(np.clip(np.searchsorted(t.vols, v) - 1, 0, len(t.vols) - 2))
        w = (v - t.vols[j]) / (t.vols[j + 1] - t.vols[j])
        a = t.data[key]
        xc = np.clip(xs, t.xs[0], t.xs[-1])
        s = np.stack([(1 - w) * np.interp(xc, t.xs, a[j, d]) + w * np.interp(xc, t.xs, a[j + 1, d]) for d in days])
        if c == 0.0:
            base = s
        else:
            out = base + cp / T["t1"].coupon * (s - base)
    return out


def sig_slice(vol, xs):
    """σ_loc（倾斜曲面）在 vol 上线性插值（同 p3_dl16._sig_at），x 线性、越界截断 → 261 × len(xs)。"""
    g = tables()["g"]
    vols = g["vols"]
    v = float(np.clip(vol, vols[0], vols[-1]))
    j = int(np.clip(np.searchsorted(vols, v) - 1, 0, len(vols) - 2))
    w = (v - vols[j]) / (vols[j + 1] - vols[j])
    sg = (1 - w) * g["sig"][j] + w * g["sig"][j + 1]
    return np.stack([np.interp(np.clip(xs, g["xs"][0], g["xs"][-1]), g["xs"], sg[d]) for d in range(sg.shape[0])])


def solve_sb(vol, cp, gamma, lam_b=LAM, lam_s=LAM, nz=241, zmax=0.5, a=0.003, n_gl=12, x_lo=0.2, x_hi=2.2, n_ki=96, linear=False, keep_W=False, verbose=False):
    lnx, h = xgrid(x_lo, x_hi, n_ki)
    z, zi = zgrid(nz, zmax, a)
    G = Grid(lnx, h, z, zi, n_gl)
    xs = G.x.numpy()
    Dp = torch.tensor(np.clip(tab_slice("pre_delta", vol, cp, xs), -10, 10), dtype=DTYPE)
    Dq = torch.tensor(np.clip(tab_slice("post_delta", vol, cp, xs), -10, 10), dtype=DTYPE)
    SG = torch.tensor(sig_slice(vol, xs), dtype=DTYPE)
    r = C.R

    def dref(n, ki):
        return (Dq if ki else Dp)[n]

    def cuts(n, ki):
        c = [] if ki else [C.SB_KI]
        if n + 1 in KO_DAYS:
            c.append(C.SB_KO)
        return c

    def end_fn(n, xq, y, ki):
        d1 = n + 1
        ki1 = torch.ones_like(xq, dtype=torch.long) if ki else (xq <= C.SB_KI).long()
        ko = (xq >= C.SB_KO) if d1 in KO_DAYS else torch.zeros_like(xq, dtype=torch.bool)
        end = ko | torch.full_like(ko, d1 == NDAY)
        pay = torch.where(ko, torch.full_like(xq, cp * d1 / NDAY), torch.where(ki1 == 0, torch.full_like(xq, cp * C.SB_T), -torch.clamp(C.SB_STRIKE - xq, min=0.0)))
        liq = torch.where(y > 0, lam_s * y, -lam_b * y) * xq.unsqueeze(-1)
        val = -pay.unsqueeze(-1) * math.exp(-r * d1 * DT) - liq
        return ki1, end, val

    res = solve(G, NDAY, DT, r, gamma, lam_b, lam_s, lambda n: SG[n], dref, cuts, end_fn, states=(0, 1), linear=linear, keep_W=keep_W, verbose=verbose)
    res.update(G=G, Dp=Dp, Dq=Dq)
    return res




# ─────────────────────────── 检查 2、3 ───────────────────────────
PTS_PRE = [(n, x) for n in (0, 20, 100, 230, 250) for x in (0.8, 0.95, 1.0, 1.05)]
PTS_POST = [(n, x) for n in (20, 100, 230) for x in (0.5, 0.6, 0.9)]


def fair_cp(vol):
    T = tables()
    a = T["t0"].lookup("pre_value", vol, 0, 1.0)
    b = T["t1"].lookup("pre_value", vol, 0, 1.0)
    return float(-a / (b - a) * T["t1"].coupon)


def _pts(G, R, key, pts, ki, tabv):
    xs = G.x.numpy()
    out = []
    for n, x0 in pts:
        i = int(np.argmin(np.abs(xs - x0)))
        out.append(dict(state="post" if ki else "pre", day=n, x=float(xs[i]), table=float(tabv[n, i]) * 1e4, val=float(R[key][n, ki, i]), i=i))
    return out


def check0(vol=0.4, tag=""):
    """检查 2：(a) 线性期望 vs 查表价值（bp；两种网格）；(b) λ = 0、γ = 1000 时的最优持仓 vs 查表 δ。"""
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("T203", "6")))
    cp = fair_cp(vol)
    rows = []
    for gname, kw in (("默认网格（x 下沿 0.08）", dict(x_lo=0.08)), ("加密（x 步长减半、积分点加倍、z 点数加倍）", dict(x_lo=0.08, n_ki=192, n_gl=24, nz=481))):
        t0 = time.time()
        R = solve_sb(vol, cp, 1000.0, lam_b=0.0, lam_s=0.0, linear=True, keep_W=True, **kw)
        G = R["G"]
        xs = G.x.numpy()
        for ki, pts, key in ((0, PTS_PRE, "pre_value"), (1, PTS_POST, "post_value")):
            tabv = tab_slice(key, vol, cp, xs)
            for p in _pts(G, R, "Wc", pts, ki, tabv):
                disc = math.exp(-C.R * p["day"] * DT)
                p["dp"] = -p.pop("val") / disc * 1e4
                p["diff_bp"] = p["dp"] - p["table"]
                rows.append(dict(check="线性期望 vs 查表价值", grid=gname, vol=vol, cp=cp, **p))
        print(gname, f"{time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    R = solve_sb(vol, cp, 1000.0, lam_b=0.0, lam_s=0.0, x_lo=0.08)
    G = R["G"]
    xs = G.x.numpy()
    for ki in (0, 1):
        live = (xs > (C.SB_KI if ki == 0 else 0.4)) & (xs < 1.3)
        d = 0.5 * (R["zb"][:, ki] + R["zs"][:, ki]).numpy()[:, live]
        rows.append(dict(check="λ = 0 最优持仓 − 查表 δ", grid="默认网格（x 下沿 0.08）", vol=vol, cp=cp, state="post" if ki else "pre",
                         med_abs=float(np.median(np.abs(d))), p90_abs=float(np.percentile(np.abs(d), 90)), max_abs=float(np.abs(d).max()),
                         med_abs_excl_last5=float(np.median(np.abs(d[:-5])))))
    print("λ = 0", f"{time.time() - t0:.0f}s", flush=True)
    X = pd.DataFrame(rows)
    X.to_csv(OUT / f"check0{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(X.drop(columns=["i"], errors="ignore").round(4).to_string())


# ─────────────────────────── 建表：每个（vol、票息、γ）解一次 ───────────────────────────
VOLS_B = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.85)
CPS_B = (0.05, 0.25, 0.45, 0.65, 0.85)
GAMMAS = (3, 10, 30, 100)                                        # 11-17 16:53 改（登记是 30–10000）：γ ≥ 300 时动态规划算不准（检查 5），见日志第 203 步（二）
XKEEP = (0.25, 2.0)                                              # 存下来的 x 范围（真实合约日 x 的 0.1%–99.9% 是 0.31–1.57）
KW_B = dict(x_lo=0.08, zmax=1.5, a=0.01, nz=301)                 # 网格（检查 3 定；看过 λ = 0 的结果后把 z 放宽到 ±1.5，见日志第 203 步（一））
KW_FINE = dict(KW_B, n_ki=192)                                   # 加密：x 步长减半（第 203 步（四）事先定：选出的 γ 用它重建，看判定变不变）；表名带 tag "f"
BAND = OUT / "bands"


def bfile(vol, cp, gamma, tag=""):
    return BAND / f"band{tag}_v{vol:.2f}_c{cp:.2f}_g{gamma:g}.npz"


def _build_one(args):
    vol, cp, gamma, lam_b, lam_s, tag = args
    torch.set_num_threads(1)
    f = bfile(vol, cp, gamma, tag)
    if f.exists():
        return str(f), 0.0
    t0 = time.time()
    R = solve_sb(vol, cp, float(gamma), lam_b=lam_b, lam_s=lam_s, **(KW_FINE if tag == "f" else KW_B))
    G = R["G"]
    xs = G.x.numpy()
    k = (xs >= XKEEP[0] - 1e-9) & (xs <= XKEEP[1] + 1e-9)
    W0 = R["W0"][0].numpy()
    i1 = int(np.argmin(np.abs(xs - 1.0)))
    np.savez_compressed(f, lnx=np.log(xs[k]), zb=R["zb"].numpy()[:, :, k].astype(np.float32), zs=R["zs"].numpy()[:, :, k].astype(np.float32),
                        flag=R["flag"].numpy()[:, :, k], vol=vol, cp=cp, gamma=gamma, lam_b=lam_b, lam_s=lam_s,
                        ce0=float(W0[i1].max()), sec=time.time() - t0)
    return str(f), time.time() - t0


def build(procs=12, gammas=GAMMAS, tag="", lam_b=LAM, lam_s=LAM):
    BAND.mkdir(parents=True, exist_ok=True)
    jobs = [(v, c, g, lam_b, lam_s, tag) for g in gammas for v in VOLS_B for c in CPS_B]
    jobs = [j for j in jobs if not bfile(j[0], j[1], j[2], tag).exists()]
    print(f"{len(jobs)} 个（vol、票息、γ）要解，{procs} 个进程", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, sec) in enumerate(pool.imap_unordered(_build_one, jobs), 1):
            print(f"[{k}/{len(jobs)}] {f.split('/')[-1]} {sec:.0f}s（累计 {time.time() - t0:.0f}s）", flush=True)


# ─────────────────────────── 查带：vol、票息、ln x 线性，天取整 ───────────────────────────
_BT = {}


def band_table(gamma, tag=""):
    key = (gamma, tag)
    if key not in _BT:
        ZB = ZS = None
        for a, v in enumerate(VOLS_B):
            for b, c in enumerate(CPS_B):
                z = np.load(bfile(v, c, gamma, tag))
                if ZB is None:
                    lnx = z["lnx"]
                    ZB = np.zeros((len(VOLS_B), len(CPS_B)) + z["zb"].shape, np.float32)
                    ZS = np.zeros_like(ZB)
                ZB[a, b], ZS[a, b] = z["zb"], z["zs"]
        _BT[key] = dict(lnx=lnx, zb=ZB, zs=ZS, vols=np.array(VOLS_B), cps=np.array(CPS_B))
    return _BT[key]


def _w(axis, v):
    v = np.clip(v, axis[0], axis[-1])
    j = np.clip(np.searchsorted(axis, v) - 1, 0, len(axis) - 2)
    return j, (v - axis[j]) / (axis[j + 1] - axis[j])


def band_pts(Tb, vol, day, x, ki, cp):
    """逐点（一维）的（下沿 − 查表 δ、上沿 − 查表 δ）。"""
    ja, wa = _w(Tb["vols"], vol)
    jb, wb = _w(Tb["cps"], cp)
    lnx = Tb["lnx"]
    xl = np.clip(np.log(np.maximum(x, 1e-12)), lnx[0], lnx[-1])
    h = lnx[1] - lnx[0]
    jc = np.clip(np.floor((xl - lnx[0]) / h).astype(np.int64), 0, len(lnx) - 2)
    wc = np.clip((xl - lnx[jc]) / h, 0.0, 1.0)
    d = np.clip(day, 0, NDAY - 1).astype(np.int64)
    k = ki.astype(np.int64)
    out = []
    for A in (Tb["zb"], Tb["zs"]):
        s = 0.0
        for da, fa in ((0, 1 - wa), (1, wa)):
            for db, fb in ((0, 1 - wb), (1, wb)):
                for dc, fc in ((0, 1 - wc), (1, wc)):
                    s = s + fa * fb * fc * A[ja + da, jb + db, d, k, jc + dc]
        out.append(s)
    return out[0], out[1]



# ─────────────────────────── 回测：执行同 Zakamouline 带（kind zak），中心、半宽从外面传进去 ───────────────────────────
RULES = {"A": "效用最优带", "B": "Zakamouline 带（雪球系数）", "F": "效用最优带（加密网格）", "C": "Zakamouline 带（雪球系数，中心 δ）"}
# F = 规则 A 换成加密网格的表（只是检查）；C = 规则 B 只用拟合的半宽、中心 = 查表 δ（事先定的退路那一支，11-18 看过 B 的早期结果后加，只描述、不判定、不加试验次数）
_ORIG = {}


def _parse(key):
    return key[0], float(key[1:])


def hn_pts(key, vol, day, x, ki, cp, d_tab):
    """规则 A / B 在逐点状态上的（中心 − 截过的 δ，半宽），同 final_intraday178.zak_pts 的输出约定。"""
    fam, g = _parse(key)
    if fam in ("A", "F"):
        lo, hi = band_pts(band_table(g, "f" if fam == "F" else ""), vol, day, x, ki, cp)
        c, half = d_tab + 0.5 * (lo + hi), 0.5 * (hi - lo)
    elif fam in ("B", "C"):
        c, half = refit_pts(g, vol, day, x, ki, cp, d_tab, center=(fam == "B"))
    else:
        raise ValueError(key)
    zc = np.clip(c, -C.DELTA_CAP, C.DELTA_CAP) - np.clip(d_tab, -C.DELTA_CAP, C.DELTA_CAP)
    return zc, np.maximum(half, 0.0)


def hn_close(D, key):
    """同 final_intraday178.zak_close_calc：收盘时今天的状态。key 以 Z 开头 = 原来的 Zakamouline 数组（检查 4）。"""
    from . import final_intraday178 as FIL
    if str(key).startswith("Z"):
        return _ORIG["zak_close"](D, int(str(key)[1:]))
    B, Z = D["B"], D["Z"]
    m = (B["mask"].numpy() > 0)
    after = (B["roll"].numpy() > 0) & (np.arange(m.shape[1])[None, :] > 0)
    live = m & ~after
    i, t = np.where(live)
    S = B["S"].numpy().astype(np.float64)[i, t]
    x = S / Z["s0"][i, t]
    d = FIL.delta_pts("sb", Z["vol"][i, t], Z["day"][i, t], x, Z["ki"][i, t], Z["cp"][i, t])
    zc_, zh_ = hn_pts(key, Z["vol"][i, t], Z["day"][i, t], x, Z["ki"][i, t], Z["cp"][i, t], d)
    zc = np.zeros(m.shape, np.float32)
    zh = np.zeros(m.shape, np.float32)
    zc[i, t], zh[i, t] = zc_, zh_
    return torch.from_numpy(zc), torch.from_numpy(zh)


def hn_intra(D, t, key):
    """同 final_intraday178.zak_intra：状态 = 昨天收盘的，价格 = 盘中价。"""
    from . import final_intraday176 as FI
    from . import final_intraday178 as FIL
    if str(key).startswith("Z"):
        return _ORIG["zak_intra"](D, t, int(str(key)[1:]))
    B, Z, I = D["B"], D["Z"], D["I"]
    N = B["S"].shape[0]
    Sk = (B["S"][:, t:t + 1] * I["R"][:, t]).numpy().astype(np.float64)
    pv = t - 1
    s0 = Z["s0"][:, pv][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Sk / s0
    rep = lambda a: np.repeat(a[:, pv][:, None], FI.NK, 1).ravel()
    vol, day, ki, cp = rep(Z["vol"]), rep(Z["day"]), rep(Z["ki"]), rep(Z["cp"])
    day = np.clip(day, 0, FIL._day_max("sb"))
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, 0.3)
    x = np.where(np.isfinite(x) & (x > 0), x, 1.0).ravel()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d = FIL.delta_pts("sb", vol, day, x, ki, cp)
        zc, zh = hn_pts(key, vol, day, x, ki, cp, d)
    ok = I["have"][:, t].numpy()[:, None] & np.isfinite(zc.reshape(N, -1)) & np.isfinite(zh.reshape(N, -1))
    zc = np.where(ok, zc.reshape(N, -1), 0.0)
    zh = np.where(ok, zh.reshape(N, -1), 0.0)
    return torch.from_numpy(zc.astype(np.float32)), torch.from_numpy(zh.astype(np.float32))


def hedgers_hn(fams=("A",), gammas=GAMMAS, check=False):
    out = {"每日 delta｜收盘": dict(family="基准", base="每日 delta", version="收盘", kind="daily", prm={})}
    for fam in fams:
        for g in gammas:
            for v in ("收盘", "盘中"):
                out[f"{RULES[fam]} γ{g:g}｜{v}"] = dict(family=RULES[fam], base=f"{RULES[fam]} γ{g:g}", version=v, kind="zak", prm=dict(g=f"{fam}{g:g}"))
    if check:
        for v in ("收盘", "盘中"):
            out[f"Zakamouline γ30｜{v}"] = dict(family="Zakamouline 带", base="Zakamouline γ30", version=v, kind="zak", prm=dict(g="Z30"))
    return out


EVAL = OUT / "eval"


class _Patched:
    """在 final_intraday178 里临时换掉 zak 的两个数组函数、规则表和输出目录（不改那个文件）。"""
    def __init__(self, H):
        self.H = H

    def __enter__(self):
        from . import final_intraday178 as FIL
        assert not FIL.SPREAD, "要 S178_SPREAD=0（第 178b 步的口径）"
        _ORIG.update(zak_close=FIL.zak_close, zak_intra=FIL.zak_intra, hedgers=FIL.hedgers, OUT=FIL.OUT)
        FIL.zak_close, FIL.zak_intra, FIL.hedgers, FIL.OUT = hn_close, hn_intra, (lambda: self.H), EVAL
        EVAL.mkdir(parents=True, exist_ok=True)
        return FIL

    def __exit__(self, *a):
        from . import final_intraday178 as FIL
        FIL.zak_close, FIL.zak_intra, FIL.hedgers, FIL.OUT = (_ORIG[k] for k in ("zak_close", "zak_intra", "hedgers", "OUT"))


def evaluate(part, fams=("A",), check=False, gammas=GAMMAS):
    """gammas：只跑这几个 γ（建表时按 γ 分批回测）；结果按 final_intraday178.evaluate 的 only 方式并进同一张表、同一个 pnl 文件。不要同时跑两个。"""
    H = hedgers_hn(fams, gammas=gammas, check=check)
    only = [f"{RULES[f]} γ{g:g}｜" for f in fams for g in gammas] + ["每日 delta"] + (["Zakamouline γ30"] if check else [])
    with _Patched(H) as FIL:
        return FIL.evaluate("sb", part, only=only)


# ─────────────────────────── 规则 B：在精确带上照 Zakamouline 2005 第 4 节做 log-log 回归 ───────────────────────────
def refit_data(gammas=GAMMAS, step_d=3, step_x=3):
    """精确带（规则 A 的表）在网格状态上的半宽、中心偏移，加上查表的 gamma、vanna（δ 对 vol 的差分）。只留到得了的状态：
    敲入前 0.75 < x < 1.3（敲出观察日 x ≥ 1 的去掉），敲入后 0.4 < x < 1.3；第 0–250 天；带碰到 z 网格边的去掉。"""
    rows = []
    days = np.arange(0, NDAY - 1, step_d)
    for g in gammas:
        for v in VOLS_B:
            for c in CPS_B:
                z = np.load(bfile(v, c, g))
                xs = np.exp(z["lnx"])[::step_x]
                for ki, key in ((0, "pre"), (1, "post")):
                    zb, zs, fl = z["zb"][days, ki, ::step_x], z["zs"][days, ki, ::step_x], z["flag"][days, ki, ::step_x]
                    gam = tab_slice(f"{key}_gamma", v, c, xs, days)
                    dv = 0.01
                    van = (tab_slice(f"{key}_delta", v + dv, c, xs, days) - tab_slice(f"{key}_delta", v - dv, c, xs, days)) / (2 * dv)
                    D_, X_ = np.meshgrid(days, xs, indexing="ij")
                    ok = ~fl & (X_ < 1.3) & ((X_ > C.SB_KI) if ki == 0 else (X_ > 0.4))
                    if ki == 0:
                        ok &= ~(np.isin(D_, list(KO_DAYS)) & (X_ >= C.SB_KO))
                    rows.append(pd.DataFrame(dict(gamma=float(g), vol=v, cp=c, ki=ki, day=D_[ok], x=X_[ok], half=(0.5 * (zs - zb))[ok], shift=(0.5 * (zs + zb))[ok],
                                                  gam=gam[ok], vanna=van[ok])))
    X = pd.concat(rows, ignore_index=True)
    X["tau"] = np.maximum((NDAY - X.day) / C.DAYS, 1.0 / C.DAYS)
    X["H0"] = LAM / (X.gamma * X.x * X.vol ** 2 * X.tau)
    return X


def refit(gammas=GAMMAS):
    """式 21 的形式 Hw = α·σ^β1·(|Γ|/γ)^β2（λ 只有一个，λ 的指数并进 α）；H0 照式 20 不拟合。
    中心：照式 22，K = α'·σ^β1'·(γ·x²·|Γ|)^β2'；K 由精确带的中心偏移按一阶反解：偏移 ≈ s·vanna·σ·K/2（s = +1：卖方少 gamma，σ_m = σ√(1 + K)；s = −1：σ√(1 − K)）。"""
    X = refit_data(gammas)
    Hw = X.half - X.H0
    okw = (Hw > 1e-6) & (X.gam.abs() > 1e-8)
    A = np.column_stack([np.ones(okw.sum()), np.log(X.vol[okw]), np.log(X.gam.abs()[okw] / X.gamma[okw])])
    cw, *_ = np.linalg.lstsq(A, np.log(Hw[okw]), rcond=None)
    rw = np.log(Hw[okw]) - A @ cw
    s = np.where(X.gam > 0, 1.0, -1.0)
    Kobs = 2.0 * X["shift"] / (s * X.vanna * X.vol)
    okk = (Kobs > 1e-6) & (X.vanna.abs() > 1e-3) & (X.gam.abs() > 1e-8)
    Ak = np.column_stack([np.ones(okk.sum()), np.log(X.vol[okk]), np.log(X.gamma[okk] * X.x[okk] ** 2 * X.gam.abs()[okk])])
    ck, *_ = np.linalg.lstsq(Ak, np.log(Kobs[okk]), rcond=None)
    rk = np.log(Kobs[okk]) - Ak @ ck
    out = dict(n=len(X), n_w=int(okw.sum()), alpha_w=float(np.exp(cw[0])), b_sigma_w=float(cw[1]), b_gamma_w=float(cw[2]), r2_w=float(1 - rw.var() / np.log(Hw[okw]).var()),
               sd_logres_w=float(rw.std()), n_k=int(okk.sum()), share_k_pos=float(okk.sum() / max(((X.vanna.abs() > 1e-3) & (X.gam.abs() > 1e-8)).sum(), 1)),
               alpha_k=float(np.exp(ck[0])), b_sigma_k=float(ck[1]), b_gamma_k=float(ck[2]), r2_k=float(1 - rk.var() / np.log(Kobs[okk]).var()), sd_logres_k=float(rk.std()),
               zak_call=dict(alpha_w=1.08 * LAM ** 0.31, b_sigma_w=-0.25, b_gamma_w=0.5, alpha_k=6.85 * LAM ** 0.78, b_sigma_k=-0.25, b_gamma_k=0.15))
    out["use_center"] = bool(out["share_k_pos"] >= 0.6)                # 第 203 步（三）事先定的退路：K > 0 的点不到 60% 时中心用查表 δ
    json.dump(out, open(OUT / "refit.json", "w"), ensure_ascii=False, indent=1)
    Y = X.assign(Hw=Hw, Kobs=Kobs, ok_w=okw, ok_k=okk)
    np.savez_compressed(OUT / "refit_data.npz", **{k: Y[k].values for k in Y.columns})
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


_RF = {}


def refit_pts(g, vol, day, x, ki, cp, d_tab, center=True):
    """规则 B（雪球系数）：半宽 = α·σ^β1·(|Γ|/γ)^β2 + H0；中心 = 查表 δ(σ_m)，同 final_intraday178.zak_pts 的做法，只换系数。"""
    from . import final_intraday178 as FIL
    if not _RF:
        _RF.update(json.load(open(OUT / "refit.json")))
    c = _RF
    v = np.maximum(vol, 0.05)
    _, gm = FIL.greeks_pts("sb", v, day, x, ki, cp)
    Gm = np.abs(gm)
    tau = np.maximum((NDAY - day) / C.DAYS, 1.0 / C.DAYS)
    half = c["alpha_w"] * v ** c["b_sigma_w"] * (Gm / g) ** c["b_gamma_w"] + LAM / (g * x * v ** 2 * tau)
    if center and c.get("use_center", True):
        K = c["alpha_k"] * v ** c["b_sigma_k"] * (g * x ** 2 * Gm) ** c["b_gamma_k"]
        vm = np.where(gm < 0, v * np.sqrt(np.maximum(1 - K, 0.25)), v * np.sqrt(1 + K))
        center = FIL.delta_pts("sb", vm, day, x, ki, cp)
    else:
        center = d_tab
    return center, half



# ─────────────────────────── 选 γ、判定（同 final_intraday178.summarize，只对这里的规则） ───────────────────────────
BASE = "每日 delta｜收盘"


def check4():
    """检查 4：注入方式。Zakamouline γ30（原数组，经过这里的替换函数）和每日 delta 跟第 178b 步存的逐份比。"""
    ref = OUTD / "final_intraday178b"
    rows = []
    for part, names in (("late", ("sb_final_real", "sb_final_fresh")), ("early", ("sb_final_h1617", "sb_final_fresh"))):
        for nm in names:
            f = EVAL / f"pnl_sb_{part}_{nm}.npz"
            if not f.exists():
                continue
            a, b = np.load(f), np.load(ref / f"pnl_sb_{part}_{nm}.npz")
            for h in ("Zakamouline γ30｜收盘", "Zakamouline γ30｜盘中", BASE):
                if h in a.files:
                    rows.append(dict(part=part, set=nm, rule=h, n=len(a[h]), max_abs_diff_bp=float(np.abs(a[h].astype(np.float64) - b[h].astype(np.float64)).max()) * 1e4))
    X = pd.DataFrame(rows)
    X.to_csv(OUT / "check4.csv", index=False, encoding="utf-8-sig")
    print(X.to_string(index=False))


def summarize(fams=("A",)):
    sfx = "" if set(fams) <= {"A", "B"} else "_" + "".join(fams)      # F（加密网格的检查）另存，不覆盖主结果
    from . import final_core as FC
    from . import final_eval as FE
    from . import final_intraday176 as FI
    H = hedgers_hn(fams)
    sc = lambda x: x.mean() - FE.C_SD * x.std()
    with _Patched(H) as FIL:
        E = FIL._pooled("sb", "early")
        P711 = FIL._pooled("sb", "late", sel=lambda m: m["sample"].astype(str) == "711")
        late_sets = FIL.SETS["sb"]["late"]
    rows = []
    for h, spec in H.items():
        if h == BASE or h not in E:
            continue
        x = E[h]
        rows.append(dict(rule=h, family=spec["family"], version=spec["version"], gamma=float(spec["prm"]["g"][1:]), n_early=len(x),
                         mean_early=x.mean(), sd_early=x.std(), score_early=sc(x), d_score_early=sc(x) - sc(E[BASE])))
    S_ = pd.DataFrame(rows)
    S_["selected"] = False
    for _, g in S_.groupby(["family", "version"]):
        S_.loc[g.score_early.idxmax(), "selected"] = True
    S_.to_csv(OUT / f"select_hn{sfx}.csv", index=False, encoding="utf-8-sig")
    T = pd.read_csv(EVAL / "table_sb_late.csv", dtype={"sample": str})
    X = T.set_index(["sample", "kind"])
    grp = FE.GROUPS_LATE
    b = X[X.rule == BASE].loc[grp]
    fmt = lambda v: " ".join(f"{a:+.1f}" for a in v)
    pb = P711[BASE]
    J = []
    for _, r0 in S_.iterrows():
        h = r0.rule
        x = X[X.rule == h].loc[grp]
        ds = (x.score - b.score).values
        p = P711[h]
        J.append(dict(rule=h, family=r0.family, version=r0.version, gamma=r0.gamma, selected=bool(r0.selected), d_score=fmt(ds), d_mean=fmt((x["mean"] - b["mean"]).values),
                      d_sd=fmt((x.sd - b.sd).values), d_cvar5=fmt((x.cvar5 - b.cvar5).values), cost=fmt(x.cost.values), cost_base=fmt(b.cost.values),
                      trade_days=fmt(x.trade_days.values), intra_days=fmt(x.intra_days.values), over_delta_pct=fmt(x.over_delta_pct.values),
                      slope=fmt(x.slope.values), slope_base=fmt(b.slope.values),
                      crit1_score=bool((ds > 0).all()), crit2_direction=bool((x.slope.abs().values <= b.slope.abs().values).all()),
                      d_mean_711=p.mean() - pb.mean(), d_sd_711=p.std() - pb.std(), d_score_711=sc(p) - sc(pb), d_cvar5_711=FC.cvar(p) - FC.cvar(pb)))
    J = pd.DataFrame(J)
    J["both"] = J.crit1_score & J.crit2_direction
    J.to_csv(OUT / f"judge_hn{sfx}.csv", index=False, encoding="utf-8-sig")
    owns = []
    for name in late_sets:
        B, meta = FC.load(name)
        idx = np.load(FI.OUT / f"intra_{name}.npz")["idx"]
        o_ = FE.own_ret(FC.sub(B, torch.from_numpy(idx)))
        owns.append(o_[(meta.iloc[idx]["sample"].astype(str) == "711").values])
        del B
    own711 = np.concatenate(owns)
    UD = []
    for h in list(J[J.selected].rule) + [BASE]:
        for half, sel in (("上涨", own711 > 0), ("下跌", own711 <= 0)):
            x, b0 = P711[h][sel], pb[sel]
            UD.append(dict(rule=h, half=half, n=int(sel.sum()), d_mean=(x - b0).mean(), d_sd=x.std() - b0.std(), d_cvar5=FC.cvar(x) - FC.cvar(b0)))
    pd.DataFrame(UD).to_csv(OUT / f"updown_hn{sfx}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(S_.round(1).to_string(index=False))
    print(J[["rule", "selected", "d_score", "d_score_711", "d_mean_711", "d_sd_711", "crit1_score", "crit2_direction"]].round(1).to_string(index=False))
    print(pd.DataFrame(UD).round(1).to_string(index=False))



def diag_b(gammas=(3.0, 10.0), n=200000, seed=0):
    """规则 B（雪球系数）跟精确带比（只描述）：在拟合用的状态点上各抽样，比中心偏移、半宽。写 diag_b.csv。"""
    from . import final_intraday178 as FIL
    FIL._tables()
    z = np.load(OUT / "refit_data.npz", allow_pickle=True)
    X = pd.DataFrame({k: z[k] for k in ("gamma", "vol", "cp", "ki", "day", "x", "half", "shift")})
    X = X[X.gamma.isin(gammas)]
    X = X.iloc[np.random.default_rng(seed).choice(len(X), min(len(X), n), replace=False)]
    ki = X.ki.values.astype(bool)
    d = FIL.delta_pts("sb", X.vol.values, X.day.values, X.x.values, ki, X.cp.values)
    rows = []
    for g in gammas:
        m = (X.gamma == g).values
        c, h = refit_pts(g, X.vol.values[m], X.day.values[m], X.x.values[m], ki[m], X.cp.values[m], d[m])
        Y = X[m].assign(shiftB=c - d[m], halfB=h)
        for nm, sel in (("全部", np.ones(m.sum(), bool)), ("敲入前、第 0–150 天、0.85 < x < 1.1", ((Y.ki == 0) & (Y.day <= 150) & (Y.x > 0.85) & (Y.x < 1.1)).values),
                        ("敲入后", (Y.ki == 1).values)):
            Q = Y[sel]
            rows.append(dict(gamma=g, part=nm, n=len(Q), abs_shift_exact_med=Q["shift"].abs().median(), abs_shift_B_med=Q.shiftB.abs().median(),
                             corr_shift=np.corrcoef(Q.shiftB, Q["shift"])[0, 1], half_exact_med=Q.half.median(), half_B_med=Q.halfB.median(),
                             ratio_half_med=(Q.halfB / Q.half).median(), corr_loghalf=np.corrcoef(np.log(Q.halfB), np.log(Q.half))[0, 1]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "diag_b.csv", index=False, encoding="utf-8-sig")
    print(R.round(4).to_string(index=False))


def frontier():
    """均值–标准差前沿（711 只三组合起来，跟每日 delta｜收盘 比）：规则 A、B、C 的全部 γ、两个版本。写 frontier_hn203.csv / .png。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [f for f in ("Noto Sans CJK SC", "PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS") if f in have]
    plt.rcParams["axes.unicode_minus"] = False
    fams = [("judge_hn.csv", RULES["A"], "效用最优带（规则 A）", "#2a78d6"), ("judge_hn.csv", RULES["B"], "雪球系数，中心 σ_m（规则 B）", "#eb6834"),
            ("judge_hn_C.csv", RULES["C"], "雪球系数，中心 δ（规则 C）", "#1baf7a")]
    rows = []
    for f, fam, lab, col in fams:
        J = pd.read_csv(OUT / f)
        J = J[J.family == fam]
        for _, r in J.iterrows():
            rows.append(dict(family=fam, label=lab, color=col, version=r.version, gamma=r.gamma, selected=bool(r.selected), d_mean=r.d_mean_711, d_sd=r.d_sd_711, d_score=r.d_score_711))
    X = pd.DataFrame(rows)
    X.drop(columns="color").to_csv(OUT / "frontier_hn203.csv", index=False, encoding="utf-8-sig")
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=160, gridspec_kw=dict(width_ratios=[1.05, 1]))
    ZX, ZY = (-18, 34), (-16, 34)
    out = []
    for k, (ax, XL, YL) in enumerate(((axs[0], (-20, 190), (-125, 42)), (axs[1], ZX, ZY))):
        xs = np.array(XL)
        ax.plot(xs, 1.5 * xs, color="#8a8a85", lw=1.2, ls="--", zorder=1)
        ax.axhline(0, color="#d3d1c7", lw=0.8, zorder=0)
        ax.axvline(0, color="#d3d1c7", lw=0.8, zorder=0)
        ax.scatter([0], [0], s=70, color="#2c2c2a", marker="s", zorder=5)
        ax.annotate("每日 delta｜收盘", (0, 0), (6, -14), textcoords="offset points", fontsize=9, color="#2c2c2a")
        for (lab, ver), g in X.groupby(["label", "version"], sort=False):
            g = g.sort_values("gamma")
            col = g.color.iloc[0]
            mk = "o" if ver == "收盘" else "^"
            inn = g[(g.d_sd.between(*XL)) & (g.d_mean.between(*YL))]
            ax.plot(inn.d_sd, inn.d_mean, color=col, lw=1.6 if ver == "盘中" else 1.0, ls="-" if ver == "盘中" else ":", zorder=2)
            ax.scatter(inn.d_sd, inn.d_mean, s=[90 if v else 40 for v in inn.selected], color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=4)
            for _, r in inn.iterrows():
                in_zoom = ZX[0] <= r.d_sd <= ZX[1] and ZY[0] <= r.d_mean <= ZY[1]
                if k == 1 or not in_zoom:
                    ax.annotate(f"γ{r.gamma:g}" + ("（选中）" if r.selected else ""), (r.d_sd, r.d_mean), (5, 4), textcoords="offset points", fontsize=7.5, color="#5f5e5a")
            if k == 0:
                for _, r in g.drop(inn.index).iterrows():
                    out.append(f"{lab.split('（')[0]} γ{r.gamma:g}｜{'收盘' if ver == '收盘' else '每 30 分钟'}：均值 {r.d_mean:+.0f}、标准差 {r.d_sd:+.0f}")
        ax.set_xlim(*XL); ax.set_ylim(*YL)
        ax.set_xlabel("标准差 比每日对冲高多少（bp / 份）")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec="#8a8a85", lw=0.8, ls="-"))
    axs[0].annotate("右图放大", (ZX[1], ZY[1]), (4, 2), textcoords="offset points", fontsize=8, color="#5f5e5a")
    axs[0].set_ylabel("均值 比每日对冲高多少（bp / 份）")
    axs[0].set_title("全貌", fontsize=10, loc="left")
    axs[1].set_title("每日对冲附近（虚线左上方 = 得分比每日对冲高）", fontsize=10, loc="left")
    hs = [Line2D([], [], color=c, marker="o", ls="", ms=7, label=l) for _, _, l, c in fams]
    hs += [Line2D([], [], color="#5f5e5a", marker="o", ls=":", label="只在收盘调"), Line2D([], [], color="#5f5e5a", marker="^", ls="-", label="每 30 分钟查"),
           Line2D([], [], color="#8a8a85", ls="--", label="得分（均值 - 1.5 × 标准差）跟每日对冲一样")]
    axs[0].legend(handles=hs, loc="upper right", fontsize=8.5, frameon=False)
    if out:
        axs[0].text(0.02, 0.02, "图外：\n" + "\n".join(out), transform=axs[0].transAxes, fontsize=7.5, color="#5f5e5a", va="bottom")
    fig.suptitle("第 203 步：雪球的效用最优带和用雪球拟合的带，均值–标准差（711 只三组合起来，2021 年以后，跟每日对冲比；大点 = 早期样本选中的 γ）", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "frontier_hn203.png")
    print(X.drop(columns="color").round(1).to_string(index=False))


def conv(which, gamma=300.0, vol=0.4):
    """检查 3：网格加倍（x 步长减半 / z 点数加倍 / 积分点加倍），各自单独跑，跟默认网格比带的上下沿（到得了的状态）。"""
    torch.set_num_threads(1)
    kw = dict(KW_B)
    if which == "x":
        kw["n_ki"] = 192
    elif which == "z":
        kw["nz"] = 2 * kw["nz"] - 1
    elif which == "q":
        kw["n_gl"] = 24
    t0 = time.time()
    R = solve_sb(vol, fair_cp(vol), gamma, **kw)
    xs = R["G"].x.numpy()
    np.savez_compressed(OUT / f"conv_{which}_g{gamma:g}.npz", x=xs, zb=R["zb"].numpy(), zs=R["zs"].numpy(), flag=R["flag"].numpy(), sec=time.time() - t0)
    print(which, f"{time.time() - t0:.0f}s", flush=True)


def conv_report(gamma=300.0):
    base = np.load(OUT / f"conv_base_g{gamma:g}.npz")
    rows = []
    for which in ("x", "z", "q"):
        f = OUT / f"conv_{which}_g{gamma:g}.npz"
        if not f.exists():
            continue
        o = np.load(f)
        for ki, lo, hi in ((0, 0.75, 1.3), (1, 0.4, 1.3)):
            xb = base["x"]
            live = (xb > lo) & (xb < hi)
            for e in ("zb", "zs"):
                a = base[e][:250, ki][:, live]
                b = np.stack([np.interp(xb[live], o["x"], o[e][d, ki]) for d in range(250)])
                dd = np.abs(a - b)
                rows.append(dict(grid=which, ki=ki, edge=e, med_abs=float(np.median(dd)), p90_abs=float(np.percentile(dd, 90)), p99_abs=float(np.percentile(dd, 99)),
                                 flag_base=float(base["flag"][:250, ki][:, live].mean())))
    X = pd.DataFrame(rows)
    X.to_csv(OUT / f"conv_g{gamma:g}.csv", index=False, encoding="utf-8-sig")
    print(X.round(5).to_string(index=False))



def mc_check(gamma, npath=40000, vol=0.4, seed=7):
    """检查 5（16:40 加，登记里没有）：λ = 0 时动态规划给的持仓 y*(t, x, ki)，在同一个局部波动模型的模拟路径上，跟"每天调到查表 δ"比指数效用的确定性等价；
    再跟动态规划自己预测的起息日确定性等价比。动态规划对的话：它的策略模拟出来的 CE ≈ 预测值，而且不低于 δ 策略。"""
    torch.set_num_threads(2)
    cp = fair_cp(vol)
    R = solve_sb(vol, cp, float(gamma), lam_b=0.0, lam_s=0.0, **KW_B)
    xs = R["G"].x.numpy()
    lnx = np.log(xs)
    Y = {0: (R["Dp"] + R["zb"][:, 0]).numpy(), 1: (R["Dq"] + R["zb"][:, 1]).numpy()}
    Dt = {0: R["Dp"].numpy(), 1: R["Dq"].numpy()}
    i1 = int(np.argmin(np.abs(xs - 1.0)))
    ce_dp = float(R["W0"][0].numpy()[i1].max())
    SG = sig_slice(vol, xs)
    rng = np.random.default_rng(seed)
    x = np.ones(npath)
    ki = np.zeros(npath, bool)
    alive = np.ones(npath, bool)
    P = {"dp": np.zeros(npath), "delta": np.zeros(npath)}
    for n in range(NDAY):
        s_ = np.interp(np.log(x), lnx, SG[n])
        x1 = x * np.exp((C.R - 0.5 * s_ * s_) * DT + s_ * math.sqrt(DT) * rng.standard_normal(npath))
        ki1 = ki | (x1 <= C.SB_KI)
        d1 = n + 1
        ko = (x1 >= C.SB_KO) if d1 in KO_DAYS else np.zeros(npath, bool)
        end = alive & (ko | (d1 == NDAY))
        pay = np.where(ko, cp * d1 / NDAY, np.where(~ki1, cp, -np.maximum(1 - x1, 0)))
        for k, tab in (("dp", Y), ("delta", Dt)):
            y = np.where(ki, np.interp(np.log(x), lnx, tab[1][n]), np.interp(np.log(x), lnx, tab[0][n]))
            P[k] += np.where(alive, y * (x1 - x) - C.R * DT * y * x, 0.0) - np.where(end, pay * math.exp(-C.R * d1 * DT), 0.0)
        alive = alive & ~end
        x, ki = np.where(alive, x1, x), np.where(alive, ki1, ki)

    def ce(p):
        a = -gamma * p
        m = a.max()
        return -(m + np.log(np.mean(np.exp(a - m)))) / gamma
    rows = []
    for k, p in P.items():
        bs = [ce(p[np.random.default_rng(b).integers(0, npath, npath)]) for b in range(20)]
        rows.append(dict(gamma=gamma, policy=k, mean_bp=p.mean() * 1e4, sd_bp=p.std() * 1e4, ce_bp=ce(p) * 1e4, ce_se_bp=float(np.std(bs)) * 1e4,
                         p1_bp=float(np.percentile(p, 1)) * 1e4, min_bp=float(p.min()) * 1e4, ce_dp_pred_bp=ce_dp * 1e4, flag_share=float(R["flag"].float().mean())))
    X = pd.DataFrame(rows)
    f = OUT / "mc_check.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old[old.gamma != gamma] if len(old) else old, X]).to_csv(f, index=False, encoding="utf-8-sig")
    print(X.round(1).to_string(index=False))



def mc_band(gamma, vol=0.4, cp=0.45, npath=40000, seed=11, ww_gammas=(100, 300, 1000)):
    """检查 6（19:40 加）：λ = 万 4.5 时，表里的精确带（这个 vol、票息、γ 的那一张，不插值）在同一个局部波动模型的模拟路径上，
    跟每天调到 δ、WW 带（半宽同 final_intraday178：(3/2·λ·x·Γ²/γ_w)^(1/3)）比指数效用的确定性等价、均值、标准差。
    动态规划对的话：精确带的 CE 最高，跟表里存的预测值 ce0（起息日、不含第一笔建仓成本）接近。都只在收盘调、不截 2 倍上限，同动态规划的模型。"""
    z = np.load(bfile(vol, cp, gamma))
    lnx = z["lnx"]
    xs = np.exp(lnx)
    Dp, Dq = tab_slice("pre_delta", vol, cp, xs), tab_slice("post_delta", vol, cp, xs)
    Gp, Gq = tab_slice("pre_gamma", vol, cp, xs), tab_slice("post_gamma", vol, cp, xs)
    SG = sig_slice(vol, xs)
    rng = np.random.default_rng(seed)
    pols = ["exact", "delta"] + [f"ww{g:g}" for g in ww_gammas]
    P = {k: np.zeros(npath) for k in pols}
    Q = {k: np.zeros(npath) for k in pols}
    x = np.ones(npath)
    ki = np.zeros(npath, bool)
    alive = np.ones(npath, bool)
    ip = lambda tab, n: np.where(ki, np.interp(np.log(x), lnx, tab[1][n]), np.interp(np.log(x), lnx, tab[0][n]))
    for n in range(NDAY):
        d = ip((Dp, Dq), n)
        lo = d + ip((z["zb"][:, 0], z["zb"][:, 1]), n)
        hi = d + ip((z["zs"][:, 0], z["zs"][:, 1]), n)
        g_ = ip((Gp, Gq), n)
        for k in pols:
            if k == "exact":
                tgt = np.clip(Q[k], lo, hi)
            elif k == "delta":
                tgt = d
            else:
                hw = (1.5 * LAM * x * g_ ** 2 / float(k[2:])) ** (1 / 3)
                tgt = np.clip(Q[k], d - hw, d + hw)
            tgt = np.where(alive, tgt, Q[k])
            P[k] -= LAM * np.abs(tgt - Q[k]) * x * alive
            Q[k] = tgt
        s_ = np.interp(np.log(x), lnx, SG[n])
        x1 = x * np.exp((C.R - 0.5 * s_ * s_) * DT + s_ * math.sqrt(DT) * rng.standard_normal(npath))
        ki1 = ki | (x1 <= C.SB_KI)
        d1 = n + 1
        ko = (x1 >= C.SB_KO) if d1 in KO_DAYS else np.zeros(npath, bool)
        end = alive & (ko | (d1 == NDAY))
        pay = np.where(ko, cp * d1 / NDAY, np.where(~ki1, cp, -np.maximum(1 - x1, 0)))
        for k in pols:
            y = Q[k]
            P[k] += np.where(alive, y * (x1 - x) - C.R * DT * y * x, 0.0) - np.where(end, pay * math.exp(-C.R * d1 * DT) + LAM * np.abs(y) * x1, 0.0)
            Q[k] = np.where(end, 0.0, Q[k])
        alive = alive & ~end
        x, ki = np.where(alive, x1, x), np.where(alive, ki1, ki)

    def ce(p):
        a = -gamma * p
        m = a.max()
        return -(m + np.log(np.mean(np.exp(a - m)))) / gamma
    rows = []
    for k, p in P.items():
        bs = [ce(p[np.random.default_rng(b).integers(0, npath, npath)]) for b in range(20)]
        rows.append(dict(gamma=gamma, vol=vol, cp=cp, policy=k, mean_bp=p.mean() * 1e4, sd_bp=p.std() * 1e4, score_bp=(p.mean() - 1.5 * p.std()) * 1e4,
                         ce_bp=ce(p) * 1e4, ce_se_bp=float(np.std(bs)) * 1e4, p1_bp=float(np.percentile(p, 1)) * 1e4, ce0_pred_bp=float(z["ce0"]) * 1e4))
    X = pd.DataFrame(rows)
    f = OUT / "mc_band.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    keep = old[~((old.gamma == gamma) & (old.vol == vol) & (old.cp == cp))] if len(old) else old
    pd.concat([keep, X]).to_csv(f, index=False, encoding="utf-8-sig")
    print(X.round(1).to_string(index=False))


def cmp_fine(gamma=3.0):
    """加密网格（tag "f"，x 点数加倍）和默认网格的带在默认网格的 x 点上逐格比（第 203 步（十））。两张表都没 flag 的格子才比；
    相对差 = |边界差| ÷ 默认网格的半宽。另比起点确定性等价 ce0。写 fine_vs_base_g{γ}.csv（每张表一行）。"""
    rows = []
    for v in VOLS_B:
        for c in CPS_B:
            a, f = dict(np.load(bfile(v, c, gamma))), dict(np.load(bfile(v, c, gamma, "f")))
            idx = np.clip(np.searchsorted(f["lnx"], a["lnx"]), 0, len(f["lnx"]) - 1)
            assert np.abs(f["lnx"][idx] - a["lnx"]).max() < 1e-9           # 加密网格包含默认网格的点
            hw = np.abs(a["zs"] - a["zb"]) / 2
            ok = ~a["flag"].astype(bool) & ~f["flag"][:, :, idx].astype(bool)
            r = dict(vol=v, cp=c, gamma=gamma, share_ok=float(ok.mean()), hw_med=float(np.median(hw[ok])),
                     ce0_bp=float(a["ce0"]) * 1e4, ce0f_bp=float(f["ce0"]) * 1e4)
            for k in ("zb", "zs"):
                d = np.abs(a[k] - f[k][:, :, idx])
                r[f"{k}_abs_med"], r[f"{k}_abs_p99"] = float(np.median(d[ok])), float(np.percentile(d[ok], 99))
                r[f"{k}_rel_med"] = float(np.median((d / np.maximum(hw, 1e-9))[ok]))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"fine_vs_base_g{gamma:g}.csv", index=False, encoding="utf-8-sig")
    print(R.describe().T.round(5).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "repro"
    if cmd == "repro":
        repro()
    elif cmd == "check0":
        check0()
    elif cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 12, gammas=tuple(float(g) for g in sys.argv[3].split(",")) if len(sys.argv) > 3 else GAMMAS,
              tag=sys.argv[4] if len(sys.argv) > 4 else "")
    elif cmd == "refit":
        refit()
    elif cmd == "mc":
        mc_check(float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 40000)
    elif cmd == "mc_band":
        mc_band(float(sys.argv[2]))
    elif cmd == "frontier":
        frontier()
    elif cmd == "diag_b":
        diag_b()
    elif cmd == "cmp_fine":
        cmp_fine(float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)
    elif cmd == "check4":
        check4()
    elif cmd == "summary":
        summarize(tuple(sys.argv[2]) if len(sys.argv) > 2 else ("A",))
    elif cmd == "eval":
        evaluate(sys.argv[2], tuple(sys.argv[3]) if len(sys.argv) > 3 else ("A",), check="check" in sys.argv[5:],
                 gammas=tuple(float(g) for g in sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else GAMMAS)
    elif cmd == "conv":
        conv(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 300.0)
    elif cmd == "conv_report":
        conv_report(float(sys.argv[2]) if len(sys.argv) > 2 else 300.0)
