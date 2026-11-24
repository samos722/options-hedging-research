"""第 151c 步（一）：复现 Liu–Muhle-Karbe–Weber 2017 图 2（只复现原文，不碰雪球数据）。

原文：docs/papers/Liu_MuhleKarbe_Weber_2017_Rebalancing_Linear_Quadratic_Costs.pdf（arXiv 1402.5306v3）。
没有找到作者公开的代码，照原文公式实现：
- 精确解：定理 3.1，自由边界常微分方程 (3.1)、边界条件 (3.2)–(3.5)，对 β 打靶；
- 渐近解：式 (6.12)、(6.13)（Whittaker 函数）求 z−，再按式 (6.15) 算 û；
  另外直接数值积分 Riccati 方程 (6.6)（增长条件 (6.10)）独立核对式 (6.13)。

python -m src.lmkw_repro      # → outputs/stocks/grid711/final/lmkw/{fig2_curves.csv, fig2_summary.csv, fig2_checks.csv, fig2.png}
"""
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parents[2] / "outputs" / "stocks" / "grid711" / "final" / "lmkw"
MU, SIG, GAM = 0.08, 0.16, 5.0                 # 图 2 图注；无风险利率 0（脚注 5）
YS = MU / (GAM * SIG ** 2)                     # 无摩擦目标 y* = 0.625
SY = SIG ** 2 * YS ** 2 * (1 - YS) ** 2        # σ² y*² (1−y*)²
CASES = (0.01, 0.05)                           # ε = λ = 1%（左图）、5%（右图）
RTOL, ATOL = 1e-11, 1e-13
# 从原文 PDF 第 7 页（6 倍渲染）读出的坐标，登记时写进研究日志（读图精度约 ±0.003 横轴、±0.005 纵轴）
PAPER = {0.01: dict(ym_exact=0.584, ym_asym=0.584, yp_exact=0.667, yp_asym=0.667,
                    u_right_exact=-0.43, u_right_asym=-0.44, u_left_exact=0.52),
         0.05: dict(ym_exact=0.545, ym_asym=0.551, yp_exact=0.708, yp_asym=0.698,
                    u_right_exact=-0.165, u_right_asym=-0.183, u_left_exact=0.21)}
Y_LEFT, Y_RIGHT = 0.408, 0.808                 # 原文图里曲线的左右端


# ---------------- 精确解（定理 3.1） ----------------
def _s(y):
    return 0.5 * SIG ** 2 * y ** 2 * (1 - y) ** 2


def _F(y, q, beta, eps, lam, reg):
    """式 (3.1) 里除 s(y) q′ 以外的部分；式 (3.1) 即 s(y) q′ + F = 0。"""
    a = (-beta + MU * y - 0.5 * GAM * SIG ** 2 * y ** 2 + y * (1 - y) * (MU - GAM * SIG ** 2 * y) * q
         + _s(y) * (1 - GAM) * q ** 2)
    w = 1 - y * q
    if reg == "B":
        a = a + (q - eps * w) ** 2 / (4 * lam * w)
    elif reg == "S":
        a = a + (q + eps * w) ** 2 / (4 * lam * w)
    return a


def _q_end(beta, eps, lam, end):
    """端点值：式 (3.2)（y = 0）、式 (3.3)（y = 1）。"""
    if end == 0:
        return eps + 2 * np.sqrt(lam * beta)
    d = -GAM * SIG ** 2 - 2 * beta + 2 * MU
    return (lam * d - eps * (1 - eps) - np.sqrt(lam * d * (lam * d - 2 + 2 * eps))) / (1 - eps) ** 2


def _start(beta, eps, lam, end, h):
    """端点是奇异点（s = 0），从离端点 h 处起步，用一阶展开 q ≈ q_e + q′(y − y_e)，q′ = −F_y / F_q。"""
    ye, reg = (0.0, "B") if end == 0 else (1.0, "S")
    qe = _q_end(beta, eps, lam, end)
    d = 1e-7
    Fy = (_F(ye + d, qe, beta, eps, lam, reg) - _F(ye - d, qe, beta, eps, lam, reg)) / (2 * d)
    Fq = (_F(ye, qe + d, beta, eps, lam, reg) - _F(ye, qe - d, beta, eps, lam, reg)) / (2 * d)
    y0 = h if end == 0 else 1 - h
    return y0, qe + (-Fy / Fq) * (y0 - ye), qe, Fq


def _u(y, q, eps, lam, reg):
    """定理 3.1 (ii) 的换手率。"""
    x = q / (1 - y * q)
    return np.where(reg == "B", (x - eps) / (2 * lam), (x + eps) / (2 * lam))


def _regions(beta, eps, lam, h=1e-4):
    """给定 β：买入区从 0 往右积分到 û = 0（式 3.4）得 y−；卖出区从 1 往左积分到式 3.5 得 y+；
    不交易区从 y− 往右积分到 y+。返回各段的解和 y+ 处的差值。"""
    f = lambda reg: (lambda y, q: [-_F(y, q[0], beta, eps, lam, reg) / _s(y)])
    y0, q0, _, _ = _start(beta, eps, lam, 0, h)
    evB = lambda y, q: q[0] * (1 + eps * y) - eps
    evB.terminal, evB.direction = True, -1
    sB = solve_ivp(f("B"), (y0, 1 - h), [q0], method="Radau", rtol=RTOL, atol=ATOL, events=evB, dense_output=True)
    y1, q1, _, _ = _start(beta, eps, lam, 1, h)
    evS = lambda y, q: q[0] * (1 - eps * y) + eps
    evS.terminal, evS.direction = True, 1     # 往左积分时 q(1−εy)+ε 从负变到 0
    sS = solve_ivp(f("S"), (y1, h), [q1], method="Radau", rtol=RTOL, atol=ATOL, events=evS, dense_output=True)
    if not (len(sB.t_events[0]) and len(sS.t_events[0])):
        return None
    ym, yp = sB.t_events[0][0], sS.t_events[0][0]
    if ym >= yp:
        return None
    sN = solve_ivp(f("N"), (ym, yp), [eps / (1 + eps * ym)], method="Radau", rtol=RTOL, atol=ATOL,
                   dense_output=True)
    gap = sN.y[0, -1] - (-eps / (1 - eps * yp))
    return dict(sB=sB, sS=sS, sN=sN, ym=ym, yp=yp, gap=gap)


def exact(eps, lam, h=1e-4):
    lo, hi = max(0.0, MU - GAM * SIG ** 2 / 2), MU ** 2 / (2 * GAM * SIG ** 2)   # 定理 3.1 (i) 给的 β 范围
    # 根靠近上端 μ²/(2γσ²)（摩擦小时 β 只比无摩擦低 O(ε^(2/3))），所以格点在上端附近取密
    grid = hi - (hi - lo) * np.geomspace(0.999, 1e-6, 50)
    gaps = []
    for b in grid:
        r = _regions(b, eps, lam, h)
        gaps.append(np.nan if r is None else r["gap"])
    gaps = np.array(gaps)
    ok = np.isfinite(gaps)
    sc = np.where(ok[:-1] & ok[1:] & (np.sign(gaps[:-1]) != np.sign(gaps[1:])))[0]
    if len(sc) != 1:
        raise RuntimeError(f"β 扫描找到 {len(sc)} 个变号区间：{list(zip(grid, gaps))}")
    i = sc[0]
    beta = brentq(lambda b: _regions(b, eps, lam, h)["gap"], grid[i], grid[i + 1], xtol=1e-15, rtol=1e-14)
    r = _regions(beta, eps, lam, h)
    r["beta"], r["n_sign_changes"], r["scan"] = beta, len(sc), (grid, gaps)
    return r


def exact_u(r, y, eps, lam):
    u = np.zeros_like(y)
    qv = np.full_like(y, np.nan)
    b, s = y <= r["ym"], y >= r["yp"]
    n = ~b & ~s
    for m, k in ((b, "sB"), (s, "sS"), (n, "sN")):
        if m.any():
            qv[m] = r[k].sol(y[m])[0]
    if b.any():
        u[b] = _u(y[b], qv[b], eps, lam, "B")
    if s.any():
        u[s] = _u(y[s], qv[s], eps, lam, "S")
    return u, qv


# ---------------- 渐近解（第 6 节） ----------------
class Asym:
    def __init__(self, eps, lam):
        self.eps, self.K = eps, lam / eps ** (4 / 3)       # 式 (6.1)
        self.g = np.sqrt(2 * self.K * GAM * SIG ** 2)       # √(2Kγσ²)
        self.a = 1 / (2 * self.K * SY)

    def l_of(self, z):                                      # 式 (6.12)
        return GAM * SIG ** 2 / 6 * z ** 2 - SY / (2 * z)

    def rB(self, z, l):                                     # 式 (6.13)
        a, g = self.a, self.g
        c = 2 * l / SY
        k = c / 4 / g
        x = a * g * z ** 2
        ratio = mp.whitw(k + 1, -0.25, x) / mp.whitw(k, -0.25, x)
        return float(-(1 / z) * (1 / (2 * a) + c / (2 * a) / g) + 1 + g * z - 2 / (a * z) * ratio)

    def W_k(self, z, l):
        """式 (6.13) 分母 W(k, −1/4, x)；它有零点的地方 rB 有极点。"""
        c = 2 * l / SY
        return float(mp.whitw(c / 4 / self.g, -0.25, self.a * self.g * z ** 2))

    def solve(self):
        """z− 是 rB(z, l(z)) = 1 的根。|z| 小时 l(z) → ∞、k 变大，W(k, −1/4, x) 在小 x 处振荡、有零点，
        rB 有极点，会出现假的变号；真根是从 z → −∞ 一侧过来、分母 W 还没有零点之前的第一个由正变负的点。"""
        f = lambda z: self.rB(z, self.l_of(z)) - 1
        zs = -np.geomspace(3, 0.02, 120)                     # 从 −3 往 0 走
        v = np.array([f(z) for z in zs])
        w = np.array([self.W_k(z, self.l_of(z)) for z in zs])
        self.n_sign_changes_all = int(np.sum(np.sign(v[:-1]) != np.sign(v[1:])))
        good = np.where((v[:-1] > 0) & (v[1:] < 0) & (w[:-1] > 0) & (w[1:] > 0))[0]
        first_w_zero = np.where(w <= 0)[0]
        if not len(good) or (len(first_w_zero) and good[0] >= first_w_zero[0]):
            raise RuntimeError("在分母 W 第一次变号之前没有找到 rB = 1 的根")
        i = good[0]
        self.zm = brentq(f, zs[i], zs[i + 1], xtol=1e-14)
        self.l = self.l_of(self.zm)
        return self

    def rB_ode(self, zq, l, z0=-40.0):
        """直接积分 Riccati 方程 (6.6)：rB′ = (2/SY)(γσ²z²/2 − l − (rB − 1)²/(4K))，
        从很负的 z 起步，起点用增长条件 (6.10) 的两项展开 rB ≈ 1 − g z + b1/z，b1 = 2K(l − SY g/2)/g。"""
        K, g = self.K, self.g
        b1 = 2 * K * (l - SY * g / 2) / g
        f = lambda z, r: [(2 / SY) * (GAM * SIG ** 2 / 2 * z ** 2 - l - (r[0] - 1) ** 2 / (4 * K))]
        s = solve_ivp(f, (z0, max(zq)), [1 - g * z0 + b1 / z0], method="Radau", rtol=1e-12, atol=1e-12,
                      dense_output=True)
        return s.sol(np.asarray(zq))[0]

    def u(self, y):
        """式 (6.15)：û = (rB(z) − 1)/(2K) ε^(−1/3)（z ≤ z−），û = (rS(z) + 1)/(2K) ε^(−1/3)（z ≥ z+），
        rS(z) = rB(z) − 2，z = (y − y*) ε^(−1/3)。"""
        e3 = self.eps ** (1 / 3)
        z = (y - YS) / e3
        u = np.zeros_like(y)
        for i, zi in enumerate(z):
            if zi <= self.zm:
                u[i] = (self.rB(zi, self.l) - 1) / (2 * self.K) / e3
            elif zi >= -self.zm:
                u[i] = (self.rB(zi, self.l) - 2 + 1) / (2 * self.K) / e3
        return u


# ---------------- 主程序 ----------------
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    y = np.round(np.arange(0.40, 0.8201, 0.001), 6)
    curves, summ, checks = [], [], []
    for e in CASES:
        lam = e
        r = exact(e, lam)
        ue, qv = exact_u(r, y, e, lam)
        A = Asym(e, lam).solve()
        ua = A.u(y)
        e3 = e ** (1 / 3)
        ym_a, yp_a = YS + A.zm * e3, YS - A.zm * e3
        beta_a = MU ** 2 / (2 * GAM * SIG ** 2) - A.l * e ** (2 / 3)
        curves.append(pd.DataFrame({"eps_lam": e, "y": y, "u_exact": ue, "u_asym": ua, "q_exact": qv}))
        p = PAPER[e]
        ue_l, ue_r = exact_u(r, np.array([Y_LEFT, Y_RIGHT]), e, lam)[0]
        ua_r = A.u(np.array([Y_RIGHT]))[0]
        summ.append(dict(
            eps_lam=e, K=A.K, beta_exact=r["beta"], beta_asym=beta_a, beta_frictionless=MU ** 2 / (2 * GAM * SIG ** 2),
            y_minus_exact=r["ym"], y_plus_exact=r["yp"], y_minus_asym=ym_a, y_plus_asym=yp_a,
            z_minus=A.zm, l_star=A.l,
            u_exact_at_left=ue_l, u_exact_at_right=ue_r, u_asym_at_right=ua_r,
            paper_y_minus_exact=p["ym_exact"], paper_y_plus_exact=p["yp_exact"],
            paper_y_minus_asym=p["ym_asym"], paper_y_plus_asym=p["yp_asym"],
            paper_u_exact_at_left=p["u_left_exact"], paper_u_exact_at_right=p["u_right_exact"],
            paper_u_asym_at_right=p["u_right_asym"]))
        # ---- 核对 ----
        # (a) 换起点 h，精确解不变
        for h in (1e-3, 1e-5):
            r2 = exact(e, lam, h)
            checks.append(dict(eps_lam=e, check=f"起点 h={h:g} 对 1e-4：β、y−、y+ 最大差",
                               value=max(abs(r2["beta"] - r["beta"]), abs(r2["ym"] - r["ym"]), abs(r2["yp"] - r["yp"]))))
        # (b) β 在定理 3.1 的区间内、扫描只有一个变号
        lo, hi = max(0.0, MU - GAM * SIG ** 2 / 2), MU ** 2 / (2 * GAM * SIG ** 2)
        checks.append(dict(eps_lam=e, check="β 在 [max(0, μ−γσ²/2), μ²/(2γσ²)] 内（1 = 是）", value=float(lo <= r["beta"] <= hi)))
        checks.append(dict(eps_lam=e, check="β 扫描的变号次数", value=r["n_sign_changes"]))
        checks.append(dict(eps_lam=e, check="y+ 处差值 |q_NT(y+) + ε/(1−εy+)|", value=abs(r["gap"])))
        # (c) 二阶条件 yq < 1（第 5 节）
        yy = np.linspace(1e-4, 1 - 1e-4, 4001)
        _, qq = exact_u(r, yy, e, lam)
        checks.append(dict(eps_lam=e, check="全区间 max y·q（要 < 1）", value=float(np.nanmax(yy * qq))))
        # (d) 买入区 û ≥ 0、卖出区 û ≤ 0
        ub, _ = exact_u(r, yy, e, lam)
        checks.append(dict(eps_lam=e, check="买入区最小 û（要 ≥ 0）", value=float(ub[yy <= r["ym"]].min())))
        checks.append(dict(eps_lam=e, check="卖出区最大 û（要 ≤ 0）", value=float(ub[yy >= r["yp"]].max())))
        # (e) 式 (6.13) 对直接积分 (6.6)
        zq = np.linspace(-3.0, A.zm, 60)
        rw = np.array([A.rB(z, A.l) for z in zq])
        ro = A.rB_ode(zq, A.l)
        checks.append(dict(eps_lam=e, check="式 (6.13) 对数值积分 (6.6)：z∈[−3, z−] 上 rB 最大差", value=float(np.max(np.abs(rw - ro)))))
        checks.append(dict(eps_lam=e, check="数值积分 (6.6) 在 z− 处 rB − 1（要 ≈ 0）", value=float(ro[-1] - 1)))
        zc = np.linspace((y.min() - YS) / e3, A.zm, 80)
        checks.append(dict(eps_lam=e, check="画图用到的 z ≤ z− 上分母 W(k*, −1/4, x) 的最小值（要 > 0，没有极点）",
                           value=min(A.W_k(z, A.l) for z in zc)))
        checks.append(dict(eps_lam=e, check="z∈[−3, −0.02] 上 rB(z, l(z)) − 1 的全部变号次数（含极点造成的假变号）",
                           value=A.n_sign_changes_all))
        # (f) rS(z) = rB(z) − 2 跟对称解 −rB(−z) 一致
        zz = np.linspace(-A.zm, 3.0, 20)
        checks.append(dict(eps_lam=e, check="rB(z) − 2 对 −rB(−z)：最大差",
                           value=float(max(abs((A.rB(z, A.l) - 2) - (-A.rB(-z, A.l))) for z in zz))))
        # (g) 命题 6.2：l* 的下界；z− > z−⁰（价格冲击让不交易区比只有比例成本窄）
        lb = max(np.sqrt(GAM * A.K / 2) * SIG ** 3 * YS ** 2 * (1 - YS) ** 2,
                 (0.75 * np.sqrt(GAM / 2) * SIG ** 3 * YS ** 2 * (1 - YS) ** 2) ** (2 / 3))
        z0 = -(3 / (2 * GAM) * YS ** 2 * (1 - YS) ** 2) ** (1 / 3)   # λ→0 时 (6.7) 的光滑粘合解，对应 [14] 式 (2.9)
        checks.append(dict(eps_lam=e, check="命题 6.2：l* − 下界（要 > 0）", value=A.l - lb))
        checks.append(dict(eps_lam=e, check="命题 6.2：z− − z−⁰（要 > 0）", value=A.zm - z0))
        # (h) 式 (6.16)：离边界远时 û ≈ σ√(γ/2)(y*−y)λ^(−1/2)
        checks.append(dict(eps_lam=e, check=f"y={Y_LEFT}：精确 û ÷ 式 (6.16)",
                           value=float(ue_l / (SIG * np.sqrt(GAM / 2) * (YS - Y_LEFT) / np.sqrt(lam)))))
        print(f"ε=λ={e:.0%}: β 精确 {r['beta']:.6f} 渐近 {beta_a:.6f}；y− 精确 {r['ym']:.4f} 渐近 {ym_a:.4f}；"
              f"y+ 精确 {r['yp']:.4f} 渐近 {yp_a:.4f}；z− {A.zm:.4f} l* {A.l:.6f}")
    C = pd.concat(curves, ignore_index=True)
    S = pd.DataFrame(summ)
    K = pd.DataFrame(checks)
    C.to_csv(OUT / "fig2_curves.csv", index=False)
    S.to_csv(OUT / "fig2_summary.csv", index=False)
    K.to_csv(OUT / "fig2_checks.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.6g}".format):
        print(S.T)
        print(K.to_string())
    plot(C, S)


def plot(C, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, e, yl in zip(axs, CASES, (0.52, 0.21)):
        d = C[(C.eps_lam == e) & (C.y >= Y_LEFT) & (C.y <= Y_RIGHT)]
        for col, ls, lab in (("u_exact", "-", "exact (Thm 3.1)"), ("u_asym", "--", "asymptotic (6.15)")):
            v = d[col].where(d[col] != 0)
            ax.plot(d.y, v, ls, color="#3b3b98", lw=2, label=lab)
        p = PAPER[e]
        ax.plot([p["ym_exact"], p["yp_exact"]], [0, 0], "o", mfc="none", mec="#c0392b", ms=8, label="paper, exact (read off)")
        ax.plot([p["ym_asym"], p["yp_asym"]], [0, 0], "x", color="#c0392b", ms=8, label="paper, asymptotic (read off)")
        ax.plot([Y_LEFT, Y_RIGHT], [p["u_left_exact"], p["u_right_exact"]], "o", mfc="none", mec="#c0392b", ms=8)
        ax.plot([Y_RIGHT], [p["u_right_asym"]], "x", color="#c0392b", ms=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(0.40, 0.815)
        ax.set_ylim(-yl, yl)
        ax.set_xlabel("risky weight y")
        ax.set_title(f"ε = λ = {e:.0%}")
    axs[0].set_ylabel("optimal wealth turnover û (per year)")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Liu–Muhle-Karbe–Weber 2017 Fig. 2 reproduction (μ=8%, σ=16%, γ=5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig2.png", dpi=150)


if __name__ == "__main__":
    run()
