"""第 214b 步：Pochart–Bouchaud 2004 的带手续费 hedged Monte Carlo（研究日志"第 214 步登记"；原文 docs/papers/Pochart_Bouchaud_2004_Min_Local_Expected_Shortfall_Hedging.pdf）。

python -m src.final_pb214 repro            # 复现原文第 4 节表 5–8（BS 市场：σ 20%、μ 5%、r 3%、一年、10 次调仓、K = 110、x0 = 100、2 万条路径）→ p3/final_pb214/repro.csv
python -m src.final_pb214 ours             # 在我们 call 的设定下（每天一步、μ = r、费率万 4.5）解出 φ，跟 BS δ 比 → ours.csv（停的规则见登记）

原文要点（第 2、4 节）：
- 局部财富平衡 ΔW_k = e^ρ C_k(x_k) − C_{k+1}(x_{k+1}) + φ_k(x_k)(x_{k+1} − e^ρ x_k) − β x_k |φ_k − φ_{k−1}|（式 6），C_k(x_k) ≈ C_{k+1}(x_k)；
- 每一步最小化 R*_k = Σ_ℓ (Δ0 − ΔW_ℓ)_+（式 3，q = 1），|φ_k − φ_{k−1}| ≈ ∂φ/∂x·|x_k − x_{k−1}|；
- 对冲函数 φ_k(x) = ½(1 + [tanh|A_k M_k|]^{β_k} sign M_k)，M_k = (x − K e^{−r(T − t_k)})/(σ√(T − t_k))，每步两个参数；
- 价格 C_k = Σ γ_a C_a(x)：20 个分段二次基函数（分段线性 F_a 的积分），断点按路径等分（每段 NMC/(p + 2) 条），最小二乘；
- 优化用一组路径，评价另抽一组路径（"out of sample"）。
原文没写的、我定的（写进结果）：r = 3%（BS 价格 5.293 对上表里的 5.29）；第 0 步不算建仓成本（表 5 BS 的均值只有这样才对得上）；到期不平仓（交割）；优化器用 Nelder–Mead，起点是 tanh 形状对 BS δ 的最小二乘。
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .p3 import OUTD

OUT = OUTD / "final_pb214"


# ─────────────────────────── 基函数（原文第 3.1 节） ───────────────────────────
def _breaks(x, p):
    """自适应断点：每两个相邻断点之间落 NMC/(p + 2) 条路径。返回 p + 1 个断点（p 个基函数各用相邻两个）。"""
    q = np.linspace(0, 1, p + 3)[1:-1]
    return np.quantile(x, q)


def _Cbasis(x, bp):
    """C_a = ∫F_a：F_a 在第 a 个断点以下为 0、第 a + 1 个以上为 1、之间线性；C_a 在第 a 个断点以下为 0。
    另加一列常数（原文没有）：没有常数项时最小二乘保不住均值，每一步的偏差会累积，252 步时价格偏低约 23%（11-18 22:5x 查出）。"""
    lo, hi = bp[:-1][None, :], bp[1:][None, :]
    w = np.maximum(hi - lo, 1e-12)
    xx = x[:, None]
    mid = (np.clip(xx, lo, hi) - lo) ** 2 / (2 * w)
    return np.column_stack([np.ones(len(x)), mid + np.maximum(xx - hi, 0.0)])


class Price:
    """C_k(x) = Σ γ_a C_a(x)（分段二次，断点随这一步的路径定）。到期时就是 (x − K)+。"""
    def __init__(self, K=None, bp=None, g=None):
        self.K, self.bp, self.g = K, bp, g

    def __call__(self, x):
        if self.bp is None:
            return np.maximum(x - self.K, 0.0)
        return _Cbasis(x, self.bp) @ self.g


def phi_tanh(x, A, b, K, r, sig, tau):
    M = (x - K * np.exp(-r * tau)) / (sig * np.sqrt(tau))
    th = np.tanh(np.abs(A * M))
    return 0.5 * (1.0 + th ** b * np.sign(M))


def dphi_tanh(x, A, b, K, r, sig, tau):
    M = (x - K * np.exp(-r * tau)) / (sig * np.sqrt(tau))
    z = np.abs(A * M)
    th = np.maximum(np.tanh(z), 1e-12)
    return 0.5 * b * th ** (b - 1.0) * (1.0 - np.tanh(z) ** 2) * np.abs(A) / (sig * np.sqrt(tau))


def bs_delta(x, K, r, sig, tau):
    d1 = (np.log(x / K) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    return norm.cdf(d1)


def bs_price(x, K, r, sig, tau):
    d1 = (np.log(x / K) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    return x * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d1 - sig * np.sqrt(tau))


def paths(n, N, x0, mu, sig, T, seed):
    rng = np.random.default_rng(seed)
    dt = T / N
    z = rng.standard_normal((n, N))
    lx = np.log(x0) + np.cumsum((mu - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * z, 1)
    return np.column_stack([np.full(n, x0), np.exp(lx)])


def solve(X, K, r, sig, T, beta, D0, p=20, C_init=(1.0, 1.0)):
    """原文第 4 节：从到期往回，每步优化 (A_k, β_k) 使 Σ(Δ0 − ΔW)_+ 最小，再最小二乘求 C_k。返回每步的 (A, b) 和 C_0(x0)。"""
    n, N1 = X.shape
    N = N1 - 1
    dt = T / N
    rho = r * dt
    Cn = Price(K=K)
    pars = [None] * N
    x_prev_guess = C_init
    for k in range(N - 1, -1, -1):
        xk, x1 = X[:, k], X[:, k + 1]
        tau = T - k * dt
        Ck1_xk, Ck1_x1 = Cn(xk), Cn(x1)
        dxk = np.abs(xk - X[:, k - 1]) if k > 0 else np.zeros(n)              # 第 0 步没有 x_{−1}：不算建仓成本（原文表 5 的均值只有这样才对得上）
        def dW(th):
            A, b = th
            ph = phi_tanh(xk, A, b, K, r, sig, tau)
            cost = beta * xk * dxk * dphi_tanh(xk, A, b, K, r, sig, tau)
            return np.exp(rho) * Ck1_xk - Ck1_x1 + ph * (x1 - np.exp(rho) * xk) - cost, ph, cost
        def R(th):
            if th[0] <= 0 or th[1] <= 0.05 or th[1] > 5:
                return 1e12
            return np.maximum(D0 - dW(th)[0], 0.0).sum()
        bd = bs_delta(xk, K, r, sig, tau)                                       # 起点：tanh 形状对 BS δ 的最小二乘（原文没写起点，Nelder–Mead 从远处起会掉进阶梯形的局部最优）
        fit = minimize(lambda th: ((phi_tanh(xk, th[0], th[1], K, r, sig, tau) - bd) ** 2).mean() if th[0] > 0 and th[1] > 0.05 else 1e9,
                       np.array([1.0 / (K * 0.25), 1.0]), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-10, maxiter=2000)).x
        best = None
        for st in (tuple(fit), x_prev_guess, (fit[0] * 0.5, fit[1]), (fit[0] * 2, fit[1])):
            res = minimize(R, np.array(st, float), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=600))
            if best is None or res.fun < best.fun:
                best = res
        A, b = best.x
        pars[k] = (A, b)
        x_prev_guess = (A, b)
        _, ph, cost = dW(best.x)
        y = np.exp(-rho) * (Ck1_x1 - ph * (x1 - np.exp(rho) * xk) + cost)
        if k > 0:
            bp = _breaks(xk, p)
            g, *_ = np.linalg.lstsq(_Cbasis(xk, bp), y, rcond=None)
            Cn = Price(bp=bp, g=g)
        else:
            C0 = float(y.mean())                                     # 第 0 步所有路径从同一个 x0 出发：价格 = 平均
    return pars, C0


def backtest(X, K, r, sig, T, beta, price, hedge):
    """另一组路径上：收 price，每步调到 hedge(k, x)，按真实的 |φ_k − φ_{k−1}| 付 β x 的成本（含建仓），到期付 (x − K)+、不平仓。返回期末财富。"""
    n, N1 = X.shape
    N = N1 - 1
    dt = T / N
    W = np.full(n, price)
    ph_prev = np.zeros(n)
    for k in range(N):
        xk, x1 = X[:, k], X[:, k + 1]
        ph = hedge(k, xk)
        if k > 0:                                                               # 同 solve：不算第 0 步的建仓成本
            W = W - beta * xk * np.abs(ph - ph_prev)
        W = W * np.exp(r * dt) + ph * (x1 - np.exp(r * dt) * xk)
        ph_prev = ph
    return W - np.maximum(X[:, -1] - K, 0.0)


def _stats(W):
    q = lambda a: float(np.quantile(W, a))
    es = lambda a: float(W[W <= np.quantile(W, a)].mean())
    return dict(mean=W.mean(), std=W.std(), VaR01=q(0.001), VaR1=q(0.01), VaR5=q(0.05), ES1=es(0.01), ES5=es(0.05))


def repro(seed_fit=1, seed_test=2, n=20000):
    OUT.mkdir(parents=True, exist_ok=True)
    K, x0, sig, mu, r, T, N = 110.0, 100.0, 0.2, 0.05, 0.03, 1.0, 10
    Xf = paths(n, N, x0, mu, sig, T, seed_fit)
    Xt = paths(n, N, x0, mu, sig, T, seed_test)
    dt = T / N
    paper = {("BS", 0.005): (5.29, -0.41, 2.38), ("BS", 0.01): (5.29, -0.90, 2.45), ("BS", 0.05): (5.29, -4.78, 3.28),
             ("Leland", 0.005): (5.69, 0.10, 2.39), ("Leland", 0.01): (6.08, 0.13, 2.44), ("Leland", 0.05): (9.27, 0.32, 2.98),
             ("Δ0=-1", 0.005): (5.77, 0.00, 2.39), ("Δ0=-1", 0.01): (6.22, -0.04, 2.44), ("Δ0=-1", 0.05): (8.30, -0.26, 3.09),
             ("Δ0=-5", 0.005): (5.63, 0.00, 2.66), ("Δ0=-5", 0.01): (5.99, -0.05, 2.74), ("Δ0=-5", 0.05): (8.44, -0.75, 3.39)}
    rows = []
    for beta in (0.005, 0.01, 0.05):
        sL = sig * np.sqrt(1 + 2 * beta * np.sqrt(2 / np.pi) / (sig * np.sqrt(dt)))     # 原文第 4 节的 Leland 波动
        cases = {"BS": (bs_price(x0, K, r, sig, T), lambda k, x: bs_delta(x, K, r, sig, T - k * dt)),
                 "Leland": (bs_price(x0, K, r, sL, T), lambda k, x, s=sL: bs_delta(x, K, r, s, T - k * dt))}
        for D0 in (-1.0, -5.0):
            pars, C0 = solve(Xf, K, r, sig, T, beta, D0)
            cases[f"Δ0={D0:g}"] = (C0, lambda k, x, pr=pars: phi_tanh(x, pr[k][0], pr[k][1], K, r, sig, T - k * dt))
            for k, (A, b) in enumerate(pars):
                rows_par = dict(beta=beta, D0=D0, k=k, A=A, b=b)
                pd.DataFrame([rows_par]).to_csv(OUT / "repro_pars.csv", mode="a", header=not (OUT / "repro_pars.csv").exists(), index=False)
        for nm, (pr, hg) in cases.items():
            W = backtest(Xt, K, r, sig, T, beta, pr, hg)
            pp = paper[(nm, beta)]
            rows.append(dict(beta=beta, strategy=nm, price=pr, paper_price=pp[0], **_stats(W), paper_mean=pp[1], paper_std=pp[2],
                             price_diff_pct=(pr - pp[0]) / pp[0] * 100, std_diff_pct=(W.std() - pp[2]) / pp[2] * 100))
            print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "repro.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R[["beta", "strategy", "price", "paper_price", "mean", "paper_mean", "std", "paper_std", "price_diff_pct", "std_diff_pct"]].round(3).to_string(index=False))


def ours(n=20000, seed=3):
    """我们 call 的设定：一年、每天一步（252）、K = x0 = 1、r = 2%（config.R）、μ = r（不押方向）、σ ∈ {25%, 40%, 60%}；
    费率 β = 万 4.5（买卖平均）和 β = 0（同一方法不算手续费，用来分开"手续费的作用"和"tanh 形状本身"）；
    Δ0 按一步的尺度换算：原文 x0 = 100、10 步时 −1、−5 → 每天 −1% × √((1/252)/0.1)、−5% × 同 = −0.0020、−0.0100（x0 = 1）。
    停的规则（登记）：平值附近（|ln(x/K') |/(σ√τ) ≤ 2）所有 vol、所有时点 |φ − BS δ| 的最大值 < 0.01 → 退化成 delta，不回测。"""
    from . import config as C
    OUT.mkdir(parents=True, exist_ok=True)
    K, x0, r, T, N = 1.0, 1.0, C.R, 1.0, 252
    lam = 0.5 * (C.FEE_BUY + C.FEE_SELL)
    sc = np.sqrt((1 / 252) / 0.1)
    rows = []
    for sig in (0.25, 0.40, 0.60):
        X = paths(n, N, x0, r, sig, T, seed)
        sols = {}
        for D0 in (-0.01 * sc, -0.05 * sc):
            for beta in (0.0, lam):
                pars, C0 = solve(X, K, r, sig, T, beta, D0)
                sols[(D0, beta)] = pars
                print(f"σ {sig} Δ0 {D0:.4f} β {beta:g} 价格 {C0:.5f}（BS {bs_price(x0, K, r, sig, T):.5f}）", flush=True)
        dt = T / N
        for k in range(0, N, 1):
            tau = T - k * dt
            xs = K * np.exp(-r * tau) * np.exp(np.linspace(-2, 2, 81) * sig * np.sqrt(tau))     # 平值附近 ±2 个标准差
            bd = bs_delta(xs, K, r, sig, tau)
            for D0 in (-0.01 * sc, -0.05 * sc):
                f0 = phi_tanh(xs, *sols[(D0, 0.0)][k], K, r, sig, tau)
                f1 = phi_tanh(xs, *sols[(D0, lam)][k], K, r, sig, tau)
                rows.append(dict(sigma=sig, D0=D0, k=k, max_phi_minus_bs=float(np.abs(f1 - bd).max()), max_cost_effect=float(np.abs(f1 - f0).max()),
                                 max_shape_vs_bs=float(np.abs(f0 - bd).max()), mean_phi_minus_bs=float((f1 - bd).mean())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "ours.csv", index=False, encoding="utf-8-sig")
    g = R.groupby(["sigma", "D0"])[["max_phi_minus_bs", "max_cost_effect", "max_shape_vs_bs"]].agg(["max", "median"])
    g.to_csv(OUT / "ours_summary.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(g.round(4).to_string())
    print("停的规则：所有 vol、所有时点 |φ − BS δ| 最大值 =", round(float(R.max_phi_minus_bs.max()), 4), "（< 0.01 → 退化成 delta，不回测）")
    print("手续费的作用（同一方法 β = 万 4.5 对 β = 0）最大值 =", round(float(R.max_cost_effect.max()), 4))


# ─────────────────────────── 回测（停的规则没过：|φ − BS δ| 最大 0.49，见 ours.csv） ───────────────────────────
SIGS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.85, 1.0)     # call 的 vol 输入 1% ～ 99% 分位 0.18 ～ 0.84
D0S = {"D2": -0.01 * np.sqrt((1 / 252) / 0.1), "D10": -0.05 * np.sqrt((1 / 252) / 0.1)}
BASE = "每日 delta｜收盘"
FAM = "Pochart–Bouchaud（ES + 手续费）"
_PAR = {}


def _solve_one(args):
    sig, key, seed = args
    from . import config as C
    X = paths(20000, 252, 1.0, C.R, sig, 1.0, seed)
    pars, C0 = solve(X, 1.0, C.R, sig, 1.0, 0.5 * (C.FEE_BUY + C.FEE_SELL), D0S[key])
    return sig, key, np.array(pars), C0


def grid(procs=6):
    """在 SIGS × Δ0 上解出每天的 (A_k, b_k)（费率万 4.5，μ = r，每个 σ 一套新路径）→ pb_params.npz。"""
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(sg, k, 100 + i) for i, sg in enumerate(SIGS) for k in D0S]
    out = {}
    with Pool(procs) as pool:
        for sg, k, pr, C0 in pool.imap_unordered(_solve_one, jobs):
            out[f"{k}_{sg:g}"] = pr
            print("σ", sg, k, "价格", round(C0, 5), "BS", round(float(bs_price(1.0, 1.0, 0.02, sg, 1.0)), 5), flush=True)
    np.savez(OUT / "pb_params.npz", **out)


def pb_phi(key, vol, day, x):
    """逐点 φ：day 取整，σ 在 SIGS 上线性插值（每档用自己的参数和 M），超出范围截断。"""
    from . import config as C
    if not _PAR:
        z = np.load(OUT / "pb_params.npz")
        _PAR.update({k: z[k] for k in z.files})
    sg = np.array(SIGS)
    v = np.clip(vol, sg[0], sg[-1])
    j = np.clip(np.searchsorted(sg, v) - 1, 0, len(sg) - 2)
    w = (v - sg[j]) / (sg[j + 1] - sg[j])
    k = np.clip(np.rint(day).astype(np.int64), 0, 251)
    tau = np.maximum(C.CALL_T - k / C.DAYS, 1.0 / C.DAYS)
    out = np.zeros(len(x))
    for jj in np.unique(j):
        m = j == jj
        for side, ww in ((jj, 1 - w[m]), (jj + 1, w[m])):
            P = _PAR[f"{key}_{sg[side]:g}"]
            out[m] += ww * phi_tanh(x[m], P[k[m], 0], P[k[m], 1], C.CALL_K, C.R, sg[side], tau[m])
    return out


def pb_pts(prod, vol, day, x, k, dt):
    """替换 final_intraday178.leland_pts：中心移动 = 截过的 φ − 截过的 BS δ（同 Leland 那一类的执行：每个检查点调到中心）。"""
    from . import config as C
    from . import final_intraday178 as FIL
    assert prod == "call"
    d0 = FIL.delta_pts(prod, vol, day, x, None, None)
    return np.clip(pb_phi(k, vol, day, x), -C.DELTA_CAP, C.DELTA_CAP) - np.clip(d0, -C.DELTA_CAP, C.DELTA_CAP)


def hedgers():
    out = {BASE: dict(family="基准", base="每日 delta", version="收盘", kind="daily", prm={})}
    for key, d0 in D0S.items():
        for v in ("收盘", "盘中"):
            out[f"{FAM} Δ0={d0:.4f}｜{v}"] = dict(family=FAM, base=f"{FAM} Δ0={d0:.4f}", version=v, kind="leland", prm=dict(k=key, dt=0.0))
    return out


EVAL = OUT / "eval"
_ORIG = {}


class _Patched:
    def __init__(self, H):
        self.H = H

    def __enter__(self):
        from . import final_intraday178 as FIL
        assert not FIL.SPREAD, "要 S178_SPREAD=0（第 178b 步的口径）"
        _ORIG.update(leland_pts=FIL.leland_pts, hedgers=FIL.hedgers, OUT=FIL.OUT)
        FIL.leland_pts, FIL.hedgers, FIL.OUT = pb_pts, (lambda: self.H), EVAL
        EVAL.mkdir(parents=True, exist_ok=True)
        return FIL

    def __exit__(self, *a):
        from . import final_intraday178 as FIL
        FIL.leland_pts, FIL.hedgers, FIL.OUT = (_ORIG[k] for k in ("leland_pts", "hedgers", "OUT"))


def evaluate(part):
    with _Patched(hedgers()) as FIL:
        return FIL.evaluate("call", part, only=[FAM, "每日 delta"])


def summarize():
    """早期样本每个版本选 Δ0（得分最高），2021 年以后四组判定、711 只三组合起来、涨跌拆开（同 final_lasso214.summarize）；另报 711 只存续日上 φ − δ 的平均。"""
    import torch
    from . import final_core as FC
    from . import final_eval as FE
    from . import final_intraday176 as FI
    H = hedgers()
    sc = lambda x: x.mean() - FE.C_SD * x.std()
    with _Patched(H) as FIL:
        E = FIL._pooled("call", "early")
        P711 = FIL._pooled("call", "late", sel=lambda m: m["sample"].astype(str) == "711")
        late_sets = FIL.SETS["call"]["late"]
        dev = []
        for name in late_sets:
            D = FIL.load("call", name, "late")
            B, Z = D["B"], D["Z"]
            m = (B["mask"].numpy() > 0) & ((D["meta"]["sample"].astype(str) == "711").values[:, None])
            i, t = np.where(m)
            x = B["S"].numpy().astype(np.float64)[i, t] / Z["s0"][i, t]
            dev.append({key: pb_pts("call", Z["vol"][i, t], Z["day"][i, t], x, key, 0.0) for key in D0S})
            del D
    rows = []
    for h, spec in H.items():
        if h == BASE or h not in E:
            continue
        x = E[h]
        rows.append(dict(rule=h, version=spec["version"], key=spec["prm"]["k"], n_early=len(x), score_early=sc(x), d_score_early=sc(x) - sc(E[BASE]),
                         mean_phi_minus_delta_711_pct=float(np.concatenate([d_[spec["prm"]["k"]] for d_ in dev]).mean() * 100)))
    S_ = pd.DataFrame(rows)
    S_["selected"] = False
    for _, g in S_.groupby("version"):
        S_.loc[g.score_early.idxmax(), "selected"] = True
    S_.to_csv(OUT / "select_call.csv", index=False, encoding="utf-8-sig")
    T = pd.read_csv(EVAL / "table_call_late.csv", dtype={"sample": str})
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
        J.append(dict(rule=h, version=r0.version, selected=bool(r0.selected), d_score=fmt(ds), d_mean=fmt((x["mean"] - b["mean"]).values), d_sd=fmt((x.sd - b.sd).values),
                      cost=fmt(x.cost.values), cost_base=fmt(b.cost.values), slope=fmt(x.slope.values), slope_base=fmt(b.slope.values),
                      crit1_score=bool((ds > 0).all()), crit2_direction=bool((x.slope.abs().values <= b.slope.abs().values).all()),
                      d_mean_711=p.mean() - pb.mean(), d_sd_711=p.std() - pb.std(), d_score_711=sc(p) - sc(pb), d_cvar5_711=FC.cvar(p) - FC.cvar(pb)))
    J = pd.DataFrame(J)
    J["both"] = J.crit1_score & J.crit2_direction
    J.to_csv(OUT / "judge_call.csv", index=False, encoding="utf-8-sig")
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
        for hf, sel in (("上涨", own711 > 0), ("下跌", own711 <= 0)):
            x, b0 = P711[h][sel], pb[sel]
            UD.append(dict(rule=h, half=hf, n=int(sel.sum()), d_mean=(x - b0).mean(), d_sd=x.std() - b0.std(), d_cvar5=FC.cvar(x) - FC.cvar(b0)))
    pd.DataFrame(UD).to_csv(OUT / "updown_call.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(S_.round(2).to_string(index=False))
    print(J[["rule", "selected", "d_score", "d_score_711", "d_mean_711", "d_sd_711", "crit1_score", "crit2_direction"]].round(1).to_string(index=False))
    print(pd.DataFrame(UD).round(1).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        grid(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "eval":
        evaluate(sys.argv[2])
    elif cmd == "summary":
        summarize()
    else:
        {"repro": repro, "ours": ours}[cmd]()
