"""复现 Zakamouline (2005) 第 5 节的模拟，核对近似公式（式 20–22）实现得对不对（2026-11-02）。

设定同论文：卖出 1 年期平值欧式 call，S = K = 100，σ = 25%，μ = r = 5%，比例成本 λ = 1%，每年 250 步，期初收 BS 价并建仓。
策略：Zakamouline 近似解（带宽 H_w + H_0，中心用调整后的波动率 σ_m）、Whalley–Wilmott、BS 定期对冲（每 1/2/5/10 步）。
复制误差 = 期末组合价值 − 行权支付（期末不再计平仓成本，所有策略相同）。每个参数 2 万条路径，同一组随机数。
论文结论：同样的标准差下，近似解的平均复制误差最高（最省），WW 次之，BS 定期最差。

python -m src.zak_sim
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

S0 = K = 100.0
SIG, MU, R, LAM, T, N = 0.25, 0.05, 0.05, 0.01, 1.0, 250


def d1(S, tau, sig):
    return (np.log(S / K) + (R + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))


def bs_call(S, tau, sig):
    a = d1(S, tau, sig)
    return S * norm.cdf(a) - K * np.exp(-R * tau) * norm.cdf(a - sig * np.sqrt(tau))


def zak(S, tau, gam, lam=LAM, sig=SIG):
    """返回（中心 delta，半宽）。式 (20)–(22)。"""
    g = norm.pdf(d1(S, tau, sig)) / (S * sig * np.sqrt(tau))
    h0 = lam / (gam * S * sig ** 2 * tau)
    hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (g / gam) ** 0.5
    hs = 6.85 * lam ** 0.78 / sig ** 0.25 * (gam * S ** 2 * g) ** 0.15
    sm = sig * np.sqrt(1 + hs)
    return norm.cdf(d1(S, tau, sm)), hw + h0


def ww(S, tau, gam, lam=LAM, sig=SIG):
    g = norm.pdf(d1(S, tau, sig)) / (S * sig * np.sqrt(tau))
    return norm.cdf(d1(S, tau, sig)), (1.5 * np.exp(-R * tau) * lam * S * g ** 2 / gam) ** (1 / 3)


def simulate(kind, par, Z):
    dt = T / N
    n = Z.shape[0]
    S = np.full(n, S0)
    cash = np.full(n, bs_call(S0, T, SIG))
    pos = np.zeros(n)
    for i in range(N):
        tau = T - i * dt
        if kind == "bs":
            tgt = norm.cdf(d1(S, tau, SIG))
            new = tgt if i % par == 0 else pos
        else:
            c, h = (zak if kind == "zak" else ww)(S, tau, par)
            new = np.where(i == 0, c, np.clip(pos, c - h, c + h))
        cash -= (new - pos) * S + LAM * np.abs(new - pos) * S
        pos = new
        cash *= np.exp(R * dt)
        S = S * np.exp((MU - 0.5 * SIG ** 2) * dt + SIG * np.sqrt(dt) * Z[:, i])
    err = cash + pos * S - np.maximum(S - K, 0.0)
    return err.mean(), err.std(), -np.quantile(err, 0.05)


def main():
    rng = np.random.default_rng(7)
    Z = rng.standard_normal((20000, N))
    rows = []
    for g in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 50):
        for kind in ("zak", "ww"):
            m, s, v = simulate(kind, g, Z)
            rows.append(dict(strategy=kind, param=g, mean=m, sd=s, var95=v))
    for k in (1, 2, 5, 10):
        m, s, v = simulate("bs", k, Z)
        rows.append(dict(strategy="bs", param=k, mean=m, sd=s, var95=v))
    d = pd.DataFrame(rows)
    print("BS 期初价", round(bs_call(S0, T, SIG), 2))
    print(d.round(3).to_string(index=False))
    # 同标准差下比平均（在每条曲线上按标准差线性插值）
    for sd0 in (1.5, 2.0, 2.5, 3.0):
        out = {}
        for kind, h in d.groupby("strategy"):
            h = h.sort_values("sd")
            out[kind] = np.interp(sd0, h.sd, h["mean"], left=np.nan, right=np.nan)
        print(f"标准差 {sd0}：平均复制误差", {k: round(v, 3) for k, v in out.items()})
    return d


if __name__ == "__main__":
    main()
