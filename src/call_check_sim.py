"""检验 2：用模拟的随机游走价格跑同一个回测引擎，检查引擎和结论。

模拟：每份合约一条几何布朗运动（年化 σ 在 30%–60% 均匀抽，漂移 = r = 2%），每天 48 个日内步，取日内最高 / 最低 / 收盘。
先模拟 300 天给 HV 预热，再模拟 242 天作为合约年；定价、对冲、手续费、期权费利息都和真实数据回测完全一样（同一个 option_path / run_rule）。
收盘位置条件只保留能在模拟里定义的部分：收盘位置 > 0.8 且 |涨跌| ≤ 2σ（没有成交额、涨跌停）。
共 6399 份合约-年（与真实数据 2018 以后 9 个窗口的份数相同），分成 9 组当作 9 个"窗口"。

理论预期（价格是随机游走、没有自相关）：
  - 每日对冲的平均损益 ≈ −手续费（定价 vol ≈ 实际 vol，没有波动率溢价）；手续费 ≈ Leland 公式估的量级。
  - 少调仓的规则：留着的净 delta 平均不赚不亏，多赚 ≈ 省下的手续费 > 0，代价是风险变大；WW 带宽在"手续费–对冲误差"前沿上最省。
  - 最终规则：收盘位置对第二天没有预测力，多赚 ≈ 省下的手续费（约 +3），敞口部分 ≈ 0。
真实数据上若和这些不同，差别只能来自真实价格的性质。

python -m src.call_check_sim
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from .band_econ import _init
from .call_compare import STRATS, OUT

KEEP = ["每日对冲", "每 2 天", "每 5 天", "每 20 天", "固定带宽 2%", "固定带宽 5%", "固定带宽 20%", "WW γ3", "WW γ30", "WW γ1000",
        "部分调整 50%", "第一版：WW γ30 + 上限 5%", "最终规则"]
RULES = [(f, n, r) for f, n, r in STRATS if n in KEEP]
N_CONTRACT, N_GROUP, N_WARM, N_WIN, N_SUB = 6399, 9, 300, 242, 48
OUTD = OUT / "checks"
IDX = pd.bdate_range("2016-01-04", periods=N_WARM + N_WIN)


def simulate(i):
    rng = np.random.default_rng(20261031 + i)
    sig = rng.uniform(0.30, 0.60)
    n = N_WARM + N_WIN
    dt = 1.0 / C.DAYS / N_SUB
    inc = (C.R - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * rng.standard_normal((n, N_SUB))
    path = np.cumsum(inc, axis=1)                                  # 当天相对昨收的对数价格
    day_ret = path[:, -1]
    lvl = np.r_[0.0, np.cumsum(day_ret)[:-1]]                     # 昨收的对数价格
    close = np.exp(lvl + day_ret)
    hi = np.exp(lvl + np.maximum(path.max(axis=1), 0.0))
    lo = np.exp(lvl + np.minimum(path.min(axis=1), 0.0))
    return sig, pd.Series(close, index=IDX), hi, lo


def process(i):
    sig, close, hi, lo = simulate(i)
    vol = blended_hv(close)
    widx = close.index[N_WARM:]
    r = np.log(close).diff()
    sd = (vol / np.sqrt(C.DAYS)).shift(1)
    clv = np.where(hi > lo, (close.values - lo) / np.where(hi > lo, hi - lo, 1.0), np.nan)
    sg = np.sign(r.fillna(0.0).values)
    al = np.where(sg > 0, clv, 1 - clv)
    dv = np.where((al > 0.8) & ((r / sd).abs().values <= 2) & (sg != 0), -sg, 0.0)
    p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
    p["dir"] = pd.Series(dv, index=close.index).reindex(widx).values
    S = p.S.values
    prem_int = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
    a = run_rule(p, RULES[0][2], C.COST_BASE)
    nxt = np.r_[np.diff(S), 0.0]
    after = np.r_[False, p["dir"].values[:-1] != 0]
    out = []
    for fam, name, rule in RULES:
        b = a if name == "每日对冲" else run_rule(p, rule, C.COST_BASE)
        pnl = b.pnl.values + prem_int
        nd = b.q.values - p.q_target.values
        ndl = np.r_[0.0, nd[:-1]]
        e = ndl * np.r_[0.0, np.diff(S)]
        out.append(dict(contract=i, group=i % N_GROUP, sigma=sig, rule=name, family=fam,
                        pnl=pnl.sum() * 1e4, dpnl=(b.pnl.sum() - a.pnl.sum()) * 1e4, cost=b.cost.sum() * 1e4,
                        saved=(a.cost.sum() - b.cost.sum()) * 1e4, exposure=e.sum() * 1e4,
                        exposure_after_strong=e[after].sum() * 1e4,
                        funding=-C.R / C.DAYS * float((ndl * np.r_[0.0, S[:-1]]).sum()) * 1e4,
                        n_trades=int(b.traded.sum()), err_ann=float(pnl.std(ddof=1)) * np.sqrt(len(pnl)) * 1e4,
                        strong_days=int((p["dir"].values != 0).sum()), realized=float(r.loc[widx].std() * np.sqrt(C.DAYS)),
                        priced=float(p.vol.mean())))
    return out


def summarize(d):
    base = d[d.rule == "每日对冲"].set_index("contract")
    rows = []
    for name in KEEP:
        h = d[d.rule == name].set_index("contract")
        g = h.groupby("group").dpnl.mean()
        tail = lambda x: np.sort(x)[: int(round(len(x) * 0.05))].mean()
        rows.append(dict(rule=name, dpnl=h.dpnl.mean(), win_pos=int((g > 0).sum()), worst=g.min(), saved=h.saved.mean(),
                         exposure=h.exposure.mean(), exposure_t=h.exposure.mean() / (h.exposure.std(ddof=1) / np.sqrt(len(h))),
                         funding=h.funding.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(), err_ann=h.err_ann.mean(),
                         d_sd=h.pnl.std(ddof=1) - base.pnl.std(ddof=1), d_cvar5=tail(h.pnl.values) - tail(base.pnl.values),
                         share_neg=float((h.dpnl < -1e-9).mean()), mean_pnl=h.pnl.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    with Pool(12, initializer=_init) as pool:
        rows = [r for rr in pool.imap_unordered(process, range(N_CONTRACT), chunksize=16) for r in rr]
    d = pd.DataFrame(rows)
    d.to_csv(OUTD / "sim_contracts.csv", index=False)
    s = summarize(d)
    s.to_csv(OUTD / "sim_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(2).to_string())
    b = d[d.rule == "每日对冲"]
    print("每日对冲：平均损益", round(b.pnl.mean(), 1), "手续费", round(b.cost.mean(), 1), "| 实际 vol", round(b.realized.mean(), 3),
          "定价 vol", round(b.priced.mean(), 3), "| 强收日/年", round(b.strong_days.mean(), 1))
    f = d[d.rule == "最终规则"]
    print("最终规则：强收次日的敞口损益", round(f.exposure_after_strong.mean(), 2), "±", round(f.exposure_after_strong.std(ddof=1) / np.sqrt(len(f)), 2))
