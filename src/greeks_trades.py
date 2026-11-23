"""研究方法第五节第 1 步：每日对冲的调仓量从哪来。

每天目标 delta 的变化拆成（默认顺序 价格 → 时间 → vol；另做 vol → 时间 → 价格 作对照）：
  价格：δ(σ_{t−1}, d_{t−1}, x_t) − δ(σ_{t−1}, d_{t−1}, x_{t−1})    ≈ gamma·Δx
  时间：δ(σ_{t−1}, d_t, x_t) − δ(σ_{t−1}, d_{t−1}, x_t)             ≈ charm（= ∂θ/∂x）
  vol： δ(σ_t, d_t, x_t) − δ(σ_{t−1}, d_t, x_t)                      ≈ vanna·Δσ（= ∂vega/∂x）
  敲入：当天敲入时 post 表与 pre 表的差
  续作：敲出 / 到期当天，新合约目标 − 昨日目标；第 0 天建仓单列
  cap：2 倍 delta cap 截断带来的差（= 实际目标变化 − 以上各项）
换算成对冲股数（−side·δ/S0），乘当日 S 得成交名义本金。卖出雪球、卖出 call，每日对冲，711 只 × 9 个窗口，只有手续费。
每一块还算 5 天、20 天的"抵消后剩下的比例" = Σ_块 |块内求和| / Σ|逐日|：越低越是来回抖、等几天能互相抵掉；越接近 1 越是单向漂移，等也只是推迟。

python -m src.greeks_trades
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path, windows, MAT_DAY
from .data import blended_hv
from .pricing import bs_call_greeks
from . import stock_pipeline as P
from . import grid711 as G

OUT = G.OUT
SIDE = -1
PARTS = ["价格", "时间", "vol", "敲入", "续作", "cap", "建仓"]
HORIZONS = (5, 20)


def delta_fn(structure, tab, cp):
    if structure == "snowball":
        return lambda ki, sig, d, x: tab.lookup(f"{'post' if ki else 'pre'}_delta", sig, d, x, cp)
    return lambda ki, sig, d, x: float(bs_call_greeks(x, max(C.CALL_T - d / C.DAYS, 1e-6), sig)[1])


def split(p, structure, tab, reverse=False):
    """逐日把目标股数的变化拆成各块（股数），返回 DataFrame（index 与 p 相同）。"""
    n = len(p)
    out = {k: np.zeros(n) for k in PARTS}
    qt = p.q_target.values
    S, sig, d, ki, s0, x, cp, roll = (p[c].values for c in ("S", "vol", "d", "ki", "s0", "x", "coupon", "roll"))
    out["建仓"][0] = qt[0]
    for t in range(1, n):
        dq = qt[t] - qt[t - 1]
        if roll[t]:
            out["续作"][t] = dq
            continue
        f = delta_fn(structure, tab, cp[t])
        k0, x0, x1 = bool(ki[t - 1]), x[t - 1], S[t] / s0[t]
        a0 = p.delta_x.values[t - 1]
        if reverse:      # vol → 时间 → 价格
            a1 = f(k0, sig[t], d[t - 1], x0)
            a2 = f(k0, sig[t], d[t], x0)
            a3 = f(k0, sig[t], d[t], x1)
            parts = dict(vol=a1 - a0, 时间=a2 - a1, 价格=a3 - a2)
        else:            # 价格 → 时间 → vol
            a1 = f(k0, sig[t - 1], d[t - 1], x1)
            a2 = f(k0, sig[t - 1], d[t], x1)
            a3 = f(k0, sig[t], d[t], x1)
            parts = dict(价格=a1 - a0, 时间=a2 - a1, vol=a3 - a2)
        a4 = f(bool(ki[t]), sig[t], d[t], x1)
        parts["敲入"] = a4 - a3
        tot = 0.0
        for k, v in parts.items():
            out[k][t] = -SIDE * v / s0[t]
            tot += out[k][t]
        out["cap"][t] = dq - tot
    return pd.DataFrame(out, index=p.index)


def fee(notional):
    return np.where(notional > 0, notional * C.FEE_BUY, -notional * C.FEE_SELL)


def stats(parts, S, rng=None, draws=5):
    """每块：换手（Σ|成交名义本金|）、单独成交的手续费、5 / 20 天抵消后剩下的比例（bp 名义本金）。
    对照（价格那一块）：每天的大小不变、正负号随机翻转（去掉自相关，保留大小随时间的变化），抵消后剩下的平均。"""
    rec = {}
    if rng is not None:
        v = parts["价格"].values * S
        for h in HORIZONS:
            idx = np.arange(0, len(v), h)
            rec[f"留存{h}_价格_翻号"] = np.mean([np.abs(np.add.reduceat(v * rng.choice([-1.0, 1.0], len(v)), idx)).sum()
                                             for _ in range(draws)]) * 1e4
    tot = parts.sum(axis=1).values * S
    rec["换手_合计"] = np.abs(tot).sum() * 1e4
    rec["手续费_合计"] = fee(tot).sum() * 1e4
    for k in PARTS:
        v = parts[k].values * S
        rec[f"换手_{k}"] = np.abs(v).sum() * 1e4
        rec[f"手续费_{k}"] = fee(v).sum() * 1e4
        for h in HORIZONS:
            blocks = np.add.reduceat(v, np.arange(0, len(v), h))
            rec[f"留存{h}_{k}"] = np.abs(blocks).sum() * 1e4
    for h in HORIZONS:
        blocks = np.add.reduceat(tot, np.arange(0, len(tot), h))
        rec[f"留存{h}_合计"] = np.abs(blocks).sum() * 1e4
    return rec


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    out = []
    rng = np.random.default_rng(int(code))
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for structure in ("snowball", "call"):
            p = option_path(structure, SIDE, close.loc[widx], vol.loc[widx], P._G["tables"])
            res = run_rule(p, Rule("daily"), C.COST_BASE)
            S = p.S.values
            for order, rev in (("默认", False), ("反序", True)):
                parts = split(p, structure, P._G["tables"]["snowball"], reverse=rev)
                rec = dict(code=code, window=w, structure=structure, order=order,
                           **stats(parts, S, rng if order == "默认" else None))
                rec["引擎手续费"] = res.cost.sum() * 1e4
                rec["加总误差"] = float(np.abs(parts.sum(axis=1).values - np.diff(np.r_[0.0, res.q.values])).max())
                out.append(rec)
    return out


def report(order="默认"):
    """汇总：每块的换手（% 名义本金）与单独成交的手续费（bp），5 / 20 天抵消后剩下的比例；全样本和逐年。"""
    d = pd.read_csv(OUT / "greeks_trades.csv", dtype={"code": str})
    d = d[d.order == order]
    rows = []
    for (st, w), h in list(d.groupby(["structure", "window"])) + [((st, "全部"), h) for st, h in d.groupby("structure")]:
        rec = dict(structure=st, window=w, n=len(h), 手续费=h["手续费_合计"].mean(), 换手=h["换手_合计"].mean() / 100)
        for k in PARTS:
            rec[f"换手_{k}"] = h[f"换手_{k}"].mean() / 100
            rec[f"手续费_{k}"] = h[f"手续费_{k}"].mean()
            for hz in HORIZONS:
                rec[f"留存{hz}_{k}"] = h[f"留存{hz}_{k}"].sum() / h[f"换手_{k}"].sum() if h[f"换手_{k}"].sum() > 0 else np.nan
        for hz in HORIZONS:
            rec[f"留存{hz}_合计"] = h[f"留存{hz}_合计"].sum() / h["换手_合计"].sum()
            if f"留存{hz}_价格_翻号" in h and h[f"留存{hz}_价格_翻号"].notna().any():
                rec[f"留存{hz}_价格_翻号"] = h[f"留存{hz}_价格_翻号"].sum() / h["换手_价格"].sum()
        rows.append(rec)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / f"greeks_trades_summary{'' if order == '默认' else '_rev'}.csv", index=False)
    return o


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    if sys.argv[1:] == ["report"]:
        for od in ("默认", "反序"):
            o = report(od)
            print(f"== 拆分顺序：{od}")
            print(o.set_index(["structure", "window"]).round(2).T.to_string())
        raise SystemExit
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=4):
            rows += r
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "greeks_trades.csv", index=False)
    print("加总误差 max", d["加总误差"].max(), "| 手续费差 max", (d["手续费_合计"] - d["引擎手续费"]).abs().max())
    cols = [c for c in d.columns if c.startswith(("换手_", "手续费_", "留存"))]
    print(d.groupby(["structure", "order"])[cols].mean().T.round(1).to_string())
