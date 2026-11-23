"""带教参考思路 1（续）："不对冲 h 天"到底赚还是亏、尾部多大 —— 卖出 call（short γ）和卖出雪球（主要是 long γ）。

从每日对冲的状态出发：第 t 天收盘本该调仓，改成从 t 到 t+h−1 都不调（一直拿着 t−1 日收盘的持仓），第 t+h 天收盘一次调回每日对冲的持仓。
和每日对冲比（同一份合约、同一段时间）：
  省下的手续费 S_h = 每日对冲在 t … t+h 的手续费 − 第 t+h 天那一笔的手续费；
  敞口损益   X_h = Σ_{j=0}^{h−1} (拿着的持仓 − 每日对冲的持仓)_{t+j} × (S_{t+j+1} − S_{t+j})；
  资金成本   F_h = −r·dt·Σ (同上的持仓差) × S_{t+j}；
  合计 = S_h + X_h + F_h（bp，名义本金为 1）。
每个交易日都当一次起点（h = 1…7），跨过续作日（雪球敲出 / 到期后续作）的事件不计。
按起点状态分组：
  gamma 方向（long / short，按 t−1 日持仓的 gamma）；
  gamma 大小 = 一天 1σ 涨跌对应的 gamma 损益 ½|Γ|·S²·σ²：< 2bp、2–4bp、4–8bp、> 8bp（卖出 call 的中位数约 3bp，雪球 long γ 约 9bp）；
  t 日是哪类日子：涨跌停 / 大涨大跌 > 2σ / 收盘位置 > 0.8（强收日）/ 其他。
容忍天数：单次"不调 h 天"的 5% 分位亏损不超过风险预算 B（5 / 10 / 25 / 50bp）的最大 h（从 1 天起连续满足）；
另给每个窗口各算一遍后的最差年份。和 src/skip_days.py 的区别：用实际分位数而不是正态近似，样本是 711 只、逐年。

python -m src.tplus_skip
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init
from .call_check_size import _features
from .call_compare import _windows

H = 7
OUTD = G.OUT / "tplus"
WINS = ["2016", "2017"] + [str(y) for y in range(2018, 2026)] + ["last1y"]
W18 = WINS[2:]
STS = ["call", "snowball"]
GB = ["Γ 损益 <2bp", "2–4bp", "4–8bp", ">8bp"]
CATS = ["涨跌停", "大涨大跌 >2σ", "收盘位置 >0.8", "其他日子"]
BUDGETS = (5, 10, 25, 50)
DT = 1.0 / C.DAYS


def _pack(st, w, h, gs, gb, cat):
    return (st << 12) | (w << 8) | (h << 5) | (gs << 4) | (gb << 2) | cat


def unpack(code):
    code = np.asarray(code, np.int32)
    f = lambda v: v.astype(np.int8)                                      # 两千多万个事件，用 int8 省内存
    return dict(st=f((code >> 12) & 1), w=f((code >> 8) & 15), h=f((code >> 5) & 7), gs=f((code >> 4) & 1),
                gb=f((code >> 2) & 3), cat=f(code & 3))


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    r, z, al, ok, zb, sg = _features(code, close, amount)
    lim = P._limit_dir(code, r.fillna(0.0)) != 0
    cat_all = pd.Series(np.select([lim, (np.abs(z) > 2) & ~lim, ok & (al > 0.8)], [0, 1, 2], 3), index=close.index)
    tot, codes, sums = [], [], []
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w not in WINS:
            continue
        if w in ("2016", "2017"):
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        wi = WINS.index(w)
        cat = cat_all.reindex(widx).fillna(3).astype(int).values
        for si, st in enumerate(STS):
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            a = run_rule(p, Rule("daily"), C.COST_BASE)
            q, cost, S = a.q.values, a.cost.values, p.S.values
            gc, sdd, roll = p.gamma_cash.values, p.sd_daily.values, p.roll.values.astype(bool)
            n = len(p)
            ccost = np.r_[0.0, np.cumsum(cost)]
            croll = np.r_[0, np.cumsum(roll)]
            gpnl = 0.5 * np.abs(gc) * S ** 2 * sdd ** 2 * 1e4
            for h in range(1, H + 1):
                t = np.arange(1, n - h)
                t = t[(croll[t + h + 1] - croll[t]) == 0]             # t … t+h 内没有续作
                hold = q[t - 1]
                X = np.zeros(len(t))
                Fd = np.zeros(len(t))
                for j in range(h):
                    d = hold - q[t + j]
                    X += d * (S[t + j + 1] - S[t + j])
                    Fd += -C.R * DT * d * S[t + j]
                dq = q[t + h] - hold
                fee_skip = np.abs(dq) * S[t + h] * np.where(dq > 0, C.FEE_BUY, C.FEE_SELL)
                Sv = (ccost[t + h + 1] - ccost[t]) - fee_skip
                total = (Sv + X + Fd) * 1e4
                gs = (gc[t - 1] > 0).astype(int)                       # 1 = long γ
                gb = np.digitize(gpnl[t - 1], [2.0, 4.0, 8.0])
                cd = _pack(si, wi, h, gs, gb, cat[t])
                tot.append(total.astype(np.float32))
                codes.append(cd.astype(np.int16))
                sums.append(pd.DataFrame(dict(code=cd, S=Sv * 1e4, X=X * 1e4, F=Fd * 1e4, tot=total)).groupby("code").agg(
                    n=("tot", "size"), S=("S", "sum"), X=("X", "sum"), F=("F", "sum"), tot=("tot", "sum")).reset_index())
    if not tot:
        return None
    s = pd.concat(sums).groupby("code", as_index=False).sum()
    return np.concatenate(tot), np.concatenate(codes), s


def tables(tot, codes, sums):
    key = pd.DataFrame(unpack(codes.astype(np.int32)))
    key["tot"] = tot
    meta = pd.DataFrame(unpack(sums.code.values)).join(sums.drop(columns="code"))
    lab = dict(st=dict(enumerate(STS)), gs={0: "short γ", 1: "long γ"}, gb=dict(enumerate(GB)), cat=dict(enumerate(CATS)),
               w=dict(enumerate(WINS)))

    def q(v, p):
        return float(np.percentile(v, p)) if len(v) else np.nan

    rows = []
    groups = [("全部", []), ("按 gamma 大小", ["gb"]), ("按日子类型", ["cat"]), ("gamma 大小 × 日子类型", ["gb", "cat"])]
    for per, ws in (("2018 以后", [WINS.index(w) for w in W18]), ("2016–2017", [0, 1])):
        kk = key[key.w.isin(ws)]
        mm = meta[meta.w.isin(ws)]
        for gname, by in groups:
            for kv, g in kk.groupby(["st", "gs", "h"] + by):
                kv = dict(zip(["st", "gs", "h"] + by, kv if isinstance(kv, tuple) else (kv,)))
                sel = np.ones(len(mm), bool)
                for c, v in kv.items():
                    sel &= (mm[c] == v).values
                m = mm[sel].sum(numeric_only=True)
                v = g.tot.values
                rec = dict(period=per, grouping=gname, **{c: lab[c][v_] if c in lab else v_ for c, v_ in kv.items()},
                           n=len(v), mean=v.mean(), S=m.S / m.n, X=m.X / m.n, F=m.F / m.n, sd=v.std(),
                           p1=q(v, 1), p5=q(v, 5), p50=q(v, 50), p95=q(v, 95), share_pos=float((v > 0).mean()))
                rows.append(rec)
    ev = pd.DataFrame(rows)
    # 容忍天数：5% 分位亏损不超过 B 的最大 h（从 1 天起连续满足）；最差年份 = 逐窗口各算、取最小
    tol = []
    for gname, by in groups:
        for kv, g in key[key.w.isin([WINS.index(w) for w in W18])].groupby(["st", "gs"] + by):
            kv = dict(zip(["st", "gs"] + by, kv if isinstance(kv, tuple) else (kv,)))
            p5 = g.groupby("h").tot.apply(lambda v: np.percentile(v, 5))
            p5w = g.groupby(["w", "h"]).tot.agg(lambda v: np.percentile(v, 5) if len(v) >= 200 else np.nan).unstack("h")
            rec = dict(grouping=gname, **{c: lab[c][v_] for c, v_ in kv.items()}, n1=int((g.h == 1).sum()))
            for B in BUDGETS:
                k = 0
                for h in range(1, H + 1):
                    if p5.get(h, -np.inf) >= -B:
                        k = h
                    else:
                        break
                kw = []
                for wv, row in p5w.iterrows():
                    kk_ = 0
                    for h in range(1, H + 1):
                        if np.isfinite(row.get(h, np.nan)) and row[h] >= -B:
                            kk_ = h
                        else:
                            break
                    kw.append(kk_)
                rec[f"天数_B{B}"] = k
                rec[f"最差年份_B{B}"] = min(kw) if kw else np.nan
            tol.append(rec)
    return ev, pd.DataFrame(tol)


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    codes_ = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    tots, cds, sms = [], [], []
    with Pool(12, initializer=_init) as pool:
        for res in pool.imap_unordered(process, codes_, chunksize=4):
            if res is None:
                continue
            t, c, s = res
            tots.append(t)
            cds.append(c)
            sms.append(s)
    tot, codes = np.concatenate(tots), np.concatenate(cds)
    sums = pd.concat(sms).groupby("code", as_index=False).sum()
    np.save(OUTD / "skip_tot.npy", tot)
    np.save(OUTD / "skip_codes.npy", codes)
    sums.to_csv(OUTD / "skip_sums.csv", index=False)
    ev, tol = tables(tot, codes, sums)
    ev.to_csv(OUTD / "skip_events.csv", index=False)
    tol.to_csv(OUTD / "skip_tolerance.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    e = ev[(ev.period == "2018 以后") & (ev.grouping == "全部")]
    print(e[["st", "gs", "h", "n", "mean", "S", "X", "sd", "p5", "p1", "share_pos"]].round(2).to_string())
    print(tol.to_string())
