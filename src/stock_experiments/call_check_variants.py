"""检验 3、4、6：卖出 call 最终规则的几种变体，一次跑完（711 只，1 月起息，2016–2025 + 近 1 年）。

3. 执行时的判断误差：实盘要在收盘前几分钟判断，那时的价格和最终收盘价有差别。只用日线时，用"判断价 = 收盘价 × exp(ε)"模拟，
   ε ~ N(0, (s × 日波动)²)，s = 0.1 / 0.2 / 0.3 / 0.5；判断价夹在当天最高最低之间，收盘位置、当天涨跌方向、|涨跌| ≤ 2σ 都按判断价重算，
   成交仍按真实收盘价。每档抽 5 次。成交额、涨跌停用真实值。这个模型没有反映"收盘集合竞价本身带来的那一下价格压力"（那需要盘中数据）。
4. 上涨和下跌两侧：只在"涨且收在高点"的日子不调 / 只在"跌且收在低点"的日子不调。
6. 变体：
   - 部分调整：强收日顺势那笔做 25% / 50%（不是完全不做）；
   - 上限：3% / 8% / 不设上限（现在是 5%）；
   - 按 vol 缩放上限：上限 × 45% / 当日 vol（限制在 0.5–3 倍），让每天留下的风险大致相同。

python -m src.call_check_variants
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init, _M
from .final_rules import RULES, strong_dir
from .call_compare import _windows, OUT
from .pitch_attrib import attrib

FINAL = RULES["call"][2]
NOISE = (0.1, 0.2, 0.3, 0.5)
N_DRAW = 5
OUTD = OUT / "checks"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
VARIANTS = ([("最终规则", "dv", FINAL)]
            + [(f"判断误差 {s:g}σ", f"noise{s:g}", FINAL) for s in NOISE]
            + [("只用上涨那侧", "up", FINAL), ("只用下跌那侧", "down", FINAL)]
            + [("顺势那笔做 25%", "dv", replace(FINAL, state_trade_frac=0.25)),
               ("顺势那笔做 50%", "dv", replace(FINAL, state_trade_frac=0.5)),
               ("上限 3%", "dv", replace(FINAL, risk_limit=0.03)),
               ("上限 8%", "dv", replace(FINAL, risk_limit=0.08)),
               ("不设上限", "dv", replace(FINAL, risk_limit=None)),
               ("上限按 vol 缩放", "dv", replace(FINAL, cap_vol_ref=0.45))])


def noisy_dir(code, close, amount, s, rng):
    """按判断价重算 strong_dir 的 call 方向。"""
    o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    eps = rng.standard_normal(len(close)) * s * np.nan_to_num(sd.values, nan=0.0)
    hi, lo, oc = (o[c].reindex(close.index).values for c in ("high", "low", "close"))
    oc2 = np.clip(oc * np.exp(eps), lo, hi)
    r2 = r.values + np.log(np.where(oc > 0, oc2 / oc, 1.0))
    clv = np.where(hi > lo, (oc2 - lo) / np.where(hi > lo, hi - lo, 1.0), np.nan)
    sg = np.sign(np.nan_to_num(r2))
    al = np.where(sg > 0, clv, 1 - clv)
    ok = (P._limit_dir(code, r.fillna(0.0)) == 0)
    ok &= (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    ok &= (np.abs(r2 / sd.values) <= 2)
    return pd.Series(np.where(ok & (al > 0.8) & (sg != 0), -sg, 0.0), index=close.index)


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    dv_all = strong_dir(code, close, amount)["call"]
    rng = np.random.default_rng(int(code) + 23)
    nz = {(s, k): noisy_dir(code, close, amount, s, rng) for s in NOISE for k in range(N_DRAW)}
    out = []
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w in ("2016", "2017"):
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        dv = dv_all.reindex(widx).fillna(0.0).values
        S = p.S.values
        dS = np.r_[0.0, np.diff(S)]
        rs, rm = p.ret.values[1:], _M["rm"].reindex(p.index).fillna(0.0).values[1:]
        bta = np.cov(rs, rm)[0, 1] / np.var(rm, ddof=1)
        dS_m = np.r_[0.0, S[:-1] * (np.exp(bta * rm) - 1)]
        prem_int = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
        a = run_rule(p, Rule("daily"), C.COST_BASE)
        pd_ = (a.pnl.values + prem_int)
        base = dict(code=code, window=w, pnl_daily=pd_.sum() * 1e4, sd_day_daily=float(pd_.std(ddof=1)) * 1e4, n_days=len(p))
        for name, src, rule in VARIANTS:
            draws = [(k, nz[(float(src[5:]), k)].reindex(widx).fillna(0.0).values) for k in range(N_DRAW)] if src.startswith("noise") \
                else [(0, np.where(dv < 0, dv, 0.0) if src == "up" else np.where(dv > 0, dv, 0.0) if src == "down" else dv)]
            for k, d in draws:
                q = p.copy()
                q["dir"] = d
                b = run_rule(q, rule, C.COST_BASE)
                pnl = b.pnl.values + prem_int
                rec = dict(base, variant=name, draw=k, pnl=pnl.sum() * 1e4, cost=b.cost.sum() * 1e4, n_trades=int(b.traded.sum()),
                           sd_day=float(pnl.std(ddof=1)) * 1e4, signal_days=int((d != 0).sum()),
                           agree=int(((d != 0) & (dv != 0) & (np.sign(d) == np.sign(dv))).sum()))
                rec.update(attrib(q, a, b, dS, dS_m, np.r_[False, d[:-1] != 0]))
                out.append(rec)
    return out


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


def summarize(d):
    rows = []
    for (v, k, w), h in d.groupby(["variant", "draw", "window"]):
        rows.append(dict(variant=v, draw=k, window=w, dpnl=h.dpnl.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(),
                         signal_days=h.signal_days.mean(), agree=h.agree.mean(),
                         idio_strong=h["强收次日_个股"].mean(), market=(h["强收次日_市场"] + h["其他日_市场"]).mean(),
                         saved=h.saved.mean(), d_sd=h.pnl.std(ddof=1) - h.pnl_daily.std(ddof=1),
                         d_cvar5=cvar(h.pnl) - cvar(h.pnl_daily), d_cvar1=cvar(h.pnl, 0.01) - cvar(h.pnl_daily, 0.01),
                         err_ratio=(h.sd_day * np.sqrt(h.n_days)).mean() / (h.sd_day_daily * np.sqrt(h.n_days)).mean() - 1,
                         share_neg=float((h.dpnl < -1e-9).mean())))
    wm = pd.DataFrame(rows)
    order = [v for v, _, _ in VARIANTS]
    agg = []
    for per, ws in (("2018 以后", W18), ("2016–2017", ["2016", "2017"])):
        h = wm[wm.window.isin(ws)]
        g = h.groupby(["variant", "draw"]).agg(dpnl=("dpnl", "mean"), win_pos=("dpnl", lambda x: int((x > 0).sum())),
                                              worst=("dpnl", "min"), cost=("cost", "mean"), n_trades=("n_trades", "mean"),
                                              signal_days=("signal_days", "mean"), agree=("agree", "mean"),
                                              idio_strong=("idio_strong", "mean"), market=("market", "mean"), saved=("saved", "mean"),
                                              d_sd=("d_sd", "mean"), d_cvar5=("d_cvar5", "mean"), d_cvar1=("d_cvar1", "mean"),
                                              err_ratio=("err_ratio", "mean"), share_neg=("share_neg", "mean")).reset_index()
        g = g.groupby("variant").agg({c: "mean" for c in g.columns if c not in ("variant", "draw")} | {"draw": "size"}).rename(columns={"draw": "n_draw"})
        g["period"] = per
        agg.append(g.reindex(order).reset_index())
    return wm, pd.concat(agg)


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(12, initializer=_init) as pool:
        rows = [r for rr in pool.imap_unordered(process, codes, chunksize=4) for r in rr]
    d = pd.DataFrame(rows)
    d.to_csv(OUTD / "variants_contracts.csv", index=False)
    wm, s = summarize(d)
    wm.to_csv(OUTD / "variants_windows.csv", index=False)
    s.to_csv(OUTD / "variants_summary.csv", index=False)
    pd.set_option("display.width", 260)
    print(s.round(2).to_string())
    print(wm[wm.draw == 0].pivot_table(index="window", columns="variant", values="dpnl").round(1).to_string())
