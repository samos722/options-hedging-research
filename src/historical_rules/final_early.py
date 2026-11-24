"""没用过的年份：2016（2 月起，波动率从那时才有）和 2017。前面所有的条件设计、参数选择都只看了 2018 年以后，
这两年从没进过任何一步。重跑两条最终规则、WW γ100 + 条件、第一版、不加条件的 WW γ30 + 上限 5%、每日对冲，并把暴露损益拆成市场 / 个股部分（同 final_decomp）。711 只 + 另外 249 只（有数据的）。只有手续费。

python -m src.final_early
python -m src.final_early panel    # 2016–2017 的面板统计（强收后的反转）
python -m src.final_early base     # 卖出雪球：条件 − 自己的基准，逐窗口 2016–2025
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_holdout import holdout_codes
from .final_rules import RULES, W30, strong_dir

OUT = G.OUT
YRS = ["2016", "2017"]
_M = {}


W100C = replace(W30, name="WW γ100 + 上限 5% + 条件", gamma_ra=100, state_col="dir", state_mode="force")


def _init():
    P._init()
    _M["rm"] = pd.read_parquet(OUT / "mkt_ew_ret.parquet").rm


def early_panel():
    """2016–2017 的面板统计（与 final_decay.panel_by_year 同一口径；continuation_panel 只从 2018 年开始）。"""
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    parts = []
    for c in codes:
        raw = pd.read_csv(P.STOCK_DIR / f"{c}.csv", parse_dates=["date"]).set_index("date")
        raw = raw[raw.close > 0]
        o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{c}.csv", parse_dates=["date"]).set_index("date")
        close = raw.close.astype(float)
        r = np.log(close).diff()
        sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
        hl = (o.high - o.low).reindex(close.index)
        clv = ((o.close - o.low).reindex(close.index) / hl).where(hl > 0)
        d = pd.DataFrame(dict(r=r, sd=sd, z=r / sd, lim=P._limit_dir(c, r.fillna(0.0)), clv_aligned=np.where(r > 0, clv, 1 - clv),
                              adv=raw.amount.astype(float).shift(1).rolling(20, min_periods=10).mean(), f1=r.shift(-1)), index=close.index)
        d = d[d.index < "2018-01-01"]
        d["code"] = c
        parts.append(d)
    p = pd.concat(parts).reset_index().rename(columns={"index": "date"})
    p = p[(p.lim == 0) & p.sd.notna() & (p.r != 0) & p.f1.notna()]
    p["year"] = p.date.dt.year
    p["rev"] = np.sign(p.r) * (p.f1 - p.groupby("date").f1.transform("mean")) * 1e4
    strong, small = p.clv_aligned > 0.8, p.z.abs() <= 2
    rows = []
    for y, h in p.groupby("year"):
        s, sm = strong[h.index], small[h.index]
        rule, liq = s & sm & (h.adv >= 1e8), s & sm & (h.adv >= 5e8)
        rows.append(dict(year=int(y), rule_days=rule.sum() / h.code.nunique(), strong_share=s.mean(), adv_share=(h.adv >= 1e8).mean(),
                         rev_rule=h.rev[rule].mean(), rev_liquid=h.rev[liq].mean(), n_liquid=int(liq.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "final_early_panel.csv", index=False)
    # 收盘位置分档的剂量反应（成交额 ≥ 1 亿、|涨跌| ≤ 2σ）：2016、2017 vs 2018 年以后
    late = pd.read_parquet(OUT / "continuation_panel.parquet").reset_index()
    late = late[late.code.isin(set(codes)) & (late.lim == 0)].copy()
    late["rev"] = np.sign(late.r) * (late.f1 - late.groupby("date").f1.transform("mean")) * 1e4
    bins = [-0.01, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]
    labs = ["≤ 0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–0.95", "> 0.95"]
    res = {}
    for tag, q in (("y2016", p[p.year == 2016]), ("y2017", p[p.year == 2017]), ("y2018_plus", late)):
        q = q[(q.adv >= 1e8) & (q.z.abs() <= 2)]
        res[tag] = q.groupby(pd.cut(q.clv_aligned, bins, labels=labs), observed=False).rev.mean()
    pd.DataFrame(res).rename_axis("clv").reset_index().to_csv(OUT / "final_early_clv.csv", index=False)
    return out


def process(args):
    code, sample = args
    close, amount = P._load(code)
    vol = blended_hv(close)
    dirs = strong_dir(code, close, amount)
    out = []
    for y in YRS:
        widx = close.index[(close.index.year == int(y))]
        widx = widx[vol.reindex(widx).notna().values]
        if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
            continue
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            a = run_rule(p, rules[0], C.COST_BASE)
            dS = np.r_[0.0, np.diff(p.S.values)]
            rs, rm = p.ret.values[1:], _M["rm"].reindex(p.index).fillna(0.0).values[1:]
            bta = np.cov(rs, rm)[0, 1] / np.var(rm, ddof=1)
            dS_m = np.r_[0.0, p.S.values[:-1] * (np.exp(bta * rm) - 1)]
            for rule in rules + ([W100C, W30] if st == "snowball" else []):
                b = run_rule(p, rule, C.COST_BASE)
                nd = np.r_[0.0, b.net_delta.values[:-1] / p.S.values[:-1]]
                out.append((sample, code, y, st, rule.name, b.pnl.sum(), len(widx), (a.cost.sum() - b.cost.sum()) * 1e4,
                            float((nd * dS_m).sum()) * 1e4, float((nd * (dS - dS_m)).sum()) * 1e4))
    return out


def cond_vs_base():
    """卖出雪球：条件 − 它自己的基准（γ30：不加条件的 WW γ30 + 上限 5%；γ100：第一版），以及最终规则 − 每日对冲，逐窗口（2016–2025 + 近 1 年）。"""
    a = pd.read_parquet(OUT / "final_shift_calendar.parquet")
    b = pd.read_parquet(OUT / "final_early.parquet")
    cols = ["sample", "code", "window", "structure", "rule", "pnl"]
    d = pd.concat([a[cols], b[cols]])
    d = d[(d["sample"] == "711") & (d.structure == "snowball")]
    w = d.pivot_table(index="window", columns="rule", values="pnl", aggfunc="mean") * 1e4
    out = pd.DataFrame({"g30_cond_minus_base": w["新规则"] - w["ww_g30+上限5.0%"], "g100_cond_minus_v1": w["WW γ100 + 上限 5% + 条件"] - w["第一版"],
                        "final_minus_daily": w["新规则"] - w["daily"]}).reset_index()
    out.to_csv(OUT / "final_cond_vs_base.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    if "base" in sys.argv:
        print(cond_vs_base().round(1).to_string(index=False))
        sys.exit()
    pd.set_option("display.width", 200)
    if "panel" in sys.argv:
        print(early_panel().round(3).to_string(index=False))
        sys.exit()
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=_init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "rule", "pnl", "n_days", "saved", "expo_mkt", "expo_idio"])
    d.to_parquet(OUT / "final_early.parquet")
    key = ["sample", "code", "window", "structure"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, st, rule, w), h in d[d.rule != "daily"].groupby(["sample", "structure", "rule", "window"]):
        dd = d[(d["sample"] == smp) & (d.structure == st) & (d.rule == "daily") & (d.window == w)]
        out.append(dict(sample=smp, structure=st, rule=rule, window=w, n_codes=h.code.nunique(), dpnl=h.vs_daily.mean(),
                        tail=G.cvar5(h.pnl * 1e4) - G.cvar5(dd.pnl * 1e4), pos_share=(h.vs_daily > 0).mean(),
                        saved=h.saved.mean(), expo_mkt=h.expo_mkt.mean(), expo_idio=h.expo_idio.mean()))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_early.csv", index=False)
    print(o.round(2).to_string(index=False))
