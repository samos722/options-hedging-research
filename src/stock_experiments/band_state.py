"""研究方法第五节第 3 步：带宽省下的手续费和暴露损益落在哪些合约状态上。

每个交易日 t：省下的手续费 = 每日对冲当天的手续费 − 带宽规则当天的手续费，记在 t 日收盘的状态上（调不调是在 t 日收盘决定的）；
暴露 = n_{t−1}·ΔS_t（及其市场部分），记在 t−1 日收盘的状态上（那天留下的净 delta）。
状态：
  区域：雪球 已敲入 / 未敲入 S/S0 < 0.85、0.85–0.95、0.95–1.00、≥ 1.00；call S/S0 < 0.9、0.9–1.0、1.0–1.1、1.1–1.25、≥ 1.25
  gamma：整本账 long γ / short γ；|gamma| 大小按当天"1σ 涨跌对应的 gamma 损益"分三档（< 0.5bp、0.5–2bp、> 2bp）
  合约存续：已过 0–60 / 60–120 / 120–180 / 180+ 个交易日
规则：WW γ30、WW γ30 + 上限 5%。711 只 × 9 个窗口，只有手续费。
加 jul：起息日改在 7 月（2018-07 … 2024-07，7 个窗口），把"合约存续天数"和"日历月份"分开。

python -m src.band_state [jul]
python -m src.band_state report [jul]
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .greeks_trades import SIDE
from .band_econ import _init, _M
from .final_shift import windows_jul

OUT = G.OUT
RULES = [Rule("WW γ30", kind="ww", gamma_ra=30), Rule("WW γ30 + 上限 5%", kind="ww", gamma_ra=30, risk_limit=0.05)]
SB_REG = [0.85, 0.95, 1.00]
CALL_REG = [0.9, 1.0, 1.1, 1.25]


def labels(p, structure):
    x = p.x.values
    if structure == "snowball":
        reg = np.where(p.ki.values.astype(bool), "已敲入",
                       np.select([x < 0.85, x < 0.95, x < 1.00], ["未敲入 <0.85", "未敲入 0.85–0.95", "未敲入 0.95–1.00"], "未敲入 ≥1.00"))
    else:
        reg = np.select([x < 0.9, x < 1.0, x < 1.1, x < 1.25], ["<0.9", "0.9–1.0", "1.0–1.1", "1.1–1.25"], "≥1.25")
    gc = p.gamma_cash.values
    g1 = 0.5 * np.abs(gc) * (p.S.values * p.sd_daily.values) ** 2 * 1e4        # 1σ 涨跌的 gamma 损益（bp）
    gsign = np.where(gc > 0, "long γ", "short γ")
    gsize = np.select([g1 < 0.5, g1 < 2.0], ["小 <0.5bp", "中 0.5–2bp"], "大 >2bp")
    age = np.select([p.d.values < 60, p.d.values < 120, p.d.values < 180], ["0–60", "60–120", "120–180"], "180+")
    return {"区域": reg, "gamma 方向": gsign, "gamma 大小": gsize, "存续天数": age}


def process(args):
    code, jul = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    out = []
    wins = windows_jul(close.index) if jul else {w: i for w, i in windows(close.index).items() if w in G.YEARS}
    for w, widx in wins.items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for structure in ("snowball", "call"):
            p = option_path(structure, SIDE, close.loc[widx], vol.loc[widx], P._G["tables"])
            S = p.S.values
            dS = np.r_[0.0, np.diff(S)]
            rs, rm = p.ret.values[1:], _M["rm"].reindex(p.index).fillna(0.0).values[1:]
            bta = np.cov(rs, rm)[0, 1] / np.var(rm, ddof=1)
            dS_m = np.r_[0.0, S[:-1] * (np.exp(bta * rm) - 1)]
            lab = labels(p, structure)
            a = run_rule(p, Rule("daily"), C.COST_BASE)
            for rule in RULES:
                b = run_rule(p, rule, C.COST_BASE)
                nd = (b.q.values - p.q_target.values)
                ndl = np.r_[0.0, nd[:-1]]
                saved = (a.cost.values - b.cost.values) * 1e4
                expo = ndl * dS * 1e4
                expo_m = ndl * dS_m * 1e4
                for dim, lv in lab.items():
                    lv_prev = np.r_[lv[:1], lv[:-1]]
                    for v in np.unique(np.r_[lv, lv_prev]):
                        on, onp = lv == v, lv_prev == v
                        out.append((code, w, structure, rule.name, dim, v, int(on.sum()), saved[on].sum(),
                                    expo[onp].sum(), expo_m[onp].sum()))
    return out


def report(jul=False):
    tag = "_jul" if jul else ""
    d = pd.read_csv(OUT / f"band_state{tag}.csv", dtype={"code": str})
    base = d[d.dim == "区域"]
    n_cw = base.groupby(["structure", "rule"]).apply(lambda h: h[["code", "window"]].drop_duplicates().shape[0])
    n_w = base.groupby(["structure", "rule", "window"]).code.nunique()          # 每个窗口的合约数（分母）
    rows = []
    for (st, ru, dim, lv), h in d.groupby(["structure", "rule", "dim", "level"]):
        n = n_cw[(st, ru)]
        y = h.groupby("window")[["saved", "expo"]].sum().div(n_w.loc[(st, ru)], axis=0).fillna(0.0)
        tot = y.saved + y.expo
        rows.append(dict(structure=st, rule=ru, dim=dim, level=lv, 天数占比=h.days.sum() / d[(d.structure == st) & (d.rule == ru) & (d.dim == dim)].days.sum(),
                         省下的手续费=h.saved.sum() / n, 暴露=h.expo.sum() / n, 暴露_市场=h.expo_m.sum() / n,
                         合计=(h.saved.sum() + h.expo.sum()) / n, 合计为正年数=int((tot > 0).sum()), 暴露为正年数=int((y.expo > 0).sum()),
                         最差一年=tot.min()))
    o = pd.DataFrame(rows)
    o.to_csv(OUT / f"band_state{tag}_summary.csv", index=False)
    return o


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    jul = "jul" in sys.argv[1:]
    if "report" in sys.argv[1:]:
        o = report(jul)
        for (st, ru), h in o.groupby(["structure", "rule"]):
            print("==", st, ru)
            print(h.drop(columns=["structure", "rule"]).round(2).to_string(index=False))
        raise SystemExit
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=_init) as pool:
        for r in pool.imap_unordered(process, [(c, jul) for c in codes], chunksize=4):
            rows += r
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "rule", "dim", "level", "days", "saved", "expo", "expo_m"])
    d.to_csv(OUT / f"band_state{'_jul' if jul else ''}.csv", index=False)
    chk = d.groupby(["code", "window", "structure", "rule", "dim"])[["saved", "expo"]].sum().groupby(level=[0, 1, 2, 3]).agg(["min", "max"])
    print("各维度加总一致（最大差）", float((chk.xs("max", axis=1, level=1) - chk.xs("min", axis=1, level=1)).abs().max().max()))
