"""卖出 call 对冲规则对比：notebook（report/卖出call_对冲规则对比.ipynb）共用的数据整理和画图工具。

图和图背后的小表都在 notebook 里画、存到 outputs/stocks/grid711/call_compare/figs/，report/build_call_pdf.py 读它们拼 PDF。
数据来自 src/call_compare.py（24 条规则的回测）、src/call_placebo.py（安慰剂）、src/mv_delta.py（最小方差 delta 的量级）。
"""
import numpy as np
import pandas as pd

from . import grid711 as G
from . import stock_pipeline as P
from .backtest import windows
from .grid711 import _style as _style0, INK, INK2, GRID

D = G.OUT / "call_compare"


OUT = D / "figs"


W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]


WALL = ["2016", "2017"] + W18


WL = {w: ("近1年" if w == "last1y" else w) for w in WALL}


GRAY = "#9a988f"


FAM = {"最终规则": ("#2a78d6", "o"), "WW 带宽": ("#eb6834", "s"), "固定带宽": ("#1baf7a", "^"),
       "第一版": ("#eda100", "D"), "部分调整": ("#e87ba4", "v"), "每 k 天": ("#6250d6", "P"),
       "每日对冲": (GRAY, "*"), "安慰剂": ("#2a78d6", "o")}


C_FEE, C_MKT, C_IDIO, C_OTH = "#1baf7a", "#eda100", "#eb6834", "#c3c2b7"


GAMMAS = (10, 30, 100)


MAIN = ("711", "1 月起息")


def _style():
    plt = _style0()
    plt.rcParams.update({"axes.axisbelow": True})
    return plt


def load():
    d = pd.read_csv(D / "contracts.csv", dtype={"code": str, "window": str, "sample": str})
    d["market"] = d["强收次日_市场"] + d["其他日_市场"]
    d["idio"] = d["强收次日_个股"] + d["其他日_个股"]
    d["err_ann"] = d.sd_day * np.sqrt(d.n_days)
    return d


def cvar(x, q):
    x = np.sort(x)
    return x[: max(1, int(round(len(x) * q)))].mean()


def window_metrics(d):
    """每个 样本 × 起息 × 规则 × 窗口 一行。"""
    out = []
    for (smp, kd, w), g in d.groupby(["sample", "kind", "window"]):
        base = g[g.rule == "每日对冲"].set_index("code")
        a = base.pnl
        for (fam, rule), h in g.groupby(["family", "rule"], sort=False):
            h = h.set_index("code").reindex(a.index)
            b = h.pnl
            x = b - a
            rec = dict(sample=smp, kind=kd, window=w, family=fam, rule=rule, n=len(h),
                       dpnl=x.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(), turnover=h.turnover.mean(),
                       avg_abs_nd=h.avg_abs_nd.mean(), max_abs_nd=h.max_abs_nd.mean(),
                       err_ann=h.err_ann.mean(), hw_gain=1 - h.sse_day.sum() / base.sse_day.sum(),
                       mean=b.mean(), sd=b.std(ddof=1), d_sd=b.std(ddof=1) - a.std(ddof=1),
                       d_down=np.sqrt(np.mean(np.minimum(b, 0) ** 2)) - np.sqrt(np.mean(np.minimum(a, 0) ** 2)),
                       d_up=np.sqrt(np.mean(np.maximum(b, 0) ** 2)) - np.sqrt(np.mean(np.maximum(a, 0) ** 2)),
                       d_cvar5=cvar(b.values, 0.05) - cvar(a.values, 0.05), d_cvar1=cvar(b.values, 0.01) - cvar(a.values, 0.01),
                       d_maxdd=(h.maxdd - base.maxdd).mean(), share_pos=(x > 0.01).mean(), share_neg=(x < -0.01).mean(), sd_diff=x.std(ddof=1), ir=x.mean() / x.std(ddof=1),
                       p5=x.quantile(0.05), p25=x.quantile(0.25), p50=x.median(), p75=x.quantile(0.75), p95=x.quantile(0.95),
                       saved=h.saved.mean(), market=h.market.mean(), idio=h.idio.mean(), idio_strong=h["强收次日_个股"].mean(),
                       funding=h.funding.mean(), sharpe=b.mean() / b.std(ddof=1), sharpe_daily=a.mean() / a.std(ddof=1),
                       corr_out=np.corrcoef(a, x)[0, 1] if x.std() > 0 else 0.0)
            dv = (b.var(ddof=1) - a.var(ddof=1)) / 1e4                      # bp² → 转成"名义本金比例"口径后乘回 bp
            for gm in GAMMAS:
                rec[f"dce{gm}"] = x.mean() - gm / 2 * dv
            out.append(rec)
    return pd.DataFrame(out)


def summary(wm, wins=W18):
    h = wm[wm.window.isin(wins)]
    cols = [c for c in wm.columns if c not in ("sample", "kind", "window", "family", "rule", "n")]
    s = h.groupby(["sample", "kind", "family", "rule"], sort=False)[cols].mean()
    g = h.groupby(["sample", "kind", "family", "rule"], sort=False)
    s["win_pos"] = g.dpnl.apply(lambda v: int((v > 0).sum()))
    s["n_win"] = g.dpnl.size()
    s["worst"] = g.dpnl.min()
    for gm in GAMMAS:
        s[f"dce{gm}_pos"] = g[f"dce{gm}"].apply(lambda v: int((v > 0).sum()))
    return s.reset_index()


def order(s):
    """规则的固定显示顺序（同 call_compare.STRATS）。"""
    from .call_compare import STRATS
    names = [n for _, n, _ in STRATS]
    return s.set_index("rule").reindex([n for n in names if n in set(s.rule)]).reset_index()


def short(rule):
    return (rule.replace("第一版：WW γ30 + 上限 5%", "第一版").replace("安慰剂：强收日随机挪动", "安慰剂")
            .replace("固定带宽 ", "带宽").replace("部分调整 ", "部分").replace("每 ", "每").replace(" 天", "天"))


def tag(rule, fam):
    """前沿图上的点标签：同类连线上只写参数。"""
    if fam in ("WW 带宽", "固定带宽", "部分调整", "每 k 天"):
        return short(rule).replace("WW ", "").replace("带宽", "").replace("部分", "").replace("每", "")
    return short(rule)


NEAR = ["每日对冲", "最终规则", "安慰剂：强收日随机挪动", "第一版：WW γ30 + 上限 5%", "固定带宽 1%", "固定带宽 2%", "固定带宽 3%",
        "固定带宽 5%", "WW γ100", "WW γ300", "WW γ1000", "部分调整 75%", "每 2 天"]


def _points(ax, s, x, y, fs=7.5):
    """画点（同类连线），返回待放置的标签。"""
    items = []
    for fam, (col, mk) in FAM.items():
        h = s[s.family == fam]
        if h.empty:
            continue
        line = fam in ("WW 带宽", "固定带宽", "部分调整", "每 k 天")
        if line:
            ax.plot(h[x], h[y], "-", color=col, lw=1.4, zorder=2)
            ax.scatter(h[x], h[y], s=34, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=3, label=fam)
        else:
            face = "none" if fam == "安慰剂" else col
            sz = 150 if fam == "每日对冲" else 70
            ax.scatter(h[x], h[y], s=sz, marker=mk, facecolor=face, edgecolor=col if fam == "安慰剂" else (INK if fam == "每日对冲" else "white"),
                       linewidth=1.4 if fam == "安慰剂" else 0.8, zorder=4, label=short(h.rule.iloc[0]))
        for _, r in h.iterrows():
            items.append(dict(x=r[x], y=r[y], text=tag(r.rule, fam), bold=fam == "最终规则",
                              size=fs if not line else fs - 0.5, color=INK if not line else INK2, prio=0 if not line else 1))
    return items


def place_labels(ax, items):
    """贪心放标签：依次试几个方向，选和已放标签、所有点重叠最少的位置。"""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    pts = [ax.transData.transform((it["x"], it["y"])) for it in items]
    pad = 5
    obst = [Bbox([[px - pad, py - pad], [px + pad, py + pad]]) for px, py in pts]
    axbb = ax.get_window_extent(r)
    cand = [(6, 3, "left", "bottom"), (6, -3, "left", "top"), (-6, 3, "right", "bottom"), (-6, -3, "right", "top"),
            (0, 8, "center", "bottom"), (0, -8, "center", "top"), (10, 10, "left", "bottom"), (10, -10, "left", "top"),
            (-10, 10, "right", "bottom"), (-10, -10, "right", "top"), (16, 0, "left", "center"), (-16, 0, "right", "center"),
            (0, 16, "center", "bottom"), (0, -16, "center", "top"), (20, 18, "left", "bottom"), (-20, -18, "right", "top")]
    placed = []
    order_ = sorted(range(len(items)), key=lambda k: items[k]["prio"])
    dpi = fig.dpi / 72
    for k in order_:
        it = items[k]
        px, py = pts[k]
        if not axbb.contains(px, py):
            continue
        best, best_cost = None, None
        for dx, dy, ha, va in cand:
            t = ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=it["size"], color=it["color"], fontweight="bold" if it["bold"] else None, zorder=6)
            bb = t.get_window_extent(r).expanded(1.04, 1.1)
            cost = sum(_ov(bb, o) for o in placed) * 3 + sum(_ov(bb, o) for j, o in enumerate(obst) if j != k)
            if not (axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1):
                cost += 1e6
            cost += 0.02 * (abs(dx) + abs(dy)) * dpi
            if best_cost is None or cost < best_cost:
                if best is not None:
                    best.remove()
                best, best_cost = t, cost
            else:
                t.remove()
            if cost < 1:
                break
        if best is not None:
            bb = best.get_window_extent(r)
            placed.append(bb)
            if best_cost > 50:
                best.set_alpha(0.85)
    return placed


def _ov(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if (w > 0 and h > 0) else 0.0


def pick(s):
    """每一类里平均多赚最多的那个 + 单点规则（不含每日对冲本身）。"""
    keep = []
    for fam in FAM:
        h = s[s.family == fam]
        if not h.empty and fam != "每日对冲":
            keep.append(h.loc[h.dpnl.idxmax()])
    return pd.DataFrame(keep)


FIN, DLY = "最终规则", "每日对冲"


C_D, C_F, C_POS, C_NEG = "#9a988f", "#2a78d6", "#2a78d6", "#e34948"


QS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def paired():
    d = pd.read_csv(D / "contracts.csv", dtype={"code": str, "window": str, "sample": str})
    key = ["sample", "kind", "code", "window"]
    a = d[d.rule == DLY].set_index(key)
    b = d[d.rule == FIN].set_index(key)
    m = b.join(a[["cost", "n_trades", "turnover", "sd_day", "maxdd", "avg_abs_nd"]], rsuffix="_d")
    m = m.rename(columns={"pnl": "pnl_f", "pnl_daily": "pnl_d", "cost": "cost_f", "n_trades": "n_trades_f", "turnover": "turnover_f",
                          "sd_day": "sd_day_f", "maxdd": "maxdd_f", "avg_abs_nd": "avg_abs_nd_f"}).reset_index()
    m["diff"] = m.pnl_f - m.pnl_d
    m["market"] = m["强收次日_市场"] + m["其他日_市场"]
    m["other"] = m["其他日_个股"] + m["funding"]
    return m


def stats(x):
    x = np.asarray(x, float)
    s = pd.Series(x)
    out = dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), skew=s.skew(), cvar5=cvar(x, 0.05), cvar1=cvar(x, 0.01), min=x.min(), max=x.max())
    out.update({f"p{int(q * 100)}": np.quantile(x, q) for q in QS})
    return out


def main_sample(m):
    return m[(m["sample"] == "711") & (m.kind == "1 月起息")]


def realized_vol(m):
    """每份合约-年里股票的年化波动（用该窗口的收盘价）。"""
    h = main_sample(m)
    out = {}
    for code, g in h.groupby("code"):
        close, _ = P._load(code)
        r = np.log(close).diff()
        wins = {k: v for k, v in windows(close.index).items()}
        for y in ("2016", "2017"):
            wins[y] = close.index[close.index.year == int(y)]
        for w in g.window:
            idx = wins.get(w)
            if idx is not None:
                out[(code, w)] = float(r.reindex(idx).std() * np.sqrt(250))
    return out
