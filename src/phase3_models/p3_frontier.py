"""诊断：成本和敞口风险的权衡（带教 2026-11-05 第 4 条；见 docs/第三阶段_研究日志.md）。

只读两份报告的 contracts.parquet（711 只 1 月起息、全部批次），不重跑。
python -m src.p3_frontier          # → p3/frontier_{snowball|call}.csv、report 用的图在 p3/frontier.png
"""
import numpy as np
import pandas as pd

from . import config as C
from .p3 import OUTD

SIG = ("强收", "VWAP", "炸板")
SRC = {"snowball": C.OUT_DIR / "report_snowball" / "contracts.parquet", "call": C.OUT_DIR / "report_call" / "contracts.parquet"}


def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


def table(struct, scen):
    d = pd.read_parquet(SRC[struct])
    d = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == scen)]
    cnt = d.groupby("rule").size()
    d = d[d.rule.isin(cnt[cnt == cnt.max()].index)]          # 只留规则网格里每份合约都有的规则
    if struct == "call":
        d = d.assign(pnl=d.pnl)                               # 报告里 call 的 pnl 已含权利金利息
    base = d[d.rule == "每日对冲"].set_index(["code", "window"])
    rows = []
    for r, h in d.groupby("rule"):
        h = h.set_index(["code", "window"])
        b = base.reindex(h.index)
        gain = h.pnl - b.pnl
        saved = b.cost - h.cost
        bw = gain.groupby(level="window").mean()
        rows.append(dict(struct=struct, scenario=scen, rule=r, signal=any(s in r for s in SIG), n=len(h),
                         cost=h.cost.mean(), err=h.err.mean(), cvar5=_cvar(h.pnl), mean=h.pnl.mean(),
                         gain=gain.mean(), saved=saved.mean(), expo=(gain - saved).mean(),
                         err_rel=(h.err.mean() / b.err.mean() - 1) * 100, dcvar=_cvar(h.pnl) - _cvar(b.pnl),
                         nd=h.nd_mean.mean() / 100, batch_sd=bw.std(ddof=1), batch_pos=f"{int((bw > 0).sum())}/{len(bw)}", trades=h.n_trades.mean()))
    t = pd.DataFrame(rows)
    # 前沿：不用信号的规则里，没有别的规则成本更低且误差更低（至少一个严格）
    ns = t[~t.signal]
    t["frontier"] = False
    for i, r in ns.iterrows():
        dom = ((ns.cost <= r.cost) & (ns.err <= r.err) & ((ns.cost < r.cost) | (ns.err < r.err))).any()
        t.loc[i, "frontier"] = not dom
        dom2 = ((ns.cost <= r.cost) & (ns.cvar5 >= r.cvar5) & ((ns.cost < r.cost) | (ns.cvar5 > r.cvar5))).any()
        t.loc[i, "frontier_tail"] = not dom2
    return t.sort_values("err")


KEY = {"snowball": {"自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板": "R（A）", "48c 手续费带 γ_b1000（按方向）+ 带外按 γ6 往带边靠": "48c（B）",
                    "48d 手续费带 γ_b3000（按方向）+ 带外按 γ6 往带边靠": "48d"},
       "call": {"现任：每日 + 强收不追": "A（现任）", "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追": "B（推荐）"}}


def _short(r):
    r = r.replace("Zakamouline", "Zak").replace(" + 上限 10%", "").replace(" + 上限 5%", "").replace("手续费带 γ_b1000 + 带外按 γ6 往带边靠", "手续费带 γ_b1000 + γ6")
    return r


def plot(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Noto Sans CJK SC", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, st, title in zip(axes, ("snowball", "call"), ("卖出雪球", "卖出 call")):
        t = T[(T.struct == st) & (T.scenario == "主口径")]
        for _, r in t.iterrows():
            c = "#888888" if r.signal else ("#1f5fa8" if r.frontier else "#9bb7d9")
            mk = "^" if r.signal else "o"
            ax.scatter(r.err, r.cost, s=36, c=c, marker=mk, zorder=3, edgecolors="white", linewidths=0.6)
        f = t[t.frontier].sort_values("err")
        ax.plot(f.err, f.cost, color="#1f5fa8", lw=1.5, zorder=2)
        for i, (_, r) in enumerate(f.iterrows()):
            ax.annotate(_short(r.rule), (r.err, r.cost), fontsize=7, xytext=(5, 2 if i % 2 else -9), textcoords="offset points", color="#1f5fa8")
        for full, lab in KEY[st].items():
            k = t[t.rule == full]
            if len(k):
                r = k.iloc[0]
                ax.scatter(r.err, r.cost, s=70, facecolors="none", edgecolors="#d9480f", linewidths=1.6, zorder=4)
                ax.annotate(lab, (r.err, r.cost), fontsize=8, xytext=(6, 6), textcoords="offset points", color="#d9480f", weight="bold")
        ax.set_xlabel("对冲误差（bp / 份，越小敞口风险越小）")
        ax.set_ylabel("付出的成本（手续费 + 冲击，bp / 份）")
        ax.set_title(f"{title}：成本 vs 敞口风险（711 只 1 月起息，主口径）", fontsize=11)
        ax.grid(alpha=0.25)
    fig.text(0.01, 0.01, "深蓝 = 前沿（不用强收 / VWAP / 炸板的规则里，成本和误差都不比别的差）；浅蓝 = 被别的规则占优；灰三角 = 用了有前视的信号；橙圈 = 报告里的规则",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUTD / "frontier.png", dpi=160)


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 100)
    T = pd.concat([table(st, sc) for st in ("snowball", "call") for sc in ("主口径", "只算手续费")], ignore_index=True)
    for st in ("snowball", "call"):
        T[T.struct == st].to_csv(OUTD / f"frontier_{st}.csv", index=False, encoding="utf-8-sig")
    cols = ["scenario", "rule", "signal", "frontier", "frontier_tail", "cost", "err", "err_rel", "cvar5", "dcvar", "gain", "saved", "expo", "nd", "batch_sd", "batch_pos", "trades"]
    for st in ("snowball", "call"):
        for sc in ("主口径", "只算手续费"):
            print(f"\n== {st} {sc}（bp / 份；gain = 相对每日对冲 = saved 省下的成本 + expo 敞口盈亏）")
            print(T[(T.struct == st) & (T.scenario == sc)][cols].round(2).to_string(index=False))
    plot(T)


if __name__ == "__main__":
    main()
