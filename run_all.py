"""一键跑完：行情 → t+k 统计 → 期权路径 → 规则网格 → 条件规则 → 跳过对冲分桶 → 图表。

python run_all.py            # 默认使用已缓存的行情与 greeks 表
python run_all.py --refresh  # 重新拉行情
（greeks 表：python -m src.pricing）
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src import config as C
from src import horizon
from src.backtest import build_paths, Rule, run_rule
from src.data import load_all
from src import experiments as E

OUT = C.OUT_DIR
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def main():
    px = load_all(refresh="--refresh" in sys.argv)
    OUT.mkdir(exist_ok=True)

    # 1) t+1..t+7 统计
    horizon.run(px)

    # 2) 期权路径（与规则无关）
    paths, vrs = build_paths(px)
    attrib = pd.DataFrame([
        dict(code=k[0], name=C.UNDERLYINGS[k[0]], window=k[1], structure=k[2], side=k[3],
             book=E._book(k[2], k[3]),
             **(p[["opt_pnl", "pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_event", "pnl_resid"]]
                .sum() * 1e4).round(1).to_dict(),
             n_KO=int((p.event == "KO").sum()), n_KI=int((p.event == "KI").sum()))
        for k, p in paths.items()])
    attrib.to_csv(OUT / "greeks_attribution_bp.csv", index=False)

    # 3) 规则网格
    rules = E.rule_grid()
    res = E.evaluate(paths, vrs, rules)
    res.to_csv(OUT / "rule_grid_runs.csv", index=False)
    by = ("structure", "lam", "rule")
    pd.concat([E.agg(res, E.IN_SAMPLE, by).assign(sample="in"),
               E.agg(res, E.OUT_SAMPLE, by).assign(sample="out")]).to_csv(OUT / "rule_grid_summary.csv", index=False)
    pd.concat([E.agg(res, E.IN_SAMPLE, ("book", "lam", "rule")).assign(sample="in"),
               E.agg(res, E.OUT_SAMPLE, ("book", "lam", "rule")).assign(sample="out")]
              ).to_csv(OUT / "rule_grid_by_book.csv", index=False)

    # 4) 样本内（2018–2024）按中性口径 CE_sym 为每个结构选 WW γ，再逐一叠加条件
    ins = E.agg(res, E.IN_SAMPLE, by)
    ww = ins[ins.rule.str.match(r"^ww_g\d+$")]
    best = ww.loc[ww.groupby(["structure", "lam"]).ce_sym.idxmax(), ["structure", "lam", "rule", "ce_sym"]]
    best.to_csv(OUT / "best_ww_in_sample.csv", index=False)
    print(best.to_string(index=False))
    cres = []
    for st in ("snowball", "call"):
        b = best[(best.structure == st) & (best.lam == C.COST_BASE)].rule.iloc[0]
        variants = E.conditional_variants(Rule(b, kind="ww", gamma_ra=float(b.split("_g")[1])))
        sub = {k: v for k, v in paths.items() if k[2] == st}
        cres.append(E.evaluate(sub, vrs, [Rule("daily")] + variants, lams=[C.COST_BASE]))
    cres = pd.concat(cres)
    cres.to_csv(OUT / "conditional_runs.csv", index=False)
    cond = pd.concat([E.agg(cres, E.IN_SAMPLE, ("structure", "rule")).assign(sample="in"),
                      E.agg(cres, E.OUT_SAMPLE, ("structure", "rule")).assign(sample="out")])
    cond.to_csv(OUT / "conditional_summary.csv", index=False)
    cond_book = pd.concat([E.agg(cres, E.IN_SAMPLE, ("book", "rule")).assign(sample="in"),
                           E.agg(cres, E.OUT_SAMPLE, ("book", "rule")).assign(sample="out")])
    cond_book.to_csv(OUT / "conditional_by_book.csv", index=False)

    # 5) "跳过对冲 h 天"条件分桶
    for lam in C.COST_SCENARIOS:
        sk = E.skip_study(paths, vrs, px, lam=lam)
        tag = C.cost_label(lam)
        specs = {"all": [], "gamma_size": ["gamma_size"], "zone": ["zone"], "vol": ["vol_regime"],
                 "trend": ["trend_regime"], "move": ["move_bucket"], "mkt": ["mkt_trend"],
                 "underlying": ["code"], "ko_obs": ["ko_obs"], "size_x_vol": ["gamma_size", "vol_regime"]}
        for nm, cols in specs.items():
            t = E.bucket_table(sk[sk["sample"] != "-"], ["structure", "sample"] + cols)
            t.to_csv(OUT / f"skip_{tag}_{nm}.csv", index=False)

    # 6) 风险厌恶 A 敏感性 & 逐年表
    rows = []
    insr = res[res.window.isin(E.IN_SAMPLE)]
    for A in (3, 10, 30, 100):
        x = insr.assign(c=insr.cost_saved - 0.5 * A * insr.te ** 2).groupby(["structure", "lam", "rule"]).c.mean()
        for (st, lam), g in x.groupby(level=[0, 1]):
            rows.append(dict(A=A, structure=st, lam=lam, best=g.idxmax()[2], ce_bp=g.max() * 1e4))
    pd.DataFrame(rows).to_csv(OUT / "best_rule_by_risk_aversion.csv", index=False)
    for st in ("snowball", "call"):
        b = best[(best.structure == st) & (best.lam == C.COST_BASE)].rule.iloc[0]
        s = res[(res.lam == C.COST_BASE) & (res.rule == b) & (res.structure == st)]
        yr = s[s.side == 1].groupby("window").agg(daily_cost=("daily_cost", "mean"), saved=("cost_saved", "mean"),
                                                  te=("te", "mean"), trades=("n_trades", "mean"))
        yr["saved_pct"] = yr.saved / yr.daily_cost
        out = pd.concat([yr, s.pivot_table(index="window", columns="book", values="d_pnl", aggfunc="mean")], axis=1)
        for c in out.columns:
            if c not in ("saved_pct", "trades"):
                out[c] *= 1e4
        out.round(2).to_csv(OUT / f"yearly_headline_{st}_{b}_{C.cost_label(C.COST_BASE)}.csv")
        # 近1年 分标的
        last = s[s.window == "last1y"].pivot_table(index="name", columns="book",
                                                    values=["daily_pnl", "pnl", "cost_saved", "te"], aggfunc="mean") * 1e4
        last.round(1).to_csv(OUT / f"last1y_by_underlying_{st}_{b}_{C.cost_label(C.COST_BASE)}.csv")

    # 7) 图
    best_base = {st: best[(best.structure == st) & (best.lam == C.COST_BASE)].rule.iloc[0] for st in ("snowball", "call")}
    _plots(res, best_base, paths, vrs)


def _has_pq():
    try:
        import pyarrow  # noqa
        return True
    except ImportError:
        return False


def _plots(res, best_base, paths, vrs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig_dir = OUT / "figs"
    fig_dir.mkdir(exist_ok=True)

    # 前沿：额外风险 TE vs 节省成本（样本内，结构 × 成本）
    a = E.agg(res, E.IN_SAMPLE, ("structure", "lam", "rule"))
    fig, axes = plt.subplots(2, len(C.COST_SCENARIOS), figsize=(6 * len(C.COST_SCENARIOS), 10))
    for i, st in enumerate(("snowball", "call")):
        for j, lam in enumerate(C.COST_SCENARIOS):
            ax = axes[i, j]
            s0 = a[(a.structure == st) & (a.lam == lam)]
            for fam, mk in (("every_", "s"), ("band_", "^"), ("ww_", "o")):
                s = s0[s0.rule.str.startswith(fam)]
                ax.scatter(s.te * 1e4, s.cost_saved * 1e4, marker=mk, label=fam.rstrip("_"))
                for _, r in s.iterrows():
                    ax.annotate(r.rule.replace("band_", "").replace("ww_", "").replace("every_", ""),
                                (r.te * 1e4, r.cost_saved * 1e4), fontsize=6)
            te = np.linspace(0, s0.te.max() * 1e4, 60)
            for A, ls in ((3, ":"), (10, "--"), (30, "-.")):
                ax.plot(te, 0.5 * A * (te * 1e-4) ** 2 * 1e4, "k", ls=ls, lw=0.8, label=f"风险成本 A={A}")
            ax.set_ylim(0, s0.cost_saved.max() * 1e4 * 1.15)
            ax.set(title=f"{'雪球' if st == 'snowball' else '欧式call'} · {C.cost_label(lam)}（样本内平均）",
                   xlabel="额外风险 TE（bp/年）", ylabel="节省成本（bp/年）")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "frontier_in_sample.png", dpi=130)

    # 逐年：节省成本（稳定） vs 方向损益（随机）——以最优 WW 为例
    d = res[(res.lam == C.COST_BASE)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, st in zip(axes, ("snowball", "call")):
        x = d[(d.structure == st) & (d.rule == best_base[st])]
        pv = x.pivot_table(index="window", columns="book", values="d_gross", aggfunc="mean") * 1e4
        pv["节省成本(两方相同)"] = x[x.side == 1].groupby("window").cost_saved.mean() * 1e4
        pv.plot.bar(ax=ax)
        ax.axhline(0, c="k", lw=0.6)
        ax.set(title=f"{'雪球' if st == 'snowball' else '欧式call'} {best_base[st]}：逐年 方向损益 vs 节省成本（bp，6标的平均）",
               xlabel="")
    fig.tight_layout()
    fig.savefig(fig_dir / "yearly_saving_vs_direction.png", dpi=130)

    # 示例路径：中证500 近1年 卖雪球
    key = ("sh000905", "last1y", "snowball", -1)
    if key in paths:
        p = paths[key]
        fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        ax[0].plot(p.index, p.x, label="x = S/S0（敲出后续作，S0 重置）")
        ax[0].axhline(C.SB_KI, c="r", ls="--", lw=0.7)
        ax[0].axhline(C.SB_KO, c="g", ls="--", lw=0.7)
        for t in p.index[p.event != ""]:
            ax[0].axvline(t, c="grey", lw=0.5)
        ax[0].legend()
        b = best_base["snowball"]
        for r in (Rule("daily"), Rule(b, kind="ww", gamma_ra=float(b.split("_g")[1])),
                  Rule("every_5d", kind="every_k", k=5)):
            out = run_rule(p, r, C.COST_BASE, vrs[key[0]])
            ax[1].plot(p.index, out.q * p.S, label=r.name, lw=0.9)
            ax[2].plot(p.index, out.pnl.cumsum() * 1e4, label=r.name)
        ax[1].plot(p.index, p.q_target * p.S, "k:", lw=0.8, label="目标(完全中性)")
        ax[1].set(title="对冲持仓（现金 delta，占名义本金）")
        ax[2].set(title="累计 P&L（bp，含手续费 买万2/卖万7）")
        ax[1].legend(fontsize=8)
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "example_csi500_last1y_short_snowball.png", dpi=130)
    plt.close("all")


if __name__ == "__main__":
    main()
