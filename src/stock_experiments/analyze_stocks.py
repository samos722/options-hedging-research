"""个股结果汇总：读 outputs/stocks/ 下的原始结果，输出汇总表与图。"""
import numpy as np
import pandas as pd

from . import config as C
from .experiments import BOOKS, IN_SAMPLE, OUT_SAMPLE, RISK_AVERSION as A0
from .stock_pipeline import OUT, HS, stock_attrs
from .fetch_stocks import INFO_FILE

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)


def load_runs():
    r = pd.read_parquet(OUT / "runs.parquet")
    for c in ("code", "window", "structure", "rule"):
        r[c] = r[c].astype(str)
    r["sample"] = np.where(r.window.isin(IN_SAMPLE), "in", np.where(r.window.isin(OUT_SAMPLE), "out", "-"))
    r["book"] = [BOOKS[(s, int(d))] for s, d in zip(r.structure, r.side)]
    r["cost_saved"] = r.daily_cost - r.cost
    r["d_pnl"] = r.pnl - r.daily_pnl
    r["ce_sym"] = r.cost_saved - 0.5 * A0 * r.te ** 2
    r["vol_bucket"] = pd.cut(r.vol_avg, [0, 0.30, 0.45, 9], labels=["vol<30%", "vol 30-45%", "vol>45%"]).astype(str)
    attrs = pd.DataFrame(stock_attrs(pd.read_csv(INFO_FILE, dtype={"code": str}))).T
    return r.merge(attrs, left_on="code", right_index=True, how="left")


def agg(d, by):
    g = d.groupby(by, observed=True)
    out = g.agg(n=("te", "size"), daily_cost=("daily_cost", "mean"), cost_saved=("cost_saved", "mean"),
                te=("te", "mean"), ce_sym=("ce_sym", "mean"), ce_sym_med=("ce_sym", "median"),
                win=("ce_sym", lambda s: (s > 0).mean()), d_gross=("d_gross", "mean"),
                n_trades=("n_trades", "mean"), p99_net=("p99_net", "mean")).reset_index()
    out["saved_pct"] = out.cost_saved / out.daily_cost
    for c in ("daily_cost", "cost_saved", "te", "ce_sym", "ce_sym_med", "d_gross"):
        out[c] *= 1e4
    return out


def skip_table(lam=C.COST_BASE, A=A0, by_window=False):
    s = pd.read_csv(OUT / "skip_suffstats.csv")
    if by_window:
        s = s.rename(columns={"window": "_w"}).assign(sample=lambda d: d._w)
    s = s.groupby(["structure", "sample", "combo", "bucket"], as_index=False).sum(numeric_only=True)
    rows = []
    scale = 1.0                         # S 已在基准成本（实际手续费）下计算
    for r in s.itertuples(index=False):
        rec = dict(structure=r.structure, sample=r.sample, combo=r.combo, bucket=r.bucket)
        best, bh = 0.0, 0
        for h in HS:
            n = getattr(r, f"n{h}")
            if n < 30:
                continue
            S = getattr(r, f"sumS{h}") / n * scale * 1e4
            X = getattr(r, f"sumX{h}") / n * 1e4
            EX2 = getattr(r, f"sumX2_{h}") / n * 1e8
            sd = np.sqrt(max(EX2 - X ** 2, 0))
            RC = 0.5 * A * EX2 * 1e-4
            ce = S - RC
            rec.update({f"n{h}": n, f"S{h}": S, f"RC{h}": RC, f"CE{h}": ce, f"X{h}": X,
                        f"X{h}_t": X / (sd / np.sqrt(n)) if sd > 0 else np.nan})
            if ce > best:
                best, bh = ce, h
        rec["h_star"] = bh
        rows.append(rec)
    return pd.DataFrame(rows)


def horizon_summary():
    hz = pd.read_csv(OUT / "horizon_by_stock.csv", dtype={"code": str})
    attrs = pd.DataFrame(stock_attrs(pd.read_csv(INFO_FILE, dtype={"code": str}))).T
    hz = hz.merge(attrs, left_on="code", right_index=True, how="left")
    rows = []
    for k in range(2, 8):
        v, z = hz[f"VR{k}"].dropna(), hz[f"VRz{k}"].dropna()
        rows.append(dict(k=k, n=len(v), VR_mean=v.mean(), VR_median=v.median(), VR_p10=v.quantile(.1),
                         VR_p90=v.quantile(.9), share_trend_sig=(z > 1.96).mean(),
                         share_revert_sig=(z < -1.96).mean()))
    overall = pd.DataFrame(rows)
    yearly = pd.DataFrame({y: hz[f"VR5_{y}"].describe()[["count", "mean", "50%"]]
                           for y in range(2018, 2027) if f"VR5_{y}" in hz}).T
    by_board = hz.groupby("board")[["VR3", "VR5", "VRz5"]].median()
    by_ind = hz.groupby("industry").agg(n=("VR5", "size"), VR5=("VR5", "median"), VRz5=("VRz5", "median"))
    pred = pd.read_csv(OUT / "vr_pred_points.csv", dtype={"code": str})
    rho = pred[["vr_past", "vr_fwd"]].corr("spearman").iloc[0, 1]
    # 年度 VR5 截面均值的自相关：今年趋势 → 明年趋势？
    ycols = [f"VR5_{y}" for y in range(2018, 2026) if f"VR5_{y}" in hz]
    yy = [hz[[a, b]].dropna().corr("spearman").iloc[0, 1] for a, b in zip(ycols[:-1], ycols[1:])]
    return overall, yearly, by_board, by_ind, rho, yy


def main():
    r = load_runs()
    out = OUT
    smp = r[r["sample"] != "-"]

    # 1) 规则网格（中性口径）
    grid_rules = r.rule[~r.rule.str.contains(r"\+")].unique()
    g = agg(smp[smp.rule.isin(grid_rules)], ["structure", "lam", "rule", "sample"])
    g.to_csv(out / "rule_grid_summary.csv", index=False)
    # 2) 样本内选 γ
    ins = g[(g["sample"] == "in") & g.rule.str.match(r"^ww_g\d+$")]
    best = ins.loc[ins.groupby(["structure", "lam"]).ce_sym.idxmax()][["structure", "lam", "rule", "ce_sym"]]
    best.to_csv(out / "best_ww_in_sample.csv", index=False)
    # A 敏感性
    rows = []
    for A in (3, 10, 30, 100):
        x = smp[(smp["sample"] == "in") & smp.rule.isin(grid_rules)].assign(
            c=lambda d: d.cost_saved - 0.5 * A * d.te ** 2).groupby(["structure", "lam", "rule"]).c.mean()
        for (st, lam), gg in x.groupby(level=[0, 1]):
            rows.append(dict(A=A, structure=st, lam=lam, best=gg.idxmax()[2], ce_bp=gg.max() * 1e4))
    pd.DataFrame(rows).to_csv(out / "best_rule_by_risk_aversion.csv", index=False)
    # 3) 条件叠加（基准成本）
    base = smp[smp.lam == C.COST_BASE]
    cond = agg(base[base.rule.str.startswith(("ww_g30", "ww_g100", "daily"))], ["structure", "rule", "sample"])
    cond.to_csv(out / "conditional_summary.csv", index=False)
    condb = agg(base[base.rule.str.startswith(("ww_g30", "ww_g100", "daily"))], ["book", "rule", "sample"])
    condb.to_csv(out / "conditional_by_book.csv", index=False)
    # 4) 逐年 & 近 1 年
    bmap = {st: best[(best.structure == st) & (best.lam == C.COST_BASE)].rule.iloc[0] for st in ("snowball", "call")}
    yr = pd.concat([agg(r[(r.lam == C.COST_BASE) & (r.structure == st) & (r.rule == b)], ["structure", "window"])
                    .assign(rule=b) for st, b in bmap.items()])
    yr.to_csv(out / "yearly_headline.csv", index=False)
    ybook = pd.concat([r[(r.lam == C.COST_BASE) & (r.structure == st) & (r.rule == b)]
                       .groupby(["book", "window"]).d_pnl.mean().mul(1e4).unstack(0) for st, b in bmap.items()], axis=1)
    ybook.to_csv(out / "yearly_direction_by_book.csv")
    # 5) 按标的属性：最优规则是否不同（行业/板块/市值/波动率）
    for attr in ("board", "size", "industry", "vol_bucket"):
        a = agg(base[base.rule.isin(grid_rules)], ["structure", attr, "rule", "sample"])
        a.to_csv(out / f"rule_by_{attr}.csv", index=False)
    # 6) 跳过对冲分桶
    skip_table().to_csv(out / f"skip_{C.cost_label(C.COST_BASE)}.csv", index=False)
    for h in (1, 3, 5):
        stability_table(h=h).to_csv(out / f"stability_h{h}.csv", index=False)
    # 7) t+k
    overall, yearly, by_board, by_ind, rho, yy = horizon_summary()
    overall.to_csv(out / "horizon_vr_overall.csv", index=False)
    yearly.to_csv(out / "horizon_vr5_yearly.csv")
    by_board.to_csv(out / "horizon_vr_by_board.csv")
    by_ind.to_csv(out / "horizon_vr_by_industry.csv")
    pd.DataFrame({"pooled_spearman_past120_fwd60": [rho], "yearly_rank_autocorr": [yy]}).to_csv(
        out / "horizon_vr_predictability.csv", index=False)
    _plots(r, g, bmap, overall)
    print(best.to_string(index=False))
    print(overall.round(3).to_string(index=False))
    print("VR 可预测性 spearman", round(rho, 3), "逐年秩自相关", np.round(yy, 3))


def _plots(r, g, bmap, overall):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fd = OUT / "figs"
    fd.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, len(C.COST_SCENARIOS), figsize=(6 * len(C.COST_SCENARIOS), 10))
    for i, st in enumerate(("snowball", "call")):
        for j, lam in enumerate(C.COST_SCENARIOS):
            ax = axes[i, j]
            s0 = g[(g.structure == st) & (g.lam == lam) & (g["sample"] == "in")]
            for fam, mk in (("every_", "s"), ("band_", "^"), ("ww_", "o")):
                s = s0[s0.rule.str.startswith(fam)]
                ax.scatter(s.te, s.cost_saved, marker=mk, label=fam.rstrip("_"))
                for _, q in s.iterrows():
                    ax.annotate(q.rule.split("_", 1)[1], (q.te, q.cost_saved), fontsize=6)
            te = np.linspace(0, s0.te.max(), 60)
            for A, ls in ((3, ":"), (10, "--"), (30, "-.")):
                ax.plot(te, 0.5 * A * (te * 1e-4) ** 2 * 1e4, "k", ls=ls, lw=0.8, label=f"风险成本 A={A}")
            ax.set_ylim(0, s0.cost_saved.max() * 1.15)
            ax.set(title=f"{'雪球' if st == 'snowball' else '欧式call'} · {C.cost_label(lam)}（个股，样本内平均）",
                   xlabel="额外风险 TE（bp/年）", ylabel="节省成本（bp/年）")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "frontier_in_sample.png", dpi=130)

    hz = pd.read_csv(OUT / "horizon_by_stock.csv")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for k in (2, 3, 5, 7):
        ax[0].hist(hz[f"VR{k}"].dropna(), bins=60, histtype="step", label=f"k={k}")
    ax[0].axvline(1, c="k", lw=0.8)
    ax[0].set(title="963 只个股 VR(k) 截面分布（2018 至今）", xlabel="VR(k)")
    ax[0].legend()
    yc = [c for c in hz.columns if c.startswith("VR5_")]
    ax[1].boxplot([hz[c].dropna() for c in yc], labels=[c[4:] for c in yc], showfliers=False)
    ax[1].axhline(1, c="k", lw=0.8)
    ax[1].set(title="逐年 VR(5) 截面分布：整体随年份切换")
    fig.tight_layout()
    fig.savefig(fd / "horizon_vr.png", dpi=130)

    d = r[(r.lam == C.COST_BASE)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, st in zip(axes, ("snowball", "call")):
        x = d[(d.structure == st) & (d.rule == bmap[st])]
        pv = x.pivot_table(index="window", columns="book", values="d_gross", aggfunc="mean") * 1e4
        pv["节省成本(两方相同)"] = x[x.side == 1].groupby("window").cost_saved.mean() * 1e4
        pv.plot.bar(ax=ax)
        ax.axhline(0, c="k", lw=0.6)
        ax.set(title=f"{'雪球' if st == 'snowball' else '欧式call'} {bmap[st]}：逐年 方向损益 vs 节省成本（bp，个股平均）", xlabel="")
    fig.tight_layout()
    fig.savefig(fd / "yearly_saving_vs_direction.png", dpi=130)
    plt.close("all")




# ───────────────────── 稳健性：逐年稳定 + 多重检验 ─────────────────────
def stability_table(lam=C.COST_BASE, A=A0, h=3):
    """每个条件桶（显著性一律用"年"为样本的保守 t，再做 BH）：
      · 逐年 CE_h（中性口径）>0 的年份占比 → 结论（可放宽 / 必须对冲）是否年年成立
      · 方向项 X_h 的逐年符号一致性 + 全样本 t 值；再用 Benjamini–Hochberg 控制 FDR(10%)
    只有"逐年稳定"且"FDR 后仍显著"的方向结论才算可事先识别。"""
    from scipy.stats import norm
    yt = skip_table(lam, A, by_window=True)
    pooled = skip_table(lam, A)
    pooled = pooled[pooled["sample"].isin(["in", "out"])]
    allp = (pd.read_csv(OUT / "skip_suffstats.csv")
            .groupby(["structure", "combo", "bucket"], as_index=False).sum(numeric_only=True))
    rows = []
    for (st, combo, bucket), g in yt.groupby(["structure", "combo", "bucket"]):
        g = g.dropna(subset=[f"CE{h}"])
        if len(g) < 4:
            continue
        a = allp[(allp.structure == st) & (allp.combo == combo) & (allp.bucket == bucket)].iloc[0]
        n = a[f"n{h}"]
        X = a[f"sumX{h}"] / n
        sd = np.sqrt(max(a[f"sumX2_{h}"] / n - X ** 2, 0))
        t = X / (sd / np.sqrt(n)) if sd > 0 else np.nan
        S = a[f"sumS{h}"] / n
        RC = 0.5 * A * a[f"sumX2_{h}"] / n
        rows.append(dict(structure=st, combo=combo, bucket=bucket, years=len(g), n=n,
                         CE_all_bp=(S - RC) * 1e4,
                         ce_pos_share=(g[f"CE{h}"] > 0).mean(),
                         ce_min_year=g.loc[g[f"CE{h}"].idxmin(), "sample"], ce_min_bp=g[f"CE{h}"].min(),
                         X_bp=X * 1e4, X_t_naive=t, X_pos_share=(g[f"X{h}"] > 0).mean(),
                         # 保守 t：以"年"为独立样本（同日跨股票、重叠窗口都高度相关，逐笔 t 严重高估）
                         X_t=g[f"X{h}"].mean() / (g[f"X{h}"].std(ddof=1) / np.sqrt(len(g))),
                         ))
        rows[-1]["p"] = 2 * (1 - norm.cdf(abs(rows[-1]["X_t"]))) if np.isfinite(rows[-1]["X_t"]) else 1.0
    df = pd.DataFrame(rows)
    # Benjamini–Hochberg
    m = len(df)
    order = df.p.rank(method="first")
    df["bh_crit"] = order / m * 0.10
    sig = df.sort_values("p")
    passed = (sig.p <= sig.bh_crit).values
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    df["X_fdr_sig"] = df.p <= (sig.p.iloc[k - 1] if k else -1)
    df["robust_relax"] = df.ce_pos_share >= 0.8          # ≥80% 的年份"放宽 h 天"仍正
    df["robust_hedge"] = df.ce_pos_share <= 0.2
    df["X_consistent"] = (df.X_pos_share >= 0.8) | (df.X_pos_share <= 0.2)
    return df


if __name__ == "__main__":
    main()
