"""卖出 call 报告的全部数字（读 outputs/report_call/contracts.parquet），写 outputs/report_call/tables/*.csv 和 numbers.json。
python -m report.call_report_data
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "report_call"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
DAILY = "每日对冲"
A = "现任：每日 + 强收不追"
B = "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追"
SETTINGS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


def window_metrics(q, ref=DAILY):
    """q：同一设定、同一成本口径的合约行。返回每条规则 × 窗口的指标（相对 ref）。"""
    r = q[q.rule == ref][["code", "window", "pnl", "err"]].rename(columns={"pnl": "pr", "err": "er"})
    m = q.merge(r, on=["code", "window"])
    g = m.groupby(["rule", "family", "window"])
    out = g.apply(lambda h: pd.Series(dict(
        gain=(h.pnl - h.pr).mean(), gain_med=(h.pnl - h.pr).median(), better=((h.pnl - h.pr) > 0).mean(),
        dcvar5=cvar(h.pnl) - cvar(h.pr), dcvar1=cvar(h.pnl, 0.01) - cvar(h.pr, 0.01),
        err_rel=h.err.mean() / h.er.mean() - 1, err=h.err.mean(), cost=h.cost.mean(), fee=h.fee.mean(), impact=h.impact.mean(),
        trades=h.n_trades.mean(), nd=h.nd_abs.mean() / 100, pnl=h.pnl.mean(), n=len(h)))).reset_index()
    return out


def rule_summary(wm):
    def agg(h):
        n = len(h)
        se = h.gain.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        return pd.Series(dict(gain=h.gain.mean(), lo=h.gain.mean() - stats.t.ppf(0.975, n - 1) * se if n > 1 else np.nan,
                              pos=int((h.gain > 1e-9).sum()), n_win=n, worst=h.gain.min(), best=h.gain.max(),
                              dcvar5=h.dcvar5.mean(), dcvar5_min=h.dcvar5.min(), dcvar1=h.dcvar1.mean(), better=h.better.mean(),
                              gain_med=h.gain_med.mean(), err_rel=h.err_rel.mean(), err=h.err.mean(), cost=h.cost.mean(), fee=h.fee.mean(),
                              impact=h.impact.mean(), trades=h.trades.mean(), nd=h.nd.mean(), pnl=h.pnl.mean()))
    return wm.groupby(["rule", "family"]).apply(agg).reset_index()


def main():
    d = pd.read_parquet(OUT / "contracts.parquet")
    d["ratio"] = d.rv / d.iv0          # 实现波动 ÷ 起息日 vol（卖出价格用的 vol）；2026-11-05 起不再用存续期内逐日 vol 的平均
    N = {}
    # 1) 前沿：711 只 1 月起息，2018–近 1 年，两种成本口径
    for sc in ["主口径", "只算手续费"]:
        q = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == sc) & d.window.isin(W18)]
        wm = window_metrics(q)
        wm.to_csv(TAB / f"windows_{sc}.csv", index=False, encoding="utf-8-sig")
        s = rule_summary(wm)
        # 相对规则 A
        wa = window_metrics(q, ref=A)
        sa = wa.groupby("rule").agg(vsA=("gain", "mean"), vsA_pos=("gain", lambda v: int((v > 1e-9).sum())),
                                    vsA_cvar5=("dcvar5", "mean")).reset_index()
        s = s.merge(sa, on="rule")
        s.to_csv(TAB / f"frontier_{sc}.csv", index=False, encoding="utf-8-sig")
        # 近 1 年单列
        last = wm[wm.window == "last1y"].copy()
        last.to_csv(TAB / f"last1y_{sc}.csv", index=False, encoding="utf-8-sig")
        # 2016–2017
        q2 = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == sc) & d.window.isin(["2016", "2017"])]
        rule_summary(window_metrics(q2)).to_csv(TAB / f"early_{sc}.csv", index=False, encoding="utf-8-sig")
    # 2) 三种设定 × 三种成本口径（关键规则）
    rows = []
    for sample, kind in SETTINGS:
        for sc in ["主口径", "只算手续费", "整本账 3000 万"]:
            q = d[(d["sample"] == sample) & (d.kind == kind) & (d.scenario == sc) & ~d.window.isin(["2016", "2017"])]
            if q.empty or q[q.rule == B].empty:
                continue
            s = rule_summary(window_metrics(q))
            sa = window_metrics(q, ref=A)
            for r in (A, B):
                x = s[s.rule == r].iloc[0]
                y = sa[sa.rule == r]
                rows.append(dict(setting=f"{sample} · {kind}", scenario=sc, rule=r, gain=x.gain, pos=f"{int(x.pos)}/{int(x.n_win)}",
                                 worst=x.worst, dcvar5=x.dcvar5, vsA=y.gain.mean(), vsA_pos=f"{int((y.gain > 1e-9).sum())}/{len(y)}",
                                 vsA_cvar5=y.dcvar5.mean(), cost=x.cost, trades=x.trades))
    pd.DataFrame(rows).to_csv(TAB / "settings.csv", index=False, encoding="utf-8-sig")
    # 3) 合约级：711 1 月起息 主口径
    q = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == "主口径") & d.window.isin(W18)].copy()
    base = q[q.rule == DAILY].set_index(["code", "window"])
    comp = ["opt_gamma", "opt_theta", "opt_vega", "opt_resid", "delta_net", "fin", "prem_int", "fee", "impact", "pnl"]
    att = []
    for r in (DAILY, A, B):
        s = q[q.rule == r]
        for lab, sub in [("全部（2018–近1年）", s), ("近 1 年", s[s.window == "last1y"]),
                         ("RV > 起息日 vol", s[s.ratio > 1]), ("RV ≤ 起息日 vol", s[s.ratio <= 1])]:
            g = sub[comp].mean()
            att.append(dict(rule=r, group=lab, n=len(sub), gamma=g.opt_gamma, theta=g.opt_theta, vega=g.opt_vega, resid=g.opt_resid,
                            delta_net=g.delta_net, fin=g.fin + g.prem_int, fee=-g.fee, impact=-g.impact, total=g.pnl))
    pd.DataFrame(att).to_csv(TAB / "attribution.csv", index=False, encoding="utf-8-sig")
    # 差额分解（规则 − 每日对冲）
    dec = []
    for r in (A, B):
        s = q[q.rule == r].set_index(["code", "window"])
        j = s.join(base[["delta_net", "fin", "prem_int", "fee", "impact", "pnl"]], rsuffix="_d")
        for lab, sub in [("全部（2018–近1年）", j), ("近 1 年", j[j.index.get_level_values(1) == "last1y"]),
                         ("RV > 起息日 vol", j[j.ratio > 1]), ("RV ≤ 起息日 vol", j[j.ratio <= 1])]:
            dec.append(dict(rule=r, group=lab, exposure=(sub.delta_net - sub.delta_net_d).mean(),
                            fee_saved=(sub.fee_d - sub.fee).mean(), impact_saved=(sub.impact_d - sub.impact).mean(),
                            fin=((sub.fin + sub.prem_int) - (sub.fin_d + sub.prem_int_d)).mean(), total=(sub.pnl - sub.pnl_d).mean(),
                            better=((sub.pnl - sub.pnl_d) > 0).mean()))
    pd.DataFrame(dec).to_csv(TAB / "gain_decomp.csv", index=False, encoding="utf-8-sig")
    # 4) 按 RV / 定价 vol 分五档（合约数相等）
    qq = q[q.rule.isin([DAILY, A, B])].copy()
    cut = pd.qcut(q[q.rule == DAILY].set_index(["code", "window"]).ratio, 5, labels=False)
    qq["rb"] = qq.set_index(["code", "window"]).index.map(cut)
    edges = np.quantile(q[q.rule == DAILY].ratio, [0, .2, .4, .6, .8, 1])
    rr = []
    for k in range(5):
        h = qq[qq.rb == k]
        hd = h[h.rule == DAILY].set_index(["code", "window"])
        row = dict(bucket=k, lo=edges[k], hi=edges[k + 1], n=len(hd), daily_pnl=hd.pnl.mean(),
                   gamma=hd.opt_gamma.mean(), theta=hd.opt_theta.mean())
        for tag, r in (("A", A), ("B", B)):
            hr = h[h.rule == r].set_index(["code", "window"])
            dd = hr.pnl - hd.pnl.reindex(hr.index)
            row[f"gain_{tag}"] = dd.mean(); row[f"better_{tag}"] = (dd > 0).mean()
            row[f"exp_{tag}"] = (hr.delta_net - hd.delta_net.reindex(hr.index)).mean()
            row[f"cost_{tag}"] = ((hd.fee + hd.impact).reindex(hr.index) - (hr.fee + hr.impact)).mean()
        rr.append(row)
    pd.DataFrame(rr).to_csv(TAB / "rv_buckets.csv", index=False, encoding="utf-8-sig")
    # 5) 按起息时流动性（20 日均成交额）分档：成本与增益
    lq = []
    cutl = pd.qcut(q[q.rule == DAILY].set_index(["code", "window"]).adv0.rank(method="first"), 5, labels=False)
    qq["lb"] = qq.set_index(["code", "window"]).index.map(cutl)
    for k in range(5):
        h = qq[qq.lb == k]
        hd = h[h.rule == DAILY].set_index(["code", "window"])
        row = dict(bucket=k, adv_med=hd.adv0.median() / 1e8, n=len(hd), fee_daily=hd.fee.mean(), impact_daily=hd.impact.mean())
        for tag, r in (("A", A), ("B", B)):
            hr = h[h.rule == r].set_index(["code", "window"])
            row[f"gain_{tag}"] = (hr.pnl - hd.pnl.reindex(hr.index)).mean()
            row[f"cost_{tag}"] = (hr.fee + hr.impact).mean()
        lq.append(row)
    pd.DataFrame(lq).to_csv(TAB / "liquidity.csv", index=False, encoding="utf-8-sig")
    # 5b) 资金成本并入 theta：每日对冲按实现 / 定价波动五等分的完整拆分；各规则的归因（资金成本之差并入敞口）
    q["fund"] = q.fin + q.prem_int
    qd = q[q.rule == DAILY].copy()
    qd["theta_f"] = qd.opt_theta + qd.fund
    qd["b"] = pd.qcut(qd.ratio, 5, labels=False)
    rvd = qd.groupby("b").agg(lo=("ratio", "min"), hi=("ratio", "max"), n=("pnl", "size"), gamma=("opt_gamma", "mean"),
                              theta=("theta_f", "mean"), vega=("opt_vega", "mean"), resid=("opt_resid", "mean"),
                              delta_net=("delta_net", "mean"), fee=("fee", "mean"), impact=("impact", "mean"), total=("pnl", "mean")).reset_index()
    rvd["gt"] = rvd.gamma + rvd.theta
    rvd["cost"] = rvd.fee + rvd.impact
    allrow = dict(b=-1, lo=qd.ratio.min(), hi=qd.ratio.max(), n=len(qd), gamma=qd.opt_gamma.mean(), theta=qd.theta_f.mean(),
                  vega=qd.opt_vega.mean(), resid=qd.opt_resid.mean(), delta_net=qd.delta_net.mean(), fee=qd.fee.mean(),
                  impact=qd.impact.mean(), total=qd.pnl.mean())
    allrow["gt"], allrow["cost"] = allrow["gamma"] + allrow["theta"], allrow["fee"] + allrow["impact"]
    rvd = pd.concat([rvd, pd.DataFrame([allrow])], ignore_index=True)
    chk = (rvd.gamma + rvd.theta + rvd.vega + rvd.resid + rvd.delta_net - rvd.fee - rvd.impact - rvd.total).abs().max()
    assert chk < 1e-6, chk
    rvd.to_csv(TAB / "rv_daily_decomp.csv", index=False, encoding="utf-8-sig")
    bd = qd.set_index(["code", "window"])
    ra = []
    for (r, fam), h in q.groupby(["rule", "family"]):
        h = h.set_index(["code", "window"])
        b0 = bd.reindex(h.index)
        dn_adj = h.delta_net + (h.fund - b0.fund)                          # 资金成本之差并入 delta 净额 / 敞口
        gain = h.pnl - b0.pnl
        hi = h.ratio > 1
        ra.append(dict(rule=r, family=fam, delta_net=dn_adj.mean(), fee=h.fee.mean(), impact=h.impact.mean(), total=h.pnl.mean(),
                       exposure=(dn_adj - b0.delta_net).mean(), fee_saved=(b0.fee - h.fee).mean(), impact_saved=(b0.impact - h.impact).mean(),
                       gain=gain.mean(), gain_hi=gain[hi].mean(), gain_lo=gain[~hi].mean(), n_hi=int(hi.sum()), n_lo=int((~hi).sum())))
    ra = pd.DataFrame(ra)
    common = qd.opt_gamma.mean() + qd.theta_f.mean() + qd.opt_vega.mean() + qd.opt_resid.mean()
    chk = (common + ra.delta_net - ra.fee - ra.impact - ra.total).abs().max()
    chk2 = (ra.exposure + ra.fee_saved + ra.impact_saved - ra.gain).abs().max()
    assert chk < 1e-6 and chk2 < 1e-6, (chk, chk2)
    ra.sort_values("gain", ascending=False).to_csv(TAB / "rule_attrib.csv", index=False, encoding="utf-8-sig")
    # 6) 合约级分布（直方图用）
    j = q[q.rule.isin([A, B])][["code", "window", "rule", "dpnl", "ratio"]]
    j.to_csv(TAB / "contract_gain.csv", index=False, encoding="utf-8-sig")
    print("done")


if __name__ == "__main__":
    main()
