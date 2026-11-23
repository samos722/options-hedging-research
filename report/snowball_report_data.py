"""卖出雪球报告的表（读 outputs/report_snowball/contracts.parquet、nolimit_*.parquet），写 outputs/report_snowball/tables/*.csv。
不续作：每行是一份雪球，从起息跟到敲出或到期（结束当天平掉对冲）；"窗口"= 起息批次（每年 1 月、7 月、近 1 年）。
python report/snowball_report_data.py
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report_snowball import R_NAME, C48, D48, INC_NAME  # noqa: E402

OUT = ROOT / "outputs" / "report_snowball"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
DAILY = "每日对冲"
A, B = R_NAME, C48
SETTINGS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]
# 第 48 步事先定的检验窗口（起息 2021 以后；src/p3_step27.TEST）
TEST = {("711", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"], ("711", "7 月起息"): ["2021-07", "2022-07", "2023-07", "2024-07"],
        ("另外249", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"]}
CATS = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出",
        "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


def window_metrics(q, ref=DAILY):
    """q：同一设定、同一成本口径的合约行。返回每条规则 × 窗口的指标（相对 ref）。"""
    r = q[q.rule == ref][["code", "window", "pnl", "err", "n_trades", "cost"]].rename(columns={"pnl": "pr", "err": "er", "n_trades": "ntr", "cost": "cr"})
    m = q.merge(r, on=["code", "window"])
    g = m.groupby(["rule", "family", "window"])
    out = g.apply(lambda h: pd.Series(dict(
        gain=(h.pnl - h.pr).mean(), gain_med=(h.pnl - h.pr).median(), better=((h.pnl - h.pr) > 0).mean(),
        dcvar5=cvar(h.pnl) - cvar(h.pr), dcvar1=cvar(h.pnl, 0.01) - cvar(h.pr, 0.01),
        err_rel=h.err.mean() / h.er.mean() - 1, err=h.err.mean(), cost=h.cost.mean(), fee=h.fee.mean(), impact=h.impact.mean(),
        trades=h.n_trades.mean(), trades_rel=h.n_trades.mean() / h.ntr.mean() - 1, dcost=(h.cost - h.cr).mean(),
        nd=h.nd_abs.mean() / 100, pnl=h.pnl.mean(), n=len(h)))).reset_index()
    return out


def rule_summary(wm):
    def agg(h):
        n = len(h)
        se = h.gain.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        q = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
        return pd.Series(dict(gain=h.gain.mean(), lo=h.gain.mean() - q * se, hi=h.gain.mean() + q * se,
                              pos=int((h.gain > 1e-9).sum()), n_win=n, worst=h.gain.min(), best=h.gain.max(),
                              dcvar5=h.dcvar5.mean(), dcvar5_min=h.dcvar5.min(), dcvar1=h.dcvar1.mean(), better=h.better.mean(),
                              gain_med=h.gain_med.mean(), err_rel=h.err_rel.mean(), err=h.err.mean(), cost=h.cost.mean(), fee=h.fee.mean(),
                              impact=h.impact.mean(), trades=h.trades.mean(), trades_rel=h.trades_rel.mean(), dcost=h.dcost.mean(),
                              nd=h.nd.mean(), pnl=h.pnl.mean()))
    return wm.groupby(["rule", "family"]).apply(agg).reset_index()


def elig_lists():
    L = {}
    for f in sorted(glob.glob(str(ROOT / "data" / "margin_underlying_sz" / "*.csv"))):
        t = pd.Timestamp(f[-12:-4])
        d = pd.read_csv(f, dtype={"证券代码": str})
        L[(t.year, t.month)] = set(d.loc[d["融资标的"] == "Y", "证券代码"])
    return L


def start_month(w):
    if w == "last1y":
        return (2025, 10)
    if w.endswith("-07"):
        return (int(w[:4]), 7)
    return (int(w), 1)


def cat(r):
    if r.end == "open":
        return CATS[7]
    if r.end == "MAT":
        return CATS[6] if r.ki else CATS[5]
    if r.ki:
        return CATS[4]
    m = int(round(r.life / 21))
    return CATS[0] if m <= 1 else (CATS[1] if m <= 3 else (CATS[2] if m <= 6 else CATS[3]))


def main():
    d = pd.read_parquet(OUT / "contracts.parquet")
    d["ratio"] = d.rv / d.iv0          # 实现波动 ÷ 起息日 vol（卖出价格用的 vol）；2026-11-05 起不再用存续期内逐日 vol 的平均
    d["ko"] = d.end == "KO"
    d["cat"] = d.apply(cat, axis=1)
    L = elig_lists()
    d["elig"] = [c in L.get(start_month(w), set()) for c, w in zip(d.code, d.window)]
    # 1) 前沿：711 只 1 月起息，2018–近 1 年，两种成本口径；另报相对 A、2016–2017、近 1 年
    for sc in ["主口径", "只算手续费"]:
        q = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == sc) & d.window.isin(W18)]
        wm = window_metrics(q)
        wm.to_csv(TAB / f"windows_{sc}.csv", index=False, encoding="utf-8-sig")
        s = rule_summary(wm)
        wa = window_metrics(q, ref=A)
        sa = wa.groupby("rule").agg(vsA=("gain", "mean"), vsA_pos=("gain", lambda v: int((v > 1e-9).sum())),
                                    vsA_cvar5=("dcvar5", "mean")).reset_index()
        s = s.merge(sa, on="rule")
        s.to_csv(TAB / f"frontier_{sc}.csv", index=False, encoding="utf-8-sig")
        wm[wm.window == "last1y"].to_csv(TAB / f"last1y_{sc}.csv", index=False, encoding="utf-8-sig")
        q2 = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == sc) & d.window.isin(["2016", "2017"])]
        rule_summary(window_metrics(q2)).to_csv(TAB / f"early_{sc}.csv", index=False, encoding="utf-8-sig")
    # 2) 三种设定 × 三种成本口径（关键规则），全部窗口；相对每日对冲、相对 A
    rows = []
    for sample, kind in SETTINGS:
        for sc in ["主口径", "只算手续费", "整本账 3000 万"]:
            q = d[(d["sample"] == sample) & (d.kind == kind) & (d.scenario == sc) & ~d.window.isin(["2016", "2017"])]
            if q.empty or q[q.rule == B].empty:
                continue
            s = rule_summary(window_metrics(q)).set_index("rule")
            sa = rule_summary(window_metrics(q, ref=A)).set_index("rule")
            for r in (INC_NAME, A, B, D48):
                x, y = s.loc[r], sa.loc[r]
                rows.append(dict(setting=f"{sample} · {kind}", scenario=sc, rule=r, gain=x.gain, lo=x.lo, pos=f"{int(x.pos)}/{int(x.n_win)}",
                                 worst=x.worst, dcvar5=x.dcvar5, err=x.err, err_rel=x.err_rel, cost=x.cost, fee=x.fee, impact=x.impact, trades=x.trades,
                                 vsA=y.gain, vsA_lo=y.lo, vsA_pos=f"{int(y.pos)}/{int(y.n_win)}", vsA_cvar5=y.dcvar5, vsA_err=y.err_rel,
                                 vsA_trades=y.trades_rel, vsA_cost=y.dcost))
    pd.DataFrame(rows).to_csv(TAB / "settings.csv", index=False, encoding="utf-8-sig")
    # 3) 第 48 步事先定的标准（检验窗口 = 起息 2021 以后；同 src/p3_step41.summ）：B 相对 A，另报全部窗口
    crit = []
    for test in (True, False):
        for sc in ["主口径", "只算手续费", "整本账 3000 万"]:
            part = []
            for (smp, kd), wins in TEST.items():
                q = d[(d["sample"] == smp) & (d.kind == kd) & (d.scenario == sc)]
                q = q[q.window.isin(wins)] if test else q[~q.window.isin(["2016", "2017"])]
                assert not q.empty, (smp, kd, sc)
                for r in (B, D48, INC_NAME):
                    wm = window_metrics(q[q.rule.isin([A, r])], ref=A)
                    wm = wm[wm.rule == r]
                    n = len(wm)
                    qt = stats.t.ppf(0.975, n - 1)
                    part.append(dict(test=test, scenario=sc, sample=smp, kind=kd, rule=r, n_win=n, vs=wm.gain.mean(),
                                     lo=wm.gain.mean() - qt * wm.gain.std(ddof=1) / np.sqrt(n), win_pos=int((wm.gain > 1e-9).sum()),
                                     d_cvar5=wm.dcvar5.mean(), err=wm.err_rel.mean(), trades=wm.trades_rel.mean(), d_cost=wm.dcost.mean()))
            part = pd.DataFrame(part)
            for r, h in part.groupby("rule"):
                m = h[(h["sample"] == "711") & (h.kind == "1 月起息")].iloc[0]
                part.loc[h.index, "c1"] = bool((h.vs > 0).all())
                part.loc[h.index, "c2"] = bool(m.lo > 0 and m.win_pos >= (5 if test else 7))
                part.loc[h.index, "c3"] = bool((h.d_cvar5 >= -5).all() and (h.err <= 0.02).all())
            crit.append(part)
    crit = pd.concat(crit)
    crit["better"] = crit.c1.astype(bool) & crit.c2.astype(bool) & crit.c3.astype(bool)
    crit.to_csv(TAB / "criteria.csv", index=False, encoding="utf-8-sig")
    # 4) 归因（711 只 1 月起息，主口径，2018–近 1 年）
    q = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == "主口径") & d.window.isin(W18)].copy()
    base = q[q.rule == DAILY].set_index(["code", "window"])
    comp = ["opt_gamma", "opt_theta", "opt_vega", "opt_event", "opt_resid", "delta_net", "fin", "fee", "impact", "pnl"]
    att = []
    for r in (DAILY, A, B):
        s = q[q.rule == r]
        for lab, sub in [("全部（2018–近1年）", s), ("近 1 年", s[s.window == "last1y"]), ("RV > 起息日 vol", s[s.ratio > 1]), ("RV ≤ 起息日 vol", s[s.ratio <= 1])]:
            g = sub[comp].mean()
            att.append(dict(rule=r, group=lab, n=len(sub), gamma=g.opt_gamma, theta=g.opt_theta, vega=g.opt_vega, event=g.opt_event,
                            resid=g.opt_resid, delta_net=g.delta_net, fin=g.fin, fee=-g.fee, impact=-g.impact, total=g.pnl))
    pd.DataFrame(att).to_csv(TAB / "attribution.csv", index=False, encoding="utf-8-sig")
    # 每日对冲按实现 / 定价波动五等分（资金成本并入 theta）
    qd = q[q.rule == DAILY].copy()
    qd["theta_f"] = qd.opt_theta + qd.fin
    qd["b"] = pd.qcut(qd.ratio, 5, labels=False)
    agg = dict(lo=("ratio", "min"), hi=("ratio", "max"), n=("pnl", "size"), gamma=("opt_gamma", "mean"), theta=("theta_f", "mean"),
               vega=("opt_vega", "mean"), event=("opt_event", "mean"), resid=("opt_resid", "mean"), delta_net=("delta_net", "mean"),
               fee=("fee", "mean"), impact=("impact", "mean"), total=("pnl", "mean"), ko=("ko", "mean"), ki=("ki", "mean"), life=("life", "mean"))
    rvd = qd.groupby("b").agg(**agg).reset_index()
    allrow = qd.assign(b=-1).groupby("b").agg(**agg).reset_index()
    rvd = pd.concat([rvd, allrow], ignore_index=True)
    chk = (rvd.gamma + rvd.theta + rvd.vega + rvd.event + rvd.resid + rvd.delta_net - rvd.fee - rvd.impact - rvd.total).abs().max()
    assert chk < 1e-6, chk
    cut = qd.set_index(["code", "window"]).b
    gb = []
    for r in (A, B):
        h = q[q.rule == r].set_index(["code", "window"])
        dd = h.pnl - base.pnl.reindex(h.index)
        gb.append(dd.groupby(cut.reindex(h.index)).mean().rename(f"gain_{'A' if r == A else 'B'}"))
    rvd = rvd.merge(pd.concat(gb, axis=1), left_on="b", right_index=True, how="left")
    rvd.to_csv(TAB / "rv_daily_decomp.csv", index=False, encoding="utf-8-sig")
    # 各规则相对每日对冲：敞口（delta 净额之差，资金成本之差并入）、省下的手续费、省下的冲击
    bd = qd.set_index(["code", "window"])
    ra = []
    for (r, fam), h in q.groupby(["rule", "family"]):
        h = h.set_index(["code", "window"])
        b0 = bd.reindex(h.index)
        dn_adj = h.delta_net + (h.fin - b0.fin)
        gain = h.pnl - b0.pnl
        hi = h.ratio > 1
        ra.append(dict(rule=r, family=fam, delta_net=dn_adj.mean(), fee=h.fee.mean(), impact=h.impact.mean(), total=h.pnl.mean(),
                       exposure=(dn_adj - b0.delta_net).mean(), fee_saved=(b0.fee - h.fee).mean(), impact_saved=(b0.impact - h.impact).mean(),
                       gain=gain.mean(), gain_hi=gain[hi].mean(), gain_lo=gain[~hi].mean(), n_hi=int(hi.sum()), n_lo=int((~hi).sum())))
    ra = pd.DataFrame(ra)
    common = qd.opt_gamma.mean() + qd.theta_f.mean() + qd.opt_vega.mean() + qd.opt_event.mean() + qd.opt_resid.mean()
    chk = (common + ra.delta_net - ra.fee - ra.impact - ra.total).abs().max()
    chk2 = (ra.exposure + ra.fee_saved + ra.impact_saved - ra.gain).abs().max()
    assert chk < 1e-6 and chk2 < 1e-6, (chk, chk2)
    ra.sort_values("gain", ascending=False).to_csv(TAB / "rule_attrib.csv", index=False, encoding="utf-8-sig")
    # 5) 流动性五等分
    qq = q[q.rule.isin([DAILY, A, B])].copy()
    cutl = pd.qcut(qd.set_index(["code", "window"]).adv0.rank(method="first"), 5, labels=False)
    qq["lb"] = qq.set_index(["code", "window"]).index.map(cutl)
    lq = []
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
    # 6) 封板代价：同一批合约假设涨停能买、跌停能卖
    nl = sorted(OUT.glob("nolimit_*.parquet"))
    if nl:
        n_ = pd.concat([pd.read_parquet(f) for f in nl])
        n_ = n_[n_.window.isin(W18)]
        m = q.merge(n_[["code", "window", "rule", "pnl"]], on=["code", "window", "rule"], suffixes=("", "_nl"))
        lc = m.groupby("rule").apply(lambda h: pd.Series(dict(cost=(h.pnl - h.pnl_nl).mean(), n=len(h)))).reset_index()
        lc.to_csv(TAB / "limitcost.csv", index=False, encoding="utf-8-sig")
    # 7) 只看起息时是两融标的的合约（个股场外期权的标的须在两融名单内）
    el = []
    for sample, kind in SETTINGS:
        for lab, sub in (("全部", d), ("起息时是两融标的", d[d.elig])):
            q2 = sub[(sub["sample"] == sample) & (sub.kind == kind) & (sub.scenario == "主口径") & ~sub.window.isin(["2016", "2017"])]
            s = rule_summary(window_metrics(q2)).set_index("rule")
            sa = rule_summary(window_metrics(q2, ref=A)).set_index("rule")
            el.append(dict(setting=f"{sample} · {kind}", group=lab, n=int((q2.rule == DAILY).sum()), gain_A=s.loc[A].gain, gain_B=s.loc[B].gain,
                           dcvar5_A=s.loc[A].dcvar5, dcvar5_B=s.loc[B].dcvar5, vsA=sa.loc[B].gain, vsA_cvar5=sa.loc[B].dcvar5,
                           vsA_pos=f"{int(sa.loc[B].pos)}/{int(sa.loc[B].n_win)}"))
    pd.DataFrame(el).to_csv(TAB / "elig.csv", index=False, encoding="utf-8-sig")
    # 8) 按结局分：每份合约一个结局
    lg = d[~d.window.isin(["2016", "2017"])].copy()
    lg["impact"] = lg.cost - lg.fee
    key = ["sample", "kind", "code", "window", "scenario"]
    ld = lg[lg.rule == DAILY].set_index(key)
    rows = []
    for (smp, kd, sc), h0 in lg.groupby(["sample", "kind", "scenario"]):
        n_all = int((h0.rule == DAILY).sum())
        for r, h in h0.groupby("rule"):
            hb = h.set_index(key)
            b0 = ld.reindex(hb.index)
            for c in CATS + ["全部"]:
                m = (hb.cat == c) if c != "全部" else np.ones(len(hb), bool)
                x, y = hb[m], b0[m]
                if len(x) == 0:
                    continue
                gain = x.pnl - y.pnl
                rows.append(dict(sample=smp, kind=kd, scenario=sc, rule=r, cat=c, n=len(x), share=len(x) / n_all, life=x.life.mean(),
                                 coupon=x.coupon0.mean(), vol0=x.iv0.mean(), x_end=x.x_end.mean(), ki_day=x.ki_day[x.ki].mean() if x.ki.any() else np.nan,
                                 gamma=x.opt_gamma.mean(), theta=(x.opt_theta + x.fin).mean(), vega=x.opt_vega.mean(), event=x.opt_event.mean(),
                                 resid=x.opt_resid.mean(), delta_net=x.delta_net.mean(), opt=x.opt.mean(), stock=x.stock.mean(), fin=x.fin.mean(),
                                 fee=x.fee.mean(), impact=x.impact.mean(), unwind=x.unwind_cost.mean(), q_end=x.q_end.mean() / 100,
                                 pnl=x.pnl.mean(), pnl_sum=x.pnl.sum(), pnl_sd=x.pnl.std(ddof=1),
                                 pnl_cvar5=cvar(x.pnl) if len(x) >= 20 else np.nan, trades=x.n_trades.mean(), nd=x.nd_abs.mean() / 100,
                                 gain=gain.mean(), gain_sum=gain.sum(), better=(gain > 0).mean(),
                                 exposure=((x.delta_net + x.fin) - (y.delta_net + y.fin)).mean(), fee_saved=(y.fee - x.fee).mean(),
                                 impact_saved=(y.impact - x.impact).mean()))
    lt = pd.DataFrame(rows)
    chk = (lt.gamma + lt.theta + lt.vega + lt.event + lt.resid + lt.delta_net - lt.fee - lt.impact - lt.pnl).abs().max()
    chk2 = (lt.exposure + lt.fee_saved + lt.impact_saved - lt.gain).abs().max()
    assert chk < 1e-6 and chk2 < 1e-6, (chk, chk2)
    lt.to_csv(TAB / "legs_by_outcome.csv", index=False, encoding="utf-8-sig")
    # 逐年：各批起息的合约，结局份数（711 只 1 月起息、每日对冲、主口径）
    y = lg[(lg["sample"] == "711") & (lg.kind == "1 月起息") & (lg.scenario == "主口径") & (lg.rule == DAILY)]
    y.groupby(["window", "cat"]).size().unstack(fill_value=0).reindex(columns=CATS, fill_value=0).to_csv(TAB / "legs_by_year.csv", encoding="utf-8-sig")
    print("done")


if __name__ == "__main__":
    main()
