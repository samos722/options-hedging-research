"""信号时点的汇总（读 outputs/report_timing/contracts_{call,snowball}.parquet；指标照两份报告的 report/*_report_data.py）。

python -m src.p3_timing summary
写 outputs/report_timing/summary_settings.csv（每个版本 × 设定 × 口径：A、B 相对每日对冲，B 相对 A）、
summary_criteria.csv（两份报告原来"B 替换 A"的标准）、summary_last1y.csv（近 1 年一批，四个版本，含 14:30 保住的比例）。
"""
import numpy as np
import pandas as pd
from scipy import stats

from .p3_timing import LAST1Y_ONLY, OUT, _load_report_module

SETTINGS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]
EARLY = ["2016", "2017"]
SCENS = ["主口径", "只算手续费"]
VORDER = ["close", "1430", "1430bs", "1430hf", "1430hf_only", "1430s_cut", "lag1", "none"]
VNAME = {"close": "收盘版", "1430": "14:30 版（新浪）", "1430bs": "14:30 版（baostock）", "1430hf": "14:30 版（新浪 + HF）",
         "1430hf_only": "14:30 版（只用 HF，截到 08-06）", "1430s_cut": "14:30 版（只用新浪，截到 08-06）", "lag1": "昨日收盘版", "none": "不用信号"}


def _rel(M, q, rule, ref):
    wm = M.window_metrics(q[q.rule.isin([ref, rule])], ref=ref)
    wm = wm[wm.rule == rule]
    n = len(wm)
    lo = wm.gain.mean() - stats.t.ppf(0.975, n - 1) * wm.gain.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(gain=wm.gain.mean(), lo=lo, pos=int((wm.gain > 1e-9).sum()), n_win=n, worst=wm.gain.min(),
                dcvar5=wm.dcvar5.mean(), err_rel=wm.err_rel.mean(), better=wm.better.mean(), n_contracts=int(wm.n.sum()))


def main():
    mods = {"call": _load_report_module("call_report_data"), "snowball": _load_report_module("snowball_report_data")}
    rows, crit, last, bywin = [], [], [], []
    for rep, M in mods.items():
        d = pd.read_parquet(OUT / f"contracts_{rep}.parquet")
        A, B, DAILY = M.A, M.B, M.DAILY
        base_b = "Zakamouline γ1000 + 上限 5%" if rep == "call" else None          # call 规则 B 不加信号时的带
        pairs = [("A vs 每日", A, DAILY), ("B vs 每日", B, DAILY), ("B vs A", B, A)]
        if base_b:
            pairs.append(("带（无信号）vs 每日", base_b, DAILY))
        # 每日对冲不受信号影响：各版本应完全相同
        dd = d[d.rule == DAILY].pivot_table(index=["sample", "kind", "code", "window", "scenario"], columns="variant", values="pnl")
        for v in dd.columns:
            if v != "close":
                diff = (dd[v] - dd["close"]).abs().max()
                assert not diff > 1e-6, (rep, v, diff)
        variants = [v for v in VORDER if v in set(d.variant)]
        is20 = d.window.map(lambda w: w == "last1y" or int(w[:4]) >= 2020)
        full = [v for v in variants if v not in LAST1Y_ONLY and v != "1430bs"]       # 1430hf 跑了全部批次
        PER = {"2018 起": (~d.window.isin(EARLY), full),
               "2020 起": (is20, [v for v in variants if v not in LAST1Y_ONLY]),
               "2016–2017": (d.window.isin(EARLY), full)}
        for per, (wmask, vs) in PER.items():
            for v in vs:
                for smp, kd in SETTINGS:
                    for sc in SCENS:
                        q = d[wmask & (d.variant == v) & (d["sample"] == smp) & (d.kind == kd) & (d.scenario == sc)]
                        if q.empty:
                            continue
                        for lab, r, ref in pairs:
                            rows.append(dict(report=rep, variant=v, setting=f"{smp} · {kd}", period=per, scenario=sc, compare=lab,
                                             **_rel(M, q, r, ref)))
                            if per == "2020 起" and sc == "主口径":
                                wm = M.window_metrics(q[q.rule.isin([ref, r])], ref=ref)
                                for _, x in wm[wm.rule == r].iterrows():
                                    bywin.append(dict(report=rep, variant=v, setting=f"{smp} · {kd}", compare=lab, window=x.window,
                                                      gain=x.gain, dcvar5=x.dcvar5))
            # 报告原来的"B 替换 A"标准（雪球：2021 年以后的检验批次；call：2018 起 9 批至少 7 批，2020 起 7 批至少 6 批）
            if per == "2016–2017" or (rep == "snowball" and per == "2020 起"):
                continue
            for v in (vs if rep == "call" else [v for v in variants if v not in LAST1Y_ONLY]):
                for sc in SCENS:
                    part = []
                    for smp, kd in SETTINGS:
                        q = d[(d.variant == v) & (d["sample"] == smp) & (d.kind == kd) & (d.scenario == sc)]
                        q = q[q.window.isin(M.TEST[(smp, kd)])] if rep == "snowball" else q[wmask.loc[q.index]]
                        part.append(dict(sample=smp, kind=kd, **_rel(M, q, B, A)))
                    part = pd.DataFrame(part)
                    m = part[(part["sample"] == "711") & (part.kind == "1 月起息")].iloc[0]
                    need = 5 if rep == "snowball" else (7 if per == "2018 起" else 6)
                    c1, c2 = bool((part.gain > 0).all()), bool(m.lo > 0 and m.pos >= need)
                    c3 = bool((part.dcvar5 >= -5).all() and (part.err_rel <= 0.02).all())
                    crit.append(dict(report=rep, period="2021 起检验批次" if rep == "snowball" else per, variant=v, scenario=sc,
                                     c1=c1, c2=c2, c3=c3, B_better=c1 and c2 and c3,
                                     **{f"{s}_{k}": part[k].iloc[i] for i, s in enumerate(["711jan", "711jul", "249"]) for k in ("gain", "dcvar5", "err_rel")},
                                     jan_pos=f"{int(m.pos)}/{int(m.n_win)}", jan_lo=m.lo))
        # 近 1 年一批（711 只 1 月起息框架里的 last1y：2025-10-30 起息），四个版本
        ql = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.window == "last1y")]
        codes = set(ql[ql.variant == "1430"].code) if "1430" in variants else set(ql.code)
        ql = ql[ql.code.isin(codes)]
        for sc in SCENS:
            res = {}
            for v in variants:
                q = ql[(ql.variant == v) & (ql.scenario == sc)]
                for lab, r, ref in pairs:
                    res[(v, lab)] = _rel(M, q, r, ref)
                    x = res[(v, lab)]
                    last.append(dict(report=rep, scenario=sc, variant=v, compare=lab, gain=x["gain"], dcvar5=x["dcvar5"],
                                     better=x["better"], err_rel=x["err_rel"], n=x["n_contracts"],
                                     dir_days=float(q[q.rule == r].dir_days.mean()) if "dir_days" in q else np.nan))
            for lab, _, _ in pairs:
                if ("1430hf_only", lab) in res and ("1430s_cut", lab) in res:
                    last.append(dict(report=rep, scenario=sc, variant="数据源误差（只用 HF − 只用新浪，截到 08-06）", compare=lab,
                                     gain=res[("1430hf_only", lab)]["gain"] - res[("1430s_cut", lab)]["gain"]))
                for iv in ("1430", "1430bs", "1430hf"):
                    if all((v, lab) in res for v in ("close", iv, "none")):
                        c, i, n = (res[(v, lab)]["gain"] for v in ("close", iv, "none"))
                        last.append(dict(report=rep, scenario=sc, variant=f"{iv} 保住的比例", compare=lab,
                                         gain=(i - n) / (c - n) if abs(c - n) > 1e-9 else np.nan))
    S, K, L, W = pd.DataFrame(rows), pd.DataFrame(crit), pd.DataFrame(last), pd.DataFrame(bywin)
    W.to_csv(OUT / "summary_bywindow.csv", index=False, encoding="utf-8-sig")
    S.to_csv(OUT / "summary_settings.csv", index=False, encoding="utf-8-sig")
    K.to_csv(OUT / "summary_criteria.csv", index=False, encoding="utf-8-sig")
    L.to_csv(OUT / "summary_last1y.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = lambda x: [v for v in VORDER if v in set(x.variant)]
    for rep in mods:
        for per in ("2018 起", "2020 起", "2016–2017"):
            s = S[(S.report == rep) & (S.period == per)]
            print(f"\n===== {rep}：{per}，相对比较对象（bp）=====")
            print(s.pivot_table(index=["scenario", "setting", "compare"], columns="variant", values="gain")[cols(s)].round(1).to_string())
            print("-- 最差 5% 合约")
            print(s.pivot_table(index=["scenario", "setting", "compare"], columns="variant", values="dcvar5")[cols(s)].round(1).to_string())
        w = W[(W.report == rep) & W["compare"].isin(["A vs 每日", "B vs 每日"])]
        print("-- 2020 起逐批（主口径）")
        print(w.pivot_table(index=["setting", "compare", "window"], columns="variant", values="gain")[cols(w)].round(1).to_string())
        print("-- B 替换 A 的标准")
        print(K[K.report == rep][["period", "variant", "scenario", "c1", "c2", "c3", "B_better", "711jan_gain", "711jul_gain", "249_gain", "jan_pos",
                                  "jan_lo", "711jan_dcvar5", "711jul_dcvar5", "249_dcvar5"]].round(1).to_string(index=False))
        print("-- 近 1 年一批（2025-10-30 起息，有新浪 30 分钟线的 711 只）")
        l = L[L.report == rep]
        print(l.pivot_table(index=["scenario", "compare"], columns="variant", values="gain").round(2).to_string())
        print(l[~l.variant.str.contains("保住|误差")].pivot_table(index=["scenario", "compare"], columns="variant", values="dcvar5").round(1).to_string())


if __name__ == "__main__":
    main()
