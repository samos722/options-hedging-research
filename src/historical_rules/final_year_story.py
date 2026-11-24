"""11-16 用户："最后那几页……本质上应该就跟个侦探一样……2024 年可能是不是好……2025 年可能你说基本都是短期敲出……一页讲 2024，一页讲 2025"。只描述，不改任何结果。

711 只 1 月起息里 2024、2025 两批（都在 sb_final_real），按日历日期汇总：
- 两条推荐相对每日对冲的逐日盈亏差（final_intraday178.pnl 的 ret_daily，同报告的引擎），按批里全部合约求和 ÷ 份数，再累加 → 每份的累计多赚；
- 当天还活着的合约的 S/S0 中位数、四分位，累计敲入、累计敲出的份数。
自查：每份合约逐日差加起来 = 报告里的多赚（windows 表），批平均对得上。

S178_SPREAD=0 python -m src.final_year_story          # → p3/final_gain195/year_story_{2024,2025}.csv
"""
import numpy as np
import pandas as pd
import torch

from . import final_event189 as E
from . import final_intraday178 as F178
from .p3 import OUTD

OUT = OUTD / "final_gain195"
P30 = OUTD / "final_report30"
WINS = ("2024", "2025")


def run():
    torch.set_num_threads(8)
    name = "sb_final_real"
    D = E._load(name)
    meta = D["meta"]
    dates = np.load(E.OUT / f"dates_{name}.npy")
    grp = E._grp(meta)
    S = D["B"]["S"].numpy().astype(np.float64)
    m = D["B"]["mask"].numpy() > 0
    with torch.no_grad():
        pdD = F178.pnl(D, "daily", None, intra=False, ret_daily=True)["pd"].numpy().astype(np.float64)
        pdA = F178.pnl(D, "ww", dict(ww_gamma=100.0), intra=True, ret_daily=True)["pd"].numpy().astype(np.float64)
        pdB = F178.pnl(D, "ww", dict(ww_gamma=1000.0), intra=False, ret_daily=True)["pd"].numpy().astype(np.float64)
    CT = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    ct = CT[CT.set == name].reset_index(drop=True)
    assert len(ct) == len(meta) and (ct.code.str.zfill(6).values == meta.code.astype(str).str.zfill(6).values).all()
    W = pd.read_csv(OUTD.parent.parent.parent / "report_sb30" / "tables" / "windows_主口径.csv", dtype={"window": str})
    for w in WINS:
        s = (grp == "711 1 月起息") & (meta.window.astype(str).values == w)
        n = int(s.sum())
        gA = ((pdA - pdD)[s] * 1e4)
        gB = ((pdB - pdD)[s] * 1e4)
        refA = float(W[(W.rule == "WW γ100｜每 30 分钟") & (W.window == w)].gain.iloc[0])
        refB = float(W[(W.rule == "WW γ1000｜收盘") & (W.window == w)].gain.iloc[0])
        print(w, n, "份；逐日差加总 盘中 %+.2f（表 %+.2f），收盘 %+.2f（表 %+.2f）" % (gA.sum(1).mean(), refA, gB.sum(1).mean(), refB))
        assert abs(gA.sum(1).mean() - refA) < 0.05 and abs(gB.sum(1).mean() - refB) < 0.05
        dt = dates[s]
        ok = m[s] & ~np.isnat(dt)
        df = pd.DataFrame(dict(date=dt[ok], gA=gA[ok], gB=gB[ok], x=S[s][ok]))
        # 合约当天还活着：第 0 天到结束那天
        end = ct.end_day.values[s]
        t_ = np.arange(S.shape[1])[None, :]
        alive = ok & (t_ <= end[:, None])
        dfa = pd.DataFrame(dict(date=dt[alive], x=S[s][alive]))
        by = df.groupby("date")[["gA", "gB"]].sum() / n
        xs = dfa.groupby("date").x.quantile([0.25, 0.5, 0.75]).unstack()
        xs.columns = ["x25", "x50", "x75"]
        alive_n = dfa.groupby("date").size().rename("alive")
        # 累计敲入（收盘 ≤ 0.75 第一次）、累计敲出（结局是敲出的合约，结束那天）
        kiday = np.where((S[s] <= 0.75) & alive, t_, 10 ** 6).min(1)
        ki_dates = pd.Series([dt[i, k] for i, k in enumerate(kiday) if k < 10 ** 6]).value_counts().sort_index()
        ko = ct.outcome.values[s]
        ko_mask = np.array([o.startswith("第") or o == "敲入后敲出" for o in ko])          # "到期：没敲入也没敲出"不算
        ko_dates = pd.Series([dt[i, e] for i, e in enumerate(end) if ko_mask[i]]).value_counts().sort_index()
        R = pd.concat([by, xs, alive_n], axis=1).sort_index()
        R["cumA"], R["cumB"] = R.gA.cumsum(), R.gB.cumsum()
        R["ki_cum"] = ki_dates.reindex(R.index).fillna(0).cumsum() / n
        R["ko_cum"] = ko_dates.reindex(R.index).fillna(0).cumsum() / n
        R.index.name = "date"
        R.to_csv(OUT / f"year_story_{w}.csv", encoding="utf-8-sig")
        print("  末尾累计 盘中 %+.2f 收盘 %+.2f；敲入 %.0f%%，敲出 %.0f%%" % (R.cumA.iloc[-1], R.cumB.iloc[-1], 100 * R.ki_cum.iloc[-1], 100 * R.ko_cum.iloc[-1]))




def events():
    """关键日子：当天还活着的合约，平均隔夜跳空、开盘到收盘、收盘封涨跌停的比例、已敲入的比例；盘中推荐当天多赚。→ year_story_events.csv"""
    name = "sb_final_real"
    D = E._load(name)
    meta, B, I = D["meta"], D["B"], D["I"]
    dates = np.load(E.OUT / f"dates_{name}.npy")
    grp = E._grp(meta)
    S = B["S"].numpy().astype(np.float64)
    R0 = I["R"].numpy()[:, :, 0].astype(np.float64)                      # 开盘价 ÷ 当天收盘价
    have = I["have"].numpy() > 0
    lim = B["lim"].numpy()
    CT = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    ct = CT[CT.set == name].reset_index(drop=True)
    rows = []
    for w, days in (("2024", ["2024-01-18", "2024-01-22", "2024-02-06", "2024-02-08", "2024-09-30", "2024-10-08", "2024-10-09"]),
                    ("2025", ["2025-01-03", "2025-01-08", "2025-01-13", "2025-01-14", "2025-02-05", "2025-04-07"])):
        Rw = pd.read_csv(OUT / f"year_story_{w}.csv", parse_dates=["date"]).set_index("date")
        s = (grp == "711 1 月起息") & (meta.window.astype(str).values == w)
        idx = np.where(s)[0]
        end = ct.end_day.values[s]
        for dday in days:
            dd = np.datetime64(dday)
            g_, o_, l_, k_ = [], [], [], []
            for j, n_ in enumerate(idx):
                t = np.where(dates[n_] == dd)[0]
                if len(t) == 0 or t[0] == 0 or t[0] > end[j] or not have[n_, t[0]]:
                    continue
                t = t[0]
                op = S[n_, t] * R0[n_, t]
                g_.append(op / S[n_, t - 1] - 1); o_.append(S[n_, t] / op - 1); l_.append(lim[n_, t] != 0)
                k_.append((S[n_, : t + 1] <= 0.75).any())
            rows.append(dict(win=w, date=dday, alive=len(g_), gap=np.mean(g_) * 100, o2c=np.mean(o_) * 100, limit_close=np.mean(l_), ki=np.mean(k_),
                             gA=float(Rw.loc[dday].gA), gB=float(Rw.loc[dday].gB), x50=float(Rw.loc[dday].x50)))
    X = pd.DataFrame(rows)
    X.to_csv(OUT / "year_story_events.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(X.round(2).to_string(index=False))


def conc():
    """11-16 用户："所以说搞半天我的规则也一般？而且看起来很依赖比如说24-10-08那一天的行情？"。只描述，不改任何结果。
    两条推荐相对每日对冲的逐日盈亏差，711 只 1 月起息 6 批（同报告），按日历日期合起来：每天对"6 批平均多赚"的贡献 = Σ 当天各份的差 ÷ 该批份数 ÷ 6。
    看最好 / 最差的几天各占多少，去掉最好 k 天、最差 k 天、两头各 k 天以后还剩多少（是加法拆分，不是重跑：去掉一天不改后面的持仓）。
    事先想到的：① 只看去掉最好的几天不公平，两头都报；② 批之间日期几乎不重叠（只有 1 月初几天），合起来不影响；③ 自查：全部日子加起来 = windows 表 6 批平均。
    → p3/final_gain195/conc.csv（k 和剩下的平均）、conc_days.csv（每天的贡献）。"""
    torch.set_num_threads(8)
    name = "sb_final_real"
    D = E._load(name)
    meta = D["meta"]
    dates = np.load(E.OUT / f"dates_{name}.npy")
    grp = E._grp(meta)
    m = D["B"]["mask"].numpy() > 0
    with torch.no_grad():
        pdD = F178.pnl(D, "daily", None, intra=False, ret_daily=True)["pd"].numpy().astype(np.float64)
        pdA = F178.pnl(D, "ww", dict(ww_gamma=100.0), intra=True, ret_daily=True)["pd"].numpy().astype(np.float64)
        pdB = F178.pnl(D, "ww", dict(ww_gamma=1000.0), intra=False, ret_daily=True)["pd"].numpy().astype(np.float64)
    W = pd.read_csv(OUTD.parent.parent.parent / "report_sb30" / "tables" / "windows_主口径.csv", dtype={"window": str})
    wins = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    win = meta.window.astype(str).values
    assert all(((grp == "711 1 月起息") & (win == w_)).sum() > 0 for w_ in wins), sorted(set(win))
    rows, days = [], []
    for tag, pdR, rule in (("A", pdA, "WW γ100｜每 30 分钟"), ("B", pdB, "WW γ1000｜收盘")):
        parts = []
        for w_ in wins:
            s = (grp == "711 1 月起息") & (win == w_)
            n = int(s.sum())
            g = (pdR - pdD)[s] * 1e4
            ok = m[s] & ~np.isnat(dates[s])
            parts.append(pd.DataFrame(dict(date=dates[s][ok], g=g[ok] / n / len(wins), win=w_)))
        X = pd.concat(parts)
        byd = X.groupby("date").g.sum().sort_values()
        ref = float(W[(W.rule == rule) & W.window.isin(wins)].gain.mean())
        print(tag, "天数", len(byd), "合计 %+.3f，windows 表 6 批平均 %+.3f" % (byd.sum(), ref))
        assert abs(byd.sum() - ref) < 0.05
        tot = byd.sum()
        for k in (0, 1, 2, 3, 5, 10, 20):
            top, bot = byd.iloc[len(byd) - k:].sum() if k else 0.0, byd.iloc[:k].sum() if k else 0.0
            rows.append(dict(rule=tag, k=k, total=tot, best_k=top, worst_k=bot, drop_best=tot - top, drop_worst=tot - bot, drop_both=tot - top - bot))
        d_ = byd.rename("contrib").reset_index(); d_.insert(0, "rule", tag)
        days.append(d_)
        print("  最好 5 天：", ", ".join(f"{d:%Y-%m-%d} {v:+.2f}" for d, v in byd.iloc[::-1][:5].items()))
        print("  最差 5 天：", ", ".join(f"{d:%Y-%m-%d} {v:+.2f}" for d, v in byd.iloc[:5].items()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "conc.csv", index=False, encoding="utf-8-sig")
    pd.concat(days).to_csv(OUT / "conc_days.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    {"run": run, "events": events, "conc": conc}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
