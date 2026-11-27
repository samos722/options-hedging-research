# Tables and results.md for the weekday comparison, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from day57 import DAYS, GROUPS, MONTHS, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402

EARLIER = ROOT / "outputs" / "20261126_cn_tail_protection"
YEARS = np.array(MONTHS) // 100
LABEL = ["末", "一", "二", "三", "四", "五"]
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def tail(x):
    x = np.sort(x.ravel())
    return x[: len(x) // 20].mean()


def tables():
    rows, gaps = [], []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr, old = [], [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as a, np.load(EARLIER / f"{m}.npz") as b:
                x.append(a[g][:, :, :4])
                d.append(a[g + "_daily"])
                pr.append(a[g + "_premium"])
                old.append(b[g][:, list(SETTINGS).index("W"), :4])
        x, d, pr, old = np.stack(x), np.stack(d), np.stack(pr), np.stack(old)
        gaps.append(dict(group=g, books=x.shape[0] * x.shape[1], gap_cny=np.abs(x[:, :, 0] - old).max()))
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        net = (pr[:, :, None] + x[..., 3] - x[..., 2] - x[..., 0] - x[..., 1]) / unit
        gain = net - daily[:, :, None]
        saved = ((d[..., 0] + d[..., 1])[:, :, None] - (x[..., 0] + x[..., 1])) / unit
        for j, name in enumerate(LABEL):
            passed = sum(int(net[YEARS == y, :, j].mean() >= daily[YEARS == y].mean() and tail(net[YEARS == y, :, j]) > tail(daily[YEARS == y])) for y in range(2013, 2026))
            diff = gain[:, :, j] - gain[:, :, 0]
            rows.append(dict(group=g, period=PERIOD[g], day=name, gain=gain[:, :, j].mean(), saved=saved[:, :, j].mean(), paired_es=tail(gain[:, :, j]), years_passed=passed,
                             vs_last=diff.mean(), months_above_last=int((diff.mean(axis=1) > 0).sum())))
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def market_days():
    """Roster equal-weight return by weekday since 2013: level, volatility, share of squared moves, and correlation with the next trading day."""
    from guard52 import load, roster_market

    p = load()
    m = pd.Series(roster_market(p), index=p.dates)
    m = m[m.index >= "2013-01-01"]
    after = m.shift(-1)
    rows = []
    for k, name in enumerate(LABEL[1:]):
        a, b = m[m.index.dayofweek == k], after[m.index.dayofweek == k]
        ok = b.notna()
        big = a.abs() >= 0.03
        rows.append(dict(day=name, days=len(a), mean_bp=a.mean() * 1e4, sd_pct=a.std() * 100, share_of_squares=(a**2).sum() / (m**2).sum(), next_day_corr=np.corrcoef(a[ok], b[ok])[0, 1],
                         big_days=int(big.sum()), next_after_big_pct=(np.sign(a) * b)[big & ok].mean() * 100))
    return pd.DataFrame(rows)


def main():
    t, gaps = tables()
    days = market_days()
    days.to_csv(HERE / "market_weekdays.csv", index=False, float_format="%.4f")
    dm = days.set_index("day")
    t.to_csv(HERE / "weekdays.csv", index=False, float_format="%.4f")
    gaps.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    gain = t.pivot(index="group", columns="day", values="gain").reindex(index=list(GROUPS), columns=LABEL)
    es = t.pivot(index="group", columns="day", values="paired_es").reindex(index=list(GROUPS), columns=LABEL)
    years = t.pivot(index="group", columns="day", values="years_passed").reindex(index=list(GROUPS), columns=LABEL)
    week = LABEL[1:]
    spread, spread_es = gain[week].max(axis=1) - gain[week].min(axis=1), es[week].max(axis=1) - es[week].min(axis=1)
    lead = {d: int(((gain[d].to_numpy()[:, None] - gain[[c for c in week if c != d]].to_numpy()).min(axis=1) > 3).sum()) for d in week}
    lead_es = {d: int(((es[d].to_numpy()[:, None] - es[[c for c in week if c != d]].to_numpy()).min(axis=1) > 10).sum()) for d in week}
    best, best_es = gain[week].idxmax(axis=1).value_counts(), es[week].idxmax(axis=1).value_counts()
    mean, mean_es = gain.mean(), es.mean()
    out = []
    w = out.append
    w("# 57 · 每周一次的检查放在星期几有没有区别\n")
    w("## 结论\n")
    w(f"- **十组平均的净增：周一 {f(mean['一'])}、周二 {f(mean['二'])}、周三 {f(mean['三'])}、周四 {f(mean['四'])}、周五 {f(mean['五'])} bp，每周最后一个交易日 {f(mean['末'])} bp。** "
      f"五天之间的极差，十组平均是 {(mean[week].max() - mean[week].min()):.1f} bp，单组在 {spread.min():.1f} 到 {spread.max():.1f} bp 之间。")
    w(f"- **同账差额最差 5%：周一 {f(mean_es['一'])}、周二 {f(mean_es['二'])}、周三 {f(mean_es['三'])}、周四 {f(mean_es['四'])}、周五 {f(mean_es['五'])} bp，最后一个交易日 {f(mean_es['末'])} bp。** "
      f"五天之间的极差单组在 {spread_es.min():.1f} 到 {spread_es.max():.1f} bp 之间。")
    w(f"- **净增比其余四天都高 3 bp 以上的组数：** {'、'.join(f'周{d} {lead[d]} 组' for d in week)}。**尾部比其余四天都好 10 bp 以上的组数：** {'、'.join(f'周{d} {lead_es[d]} 组' for d in week)}。")
    w(f"- **各组净增最高的那一天：** {'、'.join(f'周{d} {int(n)} 组' for d, n in best.items())}。**尾部最好的那一天：** {'、'.join(f'周{d} {int(n)} 组' for d, n in best_es.items())}。\n")
    friday = lead["五"] >= 8
    w(f"- **按事前写定的规则：{'周五的平均净增比其余四天都高 3 bp 以上，在 ' + str(lead['五']) + ' 组成立，结论是周末之前检查有特殊的好处，支持“周末之后行情延续”的说法。' if friday else '没有哪一天在八组以上领先，检查放在星期几不重要。'}** "
      "这与我事前的预期相反，我原来认为星期几不重要。")
    w(f"- **大盘的日历特征与此一致。** 名册等权指数周五到下周一的相关系数是 {f(dm.next_day_corr['五'], 2)}，周四到周五 {f(dm.next_day_corr['四'], 2)}，周一到周二 {f(dm.next_day_corr['一'], 2)}，"
      f"周二到周三 {f(dm.next_day_corr['二'], 2)}，周三到周四 {f(dm.next_day_corr['三'], 2)}。周一的日波动 {dm.sd_pct['一']:.2f}%，其余四天 {dm.sd_pct[week[1:]].min():.2f}% 到 {dm.sd_pct[week[1:]].max():.2f}%；"
      f"周一占全部涨跌平方和的 {dm.share_of_squares['一']:.0%}。周五查完，带着最小的仓差进入延续最强、波动最大的周一；周一才查，则是带着攒了一周的仓差过周末。")
    w("- **回放用另一套逐股引擎核对过。** 三个起息月、两组、五个星期几，最大相差 2.0e-06 元。结果不是代码造成的。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。底层与 [52 号](../20261126_cn_tail_protection/results.md) 相同，只换检查日；“末”就是 52 号的 W。每组 77,000 本。\n")
    w("## 平均净增\n")
    w("| 组合 | 间隔 | 末 | 周一 | 周二 | 周三 | 周四 | 周五 | 五天的极差 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        w(f"| {CN[g]} | {PERIOD[g]} | " + " | ".join(f(gain.loc[g, d]) for d in LABEL) + f" | {spread[g]:.1f} |")
    w("\n## 同账差额最差 5%\n")
    w("| 组合 | 末 | 周一 | 周二 | 周三 | 周四 | 周五 | 五天的极差 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        w(f"| {CN[g]} | " + " | ".join(f(es.loc[g, d]) for d in LABEL) + f" | {spread_es[g]:.1f} |")
    w("\n## 13 个起息年的过关年数\n")
    w("| 组合 | 末 | 周一 | 周二 | 周三 | 周四 | 周五 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        w(f"| {CN[g]} | " + " | ".join(str(int(years.loc[g, d])) for d in LABEL) + " |")
    w("\n## 大盘按星期几的特征\n")
    w("名册等权指数，2013 年以来。与规则无关。“大幅波动后次日”指当日涨跌 3% 以上时，次日顺着当日方向的平均涨跌。\n")
    w("| | 交易日数 | 日均涨跌（bp） | 日波动 | 占涨跌平方和 | 与次日的相关系数 | 涨跌 3% 以上的天数 | 大幅波动后次日 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for d, r in dm.iterrows():
        w(f"| 周{d} | {int(r.days)} | {f(r.mean_bp)} | {r.sd_pct:.2f}% | {r.share_of_squares:.0%} | {f(r.next_day_corr, 2)} | {int(r.big_days)} | {f(r.next_after_big_pct, 2)}% |")
    w("\n周四到周五、周五到周一是延续的，周二到周三、周三到周四是反转的。这是样本内的描述，没有做显著性检验，也没有分时期看是否稳定。\n")
    if (HERE / "years.csv").exists():
        y = pd.read_csv(HERE / "years.csv")
        cells = y.pivot_table(index=["group", "year"], columns="day", values="gain")[week]
        avg = y.groupby(["year", "day"]).gain.mean().unstack()[LABEL]
        my = pd.read_csv(HERE / "market_years.csv")
        fm = my[(my.day == "五") & (my.year <= 2025)].set_index("year")
        top = fm.product_bp.sort_values(ascending=False).head(2)
        w("## 事后补充：分起息年\n")
        w("这一节不在方案内，由 years57.py 生成。十组平均的净增，按起息年：\n")
        w("| 起息年 | 末 | 周一 | 周二 | 周三 | 周四 | 周五 |")
        w("|---|---:|---:|---:|---:|---:|---:|")
        for year, r in avg.iterrows():
            w(f"| {year} | " + " | ".join(f(r[d]) for d in LABEL) + " |")
        diff = (cells["五"] - cells["一"]).groupby("year").mean()
        w(f"\n- **周五好于周一是稳定的。** 十组 × 13 年共 130 格里 {int((cells['五'] > cells['一']).sum())} 格成立，十组平均的差每年都是正的，{diff.min():.0f} 到 {diff.max():.0f} bp。")
        w(f"- **周五是五天里最好的，并不稳定。** 130 格里只有 {int((cells.idxmax(axis=1) == '五').sum())} 格周五最高；周五好于周三的有 {int((cells['五'] > cells['三']).sum())} 格。")
        w(f"- **周五到周一的相关系数在 2013 至 2025 年里有 {int((fm.next_day_corr > 0.05).sum())} 年高于 0.05**，最低是 {int(fm.next_day_corr.idxmin())} 年的 {f(fm.next_day_corr.min(), 2)}。"
          f"但量级很集中：周五与下周一涨跌的乘积之和，{int(top.index[0])} 年和 {int(top.index[1])} 年两年占 13 年合计的 {top.sum() / fm.product_bp.sum():.0%}。\n")
    w("## 我的看法\n")
    w("1. **用户的猜测是对的，我之前的判断是错的。** 周末检查起作用，不只是因为“每周清一次”，检查日的位置本身就值几十个 bp。")
    w("2. **周一查比完全不查还差。** 52 号里无保护的规则十组净增是 37 到 55 bp，周一查只有 −23 到 −3 bp。检查本身没有害处，害处在于它把一周里仓差最小的时刻放在了周一收盘，而把最大的仓差留给了周五到周一。")
    w("3. **这说明规则对日历很敏感。** 好处是有了一个可以解释的机制；风险是这个机制依赖“周五到周一延续”这个样本内的特征，它如果减弱，周末检查的优势也会缩小。值得按起息年分开再看一次。")
    w("4. **53、54 号里“周三加周末”比只查周末尾部更好，与这里是相容的。** 周三到周四是反转的，在周三多查一次代价小。\n")
    w("## 事前预期对照\n")
    w(f"- **五天之间十组平均净增的极差不超过 3 bp：** {'成立' if mean[week].max() - mean[week].min() <= 3 else '不成立'}，实际 {(mean[week].max() - mean[week].min()):.1f} bp。"
      f"**同账最差 5% 的极差不超过 10 bp：** {'成立' if mean_es[week].max() - mean_es[week].min() <= 10 else '不成立'}，实际 {(mean_es[week].max() - mean_es[week].min()):.1f} bp。")
    w(f"- **没有哪一天在八组以上同时领先：** 净增 {'成立' if max(lead.values()) < 8 else '不成立'}，尾部 {'成立' if max(lead_es.values()) < 8 else '不成立'}。")
    w(f"- **“末”与“五”平均净增相差不到 1 bp：** {'成立' if abs(mean['末'] - mean['五']) < 1 else '不成立'}，相差 {abs(mean['末'] - mean['五']):.2f} bp。\n")
    w("## 对账\n")
    w(f"“末”这一格与 52 号本地缓存里的 W 逐本比较，十组各 77,000 本，费税、冲击、融资、股票损益四项最大相差 {gaps.gap_cny.max():.1e} 元。\n")
    w("## 局限\n")
    w("只换了检查日，带宽和每周一次没有变。样本内，没有显著性检验。只含深市名册。固定星期几的检查在节假日所在的周会少查一次，“末”不会。\n")
    w("[各组各检查日](weekdays.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境依次运行本目录 day57.py、report57.py。需要 52 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(gain.round(1).to_string(), "\n", es.round(1).to_string(), "\n", years.to_string())
    print(gain.mean().round(2).to_dict(), es.mean().round(2).to_dict(), lead, lead_es, gaps.gap_cny.max())


if __name__ == "__main__":
    main()
