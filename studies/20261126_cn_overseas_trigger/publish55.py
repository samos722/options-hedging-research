# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(XN="隔夜纳斯达克大幅波动", XS="隔夜费城半导体大幅波动", XC="当天 A 股大幅波动（对照）", XR="随机日（对照）")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    k = pd.read_csv(HERE / "link.csv")
    e = pd.read_csv(HERE / "effect.csv")
    t = pd.read_csv(HERE / "triggers.csv", index_col=0, parse_dates=True)
    base = pd.read_csv(HERE / "base_check.csv")
    t = t[t.index.year <= 2025]

    def slope(source, sp):
        return k[(k.source == source) & (k.span == sp)].set_index("group").reindex(list(CN))

    def eff(sp, column):
        return e[e.span == sp].pivot(index="group", columns="setting", values=column).reindex(index=list(CN), columns=list(NAME))

    n_all, n_late, s_late = slope("nasdaq", "all"), slope("nasdaq", "2021-2025"), slope("semis", "2021-2025")
    g_all, es_all, g_tr, es_tr, g_ho, es_ho = eff("all", "d_gain"), eff("all", "d_paired_es"), eff("train", "d_gain"), eff("train", "d_paired_es"), eff("holdout", "d_gain"), eff("holdout", "d_paired_es")
    avg = e[e.span == "all"].groupby("setting").mean(numeric_only=True).reindex(list(NAME))
    rank = n_late.slope.rank(ascending=False)
    out = []
    w = out.append
    w("# 55 · 信息技术与外围市场：外围大幅波动时加查一次\n")
    w("## 结论\n")
    w(f"- **假设的前一半成立：信息技术是对外围最敏感的一组，但领先不多。** 2021 至 2025 年，信息技术股票池当日涨跌对隔夜纳斯达克涨跌的斜率是 {n_late.slope['C08']:.3f}，十组里排第 {int(rank['C08'])}；"
      f"高波动是 {n_late.slope['highvol']:.3f}，高成交额 {n_late.slope['large']:.3f}，最低的低波动 {n_late.slope['lowvol']:.3f}。外围只解释各组日涨跌的 2% 到 4%。")
    w(f"- **外围大幅波动之后，信息技术次日的延续也是十组里最明显的，但幅度小。** 隔夜纳斯达克大幅波动的 {int(n_all.big_days['C08'])} 个交易日里，信息技术当天顺着外围方向平均走 {f(n_all.same_day_bp['C08'])} bp，"
      f"次日再顺着走 {f(n_all.next_day_bp['C08'])} bp；十组的次日数字在 {span(n_all.next_day_bp)} bp 之间。")
    w(f"- **假设的后一半不成立：据此加一条保护没有用，而且是有害的。** 在一周查两次的基础上，隔夜纳斯达克大幅波动的日子再加查一次，信息技术全样本平均净增 {f(g_all.XN['C08'])} bp、同账差额最差 5% {f(es_all.XN['C08'])} bp；"
      f"十组平均是 {f(avg.d_gain.XN)} 和 {f(avg.d_paired_es.XN)} bp。净增和尾部都变差。")
    w(f"- **它比随机多查一天还差。** 随机挑同样多的日子加查，十组平均净增 {f(avg.d_gain.XR)} bp、同账最差 5% {f(avg.d_paired_es.XR)} bp，基本没有影响。说明坏处来自“大幅波动日”本身，不是来自多查了一次。")
    w(f"- **用费城半导体做触发好一些，但也没有达到事前写的标准。** 信息技术全样本净增 {f(g_all.XS['C08'])} bp、同账最差 5% {f(es_all.XS['C08'])} bp；留出期同账最差 5% {f(es_ho.XS['C08'])} bp。")
    w(f"- **国内大幅波动日加查是最差的。** 十组平均净增 {f(avg.d_gain.XC)} bp、同账最差 5% {f(avg.d_paired_es.XC)} bp。这与 53 号“当日大幅波动立即对冲”的失败是同一件事。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。底层是 53 号的 W2：各组自己的间隔错峰回 Delta，周三和每周最后一个交易日查 1 倍 WW 带。四种设置都是在触发日多查一次 WW 带。"
      "外围数据来自新浪财经的美股指数日线，2026 年 11 月 26 日下载。训练期是起息年 2013 至 2020，留出期 2021 至 2025。\n")
    w("## 信息技术是否更受外围影响\n")
    w("各组每月股票池的等权日涨跌，对“隔夜外围涨跌”做回归。隔夜外围涨跌是上一个 A 股交易日到当天开盘前这段时间里美股各交易日涨跌幅之和。\n")
    w("| 组合 | 对纳斯达克的斜率：全样本 | 2013–2020 | 2021–2025 | 对费城半导体：2021–2025 | 纳斯达克大幅波动后：当天顺向 bp | 次日顺向 bp |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    early = slope("nasdaq", "2013-2020")
    for g in CN:
        w(f"| {CN[g]} | {n_all.slope[g]:.3f} | {early.slope[g]:.3f} | {n_late.slope[g]:.3f} | {s_late.slope[g]:.3f} | {f(n_all.same_day_bp[g])} | {f(n_all.next_day_bp[g])} |")
    w(f"\n- **各组对外围的敏感度在 2021 年之后普遍下降，信息技术降得最少。** 全部十组的斜率都比 2013 至 2020 年低，信息技术从 {early.slope['C08']:.3f} 到 {n_late.slope['C08']:.3f}，低波动从 {early.slope['lowvol']:.3f} 到 {n_late.slope['lowvol']:.3f}。")
    w(f"- **外围的解释力很弱。** 全样本各组的 R² 在 {n_all.r2.min():.3f} 到 {n_all.r2.max():.3f} 之间。")
    w("- **“顺向”的算法：** 大幅波动日里，外围涨就取该组的涨跌幅，外围跌就取它的相反数，再平均。正数表示跟着外围走。\n")
    w("## 触发日有多少\n")
    w(f"大幅波动的标准是绝对值超过过去 60 日日波动的 1.5 倍。2013 至 2025 年共 {len(t)} 个交易日，纳斯达克触发 {int(t.XN.sum())} 天（{t.XN.mean():.1%}），"
      f"费城半导体 {int(t.XS.sum())} 天，国内 {int(t.XC.sum())} 天，随机对照 {int(t.XR.sum())} 天。纳斯达克和国内同一天触发的有 {int((t.XN & t.XC).sum())} 天。\n")
    w("## 四种触发相对一周查两次的变化\n")
    w("全样本，平均净增 / 同账差额最差 5%：\n")
    w("| 组合 | " + " | ".join(f"{s} {NAME[s]}" for s in NAME) + " |")
    w("|---|" + "---:|" * len(NAME))
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(g_all[s][g])} / {f(es_all[s][g])}" for s in NAME) + " |")
    w("\n信息技术在训练期和留出期：\n")
    w("| 时期 | " + " | ".join(NAME) + " |")
    w("|---|" + "---:|" * len(NAME))
    w("| 训练期 | " + " | ".join(f"{f(g_tr[s]['C08'])} / {f(es_tr[s]['C08'])}" for s in NAME) + " |")
    w("| 留出期 | " + " | ".join(f"{f(g_ho[s]['C08'])} / {f(es_ho[s]['C08'])}" for s in NAME) + " |")
    w(f"\n- **十组的反应方向一致。** 纳斯达克触发让十组的平均净增都下降（{span(g_all.XN)} bp），同账最差 5% 都变差（{span(es_all.XN)} bp）。信息技术并不特殊。")
    w(f"- **每种触发每只股票一年多交易 7 到 9 次，随机日也是这么多。** 但随机日几乎没有影响，事件日有明显的坏处。")
    w(f"- **坏处主要落在大盘部分。** 十组平均，纳斯达克触发让大盘部分少 {-avg.d_market.XN:.1f} bp，国内触发少 {-avg.d_market.XC:.1f} bp，随机日是 {f(avg.d_market.XR)} bp。"
      "我的理解是大幅波动之后的几天里行情会回吐一部分，在波动当天把仓差收掉就拿不到这部分；这个解释没有单独验证。\n")
    w("## 按事前写定的标准判断\n")
    ok_n = es_tr.XN["C08"] >= 5 and g_tr.XN["C08"] >= -5 and es_tr.XN["C08"] > es_tr.XR["C08"] and es_ho.XN["C08"] > 0
    ok_s = es_tr.XS["C08"] >= 5 and g_tr.XS["C08"] >= -5 and es_tr.XS["C08"] > es_tr.XR["C08"] and es_ho.XS["C08"] > 0
    w(f"- **外围触发对信息技术有用：** {'成立' if ok_n or ok_s else '不成立'}。标准是训练期同账最差 5% 改善 5 bp 以上、净增少不超过 5 bp、好于随机日对照、留出期仍好于 W2。"
      f"纳斯达克触发训练期是 {f(g_tr.XN['C08'])} / {f(es_tr.XN['C08'])}，费城半导体触发是 {f(g_tr.XS['C08'])} / {f(es_tr.XS['C08'])}，都没有达到。")
    w(f"- **有用的是外围而不是多查一次：** 不成立，外围触发比随机日更差。")
    others = es_all.XN.drop("C08").mean()
    w(f"- **是信息技术特有的：** 不成立。纳斯达克触发下信息技术的同账最差 5% 变化是 {f(es_all.XN['C08'])} bp，其余九组平均 {f(others)} bp。\n")
    w("## 事前预期对照\n")
    w(f"- **信息技术对隔夜纳斯达克的斜率十组最高，2021 至 2025 年比全样本更高：** 前半句在 2021 至 2025 年成立（全样本排第 {int(n_all.slope.rank(ascending=False)['C08'])}）；后半句不成立，各组后期都更低。")
    w(f"- **外围大幅波动后 A 股当日同向、次日没有明显延续：** 当日同向成立；次日有小幅延续，十组里 {int((n_all.next_day_bp > 0).sum())} 组为正。")
    w(f"- **触发日占一成到一成半：** 成立，{t.XN.mean():.1%}。")
    w(f"- **对信息技术的同账最差 5% 改善不到 5 bp：** 成立，实际是变差。**与随机日对照相差在 ±3 bp 以内：** 不成立，纳斯达克触发比随机日差得多。")
    w(f"- **四种触发都让平均净增少 2 到 8 bp：** 纳斯达克和国内触发少得更多（{f(avg.d_gain.XN)}、{f(avg.d_gain.XC)} bp），随机日几乎不少（{f(avg.d_gain.XR)} bp）。\n")
    w("## 我的看法\n")
    w("1. **“信息技术更受外围影响”是对的，但不足以支撑一条专门的规则。** 它的敏感度只比高波动、高成交额略高，外围对日涨跌的解释力只有百分之二三。")
    w("2. **这类“事件日加查”的规则，现在有四次失败了：** 涨跌停次日（52 号）、当日大幅波动（53 号）、外围大幅波动、国内大幅波动。共同点是它们都在行情剧烈的那一天把仓差收掉，而放慢对冲赚的恰恰是剧烈行情之后的回吐。")
    w("3. **有效的保护有一个共同特征：按日历，不看行情。** 周三查、周末查都有效；随机日加查无害也无益；看行情触发的全部有害。这个对比本身可以作为一条结论写进报告。")
    w("4. **宏观这条线如果还要继续，方向应该反过来想。** 不是“外围大幅波动时收紧”，而是看有没有哪种状态下反转会消失，例如连续多日同方向的行情。这只是一个想法，没有测过，而且 52 号里按大盘趋势触发的规则在留出期也不行。\n")
    w("## 对账\n")
    w(f"- **新回放里的 W2 与 54 号缓存逐本比较：** 十组各 77,000 本，最大相差 {base.base_gap_cny.max():.1e} 元。回放函数与 54 号是同一个，只是检查日多了触发日，54 号已经用逐股循环对过账。")
    w("- **外围对齐抽查：** 2020 年 3 月 10 日这个 A 股交易日对应的隔夜纳斯达克涨跌是 −7.29%，即美股 3 月 9 日的跌幅；3 月 13 日对应 −9.43%。\n")
    w("## 局限\n")
    w("- 只测了“外围大幅波动日加查一次”这一种用法。外围的方向、幅度分档、与国内行情的配合都没有用上。")
    w("- 纳斯达克综合指数不等于科技股；费城半导体更贴近但少一年数据。没有用港股科技或汇率。")
    w("- 1.5 倍和 60 日没有调。留出期对 W2 已经不是没看过的数据。只含深市名册，没有显著性检验。\n")
    w("[外围与各组的关系](link.csv) · [触发日](triggers.csv) · [股票池日涨跌](pool_returns.csv) · [全表](metrics.csv) · [相对 W2 的变化](effect.csv)\n")
    w("在仓库研究环境依次运行本目录 overseas55.py、summary55.py、publish55.py。需要 `data/overseas_sina/` 下的指数文件和 52、54 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
