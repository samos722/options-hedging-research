"""Write the current research PDF and its companion ledger summary."""

import numpy as np
import pandas as pd
from cohorts import GROUPS, NAMES
from market_sources import HERE
from trader_pdf import render, best


def write_results(w, st):
    attrib = pd.read_csv(HERE / "etf_attribution.csv")
    fund = attrib[attrib.rule.eq("ETF159915_every10_weekend")]
    leg = np.average(fund.net_vs_stock_bp, weights=fund.books)
    leg_cost = np.average(fund.cost_vs_stock_bp, weights=fund.books)
    lines = [
        "# 20 · 963 只深市标的的盘中 Delta 对冲",
        "",
        f"十类组合中，{int((w.passing > 0).sum())} 类有固定设置在 2013–2025 每个起息年同时守住整账均值和尾部。每组测试 545 个设置，含每日基准、350 个旧逐股替代设置、两种周五涨停补买和 192 个 ETF 叠加。共有 {int(w.etf_passing.sum())} 个 ETF 与组合搭配满足双约束。按全期每本平均净 P&L 选第一名。样本内选优涉及多重比较。[报告及十类附录](../../deliverables/20_cn_963_intraday.pdf) · [原登记](protocol.md)",
        "",
        "| 组合 | 通过数 | 净 P&L 第一名 | 平均净增 bp | 节费 bp | 持仓含融资 bp | 最弱年尾差 bp | 整月重抽仍全过 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for g in GROUPS:
        r = w.loc[g]
        boot = f"{st.loc[g, 'all13_rate']:.1%}" if r.passing else "—"
        lines.append(
            f"| {NAMES[g]} | {int(r.passing)} | {best(r.rule)} | {r.gain_bp:+.2f} | {r.saved_bp:+.2f} | {r.holding_bp:+.2f} | {r.worst_tail_bp:+.2f} | {boot} |"
        )
    lines += [
        "",
        "[全部通过的规则](passing.csv) · [全部 5,450 个设置与组合的排名](all_rules.csv) · [逐年双方绝对均值、尾部和归因](annual.csv) · [附录中各类别的代表规则](family_leaders.csv) · [每组选择及最接近的 ETF](decisions.csv) · [逐月差额](winner_months.csv) · [整月重抽](stability.csv)",
        "",
        "## 高波动组合的 ETF 贡献",
        "",
        f"创业板 ETF 只在每周末补充股票敞口，非周末目标为零。相对同一股票每 10 日错峰方案，加 ETF 平均再增 {leg:.2f} bp，已经扣除新增交易成本 {leg_cost:.2f} bp。纯股票方案相对每日为 +50.35 bp、8/13 年双过；带 ETF 为 {w.loc['highvol', 'gain_bp']:+.2f} bp、13/13 年双过。基金股数若全部用前收盘价换算，仍为 13/13，最弱年尾差 +7.19 bp。该差额包括 ETF 方向风险与融资。卖空按原假设年化 8% 且可借到券。[相同股票腿的逐年对照](etf_attribution.csv)",
        "",
        "## 规则、来源与可比范围",
        "",
        "每月首个交易日起息，组内无放回，按月独立抽 500 本。2016-01-04 提前熔断，当月为零本。2016 和 2025 各计 5,500 本、尾部 275 本，其余起息年 6,000 本、尾部 300 本。154 个有效月，每组 77,000 本。按本数加权全期均值。年度门槛是均值至少持平每日、双方分别排序后各自尾均严格胜出；每日自身尾差为零。",
        "",
        "名册 963 只，其中 953 只至少入选一次。10 只在这段起息期内尚未上市或历史长度等条件不足。四个国证一级行业按 2026-11-24 固定归属；信息技术等四组与老行业并非同一批成分。股票名单具有事后存续偏差。全期按规则设置计数，参数或实现相同的历史别名也各占一个设置。[逐月候选数量](sample.csv) · [未入选的 10 只](unused_stocks.csv) · [组合定义](../20261124_cn_cni_monthly/results.md)",
        "",
        "每份名义 300 万元的一年期模型 ATM 看涨期权，在起息当日 14:30 定执行价与权利金。股票和每日基准均按当日 14:30 估 Delta、按收盘记账。普通订单缺盘中信号则不发，涨跌停照方向拒单，股票 100 股整手、余股清仓。周年日后首个有效收盘固定赔付，遇跌停延后卖股；持股逐个有效报价区间扣原 2%/252 融资。每本净差等于费税、冲击节省与持仓含融资差之和。交易价、冲击和可成交数量均为模拟。",
        "",
        "波动用截至前一报价日的 20/60/120/250 日对数收益标准差按 15/25/30/30% 加权。成交额用截至前日 20 个报价日均值，冲击模型设成交额下限 100 万元。原费率买万二、卖万七；每笔冲击按交易金额 × 0.2 × 日波动率 × 平方根参与率 × 小额衰减系数。高低成交额、60 日波动各取起息可用池的上下三分之一。",
        "",
        "本轮逐股采用项目核对的前复权 14:30 与收盘面板；同日同股各来源标签可能对应不同成交时刻，有 360,602 个配对股票日跨源至少差一分。预热行情、成交额与风险警示名称取固定 TuShare 归档。涨跌停优先采用本地 CSMAR 实际边界，缺失时用前收、板块及当日风险警示状态按分取整推算；特殊复牌等日期可能有误差。宏观规则沿用当时可见的沪深 300 收盘、LPR、滞后月度 EPU。[盘中数据核对](../20261124_cn_1430_data/results.md) · [输入校验值](inputs.sha256.json) · [深交所 2026 年主板风险警示调整](https://www.szse.cn/lawrules/service/member/t20260630_621404.html)",
        "",
        "五只候选 ETF 与历史日线档案内的 159928 消费 ETF 均已补档。日线和 14:30 价核对至 2026-11-24。原始分钟库、新浪历史分时与通达信分时互补。正常交易日缺口为零，基金停牌及熔断提前收市单列，实际下单仅按当日盘中报价换算手数。原回测期内两只参排名 ETF 各补 530 个实际报价日。创业板原 531 个无盘中价日另有一天全日停牌。逐股预期持仓差使用 14:30 已定的委托，收盘涨跌停结果不反馈到当日 ETF 订单。在此前 60 个市场日估算股票对该 ETF 的 beta，原模型截于 0.25–2。完整期的基金为 159915 和 510300，510500、159845、159939 起始期不足。基金按复权总回报记账。ETF 校验另用独立逐日算法复算了 48 本设置样例。[五只基金逐年实价覆盖](etf_quote_years.csv) · [停牌与提前收市日期](etf_quote_exceptions.csv) · [独立分钟抽查](etf_minute_crosscheck.csv) · [实际回测期报价](fund_coverage.csv) · [现金账核对](checks.json)",
        "",
        "旧规则中的 replace 使用 0.03 买带、0.08 卖带替换部分整股合约。高低成交额等六组沿用原参照。新行业沿用可比方法模板，工业为 Gamma 双带、信息技术为条带各半、原材料为周三及周末、可选消费为周末 0.05 带。高相关指起息前 60 个市场日与其余持仓合计收益的绝对相关排名。替换股数为总股数乘设定比例后向下取整。",
        "",
        "每年内整月有放回重抽 1,000 次，保持月内 500 本及策略与每日配对；每次重新排序计算各年尾部。冻结赢家后计算敏感性，未进行新的样本外测试。对无合格替代的组，月表用最接近的非每日规则，并在重抽表标为未入选。",
        "",
        "## 复算",
        "",
        "使用仓库 Python 环境，在本目录依次运行以下脚本。原始数据和逐本缓存留在桌面项目，Git 保存研究脚本、汇总、核验记录和 PDF。",
        "",
        "```text",
        "market_sources.py",
        "panel.py",
        "fund_minutes.py",
        "assemble_funds.py",
        "check_fund_quotes.py",
        "cache_paths.py",
        "book_cash.py",
        "book_risk_cash.py",
        "etf_replay.py",
        "retry_cash.py",
        "score_intraday.py",
        "etf_attribution.py",
        "stability.py",
        "verify.py --inputs",
        "verify.py",
        "provenance.py",
        "report_evidence.py",
        "report.py",
        "```",
    ]
    lines.extend(
        [
            "",
            "数据补档需要 Node.js 与 pytdx 1.72。逐日 ETF 原价、以前复权收盘价为同一基准调整的 14:30 价、行情来源保存在桌面仓库 data/cn_etf_1430_close/etf_1430_close.csv。停牌日保留账面估值，禁止成交。独立抽取每基金每年一个交易日，比较通达信分时与入库报价；独立样例中最大差见逐日抽查表。不同分钟行情源存在末笔采样差异。",
            "",
            "[真实股数与收盘价示例](position_example.csv) · [2014 和 2017 逐月持仓归因](inventory_attribution.csv) · [入选及基准逐年最差账归因](selected_tail_attribution.csv)",
        ]
    )
    lines.extend(
        [
            "",
            "分钟档案及交叉核验来源可按代码与日期回查。[原始 ETF 分钟发布版本](https://huggingface.co/datasets/neigezhu/china-etf-1min-ohlcv/tree/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d) · [新浪历史分时样例](https://finance.sina.com.cn/realstock/company/sh510300/hisdata/2013/01.js) · [通达信历史分时客户端](https://github.com/rainx/pytdx/blob/master/pytdx/parser/get_history_minute_time_data.py) · [原日线与复权核对](../20261124_cn_fee_objective/fund_sources.py)",
        ]
    )
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    w = pd.read_csv(HERE / "decisions.csv").set_index("group")
    s = pd.read_csv(HERE / "all_rules.csv")
    a = pd.read_csv(HERE / "annual.csv")
    st = pd.read_csv(HERE / "stability.csv").set_index("group")
    render(w, a, s, st)
    write_results(w, st)


if __name__ == "__main__":
    main()
