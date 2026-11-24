"""Publish the fixed comparisons, with per-book risk and costs, from the paired ledgers."""
from pathlib import Path

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from order_walkforward import resamples
from size_execution import tail

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "deliverables" / "decision_table.csv"
TRAITS = ["adv_band", "cap_band", "names", "size_rule"]
COST = ["commission_saved_bp", "spread_saved_bp", "impact_saved_bp", "funding_saved_bp"]
CAPITAL = ["daily_mean_debt_pct", "alt_mean_debt_pct", "daily_peak_debt_pct", "alt_peak_debt_pct"]


def paired_row(g, allowance):
    g = g.sort_values("signal")
    base, alt = g.daily_loss_bp.to_numpy(), g.alt_loss_bp.to_numpy()
    gain, costs = g.net_gain_bp.to_numpy(), g.cost_saved_bp.to_numpy()
    np.testing.assert_allclose(gain, base-alt, atol=2e-7)
    np.testing.assert_allclose(gain, costs-g.D_bp, atol=2e-7)
    base_es, alt_es = tail(base), tail(alt)
    delta = alt_es-base_es
    row = dict(windows=len(g), allowance_bp=allowance, gross_holding_gain_bp=-g.D_bp.mean(),
               net_gain_bp=gain.mean(), cost_saved_bp=costs.mean(),
               daily_es95_bp=base_es, alt_es95_bp=alt_es, es_change_bp=delta,
               worst_alt_loss_bp=alt.max(), worst_relative_gain_bp=gain.min(),
               tracking_rms_bp=np.sqrt(np.mean(g.D_bp**2)),
               daily_tickets=g.daily_fills.mean(), alt_tickets=g.alt_fills.mean(),
               policy="保留逐股每日对冲")
    for field in COST + CAPITAL:
        if field in g:
            row[field] = g[field].mean()
    if len(g) >= 80:
        idx = resamples(len(g))
        # The same resampled dates are used for both books, including ES re-ranking.
        net_ci = np.quantile(gain[idx].mean(axis=1), [.025, .975])
        es_ci = np.quantile(top_mean(alt[idx])-top_mean(base[idx]), [.025, .975])
        row.update(net_lo=net_ci[0], net_hi=net_ci[1], es_lo=es_ci[0], es_hi=es_ci[1])
        if delta > allowance:
            detail = "实测 ES 点估计超预算"
        elif gain.mean() <= 0:
            detail = "平均净增益未达正值"
        else:
            detail = "均值和风险点估计达标，需独立验证"
    else:
        detail = "尾部观测过少，仅描述"
    row["assessment"] = detail
    return row


def china_rows():
    families = [
        ("conditional_tail_windows.csv.gz", "市值与成交额", ["mean_etf"]),
        ("conditional_vol_windows.csv.gz", "波动率配对", ["mean_etf"]),
        ("conditional_terms_windows.csv.gz", "条款或权重", None),
        ("terminal_tail_windows.csv.gz", "规划至第十日", None),
    ]
    rows = []
    for source, family, methods in families:
        data = pd.read_csv(HERE/source)
        data = data[data.signal >= "2018-12-13"]
        if methods is not None:
            data = data[data.method.isin(methods)]
        keys = TRAITS + ["method"]
        for key, g in data.groupby(keys):
            rows.append(dict(zip(keys, key)) | dict(family=family, source=source) | paired_row(g, 0))
    source = "absolute_budget_decisions.csv.gz"
    keys = TRAITS + ["allowance_bp"]
    for key, g in pd.read_csv(HERE/source).groupby(keys):
        rows.append(dict(zip(keys, key)) | dict(family="滚动选择的预算敏感性", method="rolling_six",
                    source=source) | paired_row(g, key[-1]))
    source = "order_industry_windows.csv.gz"
    data = pd.read_csv(HERE/source)
    for (sector, book, n), g in data[data.rule.eq("marginal")].groupby(["sector", "book", "names"]):
        rows.append(dict(family="行业配对", cap_band="", sector=sector, industry_book=book, names=n,
                         size_rule="fixed_total", method="marginal", source=source) | paired_row(g, 0))
    for r in rows:
        r["market"] = "中国股票与模型期权"
        r["cost_scope"] = "佣金、半价差、冲击与借款利息均按模型，持仓只做多"
    return rows


def china_transfer_rows():
    sources = ["china_transfer_phase0_windows.csv.gz","china_transfer_phase10_windows.csv.gz",
               "china_transfer_lot_windows.csv.gz","china_transfer_lot_cash_windows.csv.gz",
               "china_transfer_lot_cash_paired_windows.csv.gz"]
    rows = []
    for source in sources:
        lot = "_lot_" in source
        keys = ["phase","adv_band","cap_band","names","method"]
        for key,g in pd.read_csv(HERE/source).groupby(keys):
            phase,adv,cap,names,method = key
            kind = "整手及最低佣金" if lot else "连续份额"
            if "_lot_cash_" in source:
                kind += "含可核实现金分红"
            period = "原窗口" if phase==0 else "错开十日"
            rows.append(paired_row(g,0.) | dict(
                market="中国股票与模型期权", size_rule="fixed_total", source=source,
                family=f"A股跨市场复验、{kind}、{period}", adv_band=adv,cap_band=cap,
                names=names,method=method,stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
                cost_scope="分时段卖出印花税、模拟佣金及价差、冲击与融资",
                infeasible_decision_share=g.infeasible.sum()/g.decisions.sum()))
    return rows


def us_rows():
    rows = []
    source = "us_forward_actions_summary.csv"
    data = pd.read_csv(HERE/source)
    for r in data.query("sample=='all_complete' and missing_delta_policy=='carry'").itertuples():
        rows.append(dict(family="2023月度", method="every_other_prior", names=r.names,
                         windows=r.complete_windows, source=source, net_gain_bp=r.mean_relative_net_gain_bp,
                         cost_saved_bp=r.mean_spread_saved_bp, worst_alt_loss_bp=-r.worst_alternate_buyback_pnl_bp,
                         worst_relative_gain_bp=r.worst_relative_net_gain_bp,
                         daily_tickets=r.mean_daily_tickets, alt_tickets=r.mean_alternate_tickets))
    source = "us_preclose_results.csv"
    data = pd.read_csv(HERE/source).query("signal=='verified_map'").set_index(["names", "frequency"])
    for n in (50, 100):
        base, alt = data.loc[(n, 1)], data.loc[(n, 2)]
        gain = alt.terminal_buyback_pnl_bp - base.terminal_buyback_pnl_bp
        rows.append(dict(family="2024年6月15:45股票NBBO", method="every_other_preclose",
                         names=n, windows=1, source=source, net_gain_bp=gain, worst_relative_gain_bp=gain,
                         cost_saved_bp=base.stock_spread_bp-alt.stock_spread_bp,
                         worst_alt_loss_bp=-alt.terminal_buyback_pnl_bp,
                         daily_tickets=base.tickets, alt_tickets=alt.tickets))
    for r in rows:
        r.update(market="美国股票与上市期权", size_rule="one_contract_per_name",
                 cost_scope="股票观测价差及期权bid开ask平；股票末日按中价持有",
                 policy="保留逐股每日对冲", assessment="尾部观测过少，仅描述",
                 spread_saved_bp=r["cost_saved_bp"], gross_holding_gain_bp=r["net_gain_bp"]-r["cost_saved_bp"])
    source = "us_cost_summary.csv"
    sample = pd.read_csv(HERE/source).query("sample=='available' and scenario=='illustrative'")
    for r in sample.itertuples():
        gross = r.mean_gross_stock_advantage_bp + r.mean_dividend_advantage_bp
        savings = dict(commission_saved_bp=r.mean_stock_commission_saved_bp + r.mean_option_commission_saved_bp,
                       spread_saved_bp=r.mean_stock_spread_saved_bp + r.mean_option_spread_saved_bp,
                       extra_slippage_saved_bp=r.mean_stock_slippage_saved_bp + r.mean_option_slippage_saved_bp,
                       funding_saved_bp=r.mean_financing_saved_bp)
        np.testing.assert_allclose(gross + sum(savings.values()), r.mean_relative_bp, atol=1e-8)
        rows.append(dict(market="美国股票与上市期权", size_rule="one_contract_per_name",
                         family="2023月度成本敏感性", method="every_other_" + r.boundary, names=r.names,
                         windows=r.complete_windows, source=source, net_gain_bp=r.mean_relative_bp,
                         gross_holding_gain_bp=gross, cost_saved_bp=sum(savings.values()), **savings,
                         worst_alt_loss_bp=-r.alternate_worst_pnl_bp, worst_relative_gain_bp=r.worst_relative_bp,
                         daily_tickets=r.daily_mean_stock_tickets, alt_tickets=r.alternate_mean_stock_tickets,
                         daily_mean_debt_pct=100*r.daily_mean_avg_borrow_notional,
                         alt_mean_debt_pct=100*r.alternate_mean_avg_borrow_notional,
                         daily_peak_debt_pct=100*r.daily_mean_peak_borrow_notional,
                         alt_peak_debt_pct=100*r.alternate_mean_peak_borrow_notional,
                         policy="保留逐股每日对冲", assessment="尾部观测过少，仅描述",
                         cost_scope="股票和期权报价；示例佣金、额外滑点、年化5%负现金融资"))
    for source, reconciled in [("us_joint_summary.csv", False), ("us_joint_reconciled_summary.csv", True)]:
        joint = pd.read_csv(HERE/source)
        selected = joint[joint["sample"].isin(["heldout", "heldout_with_fallback"])
                         & joint.method.isin(["joint", "stocks", "alternate"])]
        if reconciled:
            selected = selected[selected["sample"].eq("heldout_with_fallback") & selected.clock.eq("preclose")]
        for r in selected.itertuples():
            scope = "完整历史" if r.sample == "heldout" else "含事前每日回退"
            when = "尾盘" if r.clock == "preclose" else "昨收"
            rows.append(dict(market="美国股票与上市期权", size_rule="one_contract_per_name",
                family=f"2024月度{when}、{scope}"+("、已核准调整" if reconciled else ""), method=r.method, names=r.names, windows=r.windows,
                source=source, net_gain_bp=r.mean_net_gain_bp, gross_holding_gain_bp=r.mean_gross_gain_bp,
                cost_saved_bp=r.mean_cost_saved_bp, commission_saved_bp=r.commission_saved_bp,
                spread_saved_bp=r.equity_spread_saved_bp+r.option_spread_saved_bp,
                extra_slippage_saved_bp=r.slippage_saved_bp, funding_saved_bp=r.funding_saved_bp,
                worst_alt_loss_bp=r.alt_worst_loss_bp, worst_relative_gain_bp=r.worst_relative_gain_bp,
                daily_tickets=r.daily_tickets, alt_tickets=r.tickets, etf_tickets=r.etf_tickets,
                daily_mean_debt_pct=r.daily_avg_debt_pct, alt_mean_debt_pct=r.alt_avg_debt_pct,
                daily_peak_debt_pct=r.daily_peak_debt_pct, alt_peak_debt_pct=r.alt_peak_debt_pct,
                tracking_rms_bp=r.tracking_rms_bp, policy="保留逐股每日对冲",
                assessment="首次冻结的美国窗口，尾部观测过少",
                cost_scope="股票、ETF与期权报价；示例佣金、滑点和5%负现金融资"))
    return rows


def china_full_universe_rows():
    rows=[]
    studies=[("2014–2015 严格",["china_2014_2015"]),
             ("2014–2015 核准ETF停牌",["china_2014_2015_synchronized"]),
             ("2018–2025 原日期和错开日期",[f"china_universe_{y}" for y in range(2018,2026)])]
    keys=["phase","adv_band","cap_band","names"]
    for label,prefixes in studies:
        coverage=pd.concat([pd.read_csv(HERE/f"{p}_coverage.csv") for p in prefixes])
        sources=[f"{p}_windows.csv.gz" for p in prefixes if (HERE/f"{p}_windows.csv.gz").is_file()]
        data=pd.concat([pd.read_csv(HERE/s) for s in sources])
        formed=coverage.groupby(keys).size()
        for key,g in data.groupby(keys+["method"]):
            phase,adv,cap,n,method=key
            row=paired_row(g,0.)
            indices=resamples(len(g))
            gain=g.sort_values("signal")
            lower,upper=np.quantile(gain.net_gain_bp.to_numpy()[indices].mean(axis=1),[.025,.975])
            vals=top_mean(gain.alt_loss_bp.to_numpy()[indices])-top_mean(gain.daily_loss_bp.to_numpy()[indices])
            elo,ehi=np.quantile(vals,[.025,.975])
            total=int(formed.loc[key[:4]])
            rows.append(row|dict(market="中国股票与模型期权",size_rule="fixed_total",source=",".join(sources),
                family=f"深市当时全股票池、{label}、相位{phase}",adv_band=adv,cap_band=cap,names=n,method=method,
                eligible_calendar_windows=total,coverage_fraction=len(g)/total,tail_mass=.05*len(g),
                net_lo=lower,net_hi=upper,es_lo=elo,es_hi=ehi,stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
                infeasible_decision_share=g.infeasible.sum()/g.decisions.sum(),
                cost_scope="现金股息整手账，模拟佣金、价差、非线性冲击、实定卖出印花税和负现金融资"))
    return rows


def china_verified_action_rows():
    keys=["phase","signal","method"]
    group="adv_band=='low' and cap_band=='small' and names==100"
    old=pd.concat([pd.read_csv(HERE/f"china_universe_{year}_windows.csv.gz")
                   for year in range(2018,2026)]).query(group)
    extra=pd.read_csv(HERE/"china_action_audit_windows.csv").query(group+" and cohort>=2018")
    ledgers=pd.concat([old,extra],ignore_index=True)
    assert not ledgers.duplicated(keys).any()
    out=[]
    for summary in pd.read_csv(HERE/"china_action_audit_summary.csv").query("sample=='augmented'").itertuples():
        g=ledgers[ledgers.method.eq(summary.method)]
        g=g if summary.phase==-1 else g[g.phase.eq(summary.phase)]
        row=paired_row(g,0)
        np.testing.assert_allclose([row["net_gain_bp"],row["es_change_bp"]],
                                   [summary.mean_net_gain_bp,summary.es_change_bp],atol=1e-7)
        formed={-1:171,0:86,10:85}[summary.phase]
        out.append(row|dict(market="中国股票与模型期权",size_rule="fixed_total",
            source="china_action_audit_summary.csv",family=f"深市公司行动复核、相位{summary.phase}",
            adv_band="low",cap_band="small",names=100,method=summary.method,
            eligible_calendar_windows=formed,coverage_fraction=len(g)/formed,tail_mass=summary.tail_mass,
            net_lo=summary.gain_lo,net_hi=summary.gain_hi,es_lo=summary.es_lo,es_hi=summary.es_hi,
            stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),cost_scope="前收盘决定，股票及ETF权益对账、整手成本和负现金融资"))
    return out


def china_intraday_rows():
    file="china_preclose_2025_windows.csv"
    actual=pd.read_csv(HERE/file)
    recent_file="china_preclose_2025_recent_windows.csv"
    recent=pd.read_csv(HERE/recent_file)
    prior=pd.read_csv(HERE/"china_universe_2025_windows.csv.gz").query(
        "adv_band=='low' and cap_band=='small' and names==100 and method=='paired_orders'")
    old=prior[prior.signal.isin(actual.signal)]
    planned=pd.read_csv(HERE/"china_preclose_2025_coverage.csv")
    assert set(old.signal)==set(actual.signal)==set(recent.signal)==set(planned.loc[planned.status.eq("complete"),"signal"])
    out=[]
    for label,g,source in [("14:30",actual,file),("14:30前最近实际成交",recent,recent_file),
                           ("前一收盘",old,"china_universe_2025_windows.csv.gz")]:
        for subset,exclude in [("完整",False),("先导窗外",True)]:
            data=g[g.signal.ne("2025-01-20")] if exclude else g
            formed=len(planned)-int(exclude)
            out.append(paired_row(data,0.)|dict(market="中国股票与模型期权",size_rule="fixed_total",
                source=source,family=f"2025年深市同日期报单时钟、{label}、{subset}",
                adv_band="low",cap_band="small",names=100,method="paired_orders",
                eligible_calendar_windows=formed,coverage_fraction=len(data)/formed,tail_mass=.05*len(data),
                stamp_tax_saved_bp=data.stamp_tax_saved_bp.mean(),infeasible_decision_share=data.infeasible.sum()/data.decisions.sum(),
                cost_scope="相同日期收市撮合代理，整手、最低佣金、价差、印花税、冲击与负现金融资"))
    return out


def us_portfolio_rows():
    """Only compare complete, identical books underlying each registered method."""
    rows = []
    studies = [
        ("us_guard_2024_windows.csv.gz", "2024尾盘压力约束开发样本", False),
        ("us_industry_windows.csv.gz", "2022行业ETF、昨收决定、共同月份", True),
        ("us_guard_2024_incremental_windows.csv.gz", "2024尾盘本次交易压力开发样本", False),
    ]
    for source, family, industry in studies:
        w = pd.read_csv(HERE/source)
        if "_incremental_" in source:
            w = w[w.method.eq("quantity_local_guard")]
        boundary_src = "us_boundary_industry_windows.csv.gz" if industry else "us_boundary_2024_windows.csv.gz"
        ends = pd.read_csv(HERE/boundary_src)
        if industry:
            by_book = w.groupby("book").start.unique()
            shared = set(by_book["matched"]) & set(by_book["concentrated"])
            w = w[w.start.isin(shared)]
            keys = ["sector", "book", "names", "size_rule", "method"]
        else:
            keys = TRAITS + ["method"]
        for k, g in w[w.method.ne("daily")].groupby(keys):
            entry = dict(zip(keys, k))
            if industry:
                entry["industry_book"] = entry.pop("book")
            group = g.rename(columns={"start":"signal", "tickets":"alt_fills", "daily_tickets":"daily_fills",
                                     "equity_spread_saved_bp":"spread_saved_bp", "daily_avg_debt_pct":"daily_mean_debt_pct",
                                     "alt_avg_debt_pct":"alt_mean_debt_pct"}).copy()
            group["daily_loss_bp"] = -group.daily_pnl_bp
            group["alt_loss_bp"] = -group.alt_pnl_bp
            group["D_bp"] = -group.gross_holding_gain_bp
            result = paired_row(group, 0.)
            boundary = ends[ends.start.isin(g.start) & ends.names.eq(entry["names"]) &
                            ends.size_rule.eq(entry["size_rule"]) & ends.method.eq(entry["method"]) &
                            ends.book.eq(entry.get("industry_book","mixed"))]
            if not boundary.empty:
                mark = boundary[boundary.boundary.eq("existing_mark")]
                close = boundary[boundary.boundary.eq("existing_close")]
                assert len(mark) == len(close) == len(g)
                result.update(existing_mark_daily_worst_loss_bp=-mark.daily_pnl_bp.min(),
                              existing_mark_alt_worst_loss_bp=-mark.pnl_bp.min(),
                              closeout_net_gain_bp=close.net_gain_bp.mean(),
                              closeout_worst_loss_bp=-close.pnl_bp.min(),
                              closeout_max_remaining_stock_pct=close.stock_end_notional_bp.max()/100)
            rows.append(entry | result | dict(market="美国股票与上市期权", family=family, source=source,
                extra_slippage_saved_bp=g.slippage_saved_bp.mean(), etf_tickets=g.etf_tickets.mean(),
                impact_sensitivity_source="us_industry_impact.csv.gz" if industry else "",
                stress_down_iv_up_worst_bp=g.market_down_iv_up.max(), stressed_relative_worst_bp=g.common_relative.max(),
                fallback_windows=int(g.fallback.sum()), actual_initial_nominal_usd=g.nominal_usd.mean(),
                cost_scope="股票、ETF和期权报价；示例佣金、额外滑点和日历日5%负现金融资"))
    return rows


def us_replay_result(group):
    """Compute terminal absolute ES and reconcile the complete paired cost ledger."""
    data = group.rename(columns={"start":"signal","tickets":"alt_fills","daily_tickets":"daily_fills",
                                 "daily_avg_debt_pct":"daily_mean_debt_pct","alt_avg_debt_pct":"alt_mean_debt_pct"}).copy()
    data["daily_loss_bp"] = -data.daily_pnl_bp
    data["alt_loss_bp"] = -data.alt_pnl_bp
    data["D_bp"] = -data.gross_holding_gain_bp
    data["spread_saved_bp"] = data.equity_spread_saved_bp + data.option_spread_saved_bp
    assert data.allowance_bp.nunique()==1 and data.signal.is_unique
    np.testing.assert_allclose(data.cost_saved_bp,data.commission_saved_bp+data.spread_saved_bp+
                               data.slippage_saved_bp+data.funding_saved_bp,atol=1e-7)
    row=paired_row(data,data.allowance_bp.iloc[0])
    decisions=data.decisions.sum()
    return row | dict(extra_slippage_saved_bp=data.slippage_saved_bp.mean(),
        fallback_windows=int(data.fallback.sum()),etf_tickets=data.etf_tickets.mean(),
        actual_initial_nominal_usd=data.nominal_usd.mean(),tail_mass=.05*len(data),
        infeasible_decision_share=data.infeasible.sum()/decisions if decisions else np.nan,
        stress_down_iv_up_worst_bp=data.market_down_iv_up.max() if "market_down_iv_up" in data else np.nan,
        stressed_relative_worst_bp=data.common_relative.max() if "common_relative" in data else np.nan,
        worst_daily_loss_bp=data.daily_loss_bp.max(),
        cost_scope="观测报价，模拟佣金、线性滑点、日历日融资；只做多，主账无额外非线性冲击")


def additional_us_rows():
    rows=[]
    family_cols=["names","size_rule","method"]
    def add(data,family,source,dimensions,**common):
        for key,g in data.loc[data.method.ne("daily")].groupby(dimensions+family_cols):
            groups=dict(zip(dimensions+family_cols,key))
            rows.append(us_replay_result(g) | groups | common | dict(
                market="美国股票与上市期权",family=family,source=source))
    for suffix,label in [("","原记录"),("_adjusted","核准公司行动")]:
        prefix=f"us_guard_2022{suffix}"
        source=f"{prefix}_windows.csv.gz"
        family=f"2022分组、15:45、{label}"
        add(pd.read_csv(HERE/source),family,source,["adv_band","cap_band"],valuation="buyback")
        source=f"{prefix}_incremental_windows.csv.gz"
        add(pd.read_csv(HERE/source).query("method=='quantity_local_guard'"),family,source,
            ["adv_band","cap_band"],valuation="buyback")
    source="us_industry_preclose_windows.csv.gz"
    industry=pd.read_csv(HERE/source).rename(columns={"book":"industry_book"})
    dates=industry.groupby("industry_book").start.apply(set)
    common_dates=dates["concentrated"] & dates["matched"]
    add(industry[industry.start.isin(common_dates)],"2022行业ETF、15:45、共同月份",source,["sector","industry_book"],
        valuation="buyback",impact_sensitivity_source="us_industry_preclose_impact.csv.gz")
    for source,label in [("us_paired_style_windows.csv.gz","连续风险历史"),
                         ("us_paired_style_synchronized_windows.csv.gz","共同单日风险历史")]:
        add(pd.read_csv(HERE/source),"2022分组、15:45、反向订单配对、"+label,source,
            ["adv_band","cap_band"],valuation="existing_mark")
    source="us_two_session_windows.csv.gz"
    for history,g in pd.read_csv(HERE/source).groupby("history_rule"):
        data=g[g.method.isin(["forced_even","two_cost"])].copy()
        data["decisions"]=data.discretionary_decisions
        add(data,"2022分组、两日下单和回补费用、"+history,source,["adv_band","cap_band"],valuation="existing_mark")
    periods=[("2016–2021","昨收",[f"us_long_{y}_prior_windows.csv.gz" for y in range(2016,2022)]),
             ("2025","昨收",["us_long_2025_prior_windows.csv.gz"])]
    for year in (2020,2025):
        source=f"us_long_{year}_preclose_windows.csv.gz"
        if (HERE/source).is_file():
            periods.append((str(year),"15:45",[source]))
    for year in (2020,2024,2025):
        source=f"us_delta_{year}_windows.csv.gz"
        if not (HERE/source).exists():
            continue
        frame=pd.read_csv(HERE/source).rename(columns={"signal":"delta_signal","daily_fallback":"fallback"})
        bands={} if year==2024 else {"adv_band":"high","cap_band":"large"}
        for estimator,g in frame.groupby("delta_signal"):
            add(g,f"{year}、15:45、delta 信号 {estimator}",source,[],valuation="existing_mark",
                impact_sensitivity_source=f"us_delta_{year}_impact.csv.gz",**bands)
        if year==2020 and (HERE/"us_delta_2020_crossed_windows.csv.gz").is_file():
            extra_source="us_delta_2020_crossed_windows.csv.gz"
            extra=pd.read_csv(HERE/extra_source).rename(columns={"signal":"delta_signal","daily_fallback":"fallback"})
            combined=pd.concat([frame,extra])
            assert not combined.duplicated(["start","names","delta_signal","method"]).any()
            for estimator,g in combined.groupby("delta_signal"):
                add(g,f"2020、15:45、核准交叉报价、delta 信号 {estimator}",source+","+extra_source,[],
                    valuation="existing_mark",**bands)
    for period,clock,sources in periods:
        data=pd.concat([pd.read_csv(HERE/path) for path in sources])
        for boundary,g in data.groupby("boundary"):
            label={"existing_mark":"持有并按市值","buyback":"买回期权"}[boundary]
            add(g,f"高成交额较大市值、{period}、{clock}、{label}",",".join(sources),[],
                adv_band="high",cap_band="large",valuation=boundary)
    return rows


def recovery_rows():
    rows=[]
    keys=["names","adv_band","cap_band","method"]
    def joint(row,bounds,key):
        result=bounds.loc[key]
        np.testing.assert_allclose([row["net_gain_bp"],row["es_change_bp"]],
                                   [result.net_gain_bp,result.es_change_bp],atol=2e-7)
        row.update(net_joint_lo=result.net_joint_lo,es_joint_hi=result.es_joint_hi,
                   joint_reference="同市场同日历各组与各候选联合 95% 单侧界，连续六窗")
    us=pd.read_csv(HERE/"us_reentry_calendar_bounds.csv").query("block==6").set_index(["year",*keys])
    for year in (2020,2022,2024,2025):
        source=f"us_reentry_{year}_windows.csv.gz"
        w=pd.read_csv(HERE/source).query("method!='daily'")
        for key,g in w.groupby(keys):
            row=us_replay_result(g)|dict(zip(keys,key))|dict(market="美国股票与上市期权",
                 family=f"{year}、15:45、次日回归每日库存",size_rule=g.size_rule.iloc[0],
                 source=source,valuation="existing_mark",impact_sensitivity_source=f"us_reentry_{year}_impact.csv.gz")
            joint(row,us,(year,*key))
            rows.append(row)
    bounds=pd.read_csv(HERE/"china_reentry_bounds.csv").query("block==6").set_index(keys)
    sources=[f"china_reentry_windows_{year}.csv.gz" for year in (2024,2025)]
    w=pd.concat([pd.read_csv(HERE/f) for f in sources]).query("method!='daily'")
    for scope,sample,source in [("2024",w[w.year==2024],sources[0]),("2025",w[w.year==2025],sources[1]),
                                ("2024–2025",w,",".join(sources))]:
        for key,g in sample.groupby(keys):
            row=paired_row(g,0.)|dict(zip(keys,key))|dict(market="中国股票与模型期权",
                 family=f"{scope}、14:30、次日回归每日库存",size_rule="fixed_total",source=source,
                 stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
                 cost_scope="整手、成交容量、股票卖出税、最低佣金、模拟价差与平方根冲击、日历融资")
            if scope=="2024–2025":joint(row,bounds,key)
            rows.append(row)
    return rows


def band_rows():
    """Report each new control against the daily seller book; secondary benchmarks stay in paired tables."""
    rows = []
    keys = ["names", "adv_band", "cap_band", "method"]

    def attach(row, result):
        np.testing.assert_allclose(
            [row["net_gain_bp"], row["es_change_bp"]],
            [result.net_gain_bp, result.es_change_bp],
            atol=3e-7,
        )
        row.update(
            net_joint_lo=result.net_joint_lo,
            es_joint_hi=result.es_joint_hi,
            joint_reference="同市场同日历，所有次基准、组别与方法，连续六窗联合单侧界",
        )

    for year in (2020, 2021, 2022, 2024, 2025):
        tab = pd.read_csv(HERE / f"delta_bands/us_band_{year}_summary.csv")
        bounds = (
            pd.read_csv(HERE / f"delta_bands/us_band_{year}_comparisons.csv")
            .query("reference=='daily' and block==6")
            .set_index(keys)
        )
        for item in tab.to_dict("records"):
            if item["method"] in ("daily", "expanded_es", "expanded_cost") and not (
                year == 2021 and item["method"] != "daily"
            ):
                continue
            row = {
                k: v
                for k, v in item.items()
                if k
                not in (
                    "year",
                    "band_admitted",
                    "etf_admitted",
                    "etf_attempt",
                    "risk_checked",
                    "end_remaining_shares_max",
                    "effective_names",
                )
            }
            row.update(
                market="美国股票与上市期权",
                family=f"{year}、15:45、逐股带与隔日对照",
                source=f"delta_bands/us_band_{year}_windows.csv.gz",
                valuation="existing_mark",
                impact_sensitivity_source=f"delta_bands/us_band_{year}_impact_summary.csv",
            )
            attach(row, bounds.loc[tuple(row[k] for k in keys)])
            rows.append(row)
    sources = [f"delta_bands/china_band_windows_{year}.csv.gz" for year in (2024, 2025)]
    all_years = pd.concat([pd.read_csv(HERE / f) for f in sources])
    bounds = (
        pd.read_csv(HERE / "delta_bands/china_band_bounds.csv")
        .query("reference=='daily' and block==6")
        .set_index(keys)
    )
    for span, g, source in (
        ("2024", all_years[all_years.year.eq(2024)], sources[0]),
        ("2025", all_years[all_years.year.eq(2025)], sources[1]),
        ("2024–2025", all_years, ",".join(sources)),
    ):
        for key, part in g[~g.method.isin(["daily", "mean_es"])].groupby(keys):
            row = (
                paired_row(part, 0.0)
                | dict(zip(keys, key))
                | dict(
                    market="中国股票与模型期权",
                    size_rule="fixed_total",
                    family=f"{span}、14:30、逐股带与隔日对照",
                    source=source,
                    tail_mass=len(part) * 0.05,
                    stamp_tax_saved_bp=part.stamp_tax_saved_bp.mean(),
                    cost_scope="整手、成交容量、股票卖出税、最低佣金、模拟价差与平方根冲击、日历融资",
                )
            )
            if span == "2024–2025":
                attach(row, bounds.loc[key])
            rows.append(row)
    source = "delta_bands/china_band_forward_segments.csv"
    segments = pd.read_csv(HERE / source).query(
        "method!='daily' and period in ['standalone10','full20']"
    )
    for r in segments.itertuples():
        rows.append(
            dict(
                market="中国股票与模型期权",
                family=f"2026年1月5日锁定、不交易带、连续{r.horizon}交易日",
                size_rule="fixed_total",
                names=r.names,
                adv_band=r.adv_band,
                cap_band=r.cap_band,
                method=r.method,
                windows=1,
                allowance_bp=0,
                policy="保留逐股每日对冲",
                assessment="单一连续持仓期，实测损失，未估总体ES",
                net_gain_bp=r.net_gain_bp,
                cost_saved_bp=r.cost_saved_bp,
                gross_holding_gain_bp=r.holding_gain_bp,
                daily_realized_loss_bp=-r.daily_net_pnl_bp,
                alt_realized_loss_bp=-r.net_pnl_bp,
                daily_tickets=r.daily_tickets,
                alt_tickets=r.tickets,
                commission_saved_bp=r.commission_saved_bp,
                spread_saved_bp=r.spread_saved_bp,
                impact_saved_bp=r.impact_saved_bp,
                stamp_tax_saved_bp=r.stamp_tax_saved_bp,
                funding_saved_bp=r.funding_saved_bp,
                source=source,
                cost_scope="整手、当地卖出税和模拟费用、分红及连续融资",
            )
        )
    for market, label in (
        ("china", "中国股票与模型期权"),
        ("us", "美国股票与上市期权"),
    ):
        source = f"delta_bands/{market}_band_forward_selection.csv"
        for r in pd.read_csv(HERE / source).query("block==6").itertuples():
            rows.append(
                dict(
                    market=label,
                    family=f"逐股带或隔日按{r.train_year}年训练、{r.test_year}年验证",
                    size_rule="fixed_total" if market == "china" else "oi_10pct",
                    names=r.names,
                    adv_band=r.adv_band,
                    cap_band=r.cap_band,
                    method=f"{r.selector}/{r.selected}",
                    windows=r.windows,
                    allowance_bp=r.allowance_bp,
                    policy="保留逐股每日对冲",
                    assessment="预设额度下按历史已结清窗口选择，表内为测试年表现",
                    net_gain_bp=r.net_gain_bp,
                    cost_saved_bp=r.cost_saved_bp,
                    gross_holding_gain_bp=r.holding_gain_bp,
                    es_change_bp=r.es_change_bp,
                    daily_tickets=r.daily_fills,
                    alt_tickets=r.alt_fills,
                    net_joint_lo=r.net_joint_lo,
                    es_joint_hi=r.es_joint_hi,
                    tail_mass=r.tail_mass,
                    source=source,
                    daily_es95_bp=r.daily_es95_bp,
                    alt_es95_bp=r.alt_es95_bp,
                    joint_reference="测试年四个研究额度、两套选择程序及全部组别共享日历六窗联合单侧界",
                )
            )
    return rows


def band_trait_rows():
    rows = []
    for year in (2020, 2021, 2025):
        source = f"delta_bands/us_band_{year}_trait_windows.csv.gz"
        books = pd.read_csv(HERE / source).query("method!='daily'")
        bounds = pd.read_csv(HERE / f"delta_bands/us_band_{year}_traits.csv").query(
            "block==6"
        )
        for item in bounds.itertuples():
            part = books[
                (books.sorting == item.sorting)
                & (books.half == item.half)
                & (books.size_rule == item.size_rule)
                & (books.method == item.method)
            ]
            result = us_replay_result(part.assign(fallback=False))
            result.pop("fallback_windows")
            np.testing.assert_allclose(
                [result["net_gain_bp"], result["es_change_bp"]],
                [item.net_gain_bp, item.es_change_bp],
                atol=2e-7,
            )
            rows.append(
                result
                | dict(
                    market="美国股票与上市期权",
                    names=50,
                    adv_band="high",
                    cap_band="large",
                    family=f"{year}、母名单成交额层内按{item.sorting}分组、{item.half}",
                    size_rule=item.size_rule,
                    method=item.method,
                    source=source,
                    net_joint_lo=item.net_joint_lo,
                    es_joint_hi=item.es_joint_hi,
                    weighted_volatility=item.volatility,
                    weighted_cash_gamma=item.cash_gamma,
                    weighted_delta=item.delta,
                    weighted_moneyness=item.spot_over_strike,
                    weighted_dte_days=item.dte_days,
                    mean_pair_correlation=item.avg_correlation,
                    effective_names=item.effective_names,
                    joint_reference="同年两种排序和仓位、两半组合与两种带宽，六窗联合单侧界",
                )
            )
    return rows


def band_borrow_rows():
    source = "delta_bands/us_band_borrow_summary.csv"
    frame = pd.read_csv(HERE / source).query("reference=='daily' and method!='none'")
    bounds = pd.read_csv(HERE / "delta_bands/us_band_borrow_bounds.csv").query(
        "block==6 and reference=='daily'"
    )
    entries = frame.merge(
        bounds[["year", "names", "method", "net_joint_lo", "es_joint_hi"]],
        on=["year", "names", "method"],
        how="left",
        validate="one_to_one",
    )
    rows = []
    for r in entries.itertuples():
        holding = r.etf_holding_gain_bp + r.stock_holding_gain_bp
        np.testing.assert_allclose(r.mean_net_bp, holding + r.cost_saved_bp, atol=1e-7)
        rows.append(
            dict(
                market="美国股票与上市期权",
                family=f"{r.year}、固定股票0.05带和ETF券源情景",
                size_rule="oi_10pct",
                names=r.names,
                adv_band="high",
                cap_band="large",
                method=r.method,
                windows=r.windows,
                allowance_bp=0,
                policy="保留逐股每日对冲",
                assessment="券源和费率为假设，尾部观测有限",
                net_gain_bp=r.mean_net_bp,
                cost_saved_bp=r.cost_saved_bp,
                gross_holding_gain_bp=holding,
                daily_es95_bp=r.reference_es95_bp,
                alt_es95_bp=r.policy_es95_bp,
                es_change_bp=r.es_change_bp,
                etf_tickets=r.etf_tickets_total / r.windows,
                tail_mass=r.tail_mass,
                net_joint_lo=r.net_joint_lo,
                es_joint_hi=r.es_joint_hi,
                market_up_iv_up_difference_of_worst_bp=r.market_up_iv_up_excess_worst_bp,
                cost_scope="股票带与ETF逐单价差、模拟佣金及滑点、日历融资、条件券源、抵押和有符号股息",
                source=source,
            )
        )
    return rows


def band_recovered_rows():
    prefix = "delta_bands/us_band_recovery_2021_"
    summary = pd.read_csv(HERE / (prefix + "summary.csv"))
    bound = pd.read_csv(HERE / (prefix + "bounds.csv")).query("family=='mechanical' and block==6")
    results = []
    fixed = dict(
        market="美国股票与上市期权", size_rule="oi_10pct", adv_band="high", cap_band="large",
        policy="保留逐股每日对冲", eligible_calendar_windows=25,
        cost_scope="模拟收盘成交，佣金、双边价差、滑点及负现金融资；冲击另计",
        impact_sensitivity_source=prefix + "impact_summary.csv",
    )
    for r in summary.query("scope in ['close_repaired','verified'] and method!='daily'").merge(
        bound[["scope", "names", "method", "net_joint_lo", "es_joint_hi"]],
        on=["scope", "names", "method"], validate="one_to_one",
    ).itertuples():
        results.append(fixed | dict(
            family=f"美国2021年覆盖复验、{r.scope}", method=r.method, names=r.names,
            allowance_bp=0, windows=r.windows, coverage_fraction=r.windows/25, tail_mass=r.tail_mass,
            daily_tickets=r.daily_fills, alt_tickets=r.alt_fills, net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es95_bp, alt_es95_bp=r.alt_es95_bp,
            es_change_bp=r.es_change_bp, net_joint_lo=r.net_joint_lo, es_joint_hi=r.es_joint_hi,
            assessment="完整可估值子样本，六窗联合界限", source=prefix+"summary.csv",
        ))
    for name in ("full_calendar", "full_selection"):
        source = prefix + name + ".csv"
        report = pd.read_csv(HERE / source).query("block==6")
        if name == "full_calendar":
            report = report[report.family.isin(["targeted", "mechanical"])].assign(allowance_bp=0)
        else:
            report = report.rename(columns={"selected": "method"})
            report["family"] = "frozen_" + report.selector
        for r in report.itertuples():
            results.append(fixed | dict(
                family=f"美国2021年全日历、{r.family}", names=r.names, method=r.method,
                allowance_bp=r.allowance_bp, windows=r.windows, coverage_fraction=1,
                tail_mass=r.windows*.05, fully_valued_windows=r.fully_valued,
                net_gain_bp=r.net_gain_floor_bp, net_gain_ceiling_bp=r.net_gain_ceiling_bp,
                cost_saved_bp=r.cost_saved_floor_bp, cost_saved_ceiling_bp=r.cost_saved_ceiling_bp,
                gross_holding_gain_bp=r.holding_gain_bp, daily_es95_bp=r.daily_es95_bp,
                alt_es95_bp=r.alt_es95_bp, es_change_bp=r.es_change_bp,
                daily_tickets=r.daily_fills, alt_tickets=r.alt_fills,
                net_joint_lo=r.net_joint_lower_floor_bp, es_joint_hi=r.es_joint_upper_ceiling_bp,
                joint_reference=source + ", six-window blocks; see three-window bounds in source",
                impact_sensitivity_source=prefix + "full_impact.csv",
                assessment="全25窗；净差与节费取已识别下界，整账ES按中价，研究主额度为零",
                source=source,
            ))
    return results


def nested_rows():
    source = "delta_bands/us_nested_summary.csv"
    complete = pd.read_csv(HERE / source).query("scope=='common_dates'")
    limits = pd.read_csv(HERE / "delta_bands/us_nested_blocks.csv").query("block==6").set_index(
        ["rule","names_or_contrast","metric"])
    full = pd.read_csv(HERE / "delta_bands/us_nested_ge_paired.csv").set_index(["rule","names"])
    rows = []
    for r in complete.itertuples():
        annual = full.loc[r.rule, r.names]
        key = (r.rule, str(r.names))
        rows.append(dict(
            market="美国股票与上市期权", family="美国2021年同一母账嵌套50/75/100", size_rule=r.rule,
            adv_band="high", cap_band="large", method="band02", names=r.names, windows=r.windows,
            eligible_calendar_windows=25, coverage_fraction=r.windows/25, tail_mass=r.tail_mass, allowance_bp=0,
            policy="保留逐股每日对冲", assessment="24个共同完整窗；全25期均值界和已识别ES另列",
            net_gain_bp=r.net_gain_bp, cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es95_bp, alt_es95_bp=r.alt_es95_bp, es_change_bp=r.es_diff_bp,
            daily_tickets=r.daily_tickets, alt_tickets=r.band_tickets, nominal_usd=r.nominal_usd,
            effective_names=r.effective_names, commission_saved_bp=r.commission_saved_bp,
            funding_saved_bp=r.funding_saved_bp, net_joint_lo=limits.loc[(*key, "net_gain_bp"),"joint_lower"],
            es_joint_hi=limits.loc[(*key,"es_diff_bp"),"joint_upper"], source=source,
            joint_reference="delta_bands/us_nested_blocks.csv, 24 common dates; six-window two-sided simultaneous bounds",
            full_calendar_net_floor_bp=annual.annual_paired_lower_bp, full_calendar_net_ceiling_bp=annual.annual_paired_upper_bp,
            full_calendar_es_change_bp=annual.annual_delta_es_ceiling_bp, full_calendar_windows=25,
            cost_scope="实际收盘盘口、模拟整股成交、佣金最低票费、滑点与日历负现金融资",
        ))
    return rows


def ticket_cost_rows():
    rows = []
    for year in (2019, 2021, 2025):
        source = f"delta_bands/us_tail_fee_{year}_summary.csv"
        bounds = pd.read_csv(HERE / f"delta_bands/us_tail_fee_{year}_bounds.csv")
        gains = pd.read_csv(HERE / source).query("reference=='daily'")
        for r in gains.itertuples():
            confidence = bounds[(bounds.reference=="daily") & (bounds.scope==r.scope) & (bounds.names==r.names)]
            values = dict(
                market="美国股票与上市期权", family=f"美国{year}年逐笔最低费与整账ES/{r.scope}",
                names=r.names, size_rule="oi_10pct", adv_band="high", cap_band="large",
                method=r.method, windows=r.windows, allowance_bp=r.allowance_bp,
                eligible_calendar_windows=r.planned, coverage_fraction=r.windows/r.planned, tail_mass=.05*r.windows,
                policy="保留逐股每日对冲", assessment="已登记整账ES判定；非零预算为敏感性",
                net_gain_bp=r.mean_net_bp, cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
                daily_es95_bp=r.reference_es_bp, alt_es95_bp=r.absolute_es_bp, es_change_bp=r.es_diff_bp,
                daily_tickets=r.ref_tickets, alt_tickets=r.avg_tickets, commission_saved_bp=r.commission_saved_bp,
                spread_saved_bp=r.equity_spread_saved_bp, extra_slippage_saved_bp=r.slippage_saved_bp,
                impact_saved_bp=r.impact_saved_bp, funding_saved_bp=r.funding_saved_bp, source=source,
                cost_scope="研究逐笔最低费和0.2平方根冲击；逐日重算负现金融资",
            )
            if r.allowance_bp == 0:
                assert set(confidence.block)=={3,6}
                values.update(net_joint_lo=confidence.net_joint_lo.min(), es_joint_hi=confidence.es_joint_hi.max(),
                              joint_reference=f"delta_bands/us_tail_fee_{year}_bounds.csv (3/6窗取保守端点)")
            rows.append(values)
        fund_source = f"delta_bands/us_ticket_etf_{year}_summary.csv"
        funds = pd.read_csv(HERE / fund_source).query("reference=='daily'")
        fb = pd.read_csv(HERE / f"delta_bands/us_ticket_etf_{year}_bounds.csv").query("reference=='daily'")
        fund_windows = pd.read_csv(HERE / f"delta_bands/us_ticket_etf_{year}_windows.csv.gz").query("method=='ticket_etf'")
        for r in funds.itertuples():
            g = fund_windows[fund_windows.names.eq(r.names)]
            if r.scope == "strict":
                g = g[g.original_status.eq("complete")]
            assert len(g) == r.windows
            ci = fb[fb.scope.eq(r.scope) & fb.names.eq(r.names)]
            assert set(ci.block)=={3, 6}
            rows.append(dict(market="美国股票与上市期权", family=f"美国{year}年逐笔延期与ETF联合选单/{r.scope}",
                names=r.names, size_rule="oi_10pct", adv_band="high", cap_band="large",
                method="ticket_etf", windows=r.windows, allowance_bp=0, eligible_calendar_windows=r.planned,
                coverage_fraction=r.windows/r.planned, tail_mass=.05*r.windows, policy="保留逐股每日对冲",
                assessment="探索性联合优化，允许两只多头ETF与次日回补",
                net_gain_bp=r.net_gain_bp, cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.gross_gap_bp,
                daily_es95_bp=top_mean(-g.daily_pnl_bp)[0], alt_es95_bp=top_mean(-g.alt_pnl_bp)[0], es_change_bp=r.es_diff_bp,
                daily_tickets=r.ref_tickets, alt_tickets=r.tickets, etf_tickets=r.fund_tickets/r.windows,
                net_joint_lo=ci.net_joint_lo.min(), es_joint_hi=ci.es_joint_hi.max(), source=fund_source,
                joint_reference=f"delta_bands/us_ticket_etf_{year}_bounds.csv (3/6窗取保守端点)"))
    return rows


def structural_rows():
    rows = []
    for year in (2019, 2021, 2022, 2023, 2025):
        source = f"delta_bands/us_structural_{year}_summary.csv"
        evidence = pd.read_csv(HERE / source).query("reference=='daily'")
        bounds = pd.read_csv(HERE / f"delta_bands/us_structural_{year}_bounds.csv").query("reference=='daily'")
        keys = ["scope", "names", "portfolio", "size_rule", "funds"]
        for r in evidence.itertuples():
            family = f"美国{year}年隔夜结构压力/{r.portfolio}/{r.funds}/{r.scope}"
            industry = r.portfolio in ("concentrated", "matched")
            row = dict(market="美国股票与上市期权", family=family, names=r.names, size_rule=r.size_rule,
                       adv_band="matched" if industry else "high", cap_band="matched" if industry else "large",
                       industry_book=r.portfolio if industry else None, method=r.method, windows=r.windows,
                       eligible_calendar_windows=r.planned, coverage_fraction=r.windows/r.planned,
                       allowance_bp=r.allowance_bp, tail_mass=r.tail_mass, policy="保留逐股每日对冲",
                       assessment="登记的后期历史检验" if year==2023 else "历史回放及压力分项对照",
                       net_gain_bp=r.mean_net_bp, cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
                       daily_es95_bp=r.reference_es_bp, alt_es95_bp=r.absolute_es_bp, es_change_bp=r.es_diff_bp,
                       daily_tickets=r.ref_tickets, alt_tickets=r.tickets, etf_tickets=r.fund_tickets/r.windows,
                       commission_saved_bp=r.commission_saved_bp, spread_saved_bp=r.equity_spread_saved_bp,
                       extra_slippage_saved_bp=r.slippage_saved_bp, impact_saved_bp=r.impact_saved_bp,
                       funding_saved_bp=r.funding_saved_bp, source=source)
            if r.method == "structural":
                q = bounds.set_index(keys).loc[[tuple(getattr(r,k) for k in keys)]]
                assert set(q.block)=={3,6}
                row.update(net_joint_lo=q.net_joint_lo.min(), es_joint_hi=q.es_joint_hi.max(),
                           joint_reference=f"delta_bands/us_structural_{year}_bounds.csv")
            rows.append(row)
    source = "china_structural_summary.csv"
    bounds = pd.read_csv(HERE / "china_structural_bounds.csv").set_index(["names", "adv_band", "cap_band"])
    for r in pd.read_csv(HERE/source).itertuples():
        row = dict(market="中国股票与模型期权", family=f"深市隔夜库存压力/{r.period}", names=r.names,
                   size_rule="fixed_total", adv_band=r.adv_band, cap_band=r.cap_band, method=r.method,
                   windows=r.windows, eligible_calendar_windows=r.scheduled, coverage_fraction=r.windows/r.scheduled,
                   tail_mass=r.tail_mass, allowance_bp=0, policy="保留逐股每日对冲", assessment="历史回放及压力分项对照",
                   net_gain_bp=r.net_gain_bp, cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
                   daily_es95_bp=r.daily_es95_bp, alt_es95_bp=r.alt_es95_bp, es_change_bp=r.es_change_bp,
                   daily_tickets=r.daily_fills, alt_tickets=r.alt_fills, source=source,
                   etf_tickets=r.etf_fills/r.windows, **{c:getattr(r,c) for c in COST+["stamp_tax_saved_bp"]})
        if r.period=="pooled" and r.method=="structural":
            q = bounds.loc[[(r.names,r.adv_band,r.cap_band)]]
            assert set(q.block)=={3,6}
            row.update(net_joint_lo=q.net_joint_lo.min(), es_joint_hi=q.es_joint_hi.max(),
                       joint_reference="china_structural_bounds.csv")
        rows.append(row)
    return rows


def center_application_rows():
    base = dict(market="美国股票与上市期权", names=50, size_rule="oi_10pct", adv_band="high", cap_band="large",
                method="band02", allowance_bp=0)
    rows = []
    summary = "delta_bands/us_center_execution_summary.csv"
    limits = "delta_bands/us_center_execution_bounds.csv"
    keys = ["price","scale","no_floor"]
    bounds = pd.read_csv(HERE / limits).groupby(keys,as_index=False).agg(lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    results = pd.read_csv(HERE / summary).query("period == 'all'").merge(bounds,on=keys,how="left",validate="one_to_one")
    for r in results.itertuples():
        passed = r.lo > 0 and r.hi <= 0
        rows.append(base | dict(family=f"69本成交敏感性/{r.price}/费率{r.scale}/免最低费{r.no_floor}", windows=r.windows,
            eligible_calendar_windows=75,coverage_fraction=r.windows/75,tail_mass=.05*r.windows,
            policy="该回放费用下达到双界，实盘需核成交" if passed else "保留逐股每日对冲",
            assessment="同单改执行与估值，按原69本配对", source=summary,
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=r.holding_gain_bp+r.mark_difference_bp,close_fill_difference_bp=r.close_fill_difference_bp,
            daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.alt_es_bp,es_change_bp=r.es_change_bp,
            daily_tickets=r.daily_fills,alt_tickets=r.alt_fills,net_joint_lo=r.lo,es_joint_hi=r.hi,
            joint_reference=limits if pd.notna(r.lo) else None))
    summary = "delta_bands/us_goog_recovery_summary.csv"
    limits = "delta_bands/us_goog_recovery_bounds.csv"
    bounds=pd.read_csv(HERE / limits).groupby("coordinate",as_index=False).agg(lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    for r in pd.read_csv(HERE/summary).merge(bounds,on="coordinate",validate="one_to_one").itertuples():
        assert np.isclose(r.daily_es_lower,r.daily_es_upper) and np.isclose(r.alt_es_lower,r.alt_es_upper)
        rows.append(base | dict(family=f"71本含KMR与GOOG补充/{r.coordinate}", windows=r.windows,
            eligible_calendar_windows=75,coverage_fraction=r.windows/75,tail_mass=.05*r.windows,
            policy="可识别账达到历史双界，需核复杂交付及实际费用",assessment="未付权益同额，合并尾部可识别",
            net_gain_bp=r.mean_net_bp,cost_saved_bp=r.mean_saved_bp,gross_holding_gain_bp=r.mean_holding_bp,
            daily_es95_bp=r.daily_es_lower,alt_es95_bp=r.alt_es_lower,es_change_bp=r.es_change_upper,
            net_joint_lo=r.lo,es_joint_hi=r.hi,joint_reference=limits,source=summary))
    return rows


def early_confirmation_rows():
    prefix = "delta_bands/us_band_confirm_"
    summary = pd.read_csv(HERE / (prefix + "summary.csv"))
    bound_file = prefix + "bounds.csv"
    bounds = pd.read_csv(HERE / bound_file)
    keys = ["period","scope"]
    limits = bounds.groupby(keys,as_index=False).agg(lo=("net_joint_lo","min"), hi=("es_joint_hi","max"),
                                                   blocks=("block","nunique"))
    rows = []
    for r in summary.merge(limits,on=keys,how="left",validate="one_to_one").itertuples():
        primary = r.period == "all" and r.scope == "verified"
        passed = primary and r.blocks == 2 and r.lo > 0 and r.hi <= 0
        rows.append(dict(market="美国股票与上市期权", family=f"2013–2015早期确认/{r.period}/{r.scope}",
             names=50, size_rule="oi_10pct", adv_band="high",cap_band="large",method="band02",windows=r.windows,
             eligible_calendar_windows=r.planned,coverage_fraction=r.windows/r.planned,allowance_bp=0,tail_mass=r.tail_mass,
             policy="独立历史样本达到研究双界，待真实成本验证" if passed else "保留逐股每日对冲",
             assessment="跨年预登记主比较" if primary else "严格来源、分年或留年敏感性",
             net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
             daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.alt_es_bp,es_change_bp=r.es_change_bp,
             daily_tickets=r.daily_fills,alt_tickets=r.alt_fills,commission_saved_bp=r.commission_saved_bp,
             spread_saved_bp=r.equity_spread_saved_bp,impact_saved_bp=r.impact_saved_bp,
             extra_slippage_saved_bp=r.slippage_saved_bp,funding_saved_bp=r.funding_saved_bp,
             alt_peak_debt_pct=r.peak_debt_pct,tracking_rms_bp=r.tracking_rms_bp,
             net_joint_lo=r.lo,es_joint_hi=r.hi,joint_reference=bound_file if r.blocks==2 else None,
             source=prefix+"summary.csv"))
    return rows


def china_stock_subset_rows():
    source = "delta_bands/china_stock_subset_summary.csv"
    links = "delta_bands/china_stock_subset_bounds.csv"
    keys = ["names", "adv_band", "cap_band"]
    summary = pd.read_csv(HERE/source)
    bounds = pd.read_csv(HERE/links).groupby(keys).agg(lo=("net_joint_lo", "min"),
        hi=("es_joint_hi", "max"), blocks=("block", "nunique"))
    assert bounds.blocks.eq(2).all()
    rows = []
    for r in summary.itertuples():
        row = dict(market="深市股票与模型个股期权", family=f"期初逐股选择十日对冲/{r.period}",
                   names=r.names, adv_band=r.adv_band, cap_band=r.cap_band, method=r.method,
                   size_rule="fixed_total", windows=r.windows, tail_mass=.05*r.windows,
                   allowance_bp=0, policy="保留逐股每日对冲",
                   assessment="已见市场，整账ES约束选股与同数量随机对照", source=source,
                   net_gain_bp=r.net_gain_bp, cost_saved_bp=r.cost_saved_bp,
                   gross_holding_gain_bp=r.holding_gain_bp, daily_es95_bp=r.daily_es_bp,
                   alt_es95_bp=r.candidate_es_bp, es_change_bp=r.es_change_bp)
        if r.method == "subset" and r.period == "pooled":
            bound = bounds.loc[(r.names, r.adv_band, r.cap_band)]
            row.update(net_joint_lo=bound.lo, es_joint_hi=bound.hi, joint_reference=links)
        rows.append(row)
    return rows


def china_stock_cost_rows():
    source = "delta_bands/china_stock_cost_summary.csv"
    bounds_source = "delta_bands/china_stock_cost_bounds.csv"
    keys = ["names", "adv_band", "cap_band", "method"]
    bounds = pd.read_csv(HERE/bounds_source).groupby(keys).agg(lo=("net_joint_lo","min"),
        hi=("es_joint_hi","max"), blocks=("block","nunique"))
    assert bounds.blocks.eq(2).all()
    rows = []
    def result(r, family, file, names, adv, cap):
        return dict(market="深市股票与模型个股期权", family=family, names=names, adv_band=adv,
            cap_band=cap, method=r.method, size_rule="fixed_total", windows=r.windows, tail_mass=.05*r.windows,
            allowance_bp=0, policy="保留逐股每日对冲", source=file, net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es_bp, alt_es95_bp=r.candidate_es_bp, es_change_bp=r.es_change_bp)
    for r in pd.read_csv(HERE/source).query("reference=='daily'").itertuples():
        row=result(r,f"期初按节费选择十日对冲/{r.period}",source,r.names,r.adv_band,r.cap_band)
        row.update(assessment="费用目标；八组两约束共同检验",)
        if r.period=="pooled":
            b=bounds.loc[tuple(getattr(r,k) for k in keys)]
            row.update(net_joint_lo=b.lo,es_joint_hi=b.hi,joint_reference=bounds_source)
        rows.append(row)
    file = "delta_bands/china_stock_cost_deliveries_summary.csv"
    for r in pd.read_csv(HERE/file).query("method!='daily'").itertuples():
        row=result(r,f"2026年同名册十日回放/{r.scope}",file,50,"high","large")
        row.update(assessment="先登记的新十日窗口，旧一年期研究使用过同期行情；ES 等于单本最坏损失",
                   eligible_calendar_windows=12,coverage_fraction=r.windows/12)
        rows.append(row)
    file = "delta_bands/china_stock_cost_november.csv"
    for r in pd.read_csv(HERE/file).query("method!='daily'").itertuples():
        rows.append(dict(market="深市股票与模型个股期权",family="2026年11月独立市场单窗/14:30",
            names=50,adv_band="high",cap_band="large",method=r.method,size_rule="fixed_total",windows=1,
            policy="保留逐股每日对冲", source=file, allowance_bp=0,eligible_calendar_windows=1,coverage_fraction=1,
            assessment="独立单窗实现损益，总体尾部待验证",net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=-r.D_bp,daily_realized_loss_bp=r.daily_loss_bp,alt_realized_loss_bp=r.alt_loss_bp,
            daily_tickets=r.daily_fills,alt_tickets=r.alt_fills,alt_peak_debt_pct=r.peak_debt_pct))
    file = "delta_bands/china_long_stress_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        row = dict(market="深市股票与模型个股期权", family=f"五段长期共同波动压力/{r.period}",
            names=50, adv_band="high", cap_band="large", method="fees_es_stress", size_rule="fixed_total",
            windows=r.windows, allowance_bp=0, policy="保留逐股每日对冲", source=file,
            assessment=f"研发回放，{r.windows} 本放行 {r.accepted} 本", net_gain_bp=r.gated_net_bp,
            cost_saved_bp=r.gated_saving_bp, gross_holding_gain_bp=r.gated_net_bp-r.gated_saving_bp)
        if r.windows > 1:
            row.update(tail_mass=.05*r.windows, daily_es95_bp=r.daily_es_bp,
                       alt_es95_bp=r.daily_es_bp+r.gated_es_diff_bp, es_change_bp=r.gated_es_diff_bp)
        else:
            row.update(daily_realized_loss_bp=r.daily_es_bp, alt_realized_loss_bp=r.daily_es_bp+r.gated_es_diff_bp)
        rows.append(row)
    file = "delta_bands/china_stress_hinge_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        row = dict(market="深市股票与模型个股期权", family=f"五段压力与历史绝对损失门槛/{r.period}",
            names=50, adv_band="high", cap_band="large", method="fees_es_stress_hinge", size_rule="fixed_total",
            windows=r.windows, allowance_bp=0, policy="保留逐股每日对冲", source=file,
            assessment=f"研发回放，采用早期 40 本的统一门槛，{r.accepted} 本放行", net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.cost_saved_bp, gross_holding_gain_bp=r.holding_gain_bp)
        if r.windows > 1:
            row.update(tail_mass=.05*r.windows, daily_es95_bp=r.daily_es_bp, alt_es95_bp=r.candidate_es_bp, es_change_bp=r.es_change_bp)
        else:
            row.update(daily_realized_loss_bp=r.daily_es_bp, alt_realized_loss_bp=r.candidate_es_bp)
        rows.append(row)
    file = "delta_bands/china_early_band_previous_close_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        rows.append(dict(market="深市股票与模型个股期权",family=f"早年深圳前收盘时钟/佣金{r.commission_bp}bp",
            method="band02",names=50,adv_band="high",cap_band="large",size_rule="fixed_total",windows=r.scored,
            eligible_calendar_windows=r.registered,allowance_bp=0,policy="保留逐股每日对冲",source=file,
            assessment="单独前收盘时钟，三本最差一次决定样本ES",net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.candidate_es_bp,es_change_bp=r.es_change_bp))
    file = "delta_bands/china_early_band_bounds_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        rows.append(dict(market="深市股票与模型个股期权",family=f"早年深圳14:30时钟缺失界/佣金{r.commission_bp}bp",
            method="band02",names=50,adv_band="high",cap_band="large",size_rule="fixed_total",windows=r.registered,
            eligible_calendar_windows=r.registered,fully_valued_windows=0,allowance_bp=0,policy="保留逐股每日对冲",
            source=file,valuation="clock_identification_bounds",assessment="部分识别；均值和ES差均含零；区间未含抽样误差",
            net_lo=r.net_gain_lo,net_hi=r.net_gain_hi,es_lo=r.es_change_lo,es_hi=r.es_change_hi))
    file = "delta_bands/china_early_paired_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        rows.append(dict(market="深市股票与模型个股期权", family=f"早年深圳同一未知报价配对界/佣金{r.commission_bp}bp",
            method="band02", names=50, adv_band="high", cap_band="large", size_rule="fixed_total",
            windows=r.books, eligible_calendar_windows=r.books, fully_valued_windows=0,
            allowance_bp=0, policy="保留逐股每日对冲", source=file, valuation="clock_identification_bounds",
            assessment="相同一分钱价格路径；净差界可达，ES列为外界，两种符号均有可行样例",
            net_lo=r.net_gain_lo, net_hi=r.net_gain_hi, es_lo=r.es_change_lo, es_hi=r.es_change_hi))
    file = "delta_bands/china_stress_assignment_summary.csv"
    bounds_file = "delta_bands/china_stress_assignment_bounds.csv"
    bounds = pd.read_csv(HERE/bounds_file).groupby(keys[:3]).agg(
        lo=("net_joint_lo","min"), hi=("es_joint_hi","max"), blocks=("block","nunique"))
    assert bounds.blocks.eq(2).all()
    for r in pd.read_csv(HERE/file).itertuples():
        row = result(r, f"逐股重选五段压力/{r.period}", file, r.names, r.adv_band, r.cap_band)
        row.update(assessment="同一批模拟账研发，逐股五段压力、原费用目标及整账放行对照",
                   spread_saved_bp=r.spread_saved_bp, impact_saved_bp=r.impact_saved_bp,
                   commission_saved_bp=r.commission_saved_bp, funding_saved_bp=r.funding_saved_bp,
                   stamp_tax_saved_bp=r.stamp_tax_saved_bp)
        if r.windows == 1:
            row.update(tail_mass=np.nan, daily_realized_loss_bp=r.daily_realized_loss_bp,
                       alt_realized_loss_bp=r.alt_realized_loss_bp)
        if r.method == "stress_subset" and r.period == "pooled":
            bound = bounds.loc[(r.names,r.adv_band,r.cap_band)]
            row.update(net_joint_lo=bound.lo, es_joint_hi=bound.hi, joint_reference=bounds_file)
        rows.append(row)
    original = pd.read_csv(HERE/file).query("period.str.startswith('2026_')", engine="python").set_index(
        ["method","period"], verify_integrity=True)
    file = "delta_bands/china_index_iv_summary.csv"
    for r in pd.read_csv(HERE/file).itertuples():
        period = "2026_nov" if r.period=="november" else "2026_feb_jul"
        old = original.loc[(r.method,period)]
        assert r.covered == r.windows
        assert np.isclose(r.mean_net_gain_bp,old.net_gain_bp)
        row = dict(market="深市股票与模型个股期权", family=f"中金所指数隐波期末重估/{r.quote}/{r.period}",
                   method=r.method, names=50, adv_band="high", cap_band="large", size_rule="fixed_total",
                   windows=r.windows, allowance_bp=0, policy="保留逐股每日对冲", source=file,
                   assessment="相同股票路径；指数隐波共同传导情景；个股期权为模型估值",
                   valuation="index_iv_proxy", net_gain_bp=r.mean_net_gain_bp,
                   cost_saved_bp=old.cost_saved_bp, gross_holding_gain_bp=old.holding_gain_bp)
        if r.windows > 1:
            row.update(tail_mass=.05*r.windows, daily_es95_bp=r.new_daily_es_bp,
                       alt_es95_bp=r.new_alt_es_bp, es_change_bp=r.new_es_change_bp)
        else:
            row.update(daily_realized_loss_bp=r.new_daily_realized_loss_bp,
                       alt_realized_loss_bp=r.new_alt_realized_loss_bp)
        rows.append(row)
    return rows


def option_valuation_rows():
    """Separate full-account mark uncertainty from the paired P&L and the fee comparison."""
    rows=[]
    original=pd.read_csv(HERE/"delta_bands/us_band_confirm_summary.csv").query("scope=='verified'").set_index("period")
    folder=HERE/"delta_bands"
    common=dict(market="美国股票与上市期权",names=50,adv_band="high",cap_band="large",method="band02",
                size_rule="oi_10pct",allowance_bp=0)
    conventions=pd.read_csv(folder/"us_iv_quote_conventions.csv")
    limits=pd.read_csv(folder/"us_iv_quote_convention_bounds.csv")
    baseline=original.loc["all"]
    for name,g in conventions.groupby("method"):
        bounds=limits[limits.method.eq(name)]
        base,alt=top_mean(g[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
        ok=bounds.joint_pass.all()
        rows.append(common|dict(family=f"美股确认组统一期权报价/{name}",windows=len(g),tail_mass=.05*len(g),
            source="delta_bands/us_iv_quote_conventions.csv",valuation=name,policy="研究费率下的条件候选" if ok else "保留逐股每日对冲",
            assessment="五种既定估值联合核查，三窗及六窗同步分块",net_gain_bp=g.net_gain_bp.mean(),
            cost_saved_bp=baseline.cost_saved_bp,gross_holding_gain_bp=baseline.holding_gain_bp,
            daily_es95_bp=base,alt_es95_bp=alt,es_change_bp=alt-base,net_joint_lo=bounds.net_joint_lo.min(),
            es_joint_hi=bounds.es_joint_hi.max(),joint_reference="delta_bands/us_iv_quote_convention_bounds.csv"))
    for r in pd.read_csv(folder/"us_iv_quote_summary.csv").itertuples():
        baseline=original.loc["all" if r.period=="pooled" else "without_2013"]
        rows.append(common|dict(family=f"美股每合约同日同价的报价界/{r.period}/{r.ends}",
            windows=r.books,tail_mass=.05*r.books,source="delta_bands/us_iv_quote_summary.csv",
            valuation="contract_date_quote_range",policy="估值口径待确定，保留每日基准",
            assessment="区间两端有相同合约日期一致的报价证据；样本估值识别界",net_gain_bp=r.mean_net_gain_bp,
            cost_saved_bp=baseline.cost_saved_bp,gross_holding_gain_bp=baseline.holding_gain_bp,
            es_lo=r.min_outer_bp,es_hi=r.max_outer_bp))
    old=pd.read_csv(folder/"china_stress_assignment_summary.csv").query("period in ('2026_feb_jul','2026_nov')").set_index(
        ["period","method"],verify_integrity=True)
    for r in pd.read_csv(folder/"china_etf_iv_summary.csv").itertuples():
        prior=old.loc[("2026_nov" if r.period=="november" else "2026_feb_jul",r.method)]
        item=dict(market="深市股票与模型个股期权",family=f"创业板ETF上市期权期末重估/{r.mode}/{r.period}",
            names=50,adv_band="high",cap_band="large",method=r.method,size_rule="fixed_total",allowance_bp=0,
            windows=r.windows,fully_valued_windows=r.covered,coverage_fraction=r.covered/r.windows,
            cost_saved_bp=prior.cost_saved_bp,gross_holding_gain_bp=prior.holding_gain_bp,net_gain_bp=r.mean_net_gain_bp,
            valuation="etf_iv_proxy",policy="保留逐股每日对冲",source="delta_bands/china_etf_iv_summary.csv",
            assessment="期权期限须覆盖30日；短端平放为单列假设；成份股期权为模型合约")
        if r.windows==1:
            item.update(daily_realized_loss_bp=r.etf_daily_loss_bp,alt_realized_loss_bp=r.etf_alt_loss_bp)
        else:
            item.update(tail_mass=r.windows*.05,es_lo=r.whole_es_difference_lower,es_hi=r.whole_es_difference_upper,
                        daily_es95_bp=r.etf_daily_es_bp,alt_es95_bp=r.etf_alt_es_bp,es_change_bp=r.etf_es_change_bp)
        rows.append(item)
    file="delta_bands/us_quote_gate_summary.csv"
    bounds_file="delta_bands/us_quote_gate_bounds.csv"
    limits=pd.read_csv(HERE/bounds_file).groupby(["method","quote"]).agg(
        lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    certificates=pd.read_csv(folder/"us_quote_gate_certificates.csv").set_index(["period","method"])
    for r in pd.read_csv(HERE/file).query("method in ('robust_fit','mid_fit')").itertuples():
        cert=certificates.loc[(r.period,r.method)]
        row=common|dict(method=r.method,family=f"期初报价与gamma集中度分配/{r.period}",valuation="mid",
            windows=r.books,tail_mass=.05*r.books,source=file,policy="保留每日或原有条件候选",
            assessment="2013年开发、按原特征切点迁移；中价及区间可达界分列",
            net_gain_bp=r.gain_bp,cost_saved_bp=r.saving_bp,gross_holding_gain_bp=r.holding_bp,
            daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.alt_es_bp,es_change_bp=r.mid_es_change_bp,
            es_lo=cert.min_outer_bp,es_hi=cert.max_outer_bp,band_books=r.band_books)
        if r.period=="holdout":
            bound=limits.loc[(r.method,"mid")]
            row.update(net_joint_lo=bound.lo,es_joint_hi=bound.hi,joint_reference=bounds_file)
        rows.append(row)
    return rows


def renewal_rows():
    rows = []
    folder = HERE / "delta_bands"
    selections = pd.read_csv(folder / "us_renewal_selection.csv").query("chosen")
    bounds = pd.read_csv(folder / "us_renewal_bounds.csv").query("reference == 'daily'").groupby(
        ["period", "names", "quote"]).agg(lo=("net_joint_lo", "min"), hi=("es_joint_hi", "max"))
    file = "delta_bands/us_renewal_summary.csv"
    us = pd.read_csv(HERE / file)
    grouped = pd.read_csv(folder / "us_renewal_groups_summary.csv").query("method=='renew_four'")
    def us_row(r, family, sizing, quote, allowance, source, **extra):
        return dict(market="美国上市单股期权", family=family, names=r.names, size_rule=sizing,
            method=r.method, windows=r.windows, allowance_bp=allowance, tail_mass=.05*r.windows,
            coverage_fraction=r.windows/r.planned, policy="研发候选；保留每日基准", assessment="连续触发模型；按真实逐日时钟验证",
            net_gain_bp=r.net_gain_bp, cost_saved_bp=r.saved_bp, gross_holding_gain_bp=r.holding_bp,
            daily_es95_bp=getattr(r,f"daily_es_{quote}_bp"), alt_es95_bp=getattr(r,f"alt_es_{quote}_bp"),
            es_change_bp=getattr(r,f"es_{quote}_bp"), tracking_rms_bp=r.tracking_rms_bp,
            peak_debt_pct=r.peak_debt_pct, tickets_saved=r.tickets_saved, valuation=quote, source=source, **extra)
    for pick in selections.itertuples():
        for r in us[us.method.eq(pick.method)].itertuples():
            for quote in ("mid","ask"):
                key = (str(r.period),r.names,quote)
                row = us_row(r,f"逐股成本带/{r.period}/{quote}","oi_10pct",quote,pick.allowance,file,
                    adv_band="high",cap_band="large")
                if pick.allowance == 0 and key in bounds.index:
                    b = bounds.loc[key]
                    row.update(net_joint_lo=b.lo, es_joint_hi=b.hi, joint_reference="delta_bands/us_renewal_bounds.csv")
                rows.append(row)
    for r in grouped.itertuples():
        rows.append(us_row(r,f"逐股成本带特征/{r.period}/{r.sorting}/{r.half}",r.size_rule,
            "mid",0,"delta_bands/us_renewal_groups_summary.csv",industry_book=r.half if r.sorting=="industry" else None))
    file = "delta_bands/china_renewal_summary.csv"
    cn = pd.read_csv(HERE/file).query("method=='renewal' and reference=='daily'")
    cb = pd.read_csv(folder/"china_renewal_bounds.csv").query("method=='renewal' and reference=='daily'").groupby(
        ["scope","names","adv_band","cap_band"]).agg(lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    for r in cn.itertuples():
        row=dict(market="深市股票与模型个股期权",family=f"逐股成本带/{r.scope}",names=r.names, size_rule="fixed_total",
            adv_band=r.adv_band,cap_band=r.cap_band, method=r.method,windows=r.windows,allowance_bp=0,
            policy="保留每日基准",assessment="按盘中信号和收盘执行限制回放；期权负债为模型估值",
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
            tickets_saved=r.fills_saved,peak_debt_pct=r.peak_debt_pct,source=file)
        if r.windows==1:
            row.update(daily_realized_loss_bp=r.worst_reference_loss_bp,alt_realized_loss_bp=r.worst_candidate_loss_bp)
        else:
            row.update(tail_mass=r.tail_mass,daily_es95_bp=r.reference_es_bp,alt_es95_bp=r.candidate_es_bp,es_change_bp=r.es_change_bp)
        key=(str(r.scope),r.names,r.adv_band,r.cap_band)
        if key in cb.index:
            b=cb.loc[key]
            row.update(net_joint_lo=b.lo,es_joint_hi=b.hi,joint_reference="delta_bands/china_renewal_bounds.csv")
        rows.append(row)
    return rows


def daily_clock_rows():
    folder=HERE/"delta_bands"
    file="delta_bands/us_discrete_summary.csv"
    summary=pd.read_csv(HERE/file)
    fitted=pd.read_csv(folder/"us_discrete_selection.csv").query("chosen")
    bounds=pd.read_csv(folder/"us_discrete_bounds.csv").query("reference=='daily'").groupby(
        ["period","names","quote"]).agg(lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    rows=[]
    features=dict(market="美国上市单股期权",size_rule="oi_10pct",adv_band="high",cap_band="large")
    for sel in fitted.itertuples():
        for r in summary.query("period in ('early_holdout','later')")[lambda x:x.method.eq(sel.method)].itertuples():
            for quote in ("mid","ask"):
                row=features|dict(family=f"每日时钟带宽优化/{r.period}/{quote}",names=r.names,method=r.method,
                    windows=r.windows,allowance_bp=sel.allowance,coverage_fraction=r.windows/r.planned,
                    tail_mass=.05*r.windows,valuation=quote,source=file,net_gain_bp=r.net_gain_bp,
                    cost_saved_bp=r.saved_bp,gross_holding_gain_bp=r.holding_bp,
                    daily_es95_bp=getattr(r,f"daily_es_{quote}_bp"),alt_es95_bp=getattr(r,f"alt_es_{quote}_bp"),
                    es_change_bp=getattr(r,f"es_{quote}_bp"),tickets_saved=r.tickets_saved,
                    policy="按原费率及有估值样本条件评估；真实持仓待核",
                    assessment="2013年按两种估值及明示预算选择；后期不重选")
                if sel.allowance==0:
                    b=bounds.loc[(r.period,r.names,quote)]
                    row.update(net_joint_lo=b.lo,es_joint_hi=b.hi,joint_reference="delta_bands/us_discrete_bounds.csv")
                rows.append(row)
    file="delta_bands/us_discrete_2018_windows.csv"
    for r in pd.read_csv(HERE/file).query("zero_selected or one_selected or method=='renew_four'").itertuples():
        rows.append(features|dict(family=f"2018季度首窗真实15:45/{r.start}",names=r.names,method=r.method,
            windows=1,allowance_bp=(1 if r.one_selected else 0),valuation="mid",source=file,
            daily_realized_loss_bp=-r.daily_pnl_bp,alt_realized_loss_bp=-r.alt_pnl_bp,
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.gross_holding_gain_bp,
            tickets_saved=r.daily_tickets-r.tickets,policy="仅逐路径比较",
            assessment="50与100股共享日期；四窗中三窗通过60秒双边盘口覆盖"))
    file="delta_bands/us_renewal_2018_july_windows.csv"
    for r in pd.read_csv(HERE/file).query("method!='daily'").itertuples():
        rows.append(features|dict(family=f"2018年7月报价超时处置/{r.variant}",names=r.names,method=r.method,
            windows=1,allowance_bp=0,valuation="mid",source=file,daily_realized_loss_bp=-r.daily_pnl_bp,
            alt_realized_loss_bp=-r.alt_pnl_bp,net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=r.gross_holding_gain_bp,tickets_saved=r.daily_tickets-r.tickets,
            policy="补充单窗；保留原60秒主检验缺口",assessment="单股一个报单时点；比较禁单或90秒内的真实已知盘口"))
    file="delta_bands/us_renewal_late_fee_summary.csv"
    bounds_file="delta_bands/us_renewal_late_fee_bounds.csv"
    limits=pd.read_csv(HERE/bounds_file).groupby(["names","floor","quote"]).agg(lo=("net_joint_lo","min"),hi=("es_joint_hi","max"))
    for r in pd.read_csv(HERE/file).itertuples():
        b=limits.loc[(r.names,r.floor,r.quote)]
        rows.append(features|dict(family=f"后四年固定带最低佣金/{r.floor:.2f}/{r.quote}",names=r.names,
            method="band02",windows=r.windows,allowance_bp=0,valuation=r.quote,source=file,
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_bp,
            daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.alt_es_bp,es_change_bp=r.es_diff_bp,
            tickets_saved=r.tickets_saved,net_joint_lo=b.lo,es_joint_hi=b.hi,joint_reference=bounds_file,
            policy="视实际账户费率评估",assessment="订单不依赖费率；现金及融资按新费率逐日重算"))
    return rows


def horizon_rows():
    rows = []
    for market in ("us", "shenzhen"):
        keys = ["period", "names", "allowance_bp"] + ([] if market == "us" else ["adv_band", "cap_band"])
        for prefix, title in (("horizon_band", "逐账预测ES"), ("horizon_hinge", "共同绝对损失门槛")):
            source = f"delta_bands/{prefix}_{market}_summary.csv"
            limits = f"delta_bands/{prefix}_{market}_bounds.csv"
            data = pd.read_csv(HERE/source).query("reference == 'daily'")
            bounds = pd.read_csv(HERE/limits).query("reference == 'daily'")
            bound = bounds.groupby(keys, as_index=False).agg(net_joint_lo=("net_joint_lo","min"),
                es_joint_hi=("es_joint_hi","max"), blocks=("block","nunique"), calendar=("calendar","first"))
            data = data.merge(bound, on=keys, validate="one_to_one")
            assert data.blocks.eq(2).all()
            for r in data.itertuples():
                rows.append(dict(market="美国股票与上市期权" if market=="us" else "深市股票与模型个股期权",
                    family=f"期初选择十日对冲/{title}/{r.period}",method=prefix,names=r.names,
                    adv_band=getattr(r,"adv_band","high"),cap_band=getattr(r,"cap_band","large"),
                    size_rule="oi_10pct" if market=="us" else "fixed_total", windows=r.windows,
                    eligible_calendar_windows=r.calendar,coverage_fraction=r.windows/r.calendar,tail_mass=.05*r.windows,
                    allowance_bp=r.allowance_bp,policy="保留逐股每日对冲",
                    assessment="已见市场按时间研究，门槛及情景需要独立验证",source=source,
                    net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
                    daily_es95_bp=r.daily_es_bp,alt_es95_bp=r.selected_es_bp,es_change_bp=r.es_change_bp,
                    net_joint_lo=r.net_joint_lo,es_joint_hi=r.es_joint_hi,joint_reference=limits))
    return rows


def reset_rows():
    rows = []

    def attach(row, result, index, source, keys, choose):
        selected = index.loc[[tuple(getattr(result, key) for key in keys)]]
        assert set(selected.block) == {3, 6}
        row.update(
            net_joint_lo=selected.net_joint_lo.min(),
            es_joint_hi=selected.es_joint_hi.max(),
            joint_reference=source,
        )
        if choose and selected.joint_pass.all():
            row["policy"] = "后期历史检验达到双界，待跨时期复核"
        rows.append(row)

    for cohort in ("2019", "2021", "2022", "2023", "complement", "annual2023", "2025"):
        summary = f"delta_bands/us_reset_{cohort}_summary.csv"
        source = f"delta_bands/us_reset_{cohort}_bounds.csv"
        keys = ["scope", "names", "portfolio", "size_rule", "funds"]
        bounds = pd.read_csv(HERE / source).query("reference=='daily'").set_index(keys)
        extra_src = f"delta_bands/reset_controls_{cohort}_bounds.csv"
        controls = (
            pd.read_csv(HERE / extra_src).set_index(keys + ["method"])
            if cohort in ("2023", "complement", "annual2023")
            else None
        )
        for r in pd.read_csv(HERE / summary).query("reference=='daily'").itertuples():
            industry = r.portfolio in ("matched", "concentrated")
            row = dict(
                market="美国股票与上市期权",
                family=f"越过0.02带的整股调仓量/{cohort}/{r.portfolio}/{r.funds}/{r.scope}",
                names=r.names,
                size_rule=r.size_rule,
                adv_band="matched" if industry else "high",
                cap_band="matched" if industry else "large",
                industry_book=r.portfolio if industry else None,
                method=r.method,
                windows=r.windows,
                eligible_calendar_windows=r.planned,
                coverage_fraction=r.windows / r.planned,
                allowance_bp=r.allowance_bp,
                tail_mass=r.tail_mass,
                policy="保留逐股每日对冲",
                assessment="事先登记补集"
                if cohort == "complement"
                else "回顾性对照或合并描述",
                net_gain_bp=r.mean_net_bp,
                cost_saved_bp=r.cost_saved_bp,
                gross_holding_gain_bp=r.holding_gain_bp,
                daily_es95_bp=r.reference_es_bp,
                alt_es95_bp=r.absolute_es_bp,
                es_change_bp=r.es_diff_bp,
                daily_tickets=r.reference_tickets,
                alt_tickets=r.tickets,
                etf_tickets=r.etf_fills / r.windows,
                commission_saved_bp=r.commission_saved_bp,
                spread_saved_bp=r.equity_spread_saved_bp,
                extra_slippage_saved_bp=r.slippage_saved_bp,
                impact_saved_bp=r.impact_saved_bp,
                funding_saved_bp=r.funding_saved_bp,
                alt_peak_debt_pct=r.peak_debt_pct,
                tracking_rms_bp=r.tracking_rms_bp,
                source=summary,
            )
            if r.method == "reset":
                attach(row, r, bounds, source, keys, cohort == "complement")
            elif controls is not None and r.method in ("band02", "half02", "edge02"):
                attach(
                    row,
                    r,
                    controls,
                    extra_src,
                    keys + ["method"],
                    cohort == "complement",
                )
            else:
                rows.append(row)
    pooled_source = "delta_bands/us_reset_pooled_summary.csv"
    bounds_source = "delta_bands/us_reset_pooled_bounds.csv"
    pooled_bounds = pd.read_csv(HERE / bounds_source).set_index(["names", "method"])
    for r in pd.read_csv(HERE / pooled_source).query("exclude_year==0").itertuples():
        row = dict(
            market="美国股票与上市期权",
            family="相同高成交额名册／四年分层汇总",
            names=r.names,
            size_rule="oi_10pct",
            adv_band="high",
            cap_band="large",
            method=r.method,
            windows=r.windows,
            eligible_calendar_windows=r.scheduled,
            coverage_fraction=r.windows / r.scheduled,
            allowance_bp=0,
            tail_mass=r.tail_mass,
            policy="保留逐股每日对冲",
            assessment="已见年份合并描述",
            net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es_bp,
            alt_es95_bp=r.alt_es_bp,
            es_change_bp=r.es_change_bp,
            daily_tickets=r.daily_fills,
            alt_tickets=r.alt_fills,
            commission_saved_bp=r.commission_saved_bp,
            spread_saved_bp=r.equity_spread_saved_bp,
            extra_slippage_saved_bp=r.slippage_saved_bp,
            impact_saved_bp=r.impact_saved_bp,
            funding_saved_bp=r.funding_saved_bp,
            source=pooled_source,
        )
        attach(row, r, pooled_bounds, bounds_source, ["names", "method"], False)
        if row["net_joint_lo"] > 0 and row["es_joint_hi"] <= 0:
            row.update(policy="保留每日，优先独立复验", assessment="四年分层双界通过，补集风险待证")
    for prefix, family, primary, assessment in (
        ("china_reset", "深市越过0.02带的整手调仓量", "reset", "历史分钟行情回放"),
        (
            "china_repair_value",
            "深市按残余库存市值与成本核算",
            "repair_reserve",
            "同源回顾性机制检验",
        ),
    ):
        summary = prefix + "_summary.csv"
        source = prefix + "_bounds.csv"
        keys = ["period", "names", "adv_band", "cap_band"]
        bounds = pd.read_csv(HERE / source).query("reference=='daily'").set_index(keys)
        controls_src = "delta_bands/reset_controls_shenzhen_bounds.csv"
        controls = pd.read_csv(HERE / controls_src).set_index(keys[1:] + ["method"])
        for r in pd.read_csv(HERE / summary).query("reference=='daily'").itertuples():
            row = dict(
                market="中国股票与模型期权",
                family=f"{family}/{r.period}",
                names=r.names,
                size_rule="fixed_total",
                adv_band=r.adv_band,
                cap_band=r.cap_band,
                method=r.method,
                windows=r.windows,
                eligible_calendar_windows=r.scheduled,
                coverage_fraction=r.windows / r.scheduled,
                allowance_bp=r.allowance_bp,
                tail_mass=r.tail_mass,
                policy="保留逐股每日对冲",
                assessment=assessment,
                net_gain_bp=r.net_gain_bp,
                cost_saved_bp=r.cost_saved_bp,
                gross_holding_gain_bp=r.holding_gain_bp,
                daily_es95_bp=r.reference_es95_bp,
                alt_es95_bp=r.alt_es95_bp,
                es_change_bp=r.es_change_bp,
                daily_tickets=r.reference_fills,
                alt_tickets=r.alt_fills,
                etf_tickets=r.etf_fills / r.windows,
                alt_peak_debt_pct=r.peak_debt_pct,
                tracking_rms_bp=r.tracking_rms_bp,
                source=summary,
                **{c: getattr(r, c) for c in COST + ["stamp_tax_saved_bp"]},
            )
            if r.method == primary:
                attach(row, r, bounds, source, keys, False)
            elif r.period == "pooled" and r.method in ("band02", "half02", "edge02"):
                attach(row, r, controls, controls_src, keys[1:] + ["method"], False)
            else:
                rows.append(row)
    return rows


def china_two_session_rows():
    source="china_two_session_2025_windows.csv"
    w=pd.read_csv(HERE/source)
    rows=[]
    for rule,g in w.groupby("method"):
        rows.append(paired_row(g,0.)|dict(market="中国股票与模型期权",size_rule="fixed_total",source=source,
            family="2025深市两日补单、14:30最近成交",adv_band="low",cap_band="small",names=100,method=rule,
            eligible_calendar_windows=24,coverage_fraction=len(g)/24,tail_mass=.05*len(g),
            stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),infeasible_decision_share=g.infeasible.sum()/g.decision_count.sum(),
            cost_scope="1.5亿元固定名义，整手最低佣金、价差、冲击、卖出印花税及实际日历融资"))
    return rows


def china_split_rows():
    file="china_split_universe_summary.csv"
    table=pd.read_csv(HERE/file).query("sample not in ['prior140']")
    rows=[]
    for r in table.itertuples():
        formed={-1:171,0:86,10:85}[r.phase]
        rows.append(dict(market="中国股票与模型期权",size_rule="fixed_total",source=file,names=100,
            family=f"深市送转条款、前收盘、{r.sample}、相位{r.phase}",adv_band="low",cap_band="small",
            method="paired_orders",allowance_bp=0,policy="保留逐股每日对冲",
            assessment="模型条款敏感性，尾部区间允许恶化",windows=r.windows,
            eligible_calendar_windows=formed,coverage_fraction=r.windows/formed,tail_mass=r.tail_mass,
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es95_bp,alt_es95_bp=r.paired_es95_bp,es_change_bp=r.es_change_bp,
            net_lo=r.gain_lo,net_hi=r.gain_hi,es_lo=r.es_lo,es_hi=r.es_hi,daily_tickets=r.daily_tickets,
            alt_tickets=r.paired_tickets,worst_alt_loss_bp=r.paired_worst_bp,
            cost_scope="模型合约送转保持经济权益，整手、最低佣金、半价差、冲击、税和融资"))
    file="china_split_preclose_summary.csv"
    for r in pd.read_csv(HERE/file).query("sample!='original18'").itertuples():
        eligible = 24 if r.phase == -1 else 12
        rows.append(dict(market="中国股票与模型期权",size_rule="fixed_total",source=file,names=100,
            family=f"深市送转条款、2025年14:30、{r.sample}、相位{r.phase}",adv_band="low",cap_band="small",
            method="paired_orders",allowance_bp=0,policy="保留逐股每日对冲",
            assessment="按当地整手和公司行动回放，按同钟每日基准验收",windows=r.windows,
            eligible_calendar_windows=eligible,coverage_fraction=r.windows/eligible,tail_mass=r.windows*.05,
            net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
            daily_es95_bp=r.daily_es95_bp,alt_es95_bp=r.paired_es95_bp,es_change_bp=r.es_change_bp,
            net_lo=r.gain_lo,net_hi=r.gain_hi,es_lo=r.es_lo,es_hi=r.es_hi,daily_tickets=r.daily_tickets,
            alt_tickets=r.paired_tickets,cost_scope="模型合约送转保持经济权益，整手、最低佣金、半价差、冲击、税和融资"))
    return rows


def china_style_clock_rows():
    results=[]
    years=(2024,2025)
    sources=[f"china_intraday_styles_{year}_windows.csv.gz" for year in years]
    if not all((HERE/f).exists() for f in sources+["style_calendar_bounds.csv"]):
        return results
    frames=[pd.read_csv(HERE/f) for f in sources]
    limits=pd.read_csv(HERE/"style_calendar_bounds.csv").query("block==6").set_index(
        ["names","adv_band","cap_band","method"])
    for label,files,w in [("2024",sources[0],frames[0]),("2025",sources[1],frames[1]),
                          ("2024–2025",",".join(sources),pd.concat(frames))]:
        summary_file=(f"china_intraday_styles_{label}_summary.csv" if label!="2024–2025"
                      else "china_intraday_styles_pooled_summary.csv")
        summary=pd.read_csv(HERE/summary_file).set_index(["names","adv_band","cap_band","method"])
        for key,g in w.groupby(["names","adv_band","cap_band","method"]):
            n,adv,cap,method=key
            s=summary.loc[key]
            result=paired_row(g,0.)|dict(market="中国股票与模型期权",size_rule="fixed_total",source=files,
                family=f"深市全名册分组、14:30最近成交、{label}",adv_band=adv,cap_band=cap,names=n,
                method=method,eligible_calendar_windows=s.formed,coverage_fraction=len(g)/s.formed,
                tail_mass=s.tail_mass,stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
                infeasible_decision_share=g.infeasible.sum()/g.decision_count.sum(),
                cost_scope="整手、最低佣金、模拟半价差与非线性冲击、卖出印花税、实际日历负现金融资")
            if label=="2024–2025":
                z=limits.loc[key]
                result.update(net_joint_lo=z.net_joint_lo,es_joint_hi=z.es_joint_hi,
                              joint_reference="style_calendar_bounds.csv; 6-window blocks, 32 comparisons")
            results.append(result)
    file="china_full_stress_summary.csv"
    expanded=pd.read_csv(HERE/"china_full_stress_bounds.csv").query(
        "block==6 and method=='whole_guard_etf'").set_index("names")
    for r in pd.read_csv(HERE/file).query("method=='whole_guard_etf'").itertuples():
        eligible=48 if r.period=="pooled" else 24
        data=dict(market="中国股票与模型期权",size_rule="fixed_total",source=file,names=r.names,
            family=f"深市盘中全账共同压力、{r.period}",adv_band="high",cap_band="large",method=r.method,
            allowance_bp=0,policy="保留逐股每日对冲",assessment="全账压力条件的同型组合迁移，研究候选",
            windows=r.windows,eligible_calendar_windows=eligible,coverage_fraction=r.windows/eligible,
            tail_mass=.05*r.windows,net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=r.gross_holding_gain_bp,daily_es95_bp=r.daily_es95_bp,alt_es95_bp=r.alt_es95_bp,
            es_change_bp=r.es_change_bp,daily_tickets=r.daily_tickets,alt_tickets=r.alt_tickets,
            infeasible_decision_share=r.infeasible/r.decisions,cost_scope="整手、最低佣金、价差、冲击、卖出印花税和融资")
        if eligible==48:
            data.update(net_joint_lo=expanded.loc[r.names,"net_joint_lo"],es_joint_hi=expanded.loc[r.names,"es_joint_hi"],
                        joint_reference="china_full_stress_bounds.csv; 6-window blocks, 34 comparisons")
        results.append(data)
    return results


def locked_china_rows():
    source="china_locked_eras_summary.csv"
    limits=pd.read_csv(HERE/"china_locked_eras_bounds.csv").query("block==6").set_index(
        ["names","adv_band","cap_band","method"])
    rows=[]
    fixed=dict(market="中国股票与模型期权",size_rule="fixed_total",allowance_bp=0,policy="保留逐股每日对冲",
               cost_scope="当地整手、最低佣金、半价差、非线性冲击、卖出印花税与负现金融资")
    for r in pd.read_csv(HERE/source).itertuples():
        data=fixed|dict(source=source,family=f"盘中八类锁定选择、历史迁移、{r.period}、相位{r.phase}",
            names=r.names,adv_band=r.adv_band,cap_band=r.cap_band,method=r.method,windows=r.windows,
            eligible_calendar_windows=r.scheduled,coverage_fraction=r.windows/r.scheduled,tail_mass=r.tail_mass,
            assessment="回溯迁移，日期未用于该盘中选型",net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=r.holding_gain_bp,daily_es95_bp=r.daily_es95_bp,alt_es95_bp=r.alt_es95_bp,
            es_change_bp=r.es_change_bp,daily_tickets=r.daily_tickets,alt_tickets=r.alt_tickets,
            stamp_tax_saved_bp=r.stamp_tax_saved_bp,commission_saved_bp=r.commission_saved_bp,
            spread_saved_bp=r.spread_saved_bp,impact_saved_bp=r.impact_saved_bp,funding_saved_bp=r.funding_saved_bp)
        if r.period=="pooled" and r.phase=="pooled":
            bound=limits.loc[(r.names,r.adv_band,r.cap_band,r.method)]
            data.update(net_joint_lo=bound.net_joint_lo,es_joint_hi=bound.es_joint_hi,
                        joint_reference="china_locked_eras_bounds.csv; 6-window blocks, 8 locked policies")
        rows.append(data)
    for source,bounds,family in [
        ("china_locked_recovered_summary.csv","china_locked_recovered_bounds.csv","盘中锁定选择、补回27个固定日期"),
        ("china_alternate_summary.csv","china_alternate_bounds.csv","盘中锁定选择、全组合第二股票分钟档")]:
        augmented=pd.read_csv(HERE/bounds).query(
            "block==6 and allocation=='floor_floor' and names==50 and adv_band=='high' and cap_band=='large'").iloc[0]
        historical=pd.read_csv(HERE/source).query("allocation=='floor_floor'")
        if "source" in historical:
            historical=historical[historical.source.eq("second_all")]
        for r in historical.itertuples():
            data=fixed|dict(source=source,family=f"{family}、{r.period}",names=50,
                adv_band="high",cap_band="large",method="local_guard_etf",windows=r.windows,
                eligible_calendar_windows=r.scheduled,coverage_fraction=r.windows/r.scheduled,tail_mass=.05*r.windows,
                assessment="按首轮表现核查全日历与报价源；2020年有偿配股仍缺条款",
                net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,gross_holding_gain_bp=r.holding_gain_bp,
                daily_es95_bp=r.daily_es95_bp,alt_es95_bp=r.alt_es95_bp,es_change_bp=r.es_change_bp,
                daily_tickets=r.daily_tickets,alt_tickets=r.alt_tickets,stamp_tax_saved_bp=r.stamp_tax_saved_bp,
                commission_saved_bp=r.commission_saved_bp,spread_saved_bp=r.spread_saved_bp,
                impact_saved_bp=r.impact_saved_bp,funding_saved_bp=r.funding_saved_bp)
            if r.period=="pooled":
                data.update(net_joint_lo=augmented.net_joint_lo,es_joint_hi=augmented.es_joint_hi,
                            joint_reference=f"{bounds}, 6-window blocks, 8 locked policies")
            rows.append(data)
    source="china_forward_replay_2026.csv"
    for r in pd.read_csv(HERE/source).query("status=='complete'").itertuples():
        rows.append(fixed|dict(source=source,family="2026年1月5日锁定组合、14:30、单窗",names=r.names,
            adv_band=r.adv_band,cap_band=r.cap_band,method=r.method,windows=1,eligible_calendar_windows=1,
            assessment="单窗前向回放，只报告已实现的两账损失",net_gain_bp=r.net_gain_bp,cost_saved_bp=r.cost_saved_bp,
            gross_holding_gain_bp=-r.D_bp,daily_realized_loss_bp=r.daily_loss_bp,alt_realized_loss_bp=r.alt_loss_bp,
            daily_tickets=r.daily_fills,alt_tickets=r.alt_fills,stamp_tax_saved_bp=r.stamp_tax_saved_bp,
            commission_saved_bp=r.commission_saved_bp,spread_saved_bp=r.spread_saved_bp,impact_saved_bp=r.impact_saved_bp,
            funding_saved_bp=r.funding_saved_bp))
    return rows


def main():
    from portfolio_methods.fund_tail_decisions import rows as fund_tail_rows
    from portfolio_methods.paired_budget_decisions import rows as paired_budget_rows
    from us_calendar.calendar_fee_decisions import rows as calendar_fee_rows
    legacy = china_rows() + us_rows()
    assert len(legacy) == 172
    table = pd.DataFrame(legacy + renewal_rows() + daily_clock_rows() + us_portfolio_rows() + china_transfer_rows() + additional_us_rows()
                         + china_full_universe_rows() + china_verified_action_rows() + china_intraday_rows()
                         + china_two_session_rows() + china_style_clock_rows() + china_split_rows() + locked_china_rows() + recovery_rows() + band_rows() + band_trait_rows() + band_borrow_rows() + band_recovered_rows() + nested_rows() + ticket_cost_rows() + structural_rows() + reset_rows() + horizon_rows() + early_confirmation_rows() + center_application_rows() + china_stock_subset_rows() + china_stock_cost_rows() + option_valuation_rows() + fund_tail_rows() + paired_budget_rows() + calendar_fee_rows())
    first = ["market", "family", "names", "size_rule", "adv_band", "cap_band", "sector", "industry_book",
             "method", "windows", "allowance_bp", "policy", "assessment", "net_gain_bp", "cost_saved_bp",
             "gross_holding_gain_bp", "daily_es95_bp", "alt_es95_bp", "es_change_bp"]
    assert not table.duplicated(first[:9] + ["allowance_bp"]).any()
    interval = table.valuation.eq("clock_identification_bounds")
    assert (table.windows > 0).all() and table.loc[~interval,first[13:16]].notna().all().all()
    assert table.loc[interval,first[13:16]].isna().all().all()
    for low,high in (("net_lo","net_hi"),("es_lo","es_hi")):
        pair = table.loc[interval,[low,high]]
        assert np.isfinite(pair).all().all() and pair[low].le(pair[high]).all()
    table[first + [c for c in table if c not in first]].to_csv(OUT, index=False, float_format="%.8g")
    print(f"Published {len(table)} comparable rows: {OUT}")


if __name__ == "__main__":
    main()
