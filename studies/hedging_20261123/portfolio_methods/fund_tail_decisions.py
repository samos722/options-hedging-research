"""Append paired US/China ETF evidence to the portfolio decision table."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "delta_bands"


def us_rows(
    filename, frame, period, reference, *, sizing="oi_10pct", sector=None, quote="mid"
):
    out = []
    for r in frame.itertuples():
        row = dict(
            market="美国上市单股期权",
            family=f"{reference}、{period}、{quote}",
            names=r.names,
            size_rule=sizing,
            method=r.method,
            windows=r.windows,
            allowance_bp=0,
            valuation=quote,
            net_gain_bp=r.net_gain_bp,
            cost_saved_bp=r.saved_bp,
            gross_holding_gain_bp=r.holding_bp,
            daily_es95_bp=getattr(r, f"daily_es_{quote}_bp"),
            alt_es95_bp=getattr(r, f"alt_es_{quote}_bp"),
            es_change_bp=getattr(r, f"es_{quote}_bp"),
            tickets_saved=r.tickets_saved,
            tracking_rms_bp=r.tracking_rms_bp,
            peak_debt_pct=r.peak_debt_pct,
            stressed_relative_worst_bp=r.common_stress_bp,
            commission_saved_bp=r.commission_saved_bp,
            spread_saved_bp=r.equity_spread_saved_bp,
            extra_slippage_saved_bp=r.slippage_saved_bp,
            funding_saved_bp=r.funding_saved_bp,
            impact_saved_bp=r.impact_saved_bp,
            tail_mass=0.05 * r.windows,
            source="delta_bands/" + filename,
            policy="保留原基准；ETF 边际价值待独立确认",
            assessment="相同股票订单配对；收益与 ES 按整账对每日计算",
        )
        if sector is None:
            row.update(adv_band="high", cap_band="large")
        else:
            row.update(
                industry_book=sector,
                assessment="行业名册和对照共同可估的九窗，尾部仅一窗",
            )
        if hasattr(r, "planned"):
            row.update(
                eligible_calendar_windows=r.planned,
                coverage_fraction=r.windows / r.planned,
            )
        if hasattr(r, "fund_fills"):
            row["etf_tickets"] = r.fund_fills / r.windows
            if r.method.startswith("gate") and not r.fund_fills:
                row["assessment"] = "尾险条件下零基金成交，等同于对称股票窄带"
        else:
            row["etf_tickets"] = r.etf_tickets
        out.append(row)
    return out


def rows():
    result = []
    name = "us_fund_tail_summary.csv"
    main = pd.read_csv(DATA / name).query(
        "period in ['early','late'] and method in ['gate_both','gate_flat']"
    )
    bounds = (
        pd.read_csv(DATA / "us_fund_tail_bounds.csv")
        .query("reference=='daily'")
        .groupby(["period", "method", "names", "quote"])
        .agg(lo=("net_joint_lo", "min"), hi=("es_joint_hi", "max"))
    )
    for period, g in main.groupby("period"):
        for mark in ("mid", "ask"):
            for row in us_rows(name, g, period, "整账尾险判断是否持有SPY", quote=mark):
                lim = bounds.loc[period, row["method"], row["names"], mark]
                row.update(
                    net_joint_lo=lim.lo,
                    es_joint_hi=lim.hi,
                    joint_reference="us_fund_tail_bounds.csv",
                )
                result.append(row)
    name = "us_persistent_etf_fee_summary.csv"
    for floor, g in pd.read_csv(DATA / name).groupby("floor"):
        g = g.assign(method="band02_spy", planned=86)
        for mark in ("mid", "ask"):
            result.extend(
                us_rows(name, g, "late", f"持续SPY、最低佣金美元{floor:g}", quote=mark)
            )
    name = "us_fund_tail_sector_summary.csv"
    frame = pd.read_csv(DATA / name).query(
        "method in ['track','gate_both','gate_flat']"
    )
    for (s, fund, portfolio), g in frame.groupby(["size_rule", "fund", "portfolio"]):
        for mark in ("mid", "ask"):
            result.extend(
                us_rows(
                    name,
                    g,
                    "2022",
                    f"行业账持续{fund}",
                    sizing=s,
                    sector=portfolio,
                    quote=mark,
                )
            )
    name = "china_persistent_etf_summary.csv"
    for r in (
        pd.read_csv(DATA / name)
        .query("overlay and period in ['2024-25','2026_12']")
        .itertuples()
    ):
        result.append(
            dict(
                market="中国股票与模型期权",
                family=f"跨日中证500ETF、{r.period}",
                names=50,
                size_rule="fixed_total",
                adv_band="high",
                cap_band="large",
                method=r.method,
                windows=r.windows,
                allowance_bp=0,
                policy="保留逐股每日基准",
                assessment="固定股票单的 ETF 增益跨期反向",
                net_gain_bp=r.mean_net_vs_daily_bp,
                cost_saved_bp=r.mean_saved_vs_daily_bp,
                gross_holding_gain_bp=r.mean_holding_vs_daily_bp,
                daily_es95_bp=r.es95_daily_bp,
                alt_es95_bp=r.es95_method_bp,
                es_change_bp=r.es95_vs_daily_bp,
                etf_tickets=r.etf_tickets / r.windows,
                alt_tickets=r.mean_tickets,
                tail_mass=r.tail_mass,
                valuation="synthetic_call",
                source="delta_bands/" + name,
            )
        )
    name = "us_fund_tail_2017_windows.csv"
    archival = pd.read_csv(DATA / name).query("method != 'daily'")
    for (scope, n, method), g in archival.groupby(["scope", "names", "method"]):
        result.append(
            dict(
                market="美国上市单股期权",
                family=f"2017季度首窗、{scope}",
                names=n,
                size_rule="oi_10pct",
                adv_band="high",
                cap_band="large",
                method=method,
                windows=len(g),
                eligible_calendar_windows=4,
                coverage_fraction=len(g) / 4,
                allowance_bp=0,
                policy="限于逐路径的留出验证",
                assessment="四个市场起点；总体ES待验证",
                net_gain_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                gross_holding_gain_bp=g.gross_holding_gain_bp.mean(),
                worst_alt_loss_bp=-g.alt_pnl_bp.min(),
                worst_daily_loss_bp=-g.daily_pnl_bp.min(),
                daily_tickets=g.daily_tickets.mean(),
                alt_tickets=g.tickets.mean(),
                etf_tickets=g.etf_tickets.mean(),
                valuation="mid",
                source="delta_bands/" + name,
            )
        )
    return result
