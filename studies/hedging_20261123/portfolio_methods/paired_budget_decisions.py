"""Publish observed ten-session outcomes and their deterministic common-weight bounds."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "delta_bands"


def rows():
    results = []
    source = "us_paired_tv_summary.csv"
    us = pd.read_csv(DATA / source)
    limits = pd.read_csv(DATA / "us_paired_tv_bounds.csv").query("radius==0.01")
    for r in us.query("period in ['early','late'] and method!='daily'").itertuples():
        for b in limits.query(
            "period==@r.period and names==@r.names and method==@r.method"
        ).itertuples():
            policy = "保留每日参照；镜像或扩宽带待验证"
            if r.method == "band02":
                policy = (
                    "在原费率和组合范围保留窄带候选"
                    if r.names == 50
                    else "100股尾险抽样上界跨零，待验证"
                )
            results.append(
                dict(
                    market="美国上市单股期权",
                    family=f"共同日期重配1%、{r.period}、{b.quote}",
                    names=r.names,
                    size_rule="oi_10pct",
                    adv_band="high",
                    cap_band="large",
                    method=r.method,
                    windows=r.windows,
                    eligible_calendar_windows=r.planned,
                    coverage_fraction=r.windows / r.planned,
                    allowance_bp=0,
                    policy=policy,
                    assessment="net_lo与es_hi为观察窗口内1%概率重配界",
                    valuation=b.quote,
                    net_gain_bp=r.net_gain_bp,
                    cost_saved_bp=r.saved_bp,
                    gross_holding_gain_bp=r.holding_bp,
                    daily_es95_bp=getattr(r, f"daily_es_{b.quote}_bp"),
                    alt_es95_bp=getattr(r, f"alt_es_{b.quote}_bp"),
                    es_change_bp=getattr(r, f"es_{b.quote}_bp"),
                    net_lo=b.worst_gain_bp,
                    es_hi=b.worst_es_change_bp,
                    tickets_saved=r.tickets_saved,
                    tracking_rms_bp=r.tracking_rms_bp,
                    peak_debt_pct=r.peak_debt_pct,
                    stressed_relative_worst_bp=r.common_stress_bp,
                    tail_mass=0.05 * r.windows,
                    commission_saved_bp=r.commission_saved_bp,
                    extra_slippage_saved_bp=r.slippage_saved_bp,
                    impact_saved_bp=r.impact_saved_bp,
                    spread_saved_bp=r.equity_spread_saved_bp,
                    funding_saved_bp=r.funding_saved_bp,
                    joint_reference="delta_bands/us_paired_tv_bounds.csv",
                    source="delta_bands/" + source,
                )
            )
    source = "china_mirror_summary.csv"
    cn = pd.read_csv(DATA / source)
    basis = cn.query("method=='daily'").set_index("scope")
    budgets = (
        pd.read_csv(DATA / "china_mirror_budget.csv")
        .query("rho==0.01")
        .set_index(["scope", "method"])
    )
    cohorts = {
        "2024_25_50": (50, 48),
        "2024_25_100": (100, 48),
        "stress_2020_50": (50, 24),
        "fixed_2026_12": (50, 12),
    }
    for r in cn[cn.scope.isin(cohorts) & cn.method.ne("daily")].itertuples():
        d = basis.loc[r.scope]
        b = budgets.loc[(r.scope, r.method)]
        n, planned = cohorts[r.scope]
        saved = r.saved_vs_ref_bp - d.saved_vs_ref_bp
        holding = r.gross_vs_ref_bp - d.gross_vs_ref_bp
        np.testing.assert_allclose(
            saved + holding, r.net_vs_daily_bp, rtol=0, atol=2e-7
        )
        results.append(
            dict(
                market="中国股票与模型期权",
                family=f"共同日期重配1%、{r.scope}",
                names=n,
                size_rule="fixed_total",
                adv_band="high" if n == 50 else "low",
                cap_band="large" if n == 50 else "small",
                method=r.method,
                windows=r.windows,
                eligible_calendar_windows=planned,
                coverage_fraction=r.windows / planned,
                tail_mass=0.05 * r.windows,
                allowance_bp=0,
                policy="仍用逐股每日基准",
                assessment="模型期权；net_lo与es_hi为观察窗口内1%概率重配界",
                net_gain_bp=r.net_vs_daily_bp,
                cost_saved_bp=saved,
                gross_holding_gain_bp=holding,
                daily_es95_bp=d.es95_bp,
                alt_es95_bp=r.es95_bp,
                es_change_bp=r.es_vs_daily_bp,
                net_lo=b.min_net_bp,
                es_hi=b.max_es_gap_bp,
                tickets_saved=d.tickets - r.tickets,
                daily_tickets=d.tickets,
                alt_tickets=r.tickets,
                joint_reference="delta_bands/china_mirror_budget.csv",
                source="delta_bands/" + source,
            )
        )
    return results
