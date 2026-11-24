"""Link the coverage-qualified fee comparisons and their sampling bounds to portfolio decisions."""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "delta_bands"


def rows():
    summary = pd.read_csv(DATA / "us_calendar_fee_summary.csv")
    bounds = pd.read_csv(DATA / "us_calendar_fee_bounds.csv")
    group = ["period", "names", "per_share", "minimum", "mark"]
    b = (
        bounds.groupby(group)
        .agg(net_joint_lo=("net_joint_lo", "min"), es_joint_hi=("es_joint_hi", "max"))
        .reset_index()
    )
    frame = summary.merge(b, on=group, validate="one_to_one")
    frame = frame[
        frame.period.isin(["early", "late_identified"])
        & frame.minimum.isin([0, 0.15, 0.35])
    ]
    out = []
    for r in frame.itertuples():
        early = r.period == "early"
        planned = 50 if early else 86
        confirms = r.net_joint_lo > 0 and r.es_joint_hi <= 0
        out.append(
            dict(
                market="美国上市单股期权",
                names=r.names,
                family=f"固定带费用、{r.period}、每股{r.per_share:g}美元、每笔最低{r.minimum:g}美元、{r.mark}",
                size_rule="oi_10pct",
                adv_band="high",
                cap_band="large",
                method="band02",
                windows=r.windows,
                eligible_calendar_windows=planned,
                coverage_fraction=r.windows / planned,
                allowance_bp=0,
                valuation=r.mark,
                policy="同类费率与可估范围内保留候选"
                if confirms
                else "沿用每日参照，费后收益或尾险待验证",
                assessment="冻结0.02；可估窗口内估计，缺窗另列且真实账户费用待核对",
                net_gain_bp=r.net_gain_bp,
                cost_saved_bp=r.cost_saved_bp,
                gross_holding_gain_bp=r.holding_bp,
                daily_es95_bp=r.daily_es_bp,
                alt_es95_bp=r.alt_es_bp,
                es_change_bp=r.es_diff_bp,
                net_joint_lo=r.net_joint_lo,
                es_joint_hi=r.es_joint_hi,
                tail_mass=0.05 * r.windows,
                commission_saved_bp=r.commission_saved_bp,
                spread_saved_bp=r.equity_spread_saved_bp,
                extra_slippage_saved_bp=r.slippage_saved_bp,
                impact_saved_bp=r.impact_saved_bp,
                funding_saved_bp=r.funding_saved_bp,
                tickets_saved=r.tickets_saved,
                source="delta_bands/us_calendar_fee_summary.csv",
                joint_reference="delta_bands/us_calendar_fee_bounds.csv (3/6 date blocks, nine fee schedules)",
            )
        )
    return out
