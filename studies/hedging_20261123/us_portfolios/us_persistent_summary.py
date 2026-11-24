"""Freeze the US development choice and summarize paired ETF and reference books."""

from argparse import ArgumentParser
import pandas as pd

from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_portfolios.us_persistent_etf import METHODS, STOCKS, save
from us_risk.us_renewal import YEARS, summary_row
from us_risk.us_renewal_summary import compare, reconcile


def read(tag):
    return pd.read_csv(DATA / f"us_persistent_etf_{tag}.csv")


def train():
    w = read("2013_windows")
    metrics = {m: summary_row(w[w.method.eq(m)]) for m in METHODS}
    choices = []
    for allowance in (0, 1, 5):
        feasible = [
            m
            for m, r in metrics.items()
            if max(r["es_mid_bp"], r["es_ask_bp"]) <= allowance + 1e-8
        ]
        best = max(feasible, key=lambda m: metrics[m]["net_gain_bp"])
        choices.extend(
            dict(allowance=allowance, method=m, chosen=m == best, **r)
            for m, r in metrics.items()
        )
    return save("selection", pd.DataFrame(choices))


def summarize():
    selection = read("selection")
    chosen = selection[selection.chosen].set_index("allowance").method.loc[0]
    windows, calendars = [], []
    for year in YEARS:
        w, c = read(f"{year}_windows"), read(f"{year}_coverage")
        reconcile(year, w)
        old = pd.read_csv(DATA / f"us_renewal_{year}_coverage.csv")
        pd.testing.assert_frame_equal(c, old)
        windows.append(w)
        calendars.append(c)
    w, c = pd.concat(windows), pd.concat(calendars).rename(columns={"start": "signal"})
    periods = {str(y): (y,) for y in YEARS}
    periods.update(early=(2014, 2015), late=(2019, 2021, 2023, 2025))
    summaries, intervals = [], []
    for period, years in periods.items():
        eligible, cal = w[w.year.isin(years)], c[c.year.isin(years)]
        for (n, method), g in eligible.groupby(["names", "method"]):
            r = summary_row(g)
            summaries.append(
                dict(
                    period=period,
                    method=method,
                    names=n,
                    selected_zero=method == chosen,
                    planned=cal.names.eq(n).sum(),
                    etf_tickets=g.etf_tickets.mean(),
                    books_with_etf=g.etf_tickets.gt(0).sum(),
                    final_fund_shares=g.terminal_fund_shares.sum(),
                    etf_gross_bp=g.etf_gain_bp.mean(),
                    **r,
                    **{
                        key: g[key].mean()
                        for key in (
                            "fund_nights",
                            "fund_trading_cost_bp",
                            "incremental_funding_bp",
                            "incremental_net_bp",
                            "gross_to_net_offset",
                            "missing_clock_history_days",
                            "blocked_capacity_days",
                        )
                    },
                )
            )
        if period not in ("early", "late"):
            continue
        pairs = [(s + "_spy", s) for s in STOCKS]
        for family, comparisons in (
            ("increment", pairs),
            ("selected", [(chosen, "daily")]),
        ):
            joined = pd.concat(
                [
                    compare(eligible, m, b, quote)
                    for m, b in comparisons
                    for quote in ("mid", "ask")
                ]
            )
            for block in (3, 6):
                bounds = simultaneous(
                    joined,
                    cal,
                    block,
                    ["names", "method", "reference", "quote"],
                    require_joint_coverage=True,
                    strata_column="year",
                )
                intervals.append(bounds.assign(family=family, period=period))
    save("summary", pd.DataFrame(summaries))
    save("bounds", pd.concat(intervals, ignore_index=True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["train", "summarize"])
    args = parser.parse_args()
    if args.action == "train":
        print(
            train()
            .query("chosen")[
                [
                    "allowance",
                    "method",
                    "windows",
                    "net_gain_bp",
                    "es_mid_bp",
                    "es_ask_bp",
                ]
            ]
            .to_string(index=False)
        )
    else:
        summarize()
