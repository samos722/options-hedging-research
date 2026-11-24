"""Compare the SPY increment in 50/100 names on an identical valuation calendar."""

import pandas as pd
from conditional_tail_policy import top_mean
from us_portfolios.us_persistent_etf import save
from us_portfolios.us_persistent_fee import LATE
from us_portfolios.us_persistent_summary import read
from us_risk.us_renewal_summary import compare


def main():
    windows = pd.concat([read(f"{year}_windows") for year in LATE])
    c = windows[windows.method.eq("daily")].groupby("start").names.nunique()
    dates = c[c.eq(2)].index
    both = windows[windows.start.isin(dates)]
    rows = []
    for period, g in [("late", both), *both.groupby("year")]:
        for quote in ("mid", "ask"):
            joined = compare(g, "band02_spy", "band02", quote)
            for n, sample in joined.groupby("names"):
                base, alt = top_mean([sample.daily_loss_bp, sample.alt_loss_bp])
                rows.append(
                    dict(
                        period=period,
                        quote=quote,
                        names=n,
                        windows=len(sample),
                        incremental_net_bp=sample.net_gain_bp.mean(),
                        incremental_es_bp=alt - base,
                    )
                )
    save("common_dates", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
