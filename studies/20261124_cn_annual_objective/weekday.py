"""Products of a day's return with the return k sessions earlier, by weekday of the later day.

A slow hedge earns minus these products for the lags it leaves unhedged, so the table shows why the check day matters.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import base  # noqa: E402

LAGS = range(1, 7)


def year_table(year):
    with np.load(base.MONTHS / f"{year}-01.npz", allow_pickle=True) as source:
        z = dict(source)
    live = z["dm"][:, 0] == z["first_session"]
    dm, spot = z["dm"][live], z["S"][live].astype(float)
    rows, counts = np.unique(dm[(dm > 0).all(axis=1)], axis=0, return_counts=True)
    reference = rows[counts.argmax()]
    full = (dm == reference).all(axis=1)  # names quoted on every session of the window
    r = np.diff(np.log(spot[full]), axis=1)
    weekday = pd.to_datetime(reference[1:].astype(str)).dayofweek.to_numpy()
    common = np.broadcast_to(r.mean(axis=0), r.shape)
    rows = []
    for part, x in (("total", r), ("market", common), ("own", r - common)):
        scale = (r**2).mean()
        for lag in LAGS:
            product = x[:, lag:] * x[:, :-lag]
            for day in range(5):
                at = weekday[lag:] == day
                rows.append(dict(year=year, part=part, lag=lag, weekday=day, sessions=int(at.sum()), names=len(r),
                                 share_of_daily_variance=product[:, at].mean() / scale))
    return rows


def variance_ratios(year):
    """Variance of K-session returns over K times the daily variance, for total, market and own returns."""
    with np.load(base.MONTHS / f"{year}-01.npz", allow_pickle=True) as source:
        z = dict(source)
    live = z["dm"][:, 0] == z["first_session"]
    dm, spot = z["dm"][live], z["S"][live].astype(float)
    rows, counts = np.unique(dm[(dm > 0).all(axis=1)], axis=0, return_counts=True)
    reference = rows[counts.argmax()]
    full = (dm == reference).all(axis=1)  # names quoted on every session of the window
    r = np.diff(np.log(spot[full]), axis=1)[:, :240]
    common = np.broadcast_to(r.mean(axis=0), r.shape)
    rows = []
    for part, x in (("total", r), ("market", common), ("own", r - common)):
        daily = (x**2).mean()
        for k in (5, 10, 20, 60, 240):
            block = x.reshape(len(x), -1, k).sum(axis=2)
            rows.append(dict(year=year, part=part, sessions=k, variance_ratio=(block**2).mean() / (k * daily)))
    return rows


def index_table():
    """Share of the CSI 500's daily variance that a weekly hedge leaves unpaid, by check day and period.

    A position set at the close of check day c from the signal of the session before earns, on each later day t,
    minus (move from the signal session to t-2) times (return on t) relative to the daily hedge.
    """
    quotes = pd.read_csv(base.ROOT / "data/prices/sh000905.csv", parse_dates=["date"]).set_index("date").close
    level = np.log(quotes.to_numpy())
    r = np.diff(level, prepend=level[0])
    weekday = quotes.index.dayofweek.to_numpy()
    week = quotes.index.isocalendar()
    key = week.year.to_numpy() * 100 + week.week.to_numpy()
    checks = {"Mon": weekday == 0, "Tue": weekday == 1, "Wed": weekday == 2, "Thu": weekday == 3,
              "week_end": np.append(key[1:] != key[:-1], True)}
    rows = []
    for name, flag in checks.items():
        signal = np.zeros(len(level), int)  # session whose close the current position reflects, before trading on t
        current = 0
        for t in range(1, len(level)):
            signal[t] = current
            if flag[t]:
                current = t - 1
        payoff = np.zeros(len(level))
        payoff[2:] = -(level[:-2] - level[signal[2:]]) * r[2:]
        for label, first, last in (("2005-2012", 2005, 2012), ("2013-2024", 2013, 2024), ("2025-2026", 2025, 2026)):
            at = (quotes.index.year >= first) & (quotes.index.year <= last)
            years = quotes.index.year[at]
            by_year = pd.Series(payoff[at]).groupby(years.to_numpy()).sum() / pd.Series(r[at] ** 2).groupby(years.to_numpy()).sum()
            rows.append(dict(check_day=name, period=label, share_of_daily_variance=payoff[at].sum() / (r[at] ** 2).sum(),
                             years=len(by_year), years_positive=int((by_year > 0).sum())))
    return pd.DataFrame(rows)


def main():
    index = index_table()
    index.to_csv(HERE / "weekday_index.csv", index=False, lineterminator="\n", float_format="%.5f")
    print(index.pivot(index="check_day", columns="period", values="share_of_daily_variance").mul(100).round(1).to_string())
    print(index.pivot(index="check_day", columns="period", values="years_positive").to_string())
    ratios = pd.DataFrame([row for year in range(2013, 2025) for row in variance_ratios(year)])
    ratios.to_csv(HERE / "variance_ratio.csv", index=False, lineterminator="\n", float_format="%.4f")
    print(ratios.groupby(["part", "sessions"]).variance_ratio.mean().unstack().round(2).to_string())
    rows = []
    for year in range(2013, 2025):
        rows += year_table(year)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "weekday_pairs.csv", index=False, lineterminator="\n", float_format="%.5f")
    pooled = frame.groupby(["part", "lag", "weekday"]).share_of_daily_variance.mean().unstack("weekday")
    pooled.columns = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    print((100 * pooled).round(1).to_string())
    signs = (frame[frame.part == "total"].assign(negative=lambda f: f.share_of_daily_variance < 0)
             .groupby(["lag", "weekday"]).negative.sum().unstack("weekday"))
    print("years (of 12) with a negative product, total returns")
    print(signs.to_string())


if __name__ == "__main__":
    main()
