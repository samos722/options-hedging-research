# Added after the main results: does the next day's return continue or reverse today's, by the weekday of today?
# Also the book's net gap under the weekend check and under market tracking on two sample cohorts.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shield53 import load, roster_market  # noqa: E402

LABEL = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}


def main():
    p = load()
    keep = p.dates.year <= 2025
    c, lim, dates, week = p.close[keep], p.limit[keep], p.dates[keep], p.week[keep]
    market = roster_market(p)[keep]
    with np.errstate(invalid="ignore"):
        r = np.vstack([np.full((1, c.shape[1]), np.nan), c[1:] / c[:-1] - 1.0])
    rows = []
    for t in range(1, len(dates) - 1):
        ok = np.isfinite(r[t]) & np.isfinite(r[t + 1]) & (lim[t] == 0)
        if ok.sum() < 50:
            continue
        x, y = r[t, ok] - r[t, ok].mean(), r[t + 1, ok] - r[t + 1, ok].mean()
        rows.append(dict(date=dates[t], weekday=LABEL[dates[t].dayofweek], week_end=bool(week[t]), slope=(x @ y) / (x @ x), market_today=market[t], market_next=market[t + 1]))
    t = pd.DataFrame(rows)

    t["cross"], t["square"], t["reversing"] = t.market_today * t.market_next, t.market_today**2, t.slope < 0

    def table(key):
        g = t.groupby(key)
        return pd.DataFrame(dict(days=g.size(), stock_slope=g.slope.mean(), share_reversing=g.reversing.mean(), market_slope=g.cross.sum() / g.square.sum()))

    a = table("weekday").reindex(list(LABEL.values()))
    b = table("week_end").rename(index={True: "last day of week", False: "other days"})
    out = pd.concat([a, b]).rename_axis("today")
    out.to_csv(HERE / "weekday.csv", float_format="%.5f")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
