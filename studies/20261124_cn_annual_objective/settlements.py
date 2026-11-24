"""Conservative date by which every sampled long hedge in an issuance year could be closed."""
import numpy as np
import pandas as pd

from run import GROUPS, base, memberships


def training_calendar(last_issue_year):
    rows = []
    for year in range(2013, last_issue_year + 1):
        latest = dict.fromkeys(GROUPS, 0)
        for month in range(1, 13):
            ym = year * 100 + month
            with np.load(base.MONTHS / f"{year}-{month:02d}.npz", allow_pickle=True) as source:
                z = {k: source[k] for k in ("dm", "lim", "first_session", "adv", "history", "industry")}
            dates = z["dm"]
            start = pd.Timestamp(str(int(z["first_session"])))
            maturity = int((start + pd.DateOffset(years=1)).strftime("%Y%m%d"))
            sellable = (dates >= maturity) & (z["lim"] >= 0)
            close = dates[np.arange(len(dates)), sellable.argmax(axis=1)]
            for group, ids in memberships(z, ym):
                if group not in latest:
                    continue
                sampled = np.unique(ids)
                if not sellable[sampled].any(axis=1).all():
                    raise ValueError(f"Cannot bound liquidation date for {group} in {ym}")
                if not np.all(dates[sampled, 0] == int(z["first_session"])):
                    raise ValueError(f"Unexpected inception date for {group} in {ym}")
                latest[group] = max(latest[group], int(close[sampled].max()))
        for group, end in latest.items():
            if not end:
                raise ValueError(f"No settlement dates for {group} in {year}")
            rows.append(dict(group=group, year=year, available_after_close=end))
    return pd.DataFrame(rows)
