"""Raw execution prices and independently screened last-five-minute turnover."""

import numpy as np
import pandas as pd
from supplement import fallback


class Quotes:
    def __init__(self, root, market, verified_table):
        self.root = root
        self.dates = market.index.strftime("%Y%m%d").astype(int).to_numpy()
        self.fallback = fallback(verified_table)
        self.audit = []
        self.stock_cache = {}

    def stock(self, code):
        if code in self.stock_cache:
            return self.stock_cache[code]
        parts = []
        for folder in (
            "data/stocks_raw",
            "data_ext/stocks_raw",
            "data_ext2/stocks_raw",
            "data_ext3/stocks_raw",
            "data/pre289/raw",
        ):
            path = self.root / folder / f"{code}.csv"
            if path.is_file():
                with path.open("rb") as src:
                    if src.read(5) != b"date,":
                        continue
                daily = pd.read_csv(path, usecols=["date", "close", "amount"])
                daily.index = daily.pop("date").str.replace("-", "").astype(int)
                assert daily.index.is_unique
                if not daily.empty and daily.close.notna().any():
                    parts.append(daily)
        q = pd.concat(parts) if parts else pd.DataFrame(columns=["close", "amount"])
        q = q[q.close.gt(0) & q.amount.gt(0)]
        # Withhold conflicting overlapping sources; do not use future closes to fill gaps.
        if q.index.has_duplicates:
            shared = q[q.index.duplicated(keep=False)].groupby(level=0).close
            conflicts = shared.max() - shared.min() > 0.011
            q = q[~q.index.isin(conflicts.index[conflicts])]
        q = q[~q.index.duplicated()].reindex(self.dates)
        if code in self.fallback:
            extra = self.fallback[code].reindex(self.dates)
            both = extra.close.notna() & q.close.notna()
            needed = extra.close.notna() & q.close.isna()
            for y in (2016, 2026, 0):
                years = self.dates // 10000
                subset = (years == y) if y else ((years != 2016) & (years != 2026))
                mask = both & subset
                good = (q.close - extra.close).abs() <= 0.011
                self.audit.append(
                    (
                        code,
                        y,
                        int(mask.sum()),
                        int((good & mask).sum()),
                        int((needed & subset).sum()),
                    )
                )
            q = q.where(q.close.notna(), extra, axis=0)
        end = self.root / "data/minute5" / f"{code}.csv"
        q["close5"] = np.nan
        if end.is_file():
            with end.open("rb") as src:
                valid = src.read(4) == b"day,"
            if valid:
                bars = pd.read_csv(end, usecols=["day", "close", "amount"])
                stamp = pd.to_datetime(bars.day)
                bars["day"] = stamp.dt.strftime("%Y%m%d").astype(int)
                bars["time"] = stamp.dt.hour * 60 + stamp.dt.minute
                schedule = set(range(575, 691, 5)) | set(range(785, 901, 5))
                bars = bars[bars.time.isin(schedule)]
                stats = bars.groupby("day").agg(
                    total=("amount", "sum"),
                    count=("time", "size"),
                    unique=("time", "nunique"),
                )
                last = (
                    bars[bars.time == 900]
                    .drop_duplicates("day", keep=False)
                    .set_index("day")
                )
                matched = q.join(stats).join(
                    last[["amount", "close"]].add_prefix("bar_")
                )
                good = (
                    matched["count"].eq(48)
                    & matched.unique.eq(48)
                    & (matched.total / matched.amount - 1).abs().le(0.02)
                    & (matched.close - matched.bar_close).abs().le(0.011)
                    & matched.bar_amount.gt(0)
                )
                q["close5"] = matched.bar_amount.where(good)
        self.stock_cache[code] = q[["close", "close5"]].to_numpy(float).T.copy()
        return self.stock_cache[code]
