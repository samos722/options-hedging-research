"""Check every session and independently compare annual samples against TDX minute data."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from fund_minutes import CODES, DATA, END
from fund_tdx import minute
from market_sources import CACHE, HERE


def check(code):
    f = pd.read_parquet(DATA / (code + ".parquet"))
    cal = pd.DatetimeIndex(np.load(CACHE / "panel.npz")["dates"])
    view = f.reindex(cal[cal >= max(f.index[0], cal[0])])
    assert view.index.is_unique and view.index.max() == END and view.source.notna().all()
    trade = ~view.source.isin(["halt", "market_closed_1430"])
    assert view.raw.gt(0).all() and view.close_qfq.gt(0).all()
    assert view.mid.notna().equals(trade) and view.mid_qfq.notna().equals(trade)
    assert view.loc[trade, "mid"].between(view.low[trade] - 0.00101, view.high[trade] + 0.00101).all()
    np.testing.assert_allclose((view.mid_qfq / view.close_qfq)[trade], (view.mid / view.raw)[trade])
    rows = []
    for year, part in view[trade].groupby(view[trade].index.year):
        for idx in [len(part) // 2, len(part) // 3, len(part) // 4]:
            row = part.iloc[idx]
            price = minute(code, row.name, row.raw, row.volume, row.low, row.high)
            if np.isfinite(price):
                rows.append(
                    dict(
                        code=code,
                        year=year,
                        date=row.name.date(),
                        source=row.source,
                        price=row.mid,
                        tdx=price,
                        tick_difference=round((row.mid - price) * 1000),
                    )
                )
                break
        else:
            raise ValueError((code, year, "could not cross-check"))
    return rows


if __name__ == "__main__":
    rows = sum(ThreadPoolExecutor(4).map(check, CODES), [])
    checks = pd.DataFrame(rows)
    checks.to_csv(HERE / "etf_minute_crosscheck.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(checks.groupby("code").tick_difference.agg(["size", "min", "max"]).to_string())
