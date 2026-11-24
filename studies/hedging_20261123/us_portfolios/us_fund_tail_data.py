"""Align Cboe closing VIX changes to the exact CRSP trading calendar."""

from functools import lru_cache
import json

import numpy as np
import pandas as pd
from delta_bands import DATA
from us_market_data.us_iv_proxy_source import ROOT, vendor_csv, vix
from us_market_data.us_long_pool import calendar

YEARS = (2013, 2014, 2015, 2017, 2019, 2021, 2022, 2023, 2025)
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2012-05-01&coed=2025-12-31"


@lru_cache(maxsize=1)
def levels():
    x = vix()
    x.index = pd.DatetimeIndex(x.index)
    if not (x.index.is_unique and x.index.is_monotonic_increasing and (x > 0).all()):
        raise ValueError(
            "positive VIX closes on unique ascending trading dates required"
        )
    return x


@lru_cache(maxsize=None)
def sessions(year):
    if year == 2022:
        from us_market_data.us_style_pool import market_days

        return pd.to_datetime(market_days())
    return pd.to_datetime(calendar(year))


@lru_cache(maxsize=None)
def changes(year):
    dates = sessions(year)
    return np.log(levels().reindex(dates)).diff()


def on_history(market_data):
    dates = pd.DatetimeIndex(market_data.history_returns.index)
    assert len(dates) == 120 and dates.is_unique and dates.is_monotonic_increasing
    assert dates[-1] == market_data.dates[0] < market_data.dates[1]
    return changes(dates[-1].year).reindex(dates).to_numpy()


def source_check():
    source = vendor_csv(FRED, "fred_vix_2012_2025.csv", b"observation_date,VIXCLS")
    ref = source.set_index(
        pd.to_datetime(source.observation_date), verify_integrity=True
    ).VIXCLS
    rows = []
    cboe_proof = json.loads((ROOT / "cboe_vix.json").read_text())
    fred_path = ROOT / "fred_vix_2012_2025.csv"
    fred_proof = json.loads(fred_path.with_suffix(".json").read_text())
    for year in YEARS:
        dates = sessions(year)
        dates = dates[(dates >= ref.index.min()) & (dates <= ref.index.max())]
        x, y = levels().reindex(dates) * 100, ref.reindex(dates)
        ok = x.notna() & y.notna()
        assert ok.any()
        error = (x[ok] - y[ok]).abs()
        if error.max() > 0.011:
            raise ValueError(
                f"unreconciled VIX discrepancy for {year}: {error.idxmax()}"
            )
        rows.append(
            dict(
                cohort_year=year,
                first=dates.min().date(),
                last=dates.max().date(),
                sessions=len(dates),
                missing_cboe=x.isna().sum(),
                missing_fred=y.isna().sum(),
                checked=int(ok.sum()),
                exact=int(np.isclose(x[ok], y[ok], rtol=0, atol=1e-9).sum()),
                max_abs_points=error.max(),
                cboe_sha256=cboe_proof["sha256"],
                cboe_retrieved_utc=cboe_proof["retrieved_utc"],
                fred_sha256=fred_proof["sha256"],
                fred_retrieved_utc=fred_proof["retrieved_utc"],
            )
        )
    pd.DataFrame(rows).to_csv(
        DATA / "us_fund_tail_vix_sources.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    source_check()
