"""Hash key input artifacts and count the fund prices available to size orders."""

import hashlib
import json
import pandas as pd
from market_sources import ROOT, HERE, CACHE
from etf_replay import CODES, fund
from fund_minutes import CODES as ALL_FUNDS, DATA


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    inputs = [
        ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet",
        ROOT / "data/cn_963_shenwan/963只国证一级_202606.csv",
        HERE.parent / "20261124_cn_1430_data/stock_listings.csv",
        ROOT / "data/china_epu_mainland.csv",
        ROOT / "data/prices/sh000300.csv",
        CACHE / "panel.npz",
        CACHE / "namechange.parquet",
        *sorted(CACHE.glob("daily_*.parquet")),
        *sorted(CACHE.glob("adj_factor_*.parquet")),
        *[DATA / f"{c}.parquet" for c in ALL_FUNDS],
        DATA / "etf_1430_close.csv",
        DATA / "decoder.js",
        *[ROOT / "outputs/20261124_cn_fee_objective/fund_quotes" / f"{c}.csv" for c in CODES],
        *sorted(
            (ROOT / "outputs/data_validation_20261123/china_historical_universe").glob("shenzhen_a_*.csv")
        ),
    ]
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs}
    (HERE / "inputs.sha256.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    from cohorts import load

    p = load()
    start = p.dates[0]
    anniversary = p.dates[p.starts[202511]] + pd.DateOffset(years=1)
    dates = p.dates[: p.dates.searchsorted(anniversary) + 1]
    reports = []
    for c in CODES:
        df = fund(c).reindex(dates)
        for y, v in df.groupby(df.index.year):
            reports.append(
                dict(
                    etf=c,
                    year=y,
                    sessions=len(v),
                    intraday_quote=v.mid.notna().sum(),
                    prior_reference=0,
                    early_close=v.source.eq("market_closed_1430").sum(),
                    suspended=v.source.eq("halt").sum(),
                    missing=v.source.eq("missing").sum(),
                    no_close_volume=(v.volume <= 0).sum(),
                )
            )
    pd.DataFrame(reports).to_csv(HERE / "fund_coverage.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
