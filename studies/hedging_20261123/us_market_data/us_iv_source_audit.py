"""Read back dated US series from WRDS and check the inputs to the opening portfolio rule."""

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_market_data.us_iv_proxy_source import ROOT, YEARS, read_private, source_connection, cached, vix


def run():
    out = []
    vix()
    with source_connection():
        for year in YEARS:
            panel = read_private(year)
            legs = []
            for leg in (0, 1):
                fields = {
                    "secid": "secid",
                    "optionid": "optionid",
                    ("terminal" if leg else "start"): "date",
                    f"bid{leg}": "best_bid",
                    f"ask{leg}": "best_offer",
                    f"iv{leg}": "impl_volatility",
                    f"strike{leg}": "actual_strike",
                }
                if not leg:
                    fields["gamma0"] = "opening_gamma"
                legs.append(panel[list(fields)].rename(columns=fields).assign(leg=leg))
            sought = pd.concat(legs, ignore_index=True)
            ids = sorted(sought.optionid.astype(int).unique().tolist())
            dates = sorted(sought.date.unique().tolist())
            source = cached(
                f"quote_check_{year}",
                f"""SELECT secid, date,optionid,contract_size,cp_flag,
                best_bid,best_offer,impl_volatility,gamma,strike_price FROM optionm_all.opprcd{year}
                WHERE optionid=ANY(%s) AND date=ANY(%s::date[]) ORDER BY date,optionid""",
                (ids, dates),
                ROOT,
                timeout_seconds=180,
            )
            assert not source.duplicated(["optionid", "date"]).any()
            merged = sought.merge(
                source,
                on=["secid", "optionid", "date"],
                suffixes=("_account", "_db"),
                how="left",
                validate="many_to_one",
                indicator=True,
            )
            assert (
                merged._merge.eq("both").all()
                and merged.contract_size.eq(100).all()
                and merged.cp_flag.eq("C").all()
            )
            for fld in ("best_bid", "best_offer", "impl_volatility"):
                np.testing.assert_allclose(
                    merged[fld + "_db"],
                    merged[fld + "_account"],
                    atol=1e-10,
                    rtol=1e-12,
                    equal_nan=True,
                )
            opening = merged[merged.leg.eq(0)]
            np.testing.assert_allclose(
                opening.opening_gamma, opening.gamma, atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                merged.actual_strike, merged.strike_price / 1000, atol=1e-10, rtol=0
            )
            spreads = 5e5 * (panel.ask0 - panel.bid0) * panel.count0 / panel.nominal
            book = spreads.groupby(panel.start).sum()
            out.append(
                dict(
                    year=year,
                    books=len(book),
                    opening_legs=len(opening),
                    source_legs=len(merged),
                    distinct_contract_dates=len(
                        merged.drop_duplicates(["optionid", "date"])
                    ),
                    missing_end_iv=int(
                        merged[merged.leg.eq(1)].impl_volatility_db.isna().sum()
                    ),
                    min_open_halfspread_bp=book.min(),
                    median_open_halfspread_bp=book.median(),
                    max_open_halfspread_bp=book.max(),
                    median_open_contract_spread_usd=(panel.ask0 - panel.bid0).median(),
                )
            )
    result = pd.DataFrame(out)
    result.to_csv(
        DATA / "us_iv_proxy_source_audit.csv", index=False, float_format="%.13g"
    )
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
