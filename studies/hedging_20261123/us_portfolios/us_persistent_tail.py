"""Explain the ETF's full-book ES increment on matched historical windows."""

import numpy as np
import pandas as pd

from tail_attribution import tail_weights
from us_portfolios.us_persistent_etf import STOCKS, save
from us_portfolios.us_persistent_summary import read
from us_risk.us_renewal import YEARS
from us_risk.us_renewal_summary import compare


def main():
    w = pd.concat([read(f"{year}_windows") for year in YEARS])
    rows = []
    for period, years in {
        "early": (2014, 2015),
        "late": (2019, 2021, 2023, 2025),
    }.items():
        g = w[w.year.isin(years)]
        for names, book in g.groupby("names"):
            for s in STOCKS:
                method = s + "_spy"
                fund = book[book.method.eq(method)]
                for quote in ("ask", "mid"):
                    a = compare(book, method, s, quote).merge(
                        fund[
                            [
                                "start",
                                "etf_gain_bp",
                                "fund_trading_cost_bp",
                                "incremental_funding_bp",
                            ]
                        ],
                        on="start",
                        validate="one_to_one",
                    )
                    ref_loss, alt_loss = (
                        a.daily_loss_bp.to_numpy(),
                        a.alt_loss_bp.to_numpy(),
                    )
                    old, new = tail_weights(ref_loss), tail_weights(alt_loss)
                    gross = old @ a.etf_gain_bp
                    cost = old @ (a.fund_trading_cost_bp + a.incremental_funding_bp)
                    reorder = (new - old) @ alt_loss
                    delta = new @ alt_loss - old @ ref_loss
                    assert reorder >= -1e-8
                    np.testing.assert_allclose(
                        delta, -gross + cost + reorder, rtol=0, atol=2e-7
                    )
                    rows.append(
                        dict(
                            period=period,
                            names=names,
                            stocks=s,
                            quote=quote,
                            windows=len(a),
                            tail_mass=len(a) * 0.05,
                            fund_gross_in_old_tail_bp=gross,
                            fund_cost_in_old_tail_bp=cost,
                            reordering_bp=reorder,
                            es_change_bp=delta,
                            shared_tail_mass=np.minimum(new, old).sum(),
                        )
                    )
    save("tail", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
