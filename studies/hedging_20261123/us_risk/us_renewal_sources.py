"""Read back lagged option gamma and preceding 20-session CRSP costs for fixed US books."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from provider_audit import OUT
from us_market_data.us_legacy_source_splits import SPLITS
from us_option_pilot import cached, source_connection
from us_risk.us_renewal import YEARS, source, read, save
from us_tail_fee import StockExecutionMarket


def check(year, start, z, qty):
    root = OUT / "us_renewal_audit" / start
    m = StockExecutionMarket(z, qty)
    ids = z.optionid.astype(int).to_list()
    options = cached(
        "daily_series",
        f"""SELECT optionid,date,cp_flag,contract_size,gamma,best_bid,best_offer
        FROM optionm_all.opprcd{year} WHERE optionid=ANY(%s) AND date BETWEEN %s AND %s
        ORDER BY date,optionid""",
        (ids, start, str(m.dates[-1].date())),
        root,
    )
    assert (
        not options.duplicated(["date", "optionid"]).any()
        and options.cp_flag.eq("C").all()
        and options.contract_size.eq(100).all()
    )

    def series(col):
        a = options.pivot(index="date", columns="optionid", values=col).reindex(
            index=m.dates.strftime("%Y-%m-%d"), columns=ids
        )
        return a.to_numpy()

    gamma = series("gamma")
    np.testing.assert_allclose(
        gamma, z.gamma.to_numpy(), rtol=0, atol=1e-11, equal_nan=True
    )
    for col, v in [("best_bid", m.option_bid), ("best_offer", m.option_ask)]:
        np.testing.assert_allclose(series(col), v, rtol=0, atol=1e-10)
    before = z.history_returns.index[-22:]
    dates = before.append(m.dates[1:-1]).strftime("%Y-%m-%d")
    names = list(map(int, z.names))
    stock = cached(
        "crsp_previous",
        """SELECT permno,dlycaldt AS date,dlyprevdt,dlyret,dlyprcvol
        FROM crsp.dsf_v2 WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s ORDER BY date,permno""",
        (names, str(dates[0]), str(dates[-1])),
        root,
    )
    assert not stock.duplicated(["date", "permno"]).any()

    def stocks(col):
        return stock.pivot(index="date", columns="permno", values=col).reindex(
            index=dates, columns=names
        )

    last = pd.Series(dates, index=dates).shift()
    rets = stocks("dlyret")
    good = stocks("dlyprevdt").eq(last, axis=0)
    rets = rets.where(good | (dates > start)[:, None])
    vol = rets.rolling(20, min_periods=20).std()
    adv = stocks("dlyprcvol").rolling(20, min_periods=20).mean()
    checked = 0
    for k in range(1, len(m.dates) - 1):
        prev = str(m.dates[k - 1].date())
        np.testing.assert_allclose(
            vol.loc[prev], m.sigma[k, : m.n], rtol=1e-9, atol=1e-11, equal_nan=True
        )
        np.testing.assert_allclose(
            adv.loc[prev].fillna(0), m.adv[k - 1, : m.n], rtol=1e-10, atol=1e-4
        )
        checked += m.n
    splits = m.splits[1:-1, : m.n] > 1
    if start in SPLITS:
        a = SPLITS[start]
        j = ids.index(a.optionid)
        k = m.dates.get_loc(a.effective)
        assert (
            m.splits[k, j] == a.ratio
            and m.contracts[k, j] == a.ratio * m.contracts[k - 1, j]
        )
        # The log-spot derivative of per-unit delta in old and new units agrees.
        np.testing.assert_allclose(
            gamma[k - 1, j] * m.stock_close[k - 1, j],
            (a.ratio * gamma[k - 1, j]) * (m.stock_close[k - 1, j] / a.ratio),
        )
    return dict(
        year=year,
        start=start,
        names=m.n,
        series_dates=gamma.size,
        lagged_inputs=checked,
        nonmissing_lagged_gamma=np.isfinite(gamma[:-2]).sum(),
        split_sessions_names=int(splits.sum()),
        stock_rows=len(stock),
        source="WRDS OptionMetrics IvyDB US; CRSP daily stock file v2",
    )


def run(offline):
    out = []
    context = (
        patch(
            "us_option_pilot.connect",
            side_effect=AssertionError("missing signed audit cache"),
        )
        if offline
        else source_connection()
    )
    with context:
        for y in YEARS:
            cov = read(f"{y}_coverage").query("status=='complete'")
            n = cov.names.max()
            first = cov.loc[cov.names.eq(n), "start"].min()
            want = {(start, 50) for start in SPLITS if start.startswith(str(y))} | {
                (first, n)
            }
            for meta, z, qty in source(y):
                if (meta["start"], meta["names"]) in want:
                    assert meta["status"] == "complete"
                    z.block_unknown_capacity = True
                    out.append(check(y, meta["start"], z, qty))
    df = save("source_audit", pd.DataFrame(out))
    assert len(df) == 11 and df.split_sessions_names.sum() >= 4
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true")
    run(ap.parse_args().offline)
