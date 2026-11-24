"""Independently check input timing, factor transfer and exact tail effects on tradable accounts."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tail_attribution import tail_weights
from us_fixed_book import read_bundle, export, simulate
from us_fixed_book_checks import independent, write_example, write_historical_bundle
from us_portfolios.us_fund_tail_data import levels, sessions
from us_portfolios.us_fund_tail_study import read
from us_risk.us_renewal import source


def write_levels(folder, dates, values):
    known = (dates.tz_localize("America/New_York") + pd.Timedelta(hours=17)).astype(str)
    pd.DataFrame(
        dict(date=dates.strftime("%Y-%m-%d"), close=values, known_at=known)
    ).to_csv(folder / "market_iv.csv", index=False)


def verify_reordering():
    rng = np.random.default_rng(12023)
    for n in (7, 20, 53, 120):
        for _ in range(100):
            loss = np.round(rng.standard_normal(n), 1)
            payoff = rng.normal(0.01, 0.15, n)
            cost = rng.uniform(-0.02, 0.06)
            q0, q1 = tail_weights(loss), tail_weights(loss - payoff)
            direct = q1 @ (loss - payoff + cost) - q0 @ loss
            lower = cost - q0 @ payoff
            assert direct >= lower - 1e-12
            np.testing.assert_allclose(
                direct, lower + (q1 - q0) @ (loss - payoff), atol=1e-12, rtol=0
            )


def custom(root):
    where = root / "example"
    write_example(where)
    _, z, _, _, _ = read_bundle(where, center_band=True)
    h = pd.DatetimeIndex(z.history_returns.index)
    h = h.insert(0, h[0] - pd.offsets.BDay(1))
    excel = 18 * np.exp(np.arange(121) * 0.0005)
    write_levels(where, h, excel)
    export(where, root / "export", tail_etf="ETF_SECTOR", valuation_check=True)
    tables, info = simulate(where, tail_etf="ETF_SECTOR")
    assert info["market_iv_complete"] and info["tail_etf"] == "ETF_SECTOR"
    independent(where, tables, center_band=True)
    other = simulate(where, persistent_etf="ETF_SECTOR")[0]["summary"].set_index(
        "method"
    )
    actual = tables["summary"].set_index("method")
    for method in ["daily", "band02", "band02_etf"]:
        np.testing.assert_allclose(
            actual.loc[method, "net_gain_bp"],
            other.loc[method, "net_gain_bp"],
            atol=1e-8,
        )
    config_path = where / "book.json"
    original_config = config_path.read_text()
    config = json.loads(original_config)
    config_path.write_text(json.dumps(config | {"market_iv_loading": 0.0}))
    zero, _ = simulate(where, tail_etf="ETF_SECTOR")
    groups = zero["orders"].set_index(["method", "date", "asset"])
    pd.testing.assert_frame_equal(groups.loc["gate_flat"], groups.loc["gate_both"])
    config_path.write_text(original_config)
    iv = pd.read_csv(where / "market_iv.csv")
    late = iv.copy()
    late.loc[0, "known_at"] = "2030-08-12T17:00:00-04:00"
    late.to_csv(where / "market_iv.csv", index=False)
    try:
        simulate(where, tail_etf="ETF_SECTOR")
    except ValueError as exc:
        assert "first decision" in str(exc)
    else:
        raise AssertionError("future data accepted")
    iv.loc[55, "close"] = np.nan
    iv.to_csv(where / "market_iv.csv", index=False)
    _, meta = simulate(where, tail_etf="ETF_SECTOR")
    assert not meta["market_iv_complete"]


def licensed(root):
    for year, start, n in [(2014, "2014-05-28", 50), (2023, "2023-01-03", 100)]:
        meta, z, lots = next(
            v for v in source(year) if v[0]["start"] == start and v[0]["names"] == n
        )
        assert meta["status"] == "complete"
        folder = root / start
        write_historical_bundle(folder, z, lots)
        dates = sessions(year)
        end = dates.get_loc(pd.Timestamp(start))
        hist = dates[end - 120 : end + 1]
        write_levels(folder, hist, levels().loc[hist].to_numpy() * 100)
        tables, info = simulate(folder, tail_etf="SPY", valuation_check=True)
        independent(folder, tables, center_band=True)
        a = (
            tables["summary"]
            .set_index("method")
            .rename(index={"band02_etf": "band02_spy"})
            .sort_index()
        )
        b = (
            read(f"{year}_windows")
            .query("start==@start and names==@n")
            .set_index("method")
            .sort_index()
        )
        pd.testing.assert_index_equal(a.index, b.index)
        for col in (
            "net_gain_bp",
            "alt_pnl_bp",
            "impact_bp",
            "etf_gain_bp",
            "tickets",
            "etf_tickets",
            "funding_bp",
        ):
            np.testing.assert_allclose(a[col], b[col], atol=2e-7, rtol=0)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--licensed", action="store_true")
    args = parser.parse_args()
    verify_reordering()
    with TemporaryDirectory() as tmp:
        custom(Path(tmp))
        if args.licensed:
            licensed(Path(tmp))
    print(
        "Verified 400 exact ES identities, all dated account ledgers, price source timing and named-ETF exposure."
    )
