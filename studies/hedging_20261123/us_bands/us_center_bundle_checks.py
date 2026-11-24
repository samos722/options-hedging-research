"""Round-trip the confirmed strategy through external tables and its ordinary command-line entry."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_bands.us_band_confirm import YEARS
from us_fixed_book import read_bundle, simulate
from us_fixed_book_checks import independent, write_example, write_historical_bundle


def stock_tables(path, keep=0):
    positions = pd.read_csv(path / "positions.csv", dtype=str, keep_default_na=False)
    excluded = set(positions[positions.kind.eq("etf")].asset.iloc[keep:])
    for name in ("positions", "history", "tape", "dividends"):
        if not (path / (name + ".csv")).exists():
            continue
        frame = pd.read_csv(
            path / (name + ".csv"),
            dtype={"asset": str, "option_id": str},
            float_precision="round_trip",
        )
        if name == "tape":
            frame = frame.drop(columns=["close_gamma"], errors="ignore")
        frame = frame[~frame.asset.isin(excluded)]
        frame.to_csv(path / (name + ".csv"), index=False)


def synthetic(path):
    write_example(path)
    pos = pd.read_csv(path / "positions.csv", dtype=str, keep_default_na=False)
    pos.loc[pos.kind.eq("etf"), "opening_shares"] = "0"
    pos.to_csv(path / "positions.csv", index=False)
    cfg = json.loads((path / "book.json").read_text())
    cfg["impact_coefficient"] = 0.42
    (path / "book.json").write_text(json.dumps(cfg))
    previous, _ = simulate(path, reset_depths=True)
    compare = (
        previous["summary"].query("method in ['daily','band02']").set_index("method")
    )
    for n in (2, 1, 0):
        stock_tables(path, n)
        tables, meta = simulate(path, center_band=True)
        assert meta["center_band"] and meta["impact_coefficient"] == 0.42
        out = tables["summary"].set_index("method")
        cols = [
            "net_gain_bp",
            "alt_pnl_bp",
            "alt_peak_debt_pct",
            "impact_bp",
            "rejected",
            "tickets",
        ]
        np.testing.assert_allclose(
            out[cols], compare.loc[out.index, cols], rtol=0, atol=1e-8
        )
        independent(path, tables, center_band=True)
    assert set(tables["orders"].kind) == {"stock"}
    print(
        "Reconciled two, one and zero optional ETFs, absent gamma, independent cash and custom impact."
    )


def licensed(path):
    from us_market_data.us_earlier_source import stream

    count = 0
    valuations = pd.read_csv(DATA / "us_iv_quote_conventions.csv").set_index(
        ["signal", "method"]
    )
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("use only audited sources"),
    ):
        for y in YEARS:
            baseline = pd.read_csv(DATA / f"us_band_confirm_{y}_windows.csv").set_index(
                ["start", "method"]
            )
            for start, _, z, lots, meta in stream(y):
                if meta["status"] != "complete":
                    continue
                target = path / start
                z.block_unknown_capacity = True
                write_historical_bundle(target, z, lots)
                stock_tables(target)
                tables, _ = simulate(target, center_band=True, valuation_check=True)
                marked = (
                    tables["option_valuations"]
                    .query("method == 'band02'")
                    .set_index("convention")
                )
                loss_cols = [
                    "common_shift_bp",
                    "daily_loss_bp",
                    "alt_loss_bp",
                    "net_gain_bp",
                ]
                expected = valuations.loc[start]
                assert len(marked) == len(expected) == 5
                np.testing.assert_allclose(
                    marked[loss_cols],
                    expected.loc[marked.index, loss_cols],
                    atol=5e-8,
                    rtol=0,
                    err_msg=start,
                )
                cols = [
                    "alt_pnl_bp",
                    "daily_pnl_bp",
                    "net_gain_bp",
                    "cost_saved_bp",
                    "impact_bp",
                    "commission_bp",
                    "funding_bp",
                    "tickets",
                    "rejected",
                    "alt_peak_debt_pct",
                ]
                actual = tables["summary"].set_index("method")[cols]
                ref = baseline.loc[start].loc[actual.index, cols]
                np.testing.assert_allclose(
                    actual, ref, atol=5e-8, rtol=0, err_msg=start
                )
                if start in ("2014-05-28", "2014-01-31"):
                    tape = pd.read_csv(
                        target / "tape.csv", dtype={"option_id": str, "asset": str}
                    )
                    assert tape.strike_adjustment_source.notna().any()
                    tape.drop(columns=["strike_adjustment_source"]).to_csv(
                        target / "tape.csv", index=False
                    )
                    try:
                        read_bundle(target, center_band=True)
                    except ValueError as e:
                        assert "strike or deliverable adjustment" in str(e)
                    else:
                        raise AssertionError("missing listed-strike notice accepted")
                count += 1
    assert count == 69
    print(
        "Reconciled all 69 actual-price books via stock-only external tables, including four audited forward splits."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--licensed", action="store_true")
    args = ap.parse_args()
    with TemporaryDirectory() as t:
        root = Path(t)
        synthetic(root / "synthetic")
        if args.licensed:
            licensed(root)
