"""Mark the fixed Shenzhen call liabilities with a shared index IV change."""

from argparse import ArgumentParser
from dataclasses import replace

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA

PREFIX = "china_index_iv"


def liability_book(date):
    from china_market_data.china_independent_source import load
    from china_market_data.china_independent_source_nov import START, load as load_nov
    from china_risk.china_stock_cost_deliveries import terms

    e, _, path, src = (
        load_nov() if date == START else load(date, share_delivery_ledger=True)
    )
    n = len(path.members)
    scaling = np.ones(n)
    if e["status"] == "share_delivery_ledger_required":
        _, scales = terms(path, src)
        scaling = scales[-1, :n]
    spot = path.raw_prices[-1, :n] * scaling / path.raw_prices[0, :n]
    age = len(path.dates) - 1
    assert age == 10 and path.expiry_days == 30 and path.weights is None
    return e, path, scaling, spot, age


def revalue():
    from size_execution import call_price

    books = pd.read_csv(DATA / "china_stress_assignment_2026_windows.csv.gz")
    iv = pd.read_csv(DATA / f"{PREFIX}_source.csv").set_index(
        ["date", "quote"], verify_integrity=True
    )
    out = []
    for date, group in books.groupby("signal"):
        e, path, scaling, spot, age = liability_book(date)
        assert e["terminal"] == group.terminal.unique().item()
        n = len(spot)
        base = path.option_value(spot, age)
        unit = np.ones(n)
        for quote in ("close", "settlement"):
            opening, closing = (iv.loc[(dt, quote)] for dt in (date, e["terminal"]))
            present = opening.status == "covered" and closing.status == "covered"
            ratio = closing.iv30 / opening.iv30 if present else np.nan
            delta = 1e4 * (
                replace(path, sigma=path.sigma * ratio).option_value(spot, age) - base
            )
            # Independent per-contract construction in original currency and share units.
            share = scaling / path.raw_prices[0, :n]
            strike = (path.strike * unit) / share
            original = path.raw_prices[-1, :n]
            check = share * (
                call_price(original, path.sigma[:n] * ratio, 20, strike)
                - call_price(original, path.sigma[:n], 20, strike)
            )
            np.testing.assert_allclose(delta, 1e4 * check.mean(), atol=1e-9, rtol=0)
            for r in group.itertuples():
                daily, alt = r.daily_loss_bp + delta, r.alt_loss_bp + delta
                if present:
                    np.testing.assert_allclose(
                        daily - alt, r.net_gain_bp, atol=2e-8, rtol=0
                    )
                out.append(
                    dict(
                        signal=date,
                        terminal=e["terminal"],
                        quote=quote,
                        method=r.method,
                        status="covered" if present else "missing_proxy",
                        iv_open=opening.iv30,
                        iv_end=closing.iv30,
                        iv_ratio=ratio,
                        share_actions=int((scaling != 1).sum()),
                        liability_shift_bp=delta,
                        old_daily_loss_bp=r.daily_loss_bp,
                        old_alt_loss_bp=r.alt_loss_bp,
                        new_daily_loss_bp=daily,
                        new_alt_loss_bp=alt,
                        net_gain_bp=r.net_gain_bp,
                    )
                )
    pd.DataFrame(out).to_csv(
        DATA / f"{PREFIX}_windows.csv", index=False, float_format="%.12g"
    )


def summarize():
    x = pd.read_csv(DATA / f"{PREFIX}_windows.csv")
    assert (
        len(x) == 13 * 3 * 2 and not x.duplicated(["signal", "method", "quote"]).any()
    )
    rows = []
    for scope, group in (
        ("feb_jul", x[x.signal < "2026-11"]),
        ("november", x[x.signal > "2026-11"]),
    ):
        for (method, quote), g in group.groupby(["method", "quote"]):
            complete = g[g.status == "covered"]
            row = dict(
                period=scope,
                method=method,
                quote=quote,
                windows=len(g),
                covered=len(complete),
            )
            if len(complete) == len(g):
                for version in ("old", "new"):
                    daily, alt = (
                        g[[version + "_daily_loss_bp", version + "_alt_loss_bp"]]
                        .to_numpy()
                        .T
                    )
                    np.testing.assert_allclose(
                        daily - alt, g.net_gain_bp, atol=2e-8, rtol=0
                    )
                    if len(g) == 1:
                        row.update(
                            {
                                version + "_daily_realized_loss_bp": daily.item(),
                                version + "_alt_realized_loss_bp": alt.item(),
                            }
                        )
                    else:
                        b, a = top_mean(np.array([daily, alt]))
                        row.update(
                            {
                                version + "_daily_es_bp": b,
                                version + "_alt_es_bp": a,
                                version + "_es_change_bp": a - b,
                                version + "_daily_tail": g.signal.iloc[daily.argmax()],
                                version + "_alt_tail": g.signal.iloc[alt.argmax()],
                            }
                        )
                row["mean_net_gain_bp"] = g.net_gain_bp.mean()
            rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(DATA / f"{PREFIX}_summary.csv", index=False, float_format="%.12g")
    print(
        results[
            [
                "period",
                "method",
                "quote",
                "covered",
                "mean_net_gain_bp",
                "new_es_change_bp",
                "new_daily_tail",
                "new_alt_tail",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["score", "summary"])
    if parser.parse_args().mode == "score":
        revalue()
    summarize()
