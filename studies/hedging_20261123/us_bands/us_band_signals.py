"""Separate per-name band effects from changing the entire daily delta estimator."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from us_band import band_trade, decide
from us_market_data.us_delta_signal import SIGNALS, surfaces
from us_joint_hedge import Market
from us_joint_run import Account, replay
from us_market_data.us_reentry import KEY, panels


def order(m, b, info, signal, k):
    target = np.floor(100 * m.contracts[k] * signal + 0.5)
    required = np.clip(target - b, -info[2][: m.n], info[2][: m.n])
    return band_trade(signal, 100 * m.contracts[k], b, required, 0.02)


def run(year):
    records = []
    source = (
        pd.read_csv(DATA / f"us_band_{year}_windows.csv.gz")
        .query("method=='band02'")
        .set_index([*KEY, "start"])
    )
    for meta, z, counts in panels(year):
        m = Market(z, counts, existing_mark=True)
        pre = surfaces(z, m)[0]
        independent = source.loc[tuple(meta[k] for k in [*KEY, "start"])]
        init = Account(m).held[: m.n].copy()
        sizes = {}
        for sig in SIGNALS:
            m.signals["preclose"] = pre[sig]
            w, _, trace = replay(
                m,
                "preclose",
                debug=True,
                fallback=True,
                method_budgets={"daily": 0, "band02": 0},
                session_rules={"band02": lambda *args: decide(*args, width=0.02)},
            )
            w = w.set_index("method")
            daily, band = w.loc["daily"], w.loc["band02"]
            if sig == "linear":
                for col in (
                    "net_gain_bp",
                    "cost_saved_bp",
                    "daily_pnl_bp",
                    "alt_pnl_bp",
                    "tickets",
                ):
                    np.testing.assert_allclose(
                        band[col], independent[col], atol=2e-8, rtol=0
                    )
            sizes[sig] = dict(daily=daily, band=band)
        m.signals["preclose"] = pre["linear"]
        held = init.copy()
        changed = {sig: [0, 0, 0] for sig in SIGNALS}
        for k in range(1, len(m.dates) - 1):
            held *= m.splits[k, : m.n]
            info = m.context(k, "preclose")
            base = order(m, held, info, pre["linear"][k], k)
            for sig in SIGNALS:
                q = order(m, held, info, pre[sig][k], k)
                changed[sig][0] += np.count_nonzero((base != 0) != (q != 0))
                changed[sig][1] += np.count_nonzero(base != q)
                changed[sig][2] += len(base)
            held += base * m.tradeable[k, : m.n]
        for sig in SIGNALS:
            b = sizes[sig]["band"]
            for label, ref in (
                ("same_signal", sizes[sig]["daily"]),
                ("fixed_linear", sizes["linear"]["daily"]),
            ):
                gain = b.alt_pnl_bp - ref.alt_pnl_bp
                # Each w is relative to its signal's own daily. Use the two accounts' absolute expense fields.
                fee_columns = [
                    "equity_spread_bp",
                    "commission_bp",
                    "slippage_bp",
                    "funding_bp",
                    "option_spread_bp",
                ]
                saved = sum(ref[c] - b[c] for c in fee_columns)
                records.append(
                    meta
                    | dict(
                        signal=sig,
                        reference=label,
                        daily_pnl_bp=ref.alt_pnl_bp,
                        alt_pnl_bp=b.alt_pnl_bp,
                        net_gain_bp=gain,
                        cost_saved_bp=saved,
                        holding_gain_bp=gain - saved,
                        daily_tickets=ref.tickets,
                        alt_tickets=b.tickets,
                        same_inventory_ticket_flips=changed[sig][0],
                        same_inventory_quantity_changes=changed[sig][1],
                        reviewed_issuer_dates=changed[sig][2],
                    )
                )
    result = pd.DataFrame(records)
    result.to_csv(
        DATA / f"us_band_{year}_signal_windows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    summary = []
    for key, g in result.groupby([*KEY, "signal", "reference"]):
        base, alt = top_mean(-g[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
        summary.append(
            dict(zip([*KEY, "signal", "reference"], key))
            | dict(
                windows=len(g),
                net_gain_bp=g.net_gain_bp.mean(),
                es_change_bp=alt - base,
                cost_saved_bp=g.cost_saved_bp.mean(),
                holding_gain_bp=g.holding_gain_bp.mean(),
                ticket_flip_rate=g.same_inventory_ticket_flips.sum()
                / g.reviewed_issuer_dates.sum(),
                quantity_change_rate=g.same_inventory_quantity_changes.sum()
                / g.reviewed_issuer_dates.sum(),
            )
        )
    pd.DataFrame(summary).to_csv(DATA / f"us_band_{year}_signals.csv", index=False)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("years", type=int, nargs="+")
    for y in cli.parse_args().years:
        run(y)
