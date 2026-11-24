"""Generate an offline example and independently reconcile custom and historical fixed books."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import ndtr

from us_fixed_book import read_bundle, simulate
from us_joint_hedge import Market, call_value


def sessions(days, regular):
    eastern = days.tz_localize("America/New_York")
    clocks = np.where(regular, "preclose", "prior")
    return pd.DataFrame(
        dict(
            date=days,
            clock=clocks,
            decision_at=[
                (
                    d + pd.Timedelta(hours=15, minutes=45)
                    if normal
                    else d + pd.Timedelta(hours=12, minutes=45)
                ).isoformat()
                for d, normal in zip(eastern, regular)
            ],
            close_at=[
                (d + pd.Timedelta(hours=16 if normal else 13)).isoformat()
                for d, normal in zip(eastern, regular)
            ],
        )
    )


def write_example(folder, n=75):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    rng = np.random.default_rng(231105)
    days = pd.bdate_range("2023-03-06", periods=11)
    earlier = pd.bdate_range(end=days[0], periods=120)
    assets = [f"STK{i:03}" for i in range(n)] + ["ETF_MARKET", "ETF_SECTOR"]
    option = [f"CALL_{a}" for a in assets[:n]]
    cal = sessions(days, np.ones(len(days), bool))
    cal.to_csv(folder / "sessions.csv", index=False)
    open_port = pd.DataFrame(
        dict(
            asset=assets,
            kind=["stock"] * n + ["etf"] * 2,
            option_id=option + ["", ""],
            short_calls=np.r_[1 + np.arange(n) % 4, 0, 0],
            opening_shares=np.r_[20 + np.arange(n) % 50, 9, 0],
            expiry=["2023-05-19"] * n + ["", ""],
        )
    )
    open_port.to_csv(folder / "positions.csv", index=False)
    idx = pd.MultiIndex.from_product([earlier, assets], names=["date", "asset"])
    common = rng.normal(0, 0.012, (120, 1))
    history = pd.DataFrame(
        dict(
            total_return=(common + rng.normal(0, 0.009, (120, len(assets)))).ravel(),
            dollar_volume=rng.uniform(8e5, 5e7, len(idx)),
        ),
        index=idx,
    )
    history.to_csv(folder / "history.csv")
    strike = np.linspace(30, 85, n)
    spot = np.r_[strike, 100, 80]
    tape = []
    for k, day in enumerate(days):
        ret = (
            history.loc[day].total_return.to_numpy()
            if k == 0
            else rng.normal(0.001, 0.014, len(assets))
        )
        pre = spot * (1 + rng.normal(0, 0.006, len(assets))) if k else spot.copy()
        if k:
            spot = spot * (1 + ret)
        vol = 0.28 + np.arange(n) % 3 * 0.02
        years = (pd.Timestamp("2023-05-19") - day).days / 365
        mid = call_value(spot[:n], strike, vol, years)

        delta = lambda price: ndtr(
            (np.log(price / strike) + 0.5 * vol**2 * years) / (vol * np.sqrt(years))
        )
        bid = spot - 0.01
        ask = spot + 0.01
        allowed = np.ones(len(assets), int)
        if k == 1:
            j = 4
            allowed[j] = 0
            bid[j], ask[j] = ask[j], bid[j]
        daydata = dict(
            date=day,
            asset=assets,
            option_id=option + ["", ""],
            close_bid=bid,
            close_ask=ask,
            close_mark=spot,
            can_fill=allowed,
            cutoff_mid=pre,
            signal_known_at=cal.decision_at.iloc[k],
            total_return=ret,
            dollar_volume=history.loc[day].dollar_volume.to_numpy()
            if k == 0
            else np.full(len(assets), 1.5e7),
        )
        for name, val in dict(
            underlying_close=spot[:n],
            strike=strike,
            contract_factor=np.ones(n),
            option_bid=mid - 0.01,
            option_ask=mid + 0.01,
            close_delta=delta(spot[:n]),
            close_gamma=(
                np.exp(
                    -0.5
                    * (
                        (np.log(spot[:n] / strike) + 0.5 * vol**2 * years)
                        / (vol * np.sqrt(years))
                    )
                    ** 2
                )
                / (np.sqrt(2 * np.pi) * spot[:n] * vol * np.sqrt(years))
            ),
            cutoff_delta=delta(pre[:n]),
            close_iv=vol,
        ).items():
            daydata[name] = np.r_[val, np.nan, np.nan]
        daydata.update(
            option_right=["C"] * n + ["", ""],
            option_expiry=["2023-05-19"] * n + ["", ""],
            premium_multiplier=[100] * n + [np.nan] * 2,
            deliverable_shares=[100] * n + [np.nan] * 2,
            close_greeks_known_at=[cal.close_at.iloc[k]] * n + ["", ""],
            terms_known_at=[cal.decision_at.iloc[0]] * n + ["", ""],
        )
        tape.append(pd.DataFrame(daydata))
    pd.concat(tape).to_csv(folder / "tape.csv", index=False)
    pd.DataFrame(
        [
            dict(
                ex_date=days[3],
                pay_date=days[7],
                asset=assets[3],
                amount=0.21,
                declared_date=days[0],
            )
        ]
    ).to_csv(folder / "dividends.csv", index=False)
    config = dict(
        opening_cash_usd=-85000,
        opening_receivables=[dict(pay_date="2023-03-11", usd=210)],
        sources={
            k: "deterministic synthetic example"
            for k in ("equities", "options", "signals")
        },
        equity_costs=dict(
            annual_funding=0.073, slippage_rate=0.0002, minimum=0.45, per_share=0.008
        ),
    )
    (folder / "book.json").write_text(json.dumps(config, indent=2) + "\n")


def independent(folder, tables, *, center_band=False):
    """Rebuild each date's wealth from opening balances and the exported filled orders."""
    m, z, _, _, _ = read_bundle(folder, center_band=center_band)
    orders = tables["orders"].set_index(["method", "date", "asset"]).sort_index()
    journal = tables["sessions"].set_index(["method", "date"])
    for method in tables["summary"].method:
        held = np.array(m.opening.shares, float)
        cash = m.opening.cash
        due = {}
        for day, amount in m.opening.payments:
            due[day] = due.get(day, 0) + amount
        origin = (
            cash
            + sum(due.values())
            + held @ m.mid[0]
            - 100 * (m.contracts[0] @ m.option_mid[0])
        )
        for k, day in enumerate(m.dates[1:], 1):
            held *= m.splits[k]
            for ts in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), day):
                cash -= max(0, -cash) * m.costs.annual_funding / 365
                if ts == day:
                    for j, pay, amount in m.events.get(ts, []):
                        due[pay] = due.get(pay, 0) + held[j] * amount
                cash += due.pop(ts, 0)
            r = orders.loc[(method, day)].reindex(m.assets)
            np.testing.assert_equal(r.shares_before.to_numpy(), held)
            filled = np.where(m.tradeable[k], r.requested_shares, 0)
            np.testing.assert_equal(r.filled_shares.to_numpy(), filled)
            execution = np.where(filled > 0, m.ask[k], m.bid[k])
            fees = sum(
                max(m.costs.minimum, m.costs.per_share * abs(q))
                for q in filled
                if q != 0
            )
            cash -= (
                filled @ execution
                + fees
                + abs(filled) @ m.mid[k] * m.costs.slippage_rate
            )
            if "impact_usd" in r:
                cash -= r.impact_usd.sum()
            held += filled
            wealth = (
                cash
                + sum(due.values())
                + held @ m.mid[k]
                - 100 * (m.contracts[k] @ m.option_mid[k])
                - origin
            )
            j = journal.loc[(method, str(day.date()))]
            np.testing.assert_allclose(
                [cash, sum(due.values()), wealth],
                m.net_notional
                * np.array(
                    [j.cash_pct / 100, j.receivable_pct / 100, j.wealth_bp / 10000]
                ),
                atol=1e-7,
                rtol=1e-11,
            )


def historical(folder, start="2021-01-04", n=100, subset=None):
    from us_market_data.us_long_validation import load, sized
    from us_bands.us_band_contract_2021 import repair_contract
    from us_bands.us_band_close_2021 import repair_quotes

    z, b = load(start, n, "preclose")
    flags = set(z.market_status.split("|")) - {"complete"}
    if any("quote_activity" in f for f in flags):
        assert all(r["use"] != "unresolved" for r in repair_quotes(z, b))
        flags -= {"stock_quote_activity", "etf_quote_activity"}
    if flags:
        assert flags <= {"contract_or_row", "stock_factor_change"}
        repair_contract(z, b)
        assert z.contract_recovery == "verified_standard_adjustment"
    z.block_unknown_capacity = not z.history_complete
    qty = next(v for name, v, _ in sized(z, b) if name == "oi_10pct")
    if subset is not None:
        from us_portfolios.us_nested_study import ranking
        from us_bands.us_band_traits import subpanel

        ix = np.sort(ranking(z.names)[:subset])
        z, qty, n = subpanel(z, ix), qty[ix], len(ix)
    return write_historical_bundle(folder, z, qty)


def write_historical_bundle(folder, z, qty):
    from us_joint_run import Account

    n = len(qty)
    m = Market(z, qty, existing_mark=True)
    opening = Account(m)
    folder.mkdir()
    s = sessions(m.dates, m.regular)
    s.to_csv(folder / "sessions.csv", index=False)
    opts = [str(x) for x in z.optionid]
    pd.DataFrame(
        dict(
            asset=m.assets,
            kind=["stock"] * n + ["etf"] * 2,
            option_id=opts + ["", ""],
            short_calls=np.r_[qty, 0, 0],
            opening_shares=opening.held,
            expiry=[v.date() for v in m.expiry] + ["", ""],
        )
    ).to_csv(folder / "positions.csv", index=False)
    cfg = dict(
        sources={
            "equities": "CRSP and TAQ via WRDS",
            "options": "OptionMetrics IvyDB via WRDS",
            "signals": "pre-cutoff stock midpoint and preceding available OptionMetrics Greeks",
        },
        opening_cash_usd=opening.cash,
    )
    (folder / "book.json").write_text(json.dumps(cfg, indent=2))
    hist = pd.concat(
        [
            z.history_returns.stack(future_stack=True).rename("total_return"),
            z.history_dollar_volume.stack(future_stack=True).rename("dollar_volume"),
        ],
        axis=1,
    )
    hist.index.names = ["date", "asset"]
    hist.to_csv(folder / "history.csv")
    columns = dict(
        cutoff_mid=m.preclose,
        close_bid=m.bid,
        close_ask=m.ask,
        close_mark=m.mid,
        can_fill=m.tradeable.astype(int),
        dollar_volume=np.column_stack([z.stock_dollar_volume, z.etf_dollar_volume]),
        total_return=np.column_stack([z.stock_returns, z.etf_returns]),
    )
    r, c = np.broadcast_arrays(*np.ogrid[: len(m.dates), : len(m.assets)])
    out = pd.DataFrame(
        {
            "date": m.dates[r.ravel()],
            "asset": np.asarray(m.assets)[c.ravel()],
            "option_id": np.asarray(opts + ["", ""])[c.ravel()],
        }
    )
    out["option_right"] = np.where(c.ravel() < n, "C", "")
    out["option_expiry"] = np.asarray([str(x.date()) for x in m.expiry] + ["", ""])[
        c.ravel()
    ]
    # Historical vendor release times are not in the archive; encode the study's
    # stated prior-close availability convention at the next decision boundary.
    next_cut = s.decision_at.shift(-1).fillna(s.close_at)
    out["close_greeks_known_at"] = pd.Series(next_cut.to_numpy()[r.ravel()]).where(
        c.ravel() < n
    )
    for name in ("deliverable_shares", "premium_multiplier"):
        out[name] = np.where(c.ravel() < n, 100, np.nan)
    out["terms_known_at"] = pd.Series(s.decision_at.to_numpy()[r.ravel()]).where(
        c.ravel() < n
    )
    for key, value in columns.items():
        out[key] = value.ravel()
    for key, value in dict(
        underlying_close=m.stock_close,
        strike=m.strikes,
        contract_factor=m.contracts / qty,
        option_bid=m.option_bid,
        option_ask=m.option_ask,
        close_delta=z.delta.where(z.delta.ge(0) & z.delta.le(1)).ffill(),
        cutoff_delta=z.signal_preclose.where(z.preclose_used),
        close_iv=m.iv,
        close_gamma=z.gamma.where(z.gamma.ge(0)),
    ).items():
        out[key] = np.column_stack([value, np.full((len(m.dates), 2), np.nan)]).ravel()
    # Preserve dated terms for the legacy cohorts with audited special cash or rounded splits.
    notices = [
        (v["optionid"], v["effective"], v["occ_memo"])
        for v in getattr(z, "special_cash_proofs", {}).values()
    ]
    if hasattr(z, "forward_split"):
        x = z.forward_split
        notices.append((x.optionid, x.effective, x.memo))
    for optionid, when, memo in notices:
        take = out.date.eq(pd.Timestamp(when)) & out.option_id.eq(str(optionid))
        assert take.sum() == 1
        out.loc[take, "strike_adjustment_source"] = f"OCC information memo {memo}"
    known = out.cutoff_delta.notna() | out.cutoff_mid.notna()
    out["signal_known_at"] = pd.Series(s.decision_at.to_numpy()[r.ravel()]).where(known)
    out.to_csv(folder / "tape.csv", index=False)
    z.distributions[z.distributions.ex_date.isin(m.dates[1:])].to_csv(
        folder / "dividends.csv", index=False
    )
    return m


def opening_inventory_check(path):
    """The same fixed calls and initial NAV with part of the opening hedge held in SPY."""
    m = historical(path, subset=75)
    from us_joint_run import Account

    initial = Account(m)
    positions = pd.read_csv(
        path / "positions.csv", dtype={"asset": str, "option_id": str}
    )
    cfg = json.loads((path / "book.json").read_text())
    carry = initial.held.copy()
    removed = np.floor(0.2 * carry[: m.n])
    carry[: m.n] -= removed
    spy = m.assets.index("SPY")
    carry[spy] += np.floor(removed @ m.mid[0, : m.n] / m.mid[0, spy])
    positions["opening_shares"] = carry.astype(int)
    positions.to_csv(path / "positions.csv", index=False)
    cfg["opening_cash_usd"] += (initial.held - carry) @ m.mid[0]
    (path / "book.json").write_text(json.dumps(cfg, indent=2))
    tables, summary = simulate(path)
    independent(path, tables)
    np.testing.assert_allclose(
        initial.origin, summary["opening_net_asset_value_usd"], atol=1e-7
    )
    print("75-name historical book, hypothetical opening SPY shares =", int(carry[spy]))
    print(
        tables["summary"]
        .query("method in ['daily','band02','joint']")[
            ["method", "net_gain_bp", "cost_saved_bp", "tickets", "etf_tickets"]
        ]
        .round(5)
        .to_string(index=False)
    )


def known_payment_check():
    from types import SimpleNamespace
    from us_joint_hedge import EquityCosts, Scenarios, interest_rate

    dates = pd.to_datetime(["2023-03-10", "2023-03-13", "2023-03-14"])
    paid = pd.Timestamp("2023-03-11")
    fees = EquityCosts(0, 0, 0, 0.365)
    tape = Scenarios(
        np.array([[10.0], [10.0]]),
        np.array([[8.0], [12.0]]),
        np.array([4.0, 7.0]),
        np.zeros(1),
        interest_rate(3, 0.365),
        interest_rate(1, 0.365),
        fees,
        dates,
    )
    account = SimpleNamespace(
        cash=-100.0,
        held=np.array([5.0]),
        payments={paid: 150.0},
        receivable=150.0,
        origin=96.0,
    )
    orders = np.array([[0.0], [10.0]])
    es, mean = tape.score(orders, account)
    # Saturday interest is 0.10, then 150 arrives. Future interest changes sign across orders.
    for j, q in enumerate(orders[:, 0]):
        cash = 49.9 - 10 * q
        terminal = (
            cash
            - max(0, -cash) * 0.001
            + (5 + q) * np.array([8.0, 12.0])
            - np.array([4.0, 7.0])
            - 96.0
        )
        np.testing.assert_allclose(
            [es[j], mean[j]], [-terminal.min(), terminal.mean()], atol=1e-10
        )


def main(real=False):
    known_payment_check()
    with TemporaryDirectory() as work:
        root = Path(work)
        book = root / "example"
        write_example(book)
        tables, _ = simulate(book)
        independent(book, tables)
        assert (
            len(tables["orders"]) == 6 * 77 * 10
            and tables["summary"].daily_rejected.min() > 0
        )
        base = tables["orders"].query("date==date.min()").copy()
        tape = pd.read_csv(book / "tape.csv", dtype={"asset": str, "option_id": str})
        original = tape.copy()
        first = tape.date.sort_values().unique()[1]
        mask = tape.date.eq(first)
        for key in (
            "close_bid",
            "close_ask",
            "close_mark",
            "underlying_close",
            "option_bid",
            "option_ask",
        ):
            tape.loc[mask, key] *= 1.17
        tape.loc[mask, "close_delta"] = 0.4
        tape.to_csv(book / "tape.csv", index=False)
        new = simulate(book)[0]["orders"].query("date==date.min()")
        np.testing.assert_equal(
            base.requested_shares.to_numpy(), new.requested_shares.to_numpy()
        )
        original.loc[original.date.eq(first), "signal_known_at"] = (
            first + "T16:01:00-05:00"
        )
        original.to_csv(book / "tape.csv", index=False)
        try:
            read_bundle(book)
        except ValueError as e:
            assert "after the order deadline" in str(e)
        else:
            raise AssertionError("future quote was accepted")
        if real:
            from delta_bands import DATA

            base = pd.read_csv(DATA / "us_band_recovery_2021_windows.csv.gz")
            for start, n in [
                ("2021-01-04", 100),
                ("2021-03-03", 100),
                ("2021-03-17", 50),
            ]:
                path = root / (start + str(n))
                m = historical(path, start, n)
                tables, _ = simulate(path)
                independent(path, tables)
                got = tables["summary"].set_index("method")
                ref = base.query("start==@start and names==@n").set_index("method")
                cols = [
                    "net_gain_bp",
                    "daily_pnl_bp",
                    "alt_pnl_bp",
                    "cost_saved_bp",
                    "tickets",
                    "rejected",
                ]
                np.testing.assert_allclose(
                    got.loc[ref.index, cols], ref[cols], rtol=0, atol=1e-7
                )
                from us_joint_run import replay

                old = replay(
                    m,
                    "preclose",
                    fallback=not m.has_history,
                    method_budgets={"daily": 0, "joint": 0},
                )[0].set_index("method")
                np.testing.assert_allclose(
                    got.loc[old.index, cols], old[cols], rtol=0, atol=1e-7
                )
                print("Reconciled WRDS book", start, n, "names")
            opening_inventory_check(root / "actual75")
        print(
            "Reconciled 75-name example, custom balances and charges, rejected orders, cutoff invariance and future-data rejection."
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--example",
        type=Path,
        help="write standalone synthetic input to a new directory",
    )
    p.add_argument(
        "--licensed",
        action="store_true",
        help="also match archived US source-panel books",
    )
    args = p.parse_args()
    if args.example:
        write_example(args.example)
    else:
        main(args.licensed)
