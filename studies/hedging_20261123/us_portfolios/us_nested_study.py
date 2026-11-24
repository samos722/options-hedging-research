"""Deterministic nested portfolios from the registered 2021 100-name book; offline replay."""

from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from split_policy import HERE
from us_band import decide
from us_bands.us_band_close_2021 import repair_quotes
from us_bands.us_band_contract_2021 import repair_contract
from us_bands.us_band_traits import subpanel
from us_portfolios.us_capacity_sizing import lots_for
from us_joint_hedge import Market
from us_joint_run import replay
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import load, raw, sized

SALT = "cms.us.nested.2021.v1|"
SIZES = (50, 75, 100)
RULES = ("parent_lots", "fixed_total_oi")
METHODS = ("daily", "band02")


def ranking(names):
    assert len(names) == len(set(names)) == 100
    return sorted(range(100), key=lambda i: (sha256(f"{SALT}{int(names[i])}".encode()).digest(), names[i]))


def signature(values):
    return sha256(",".join(str(int(x)) for x in values).encode()).hexdigest()


def accepted_parent(start, source_status):
    z, b = load(start, 100, "preclose")
    base = CACHE / "2021" / start
    src = json.loads((base / "preclose.json").read_text())
    check = json.loads((base / "preclose_checked.json").read_text())
    assert z.preclose_ready and z.etf_preclose_ready
    assert check["source_sha256"] == src["sha256"] and check["validated_rows"] == src["rows"]
    assert list(b.index) == z.names and z.market_status == source_status
    np.testing.assert_allclose(z.stock_close, z.om_stock_close, rtol=0, atol=0.01000001)
    flags = set(source_status.split("|")) - {"complete"}
    if flags & {"stock_quote_activity", "etf_quote_activity"}:
        proof = repair_quotes(z, b)
        assert proof and all(r["use"] != "unresolved" for r in proof)
        flags -= {"stock_quote_activity", "etf_quote_activity"}
    unresolved = set()
    if flags:
        assert flags <= {"contract_or_row", "stock_factor_change"}
        repair_contract(z, b)
        if z.contract_recovery != "verified_standard_adjustment":
            assert (
                start == "2021-07-26" and z.contract_recovery == "ge_fractional_common_stock_cash_unverified"
            )
            unresolved.add(12060)
    return z, b, unresolved


def check_ge_absent(child, listing):
    """Prove original fixed clauses and invariant share factors for every remaining name."""
    assert 12060 not in child.names
    _, _, options, _, _, market, _ = raw(child.start)
    days = child.dates.strftime("%Y-%m-%d")
    fixed = listing.loc[child.names].set_index("optionid")
    o = options.loc[options.optionid.isin(fixed.index)].copy()
    assert (
        len(o) == len(days) * len(fixed)
        and o.date.isin(days).all()
        and not o.duplicated(["date", "optionid"]).any()
    )
    assert o.cp_flag.eq("C").all() and o.contract_size.eq(100).all() and o.ss_flag.astype(int).eq(0).all()
    for field in ("secid", "exdate", "strike_price"):
        assert o[field].eq(o.optionid.map(fixed[field])).all()
    ids = child.names + list(child.etf_permno)
    assets = market.loc[market.permno.isin(ids) & market.date.isin(days)]
    assert len(assets) == len(days) * len(ids)
    assert assets.groupby("permno").dlycumfacpr.nunique().eq(1).all() and assets.dlycumfacpr.gt(0).all()
    assert child.option_bid.ge(0).all().all() and child.option_ask.gt(0).all().all()
    assert child.option_ask.ge(child.option_bid).all().all()


def exposures(m, trace):
    orders = {(k, method): order for k, method, order in trace}
    initial = np.floor(100 * m.contracts[0] * m.signals["prior"][0] + 0.5)
    h = {method: initial.copy() for method in METHODS}
    absolute, net, residuals = [], [], {method: [] for method in METHODS}
    for k in range(1, len(m.dates)):
        spot, target, _, _, _ = m.context(k, "preclose")
        for method in METHODS:
            order = orders[k, method]
            assert not order[m.n :].any()
            h[method] *= m.splits[k, : m.n]
            h[method] += np.where(m.tradeable[k, : m.n], order[: m.n], 0.0)
            residuals[method].append(abs(h[method] - target) @ m.mid[k, : m.n] / m.net_notional * 1e4)
        diff = (h["band02"] - h["daily"]) * m.mid[k, : m.n] / m.net_notional * 1e4
        absolute.append(np.abs(diff).sum())
        net.append(diff.sum())
    return dict(
        mean_gross_gap_bp=np.mean(absolute),
        max_gross_gap_bp=max(absolute),
        mean_signed_gap_bp=np.mean(net),
        mean_abs_signed_gap_bp=np.mean(np.abs(net)),
        mean_daily_target_residual_bp=np.mean(residuals["daily"]),
        mean_band_target_residual_bp=np.mean(residuals["band02"]),
    )


def main():
    calendar = (
        pd.read_csv(HERE / "us_long_2021_preclose_coverage.csv").query("names==100").sort_values("start")
    )
    assert len(calendar) == 25 and calendar.start.is_unique
    old = (
        pd.read_csv(DATA / "us_band_recovery_2021_windows.csv.gz")
        .query("names==100 and method in @METHODS")
        .set_index(["start", "method"])
    )
    records, cases = [], []
    for row in calendar.itertuples():
        start = row.start
        z, b, unresolved = accepted_parent(start, row.status)
        order = ranking(z.names)
        parent = next(x[1] for x in sized(z, b) if x[0] == "oi_10pct")
        assert parent is not None
        for names in SIZES:
            indices = np.sort(order[:names]).astype(int)
            zz = subpanel(z, indices)
            zz.history_complete = bool(zz.history_returns.notna().all().all())
            zz.block_unknown_capacity = not zz.history_complete
            ids = zz.names
            missing = unresolved.intersection(ids)
            if unresolved and not missing:
                check_ge_absent(zz, b)
            unit = 100 * z.stock_mid.iloc[0].to_numpy()[indices]
            interest = b.prior_oi.loc[ids].to_numpy()
            cap = np.floor(0.1 * interest)
            ranksig = signature([z.names[i] for i in order[:names]])
            for rule in RULES:
                lots, alloc = (
                    (parent[indices], "formed") if rule == "parent_lots" else lots_for(unit, interest, 0.1)
                )
                meta = dict(start=start, terminal=row.terminal, names=names, rule=rule)
                case = dict(
                    **meta,
                    membership_sha256=ranksig,
                    capacity_status=alloc,
                    unresolved_ticker="GE" if missing else "",
                    history_complete=zz.history_complete,
                    one_lot_total_usd=unit.sum(),
                    all_caps_total_usd=unit @ cap,
                )
                if lots is not None:
                    nominal = float(unit @ lots)
                    weights = unit * lots / nominal
                    assert (lots >= 1).all() and (lots <= cap).all() and np.all(lots == np.rint(lots))
                    if names == 100:
                        np.testing.assert_equal(lots, parent)
                    case.update(
                        nominal_usd=nominal,
                        contract_count=int(lots.sum()),
                        effective_names=1 / (weights @ weights),
                        max_weight_pct=100 * weights.max(),
                        top5_weight_pct=100 * np.sort(weights)[-5:].sum(),
                        cap_names=int((lots == cap).sum()),
                        contract_sha256=signature(lots),
                    )
                status = alloc if lots is None else ("ge_holder_fractional_cash" if missing else "complete")
                cases.append(case | dict(status=status))
                if status != "complete":
                    continue
                m = Market(zz, lots, existing_mark=True)
                w, _, trace = replay(
                    m,
                    "preclose",
                    debug=True,
                    fallback=not m.has_history,
                    method_budgets=dict.fromkeys(METHODS, 0),
                    session_rules={"band02": partial(decide, width=0.02)},
                )
                pair = w.set_index("method")
                daily, band = pair.loc["daily"], pair.loc["band02"]
                assert band.etf_tickets == 0 and daily.etf_tickets == 0
                np.testing.assert_allclose(
                    band.net_gain_bp, band.gross_holding_gain_bp + band.cost_saved_bp, rtol=0, atol=2e-8
                )
                if names == 100:
                    cols = [
                        "alt_pnl_bp",
                        "net_gain_bp",
                        "cost_saved_bp",
                        "gross_holding_gain_bp",
                        "tickets",
                        "rejected",
                        "commission_bp",
                        "slippage_bp",
                        "equity_spread_bp",
                        "funding_bp",
                    ]
                    prior = old.loc[start].loc[list(METHODS)]
                    np.testing.assert_allclose(pair.loc[list(METHODS), cols], prior[cols], rtol=0, atol=3e-8)
                line = dict(
                    **meta,
                    nominal_usd=nominal,
                    daily_loss_bp=-daily.alt_pnl_bp,
                    alt_loss_bp=-band.alt_pnl_bp,
                    net_gain_bp=band.net_gain_bp,
                    holding_gain_bp=band.gross_holding_gain_bp,
                    cost_saved_bp=band.cost_saved_bp,
                    daily_tickets=int(daily.tickets),
                    band_tickets=int(band.tickets),
                    daily_rejected=int(daily.rejected),
                    band_rejected=int(band.rejected),
                    daily_cost_bp=sum(
                        daily[f + "_bp"] for f in ("equity_spread", "commission", "slippage", "funding")
                    ),
                    band_cost_bp=sum(
                        band[f + "_bp"] for f in ("equity_spread", "commission", "slippage", "funding")
                    ),
                    **{
                        f + "_saved_bp": band[f + "_saved_bp"]
                        for f in ("equity_spread", "commission", "slippage", "funding")
                    },
                )
                records.append(line | exposures(m, trace))
    cov, windows = pd.DataFrame(cases), pd.DataFrame(records)
    keys = ["start", "names", "rule"]
    assert len(cov) == 150 and not cov.duplicated(keys).any() and not windows.duplicated(keys).any()
    assert len(windows) == cov.status.eq("complete").sum()
    for _, g in windows.query("names==100").groupby("start"):
        assert len(g) == 2
        cols = g.select_dtypes("number").columns
        np.testing.assert_allclose(
            g.iloc[0][cols].astype(float), g.iloc[1][cols].astype(float), rtol=0, atol=0
        )
    cov.to_csv(DATA / "us_nested_coverage.csv", index=False)
    windows.to_csv(DATA / "us_nested_windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    with patch("us_option_pilot.connect", side_effect=RuntimeError("No cached copy for this request")):
        main()
