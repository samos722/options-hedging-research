"""Replay an externally supplied fixed US short-call book from its actual opening balance sheet."""

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from us_band import WIDTHS, decide
from us_bands.us_guard_study import risks
from us_portfolios.us_industry_impact import price_orders
from us_joint_hedge import EquityCosts, Market, OpeningAccount
from us_joint_run import Account, replay


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dates(values):
    result = pd.to_datetime(values, format="%Y-%m-%d", errors="raise")
    require(
        result.notna().all() and result.dt.tz is None,
        "expected populated local session dates",
    )
    return result


def timestamps(values):
    # A naive time cannot distinguish Eastern close from a UTC source timestamp.
    require(
        values.str.fullmatch(r".*(Z|[+-]\d\d:\d\d)").fillna(False).all(),
        "timestamps need a UTC offset",
    )
    return pd.to_datetime(values, format="ISO8601", utc=True).dt.tz_convert(
        "America/New_York"
    )


def read_bundle(folder, *, center_band=False):
    folder = Path(folder)
    config = json.loads((folder / "book.json").read_text())
    require(
        all(
            isinstance(config["sources"].get(k), str) and config["sources"][k].strip()
            for k in ("equities", "options", "signals")
        ),
        "identify the source of prices, option marks and signals",
    )
    meta = pd.read_csv(
        folder / "positions.csv",
        dtype={"asset": str, "option_id": str},
        keep_default_na=False,
    )
    require(
        meta.asset.is_unique and meta.asset.str.strip().ne("").all(),
        "asset identifiers must be unique and populated",
    )
    require(meta.kind.isin(["stock", "etf"]).all(), "unknown asset kind")
    stocks = meta[meta.kind.eq("stock")].set_index("asset")
    funds = meta[meta.kind.eq("etf")].set_index("asset")
    require(
        50 <= len(stocks) <= 100
        and (len(funds) <= 2 if center_band else len(funds) == 2),
        "expected 50–100 stocks and up to two ETFs in center-band mode, or two ETFs for the joint strategies",
    )
    require(
        stocks.option_id.ne("").all()
        and stocks.option_id.is_unique
        and funds.option_id.eq("").all(),
        "one fixed call series per stock and no option position on the hedge ETFs",
    )
    names, etfs = list(stocks.index), list(funds.index)
    assets = names + etfs
    lots = pd.to_numeric(stocks.short_calls).to_numpy(float)
    require(
        np.isfinite(lots).all()
        and (lots >= 1).all()
        and np.equal(lots, np.floor(lots)).all(),
        "short_calls must specify positive integer contract counts",
    )
    require(
        pd.to_numeric(funds.short_calls).eq(0).all(), "ETF short_calls must equal zero"
    )
    held = pd.to_numeric(
        meta.set_index("asset").loc[assets, "opening_shares"]
    ).to_numpy(float)
    pending = tuple(
        (pd.Timestamp(a["pay_date"]), float(a["usd"]))
        for a in config.get("opening_receivables", [])
    )
    require(
        all(d.tz is None and d == d.normalize() for d, _ in pending),
        "use local dates for opening receivables",
    )
    opening = OpeningAccount(float(config["opening_cash_usd"]), tuple(held), pending)
    costs = EquityCosts(**config.get("equity_costs", {}))
    allowance = float(config.get("joint_es_allowance_bp", 0))
    require(
        np.isfinite(allowance) and allowance >= 0,
        "joint ES allowance must be finite and nonnegative",
    )

    sessions = pd.read_csv(folder / "sessions.csv")
    sessions["date"] = dates(sessions.date)
    sessions["decision_at"] = timestamps(sessions.decision_at)
    sessions["close_at"] = timestamps(sessions.close_at)
    sessions = sessions.set_index("date")
    days = sessions.index
    require(
        len(days) >= 2 and days.is_unique and days.is_monotonic_increasing,
        "supply ordered unique sessions",
    )
    require(sessions.clock.isin(["preclose", "prior"]).all(), "unknown decision clock")
    for key in ("decision_at", "close_at"):
        require(
            (sessions[key].dt.tz_localize(None).dt.normalize() == days).all(),
            f"{key} has wrong NY date",
        )
    require(
        (sessions.decision_at < sessions.close_at).all(),
        "order cutoff must precede the simulated close",
    )
    expiry = dates(stocks.expiry)
    require((expiry > days[-1]).all(), "each option must survive the marked window")

    def grid(filename, expected=None):
        frame = pd.read_csv(
            folder / filename,
            dtype={"asset": str, "option_id": str},
            keep_default_na=False,
            na_values=[""],
        )
        frame["date"] = dates(frame.date)
        frame = frame.set_index(["date", "asset"])
        calendar = (
            frame.index.get_level_values("date").unique().sort_values()
            if expected is None
            else expected
        )
        index = pd.MultiIndex.from_product([calendar, assets], names=["date", "asset"])
        require(
            frame.index.is_unique
            and len(frame) == len(index)
            and index.isin(frame.index).all(),
            f"{filename} requires one row for each date and asset",
        )
        return frame.reindex(index)

    history = grid("history.csv")
    hdates = history.index.get_level_values("date").unique()
    require(
        len(hdates) == 120 and hdates[-1] == days[0],
        "120 history sessions must end on the opening date",
    )
    tape = grid("tape.csv", days)
    source = tape.index.get_level_values("asset").map(stocks.option_id)
    require(
        np.array_equal(
            tape.option_id.fillna("").to_numpy(), source.fillna("").to_numpy()
        ),
        "option identity changed",
    )
    stock_rows = tape.loc[source.notna()]
    underlying = stock_rows.index.get_level_values("asset")
    require(
        stock_rows.option_right.eq("C").all()
        and stock_rows.premium_multiplier.eq(100).all()
        and stock_rows.deliverable_shares.eq(100).all()
        and np.array_equal(
            stock_rows.option_expiry.to_numpy(),
            underlying.map(stocks.expiry).to_numpy(),
        ),
        "the replay needs unchanged call identity and expiry, a 100-dollar quotation multiplier and 100-share deliverables",
    )
    require(
        tape.loc[~source.notna(), "cutoff_delta"].isna().all(),
        "ETF delta must be empty",
    )
    ed = stock_rows.index.get_level_values("date")
    deadline = sessions.decision_at.copy()
    deadline.iloc[0] = sessions.close_at.iloc[0]
    require(
        np.all(
            timestamps(stock_rows.terms_known_at).array <= deadline.reindex(ed).array
        ),
        "contract terms were unavailable at the decision cutoff",
    )
    available = timestamps(stock_rows.close_greeks_known_at)
    settlement = sessions.close_at.reindex(ed).array
    require(
        np.all(available.array >= settlement),
        "the closing Greek predates its closing observation",
    )
    earlier = ed != days[-1]
    next_cut = sessions.decision_at.shift(-1).reindex(ed[earlier]).array
    require(
        np.all(available.array[earlier] <= next_cut),
        "a closing Greek arrived after the next order cutoff",
    )
    supplied = tape.cutoff_mid.notna() | tape.cutoff_delta.notna()
    known = tape.signal_known_at.notna()
    require(
        supplied.equals(known),
        "each supplied cutoff observation must have an availability timestamp",
    )
    if known.any():
        latest = timestamps(tape.loc[known, "signal_known_at"])
        day = latest.index.get_level_values("date")
        cutoff = sessions.decision_at.reindex(day).array
        require(
            np.all(latest.array <= cutoff),
            "cutoff inputs include information from after the order deadline",
        )

    def wide(frame, key, columns=assets, *, minimum=None, missing=False):
        table = (
            pd.to_numeric(frame[key], errors="raise")
            .unstack("asset")
            .loc[:, columns]
            .astype(float)
        )
        values = table.to_numpy()
        good = np.isfinite(values)
        require((good | (missing & np.isnan(values))).all(), f"invalid {key}")
        if minimum is not None:
            require((values[good] >= minimum).all(), f"{key} below {minimum}")
        return table

    bid, ask = (
        wide(tape, k, minimum=0, missing=True) for k in ("close_bid", "close_ask")
    )
    mark = wide(tape, "close_mark", minimum=0)
    flag = wide(tape, "can_fill")
    require(flag.isin([0, 1]).all().all(), "can_fill must be 0 or 1")
    tradeable = flag.astype(bool)
    require(
        (mark.gt(0) & ((ask.ge(bid) & bid.gt(0)) | ~tradeable)).all().all(),
        "invalid closing book",
    )
    require(
        np.allclose(
            mark[tradeable].stack(),
            ((bid + ask) / 2)[tradeable].stack(),
            rtol=1e-10,
            atol=1e-8,
        ),
        "tradable close marks must match the midpoint",
    )
    # Blocked rows are valuation-only. The engine masks fills and carries the last tradable spread.
    bid, ask = bid.where(tradeable, mark), ask.where(tradeable, mark)
    half = ((ask - bid) / (2 * mark)).where(tradeable).ffill()
    require(half.notna().all().all(), "an opening spread is needed on every instrument")
    spot = wide(tape, "cutoff_mid", minimum=0, missing=True)
    require(~(spot == 0).any().any(), "cutoff spot must be positive when supplied")
    close_delta = wide(tape, "close_delta", names)
    cutoff_delta = wide(tape, "cutoff_delta", names, missing=True)
    lag = close_delta.shift()
    lag.iloc[0] = close_delta.iloc[0]
    signal = cutoff_delta.fillna(lag)
    require(
        ((close_delta >= 0) & (close_delta <= 1) & (signal >= 0) & (signal <= 1))
        .all()
        .all(),
        "delta outside [0,1]",
    )
    option_bid, option_ask = (
        wide(tape, k, names, minimum=0) for k in ("option_bid", "option_ask")
    )
    require(
        (option_ask.ge(option_bid) & option_ask.gt(0)).all().all(),
        "invalid listed call quotes",
    )
    strikes = wide(tape, "strike", names, minimum=0)
    factor = wide(tape, "contract_factor", names, minimum=1)
    ratio = factor.div(factor.shift()).iloc[1:]
    require(
        factor.iloc[0].eq(1).all()
        and np.equal(ratio, np.rint(ratio)).all().all()
        and (ratio >= 1).all().all(),
        "only standard contracts and verified integer forward splits are supported",
    )
    require(strikes.gt(0).all().all(), "strike must be positive")
    iv = wide(tape, "close_iv", names)
    require((iv > 0).all().all(), "close IV must be positive")
    close = wide(tape, "underlying_close", names, minimum=0)
    require(close.gt(0).all().all(), "closing underlying prices must be positive")
    hret = wide(history, "total_return", missing=True)
    hvol = wide(history, "dollar_volume", minimum=0, missing=True)
    returns = wide(tape, "total_return", missing=True)
    dollars = wide(tape, "dollar_volume", minimum=0, missing=True)
    require(
        np.allclose(hret.iloc[-1], returns.iloc[0], equal_nan=True)
        and np.allclose(hvol.iloc[-1], dollars.iloc[0], equal_nan=True),
        "history and tape disagree on opening date",
    )
    require(
        not hret.lt(-1).any().any() and not returns.lt(-1).any().any(),
        "invalid simple return",
    )

    payments = pd.DataFrame(columns=["ex_date", "pay_date", "asset", "amount"])
    if (folder / "dividends.csv").exists():
        payments = pd.read_csv(folder / "dividends.csv", dtype={"asset": str})
        for key in ("ex_date", "pay_date"):
            payments[key] = dates(payments[key])
        require(
            payments.asset.isin(assets).all()
            and payments.ex_date.isin(days[1:]).all()
            and payments.pay_date.ge(payments.ex_date).all()
            and np.isfinite(payments.amount).all()
            and payments.amount.ge(0).all(),
            "invalid ex-date, payment date, asset or cash distribution",
        )
    # Use the actual listed strikes. Only an identified event can relax economic equivalence.
    previous = strikes.shift().iloc[1:]
    changed = ~np.isclose(strikes.iloc[1:] * ratio, previous, rtol=1e-10, atol=1e-8)
    for k, j in np.argwhere(changed):
        day, name = previous.index[k], names[j]
        row = stock_rows.loc[(day, name)]
        label = row.get("strike_adjustment_source")
        require(
            isinstance(label, str) and bool(label.strip()),
            "strike or deliverable adjustment requires an explicit corporate-action adapter or identified listed strike notice",
        )
        before, after, multiple = (
            previous.iat[k, j],
            strikes.at[day, name],
            ratio.iat[k, j],
        )
        if multiple > 1:
            require(
                abs(after - before / multiple) <= 0.005000001
                and abs(100 * after - round(100 * after)) < 1e-8,
                "listed split strike differs from cent-rounded prior strike",
            )
        else:
            matches = payments[payments.asset.eq(name) & payments.ex_date.eq(day)]
            kind = matches.get("distype", pd.Series(index=matches.index, dtype=str))
            require(
                before > after
                and np.isclose(
                    matches.loc[kind.eq("SD"), "amount"].astype(float),
                    before - after,
                    rtol=0,
                    atol=1e-8,
                ).sum()
                == 1,
                "a cash-adjusted strike must match an identified special cash distribution",
            )
    z = SimpleNamespace(
        optionid=stocks.option_id,
        names=names,
        funds=etfs,
        dates=days,
        expiry=expiry,
        strike=strikes.iloc[0],
        strike_path=strikes,
        contract_counts=factor,
        option_bid=option_bid,
        option_ask=option_ask,
        stock_bid=bid[names],
        stock_ask=ask[names],
        etf_bid=bid[etfs],
        etf_ask=ask[etfs],
        stock_close=close,
        iv=iv,
        signal_lag=lag,
        signal_preclose=signal,
        stock_preclose_mid=spot[names],
        etf_preclose_mid=spot[etfs],
        regular_session=sessions.clock.eq("preclose"),
        history_returns=hret,
        history_dollar_volume=hvol,
        stock_dollar_volume=dollars[names],
        etf_dollar_volume=dollars[etfs],
        stock_returns=returns[names],
        etf_returns=returns[etfs],
        tradeable=tradeable,
        crossed_marks=mark,
        half_forecast=half,
        block_unknown_capacity=True,
        distributions=payments,
    )
    if "close_gamma" in tape.columns:
        z.gamma = wide(tape, "close_gamma", names, minimum=0, missing=True)
    z.terms_announced = (
        timestamps(stock_rows.terms_known_at)
        .dt.tz_localize(None)
        .dt.normalize()
        .unstack("asset")[names]
    )
    market = Market(
        z,
        lots,
        existing_mark=True,
        opening=opening,
        costs=costs,
        max_adv_fraction=float(config.get("max_adv_fraction", 0.01)),
    )
    return market, z, sessions, config, allowance


def reset_market(m, z, config):
    from collections import defaultdict
    from us_reset import ResetMarket

    require(
        hasattr(z, "gamma"),
        "reset-depth replay needs close_gamma, with missing observations left blank",
    )
    cash, changes = defaultdict(list), defaultdict(list)
    if "declared_date" in z.distributions:
        observed = z.distributions.dropna(subset=["declared_date"]).copy()
        observed["declared_date"] = dates(observed.declared_date)
        for row in observed.itertuples():
            if row.declared_date < row.ex_date:
                cash[row.ex_date].append(
                    (
                        row.declared_date,
                        m.assets.index(row.asset),
                        row.pay_date,
                        row.amount,
                    )
                )
    factor = z.contract_counts
    adjusted = factor.ne(factor.shift()) | z.strike_path.ne(z.strike_path.shift())
    for day, changed in adjusted.iloc[1:].iterrows():
        for name in factor.columns[changed]:
            changes[day].append(z.terms_announced.at[day, name])
    return ResetMarket(
        z,
        m.contracts[0],
        cash,
        changes,
        eta=float(config.get("impact_coefficient", 0.2)),
        costs=m.costs,
        opening=m.opening,
        max_adv_fraction=m.max_adv_fraction,
    )


def endpoint_valuations(m, summary):
    """Revalue the fixed option liability at both closes after all trades are final."""
    spreads = 0.5 * (m.option_ask[[0, -1]] - m.option_bid[[0, -1]])
    opening, terminal = 100 * (m.contracts[[0, -1]] * spreads).sum(axis=1)
    conventions = {
        "mid": 0.0,
        "terminal_bid": -terminal,
        "terminal_ask": terminal,
        "both_bid": opening - terminal,
        "both_ask": terminal - opening,
    }
    rows = []
    for convention, loss_shift_usd in conventions.items():
        shift = loss_shift_usd / m.net_notional * 10000
        rows.append(
            pd.DataFrame(
                dict(
                    start=m.dates[0].date().isoformat(),
                    terminal=m.dates[-1].date().isoformat(),
                    method=summary.method,
                    convention=convention,
                    common_shift_bp=shift,
                    daily_loss_bp=-summary.daily_pnl_bp + shift,
                    alt_loss_bp=-summary.alt_pnl_bp + shift,
                    net_gain_bp=summary.net_gain_bp,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def simulate(
    folder,
    *,
    reset_depths=False,
    center_band=False,
    renewal_bands=False,
    daily_clock_bands=False,
    persistent_etf=None,
    tail_etf=None,
    directional_bands=False,
    valuation_check=False,
):
    require(
        sum(
            (
                reset_depths,
                center_band,
                renewal_bands,
                daily_clock_bands,
                persistent_etf is not None,
                tail_etf is not None,
                directional_bands,
            )
        )
        <= 1,
        "choose one replay mode",
    )
    stock_mode = (
        center_band
        or renewal_bands
        or daily_clock_bands
        or persistent_etf is not None
        or tail_etf is not None
        or directional_bands
    )
    m, z, sessions, config, allowance = read_bundle(folder, center_band=stock_mode)
    if stock_mode:
        from us_tail_fee import StockExecutionMarket

        m = StockExecutionMarket(
            z,
            m.contracts[0],
            eta=float(config.get("impact_coefficient", 0.2)),
            costs=m.costs,
            opening=m.opening,
            max_adv_fraction=m.max_adv_fraction,
        )
        methods = dict(daily=0, band02=0)
        rules = {"band02": partial(decide, width=0.02)}
        if renewal_bands or daily_clock_bands:
            from us_risk.us_renewal import RenewalPolicy

            policy = RenewalPolicy(
                getattr(z, "gamma", np.full(m.contracts.shape, np.nan))
            )
            methods["renew_four"] = 0
            rules["renew_four"] = partial(policy.order, tag="four", uniform=False)
            if daily_clock_bands:
                from us_risk.us_discrete_width import DiscretePolicy, TAGS

                daily_policy = DiscretePolicy(policy.gamma)
                for tag in TAGS:
                    methods["grid_" + tag] = 0
                    rules["grid_" + tag] = partial(daily_policy.order, tag=tag)
        if persistent_etf is not None:
            from us_portfolios.us_persistent_etf import make_rules

            rules = make_rules(m, persistent_etf)
            methods = dict.fromkeys(["daily", *rules], 0)
        if tail_etf is not None:
            from us_portfolios.us_fund_tail import TailPolicy

            iv_file = Path(folder) / "market_iv.csv"
            iv = pd.read_csv(iv_file)
            iv_dates = pd.DatetimeIndex(dates(iv.date))
            expected = pd.DatetimeIndex(z.history_returns.index)
            require(
                len(iv) == 121
                and iv_dates.is_unique
                and iv_dates.is_monotonic_increasing
                and iv_dates[1:].equals(expected),
                "market_iv.csv needs the prior close and all 120 history dates in order",
            )
            available = timestamps(iv.known_at)
            require(
                (available <= sessions.decision_at.iloc[1]).all()
                and (available.dt.tz_localize(None).dt.normalize() >= iv_dates).all(),
                "market IV timestamps must follow their observed date and precede the first decision",
            )
            level = pd.to_numeric(iv.close)
            require(
                (level.dropna() > 0).all() and np.isfinite(level.dropna()).all(),
                "positive finite IV levels required",
            )
            tail_policy = TailPolicy(
                m,
                tail_etf,
                np.log(level).diff().iloc[1:].to_numpy(),
                iv_loading=float(config.get("market_iv_loading", 1.0)),
            )
            rules = tail_policy.rules()
            rules["band02_etf"] = rules.pop("band02_spy")
            methods = dict.fromkeys(["daily", *rules], 0)
        if directional_bands:
            from us_bands.us_directional_bands import rules as directional_rules

            rules = directional_rules()
            methods = dict.fromkeys(["daily", *rules], 0)
        rejoin = ()
    elif reset_depths:
        from us_reset import BUDGETS, OPTIMIZED, choose, rules as depth_rules

        m = reset_market(m, z, config)
        methods = dict(BUDGETS)
        rules = depth_rules()
        if allowance not in (0, 5, 10, 25):
            methods["reset_custom"] = allowance
            rules["reset_custom"] = partial(choose, allowance=allowance, etfs=True)
        rejoin = (*OPTIMIZED, "reset_custom")
    else:
        methods = dict(
            daily=0, alternate=0, **dict.fromkeys(WIDTHS, 0), joint=allowance
        )
        rules = {key: partial(decide, width=value) for key, value in WIDTHS.items()}
        rejoin = ()
    out, journal, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=stock_mode or not m.has_history,
        method_budgets=methods,
        session_rules=rules,
        rejoin_methods=rejoin,
    )
    out = out.merge(risks(m, journal, trace), on="method", validate="one_to_one")
    tables = dict(summary=out, sessions=journal)
    if renewal_bands or daily_clock_bands:
        tables["renewal_widths"] = pd.DataFrame(policy.features)
    if daily_clock_bands:
        tables["daily_clock_widths"] = pd.DataFrame(daily_policy.features)
    if valuation_check or directional_bands:
        tables["option_valuations"] = endpoint_valuations(m, out)
    impact_in_account = reset_depths or stock_mode
    if not impact_in_account:
        tables["impact"] = price_orders(
            m, z, out, {(k, method): q for k, method, q in trace}
        )
    initial = Account(m)
    h = {method: initial.held.copy() for method in methods}
    rows = []
    fund_count = len(z.funds)
    for k, method, order in trace:
        h[method] *= m.splits[k]
        filled = np.where(m.tradeable[k], order, 0)
        before = h[method].copy()
        h[method] += filled
        ns = sessions.iloc[k]
        _, target, limit, _, live = m.context(k, "preclose")
        signal = m.signals["preclose" if live else "prior"][k]
        qty = abs(filled)
        rows.append(
            pd.DataFrame(
                dict(
                    date=ns.name,
                    decision_at=ns.decision_at.isoformat(),
                    close_at=ns.close_at.isoformat(),
                    clock=ns.clock,
                    method=method,
                    asset=m.assets,
                    kind=["stock"] * m.n + ["etf"] * fund_count,
                    option_id=[*z.optionid, *([""] * fund_count)],
                    option_delta=np.r_[signal, np.full(fund_count, np.nan)],
                    daily_target_shares=np.r_[target, np.zeros(fund_count)],
                    capacity_shares=limit,
                    fill_price_ex_slippage=np.where(
                        filled > 0, m.ask[k], np.where(filled < 0, m.bid[k], np.nan)
                    ),
                    close_mark=m.mid[k],
                    shares_before=before,
                    requested_shares=order,
                    filled_shares=filled,
                    shares_after=h[method],
                    can_fill=m.tradeable[k],
                    commission_usd=np.maximum(
                        m.costs.minimum * (qty > 0), m.costs.per_share * qty
                    ),
                    spread_usd=qty * (m.ask[k] - m.bid[k]) / 2,
                    slippage_usd=qty * m.mid[k] * m.costs.slippage_rate,
                )
            )
        )
        if impact_in_account:
            from us_tail_fee import impact

            rows[-1]["impact_usd"] = impact(
                filled, m.mid[k], m.sigma[k], m.adv[k - 1], m.eta
            )
    orders = pd.concat(rows, ignore_index=True)
    for r in out.itertuples():
        filled = orders[orders.method.eq(r.method)]
        for key in (
            ("commission", "spread", "slippage", "impact")
            if impact_in_account
            else ("commission", "spread", "slippage")
        ):
            measured = filled[key + "_usd"].sum() / r.nominal_usd * 10000
            np.testing.assert_allclose(
                measured,
                getattr(r, ("equity_spread" if key == "spread" else key) + "_bp"),
                atol=1e-8,
            )
    recap = dict(
        names=m.n,
        dates=len(m.dates),
        risk_history_complete=bool(m.has_history),
        initial_stock_notional=m.net_notional,
        opening_net_asset_value_usd=initial.origin,
        max_adv_fraction=m.max_adv_fraction,
        opening_cash_usd=initial.cash,
        opening_receivable_usd=initial.receivable,
        joint_es_allowance_bp=allowance,
        equity_costs=asdict(m.costs),
        sources=config["sources"],
    )
    if tail_etf is not None:
        recap.update(
            tail_etf=tail_etf,
            market_iv_loading=tail_policy.loading,
            market_iv_complete=tail_policy.has_vix,
            impact_coefficient=m.eta,
        )
    if persistent_etf is not None:
        recap.update(
            persistent_etf=persistent_etf, risk_weight=0.25, impact_coefficient=m.eta
        )
    if directional_bands:
        recap.update(directional_bands=True, impact_coefficient=m.eta)
    if center_band:
        recap.update(center_band=True, delta_width=0.02, impact_coefficient=m.eta)
    if renewal_bands or daily_clock_bands:
        recap.update(
            renewal_risk_multiple=4,
            comparison_delta_width=0.02,
            impact_coefficient=m.eta,
        )
    if daily_clock_bands:
        recap["daily_clock_bands"] = True
    if reset_depths:
        recap.update(
            impact_coefficient=m.eta,
            depth_replay=True,
            dated_cash_rows=sum(map(len, m.dated_cash.values())),
            booked_cash_rows=len(z.distributions),
        )
    return tables | {"orders": orders}, recap


def export(
    folder,
    destination,
    *,
    reset_depths=False,
    center_band=False,
    renewal_bands=False,
    daily_clock_bands=False,
    persistent_etf=None,
    tail_etf=None,
    directional_bands=False,
    valuation_check=False,
):
    tables, recap = simulate(
        folder,
        reset_depths=reset_depths,
        center_band=center_band,
        renewal_bands=renewal_bands,
        daily_clock_bands=daily_clock_bands,
        persistent_etf=persistent_etf,
        tail_etf=tail_etf,
        directional_bands=directional_bands,
        valuation_check=valuation_check,
    )
    dest = Path(destination)
    require(not dest.exists(), "choose a new output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        out = Path(staging) / "completed"
        out.mkdir()
        for key, table in tables.items():
            table.to_csv(out / (key + ".csv"), index=False)
        (out / "run.json").write_text(
            json.dumps(recap, indent=2, ensure_ascii=False) + "\n"
        )
        os.rename(out, dest)
    return tables["summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("book", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--valuation-check",
        action="store_true",
        help="report whole-book losses at five opening and terminal bid/ask conventions",
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--directional-bands",
        action="store_true",
        help="replay symmetric and mirrored stock bands with paired endpoint valuations",
    )
    group.add_argument(
        "--tail-etf",
        metavar="ASSET",
        help="compare the named ETF with and without a whole-book tail test; reads market_iv.csv",
    )
    group.add_argument(
        "--persistent-etf",
        metavar="ASSET",
        help="compare paired symmetric and asymmetric stock bands with and without a named ETF",
    )
    group.add_argument(
        "--center-band",
        action="store_true",
        help="compare daily and 0.02 center-band inventories with complete execution costs",
    )
    group.add_argument(
        "--renewal-bands",
        action="store_true",
        help="compare daily, fixed 0.02 and the research band based on prior gamma and ticket costs",
    )
    group.add_argument(
        "--daily-clock-bands",
        action="store_true",
        help="compare daily, fixed and individual bands with one trading opportunity per session",
    )
    group.add_argument(
        "--reset-depths",
        action="store_true",
        help="run the registered integer reset policies with impact in the account",
    )
    args = ap.parse_args()
    print(
        export(
            args.book,
            args.output,
            reset_depths=args.reset_depths,
            center_band=args.center_band,
            renewal_bands=args.renewal_bands,
            daily_clock_bands=args.daily_clock_bands,
            persistent_etf=args.persistent_etf,
            tail_etf=args.tail_etf,
            directional_bands=args.directional_bands,
            valuation_check=args.valuation_check,
        )[
            ["method", "daily_pnl_bp", "alt_pnl_bp", "net_gain_bp", "cost_saved_bp"]
        ].to_string(index=False)
    )
