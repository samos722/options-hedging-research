"""Early Shenzhen stock-only ten-day accounts with historical fees and matched information clocks."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from china_band import outside
from china_portfolios.china_band_forward import journal
from china_forward_replay import DistributionAccount, event_schedule
from china_reentry import CAPITAL
from china_transfer_lots import LotExecution
from conditional_tail_policy import top_mean
from delta_bands import DATA
from size_execution import MarketPath, account, compare


def book_inputs(start):
    from china_market_data.china_early_clock import book
    from china_market_data.china_early_clock_source import _checked_corporate

    all_days, names, rows, rights, _, _, eligible = book(start)
    dates = all_days[120:]
    n = len(names)
    assert n == 50 and len(dates) == 11

    def panel(field):
        return rows.pivot(index="trddt", columns="stkcd", values=field).loc[
            all_days, names
        ]

    raw = panel("clsprc")
    valuation = raw.loc[dates]
    adv = panel("dnvaltrd").rolling(20).mean().loc[dates]
    sigma = (
        panel("adjprcwd").loc[: dates[0]].pct_change(fill_method=None).iloc[1:].std()
    )
    np.testing.assert_allclose(sigma, eligible.loc[names, "sigma"], rtol=0, atol=2e-12)
    active = panel("filling").eq(0) & panel("dnshrtrd").gt(0)
    upper, lower = panel("limitup"), panel("limitdown")
    assert upper.loc[dates].gt(0).all().all() and lower.loc[dates].gt(0).all().all()
    assert valuation.gt(0).all().all() and adv.gt(0).all().all()
    assert (raw.diff().where(~active).loc[dates].abs().fillna(0) < 0.005).all().all()
    buy = active & raw.lt(upper - 0.005 - 1e-9)
    sell = active & raw.gt(lower + 0.005 + 1e-9)
    path = MarketPath(
        valuation.to_numpy() / valuation.iloc[0].to_numpy(),
        adv.to_numpy(),
        buy.loc[dates].to_numpy(),
        sell.loc[dates].to_numpy(),
        np.diff(dates).astype("timedelta64[D]").astype(int),
        sigma.to_numpy(),
    )
    path.members, path.dates, path.raw_prices = list(names), dates, valuation.to_numpy()
    path.cash_dividends = np.zeros_like(path.prices)
    signal = raw.shift().loc[dates].copy()
    events = _checked_corporate(start, rights)
    for event in events.itertuples():
        assert event.pay == event.ex and event.announcement < event.ex
        j = names.index(event.symbol)
        path.cash_dividends[dates.get_loc(event.ex), j] = (
            event.cash / path.raw_prices[0, j]
        )
        signal.loc[event.ex, event.symbol] -= event.cash
    return path, signal, events, active.loc[dates]


def band(k, horizon, spot, held, delta, capacity, adv):
    desired = delta - held
    if k < horizon:
        desired = np.where(outside(delta, held, 1 / len(held), 0.02), desired, 0.0)
    return desired


def replay(p, events, fee):
    execution = LotExecution(p, CAPITAL, stock_commission=fee / 10000)
    plan = event_schedule(p, events)
    n = len(p.members)
    taxes = np.full(len(p.dates), 0.001)
    outcomes, audit = [], []
    for name, strategy in (("daily", None), ("band02", band)):
        dist = DistributionAccount(p.dates, plan)
        states, orders = [], []
        ledger = account(
            p,
            CAPITAL,
            1,
            np.empty((0, n)),
            "lag_limits_long",
            audit=orders,
            stock_policy=strategy,
            state_history=states,
            sell_tax=taxes,
            execution=execution,
            fund_count=0,
            distribution_account=dist,
        )
        records = journal(p, execution, taxes, states, orders, ledger, dist, name, [])
        assert len(records) == 10 and dist.receivable == 0
        for k, ((before, _), (after, _)) in enumerate(zip(states, states[1:]), 1):
            signed = np.rint((after - before) / execution.units).astype(int) * 100
            shares = np.rint(after / execution.units).astype(int) * 100
            assert (shares >= 0).all() and np.all(signed % 100 == 0)
            assert (
                not ((signed > 0) & ~p.buy[k]).any()
                and not ((signed < 0) & ~p.sell[k]).any()
            )
        if name == "daily":
            base = ledger
        outcomes.append(
            dict(
                method=name,
                **compare(base, ledger),
                peak_debt_pct=100 * max(max(-cash, 0) for _, cash in states),
                dividends_paid_bp=sum(r["cash_paid_bp"] for r in records),
            )
        )
        audit.extend(records)
    return outcomes, audit


def summarize(clock):
    w = pd.read_csv(DATA / f"china_early_band_{clock}_windows.csv").query(
        "method=='band02'"
    )
    c = pd.read_csv(DATA / f"china_early_band_{clock}_coverage.csv")
    rows = []
    for fee, g in w.groupby("commission_bp"):
        assert len(g) == int(c.identified.sum()) and g.signal.is_unique
        d, a = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
        rows.append(
            dict(
                clock=clock,
                commission_bp=fee,
                registered=len(c),
                scored=len(g),
                net_gain_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                holding_gain_bp=-g.D_bp.mean(),
                fills_saved=(g.daily_fills - g.alt_fills).mean(),
                daily_es_bp=d,
                candidate_es_bp=a,
                es_change_bp=a - d,
                worst_daily=g.loc[g.daily_loss_bp.idxmax(), "signal"],
                worst_candidate=g.loc[g.alt_loss_bp.idxmax(), "signal"],
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(
        DATA / f"china_early_band_{clock}_summary.csv",
        index=False,
        float_format="%.12g",
    )
    print(frame.round(3).to_string(index=False))


def run_previous():
    from china_market_data.china_early_clock import STARTS

    rows, days, coverage = [], [], []
    for start in STARTS:
        path, signal, events, active = book_inputs(start)
        path.preclose_prices = signal.to_numpy() / path.raw_prices[0]
        # Decisions use the previous mark. The closing direction independently blocks halts.
        path.preclose_tradable = np.ones_like(path.buy)
        assert (
            np.isfinite(path.preclose_prices).all() and (path.preclose_prices > 0).all()
        )
        metadata = dict(
            signal=start, terminal=str(path.dates[-1].date()), clock="previous_close"
        )
        coverage.append(
            metadata
            | dict(
                identified=True,
                names=len(path.members),
                decisions=path.buy[1:].size,
                halted_cells=int((~active.iloc[1:]).to_numpy().sum()),
            )
        )
        for fee in (3, 10):
            r, j = replay(path, events, fee)
            header = metadata | dict(commission_bp=fee)
            rows.extend(header | v for v in r)
            days.extend(metadata | dict(commission_rate_bp=fee) | v for v in j)
    for name, items in (("coverage", coverage), ("windows", rows), ("days", days)):
        pd.DataFrame(items).to_csv(
            DATA / f"china_early_band_previous_close_{name}.csv",
            index=False,
            float_format="%.12g",
        )
    summarize("previous_close")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["previous_close", "summary"])
    if parser.parse_args().action == "summary":
        summarize("previous_close")
    else:
        run_previous()
