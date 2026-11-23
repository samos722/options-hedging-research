"""Causal US stock/ETF menu and full-book scenario wealth, in dollars and whole shares."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from conditional_tail_policy import etf_cover, top_mean
from order_selection import largest_prefix, prune_orders

BP = 10000.
ANNUAL_FUNDING = .05
EQUITY_SLIPPAGE = .0001


@dataclass(frozen=True)
class EquityCosts:
    per_share: float = .005
    minimum: float = .35
    slippage_rate: float = EQUITY_SLIPPAGE
    annual_funding: float = ANNUAL_FUNDING

    def __post_init__(self):
        values = np.array([self.per_share, self.minimum, self.slippage_rate, self.annual_funding])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("cost inputs must be finite and nonnegative")


DEFAULT_COSTS = EquityCosts()


@dataclass(frozen=True)
class OpeningAccount:
    cash: float
    shares: tuple
    payments: tuple = ()  # (pay date, USD amount) for entitlements earned before this window


def commission(order, costs=DEFAULT_COSTS):
    shares = np.abs(order)
    return np.maximum(costs.per_share * shares, costs.minimum * (shares > 0)).sum(axis=-1)


def call_value(spot, strike, vol, years):
    scale = vol * np.sqrt(years)
    d1 = np.log(spot / strike) / scale + .5 * scale
    return spot * ndtr(d1) - strike * ndtr(d1 - scale)


def interest_rate(days, annual_rate=ANNUAL_FUNDING):
    return np.expm1(days * np.log1p(annual_rate / 365.))


class Market:
    costs = DEFAULT_COSTS

    def __init__(self, data, initial_lots=None, *, existing_mark=False, opening=None, costs=DEFAULT_COSTS, max_adv_fraction=.01):
        self.existing_mark = bool(existing_mark)
        self.dates = pd.DatetimeIndex(data.dates)
        self.assets = list(data.names) + list(data.funds)
        self.n = len(data.names)
        self.costs = costs
        if not np.isfinite(max_adv_fraction) or not 0 < max_adv_fraction <= 1:
            raise ValueError("max_adv_fraction must be positive and at most one")
        self.max_adv_fraction = max_adv_fraction
        self.opening = opening
        if opening is not None:
            h = np.asarray(opening.shares, dtype=float)
            if (not self.existing_mark or h.shape != (len(self.assets),) or not np.isfinite(h).all()
                    or not np.equal(h, np.floor(h)).all() or (h < 0).any() or not np.isfinite(opening.cash)):
                raise ValueError("existing book requires finite cash and long whole-share opening inventories")
            for due, amount in opening.payments:
                if (pd.isna(due) or pd.Timestamp(due) <= self.dates[0]
                        or not np.isfinite(amount) or amount < 0):
                    raise ValueError("opening receivable requires a future payment date and nonnegative amount")
        self.contracts = np.ones((len(self.dates), self.n)) if not hasattr(data, "contract_counts") else np.asarray(data.contract_counts, float)
        self.splits = np.ones((len(self.dates), len(self.assets)))
        self.splits[1:, :self.n] = self.contracts[1:]/self.contracts[:-1]
        # Forward splits transform already held shares before the effective session.
        assert (self.contracts[0] == 1).all()
        assert np.equal(self.splits, np.rint(self.splits)).all() and (self.splits >= 1).all()
        if initial_lots is not None:
            lots = np.asarray(initial_lots)
            if lots.shape != (self.n,) or not np.all((lots >= 1) & (lots == np.rint(lots))):
                raise ValueError("each initial lot count must be a positive integer")
            self.contracts = self.contracts * lots
        self.bid = np.column_stack((data.stock_bid, data.etf_bid)).astype(float)
        self.ask = np.column_stack((data.stock_ask, data.etf_ask)).astype(float)
        self.tradeable = np.ones(self.ask.shape, bool) if not hasattr(data, "tradeable") else np.asarray(data.tradeable, bool)
        self.mid = (self.ask + self.bid) / 2
        if hasattr(data, "crossed_marks"):
            self.mid = np.where(self.tradeable, self.mid, data.crossed_marks)
        self.half = (self.ask-self.bid)/(2*self.mid)
        if hasattr(data, "half_forecast"):
            self.half = np.asarray(data.half_forecast, float)
        assert np.isfinite(self.mid).all() and (self.mid > 0).all()
        assert np.isfinite(self.half).all() and (self.half >= 0).all()
        self.option_bid = data.option_bid.to_numpy(float)
        self.option_ask = data.option_ask.to_numpy(float)
        self.option_mid = (self.option_bid + self.option_ask) / 2
        self.stock_close = data.stock_close.to_numpy(float)
        self.signals = {"prior": data.signal_lag.to_numpy(float), "preclose": data.signal_preclose.to_numpy(float)}
        self.preclose = np.column_stack((data.stock_preclose_mid, data.etf_preclose_mid))
        self.regular = np.asarray(data.regular_session, dtype=bool)
        self.net_notional = 100 * (self.contracts[0] @ self.mid[0, :self.n])
        self.strike = np.asarray(data.strike, dtype=float)
        self.strikes = np.asarray(getattr(data, "strike_path",
                                 np.broadcast_to(self.strike, self.contracts.shape)), dtype=float)
        if self.strikes.shape != self.contracts.shape or not np.all(np.isfinite(self.strikes) & (self.strikes > 0)):
            raise ValueError("verified daily strikes must cover every date and fixed option")
        self.expiry = pd.DatetimeIndex(data.expiry)
        self.history = data.history_returns.to_numpy(float)
        self.has_history = np.isfinite(self.history).all()
        self.cov = np.cov(self.history, rowvar=False) if self.has_history else None
        self.stock_cov = None if self.cov is None else np.ascontiguousarray(self.cov[:self.n, :self.n])
        realized = np.sqrt(252) * np.nanstd(self.history[:, :self.n], axis=0, ddof=1)
        self.iv = data.iv.where(np.isfinite(data.iv) & (data.iv > 0)).ffill().fillna(
            pd.Series(realized, index=data.iv.columns)).to_numpy(float)
        self.calendar_days = np.diff(self.dates.values).astype("timedelta64[D]").astype(int)
        volumes = np.column_stack((data.stock_dollar_volume, data.etf_dollar_volume))
        past = np.vstack((data.history_dollar_volume.to_numpy(float), volumes[1:]))
        self.adv = np.stack([past[len(self.history)+k-20:len(self.history)+k].mean(axis=0)
                             for k in range(len(self.dates))])
        self.events = {}
        for e in data.distributions.itertuples():
            day = pd.Timestamp(e.ex_date)
            if self.dates[0] < day <= self.dates[-1]:
                idx = self.assets.index(e.asset)
                self.events.setdefault(day, []).append((idx, pd.Timestamp(e.pay_date), e.amount))
        assert self.history.shape == (120, len(self.assets))
        assert (self.bid > 0).all() and np.all((self.ask >= self.bid) | ~self.tradeable)
        self.capacity_unknown = ~np.isfinite(self.adv)
        if getattr(data, "block_unknown_capacity", False):
            self.adv[self.capacity_unknown] = 0.
        else:
            assert not self.capacity_unknown.any()
        assert (self.adv >= 0).all()
        assert (self.expiry > self.dates[-1]).all() and (self.strike > 0).all()
        assert np.isfinite(self.iv).all() and (self.iv > 0).all()

    def context(self, k, clock):
        previous = k-1
        live = clock == "preclose" and self.regular[k]
        obs = self.preclose[k] if live else np.full(len(self.assets), np.nan)
        spot = np.where(np.isfinite(obs) & (obs > 0), obs, self.mid[previous]/self.splits[k])
        signal_clock = "preclose" if live else "prior"
        signal = self.signals[signal_clock][k]
        assert np.isfinite(signal).all() and ((signal >= 0) & (signal <= 1)).all()
        shares = np.floor(100*self.contracts[k]*signal + .5)
        limit = np.floor(self.max_adv_fraction*self.adv[previous] / spot)
        half = self.half[previous]
        return spot, shares, limit, half, live

    def scenario(self, k, inputs):
        spot, _, _, half, live = inputs
        if live:
            p1 = np.broadcast_to(spot, self.history.shape)
            p2 = p1 * (1 + self.history)
        else:
            p1 = spot * (1 + self.history[:-1])
            p2 = p1 * (1 + self.history[1:])
        prev = k-1
        vol = self.iv[prev]
        year0 = (self.expiry-self.dates[prev]).days.to_numpy()/365
        year2 = (self.expiry-self.dates[k+1]).days.to_numpy()/365
        ratio = self.splits[k, :self.n]
        strike = self.strikes[k]
        # Express the previous observed premium and model anchor per new share.
        # strike[k] contains only effective, verified terms for an adjusted contract.
        old = call_value(self.stock_close[prev], self.strikes[prev], vol, year0) / ratio
        predicted = self.option_mid[prev] / ratio + call_value(p2[:, :self.n], strike, vol, year2) - old
        predicted = np.maximum.reduce([predicted, p2[:, :self.n]-strike, np.zeros_like(predicted)])
        liability = 100 * (predicted @ self.contracts[k])
        if k+1 == len(self.dates)-1 and not self.existing_mark:
            liability += 50 * (self.contracts[prev] @ (self.option_ask[prev]-self.option_bid[prev])) + 1.65*self.contracts[k+1].sum()
        return Scenarios(p1, p2, liability, half, interest_rate(self.calendar_days[prev], self.costs.annual_funding),
                         interest_rate(self.calendar_days[k], self.costs.annual_funding), self.costs,
                         self.dates[k-1:k+2] if self.opening is not None else None)

    def menu(self, held, inputs, etfs):
        spot, target, limit, half, _ = inputs
        n = self.n
        gap = target - held[:n]
        full = np.clip(gap, -limit[:n], limit[:n])
        d = gap * spot[:n] / self.net_notional
        q = full * spot[:n] / self.net_notional
        fee = np.maximum(self.costs.per_share*np.abs(full), self.costs.minimum*(full != 0)) / self.net_notional
        costs = fee + np.abs(q)*(half[:n]+self.costs.slippage_rate)
        risk = (.0005**2) / (len(self.dates)-1)
        largest, _ = largest_prefix(d, q, self.stock_cov, risk)
        marginal, _ = prune_orders(d, q, costs, self.stock_cov, risk)
        half_order = np.sign(full) * np.floor(np.abs(full)/2 + .5)
        stock = [("hold", np.zeros(n)), ("half", half_order), ("full", full),
                 ("largest", full*largest), ("marginal", full*marginal)]
        fund = held[n:]
        lo = np.maximum(0, fund-limit[n:]) * spot[n:]
        hi = (fund+limit[n:]) * spot[n:]
        orders, labels = [], []
        for label, order in stock:
            overlays = [("keep", np.zeros(2))]
            if etfs:
                remainder = (gap-order)*spot[:n]
                cover = etf_cover(remainder, self.cov[:n, n:], self.cov[n:, n:], lo, hi)
                units = np.floor(cover / spot[n:] + .5)
                overlays += [("close", np.maximum(-fund, -limit[n:])), ("cover", units-fund)]
            for name, overlay in overlays:
                orders.append(np.r_[order, overlay])
                labels.append((label, name))
        orders = np.array(orders)
        assert np.equal(orders, np.rint(orders)).all() and (np.abs(orders) <= limit).all()
        assert (orders + held >= 0).all()
        return orders, labels


@dataclass
class Scenarios:
    p1: np.ndarray
    p2: np.ndarray
    liability: np.ndarray
    half: np.ndarray
    first_rate: float
    second_rate: float
    costs: EquityCosts = DEFAULT_COSTS

    funding_dates: object = None

    def score(self, orders, book):
        fees = np.abs(orders) @ (self.p1*(self.half+self.costs.slippage_rate)).T + commission(orders, self.costs)[:, None]
        if self.funding_dates is not None:
            a, b, c = self.funding_dates
            payments = {d:v for d,v in book.payments.items() if a < d <= c and v}
            if payments:
                # Earned receivables stay in wealth; their payment dates change debt interest.
                def carry(cash, start, end):
                    for day in pd.date_range(start+pd.Timedelta(days=1), end):
                        cash = cash - np.maximum(-cash, 0)*self.costs.annual_funding/365 + payments.get(day, 0)
                    return cash
                cash = carry(book.cash, a, b)
                after = carry(cash - orders@self.p1.T - fees, b, c)
                wealth = (after + self.p2@book.held + orders@self.p2.T - self.liability
                          + book.receivable - sum(payments.values()) - book.origin)
                return top_mean(-wealth), wealth.mean(axis=1)
        cash = book.cash - max(-book.cash, 0)*self.first_rate
        after = cash - orders@self.p1.T - fees
        wealth = (cash + book.receivable + self.p2@book.held - self.liability - getattr(book,"origin",0.))[None, :]
        wealth = wealth + orders@(self.p2-self.p1).T - fees - self.second_rate*np.maximum(-after, 0)
        return top_mean(-wealth), wealth.mean(axis=1)


def full_order(book, inputs):
    _, target, limit, _, _ = inputs
    order = -book.held.copy()
    order[:len(target)] += target
    return np.clip(order, -limit, limit)


def choose(market, book, inputs, scene, budget, etfs):
    orders, labels = market.menu(book.held, inputs, etfs)
    es, mean = scene.score(orders, book)
    feasible = es <= budget + 1e-8
    if feasible.any():
        best = feasible & (mean >= mean[feasible].max()-1e-8)
    else:
        best = es <= es.min()+1e-8
    turnover = np.abs(orders) @ inputs[0]
    index = np.argmin(np.where(best, turnover, np.inf))
    return orders[index], dict(stock=labels[index][0], overlay=labels[index][1],
                               infeasible=not feasible.any(), forecast_excess_usd=es[index]-budget)
