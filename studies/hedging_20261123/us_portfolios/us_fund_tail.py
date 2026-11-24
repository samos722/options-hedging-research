"""Condition a tracking-based ETF proposal on the short-call book's forecast loss tail."""

from functools import partial

import numpy as np
from conditional_tail_policy import top_mean
from tail_attribution import tail_weights
from us_joint_hedge import call_value, interest_rate
from us_portfolios.us_persistent_etf import rule
from us_tail_fee import fees

METHODS = ("daily", "band02", "band02_spy", "gate_both", "gate_flat")


class TailPolicy:
    def __init__(self, m, fund_name, vix_changes, *, iv_loading=1.0):
        if not np.isfinite(iv_loading) or iv_loading < 0:
            raise ValueError("market IV loading must be finite and nonnegative")
        self.loading = iv_loading
        if fund_name not in m.assets[m.n :]:
            raise ValueError("the named hedge must be an ETF on the book")
        self.fund = m.assets.index(fund_name)
        raw = m.history[:, [*range(m.n), self.fund]]
        if raw.shape != (120, m.n + 1):
            raise ValueError("120 matched daily returns required")
        self.history = raw - raw.mean(axis=0) if np.isfinite(raw).all() else None
        self.vix = np.asarray(vix_changes, dtype=float)
        if self.vix.shape != (120,):
            raise ValueError("120 calendar-aligned VIX changes required")
        self.has_vix = bool(np.isfinite(self.vix).all())
        self.cache = {}

    def losses(self, m, k, info, exposure):
        # Only the common stock inventory and known information enter scenario ranks.
        if k in self.cache:
            inventory, out = self.cache[k]
            np.testing.assert_array_equal(exposure, inventory)
            return out
        n = m.n
        spot = info[0][:n]
        r = self.history[:, :n]
        spot2 = spot * (1 + r)
        if (spot2 <= 0).any():
            raise ValueError("nonpositive scenario spot")
        prev = k - 1
        vol = m.iv[prev]
        t0 = (m.expiry - m.dates[prev]).days.to_numpy() / 365.0
        t2 = (m.expiry - m.dates[k + 1]).days.to_numpy() / 365.0
        ratio = m.splits[k, :n]
        anchor = (
            m.option_mid[prev]
            - call_value(m.stock_close[prev], m.strikes[prev], vol, t0)
        ) / ratio
        shares = 100 * m.contracts[k]
        stock_gain = r @ (exposure[:n] * spot)
        for idx in range(n, len(exposure)):
            if exposure[idx]:
                series = m.history[:, idx]
                stock_gain += (series - series.mean()) * exposure[idx] * info[0][idx]

        def make(iv):
            mark = np.maximum(
                np.maximum(spot2 - m.strikes[k], 0.0),
                anchor + call_value(spot2, m.strikes[k], iv, t2),
            )
            # Drop the same option/cash constant from every next-session scenario.
            return (mark - m.option_mid[prev] / ratio) @ shares - stock_gain

        flat = make(vol)
        with_vix = (
            make(vol * np.exp(self.loading * self.vix[:, None]))
            if self.has_vix
            else None
        )
        out = flat, with_vix, self.history[:, -1] * info[0][self.fund]
        self.cache[k] = exposure.copy(), out
        return out

    def order(self, m, k, book, info, scene, budget, ref, daily, *, mode):
        q, log = rule(
            m,
            k,
            book,
            info,
            scene,
            budget,
            ref,
            daily,
            width=0.02,
            fund=mode != "stocks",
            history=self.history,
            fund_index=self.fund,
        )
        if mode == "stocks" or log["overlay"] != "sized":
            return q, log
        j = self.fund
        held = int(book.held[j])
        low = max(0, held - int(info[2][j]))
        proposed = held + int(q[j])
        assert proposed >= low
        if proposed == low:
            return q, log | {
                "overlay": "zero_or_floor",
                "proposal": proposed,
                "reachable_floor": low,
            }
        exposure = book.held + q
        exposure[j] = 0
        extra_funds = np.flatnonzero(exposure[m.n :]) + m.n
        if len(extra_funds) and not np.isfinite(m.history[:, extra_funds]).all():
            if mode != "track":
                q[j] = low - held
            return q, log | {"overlay": "other_fund_history_missing"}
        flat, with_vix, move = self.losses(m, k, info, exposure)
        price, half = info[0][j], info[3][j]

        def expense(u):
            orders = np.array([u - held, u], dtype=float)
            immediate_and_exit = fees(
                orders, price, half, m.sigma[k, j], m.adv[k - 1, j], m.costs, m.eta
            )
            return immediate_and_exit.sum() + u * price * interest_rate(
                m.calendar_days[k], m.costs.annual_funding
            )

        extra = expense(proposed) - expense(low)

        def change(loss):
            ref_loss, new_loss = loss - low * move, loss - proposed * move
            before, after = top_mean(np.stack([ref_loss, new_loss]))
            gross_in_old_tail = (proposed - low) * (tail_weights(ref_loss) @ move)
            reordering = after - before + gross_in_old_tail
            if reordering < -1e-7:
                raise AssertionError("empirical ES reordering must be nonnegative")
            return after - before + extra, gross_in_old_tail, reordering

        a, flat_gross, flat_reordering = change(flat)
        b, vix_gross, vix_reordering = (
            change(with_vix) if with_vix is not None else (np.nan,) * 3
        )
        both = a <= 1e-8 and b <= 1e-8
        accepted = mode == "track" or (a <= 1e-8 if mode == "flat" else both)
        if not accepted:
            q[j] = low - held
        return q, log | dict(
            overlay="proposal",
            proposal=proposed,
            reachable_floor=low,
            flat_es_usd=a,
            vix_es_usd=b,
            extra_cost_usd=extra,
            flat_tail_gross_usd=flat_gross,
            vix_tail_gross_usd=vix_gross,
            flat_reordering_usd=flat_reordering,
            vix_reordering_usd=vix_reordering,
            pass_both=bool(both),
            pass_flat=bool(a <= 1e-8),
            accepted=bool(accepted),
            vix_observed=self.has_vix,
        )

    def rules(self):
        return {
            key: partial(self.order, mode=mode)
            for key, mode in (
                ("band02", "stocks"),
                ("band02_spy", "track"),
                ("gate_both", "both"),
                ("gate_flat", "flat"),
            )
        }
