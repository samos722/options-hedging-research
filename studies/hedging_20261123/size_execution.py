"""Replay a frozen risk-budget policy on capitalization/turnover-stratified books."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from asof_sources import load_caps, load_etf_limits
from etf_source_check import fetch
from paired_policy import choose
from provider_audit import OUT
from split_policy import HERE

FUNDS = ["510500", "159915"]
MODES = ("same_ideal", "lag_ideal", "lag_limits_signed", "lag_limits_long")
CAPITALS = {"fixed_total": 150e6, "per_name": 3e6}
BP = 10000


def market_panels(carry_halt=True,cash_inputs=False,stock_rows=None):
    """Load verified source bytes and separate economic marks from execution fields."""
    columns = ["stkcd", "trddt", "filling", "dnshrtrd", "dnvaltrd", "adjprcwd",
               "clsprc", "limitdown", "limitup"]
    if cash_inputs:
        columns += ["dretwd","dretnd"]
    if stock_rows is None:
        parts = []
        for manifest in sorted(OUT.glob("csmar_universe_*_manifest.json")):
            f = Path(str(manifest).replace("_manifest.json", ".csv"))
            assert hashlib.sha256(f.read_bytes()).hexdigest() == json.loads(manifest.read_text())["sha256"]
            parts.append(pd.read_csv(f, usecols=columns, dtype={"stkcd": str}, parse_dates=["trddt"]))
        rows = pd.concat(parts, ignore_index=True)
        assert rows.stkcd.nunique() == 711
    else:
        rows = stock_rows[columns].copy()
    assert not rows.duplicated(["stkcd", "trddt"]).any()
    rows["active"] = rows.filling.eq(0) & rows.dnshrtrd.gt(0)
    dates = rows.groupby("trddt").active.any()
    dates = dates.index[dates]
    quotes = fetch()
    limits = load_etf_limits()
    quotes = quotes[quotes.symbol.isin(FUNDS)].merge(
        limits, on=["symbol", "tradingdate"], suffixes=("", "_check"), validate="one_to_one", how="left")
    for col in ["closeprice", "volume", "filling"]:
        np.testing.assert_allclose(quotes[col], quotes[col + "_check"], equal_nan=True)
    quotes = quotes.rename(columns={"symbol": "stkcd", "tradingdate": "trddt",
        "closeprice": "clsprc", "comparableprice": "adjprcwd", "amount": "dnvaltrd"})
    quotes["active"] = quotes.filling.eq(0) & quotes.volume.gt(0)
    if carry_halt:
        # Documented holder-vote halt. A carried mark values existing inventory only.
        halt = quotes.stkcd.eq("159915")
        halt &= quotes.trddt.eq("2021-02-08")
        prior = quotes.loc[quotes.stkcd.eq("159915") & quotes.trddt.eq("2021-02-05")].squeeze()
        row = quotes.loc[halt].squeeze()
        assert halt.sum() == 1 and row.filling == 1 and row.volume == 0 and pd.isna(row.adjprcwd)
        assert prior.active and row.clsprc == prior.clsprc
        quotes.loc[halt, "adjprcwd"] = prior.adjprcwd
    equities = sorted(rows.stkcd.unique())
    assert not set(equities).intersection(FUNDS)
    columns = equities + FUNDS
    # On historical ETF records the raw theoretical limit can differ from the
    # tradable tick by < half a tick. Use the applicable cash-price tick here.
    for frame, half_tick in [(rows, .005), (quotes, .0005)]:
        frame["buy"] = (frame.active & frame.limitup.gt(0) &
                        frame.clsprc.lt(frame.limitup - half_tick - 1e-9))
        frame["sell"] = (frame.active & frame.limitdown.gt(0) &
                         frame.clsprc.gt(frame.limitdown + half_tick + 1e-9))
    data = pd.concat([rows, quotes], ignore_index=True)
    def panel(field):
        return data.pivot(index="trddt", columns="stkcd", values=field).reindex(index=dates, columns=columns)
    amount = panel("dnvaltrd")
    common = (panel("adjprcwd"), panel("active").eq(True),
            amount.where(amount.ge(0)).rolling(20, min_periods=20).mean(),
            panel("buy").eq(True), panel("sell").eq(True), equities)
    if cash_inputs:
        clean=panel("dretwd").sub(panel("dretnd")).abs().le(1e-9)
        return common+(panel("clsprc"),clean,panel("dretwd"),panel("dretnd"))
    return common


def matched_groups(adv, caps, seed_date):
    pool = pd.DataFrame({"adv": adv, "cap": caps}).dropna().sort_values("adv", kind="stable")
    ranked = np.array_split(np.arange(len(pool)), 10)
    for adv_band, offset in [("low", 0), ("high", 5)]:
        for cap_band in ["small", "large"]:
            sleeves = []
            for j in range(offset, offset+5):
                block = pool.iloc[ranked[j]].sort_values("cap", kind="stable")
                # With an odd count, omit the middle issuer so the halves have equal size.
                half = len(block)//2
                pool_names = block.index[:half] if cap_band == "small" else block.index[len(block)-half:]
                rng = np.random.default_rng([20261123, seed_date.toordinal(), j, int(cap_band == "large")])
                sleeves.append(rng.permutation(pool_names))
            for n in (50, 100):
                k = n//5
                names = [s[:k] for s in sleeves]
                ok = all(len(s) == k for s in names)
                yield adv_band, cap_band, n, np.concatenate(names) if ok else None


@dataclass
class MarketPath:
    prices: np.ndarray      # normalized total-return units; last two columns are funds
    adv: np.ndarray         # prior 20 market-day average turnover in CNY at each close
    buy: np.ndarray
    sell: np.ndarray
    calendar_days: np.ndarray
    sigma: np.ndarray       # daily vol, including funds
    history_returns: np.ndarray | None = None
    expiry_days: int = 30
    strike: float | np.ndarray = 1.
    weights: np.ndarray | None = None
    cash_dividends: np.ndarray | None = None  # per prior unit, payable at this close
    preclose_prices: np.ndarray | None = None  # normalized 14:30 marks for today's closing trade
    preclose_tradable: np.ndarray | None = None  # information observable before submission

    def option_value(self, spot, age):
        n = spot.shape[-1]
        marks = call_price(spot,self.sigma[:n],self.expiry_days-age,self.strike)
        return marks.mean(axis=-1) if self.weights is None else marks@self.weights

    def delta(self, spot, age):
        n = spot.shape[-1]
        scale = self.sigma[:n]*np.sqrt(self.expiry_days-age)
        deltas = ndtr(np.log(spot/self.strike)/scale+.5*scale)
        return deltas/n if self.weights is None else deltas*self.weights


def call_price(spot, daily_sigma, remaining, strike=1.):
    scale = daily_sigma*np.sqrt(remaining)
    d1 = np.log(spot/strike)/scale + .5*scale
    return spot*ndtr(d1) - strike*ndtr(d1-scale)


def account(path, capital, h, projection, mode, audit=None, stock_policy=None,
            joint_policy=None, state_history=None, sell_tax=None, execution=None, distribution_account=None,
            fund_count=len(FUNDS)):
    prices, adv, sigma = path.prices, path.adv, path.sigma
    T, n = len(prices)-1, len(sigma)-fund_count
    if not 0 <= fund_count < len(sigma):
        raise ValueError("Expected at least one stock and a nonnegative number of funds")
    limited = mode.startswith("lag_limits")
    lag = int(mode != "same_ideal")
    fee_rate = getattr(execution, "rate", np.r_[np.full(n, .0001), np.full(fund_count, .00005)])
    spread_rate = np.r_[np.full(n, .0004), np.full(fund_count, .00005)]
    if path.expiry_days <= T:
        raise ValueError("The evaluation window must end before option expiry")
    held = np.r_[path.delta(prices[0,:n],0), np.zeros(fund_count)]
    if execution is not None:
        held=execution.initial(held)
    initial_call = path.option_value(prices[0,:n],0)
    cash = initial_call - held@prices[0]
    if joint_policy is not None and (mode != "lag_limits_long" or stock_policy is not None):
        raise ValueError("joint orders require the long-only, previous-close execution model")
    if path.preclose_prices is not None and (mode!="lag_limits_long" or path.preclose_tradable is None):
        raise ValueError("intraday decisions require a tradability mask and constrained closing execution")
    if state_history is not None:
        state_history.append((held.copy(),cash))
    gross = commission = spread = impact = funding = 0.
    tax_paid = 0.
    requested = fills = clipped = rejected = 0
    for k in range(1, T+1):
        s = k-lag
        sig_p = prices[s]
        gross += held@(prices[k]-prices[k-1])
        if distribution_account is None:
            decision_cash = cash
            interest = max(-cash, 0)*.03*path.calendar_days[k-1]/365
            cash -= interest
            if path.cash_dividends is not None:
                payment = held @ path.cash_dividends[k]
                cash += payment
                gross += payment
        else:
            cash,decision_cash,earned,interest = distribution_account.accrue(k,held,cash)
            gross += earned
        funding += interest
        stock = sig_p[:n]
        age=s
        if path.preclose_prices is not None:
            sig_p=path.preclose_prices[k]
            stock=sig_p[:n]
            age=k-30/240
        delta = path.delta(stock,age)
        capacity = .01*adv[s]/(capital*sig_p)
        if path.preclose_prices is not None:
            capacity=np.where(path.preclose_tradable[k],capacity,0.)
        if joint_policy is not None:
            desired = joint_policy(k, T, sig_p, held, delta, capacity, adv[s], decision_cash)
        else:
            if stock_policy is None:
                stock_order = delta-held[:n] if k%h == 0 or k == T else np.zeros(n)
            else:
                stock_order = stock_policy(k, T, stock, held[:n], delta, capacity[:n], adv[s,:n])
            planned_stock = np.clip(stock_order, -capacity[:n], capacity[:n]) if limited else stock_order
            etf_target = projection @ ((delta-held[:n]-planned_stock)*stock) / sig_p[n:]
            if k == T:
                etf_target = np.zeros(fund_count)
            if mode == "lag_limits_long":
                etf_target = np.maximum(etf_target, 0)
            desired = np.r_[stock_order, etf_target-held[n:]]
        # Eliminate only round-off in normalized units to keep ticket counts meaningful.
        desired[abs(desired) < 1e-14] = 0
        order = np.clip(desired, -capacity, capacity) if limited else desired.copy()
        if execution is not None:
            order=execution.round_order(order,held,capacity)
        requested += np.count_nonzero(desired)
        clipped += np.count_nonzero(abs(desired-order) > 1e-14)
        if limited:
            blocked = ((order > 0) & ~path.buy[k]) | ((order < 0) & ~path.sell[k])
            rejected += np.count_nonzero(blocked)
            order[blocked] = 0.
        if audit is not None:
            audit.append((desired.copy(), order.copy()))
        fills += np.count_nonzero(order) if execution is None else execution.tickets(order,k)
        signed_value = order*prices[k]
        value = abs(signed_value)
        # For same-close ideal the order decision can see k, but impact inputs always end at k-1.
        fee, half_spread = value@fee_rate, value@spread_rate
        if execution is not None:
            fee+=execution.extra(order[None,:],prices[k:k+1],k)[0,0]
        execution_impact = value @ (.2*sigma*np.sqrt(value*capital/adv[k-1]))
        commission += fee
        spread += half_spread
        impact += execution_impact
        tax = 0. if sell_tax is None else sell_tax[k]*np.maximum(-signed_value[:n],0.).sum()
        tax_paid += tax
        cash -= signed_value.sum()+fee+half_spread+execution_impact+tax
        held += order
        if state_history is not None:
            state_history.append((held.copy(),cash))
        if mode == "lag_limits_long":
            assert (held[n:] >= -1e-13).all()
    end_call = path.option_value(prices[-1,:n],T)
    receivable = 0. if distribution_account is None else distribution_account.receivable
    net = cash + receivable + held@prices[-1] - end_call
    np.testing.assert_allclose(net, gross+initial_call-end_call-commission-spread-impact-funding-tax_paid, atol=2e-14)
    return dict(gross=gross, net=net, stamp_tax=tax_paid, commission=commission, spread=spread, impact=impact,
                funding=funding, requested=requested, fills=fills, clipped=clipped,
                rejected=rejected, exposure=held*prices[-1])


def compare(daily, alt):
    row = {f"{c}_saved_bp": BP*(daily[c]-alt[c]) for c in ["commission", "spread", "impact", "funding"]}
    if daily.get("stamp_tax",0.) or alt.get("stamp_tax",0.):
        row["stamp_tax_saved_bp"] = BP*(daily["stamp_tax"]-alt["stamp_tax"])
    row["cost_saved_bp"] = sum(row.values())
    row["D_bp"] = BP*(daily["gross"]-alt["gross"])
    row["net_gain_bp"] = BP*(alt["net"]-daily["net"])
    np.testing.assert_allclose(row["net_gain_bp"], row["cost_saved_bp"]-row["D_bp"], atol=4e-10)
    row["residual_bp"] = BP*np.sum(abs(alt["exposure"]-daily["exposure"]))
    for label, book in [("daily", daily), ("alt", alt)]:
        row[label+"_loss_bp"] = -book["net"]*BP
        for c in ["requested", "fills", "clipped", "rejected"]:
            row[label+"_"+c] = book[c]
    return row


def tail(values):
    a = np.sort(np.asarray(values))[::-1]
    mass = .05*len(a)
    whole = int(mass)
    return (a[:whole].sum() + (mass-whole)*a[whole])/mass


def summarize(data):
    results = []
    for key, g in data.groupby(["adv_band", "cap_band", "names", "mode", "size_rule"], sort=True):
        g = g.sort_values("signal")
        d, net, m = g.D_bp.to_numpy(), g.net_gain_bp.to_numpy(), len(g)
        rng = np.random.default_rng(2026112320)
        idx = rng.integers(m, size=(1999, (m+5)//6))
        draws = ((idx[:,:,None]+np.arange(6))%m).reshape(len(idx),-1)[:,:m]
        rms = lambda a, axis=None: np.sqrt(np.mean(a*a, axis=axis))
        rms_ci = np.quantile(rms(d[draws], 1), [.025, .975])
        net_ci = np.quantile(net[draws].mean(1), [.025, .975])
        row = dict(zip(["adv_band","cap_band","names","mode","size_rule"],key))
        row.update(windows=m, realized_rms_bp=rms(d), pred_ideal_rms_bp=rms(g.pred_ideal_bp),
                   rms_lo=rms_ci[0], rms_hi=rms_ci[1], net_gain_bp=net.mean(),
                   net_lo=net_ci[0], net_hi=net_ci[1], net_loss_es95_bp=tail(-net),
                   daily_es95_bp=tail(g.daily_loss_bp), alt_es95_bp=tail(g.alt_loss_bp),
                   residual_mean_bp=g.residual_bp.mean(), residual_windows=(g.residual_bp>1e-8).sum(),
                   h1_windows=(g.H==1).sum(), adv_median_cny=g.adv_median_cny.median(),
                   cap_median_source_units=g.cap_median_source_units.median())
        for c in ["cost_saved_bp", "commission_saved_bp", "spread_saved_bp", "impact_saved_bp",
                  "funding_saved_bp", "daily_fills", "alt_fills", "alt_rejected", "alt_clipped"]:
            row[c] = g[c].mean()
        if "no_etf_D_bp" in g:
            baseline = g.no_etf_D_bp.to_numpy()
            effect = rms(baseline[draws],1)-rms(d[draws],1)
            row.update(etf_selected=(g.alpha>0).sum(), no_etf_same_h_rms_bp=rms(baseline),
                       rms_reduction_due_to_etf_bp=rms(baseline)-rms(d),
                       reduction_lo=np.quantile(effect,.025), reduction_hi=np.quantile(effect,.975),
                       net_gain_due_to_etf_bp=(g.net_gain_bp-g.no_etf_net_gain_bp).mean(),
                       cost_added_by_etf_bp=(g.no_etf_cost_saved_bp-g.cost_saved_bp).mean())
        results.append(row)
    return pd.DataFrame(results)


def prepared_books(strict_marks=False, group_builder=matched_groups, include_group_vol=False, phase=0, cash_inputs=False,
                   panels=None,cap_history=None,start_date="2016-01-01",synchronize_2015_halt=False,
                   fixed_signals=None):
    if panels is None:
        panels=market_panels(carry_halt=not strict_marks,cash_inputs=cash_inputs)
    prices, active, adv, buy, sell, equities = panels[:6]
    dates = prices.index
    if phase not in (0,10):
        raise ValueError("Use the original or interleaved ten-session phase")
    if fixed_signals is None:
        starts = list(range(dates.searchsorted(start_date)+phase, len(dates)-9, 20))
    else:
        pos=dates.get_indexer(pd.to_datetime(fixed_signals))
        if (pos<0).any() or (pos+10>=len(dates)).any():
            raise ValueError("Frozen signal or ten-session horizon missing from source calendar")
        starts=list(pos+1)
    if not starts or starts[0]<121:
        raise ValueError("Insufficient market sessions for the specified start and trailing risk history")
    signal_dates=dates[np.array(starts)-1]
    caps = load_caps(signal_dates, equities) if cap_history is None else cap_history.reindex(index=signal_dates,columns=equities)
    for j in starts:
        signal = dates[j-1]
        history = prices.iloc[j-121:j]
        returns = history.pct_change(fill_method=None).iloc[1:]
        risk_returns=returns
        valid_fund_history=(history[FUNDS]>0).all().all()
        if not valid_fund_history and synchronize_2015_halt and signal>pd.Timestamp("2015-04-15"):
            missing=history[FUNDS].where(history[FUNDS]>0).isna().stack()
            approved={(pd.Timestamp(day),"510500") for day in ("2015-04-13","2015-04-14")}
            if set(missing[missing].index)<=approved:
                source=prices.iloc[max(0,j-125):j]
                obs=source.pct_change(fill_method=None)
                valid=source[FUNDS].gt(0) & source[FUNDS].shift().gt(0)
                risk_returns=obs.loc[valid.all(axis=1)].tail(120)
                valid_fund_history=len(risk_returns)==120
        avail = ((history[equities]>0).all() & active[equities].iloc[j-120:j].sum().ge(108)
                 & active[equities].iloc[j-1] & returns[equities].std().gt(1e-7)
                 & adv[equities].iloc[j-1].gt(0) & caps.loc[signal].gt(0))
        chosen_dates = slice(j-1,j+10)
        available = avail.index[avail]
        group_inputs = (adv.loc[signal,available],caps.loc[signal,available],signal)
        if include_group_vol:
            group_inputs += (returns[available].std(),)
        for band, size, n, names in group_builder(*group_inputs):
            entry = dict(signal=str(signal.date()), adv_band=band, cap_band=size, names=n,
                         eligible=int(avail.sum()))
            if names is None:
                entry["status"] = "insufficient_matched_names"
                yield entry, None, None
                continue
            if not valid_fund_history:
                entry["status"] = "missing_etf_history"
                yield entry, None, None
                continue
            cols = list(names)+FUNDS
            chosen_returns=risk_returns[cols]
            if not np.isfinite(chosen_returns).all().all():
                entry["status"]="missing_fixed_book_risk_observations"
                yield entry,None,None
                continue
            cov = chosen_returns.cov().to_numpy()
            entry.update(adv_median_cny=adv.loc[signal,names].median(),
                         cap_median_source_units=caps.loc[signal,names].median())
            p = prices[cols].iloc[chosen_dates].to_numpy()
            a = adv[cols].iloc[chosen_dates].to_numpy()
            # End-of-window ADV is never used for impact or lagged trading.
            if not (np.isfinite(p) & (p>0)).all() or not (np.isfinite(a[:-1]) & (a[:-1]>0)).all():
                entry["status"] = "missing_evaluation_mark_or_trailing_amount"
                yield entry, cov, None
                continue
            entry["status"] = "evaluated"
            path = MarketPath(p/p[0], a, buy[cols].iloc[chosen_dates].to_numpy(),
                        sell[cols].iloc[chosen_dates].to_numpy(), np.diff(dates[chosen_dates]).astype("timedelta64[D]").astype(int),
                        np.sqrt(cov.diagonal()), chosen_returns.to_numpy())
            if cash_inputs:
                path.raw_prices=panels[6][cols].iloc[chosen_dates].to_numpy()
                path.no_equity_div=panels[7][list(names)].iloc[chosen_dates].to_numpy()
                path.reported_total=panels[8][list(names)].iloc[chosen_dates].to_numpy()
                path.reported_price=panels[9][list(names)].iloc[chosen_dates].to_numpy()
                path.members=list(names)
                path.dates=dates[chosen_dates]
            yield entry, cov, path


def main(strict_marks=False, long_aware=False):
    prefix = "size_execution_strict_" if strict_marks else "size_execution_"
    modes = MODES
    if long_aware:
        from long_only_policy import choose_long_only
        modes = ("lag_limits_long",)
        prefix = "size_long_policy_"
    results, coverage = [], []
    for entry, cov, path in prepared_books(strict_marks):
        coverage.append(entry)
        if cov is None:
            continue
        n = entry["names"]
        inputs = (cov[:n,:n], cov[:n,n:], cov[n:,n:], n, 10.)
        if long_aware:
            h, alpha, pred, _, b = choose_long_only(*inputs)
        else:
            h, alpha, pred, _, b = choose(*inputs, fractional=True)
        entry.update(H=h, alpha=alpha, pred_ideal_bp=pred)
        if path is None:
            continue
        for mode in modes:
            for size_rule, amount in CAPITALS.items():
                capital = amount if size_rule=="fixed_total" else amount*n
                daily = account(path, capital, 1, np.zeros_like(b), mode)
                alt = account(path, capital, h, b, mode)
                pair = compare(daily, alt)
                if long_aware:
                    no_etf = account(path, capital, h, np.zeros_like(b), mode) if alpha else alt
                    control = compare(daily, no_etf)
                    for field in ["D_bp", "net_gain_bp", "cost_saved_bp"]:
                        pair["no_etf_"+field] = control[field]
                if h==1:
                    np.testing.assert_allclose([pair["D_bp"],pair["net_gain_bp"],pair["residual_bp"]],0.,atol=1e-8)
                results.append({**entry, "size_rule":size_rule, "capital_cny":capital, "mode":mode, **pair})
    data = pd.DataFrame(results)
    # Keep the published schema stable across the common book iterator.
    metadata = ["signal", "adv_band", "cap_band", "names", "eligible", "H", "alpha",
                "pred_ideal_bp", "adv_median_cny", "cap_median_source_units", "status"]
    cover = pd.DataFrame(coverage).reindex(columns=metadata)
    data = data[metadata+[col for col in data if col not in metadata]]
    assert not data.duplicated(["signal","adv_band","cap_band","names","size_rule","mode"]).any()
    assert (len(data) == cover.status.eq("evaluated").sum()*len(modes)*len(CAPITALS))
    cover.to_csv(HERE/(prefix+"coverage.csv"), index=False)
    data.to_csv(HERE/(prefix+"windows.csv.gz"), index=False, float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    summary = summarize(data)
    summary.to_csv(HERE/(prefix+"summary.csv"), index=False)
    print(cover.status.value_counts().to_string())
    print(summary.query("mode=='lag_limits_long' and size_rule=='fixed_total'")[
        ["adv_band","cap_band","names","windows","realized_rms_bp","cost_saved_bp","net_gain_bp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--long-aware", action="store_true", help="select H and ETF fraction with the long-only moments")
    group.add_argument("--strict-marks", action="store_true", help="retain the missing ETF halt mark")
    args = parser.parse_args()
    main(args.strict_marks, args.long_aware)
