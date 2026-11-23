"""Independent audit of fixed Shenzhen books excluded for actions or missing source rows."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from china_historical import inputs
from china_transfer import METHODS
from china_transfer_lots import LotExecution
from conditional_tail_policy import RATE, replay, scenarios
from provider_audit import OUT
from size_execution import CAPITALS, FUNDS, matched_groups, prepared_books
from split_policy import HERE
from us_option_pilot import cached

CACHE = OUT / "china_action_audit"
KEY = ["phase", "signal", "adv_band", "cap_band", "names"]
TOL = 1e-4
PERIODS = {0: ("2013-06-01", "2015-12-31"), 1: ("2018-12-01", "2025-12-31")}


def ymd(col):
    return pd.to_datetime(col.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


def sources(vintage):
    first, last = PERIODS[vintage]
    root = CACHE / first
    stocks = cached("stock_actions", """SELECT stkcd,disttyp,annodt,exdistdt,paydt,amount,roprc
        FROM csmar_trade.trdnew_cptl WHERE markettype IN (4,16) AND exdistdt BETWEEN %s AND %s
        ORDER BY exdistdt,stkcd,disttyp,paydt,amount,roprc""", (first, last), root)
    stocks["asset"] = stocks.stkcd.astype(str).str.zfill(6)
    stocks["ex"] = pd.to_datetime(stocks.exdistdt)
    stocks["pay"] = ymd(stocks.paydt)
    stocks["type"] = stocks.disttyp
    div = cached("etf_actions", """SELECT symbol,fundid,fundclassid,announcementdate,recorddate,
        secondaryexdividenddate,secondarypaydate_dividend,dividendpershare,currencycode,currency,
        distributiontypecode,distributionplan,ischangeplan FROM csmar_funds.fund_funddividend
        WHERE symbol=ANY(%s) AND secondaryexdividenddate BETWEEN %s AND %s
        ORDER BY secondaryexdividenddate,symbol""",
        (FUNDS, int(first.replace("-", "")), int(last.replace("-", ""))), root)
    div = div.assign(asset=div.symbol.astype(str), ex=ymd(div.secondaryexdividenddate),
                     pay=ymd(div.secondarypaydate_dividend), type="ETF", amount=div.dividendpershare)
    quotes = cached("etf_quote_returns", """SELECT symbol,fundclassid,tradingdate,closeprice,returndaily,
        simplereturndaily,comparableprice,simplecomparableprice FROM csmar_funds.fund_mkt_quotation
        WHERE symbol=ANY(%s) AND tradingdate BETWEEN %s AND %s ORDER BY tradingdate,symbol""",
                    (FUNDS, first, last), root)
    quotes["symbol"] = quotes.symbol.astype(str)
    quotes["tradingdate"] = pd.to_datetime(quotes.tradingdate)
    assert not quotes.duplicated(["symbol", "tradingdate"]).any()
    if len(div):
        assert not div.duplicated(["asset", "ex"]).any()
        assert div.amount.gt(0).all() and div.pay.ge(div.ex).all()
        assert div.recorddate.lt(div.secondaryexdividenddate).all()
        for r in div.itertuples():
            ref = quotes[(quotes.symbol == r.asset) & (quotes.tradingdate == r.ex)]
            assert len(ref) == 1 and ref.iloc[0].fundclassid == r.fundclassid
    # The supplemental query adds fields. Its entire projection must reproduce the primary sources.
    strict_root = OUT / "china_hedge_cash_distributions"
    if not vintage:
        strict_root = strict_root / "_".join(PERIODS[0])
    def original_file(tag):
        f = strict_root / (tag + ".csv")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == json.loads(f.with_suffix(".json").read_text())["sha256"]
        return pd.read_csv(f)
    prior = original_file("cash_and_share_events")
    def compare_source(a,b):
        key = list(b.columns)
        pd.testing.assert_frame_equal(a[key].sort_values(key).reset_index(drop=True),
                                      b.sort_values(key).reset_index(drop=True), check_dtype=False)
    compare_source(stocks, prior)
    compare_source(div.rename(columns={"secondaryexdividenddate":"exdate","secondarypaydate_dividend":"paydate"}),
                   original_file("fund_events"))
    fields = ["asset", "ex", "pay", "type", "amount", "roprc"]
    actions = stocks[fields].copy()
    if len(div):
        assert div.currencycode.eq("CNY").all()
        actions = pd.concat([actions, div.assign(roprc=0.)[fields]], ignore_index=True)
    return actions, quotes


def verify(path, action_rows, quotes):
    """Check each market interval, recording residuals for every action and unexplained move."""
    dates = path.dates
    cols = path.members + FUNDS
    n = len(path.members)
    raw = path.raw_prices
    adjust = path.prices[1:] / path.prices[:-1] - 1
    quoted = quotes[quotes.tradingdate.isin(dates)].set_index(["tradingdate", "symbol"])
    def etf(field):
        return quoted[field].unstack().reindex(index=dates, columns=FUNDS).to_numpy()
    np.testing.assert_allclose(etf("closeprice"), raw[:, n:])
    total = np.c_[path.reported_total[1:], etf("returndaily")[1:]]
    price = np.c_[path.reported_price[1:], etf("simplereturndaily")[1:]]
    a = action_rows[action_rows.asset.isin(cols) & action_rows.ex.between(dates[1], dates[-1])]
    ex_cash = np.zeros_like(raw)
    shares = np.zeros_like(raw)
    rights, outlay = np.zeros_like(raw), np.zeros_like(raw)
    duplicate = a.duplicated(["asset", "ex", "type"], keep=False)
    reasons = set()
    counts = dict(positive_sd=0, zero_sd=0, rights=0, same_ca=0, delayed_ca=0, etf_cash=0, other=0)
    schedules = []
    details = []
    for r in a.itertuples():
        if r.ex not in dates:
            reasons.add("nontrading_ex")
            continue
        i, j = dates.get_loc(r.ex), cols.index(r.asset)
        if r.type in ("CA", "ETF") and r.amount > 0 and pd.notna(r.pay) and r.pay >= r.ex:
            key = "etf_cash" if r.type == "ETF" else ("same_ca" if r.pay == r.ex else "delayed_ca")
            ex_cash[i, j] += r.amount
            schedules.append((i, j, r.pay, r.amount / raw[0, j]))
            if r.pay <= dates[-1] and r.pay not in dates:
                reasons.add("nontrading_pay")
        elif r.type == "SD" and r.amount >= 0:
            shares[i, j] += r.amount
            key = "positive_sd" if r.amount > 0 else "zero_sd"
            if r.amount > 0:
                reasons.add("positive_sd")
        elif r.type == "RO" and r.amount > 0 and r.roprc >= 0:
            rights[i, j] += r.amount
            outlay[i, j] += r.amount * r.roprc
            key = "rights"
            reasons.add("rights")
        else:
            key = "other"
            reasons.add("other_event")
        counts[key] += 1
    if duplicate.any():
        reasons.add("duplicate_event")
    scale = 1 + shares[1:] + rights[1:]
    p0, p1 = raw[:-1], raw[1:]
    expected_price = (scale * p1) / (p0 + outlay[1:]) - 1
    expected_total = expected_price + ex_cash[1:] / (p0 + outlay[1:])
    # A separately recorded alternative diagnostic for a subscribed right with an external cash outlay.
    subscription_return = (scale * p1 + ex_cash[1:] - outlay[1:]) / p0 - 1
    errs = np.stack((abs(adjust - expected_total), abs(total - expected_total),
                     abs(price - expected_price), abs(total - price - ex_cash[1:] / (p0 + outlay[1:]))))
    gap = np.max(errs, axis=0)
    bad = ~np.isfinite(gap) | (gap > TOL)
    # Suspended 159915 on 2021-02-08 has a separately documented carried valuation with no trade.
    # A null vendor return on that specific date is allowed only when the original raw and comparable
    # quotes both repeated the previous mark, it is blocked in both directions, and no action occurred.
    for i, day in enumerate(dates[1:]):
        if day == pd.Timestamp("2021-02-08"):
            j = cols.index("159915")
            if not np.isfinite(total[i, j]) and not np.isfinite(price[i, j]) and p0[i,j] == p1[i,j] and adjust[i,j] == 0 and not path.buy[i+1,j] and not path.sell[i+1,j] and ex_cash[i+1,j] == 0:
                bad[i, j] = False
                gap[i, j] = 0
    flagged = set(zip(*np.where(bad)))
    same = a.groupby(["ex", "asset"], sort=True)
    for d, code in same.groups:
        if d in dates:
            flagged.add((dates.get_loc(d)-1, cols.index(code)))
    for i, j in sorted(flagged):
        d, code = dates[i+1], cols[j]
        ev = same.get_group((d, code)) if (d, code) in same.groups else a.iloc[0:0]
        kinds = "+".join(ev.type)
        if bad[i, j]:
            # The declared ratio and rounding are public. Its first ex-split price is the terminal
            # close of this date cohort. If holdings are zero and no trade occurs, no fraction exists.
            is_split = (code == "510500" and d == dates[-1] == pd.Timestamp("2022-08-29")
                        and dates[-2] == pd.Timestamp("2022-08-26") and ev.empty)
            if is_split:
                realized = 1.14539 * p1[i,j] / p0[i,j] - 1
                np.testing.assert_allclose([total[i,j], price[i,j], adjust[i,j]], realized, atol=TOL, rtol=0)
            reasons.add("terminal_etf_split" if is_split else "return_mismatch")
        details.append(dict(day=d.date().isoformat(), asset=code, events=kinds or "none",
                            shares=shares[i+1,j], rights=rights[i+1,j], subscription_outlay=outlay[i+1,j],
                            ex_cash=ex_cash[i+1,j], pay_dates="|".join(ev.pay.dt.strftime("%Y-%m-%d").fillna("?")),
                            previous_raw=p0[i,j], raw=p1[i,j], adjusted_return=adjust[i,j],
                            total_return=total[i,j], price_return=price[i,j], expected_price=expected_price[i,j],
                            expected_total=expected_total[i,j], subscribed_return=subscription_return[i,j],
                            gap=gap[i,j], mismatch=int(bad[i,j])))
    if not np.isfinite(raw).all() or (raw <= 0).any():
        reasons.add("invalid_raw")
    result = counts | dict(gap=float(np.max(gap)), mismatch_cells=int(bad.sum()),
        reasons="|".join(sorted(reasons)), audited_asset_days=(len(dates)-1)*len(cols))
    return result, details, ex_cash / raw[0], schedules


def old_coverage(year):
    tag = f"china_universe_{year}" if year else "china_2014_2015_synchronized"
    return pd.read_csv(HERE / (tag + "_coverage.csv")), tag


def audit_year(year):
    coverage, tag = old_coverage(year)
    source, quotes = sources(int(bool(year)))
    kw = inputs(year or None)
    records, detail, results, contexts = [], [], [], []
    for phase, group in coverage.groupby("phase"):
        # One original complete book per phase is processed as a positive control.
        controls = group[group.status == "complete"].head(1).index
        context_keys = (group.adv_band.eq("low") & group.cap_band.eq("small") & group.names.eq(100)) if year else pd.Series(True,index=group.index)
        keep = group[group.status.ne("complete") | group.index.isin(controls) | context_keys].copy()
        keep["check_ledger"] = keep.status.ne("complete") | keep.index.isin(controls)
        if keep.empty:
            continue
        expected = keep.set_index(["signal", "adv_band", "cap_band", "names"])
        fixed_names = {}
        def target(adv, caps, day):
            wanted = expected.loc[str(day.date())].index
            for g in matched_groups(adv, caps, day):
                if g[:3] not in wanted:
                    continue
                band, cap, n, names = g
                adjusted = kw["panels"][0]
                j = adjusted.index.get_loc(day)
                dates = adjusted.index[j:j+11]
                fixed_names[(str(day.date()),band,cap,n)] = (list(names),dates)
                price = adjusted.loc[dates,names].to_numpy()
                observed = kw["panels"][8].loc[dates[1:],names].to_numpy()
                max_gap = np.max(abs(observed-(price[1:]/price[:-1]-1)))
                wealth = np.cumprod(1+observed,axis=0).mean(axis=1)-1
                ok = np.isfinite(max_gap) and max_gap <= TOL
                contexts.append(dict(cohort=year or 2015, phase=phase, signal=str(day.date()), terminal=str(dates[-1].date()),
                    adv_band=band, cap_band=cap, names=n, context_valid=bool(ok), max_return_gap=max_gap,
                    underlying_return_pct=100*wealth[-1] if ok else np.nan,
                    underlying_min_from_entry_pct=100*min(0.,wealth.min()) if ok else np.nan))
                yield g
        books = prepared_books(phase=phase, cash_inputs=True, group_builder=target,
                               fixed_signals=sorted(keep.signal.unique()), synchronize_2015_halt=not year, **kw)
        for e, cov, p in books:
            meta = {k: e[k] for k in KEY if k != "phase"} | dict(phase=phase, cohort=year or 2015)
            old = expected.loc[(e["signal"], e["adv_band"], e["cap_band"], e["names"])]
            assert old.eligible == e["eligible"]
            meta["original"] = old.status
            if not old.check_ledger:
                assert p is not None and old.status == "complete"
                continue
            if p is None:
                assert e["status"] == old.status
                members, dates = fixed_names[(e["signal"],e["adv_band"],e["cap_band"],e["names"])]
                cols = members + FUNDS
                panels = kw["panels"]
                def panel(index, columns):
                    return panels[index].loc[dates,columns].to_numpy()
                inspection = SimpleNamespace(dates=dates, members=members, prices=panel(0,cols),
                    raw_prices=panel(6,cols), reported_total=panel(8,members), reported_price=panel(9,members),
                    buy=panel(3,cols), sell=panel(4,cols))
                check, cells, _, _ = verify(inspection, source, quotes)
                records.append(meta | check | dict(disposition="structural", reasons=e["status"],
                               secondary_checks=check["reasons"], terminal=str(dates[-1].date())))
                detail.extend(meta | cell for cell in cells)
                continue
            check, cells, ex_cash, schedule = verify(p, source, quotes)
            clean = not check["reasons"]
            action = "recoverable" if clean else "blocked"
            if old.status == "complete":
                assert clean, (meta, check)
                action = "positive_control"
            records.append(meta | check | dict(disposition=action, terminal=str(p.dates[-1].date())))
            detail.extend(meta | cell for cell in cells)
            if clean or check["reasons"] == "terminal_etf_split":
                result = run_book(p, cov, ex_cash, schedule)
                if not clean:
                    assert all(r["split_scope_checked"] for r in result)
                    eligible = [r for r in result if r["split_unaffected"]]
                    records[-1]["qualified_methods"] = "|".join(r["method"] for r in eligible)
                    if len(eligible) == len(result):
                        records[-1]["disposition"] = "recoverable"
                    elif eligible:
                        records[-1]["disposition"] = "partial"
                    detail.extend(meta | dict(day=str(p.dates[-1].date()), asset="510500", events="split_positions",
                            method=r["method"], split_base_units=r["split_base_units"],
                            split_alt_units=r["split_alt_units"]) for r in result)
                    result = eligible
                results.extend(meta | dict(terminal=str(p.dates[-1].date())) | r for r in result)
    folder = CACHE / "derived"
    folder.mkdir(exist_ok=True)
    for label, rows in [("coverage", records), ("evidence", detail), ("results", results), ("context", contexts)]:
        pd.DataFrame(rows).to_pickle(folder / f"{tag}_{label}.pkl")
    print(tag, pd.DataFrame(records).disposition.value_counts().to_dict(), flush=True)

class CashAtClose:
    """Settle due entitlements on their calendar pay date using shares held on their ex date."""
    __array_priority__ = 1000

    def __init__(self, dates, schedule):
        self.dates = dates
        self.schedule = schedule
        self.due = {}
        self.accrued = 0.
        self.paid = 0.
        self.k = 0

    def __getitem__(self, k):
        assert k == self.k + 1
        self.k = k
        return self

    def __rmatmul__(self, held):
        day = self.dates[self.k]
        for k, j, pay, per_unit in self.schedule:
            if k == self.k:
                earned = held[j] * per_unit
                self.due[pay] = self.due.get(pay, 0.) + earned
                self.accrued += earned
        cash = self.due.pop(day, 0.)
        self.paid += cash
        return cash


def run_book(p, cov, ex_cash, schedule):
    from conditional_tail_policy import Selector
    from size_execution import account, compare
    capital = CAPITALS["fixed_total"]
    n = len(p.members)
    p.prices = p.raw_prices / p.raw_prices[0]
    execution = LotExecution(p, capital)
    rates = np.where(p.dates >= pd.Timestamp("2023-08-28"), .0005, .001)
    scene = [replace(s, sell_tax=np.r_[np.full(n, rates[k]), 0., 0.], execution=execution,
                     decision=k+1, first_rate=RATE*p.calendar_days[k], second_rate=RATE*p.calendar_days[k+1])
             for k,s in enumerate(scenarios(p))]
    methods = METHODS + ["paired_orders"]
    projection = np.zeros((len(FUNDS), n))
    def ledger(choose=None):
        settlement = CashAtClose(p.dates, schedule)
        p.cash_dividends = settlement
        states = []
        book = account(p, capital, 1, projection, "lag_limits_long", joint_policy=choose,
                       state_history=states, sell_tax=rates, execution=execution)
        unpaid = sum(settlement.due.values())
        assert all(pay > p.dates[-1] for pay in settlement.due)
        positions = np.stack([held for held, _ in states[:-1]])
        earned = (positions * ex_cash[1:]).sum()
        # Independent entitlement-and-price wealth identity on actual dated positions.
        np.testing.assert_allclose([settlement.accrued, settlement.paid+unpaid], earned, atol=1e-13)
        book["net"] += unpaid
        book["gross"] += unpaid
        np.testing.assert_allclose(book["gross"], np.sum(positions*(np.diff(p.prices,axis=0)+ex_cash[1:])), atol=1e-12)
        liquid_cash = np.array([cash for _, cash in states[:-1]])
        np.testing.assert_allclose(book["funding"], .03/365*(np.maximum(-liquid_cash,0)@p.calendar_days), atol=1e-13)
        etf_earned = (positions[:,n:] * ex_cash[1:,n:]).sum()
        return book, states, unpaid, settlement.accrued, etf_earned
    daily, reference, daily_unpaid, daily_cash, daily_etf = ledger()
    rows = []
    for method in methods:
        chooser = Selector(cov, capital, scene, reference, method)
        alt, states, unpaid, earned, etf_earned = ledger(chooser)
        result = compare(daily, alt)
        result.setdefault("stamp_tax_saved_bp", 0.)
        split_scope = p.dates[-1] == pd.Timestamp("2022-08-29")
        if split_scope:
            j = n + FUNDS.index("510500")
            # /normalized lot size * 100 converts to actual pre-split units. A zero holding must
            # also remain zero at the last close for both accounts to qualify.
            base_units, alt_units = [st[-2][0][j]/execution.units[j]*100 for st in (reference, states)]
            no_exposure = all(abs(st[k][0][j]) < 1e-14 for st in (reference, states) for k in (-2,-1))
            result.update(split_scope_checked=True, split_unaffected=no_exposure,
                          split_base_units=round(base_units), split_alt_units=round(alt_units))
        rows.append(result | dict(method=method, daily_terminal_receivable_bp=1e4*daily_unpaid,
                    alt_terminal_receivable_bp=1e4*unpaid, daily_earned_cash_bp=1e4*daily_cash,
                    alt_earned_cash_bp=1e4*earned, daily_etf_cash_bp=daily_etf*1e4, alt_etf_cash_bp=etf_earned*1e4))
    # When the distribution is payable on the ex date, the registered ledger must agree.
    if all(p.dates[k] == pay for k, _, pay, _ in schedule) and not split_scope:
        p.cash_dividends = ex_cash
        original = replay(cov,p,capital,methods,scenes=scene,sell_tax=rates,execution=execution)
        for supplied, new in zip(original, rows, strict=True):
            assert supplied["method"] == new["method"]
            for col in set(supplied).intersection(new) - {"method"}:
                np.testing.assert_allclose(supplied[col], new[col], atol=1e-8)
    return rows


def outside_zero_checks():
    """Cross-check all two zero-share distributions in the wider population against raw history."""
    stocks, _ = sources(1)
    zero = stocks.loc[stocks.type.eq("SD") & stocks.amount.eq(0), ["asset", "ex"]]
    assert set(zip(zero.asset,zero.ex)) == {(c,pd.Timestamp("2022-01-04")) for c in ("002356","002766")}
    parts = []
    for year in (2021,2022):
        file = OUT / "china_historical_universe" / f"shenzhen_a_{year}.csv"
        for chunk in pd.read_csv(file, dtype={"stkcd":str}, chunksize=100000,
                usecols=["stkcd","trddt","clsprc","dretwd","dretnd","adjprcwd","dnshrtrd"]):
            parts.append(chunk[chunk.stkcd.isin(zero.asset) & chunk.trddt.between("2021-12-30","2022-01-04")])
    raw = pd.concat(parts).sort_values(["stkcd","trddt"])
    raw.to_csv(CACHE / "zero_sd_stock_checks.csv", index=False)
    for code, g in raw.groupby("stkcd"):
        d = g[g.trddt.eq("2022-01-04")].iloc[0]
        previous = g[g.trddt.lt("2022-01-04") & g.dnshrtrd.gt(0)].iloc[-1]
        np.testing.assert_allclose(d.clsprc/previous.clsprc-1,
            [d.dretwd,d.dretnd,d.adjprcwd/previous.adjprcwd-1], atol=TOL, rtol=0)


def write_outputs():
    from conditional_tail_policy import top_mean
    from order_walkforward import resamples
    folder = CACHE / "derived"
    checked, repaired, previous, context = [], [], [], []
    for year in [0,*range(2018,2026)]:
        original, tag = old_coverage(year)
        def read(label):
            return pd.read_pickle(folder / f"{tag}_{label}.pkl")
        c, r, x = read("coverage"), read("results"), read("context")
        assert not c.duplicated(KEY).any() and not r.duplicated(KEY+["method"]).any()
        assert len(c[c.disposition != "positive_control"]) == original.status.ne("complete").sum()
        merged = original.merge(c.drop(columns="original"), on=KEY, how="left", validate="one_to_one")
        assert merged["disposition"].notna().eq(merged.status.ne("complete") | merged.disposition.eq("positive_control")).all()
        checked.append(c)
        context.append(x.merge(merged[KEY+["status","disposition","reasons"]], on=KEY, validate="one_to_one"))
        old = pd.read_csv(HERE / f"{tag}_windows.csv.gz")
        controls = r[r.original.eq("complete")].merge(old,on=KEY+["method"],suffixes=("_new","_old"),validate="one_to_one")
        assert len(controls) == c.disposition.eq("positive_control").sum()*4
        columns = [v for v in r.columns if v.endswith("_bp") and v in old.columns]
        columns += ["daily_fills","alt_fills","daily_requested","alt_requested","daily_clipped","alt_clipped","daily_rejected","alt_rejected"]
        for col in columns:
            np.testing.assert_allclose(controls[col+"_new"], controls[col+"_old"], atol=2e-8, rtol=1e-10)
        new = r[r.original.ne("complete")]
        assert len(old.merge(new,on=KEY+["method"])) == 0
        partial = c[c.disposition.eq("partial")]
        n_partial = sum(len(v.split("|")) for v in partial.get("qualified_methods", []))
        assert len(new) == 4*c.disposition.eq("recoverable").sum() + n_partial
        previous.append(old.assign(cohort=year or 2015))
        repaired.append(new)
    c = pd.concat(checked,ignore_index=True).sort_values(["cohort",*KEY])
    x = pd.concat(context,ignore_index=True).sort_values(["cohort",*KEY])
    r = pd.concat(repaired,ignore_index=True).sort_values(["cohort",*KEY,"method"])
    old = pd.concat(previous,ignore_index=True)
    assert not c.duplicated(KEY).any() and not r.duplicated(KEY+["method"]).any()
    assert not x.duplicated(KEY).any()
    assert (c.loc[c.disposition.isin(["recoverable","partial"]),"positive_sd"] == 0).all()
    c.to_csv(HERE / "china_action_audit_coverage.csv", index=False, float_format="%.10g")
    x["coverage"] = np.where(x.status.eq("complete"), "original",
                        np.where(x.disposition.eq("recoverable"), "recovered", "remaining"))
    x = x[x.cohort.eq(2015) | (x.adv_band.eq("low") & x.cap_band.eq("small") & x.names.eq(100))]
    x.to_csv(HERE / "china_action_audit_market.csv",index=False,float_format="%.10g")
    r.to_csv(HERE / "china_action_audit_windows.csv", index=False, float_format="%.12g")
    subsequent = old[old.cohort.ne(2015)]
    clean = pd.concat([subsequent,r[r.cohort.ne(2015)]],ignore_index=True)
    target = "adv_band=='low' and cap_band=='small' and names==100"
    summaries = []
    for sample, full in [("original",subsequent),("augmented",clean)]:
        target_rows = full.query(target)
        for phase, groups in [(-1,target_rows), *list(target_rows.groupby("phase"))]:
            for method, g in groups.groupby("method"):
                g = g.sort_values("signal")
                assert g.terminal.iloc[:-1].le(g.signal.shift(-1).iloc[:-1]).all()
                da, al = g.daily_loss_bp.to_numpy(), g.alt_loss_bp.to_numpy()
                ix = resamples(len(g))
                es_lo, es_hi = np.quantile(top_mean(al[ix])-top_mean(da[ix]),[.025,.975])
                gain = g.net_gain_bp.to_numpy()
                gain_lo, gain_hi = np.quantile(gain[ix].mean(axis=1),[.025,.975])
                a, b = top_mean(np.stack([da,al]))
                summaries.append(dict(sample=sample, phase=phase, method=method, windows=len(g), tail_mass=.05*len(g),
                    mean_net_gain_bp=gain.mean(), cost_saved_bp=g.cost_saved_bp.mean(), gain_lo=gain_lo, gain_hi=gain_hi,
                    daily_es95_bp=a, alt_es95_bp=b, es_change_bp=b-a, es_lo=es_lo, es_hi=es_hi,
                    daily_worst_bp=da.max(), alt_worst_bp=al.max(), daily_worst_start=g.signal.iloc[da.argmax()],
                    alt_worst_start=g.signal.iloc[al.argmax()]))
    pd.DataFrame(summaries).to_csv(HERE / "china_action_audit_summary.csv",index=False,float_format="%.10g")
    for vintage in PERIODS:
        sources(vintage)
    outside_zero_checks()
    # Check a holder who sells after the ex date, another who buys after it, and an unpaid balance.
    dates = pd.to_datetime(["2024-01-02","2024-01-03","2024-01-04","2024-01-05"])
    payment = CashAtClose(dates, [(1,0,dates[3],.5),(2,1,dates[-1]+pd.Timedelta(days=3),.2)])
    for k, held, due in [(1,[10,0],0),(2,[0,20],0),(3,[0,100],5)]:
        np.testing.assert_allclose(np.asarray(held) @ payment[k], due)
    np.testing.assert_allclose([payment.paid,sum(payment.due.values()),payment.accrued], [5,4,9])
    print("New four-method windows",len(r)//4, "positive controls",c.disposition.eq("positive_control").sum(),flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*", default=[*range(2018, 2026), 0])
    parser.add_argument("--summarize", action="store_true", help="Use all audited year caches; do not re-run the books.")
    args = parser.parse_args()
    if args.summarize:
        write_outputs()
        parser.exit()
    for year in args.years:
        audit_year(year)
