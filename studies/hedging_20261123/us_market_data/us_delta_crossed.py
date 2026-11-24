"""Independently check crossed ETF closes before adding any 2020 stress book."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from split_policy import HERE
from us_market_data.us_delta_signal import SIGNALS, run_book, surfaces
from us_portfolios.us_joint_data_close import cross_evidence
from us_joint_hedge import Market
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import load, raw, sized
from us_option_pilot import cached


def recover(start, n, clock):
    z, b = load(start, n, clock)
    if z is None or z.market_status != "etf_quote_activity" or z.issue_counts["etf_quote_activity"] != 1:
        return None
    bid, ask = z.etf_bid.copy(), z.etf_ask.copy()
    crossing = (ask < bid) & (ask > 0)
    if crossing.to_numpy().sum() != 1:
        return None
    ((i, j),) = np.argwhere(crossing.to_numpy())
    when, ticker = bid.index[i], bid.columns[j]
    date = when.strftime("%Y-%m-%d")
    _, _, _, _, funds, market, _ = raw(start)
    ids = funds.set_index("ticker").permno
    pid = int(ids.loc[ticker])
    ef = market[market.permno.isin(ids) & market.date.isin(z.dates.strftime("%Y-%m-%d"))]
    assert len(ef) == len(z.funds) * len(z.dates)
    assert ef.tradingstatusflg.eq("A").all() and ef.dlyvol.gt(0).all()
    cr = ef.loc[ef.permno.eq(pid) & ef.date.eq(date)].squeeze()
    root = CACHE / "2020" / "crossed_closes"
    proof = cross_evidence(date, ticker, pid, cr, root, "ETF")
    q = cached(
        f"om_fund_mark_{ticker}_{date}",
        """WITH dated AS (
        SELECT DISTINCT ON (secid) secid,cusip FROM optionm_all.secnmd WHERE effect_date<=%s ORDER BY secid,effect_date DESC)
        SELECT n.secid,p.date,p.close FROM dated n JOIN optionm_all.secprd2020 p USING(secid)
        WHERE n.cusip=%s AND p.date=%s ORDER BY n.secid""",
        (date, str(cr.cusip), date),
        root,
    )
    mark_ok = (
        len(q) == 1 and cr.dlyclose > 0 and np.isclose(q.close.iloc[0], cr.dlyclose, rtol=0, atol=0.01000001)
    )
    proof.update(start=start, names=n, matched_close=bool(mark_ok), use="unresolved")
    blocked = False
    if proof["usable"]:
        bid.loc[when, ticker] = proof["bid"]
        ask.loc[when, ticker] = proof["ask"]
        mark = (proof["bid"] + proof["ask"]) / 2
        proof["use"] = "qualified_close_quote"
    elif (
        proof["mapping_valid"]
        and proof["taq_matches_crsp_both_sides"]
        and proof["status"] == "latest_nbbo_crossed"
        and proof["states"] == 1
        and proof["regular_quote"]
        and proof["positive_sizes"]
        and 0 <= proof["age_sec"] <= 60
        and mark_ok
    ):
        blocked = True
        mark = cr.dlyclose
        proof["use"] = "reject_etf_and_use_verified_close"
    else:
        return None, b, proof
    z.etf_bid, z.etf_ask = bid, ask
    z.etf_mid.loc[when, ticker] = mark
    bids = pd.concat([z.stock_bid, bid], axis=1)
    asks = pd.concat([z.stock_ask, ask], axis=1)
    good = bids.gt(0) & asks.ge(bids) & np.isfinite(asks)
    assert int((~good).to_numpy().sum()) == int(blocked)
    z.tradeable = good
    z.crossed_marks = pd.DataFrame(0.0, index=bids.index, columns=bids.columns)
    if blocked:
        z.crossed_marks.loc[when, ticker] = mark
    z.half_forecast = ((asks - bids) / (asks + bids)).where(good).ffill()
    assert np.isfinite(z.half_forecast).all().all() and z.half_forecast.ge(0).all().all()
    matched = (z.stock_close - z.om_stock_close).abs()
    assert matched.count().sum() == n * len(z.dates) and matched.max().max() <= 0.01000001
    return z, b, proof


def main(source_only):
    cov = pd.read_csv(HERE / "us_long_2020_prior_coverage.csv")
    proofs, windows = [], []
    for row in cov.loc[cov.status.eq("etf_quote_activity")].itertuples():
        result = recover(row.start, row.names, "prior" if source_only else "preclose")
        if result is None:
            continue
        z, b, proof = result
        proofs.append(proof)
        if source_only or z is None:
            continue
        assert z.preclose_ready and z.etf_preclose_ready
        assert (CACHE / "2020" / row.start / "preclose_checked.json").exists()
        counts = next(v for size, v, _ in sized(z, b) if size == "oi_10pct")
        z.block_unknown_capacity = not z.history_complete
        m = Market(z, initial_lots=counts, existing_mark=True)
        pre, _, _, _ = surfaces(z, m)
        for signal in SIGNALS:
            w, _ = run_book(m, pre[signal], not m.has_history)
            windows.append(
                w.assign(
                    names=row.names,
                    start=row.start,
                    terminal=row.terminal,
                    signal=signal,
                    size_rule="oi_10pct",
                    daily_fallback=not m.has_history,
                    year=2020,
                )
            )
    proof = pd.DataFrame(proofs)
    proof.drop(columns=["bid", "ask", "permno"]).to_csv(HERE / "us_delta_2020_crossed_source.csv", index=False)
    if source_only or not windows:
        print(proof[["start", "names", "ticker", "status", "use"]].to_string(index=False))
        return
    added = pd.concat(windows)
    added.to_csv(
        HERE / "us_delta_2020_crossed_windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    primary = HERE / "us_delta_2020_windows.csv.gz"
    if not primary.exists():
        print("Saved recovered ledgers. Full-calendar comparison awaits the primary window file.")
        return
    orig = pd.read_csv(primary)
    assert set(map(tuple, orig[["start", "names"]].to_numpy())).isdisjoint(
        map(tuple, added[["start", "names"]].to_numpy())
    )
    rows = []
    for name, frame in [
        ("frozen_complete", orig),
        ("source_recovered_only", added),
        ("including_recovered", pd.concat([orig, added])),
    ]:
        for key, g in frame.groupby(["names", "signal", "method"]):
            daily, alt = top_mean(-g[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
            rows.append(
                dict(zip(["names", "signal", "method"], key))
                | dict(
                    sample=name,
                    windows=len(g),
                    net_gain_bp=g.net_gain_bp.mean(),
                    cost_saved_bp=g.cost_saved_bp.mean(),
                    gross_holding_gain_bp=g.gross_holding_gain_bp.mean(),
                    daily_es95_bp=daily,
                    alt_es95_bp=alt,
                    es_change_bp=alt - daily,
                    failed_decisions=g.infeasible.sum(),
                    decisions=g.decisions.sum(),
                    rejected_orders=g.rejected.sum(),
                    daily_rejected_orders=g.daily_rejected.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "us_delta_2020_crossed_summary.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--source-only", action="store_true")
    main(parser.parse_args().source_only)
