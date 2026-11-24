"""Restore only independently verified 2021 stock/ETF closes, downstream of the order cutoff."""

import numpy as np
import pandas as pd

from delta_bands import DATA
from split_policy import HERE
from us_portfolios.us_joint_data_close import cross_evidence
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import load, raw
from us_option_pilot import cached

ROOT = CACHE / "2021" / "band_close_recovery"


def verified_close(z, when, asset, cr, root=ROOT):
    if asset in z.names:
        mark = z.om_stock_close.at[when, asset]
        unique = True
    else:
        date = str(when.date())
        rows = cached(
            f"fund_{cr.ticker}_{date}",
            f"""WITH names AS (
            SELECT DISTINCT ON (secid) secid,cusip FROM optionm_all.secnmd
            WHERE effect_date<=%s ORDER BY secid,effect_date DESC)
            SELECT n.secid,p.close FROM names n JOIN optionm_all.secprd{int(z.start[:4])} p USING(secid)
            WHERE n.cusip=%s AND p.date=%s ORDER BY n.secid""",
            (date, str(cr.cusip), date),
            root,
        )
        unique = len(rows) == 1
        mark = rows.close.iloc[0] if unique else np.nan
    return bool(
        unique
        and cr.dlyclose > 0
        and np.isclose(mark, cr.dlyclose, atol=0.01000001, rtol=0)
    )


def repair_quotes(z, listing, root=ROOT):
    """Mutate the panel's execution quotes/masks only; return audit records, including unresolved cells."""
    bids = pd.concat([z.stock_bid, z.etf_bid], axis=1).copy()
    asks = pd.concat([z.stock_ask, z.etf_ask], axis=1).copy()
    crossed = asks.lt(bids)
    flags = sum(
        z.issue_counts.get(k, 0) for k in ("stock_quote_activity", "etf_quote_activity")
    )
    assert crossed.to_numpy().sum() == flags
    if not flags:
        return []
    assert (
        np.isfinite(bids).all().all()
        and bids.gt(0).all().all()
        and asks.gt(0).all().all()
    )
    ids = dict(zip(z.funds, z.etf_permno))
    ids.update({x: x for x in z.names})
    assert list(listing.index) == z.names
    tape = raw(z.start)[5].set_index(["date", "permno"]).sort_index()
    assert tape.index.is_unique
    mids = (bids + asks) / 2
    rejected = pd.DataFrame(False, index=bids.index, columns=bids.columns)
    proofs = []
    for k, j in np.argwhere(crossed):
        day, asset = bids.index[k], bids.columns[j]
        date = str(day.date())
        cr = tape.loc[(date, ids[asset])]
        assert (
            cr.tradingstatusflg == "A"
            and cr.dlyvol > 0
            and cr.dlybid == bids.iat[k, j]
            and cr.dlyask == asks.iat[k, j]
        )
        proof = cross_evidence(
            date,
            cr.ticker,
            int(ids[asset]),
            cr,
            root,
            "ETF" if asset in z.funds else "A",
        )
        closed = verified_close(z, day, asset, cr, root)
        use = "unresolved"
        if proof["usable"]:
            bids.iat[k, j], asks.iat[k, j] = proof["bid"], proof["ask"]
            mids.iat[k, j] = 0.5 * (proof["bid"] + proof["ask"])
            use = "verified_nbbo"
        elif (
            closed
            and proof["mapping_valid"]
            and proof["taq_matches_crsp_both_sides"]
            and proof["status"] == "latest_nbbo_crossed"
            and proof["states"] == 1
            and proof["regular_quote"]
            and proof["positive_sizes"]
            and 0 <= proof["age_sec"] <= 60
        ):
            rejected.iat[k, j] = True
            mids.iat[k, j] = cr.dlyclose
            use = "blocked_verified_mark"
        proofs.append(
            {k: v for k, v in proof.items() if k not in ("bid", "ask", "permno")}
            | dict(start=z.start, names=z.requested, matched_close=closed, use=use)
        )
    if any(row["use"] == "unresolved" for row in proofs):
        return proofs
    z.stock_bid, z.stock_ask, z.stock_mid = bids[z.names], asks[z.names], mids[z.names]
    z.etf_bid, z.etf_ask, z.etf_mid = bids[z.funds], asks[z.funds], mids[z.funds]
    z.tradeable = ~rejected
    z.crossed_marks = mids.where(rejected, 0.0)
    z.half_forecast = ((asks - bids) / (asks + bids)).where(~rejected).ffill()
    assert (
        z.half_forecast.ge(0).all().all() and np.isfinite(z.half_forecast).all().all()
    )
    return proofs


if __name__ == "__main__":
    frame = pd.read_csv(HERE / "us_long_2021_preclose_coverage.csv")
    rows = []
    for r in frame[frame.status.str.contains("quote_activity")].itertuples():
        z, b = load(r.start, r.names, "preclose")
        rows.extend(repair_quotes(z, b))
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "us_band_recovery_2021_close_checks.csv", index=False)
    print(
        out[["start", "names", "date", "ticker", "age_sec", "status", "use"]].to_string(
            index=False
        )
    )
