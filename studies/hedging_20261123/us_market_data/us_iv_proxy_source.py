"""Prepare private, source-verified endpoints for the existing 69 US books."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

from delta_bands import DATA
from provider_audit import OUT
from us_market_data.us_earlier_source import load_book
from us_market_data.us_long_pool import draws, opening
from us_option_pilot import cached, source_connection
from us_tail_fee import TicketMarket

ROOT = OUT / "us_iv_proxy"
SPX = 108105
YEARS = (2013, 2014, 2015)
VIX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def calendar(year):
    frame = pd.read_csv(DATA / f"us_band_confirm_{year}_windows.csv")
    return frame[frame.method.eq("band02")].set_index("start", verify_integrity=True)


def vendor_csv(url, name, prefix):
    ROOT.mkdir(parents=True, exist_ok=True)
    p = ROOT / name
    meta = p.with_suffix(".json")
    if not p.exists():
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        assert response.content.startswith(prefix)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(response.content)
        meta.write_text(
            json.dumps(
                dict(
                    url=url,
                    sha256=sha256(response.content).hexdigest(),
                    retrieved_utc=datetime.now(timezone.utc).isoformat(),
                ),
                indent=2,
            )
        )
        tmp.replace(p)
    proof = json.loads(meta.read_text())
    assert proof["url"] == url and sha256(p.read_bytes()).hexdigest() == proof["sha256"]
    return pd.read_csv(p)


def vix():
    q = vendor_csv(VIX_URL, "cboe_vix.csv", b"DATE,OPEN,HIGH,LOW,CLOSE")
    q["DATE"] = pd.to_datetime(q.DATE, format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    assert q.DATE.is_monotonic_increasing
    series = q.set_index("DATE", verify_integrity=True).CLOSE / 100
    fred = vendor_csv(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2013-01-01&coed=2015-12-31",
        "fred_vix.csv",
        b"observation_date,VIXCLS",
    )
    reference = (
        fred.dropna().set_index("observation_date", verify_integrity=True).VIXCLS
    )
    levels = series.loc["2013":"2015-12-31"]
    # FRED credits Cboe; this tests dissemination and date/percentage units.
    assert len(reference) > 740
    np.testing.assert_allclose(
        series.loc[reference.index] * 100, reference.to_numpy(), rtol=0, atol=0.011
    )
    assert levels.index.isin(reference.index).all()
    return series


def surface(year, windows):
    days = sorted(set(windows.index) | set(windows.terminal))
    ids = {SPX}
    for start in windows.index:
        frame, _ = opening(start)
        ids.update(frame.loc[draws(start, frame)[50], "secid"].astype(int))
    assert all(d.startswith(str(year)) for d in days)
    source = cached(
        f"std_atm_{year}",
        f"""SELECT secid,date,days,cp_flag,impl_volatility,forward_price,strike_price
        FROM optionm_all.stdopd{year} WHERE secid=ANY(%s) AND date=ANY(%s::date[])
        AND cp_flag='C' AND days=30 ORDER BY date,secid""",
        (sorted(ids), days),
        ROOT,
        timeout_seconds=240,
    )
    name = cached(
        "spx_identity",
        """SELECT secid,ticker,issuer,effect_date FROM optionm_all.secnmd
        WHERE secid=%s AND effect_date<=DATE '2013-01-02' ORDER BY effect_date DESC LIMIT 1""",
        (SPX,),
        ROOT,
    )
    assert name.iloc[0].ticker == "SPX" and "500" in name.iloc[0].issuer
    assert set(source.cp_flag) == {"C"} and set(source.days) == {30}
    assert source.secid.isin(ids).all() and source.date.isin(days).all()
    ok = source.impl_volatility.gt(0)
    at_forward = np.isclose(
        source.strike_price, source.forward_price, rtol=2e-4, atol=0.001
    )
    # Exclude vendor records whose reported strike is inconsistent with the forward-ATM definition.
    print(
        year,
        "universe-date surface rows inconsistent with ATM",
        int((ok & ~at_forward).sum()),
        flush=True,
    )
    source.loc[~at_forward, "impl_volatility"] = np.nan
    levels = source.pivot(index="date", columns="secid", values="impl_volatility")
    assert (
        np.isfinite(levels.loc[days, SPX]).all() and levels.loc[days, SPX].gt(0).all()
    )
    return levels


def outcomes(year):
    windows = calendar(year)
    with source_connection():
        levels = surface(year, windows)
    vx = vix()
    rows = []
    # No new source or reconstructed values are allowed for the signed original book.
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("original cache incomplete"),
    ):
        for start, r in windows.iterrows():
            z, b, lots, meta = load_book(start)
            assert (
                meta["status"] == "complete"
                and meta["source_sha256"] == r.source_sha256
            )
            m = TicketMarket(z, lots)
            assert (
                m.existing_mark
                and m.n == 50
                and m.dates[-1].strftime("%Y-%m-%d") == r.terminal
            )
            np.testing.assert_allclose(m.net_notional, r.nominal_usd, rtol=1e-10)
            digest = sha256()
            for array in (
                m.strikes,
                np.asarray(getattr(z, "contract_counts", np.ones_like(m.contracts))),
                lots,
            ):
                digest.update(np.asarray(array, dtype="<f8").tobytes(order="C"))
            assert digest.hexdigest() == r.contract_terms_sha256
            ids = b.loc[z.names, "secid"].astype(int).to_list()
            iv = z.iv.to_numpy(dtype=float)
            frame = pd.DataFrame(
                dict(
                    start=start,
                    terminal=r.terminal,
                    secid=ids,
                    optionid=z.optionid,
                    term0=(m.expiry - m.dates[0]).days / 365,
                    term1=(m.expiry - m.dates[-1]).days / 365,
                    strike0=m.strikes[0],
                    strike1=m.strikes[-1],
                    under0=m.stock_close[0],
                    under1=m.stock_close[-1],
                    mid_stock0=m.mid[0, : m.n],
                    count0=m.contracts[0],
                    count1=m.contracts[-1],
                    bid0=m.option_bid[0],
                    ask0=m.option_ask[0],
                    bid1=m.option_bid[-1],
                    ask1=m.option_ask[-1],
                    mid1=m.option_mid[-1],
                    gamma0=z.gamma.iloc[0].to_numpy(),
                    iv0=iv[0],
                    iv1=iv[-1],
                    atm0=levels.loc[start].reindex(ids).to_numpy(),
                    atm1=levels.loc[r.terminal].reindex(ids).to_numpy(),
                    spx0=levels.at[start, SPX],
                    spx1=levels.at[r.terminal, SPX],
                    vix0=vx.at[start],
                    vix1=vx.at[r.terminal],
                    nominal=r.nominal_usd,
                    base_loss=-r.daily_pnl_bp,
                    alt_loss=-r.alt_pnl_bp,
                    gain=r.net_gain_bp,
                ),
                index=z.names,
            )
            assert frame.secid.is_unique and frame.optionid.is_unique
            assert (frame.term1 > 0).all() and frame.under1.gt(0).all()
            rows.append(frame)
    # Store contract-level data exclusively in the ignored licensed-data cache.
    merged = pd.concat(rows, ignore_index=True)
    p = ROOT / f"endpoints_{year}.csv.gz"
    merged.to_csv(
        p, index=False, float_format="%.16g", compression={"method": "gzip", "mtime": 0}
    )
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=sha256(p.read_bytes()).hexdigest(),
                year=year,
                books=len(windows),
                contract_endpoints=len(merged),
            ),
            indent=2,
        )
    )
    print(year, len(windows), len(merged), flush=True)


def read_private(year):
    p = ROOT / f"endpoints_{year}.csv.gz"
    proof = json.loads(p.with_suffix(".json").read_text())
    assert sha256(p.read_bytes()).hexdigest() == proof["sha256"]
    return pd.read_csv(p)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=YEARS)
    for year in parser.parse_args().years:
        outcomes(year)
