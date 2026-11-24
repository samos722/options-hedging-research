"""Build registered fixed-strike-neighborhood 30-calendar-day ChiNext ETF closing volatility."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import sleep

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.special import ndtr

from china_market_data.china_independent_source import fund_rows
from china_market_data.china_szse_option_source import SINA, ROOT, implied, official, payload, risk_sheet
from delta_bands import DATA
from provider_audit import OUT

DATES = tuple(
    "2026-" + x
    for x in "02-03 02-25 03-11 03-25 04-09 04-23 05-12 05-26 06-09 06-24 07-08 07-22 08-05 11-02 11-16".split()
)
PRIVATE = OUT / "china_etf_iv"
HOLIDAYS = set(
    pd.to_datetime(
        "2026-01-01 2026-01-02 2026-02-16 2026-02-17 2026-02-18 2026-02-19 2026-02-20 2026-02-23 2026-04-06 2026-05-01 2026-05-04 2026-05-05 2026-06-19 2026-09-25 2026-10-01 2026-10-02 2026-10-05 2026-10-06 2026-10-07".split()
    )
)


def expiry(month):
    first = pd.Timestamp("20" + month[:2] + "-" + month[2:] + "-01")
    d = first + pd.Timedelta(days=21 + (2 - first.weekday()) % 7)
    assert d.year == 2026
    while d in HOLIDAYS or d.weekday() > 4:
        d += pd.Timedelta(days=1)
    return d


@lru_cache(None)
def spots():
    from china_market_data.china_independent_source_nov import load

    a = fund_rows("159915").set_index("date").close
    nov = load()[3]["raw_close"]["159915"]
    return pd.concat([a, nov]).groupby(level=0).last().reindex(pd.to_datetime(DATES))


def retry(fn, *args):
    for i in range(4):
        try:
            return fn(*args)
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
            if isinstance(e, requests.HTTPError) and e.response.status_code not in (
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if i == 3:
                raise
            wait = (
                e.response.headers.get("Retry-After", "0")
                if getattr(e, "response", None) is not None
                else "0"
            )
            sleep(max(2**i, float(wait) if wait.isnumeric() else 0))


def get_vendor(code):
    data = payload(
        code + ".raw",
        SINA,
        dict(symbol="CON_OP_" + code),
        "https://stock.finance.sina.com.cn/option/quotes.html",
    ).decode()
    if "([" not in data:
        assert data.rstrip().endswith(("(null);", "(null)", "(null);;")), data[:160]
        return None
    records = json.loads(data[data.index("([") + 1 : data.rindex("])") + 1])
    if not records:
        return None
    f = pd.DataFrame(records).set_index("d")
    assert f.index.is_unique and f.index.is_monotonic_increasing
    # Validate only source rows in a frozen valuation. No unrelated future-day bar
    # can eliminate a currently valid quote.
    return f


def read_code(code):
    name, ex = retry(official, code)
    v = retry(get_vendor, code)
    return code, (name, ex, v)


def plan_date(d):
    chain, total = retry(risk_sheet, d)
    cal = pd.Timestamp(d)
    s = spots().at[cal]
    assert s > 0
    p = chain[chain.mark.eq("M")].copy()
    next_year = p.month.str[:2].astype(int).gt(26)
    if next_year.any():
        # Later-year holiday dates cannot affect a bracket already closed inside
        # 2026; retain all official rows in the reported chain denominator.
        assert (pd.Timestamp("2027-01-01") - cal).days > 30
        assert any(
            30 <= (expiry(m) - cal).days <= 150
            for m in p.loc[~next_year, "month"].unique()
        )
        p = p[~next_year].copy()
    p["tau"] = p.month.map(lambda x: (expiry(x) - cal).days)
    p = p[p.tau.between(1, 150)]
    available = sorted(p.tau.unique())
    short = max((t for t in available if t <= 30), default=None)
    long = min((t for t in available if t >= 30), default=None)
    selected = []
    for tau in sorted({t for t in (short, long) if t is not None}):
        at = p[p.tau.eq(tau)]
        both = at.groupby("strike").cp.agg(
            lambda g: set(g) == {"C", "P"} and len(g) == 2
        )
        strikes = sorted(
            both.index[both], key=lambda k: (abs(round(1000 * k) - round(1000 * s)), k)
        )[:3]
        selected.extend(at[at.strike.isin(strikes)].index)
    return dict(
        date=d,
        spot=s,
        chain=p.loc[selected],
        all_rows=total,
        rows=len(chain),
        short=short,
        long=long,
        listed_min=min(available, default=None),
        all_tenors="|".join(map(str, available)),
    )


def leg(day, code, row, bars):
    name, exchange, vendor = bars[code]
    dt = expiry(row.month)
    result = dict(
        day=day,
        code=code,
        identity=row["合约代码"],
        strike=row.strike,
        cp=row.cp,
        tau=row.tau,
        terminal=dt.date().isoformat(),
        price=np.nan,
        quantity=np.nan,
        status="missing",
    )
    e = None if exchange is None or day not in exchange.index else exchange.loc[day]
    v = (
        None
        if vendor is None or day not in vendor.index
        else pd.to_numeric(vendor.loc[day], errors="coerce")
    )
    if vendor is not None:
        result["vendor_through_expiry"] = vendor.index[-1] == dt.date().isoformat()
        assert vendor.index[-1] <= dt.date().isoformat()
    if e is not None:
        assert name == row["合约简称"]
        result["quantity"] = e.volume
        if e.volume <= 0 or e.amount <= 0:
            return result | dict(status="official_no_trade")
        ohlc = e[["open", "high", "low", "close"]].to_numpy(float)
        if v is not None and not np.allclose(
            ohlc, v[["o", "h", "l", "c"]].to_numpy(float), rtol=0, atol=1e-8
        ):
            return result | dict(status="source_conflict")
        if not (e.low - 0.00005 <= e.amount / (10000 * e.volume) <= e.high + 0.00005):
            return result | dict(status="official_value_unit_mismatch")
        origin = "dual_positive" if v is not None else "official_positive"
    else:
        if v is None:
            return result
        ohlc = v[["o", "h", "l", "c"]].to_numpy(float)
        if v.h <= v.l:
            return result | dict(status="vendor_flat_unknown_qty")
        origin = "vendor_range_unknown_qty"
    opening, high, low, c = ohlc
    if not (
        np.isfinite(ohlc).all()
        and 0 < low <= min(opening, c) <= max(opening, c) <= high
    ):
        return result | dict(status="invalid_ohlc")
    return result | dict(status=origin, price=c)


def term(candidates, spot):
    if candidates.empty:
        return None
    pairs = []
    for strike, legs in candidates.groupby("strike"):
        legs = legs.set_index("cp")
        assert set(legs.index) == {"C", "P"} and len(legs) == 2
        c, p = legs.loc[["C", "P"], "price"].values
        f = strike + c - p
        if np.isfinite([c, p]).all() and 0 < c < f and 0 < p < strike:
            pairs.append(
                (
                    abs(round(10000 * c) - round(10000 * p)),
                    abs(round(1000 * spot) - round(1000 * strike)),
                    strike,
                    c,
                    p,
                    f,
                    legs,
                )
            )
    if not pairs:
        return None
    _, _, k, c, p, f, legs = min(pairs, key=lambda t: t[:3])
    tau = int(legs.tau.iloc[0])

    def residual(vol):
        v = vol * np.sqrt(tau / 365)
        a = np.log(f / k) / v + v / 2
        return f * (2 * ndtr(a) - 1) - k * (2 * ndtr(a - v) - 1) - (c + p)

    iv = brentq(residual, 1e-9, 12)
    assert abs(residual(iv)) < 1e-9
    # Independent single-leg inversion in the parity forward coordinate.
    for is_call, price in ((True, c), (False, p)):
        np.testing.assert_allclose(
            implied(f, k, tau / 365, is_call, price, 0.0)[0], iv, rtol=0, atol=1e-10
        )
    return dict(
        tau=tau,
        iv=iv,
        usable=len(pairs),
        codes="|".join(legs.code),
        strike=k,
        official=int(legs.status.isin(["dual_positive", "official_positive"]).sum()),
        dual=int(legs.status.eq("dual_positive").sum()),
        unknown=int(legs.status.eq("vendor_range_unknown_qty").sum()),
    )


def collect():
    plans = [plan_date(d) for d in DATES]
    codes = sorted(set().union(*(set(p["chain"].index) for p in plans)))
    with ThreadPoolExecutor(2) as pool:
        bars = {}
        for i, (code, data) in enumerate(pool.map(read_code, codes), 1):
            bars[code] = data
            if i % 15 == 0 or i == len(codes):
                print("received", i, "of", len(codes), flush=True)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    coverage = []
    detail = []
    select = []
    for p in plans:
        day = p["date"]
        q = pd.DataFrame([leg(day, c, row, bars) for c, row in p["chain"].iterrows()])
        detail.append(q)
        # Include error replies for delisted series. A future cold retrieval under
        # a different publication state must produce a different signature.
        receipts = [
            (
                c,
                *(
                    json.loads((ROOT / name).read_text())["sha256"]
                    for name in (f"chart_{c}_True.json", c + ".json")
                ),
            )
            for c in sorted(q.code)
        ]
        price_receipts_sha = sha256(
            json.dumps(receipts, separators=(",", ":")).encode()
        ).hexdigest()
        tenors = {int(n): term(g, p["spot"]) for n, g in q.groupby("tau")}
        a = tenors.get(p["short"])
        b = tenors.get(p["long"])
        for mode in ("listed_bracket", "front_flat"):
            status = "missing_tenor_price"
            v = np.nan
            if a is not None and b is not None:
                short, long = a["tau"], b["tau"]
                w = 0 if short == long else (30 - short) / (long - short)
                v = np.sqrt(
                    ((1 - w) * short * a["iv"] ** 2 + w * long * b["iv"] ** 2) / 30
                )
                status = "bracket"
            elif p["short"] is None:
                status = "no_listed_short"
                if mode == "front_flat" and b is not None and 31 <= b["tau"] <= 45:
                    v = b["iv"]
                    status = "front_flat_31_45"
            elif p["long"] is None:
                status = "no_listed_long"
            r = dict(
                date=day,
                mode=mode,
                status=status,
                iv30=v,
                listed_greek_rows=p["rows"],
                all_market_rows=p["all_rows"],
                allowed_listed_tenors=p["all_tenors"],
                planned_short=p["short"],
                planned_long=p["long"],
                checked_contracts=len(q),
                zero_volume=int(q.status.eq("official_no_trade").sum()),
                flat_unknown=int(q.status.eq("vendor_flat_unknown_qty").sum()),
                conflicts=int(q.status.eq("source_conflict").sum()),
                vendor_only_legs=int(q.status.eq("vendor_range_unknown_qty").sum()),
                dual_positive_legs=int(q.status.eq("dual_positive").sum()),
                expiry_endpoint_matches=int(
                    q.get("vendor_through_expiry", pd.Series(False, index=q.index))
                    .fillna(False)
                    .sum()
                ),
                price_receipts_sha=price_receipts_sha,
                risk_sheet_sha=sha256(
                    (ROOT / f"risk_{day}.xlsx").read_bytes()
                ).hexdigest(),
            )
            used = {t["tau"]: t for t in (a, b) if t is not None}
            for label, t in (("short", a), ("long", b)):
                for col in ("usable", "iv", "dual", "official", "unknown"):
                    r[label + "_" + col] = np.nan if t is None else t[col]
            r["selected_qty_unknown_legs"] = sum(t["unknown"] for t in used.values())
            r["selected_dual_positive_legs"] = sum(t["dual"] for t in used.values())
            coverage.append(r)
        for v in tenors.values():
            if v is not None:
                select.append(dict(date=day, **v))
    pd.concat(detail, ignore_index=True).to_csv(
        PRIVATE / "checked_contracts.csv", index=False
    )
    pd.DataFrame(select).to_csv(PRIVATE / "selected.csv", index=False)
    df = pd.DataFrame(coverage)
    df.to_csv(DATA / "china_etf_iv_source.csv", index=False, float_format="%.12g")
    return df


if __name__ == "__main__":
    print(collect()[["date", "mode", "status", "iv30"]].to_string(index=False))
