"""Read-only WRDS sources for dated size ranks and ETF execution diagnostics.

``load_caps(dates, codes)`` returns the *requested dates*, without shifting or
forward-filling them. Callers must supply the previous market date when ranking
before a new decision date. ``dsmvtll`` is the source's "Daily Total Market
Capitalization 1"; retain its native units and use it only for within-date ranks.
The historical dates come from today's WRDS snapshot, not archived vintages.

``load_etf_limits()`` preserves raw source bounds. In this extract 510500 has
some bounds between 0.001-yuan price ticks; an exact-equality boundary test can
miss limit closes. Returned attrs and the local manifest record that issue.
Null limit values are unknown, NOT proof of unrestricted trading. No null
bounds were observed in the requested two-ETF extract. Column descriptions do
not establish a general null convention or the definitions of filling codes.

Only this module is versionable. Licensed rows, SQL, field descriptions, SHA256
and quality diagnostics are cached in the existing gitignored OUT directory.
Run with /opt/anaconda3/bin/python3.12 asof_sources.py to verify the intended
2016--2025, every-20-market-day previous-close ranking inputs.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from provider_audit import OUT, connect


ETF_CODES = ["159915", "510500"]
ETF_COLUMNS = ["symbol", "tradingdate", "filling", "volume", "closeprice", "limitup", "limitdown"]
VERSION = 1


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".json.tmp", delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        temp = Path(f.name)
    temp.replace(path)


def _quality(frame, code_col, date_col, request):
    keys = [code_col, date_col]
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate WRDS keys: {keys}")
    if frame[keys].isna().any().any():
        raise ValueError("Missing WRDS identifiers or dates")
    result = dict(rows=len(frame), duplicate_keys=0,
        codes=int(frame[code_col].nunique()),
        first_date=None if frame.empty else str(frame[date_col].min().date()),
        last_date=None if frame.empty else str(frame[date_col].max().date()),
        nulls={name: int(value) for name, value in frame.isna().sum().items()})
    if "dsmvtll" in frame:
        result.update(requested_cells=len(request["dates"])*len(request["codes"]),
            absent_stock_dates=len(request["dates"])*len(request["codes"])-len(frame),
            nonpositive_caps=int(frame.dsmvtll.le(0).sum()),
            zero_volume_rows=int(frame.dnshrtrd.eq(0).sum()),
            filling_counts={str(k): int(v) for k,v in frame.filling.value_counts(dropna=False).items()})
    else:
        per_symbol = {}
        for symbol, g in frame.groupby("symbol"):
            active = g[g.volume.gt(0)]
            raw_outside = active.closeprice.gt(active.limitup) | active.closeprice.lt(active.limitdown)
            half_tick = active.minticksize/2 + 1e-9
            outside_tick_tolerance = (active.closeprice.gt(active.limitup+half_tick) |
                active.closeprice.lt(active.limitdown-half_tick))
            at_tick_bound = ((active.closeprice-active.limitup).abs().le(half_tick) |
                (active.closeprice-active.limitdown).abs().le(half_tick))
            per_symbol[symbol] = dict(rows=len(g), positive_volume_rows=len(active),
                zero_volume_rows=int(g.volume.eq(0).sum()),
                first_positive_volume_date=str(active.tradingdate.min().date()),
                last_positive_volume_date=str(active.tradingdate.max().date()),
                filling_counts={str(k): int(v) for k,v in g.filling.value_counts(dropna=False).items()},
                tick_sizes=sorted(active.minticksize.dropna().unique().tolist()),
                raw_bound_violations=int(raw_outside.sum()),
                bound_violations_beyond_half_tick=int(outside_tick_tolerance.sum()),
                exact_bound_closes=int((active.closeprice.eq(active.limitup) | active.closeprice.eq(active.limitdown)).sum()),
                half_tick_bound_closes=int(at_tick_bound.sum()),
                nonpositive_or_inverted_bounds=int((g.limitdown.le(0) | g.limitup.le(g.limitdown)).sum()))
        result["by_symbol"] = per_symbol
        result["null_limit_meaning_confirmed"] = False
        result["null_limit_policy"] = "Unknown; do not interpret null as no price limit. This extract has no null bounds."
        result["filling_interpretation"] = (
            "Source label is Filling Sign. In this extract filling=0 coincides with positive volume; "
            "1/2 have zero volume. Business definitions of these codes were not independently verified.")
        result["bound_precision"] = (
            "Raw bounds are preserved. Compare with source minticksize and a half-tick tolerance; "
            "510500 raw limits sometimes lie between tradable ticks. A boundary close does not itself prove non-execution.")
    return result


def _fetch(stem, table, query, params, request, code_col, date_col):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f"{stem}.csv"
    manifest_path = OUT/f"{stem}_manifest.json"
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["request"] != request or manifest["sha256"] != _sha(path):
            raise ValueError(f"Cache request/hash mismatch: {path.name}")
        return pd.read_csv(path, dtype={code_col: str}, parse_dates=[date_col]), manifest_path

    c = connect()
    temp = None
    try:
        with c.cursor() as q:
            q.execute("SET LOCAL statement_timeout = '120s'")
            sql = q.mogrify(query, params).decode()
            q.execute("""SELECT a.attname, format_type(a.atttypid,a.atttypmod),
                col_description(a.attrelid,a.attnum) FROM pg_attribute a
                WHERE a.attrelid=to_regclass(%s) AND a.attnum>0 AND NOT a.attisdropped
                ORDER BY a.attnum""", (table,))
            fields = {name: dict(type=kind, description=description) for name,kind,description in q.fetchall()}
            with tempfile.NamedTemporaryFile(mode="wb", dir=OUT, suffix=".csv.tmp", delete=False) as f:
                temp = Path(f.name)
                q.copy_expert("COPY ("+sql+") TO STDOUT WITH CSV HEADER", f)
        frame = pd.read_csv(temp, dtype={code_col: str}, parse_dates=[date_col])
        quality = _quality(frame, code_col, date_col, request)
        if not set(frame[code_col]).issubset(request["codes"]):
            raise ValueError("Unexpected source code")
        if "dates" in request and not set(frame[date_col].dt.strftime("%Y-%m-%d")).issubset(request["dates"]):
            raise ValueError("Unexpected source date")
        manifest = dict(provider="CSMAR via WRDS", table=table, query=sql, request=request,
            retrieved_utc=datetime.now(timezone.utc).isoformat(),
            source_vintage="Current WRDS snapshot; historical observation dates, not original-release vintages",
            parser="COPY CSV; pandas; raw numerical fields retained without unit conversion or forward fill",
            fields={name: fields[name] for name in frame.columns}, quality=quality, sha256=_sha(temp),
            use="Local licensed academic research; raw rows and manifest excluded from Git")
        temp.replace(path)
        temp = None
        _write_json(manifest_path, manifest)
        return frame, manifest_path
    finally:
        c.close()
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_caps(dates, codes):
    """Return native-unit dsmvtll for exact dates/codes; missing cells stay NaN.

    Accept list/Index inputs, preserve requested order, and reject duplicate or
    invalid labels. Integer stock codes are padded to six digits. Dates with a
    timezone keep their local calendar date; times of day are normalized away.
    No future date, previous-date fallback, interpolation or adjustment is used.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dates = dates.normalize()
    codes = [str(code).strip().zfill(6) for code in codes]
    if dates.hasnans or not dates.is_unique or len(set(codes)) != len(codes):
        raise ValueError("dates/codes must be nonmissing and unique")
    if any(len(code) != 6 or not code.isdigit() for code in codes):
        raise ValueError("Stock codes must be six-digit tickers or their integer form")
    empty = pd.DataFrame(index=dates, columns=codes, dtype=float)
    empty.index.name, empty.columns.name = "trddt", "stkcd"
    if not len(dates) or not codes:
        return empty
    request = dict(version=VERSION, codes=sorted(codes), dates=sorted(dates.strftime("%Y-%m-%d").tolist()))
    token = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:20]
    query = """SELECT stkcd,trddt,dsmvtll,filling,dnshrtrd
        FROM csmar_trade.trdnew_dalyr WHERE stkcd=ANY(%s)
        AND trddt=ANY(%s::date[]) ORDER BY trddt,stkcd"""
    data, manifest = _fetch(f"asof_caps_{token}", "csmar_trade.trdnew_dalyr", query,
        (request["codes"], request["dates"]), request, "stkcd", "trddt")
    result = data.pivot(index="trddt", columns="stkcd", values="dsmvtll").reindex(index=dates, columns=codes)
    result.attrs.update(manifest_path=str(manifest), source_field="csmar_trade.trdnew_dalyr.dsmvtll",
        units="Native source units; not converted or independently confirmed; within-date ranking only",
        date_semantics="Exact requested historical date in current snapshot; caller chooses prior market date",
        missing_policy="NaN; no forward fill, no zero imputation")
    return result


def load_etf_limits():
    """Return raw daily limits including filled/zero-volume rows, 2013--2025.

    Keep zero-volume rows for suspension diagnostics; they are not executable
    observations. No general execution guarantee follows from positive volume.
    """
    request = dict(version=VERSION, codes=ETF_CODES, first_date="2013-01-01", last_date="2025-12-31")
    query = """SELECT symbol,tradingdate,filling,volume,closeprice,limitup,limitdown,
        minticksize,statecode,precloseprice FROM csmar_funds.fund_mkt_quotation
        WHERE symbol=ANY(%s) AND tradingdate BETWEEN %s::date AND %s::date
        ORDER BY symbol,tradingdate"""
    data, manifest = _fetch("asof_etf_limits_v1", "csmar_funds.fund_mkt_quotation", query,
        (ETF_CODES, request["first_date"], request["last_date"]), request, "symbol", "tradingdate")
    result = data[ETF_COLUMNS].copy()
    result.attrs.update(manifest_path=str(manifest), raw_bounds=True,
        positive_volume_tick_sizes=sorted(data.loc[data.volume.gt(0), "minticksize"].dropna().unique().tolist()),
        null_limit_meaning_confirmed=False,
        null_limit_policy="Unknown; never convert a missing bound into unrestricted trading")
    return result


def main():
    from portfolio_methods.paired_theory_test import load_panels
    stock, traded, _, _ = load_panels(wrds_etf=True)
    first = stock.index.searchsorted("2016-01-01")
    starts = np.arange(first, len(stock)-9, 20)
    if np.any(starts < 1):
        raise ValueError("No preceding market date for a requested start")
    dates = stock.index[starts-1]
    caps = load_caps(dates, stock.columns)
    limits = load_etf_limits()
    # Cached calls with lists and indexes must preserve the same exact inputs.
    pd.testing.assert_frame_equal(caps, load_caps(list(dates), list(stock.columns)))
    pd.testing.assert_frame_equal(limits, load_etf_limits())
    assert (dates < stock.index[starts]).all()
    positive_trade = traded.reindex(index=dates, columns=caps.columns)
    report = dict(
        caps_manifest=caps.attrs["manifest_path"], etf_manifest=limits.attrs["manifest_path"],
        caps_shape=list(caps.shape), caps_observed=int(caps.notna().sum().sum()),
        caps_missing=int(caps.isna().sum().sum()),
        caps_missing_on_positive_volume=int((caps.isna() & positive_trade).sum().sum()),
        caps_nonpositive=int(caps.le(0).sum().sum()),
        first_ranking_date=str(dates.min().date()), last_ranking_date=str(dates.max().date()),
        first_decision_date=str(stock.index[starts].min().date()), last_decision_date=str(stock.index[starts].max().date()),
        ranking_date_strictly_before_decision=True,
        etf_quality=json.loads(Path(limits.attrs["manifest_path"]).read_text())["quality"],
        caveats=["Original 711-stock survivor universe remains selected ex post.",
            "Dates are historical; current snapshot is not a point-in-time release archive.",
            "Market-cap units are left unchanged; only within-date ranking is supported.",
            "Historical size classifications are relative to this universe, not all Chinese equities.",
            "ETF raw limits can need tick tolerance; null does not mean unrestricted.",
            "Filled/zero-volume rows cannot establish executable prices; close limits do not reveal queue depth."],
        cache_roundtrip_verified=True)
    _write_json(OUT/"asof_sources_validation.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
