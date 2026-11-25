"""Reconcile the two labelled price observations stock-by-stock and convert both with one factor."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sources import CACHE, DATA, END, HF, OUT, VALIDATION, roster

HERE = Path(__file__).parent
ORIGINAL = ("minute30_hf", "minute30_bs", "minute30", "minute5")
TS = "TuShare"
COL1430 = "price_1430_qfq"
COLEND = "close_qfq"


def by_code(frames, column):
    d = pd.concat(frames, ignore_index=True)
    return {k: g for k, g in d.groupby(column, sort=False)}


def static():
    cal = pd.read_parquet(CACHE / "calendar.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day == "1", "calendar_date"]))
    assert dates.is_unique and dates.is_monotonic_increasing and dates[-1] == pd.Timestamp(END)
    basics = pd.read_parquet(CACHE / "basics.parquet").set_index("code")
    stocks = roster()
    annual = {}
    for kind in ("tushare", "factor", "suspend"):
        if len(list((CACHE / kind).glob("*.parquet"))) != 14:
            raise ValueError(kind)
        annual[kind] = by_code(
            [pd.read_parquet(p) for p in sorted((CACHE / kind).glob("*.parquet"))], "ts_code"
        )
    events = pd.read_parquet(CACHE / "no_bar_day_classification.parquet")
    gaps = {
        k: g for k, g in events[(events.exchange == "SZ") & events.symbol.isin(stocks)].groupby("symbol")
    }
    return dates, basics, annual, gaps


def keyed(d, col, idx):
    if d.empty:
        return pd.DataFrame(index=idx)
    d = d.copy()
    d.index = pd.to_datetime(d[col])
    assert d.index.is_unique
    return d.reindex(idx)


def pos(d, col):
    if col not in d:
        return pd.Series(np.nan, index=d.index)
    s = pd.to_numeric(d[col], errors="coerce")
    return s.where(np.isfinite(s) & (s > 0))


def read(f):
    if not f.exists():
        return pd.DataFrame()
    return pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)


def extract(d, idx):
    out = pd.DataFrame(index=idx)
    if d.empty:
        return out
    if "timestamp" in d:
        t = pd.to_datetime(d.timestamp)
    elif "day" in d:
        t = pd.to_datetime(d.day)
    else:
        t = pd.to_datetime(d.time.str[:12], format="%Y%m%d%H%M")
    v = pd.to_numeric(d.volume, errors="coerce")
    price = pd.to_numeric(d.close, errors="coerce").round(2)
    for h, slot in ((1430, "mid"), (1500, "end")):
        keep = (t.dt.hour * 100 + t.dt.minute == h) & price.gt(0)
        obs = pd.DataFrame(
            {"p": price[keep].to_numpy(), "v": v[keep].to_numpy()}, index=t[keep].dt.normalize()
        )
        if obs.index.has_duplicates:
            bad = obs.groupby(level=0).p.nunique().gt(1)
            obs = obs.loc[~obs.index.isin(bad[bad].index)]
            obs = obs[~obs.index.duplicated(keep="last")]
        out[slot] = obs.p.reindex(idx)
        out[slot + "_positive"] = obs.v.reindex(idx).gt(0)
    return out


def minute_candidates(code, idx):
    out = {}
    f = VALIDATION / "china_preclose" / HF / (code + ".parquet")
    if f.exists():
        receipt = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        assert hashlib.sha256(f.read_bytes()).hexdigest() == receipt["extracted_sha256"], f
    else:
        f = CACHE / "hf" / (code + ".parquet")
    for name, path in [
        ("hf_1m", f),
        ("baostock_30m", CACHE / "recent" / (code + ".parquet")),
        ("sina_30m", CACHE / "sina" / (code + ".parquet")),
        *((k, DATA / k / (code + (".parquet" if k.endswith("_hf") else ".csv"))) for k in ORIGINAL),
    ]:
        d = read(path)
        if len(d):
            out[name] = extract(d, idx)
    paths = list((CACHE / "archive").glob(code + "_*.parquet"))
    if paths:
        d = pd.concat([read(p) for p in paths], ignore_index=True)
        if not d.empty:
            out["openfin_30m"] = extract(d, idx)
    path = CACHE / "extra" / (code + ".parquet")
    if path.exists():
        out["archive_5m"] = extract(read(path), idx)
    return out


def coefficients(code, idx, annual):
    t = keyed(annual.get(code + ".SZ", pd.DataFrame()), "trade_date", idx)
    factor = pos(t, "adj_factor")
    acts = read(CACHE / "actions" / (code + ".parquet"))
    sino = pd.Series(np.nan, index=idx)
    if not acts.empty:
        a = pd.Series(pd.to_numeric(acts.f).values, index=pd.to_datetime(acts.d)).sort_index()
        a = a[~a.index.duplicated(keep="last") & (a > 0)]
        if not a.empty:
            sino = a.reindex(idx, method="ffill")
    src = pd.Series("", index=idx)
    src.loc[factor.notna()] = "TuShare"
    base = factor.last_valid_index()
    if base is not None and pd.notna(sino.loc[base]):
        tail = (idx > base) & sino.notna()
        factor.loc[tail] = factor.loc[base] * sino.loc[tail] / sino.loc[base]
        src.loc[tail] = "TuShare+Sina_event_ratio"
    # The event series itself has one consistent multiplicative basis across its history.
    if pd.isna(factor.iloc[-1]) and sino.notna().any() and pd.notna(sino.iloc[-1]):
        return sino / sino.iloc[-1], pd.Series("Sina_events", index=idx)
    if pd.isna(factor.iloc[-1]):
        return pd.Series(np.nan, index=idx), src
    multiplier = factor / factor.iloc[-1]
    missing = multiplier.isna() & sino.notna() & pd.notna(sino.iloc[-1])
    multiplier.loc[missing] = sino.loc[missing] / sino.iloc[-1]
    src.loc[missing] = "Sina_events"
    assert (multiplier.dropna() > 0).all() and abs(multiplier.iloc[-1] - 1) < 1e-10
    return multiplier, src


def reconcile(code, name, context):
    dates, basics, annual, events = context
    listing = pd.Timestamp(basics.loc["sz." + code, "ipoDate"])
    idx = dates
    r = pd.DataFrame(index=idx)
    traded = pd.Series(False, index=idx)
    suspended = pd.Series(False, index=idx)
    halfhalt = pd.Series(False, index=idx)
    # Inclusive dates verified against resumption notices; see results.md for source links.
    pauses = {
        c: ("2013-01-01", "2013-02-07") for c in ("000403", "000498", "000657", "000681", "000831")
    }
    pauses.update(
        {
            "000672": ("2013-01-01", "2013-04-25"),
            "000155": ("2016-05-10", "2017-12-17"),
            "000950": ("2017-05-11", "2018-08-27"),
        }
    )
    if code in pauses:
        start, end = pauses[code]
        suspended |= (idx >= start) & (idx <= end)
    early_close = idx.isin(pd.to_datetime(["2016-01-04", "2016-01-07"]))
    t = keyed(annual["tushare"].get(code + ".SZ", pd.DataFrame()), "trade_date", idx)
    raw = pd.Series(np.nan, index=idx)
    low = raw.copy()
    high = raw.copy()
    r["close_source"] = ""

    def add_daily(d, label, amount):
        allowed = pos(d, amount).notna() & pos(d, "close").notna()
        traded.loc[allowed] = True
        use = allowed & raw.isna()
        raw.loc[use] = pos(d, "close")[use]
        r.loc[use, "close_source"] = label
        for dest, col in ((low, "low"), (high, "high")):
            valid = dest.isna() & allowed & pos(d, col).notna()
            dest.loc[valid] = pos(d, col)[valid]

    add_daily(t, TS, "vol")
    ten = keyed(read(CACHE / "tencent" / (code + ".parquet")), "date", idx)
    add_daily(ten, "Tencent_daily", "vol")
    bao = keyed(read(CACHE / "daily" / (code + ".parquet")), "date", idx)
    if "tradestatus" in bao:
        suspended |= bao.tradestatus.eq("0")
        add_daily(bao[bao.tradestatus.eq("1")].reindex(idx), "BaoStock_daily", "volume")
    for side in ("raw_daily", "supp_daily"):
        path = CACHE / side / (code + ".parquet")
        if path.exists():
            d = keyed(read(path), "date", idx)
            if "tradestatus" in d:
                suspended |= d.tradestatus.eq("0")
            add_daily(d, side, "volume")
    if code in events:
        e = events[code]
        suspended |= idx.isin(pd.to_datetime(e.loc[e.classification.eq("confirmed_suspension"), "date"]))
    e = annual["suspend"].get(code + ".SZ")
    if e is not None:
        full = e.suspend_type.eq("S") & e.suspend_timing.isna()
        suspended |= idx.isin(pd.to_datetime(e.loc[full, "trade_date"]))
        # Events spanning 14:30 are kept separately from all-day suspensions.
        partial = e.suspend_timing.fillna("").map(
            lambda x: any(
                len(y.split("-")) == 2 and y.split("-")[0] <= "14:30" < y.split("-")[1]
                for y in x.split(",")
            )
        )
        halfhalt |= idx.isin(pd.to_datetime(e.loc[e.suspend_type.eq("S") & partial, "trade_date"]))
    bars = minute_candidates(code, idx)
    old_pair = pd.Series(False, index=idx)
    for k in ORIGINAL:
        if k in bars:
            old_pair |= bars[k].mid.notna() & bars[k].end.notna()
    r["legacy_pair"] = old_pair
    closes = pd.DataFrame({k: b.end for k, b in bars.items()}, index=idx)
    good_count = closes.sub(raw, axis=0).abs().lt(0.0051).sum(axis=1)
    conflict = closes.sub(raw, axis=0).abs().gt(0.0051).any(axis=1)
    has_daily = raw.notna()
    for k, b in bars.items():
        use = raw.isna() & b.end.notna() & (b.end_positive | b.mid_positive) & ~suspended
        raw.loc[use] = b.end[use]
        r.loc[use, "close_source"] = k + "_bar"
    r["close_check"] = np.select(
        [has_daily & good_count.gt(0), has_daily & conflict, has_daily, raw.notna()],
        ["daily_bar_match", "daily_bar_disagree", "daily_only", "bar_only"],
        default="",
    )
    r["bar_close_disagreement"] = conflict
    mid = pd.Series(np.nan, index=idx)
    src = pd.Series("", index=idx)
    prices = {}
    for k, b in bars.items():
        ok = (
            b.mid_positive
            & b.mid.notna()
            & ((b.end - raw).abs() < 0.0051)
            & (low.isna() | b.mid.ge(low - 0.0051))
            & (high.isna() | b.mid.le(high + 0.0051))
        )
        prices[k] = b.mid.where(ok)
        use = mid.isna() & ok
        mid.loc[use] = b.mid[use]
        src.loc[use] = k
    grid = pd.DataFrame(prices, index=idx)
    r["mid_min_raw"] = grid.min(axis=1)
    r["mid_max_raw"] = grid.max(axis=1)
    same = grid.sub(mid, axis=0).abs().lt(0.0051).sum(axis=1)
    r["mid_check"] = np.select(
        [(r.mid_max_raw - r.mid_min_raw) > 0.0051, same.ge(2), mid.notna()],
        ["bar_sources_differ", "matched_labels", "one_label"],
        default="",
    )
    r["mid_source"] = src
    r["price_kind"] = np.where(mid.notna(), "positive_label_bar", "")
    r["last_active_bar_end"] = np.where(mid.notna(), "14:30", "")
    paths = [
        CACHE / "minute_marks" / (code + ".parquet"),
        *sorted((CACHE / "archive_marks").glob(code + "_*.parquet")),
    ]
    for path in paths:
        if not path.exists():
            continue
        d = read(path)
        if d.empty:
            continue
        d = keyed(d, "date", idx)
        mark = pos(d, "price")
        bounded = mark.ge(low - 0.0051) & mark.le(high + 0.0051)
        fixed = high.sub(low).abs().lt(0.0051) & mark.sub(low).abs().lt(0.0051)
        matches_end = pos(d, "end").sub(raw).abs().lt(0.0051)
        use = (
            mid.isna()
            & has_daily
            & bounded
            & (fixed | (matches_end & d.mark_kind.ne("one_price_witness")))
        )
        mid.loc[use] = mark[use]
        r.loc[use, "mid_source"] = d.source[use]
        r.loc[use, "price_kind"] = d.mark_kind[use]
        r.loc[use, "last_active_bar_end"] = d.last_label[use]
        r.loc[use, "mid_check"] = np.where(fixed[use], "one_price_day_checked", "day_close_checked")
        r.loc[use, "mid_min_raw"] = mark[use]
        r.loc[use, "mid_max_raw"] = mark[use]
    ever_quote = (raw.notna() & ~suspended) | traded
    suspended &= ~traded
    # A confirmed partial-day halt has no live 14:30 price even when a vendor carries a mark.
    partial = (halfhalt | early_close) & ~suspended & (idx >= listing)
    mid.loc[partial] = np.nan
    r["session_status"] = np.select(
        [idx < listing, suspended, partial, ever_quote],
        ["pre_listing", "suspended", "partial_halt_1430", "traded"],
        default="activity_unconfirmed",
    )
    eligible = r.session_status.isin(["traded", "activity_unconfirmed", "partial_halt_1430"])
    mask = ~eligible
    raw.loc[mask] = np.nan
    mid.loc[mask] = np.nan
    r["price_1430_raw"] = mid
    r["close_raw"] = raw
    r["qfq_multiplier"], r["factor_source"] = coefficients(code, idx, annual["factor"])
    r.loc[mask, ["qfq_multiplier"]] = np.nan
    r.loc[mask, ["factor_source", "close_source", "mid_source", "mid_check", "close_check"]] = ""
    r.loc[partial, ["mid_source", "mid_check"]] = ""
    r.loc[mask | partial, ["price_kind", "last_active_bar_end"]] = ""
    r.loc[mask | partial, ["mid_min_raw", "mid_max_raw"]] = np.nan
    r["market_closed_before_1430"] = early_close & ~mask
    r[COL1430] = r.price_1430_raw * r.qfq_multiplier
    r[COLEND] = r.close_raw * r.qfq_multiplier
    r["needs_1430"] = eligible & ~partial & r[COL1430].isna()
    r["needs_close"] = eligible & r[COLEND].isna()
    r["needs_factor"] = eligible & r.qfq_multiplier.isna()
    r["code"] = code
    r["name"] = name
    r["trading_code"] = np.where((code == "302132") & (idx < pd.Timestamp("2025-02-17")), "300114", code)
    r.index.name = "date"
    return r.reset_index()


def outputs():
    OUT.mkdir(parents=True, exist_ok=True)
    context = static()
    summary = []
    missing = []
    stocks = roster()
    dest = OUT / "prices_963_qfq.parquet"
    tmp = dest.with_suffix(".tmp")
    writer = None
    try:
        for cnt, (code, name) in enumerate(stocks.items(), 1):
            r = reconcile(code, name, context)
            r = r[
                ["code", "name", "trading_code", "date", COL1430, COLEND]
                + [c for c in r if c not in ("code", "trading_code", "name", "date", COL1430, COLEND)]
            ]
            table = pa.Table.from_pandas(r, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            excluded = r.session_status.isin(["pre_listing", "suspended"])
            gap = r.needs_1430 | r.needs_close | r.needs_factor
            cols = [
                "code",
                "name",
                "trading_code",
                "date",
                "session_status",
                "needs_1430",
                "needs_close",
                "needs_factor",
                "close_raw",
                "close_check",
            ]
            missing.append(r.loc[gap, cols])
            metrics = pd.DataFrame(
                {
                    "sessions": 1,
                    "pre_listing": r.session_status.eq("pre_listing"),
                    "suspended": r.session_status.eq("suspended"),
                    "partial_halt": r.session_status.eq("partial_halt_1430"),
                    "eligible": ~excluded,
                    "paired": r[COL1430].notna() & r[COLEND].notna(),
                    "missing_1430": r.needs_1430,
                    "missing_close": r.needs_close,
                    "missing_factor": r.needs_factor,
                    "missing_either": gap,
                    "close_bar_match": r.close_check.eq("daily_bar_match"),
                    "bar_label_disagree": r.mid_check.eq("bar_sources_differ"),
                    "legacy_pairs": r.legacy_pair & ~excluded,
                    "added_pairs": ~r.legacy_pair & r[COL1430].notna() & r[COLEND].notna(),
                }
            )
            agg = metrics.groupby(r.date.dt.year.rename("year")).sum().astype(int).reset_index()
            agg.insert(0, "name", name)
            agg.insert(0, "code", code)
            summary.append(agg)
            if cnt % 150 == 0:
                print("graded", cnt, flush=True)
    finally:
        if writer:
            writer.close()
    os.replace(tmp, dest)
    detail = pd.concat(missing, ignore_index=True)
    summary = pd.concat(summary, ignore_index=True)
    annual = summary.groupby("year").sum(numeric_only=True)
    annual["stocks_with_gaps"] = (
        summary.assign(any_gap=summary.missing_either.gt(0)).groupby("year").any_gap.sum()
    )
    summary.to_csv(OUT / "stock_years.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(OUT / "missing_dates.csv", index=False, encoding="utf-8-sig")
    summary.query("missing_either>0").to_csv(
        OUT / "missing_stock_years.csv", index=False, encoding="utf-8-sig"
    )
    annual.to_csv(OUT / "years.csv", encoding="utf-8-sig")
    print(annual.to_string(), flush=True)
    assert len(summary) == 963 * 14 and len(detail) == int(annual.missing_either.sum())


if __name__ == "__main__":
    outputs()
