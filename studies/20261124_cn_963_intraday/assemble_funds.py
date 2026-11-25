"""Join actual exchange-time 14:30 quotes to daily valuation data, preserving untradeable sessions."""

from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np
import pandas as pd

from fund_minutes import ARCHIVE, CODES, DATA, END, decoder, session
from fund_minutes import BASE
from fund_tdx import minute
from market_sources import CACHE, HERE, ROOT

EARLY_CLOSE = pd.to_datetime(["2016-01-04", "2016-01-07"])
DAILY = ROOT / "outputs/20261124_cn_fee_objective/fund_quotes"


def daily(code):
    base = pd.read_csv(DAILY / (code + ".csv"), parse_dates=["date"]).set_index("date")
    anchor = base.index[-1]
    symbol = ("sh" if code.startswith("5") else "sz") + code

    def recent(style):
        query = f"{symbol},day,{anchor:%Y-%m-%d},{END:%Y-%m-%d},100,{style}"
        path = DATA / f"{code}_{style or 'raw'}_to_{END.date()}.json"
        if not path.is_file():
            r = session().get(
                "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get", params={"param": query}, timeout=20
            )
            r.raise_for_status()
            path.write_bytes(r.content)
        import json

        venue = json.loads(path.read_bytes())["data"][symbol]
        rows = venue.get(style + "day", venue.get("day"))
        frame = pd.DataFrame(
            [row[:6] for row in rows], columns=["date", "open", "raw", "high", "low", "lots"]
        )
        frame["date"] = pd.to_datetime(frame.date)
        return frame.set_index("date").astype(float)

    raw, adj = recent(""), recent("qfq")
    assert (
        raw.index.equals(adj.index)
        and raw.index[-1] == END
        and abs(raw.raw.loc[anchor] - base.raw.iloc[-1]) < 0.0001
    )
    extra = raw[["raw"]].copy()
    extra["adjusted"] = base.adjusted.iloc[-1] * adj.raw / adj.raw.loc[anchor]
    extra["volume"] = raw.lots * 100
    extra["amount"] = extra.volume * extra.raw
    # The anchored daily series verifies the common share denomination on the extension.
    assert (raw.raw.pct_change().dropna().abs() < 0.22).all()
    extra["split"] = 1.0
    base = pd.concat([base, extra.loc[extra.index > anchor]])
    old = pd.concat(
        [pd.read_csv(p) for p in sorted(DAILY.glob(f"{code}_????_raw.csv")) if p.stat().st_size > 45],
        ignore_index=True,
    )
    old["date"] = pd.to_datetime(old.date)
    bounds = pd.concat([old.set_index("date")[["high", "low"]], raw.loc[raw.index > anchor, ["high", "low"]]])
    return base.join(bounds)


def archived(code):
    file = DATA / (code + "_hf.parquet")
    if not file.is_file():
        venue = "SH" if code[0] == "5" else "SZ"
        r = session().get(f"{BASE}/{venue}/{code}.parquet", timeout=90)
        if r.status_code == 404:
            return pd.Series(dtype="float64")
        r.raise_for_status()
        file.write_bytes(r.content)
    bars = pd.read_parquet(file, columns=["timestamp", "close"])
    minutes = bars[bars.timestamp.dt.time == pd.Timestamp("14:30").time()].copy()
    return minutes.set_index(minutes.timestamp.dt.normalize()).close


def build(code):
    panel = np.load(CACHE / "panel.npz")
    dates = pd.DatetimeIndex(panel["dates"])
    f = daily(code)
    start = max(f.index[0], dates[0])
    wanted = dates[(dates >= start) & (dates <= END)]
    assert wanted.difference(f.index).empty, (code, wanted.difference(f.index))
    csv = DATA / (code + "_sina.csv")
    with csv.open("w", encoding="utf-8", newline="") as stream:
        subprocess.run(
            ["node", str(HERE / "decode_fund.cjs"), str(decoder()), str(ARCHIVE / code)],
            stdout=stream,
            check=True,
        )
    sina = pd.read_csv(csv, parse_dates=["date"]).set_index("date")
    duplicates = sina[sina.index.duplicated(False)]
    if len(duplicates):
        if (duplicates.groupby(level=0).nunique(dropna=False) > 1).any().any():
            raise ValueError(("conflicting archive records", code, duplicates.index.unique()))
        sina = sina[~sina.index.duplicated()]
    f["hf_1430"] = archived(code).reindex(f.index)
    f["sina_1430"] = sina.mid.where(sina.volume_through_1430.gt(0) & sina.points.isin([242, 243])).reindex(
        f.index
    )
    f["sina_close"] = sina.close.reindex(f.index)
    for key in ["hf_1430", "sina_1430"]:
        f[key] = f[key].where(f[key].between(f.low - 0.00101, f.high + 0.00101) & f[key].gt(0))
    f["mid"] = f.hf_1430.combine_first(f.sina_1430)
    f["source"] = np.select(
        [f.hf_1430.notna(), f.sina_1430.notna()], ["HF_14:30", "Sina_14:30"], default="missing"
    )
    for condition, label in [(f.volume.eq(0), "halt"), (f.index.isin(EARLY_CLOSE), "market_closed_1430")]:
        f.loc[condition, ["mid", "source"]] = [np.nan, label]
    for date in wanted.intersection(f.index[f.source.eq("missing")]):
        row = f.loc[date]
        value = minute(code, date, row.raw, row.volume, row.low, row.high)
        if np.isfinite(value):
            f.loc[date, ["mid", "source"]] = [value, "TDX_14:30"]
    factor = (f.adjusted / f.raw) / (f.adjusted.iloc[-1] / f.raw.iloc[-1])
    f["close_qfq"] = f.raw * factor
    f["mid_qfq"] = f.mid * factor
    assert np.isclose(f.close_qfq.iloc[-1], f.raw.iloc[-1])
    cols = [
        "raw",
        "adjusted",
        "volume",
        "amount",
        "split",
        "mid",
        "mid_qfq",
        "close_qfq",
        "source",
        "low",
        "high",
        "hf_1430",
        "sina_1430",
        "sina_close",
    ]
    dest = DATA / (code + ".parquet")
    f[cols].to_parquet(dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    return f.loc[wanted, cols].assign(code=code)


def main():
    frames = list(ThreadPoolExecutor(3).map(build, CODES))
    tape = pd.concat(frames).rename_axis("date").reset_index()
    tape.to_csv(DATA / "etf_1430_close.csv", index=False, float_format="%.8f", lineterminator="\n")
    cover = (
        tape.assign(year=tape.date.dt.year).groupby(["code", "year", "source"]).size().unstack(fill_value=0)
    )
    cover = cover.reindex(
        columns=["HF_14:30", "Sina_14:30", "TDX_14:30", "halt", "market_closed_1430", "missing"], fill_value=0
    )
    cover.insert(0, "sessions", cover.sum(axis=1))
    cover.insert(1, "observed_1430", cover[["HF_14:30", "Sina_14:30", "TDX_14:30"]].sum(axis=1))
    cover["missing_valuation_close"] = (
        tape.assign(year=tape.date.dt.year).groupby(["code", "year"]).raw.agg(lambda v: v.isna().sum())
    )
    cover.to_csv(HERE / "etf_quote_years.csv", lineterminator="\n")
    exceptions = tape[~tape.source.isin(["HF_14:30", "Sina_14:30", "TDX_14:30"])]
    exceptions.to_csv(
        HERE / "etf_quote_exceptions.csv",
        index=False,
        columns=["code", "date", "source", "volume"],
        lineterminator="\n",
    )
    print(cover.groupby(level=0).sum().to_string())
    print(exceptions[exceptions.source == "missing"].groupby("code").date.agg(["size", "min", "max"]))


if __name__ == "__main__":
    main()
