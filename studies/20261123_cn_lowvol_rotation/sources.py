"""Market-state inputs and complete 2025 A-share issuance cohorts."""

import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261123_cn_lowvol_daily"))
from recheck import memberships
from inputs import P3, load_archive

CACHE = ROOT / "outputs" / HERE.name
PUBLIC = ROOT / "outputs/data_validation_20261123/china_forward_source"
LPR_URL = "https://www.boc.cn/fimarkets/lilv/fd32/201310/t20131031_2591219.html"
INDEX_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,2026-10-20,2026-11-20,60,"
FIELDS = ("S", "sd", "adv", "lim", "mk", "dm")
WEIGHTS = {20: 0.15, 60: 0.25, 120: 0.30, 250: 0.30}


def fetch(name, url):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=30) as res:
            payload = res.read()
        path.write_bytes(payload)
    return path.read_bytes()


def csi300_closes():
    quotes = (
        pd.read_csv(ROOT / "data/prices/sh000300.csv", parse_dates=["date"])
        .set_index("date")
        .close
    )
    new = json.loads(fetch("csi300_november.json", INDEX_URL))["data"]["sh000300"][
        "day"
    ]
    ext = pd.Series({pd.Timestamp(row[0]): float(row[2]) for row in new}).sort_index()
    overlap = quotes.index.intersection(ext.index)
    assert len(overlap) >= 5
    np.testing.assert_allclose(
        ext.loc[overlap], quotes.loc[overlap], rtol=0, atol=0.015
    )
    quotes = pd.concat([quotes, ext.loc[ext.index > quotes.index[-1]]])
    assert quotes.index.is_unique and quotes.index.is_monotonic_increasing
    return quotes


def market_inputs():
    html = fetch("boc_lpr.html", LPR_URL).decode("utf-8")
    rows = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, re.I | re.S):
        cells = [
            re.sub(r"<[^>]*>|\s|&nbsp;", "", td)
            for td in re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.I | re.S)
        ]
        if cells and re.fullmatch(r"\d{4}-\d\d-\d\d", cells[0]):
            rows.append((pd.Timestamp(cells[0]), float(cells[1].rstrip("%"))))
    lpr = pd.Series(dict(rows)).sort_index().loc[:"2026-11-20"]
    assert lpr.index.to_period("M").equals(
        pd.period_range("2019-08", "2026-11", freq="M")
    )
    quotes = csi300_closes()
    ret = np.log(quotes).diff()
    stress = (quotes < quotes.rolling(60).mean()) | (
        ret.rolling(20).std() > ret.rolling(60).std()
    )
    cuts = lpr.index[lpr.diff() < 0].to_numpy(dtype="datetime64[D]")
    days = quotes.index.to_numpy(dtype="datetime64[D]")
    pos = np.searchsorted(cuts, days, side="right") - 1
    easing = (pos >= 0) & ((days - cuts[pos]).astype(int) < 90)
    return pd.DataFrame(dict(stress=stress, easing=easing), index=quotes.index)


def verified_table(name, cols):
    path = PUBLIC / (name + ".parquet")
    sha = json.loads(path.with_suffix(".json").read_text())["sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return pd.read_parquet(path, columns=cols)


def november_quotes():
    keys = ["ts_code", "trade_date"]
    q = verified_table("quotes26", keys + ["close", "pre_close", "amount"])
    f = verified_table("factors26", keys + ["adj_factor"])
    st = verified_table("st26", keys).drop_duplicates().assign(st=True)
    q = q[q.trade_date >= "20260901"].merge(
        f, on=keys, how="left", validate="one_to_one"
    )
    q = q.merge(st, on=keys, how="left", validate="one_to_one")
    q["date"] = q.trade_date.astype(int)
    q["code"] = q.ts_code.str[:6]
    q["adjusted"] = q.close * q.adj_factor
    q["amount"] *= 1000
    return {c: s.set_index("date").sort_index() for c, s in q.groupby("code")}


def quote_history(code):
    for folder in (
        "data_ext/stocks",
        "data/stocks",
        "data_ext2/stocks",
        "data_ext3/stocks",
    ):
        path = ROOT / folder / f"{code}.csv"
        if path.is_file():
            with path.open("rb") as f:
                if f.read(5) != b"date,":
                    continue
            q = pd.read_csv(path, usecols=["date", "close", "amount"])
            q["date"] = q.date.str.replace("-", "").astype(int)
            return q.set_index("date").sort_index()
    for base in ("data", "data_ext", "data_ext2", "data_ext3"):
        adjusted = ROOT / base / "stocks_ohlc" / f"{code}.csv"
        raw = ROOT / base / "stocks_raw" / f"{code}.csv"
        if adjusted.is_file() and raw.is_file():
            close = pd.read_csv(adjusted, usecols=["date", "close"])
            volume = pd.read_csv(raw, usecols=["date", "amount"])
            q = close.merge(volume, on="date", validate="one_to_one")
            q["date"] = q.date.str.replace("-", "").astype(int)
            return q.set_index("date").sort_index()
    raise ValueError(f"Missing adjusted history for {code}")


def extend_november(z, selected, q26, market):
    market_dates = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    weeks = market.groupby(market.index.to_period("W-SUN")).tail(1).index
    weekends = set(weeks.strftime("%Y%m%d").astype(int))
    overlap_sd, overlap_adv, overlaps = [], [], []
    for i in selected:
        code = z["code"][i]
        dates = z["dm"][i]
        n = np.count_nonzero(dates > 0)
        end = dates[n - 1]
        q = q26[code]
        hist = quote_history(code).loc[:end]
        assert hist.index.is_unique and hist.index[-1] == end
        old = hist.loc[dates[0] : end]
        np.testing.assert_array_equal(old.index, dates[:n])
        np.testing.assert_allclose(
            old.close / old.close.iloc[0], z["S"][i, :n], rtol=2e-5, atol=2e-5
        )
        both = hist.index.intersection(q.index)[-10:]
        assert len(both) == 10 and both[-1] == end
        overlap = np.max(
            np.abs(
                (q.adjusted.loc[both] / q.adjusted.loc[end])
                / (hist.close.loc[both] / hist.close.loc[end])
                - 1
            )
        )
        assert overlap < 0.002, (code, overlap)
        overlaps.append(overlap)
        extra = q[(q.index > end) & (q.index <= 20261120)].copy()
        assert len(extra) > 0 and extra.adjusted.notna().all()
        ext_series = extra.adjusted * (hist.close.loc[end] / q.adjusted.loc[end])
        close = pd.concat([hist.close, ext_series])
        amt = pd.concat([hist.amount, extra.amount])
        logret = np.log(close).diff()
        sd = sum(w * logret.rolling(k).std() for k, w in WEIGHTS.items())
        adv = amt.rolling(20, min_periods=5).mean().shift(1).clip(lower=1e6)
        sd_err = np.max(
            abs(sd.loc[dates[n - 5 : n]].to_numpy() - z["sd"][i, n - 5 : n])
        )
        adv_err = np.max(
            abs(adv.loc[dates[n - 5 : n]].to_numpy() / z["adv"][i, n - 5 : n] - 1)
        )
        assert sd_err < 2e-5 and adv_err < 1e-5, (code, sd_err, adv_err)
        overlap_sd.append(sd_err)
        overlap_adv.append(adv_err)
        ref = np.rint(extra.pre_close.to_numpy() * 100)
        cents = np.rint(extra.close.to_numpy() * 100)
        rate = np.where(code.startswith(("30", "68")), 0.20, 0.10)

        # When ST and ordinary thresholds differ, verify the direction with both.
        # No selected trade in this extension may rely on an ambiguous classification.
        def flags(pct):
            up = np.floor(ref * (1 + pct) + 0.5 + 1e-8)
            dn = np.floor(ref * (1 - pct) + 0.5 + 1e-8)
            return np.where(cents == up, 1, np.where(cents == dn, -1, 0))

        flag = flags(rate)
        ambiguous = extra.st.notna().to_numpy() & (rate == 0.1) & (flags(0.05) != flag)
        if np.any(ambiguous):
            raise ValueError(f"Official limit check needed for {code}")
        take = min(len(extra), len(dates) - n)
        newdates = extra.index.to_numpy()[:take]
        sl = slice(n, n + take)
        assert np.isin(newdates, market_dates).all()
        z["dm"][i, sl] = newdates
        z["S"][i, sl] = (ext_series / old.close.iloc[0]).iloc[:take]
        z["adv"][i, sl] = adv.loc[newdates]
        z["sd"][i, sl] = sd.loc[newdates]
        z["lim"][i, sl] = flag[:take]
        # The old panel ends on Thursday, before the actual market week closes.
        back = np.flatnonzero(dates[:n] >= 20261026)[0]
        z["mk"][i, back : n + take] = np.isin(dates[back : n + take], list(weekends))
    print(
        "Nov splice max adjusted overlap, vol and ADV errors:",
        max(overlaps),
        max(overlap_sd),
        max(overlap_adv),
        flush=True,
    )


def prepare_2025(market, groups=("lowvol",)):
    feat, paths, cal, rc, all_codes, first = load_archive("late")
    # July has no dedicated archive label. Rebase the June rows, using their actual quotes.
    for m in range(1, 13):
        label = "2025" if m == 1 else f"2025-{(6 if m == 7 else m):02d}"
        rows = feat.index[feat.window == label].to_numpy()
        code = feat.code.loc[rows].to_numpy(dtype=str)
        assert len(rows) == len(all_codes) == len(set(code))
        ix = np.searchsorted(all_codes, code)
        month = 202500 + m
        start = np.searchsorted(cal, month * 100 + 1)
        hist = rc[ix, start - 60 : start].astype(float)
        hist -= hist.mean(axis=1, keepdims=True)
        hist[start - first[ix] < 20] = 0
        z = {k: paths[k][rows].copy() for k in FIELDS}
        z.update(
            history=hist,
            first_session=cal[start],
            industry=feat.ind.loc[rows].to_numpy(),
            code=code,
        )
        if m == 7:
            aug = feat.index[feat.window == "2025-08"].to_numpy()
            np.testing.assert_array_equal(code, feat.code.loc[aug].to_numpy())
            for i in range(len(code)):
                ixdate = np.flatnonzero(z["dm"][i] >= month * 100 + 1)
                arow = aug[i]
                adates = paths["dm"][arow]
                dates = z["dm"][i, ixdate]
                overlap, left, right = np.intersect1d(
                    dates, adates[adates > 0], return_indices=True
                )
                if len(overlap) < 5:
                    raise ValueError(f"Unverified July overlap {code[i]}")
                ratio = z["S"][i, ixdate[left[0]]] / paths["S"][arow, right[0]]
                np.testing.assert_allclose(
                    z["S"][i, ixdate[left]],
                    paths["S"][arow, right] * ratio,
                    atol=2e-6,
                    rtol=2e-6,
                )
                for k in ("sd", "adv", "lim", "mk"):
                    np.testing.assert_array_equal(
                        z[k][i, ixdate[left]], paths[k][arow, right]
                    )
                tail = np.flatnonzero(adates > dates[-1])
                for k in FIELDS:
                    a = z[k][i, ixdate].copy()
                    b = paths[k][arow, tail]
                    joined = np.concatenate([a, b * ratio if k == "S" else b])[:260]
                    z[k][i].fill(0)
                    z[k][i, : len(joined)] = joined / a[0] if k == "S" else joined
        if m == 11:
            selected = [v.ravel() for k, v in memberships(z, month) if k in groups]
            extend_november(
                z, np.unique(np.concatenate(selected)), november_quotes(), market
            )
        yield month, z
