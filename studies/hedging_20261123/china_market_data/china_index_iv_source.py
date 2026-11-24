"""Source the China Financial Futures Exchange's dated CSI 300 option price proxy."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.special import ndtr

from delta_bands import DATA
from provider_audit import OUT

CACHE = OUT / "cffex_index_iv_mark"
BASE = "http://www.cffex.com.cn/sj"
FIELDS = {"close": "今收盘", "settlement": "今结算"}


def artifact(url):
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / url.removeprefix(BASE + "/").replace("/", "_")
    meta = path.with_suffix(path.suffix + ".json")
    if path.exists():
        body = path.read_bytes()
        ref = json.loads(meta.read_text())
        assert ref["url"] == url and ref["sha256"] == sha256(body).hexdigest()
        return body, ref
    res = requests.get(url, timeout=20)
    res.raise_for_status()
    body = res.content
    valid = {".csv": "合约代码".encode("gbk"), ".xml": b"<?xml", ".zip": b"PK"}
    if not body.lstrip().startswith(valid[path.suffix]):
        raise ValueError(f"Exchange returned an unexpected file for {url}")
    ref = dict(
        url=url,
        sha256=sha256(body).hexdigest(),
        bytes=len(body),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
    )
    meta.write_text(json.dumps(ref, indent=2))
    path.write_bytes(body)
    return body, ref


def pair_vol(g, days):
    g = g.pivot(index="strike", columns="kind", values=["price", "volume"]).dropna()
    g = g[(g > 0).all(axis=1)]
    if g.empty or not {"C", "P"}.issubset(g["price"].columns):
        return None
    strikes = g.index.to_numpy()
    call, put = g["price"]["C"].to_numpy(), g["price"]["P"].to_numpy()
    fwd = strikes + call - put
    valid = (fwd > 0) & (call < fwd) & (put < strikes)
    if not valid.any():
        return None
    idx = np.flatnonzero(valid)
    volume = g["volume"].sum(axis=1).to_numpy()
    winner = idx[
        np.lexsort((strikes[idx], -volume[idx], np.abs(call[idx] - put[idx])))[0]
    ]
    k, c, p, f = strikes[winner], call[winner], put[winner], fwd[winner]

    def error(vol):
        v = vol * np.sqrt(days / 365)
        d1 = np.log(f / k) / v + v / 2
        return f * (2 * ndtr(d1) - 1) - k * (2 * ndtr(d1 - v) - 1) - c - p

    upper = 2.0
    while error(upper) < 0:
        upper *= 2
    vol = brentq(error, 1e-10, upper, xtol=1e-13)
    assert abs(error(vol)) < 1e-6
    return dict(
        days=days, strike=k, forward=f, call=c, put=p, iv=vol, pairs=int(valid.sum())
    )


def at_date(date, monthly):
    d = pd.Timestamp(date)
    month, day, dt = d.strftime("%Y%m"), d.strftime("%d"), d.strftime("%Y%m%d")
    csvname = f"{dt}_1.csv"
    quotes, cq = artifact(f"{BASE}/hqsj/rtj/{month}/{day}/{csvname}")
    terms, ct = artifact(f"{BASE}/jycs/{month}/{day}/index.xml")
    rows = list(ElementTree.fromstring(terms).iter("INDEX"))
    assert rows and all(x.findtext("TRADING_DAY") == dt for x in rows)
    reference = {
        x.findtext("INSTRUMENT_ID"): x for x in rows if x.findtext("PRODUCT_ID") == "IO"
    }
    frame = pd.read_csv(BytesIO(quotes), encoding="gbk")
    io = frame[
        frame["合约代码"].str.match(r"^IO\d{4}-[CP]-\d+(?:\.\d+)?$", na=False)
    ].copy()
    ids = io["合约代码"]
    assert ids.is_unique and len(io) > 40 and all(i in reference for i in ids)
    assert all(
        reference[i].findtext("OPEN_DATE")
        <= dt
        <= reference[i].findtext("END_TRADING_DAY")
        for i in ids
    )
    if monthly is not None:
        with ZipFile(BytesIO(monthly)) as z:
            assert z.read(csvname) == quotes
    expiry = pd.to_datetime(
        [reference[i].findtext("END_TRADING_DAY") for i in ids], format="%Y%m%d"
    )
    io["days"] = (expiry - d).days
    matches = [re.fullmatch(r"IO\d{4}-([CP])-(\d+(?:\.\d+)?)", i) for i in ids]
    io["kind"] = [m[1] for m in matches]
    io["strike"] = [float(m[2]) for m in matches]
    io["volume"] = pd.to_numeric(io["成交量"], errors="raise")
    age = io.days.between(1, 100)
    results = []
    for name, fld in FIELDS.items():
        io["price"] = pd.to_numeric(io[fld], errors="coerce")
        vols = {days: pair_vol(g, days) for days, g in io[age].groupby("days")}
        valid = [days for days, v in vols.items() if v]
        under = [i for i in valid if i <= 30]
        above = [i for i in valid if i >= 30]
        row = dict(
            date=date,
            quote=name,
            io_contracts=len(io),
            csv_sha256=cq["sha256"],
            xml_sha256=ct["sha256"],
            csv_url=cq["url"],
            xml_url=ct["url"],
            monthly_match=monthly is not None,
            status="no_bracket",
        )
        if under and above:
            lo, hi = max(under), min(above)
            a, b = vols[lo], vols[hi]
            weight = 0 if lo == hi else (30 - lo) / (hi - lo)
            vari = ((1 - weight) * a["iv"] ** 2 * lo + weight * b["iv"] ** 2 * hi) / 30
            row.update(status="covered", iv30=np.sqrt(vari))
            for tag, leg in (("short", a), ("long", b)):
                for key in ("days", "iv", "pairs"):
                    row[tag + "_" + key] = leg[key]
        results.append(row)
    return results


def run():
    f = pd.read_csv(DATA / "china_stress_assignment_2026_windows.csv.gz")
    dates = sorted(set(f.signal) | set(f.terminal))
    months = sorted({pd.Timestamp(d).strftime("%Y%m") for d in dates})
    # The monthly archive for the study's last month has not closed at the source vintage.
    complete = [m for m in months if m < "202611"]
    with ThreadPoolExecutor(3) as executor:
        archives = dict(
            zip(
                complete,
                executor.map(
                    lambda m: artifact(f"{BASE}/historysj/{m}/zip/{m}.zip")[0], complete
                ),
            )
        )
    with ThreadPoolExecutor(4) as executor:
        days = list(
            executor.map(
                lambda d: at_date(d, archives.get(d[:7].replace("-", ""))), dates
            )
        )
    out = pd.DataFrame([r for pair in days for r in pair])
    out.to_csv(DATA / "china_index_iv_source.csv", index=False, float_format="%.12g")
    print(out.groupby(["quote", "status", "monthly_match"]).size().to_string())


if __name__ == "__main__":
    run()
