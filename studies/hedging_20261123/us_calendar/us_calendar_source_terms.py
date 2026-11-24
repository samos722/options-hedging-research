"""Verified WRB contract continuation and source for endpoint-only stock rules."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from subprocess import check_output
import numpy as np
import pandas as pd
import requests
from us_bands.us_band_close_2021 import repair_quotes
from us_calendar.us_calendar_source_recovery import PRIVATE
from us_market_data.us_later_source_2023 import adjust_special
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import load, raw, sized
from us_option_pilot import source_connection

TERMS = {"2025-06-12": (50, 100)}
ENDPOINT = {"2023-02-01": (100,), "2025-04-01": (50, 100)}
DOCUMENTS = {
    "box207146": "https://boxexchange.com/assets/BOXOnnMemo207146.pdf",
    "issuer": "https://s21.q4cdn.com/514440399/files/doc_news/2025/06/1/W-R-Berkley-Corporation-Declares-Special-Dividend-and-Increases-Regular-Quarterly-Cash-Dividend-12-5-2025.pdf",
}


def documents(fetch):
    root = PRIVATE / "wrb"
    root.mkdir(exist_ok=True, parents=True)
    import re

    for tag, url in DOCUMENTS.items():
        path = root / (tag + ".pdf")
        meta = path.with_suffix(".json")
        if fetch and not meta.is_file():
            r = requests.get(
                url,
                timeout=(10, 45),
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36"
                },
            )
            r.raise_for_status()
            assert r.content.startswith(b"%PDF")
            path.write_bytes(r.content)
            meta.write_text(
                json.dumps(
                    dict(
                        url=url,
                        sha256=sha256(r.content).hexdigest(),
                        retrieved=pd.Timestamp.now(tz="UTC").isoformat(),
                    ),
                    indent=2,
                )
            )
        assert (
            sha256(path.read_bytes()).hexdigest()
            == json.loads(meta.read_text())["sha256"]
        )
        text = " ".join(
            check_output(["pdftotext", "-layout", str(path), "-"]).decode().split()
        )
        if tag == "box207146":
            for token in ["56697", "06/23/2025", "100 W. R. Berkley", "June 30, 2025"]:
                assert token.lower() in text.lower(), token
            assert re.search(
                r"74\.50\s+07/18/2025\s+WRB\s+C/P\s+74(?:\.00)?\s+07/18/2025", text
            ), text[-900:]
        else:
            for token in [
                "50 cents per share",
                "9 cents per share",
                "June 30, 2025",
                "June 23, 2025",
            ]:
                assert token.lower() in text.lower(), token


def load_special(start, n):
    if n not in TERMS.get(start, []):
        raise ValueError((start, n))
    documents(False)
    z, b, qty, meta = original(start, n)
    j = b[b.ticker.eq("WRB")].iloc[0]
    spot = raw(start)[5]
    ids = spot[spot.permno.eq(j.permno) & spot.date.isin(z.dates.strftime("%Y-%m-%d"))]
    assert (
        len(ids) == 11 and ids.cusip.eq("08442310").all() and j.exdate == "2025-07-18"
    )
    terms = (
        "WRB",
        int(j.optionid),
        74.5,
        0.5,
        0.09,
        "2025-06-12",
        "2025-06-23",
        "2025-06-30",
        56697,
    )
    assert adjust_special(z, b, terms, PRIVATE) == 56697
    assert z.market_status == "complete" and sum(z.issue_counts.values()) == 0
    return (
        z,
        qty,
        meta | dict(status="complete", certificate="OCC56697"),
        z.special_cash_proofs,
    )


def original(start, n):
    folder = CACHE / start[:4] / start
    proof = json.loads((folder / "preclose_checked.json").read_text())
    assert (
        proof["source_sha256"]
        == sha256((folder / "preclose.csv").read_bytes()).hexdigest()
    )
    assert (
        proof["validated_rows"]
        == json.loads((folder / "preclose.json").read_text())["rows"]
    )
    z, b = load(start, n, "preclose")
    assert z.preclose_ready and z.etf_preclose_ready and z.names == list(b.index)
    np.testing.assert_allclose(z.stock_close, z.om_stock_close, rtol=0, atol=0.01000001)
    _, qty, status = next(x for x in sized(z, b) if x[0] == "oi_10pct")
    assert status == "formed" and np.all(
        (qty >= 1) & (qty <= np.floor(0.1 * b.prior_oi.to_numpy()))
    )
    z.block_unknown_capacity = True
    return (
        z,
        b,
        qty,
        dict(
            start=start,
            names=n,
            terminal=z.dates[-1].date().isoformat(),
            source_sha256=proof["source_sha256"],
            original_status=z.market_status,
        ),
    )


def load_endpoint(start, n):
    if n not in ENDPOINT.get(start, []):
        raise ValueError((start, n))
    z, b, q, meta = original(start, n)
    opts = raw(start)[2]
    checks = (
        repair_quotes(z, b, root=PRIVATE / "close")
        if "stock_quote_activity" in z.market_status
        else []
    )
    assert all(c["use"] != "unresolved" for c in checks)
    invalid = ~(z.option_bid.ge(0) & z.option_ask.gt(0) & z.option_ask.ge(z.option_bid))
    assert not invalid.iloc[[0, -1]].to_numpy().any()
    for symbol in z.names:
        r = b.loc[symbol]
        table = opts[opts.optionid.eq(r.optionid)].set_index("date")
        assert (
            table.index.is_unique
            and table.secid.eq(r.secid).all()
            and table.cp_flag.eq("C").all()
        )
        assert (
            table.ss_flag.astype(int).eq(0).all() and table.contract_size.eq(100).all()
        )
        assert (
            table.exdate.eq(r.exdate).all()
            and table.strike_price.eq(r.strike_price).all()
        )
        if len(table) != 11:
            assert start == "2023-02-01" and r.ticker == "SYY" and len(table) == 10
            assert set(z.dates.strftime("%Y-%m-%d")) - set(table.index) == {
                "2023-02-07"
            }
            # The archive has no previous-session row at the next cutoff. Use its original lag.
            day = pd.Timestamp("2023-02-08")
            assert (
                not z.preclose_used.at[day, symbol]
                and z.signal_preclose.at[day, symbol]
                == z.delta.at[pd.Timestamp("2023-02-06"), symbol]
            )
    unresolved = {r for r, v in z.issue_counts.items() if v}
    assert unresolved <= {"contract_or_row", "option_quote", "stock_quote_activity"}
    z.option_marks_valid = ~invalid
    return (
        z,
        q,
        meta
        | dict(
            status="identified_terminal",
            missing_or_invalid_option_cells=int(invalid.to_numpy().sum()),
            missing_daily_wealth_dates=int(invalid.any(axis=1).sum()),
        ),
        checks,
    )


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("action", choices=["fetch", "offline"])
    args = a.parse_args()
    if args.action == "fetch":
        documents(True)
    from contextlib import nullcontext

    with source_connection() if args.action == "fetch" else nullcontext():
        for d, ns in {**TERMS, **ENDPOINT}.items():
            for n in ns:
                print(
                    (load_special if d in TERMS else load_endpoint)(d, n)[2], flush=True
                )
