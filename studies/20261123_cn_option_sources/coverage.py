# /// script
# requires-python = ">=3.10"
# dependencies = ["openpyxl>=3.1,<4", "requests>=2.31,<3"]
# ///
"""Inventory dated A-share option records and check one daily bar per added ETF."""
import csv
import hashlib
import io
import json
import math
import re
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests
from openpyxl import load_workbook
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "outputs/data_validation_20261123"
CACHE = ROOT / "outputs" / HERE.name
ORIGINAL = HERE.parent / "hedging_20261123/delta_bands/china_etf_iv_source.csv"
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=0.6,
                                                       status_forcelist=(429, 502, 503, 504))))
SSE = "https://query.sse.com.cn/commonQuery.do"
SZSE = "https://www.szse.cn/api/market/ssjjhq/getHistoryData"
SINA = "https://stock.finance.sina.com.cn/futures/api/jsonp_v2.php//StockOptionDaylineService.getSymbolInfo"


def signed(path, receipt):
    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if digest != json.loads(receipt.read_text(encoding="utf-8"))["sha256"]:
        raise ValueError(f"Source checksum mismatch: {path}")
    return body, digest


def response(name, url, params, referer, jsonp=False):
    """Archive a parseable response together with its retrieval URL and checksum."""
    path = CACHE / (name + ".raw")
    receipt = path.with_suffix(".json")
    prepared = requests.Request("GET", url, params=params).prepare().url
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8"))["url"] != prepared:
            raise ValueError(f"Unexpected cached source: {name}")
        body, digest = signed(path, receipt)
    else:
        reply = SESSION.get(prepared, headers={"Referer": referer, "User-Agent": "Mozilla/5.0"},
                            timeout=(8, 25))
        reply.raise_for_status()
        body = reply.content
        digest = hashlib.sha256(body).hexdigest()
    if jsonp:
        text = body.decode("utf-8")
        data = json.loads(text[text.index("([") + 1:text.rindex("])") + 1])
    else:
        data = json.loads(body)
    if url == SSE and not data.get("result"):
        raise ValueError(f"Empty exchange risk sheet: {name}")
    if url == SZSE and (data.get("code") != "0" or data["data"].get("code") != params["code"]):
        raise ValueError(f"Exchange did not return the requested contract: {name}")
    if not receipt.exists():
        path.write_bytes(body)
        receipt.write_text(json.dumps(dict(url=prepared, sha256=digest,
                                          retrieved_utc=datetime.now(timezone.utc).isoformat()),
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    return data, digest


def finite(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def positive(value):
    return finite(value) and float(value) > 0


def date_inventory(day, reference):
    compact = day.replace("-", "")
    folder = OLD / "cffex_index_iv_mark"
    path = folder / f"hqsj_rtj_{compact[:6]}_{compact[6:]}_{compact}_1.csv"
    body, digest = signed(path, path.with_suffix(".csv.json"))
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(body.decode("gbk"))):
        code = row["合约代码"]
        match = re.fullmatch(r"(IO|HO|MO)\d{4}-[CP]-\d+(?:\.\d+)?", code)
        if match:
            groups[match[1]].append(row)
    assert set(groups) == {"HO", "IO", "MO"}
    counts = []
    for product, rows in groups.items():
        assert len({r["合约代码"] for r in rows}) == len(rows)
        counts.append(dict(date=day, exchange="CFFEX", product=product, contracts=len(rows),
                           traded_with_prices=sum(all(positive(r[f]) for f in ("今收盘", "今结算", "成交量"))
                                                  for r in rows),
                           numeric_delta=sum(finite(r["Delta"]) for r in rows), source_sha256=digest))

    path = OLD / f"china_szse_option_source/risk_{day}.xlsx"
    body, sz_digest = signed(path, path.with_suffix(".json"))
    assert sz_digest == reference["risk_sheet_sha"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(io.BytesIO(body), read_only=True, data_only=True)
        try:
            sheet = book.active
            sheet.reset_dimensions()
            values = sheet.values
            header = next(values)
            sz_rows = [dict(zip(header, row)) for row in values]
        finally:
            book.close()
    assert len(sz_rows) == int(reference["all_market_rows"])
    sh, sh_digest = response(f"sse_risk_{day}", SSE,
                             {"sqlId": "SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L", "trade_date": compact},
                             "https://www.sse.com.cn/")
    sh_rows = sh["result"]
    assert sh_rows and all(r["TRADE_DATE"] == day for r in sh_rows)
    samples = []
    for exchange, raw, code_key, id_key, delta_key, fingerprint in [
        ("SSE", sh_rows, "CONTRACT_ID", "SECURITY_ID", "DELTA_VALUE", sh_digest),
        ("SZSE", sz_rows, "合约代码", "合约编码", "Delta", sz_digest),
    ]:
        assert len({r[id_key] for r in raw}) == len(raw)
        products = defaultdict(list)
        for row in raw:
            products[row[code_key][:6]].append(row)
        expected = ({"510050", "510300", "510500", "588000", "588080"} if exchange == "SSE"
                    else {"159901", "159915", "159919", "159922"})
        if set(products) != expected:
            raise ValueError(f"Review the product list for {exchange} on {day}: {sorted(products)}")
        for product, rows in sorted(products.items()):
            counts.append(dict(date=day, exchange=exchange, product=product, contracts=len(rows),
                               numeric_delta=sum(finite(r[delta_key]) for r in rows),
                               positive_iv=(sum(positive(r["IMPLC_VOLATLTY"]) for r in rows)
                                            if exchange == "SSE" else ""), source_sha256=fingerprint))
            if day == "2026-11-16" and product != "159915":
                eligible = [r for r in rows if r[code_key].startswith(product + "C2612M")
                            and finite(r[delta_key])]
                chosen = min(eligible, key=lambda r: (abs(float(r[delta_key]) - 0.5), r[code_key]))
                samples.append(sample_price(day, exchange, product, chosen[code_key], str(chosen[id_key])))
    return counts, samples


def sample_price(day, exchange, product, contract, ident):
    if exchange == "SZSE":
        data, digest = response("szse_bar_" + ident, SZSE, dict(code=ident, marketId=70, cycleType=32,
                                moduleType="realoption"), "https://www.szse.cn/option/quotation/delay/marketprice/index.html")
        assert data["code"] == "0" and data["data"]["code"] == ident
        series = [(r[0], r[1], r[2], r[3], r[4], r[7]) for r in data["data"]["picupdata"] if r[0] == day]
        source = "SZSE"
    else:
        data, digest = response("sina_bar_" + ident, SINA, dict(symbol="CON_OP_" + ident),
                                "https://stock.finance.sina.com.cn/option/quotes.html", jsonp=True)
        series = [[r[k] for k in ("d", "o", "c", "l", "h", "v")] for r in data if r["d"] == day]
        source = "Sina"
    assert len(series) <= 1
    valid = False
    if series:
        _, opening, close, low, high, volume = series[0]
        o, c, lo, hi = map(float, (opening, close, low, high))
        valid = 0 < lo <= min(o, c) <= max(o, c) <= hi and positive(volume)
    return dict(date=day, product=product, contract=contract, contract_id=ident, price_source=source,
                day_bar_found=int(bool(series)), positive_volume_valid_ohlc=int(valid), source_sha256=digest)


def write_table(name, rows, columns):
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns.split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ORIGINAL.open(encoding="utf-8") as handle:
        days = [r for r in csv.DictReader(handle) if r["mode"] == "listed_bracket"]
    assert len(days) == len({r["date"] for r in days}) == 15
    inventory, samples = [], []
    for reference in days:
        counts, checks = date_inventory(reference["date"], reference)
        inventory.extend(counts)
        samples.extend(checks)
    write_table("coverage.csv", inventory, "date exchange product contracts traded_with_prices numeric_delta positive_iv source_sha256")
    write_table("price_samples.csv", samples, "date product contract contract_id price_source day_bar_found positive_volume_valid_ohlc source_sha256")
