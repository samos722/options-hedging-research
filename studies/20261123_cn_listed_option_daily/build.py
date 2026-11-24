"""Build annual Parquet files from the exchange archive; preserve field-level missingness."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

from download import END, OUT, connect, contents

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
GREEKS = ("delta", "theta", "gamma", "vega", "rho")
LAST = END.isoformat()


def archive_rows(db, kind):
    for key, status, digest, blob in db.execute(
        "select key,status,sha256,payload from source where kind=? order by key", (kind,)
    ):
        raw = contents(blob)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Checksum failed: {kind} {key}")
        yield key, status, raw


def workbook_rows(raw):
    with ZipFile(io.BytesIO(raw)) as z:
        shared = [s.findtext(".//" + NS + "t") for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = sheet.find(NS + "sheetData")
        for idx, row in enumerate(rows):
            values = {}
            for cell in row:
                col = re.match("[A-Z]+", cell.attrib["r"])[0]
                if cell.get("t") == "inlineStr":
                    value = "".join(cell.itertext())
                else:
                    value = cell.findtext(NS + "v")
                    if cell.get("t") == "s":
                        value = shared[int(value)]
                values[col] = value
            if idx == 0:
                if [values.get(c) for c in "BCDEFGHI"] != ["合约编码", "合约代码", "合约简称", "Delta", "Theta", "Gamma", "Vega", "Rho"]:
                    raise ValueError(f"Unexpected workbook columns: {values}")
            else:
                yield [values.get(c) for c in "BCDEFGHI"]


def save_year(name, year, frame, keys, numeric=()):
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate keys in {name}/{year}")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column].replace({"": None, "-": None, "--": None, "null": None}), errors="raise")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d").astype("datetime64[ms]")
    p = OUT / name / f"{year}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    frame.sort_values(keys).to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(p)


def build_risk(db):
    registry = {}
    for venue in ("SH", "SZ"):
        rows, year = [], None
        fields = ["date", "contract_id", "trading_code", "name", *GREEKS, "implied_volatility"]
        def flush():
            frame = pd.DataFrame(rows, columns=fields)
            frame["underlying"] = frame.trading_code.str[:6]
            save_year(f"risk/{venue}", year, frame, ["date", "contract_id"], [*GREEKS, "implied_volatility"])
        for day, status, raw in archive_rows(db, venue.lower() + "_risk"):
            if status != "ok":
                continue
            if year != day[:4]:
                if rows:
                    flush()
                rows, year = [], day[:4]
            if venue == "SH":
                records = ((r["SECURITY_ID"], r["CONTRACT_ID"], r["CONTRACT_SYMBOL"],
                            *(r[g.upper() + "_VALUE"] for g in GREEKS), r["IMPLC_VOLATLTY"])
                           for r in json.loads(raw)["result"])
            else:
                records = ((*r, None) for r in workbook_rows(raw))
            for ident, trading, name, *values in records:
                ident = str(ident)
                key = (venue, ident)
                if key not in registry:
                    registry[key] = [trading[:6], day, day, trading, trading]
                entry = registry[key]
                if entry[0] != trading[:6]:
                    raise ValueError(f"Underlying changed for {key}")
                entry[2], entry[4] = day, trading
                rows.append((day, ident, trading, name, *values))
        if rows:
            flush()
    listings = []
    for day, status, raw in archive_rows(db, "sh_listing"):
        if status == "ok":
            for row in json.loads(raw)["result"]:
                ident, trading, underlying = row["SECURITY_ID"], row["CONTRACT_ID"], row["UNDERLYING_SECURITY_ID"]
                registry.setdefault(("SH", ident), [underlying, None, None, trading, trading])
                listings.append(row)
    if listings:
        pd.DataFrame(listings).to_parquet(OUT / "sh_listing_terms.parquet", index=False, compression="zstd")
    path = OUT / "contracts.csv"
    with path.with_suffix(".part").open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["venue", "contract_id", "underlying", "first_risk_date", "last_risk_date", "first_trading_code", "last_trading_code"])
        w.writerows([*key, *record] for key, record in sorted(registry.items()))
    path.with_suffix(".part").replace(path)


def cffex_daily(db):
    def sources():
        for _, _, raw in archive_rows(db, "cf_month"):
            with ZipFile(io.BytesIO(raw)) as z:
                for name in sorted(z.namelist()):
                    if re.fullmatch(r"\d{8}_1\.csv", name) and "20191223" <= name[:8]:
                        yield name[:8], z.read(name)
        for key, _, raw in archive_rows(db, "cf_day"):
            yield key, raw
    fields = {"今开盘": "open", "最高价": "high", "最低价": "low", "今收盘": "close",
              "今结算": "settlement", "前结算": "prev_settlement", "成交量": "volume",
              "成交金额": "amount_wan_cny", "持仓量": "open_interest", "持仓变化": "open_interest_change",
              "涨跌1": "close_change", "涨跌2": "settlement_change", "Delta": "delta"}
    rows, year = [], None
    def flush():
        columns = ["date", "contract_id", "product", "call_put", "strike", *fields.values()]
        frame = pd.DataFrame(rows, columns=columns)
        frame["amount_cny"] = pd.to_numeric(frame.amount_wan_cny, errors="coerce") * 10000
        save_year("daily/CFFEX", year, frame, ["date", "contract_id"], ["strike", *fields.values()])
    controls = []
    for date_code, raw in sources():
        if year != date_code[:4]:
            if rows:
                flush()
            rows, year = [], date_code[:4]
        day = f"{year}-{date_code[4:6]}-{date_code[6:]}"
        product = None
        for r in csv.DictReader(io.StringIO(raw.decode("gbk"))):
            ident = r["合约代码"].strip()
            m = re.fullmatch(r"(IO|HO|MO)\d{4}-([CP])-(\d+(?:\.\d+)?)", ident)
            if m:
                product = m[1]
                rows.append([day, ident, *m.groups(), *(r.get(k) for k in fields)])
            elif ident == "小计" and product:
                controls.append([day, product, r["成交量"], r["持仓量"]])
                product = None
            else:
                product = None
    if rows:
        flush()
    pd.DataFrame(controls, columns=["date","product","volume","open_interest"]).to_csv(OUT / "cffex_official_totals.csv", index=False)


def equity_bars(db, venue, registry):
    # Bucket rows on disk before sorting by year. Each contract usually spans two years.
    from tempfile import TemporaryDirectory
    columns = ["date", "contract_id", "underlying", "open", "high", "low", "close", "volume", "amount_cny", "open_interest"]
    with TemporaryDirectory(dir=OUT) as stage:
        writers, handles = {}, []
        try:
            for ident, status, raw in archive_rows(db, venue.lower() + "_bar"):
                if status != "ok":
                    continue
                doc = json.loads(raw)
                market_rows = doc["kline"] if venue == "SH" else doc["data"]["picupdata"]
                underlying = registry.loc[(venue, ident), "underlying"]
                for r in market_rows:
                    if venue == "SH":
                        stamp, o, h, lo, c, vol, amount, oi = r
                        key = str(stamp)
                        day = f"{key[:4]}-{key[4:6]}-{key[6:]}"
                    else:
                        day, o, c, lo, h, _, _, vol, amount = r
                        oi = None
                    if day > LAST:
                        continue
                    year = day[:4]
                    if year not in writers:
                        handle = (Path(stage) / f"{year}.csv").open("w", encoding="utf-8", newline="")
                        handles.append(handle)
                        writers[year] = csv.writer(handle)
                    writers[year].writerow([day, ident, underlying, o, h, lo, c, vol, amount, oi])
        finally:
            for handle in handles:
                handle.close()
        for path in sorted(Path(stage).glob("*.csv")):
            frame = pd.read_csv(path, names=columns, dtype={"contract_id": str, "underlying": str})
            save_year(f"daily/{venue}", path.stem, frame, ["date", "contract_id"], columns[3:])


def build_totals(db):
    rows = []
    for venue in ("SH", "SZ"):
        for day, status, raw in archive_rows(db, venue.lower()+"_totals"):
            if status != "ok":
                continue
            doc = json.loads(raw)
            if venue == "SH":
                for r in doc["result"]:
                    if re.fullmatch(r"\d{6}", str(r["SECURITY_CODE"])):
                        rows.append([day,venue,r["SECURITY_CODE"],r["TOTAL_VOLUME"],r["CALL_VOLUME"],r["PUT_VOLUME"],
                                     r["LEAVES_QTY"],r["LEAVES_CALL_QTY"],r["LEAVES_PUT_QTY"],r["TOTAL_MONEY"]])
            else:
                for r in doc[0]["data"]:
                    code = re.search(r"\d{6}",r["bdzqdm"])
                    if code:
                        assert day == r["jyrq"]
                        rows.append([day,venue,code[0],r["zcjl"],r["kzjysl"],r["kdjysl"],r["wpchysl"],r["kzccsl"],r["kdccsl"],r["zcjje"]])
    columns = ["date","venue","underlying","volume","call_volume","put_volume","open_interest","call_open_interest","put_open_interest","amount_wan_cny"]
    f = pd.DataFrame(rows,columns=columns)
    for c in columns[3:]:
        f[c] = f[c].astype("string").str.replace(",", "",regex=False)
    for year,g in f.groupby(f.date.str[:4]):
        save_year("market_totals",year,g.copy(),columns[:3],columns[3:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["risk","cffex","bars","totals"])
    args = p.parse_args()
    with connect() as db:
        if args.stage == "risk":
            build_risk(db)
        elif args.stage == "cffex":
            cffex_daily(db)
        elif args.stage == "totals":
            build_totals(db)
        else:
            registry = pd.read_csv(OUT / "contracts.csv", dtype=str).set_index(["venue","contract_id"])
            for venue in ("SH","SZ"):
                equity_bars(db,venue,registry)
