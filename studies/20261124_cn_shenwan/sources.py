"""Download publisher workbooks, the publisher's current indices and a dated comparison archive."""

import hashlib
import io
import json
import ssl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import certifi
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / HERE.name
OUT = ROOT / "data" / "cn_963_shenwan"
PUBLISHER = "https://www.swsresearch.com"
BASE = PUBLISHER + "/swindex/pdf/SwClass2021/"
API = PUBLISHER + "/institute-sw/api/index_publish/details/component_stocks/"
ARCHIVE = "https://huggingface.co/datasets/kinokokkaa/ashare-shsz-market-data/resolve/b6743cfbd45a92fa17c55e542c9a028688d4ecd1/data/sources/shenwan_industry.zip"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": PUBLISHER + "/institute_sw/allIndex/downloadCenter/industryType",
}
FILES = {
    "members.xls": "StockClassifyUse_stock.xls",
    "dictionary.xls": "SwClassCode_2021.xls",
    "src_SwClass2021-SwClassCode_2014.xls": "SwClassCode_2014.xls",
}


def download():
    CACHE.mkdir(parents=True, exist_ok=True)
    ca = CACHE / "ca.pem"
    if not ca.exists():
        r = requests.get(
            "https://cacerts.digicert.com/GeoTrustG2TLSCNRSA4096SHA2562022CA1.crt", timeout=20
        )
        r.raise_for_status()
        ca.write_bytes(
            Path(certifi.where()).read_bytes() + b"\n" + ssl.DER_cert_to_PEM_cert(r.content).encode()
        )

    def fetch(name, url):
        dest = CACHE / name
        if dest.exists():
            return
        r = requests.get(url, headers=HEADERS, verify=str(ca), timeout=35)
        r.raise_for_status()
        if name.endswith(".xls"):
            pd.read_excel(io.BytesIO(r.content), nrows=1)
        if name.endswith(".json"):
            data = r.json()["data"]
            assert data["count"] == len(data["results"]) and data["next"] is None
        dest.write_bytes(r.content)

    for name, path in FILES.items():
        fetch(name, BASE + path)
    fetch("shenwan_industry.zip", ARCHIVE)
    with ZipFile(CACHE / "shenwan_industry.zip") as z:
        cat = pd.read_parquet(io.BytesIO(z.read("shenwan_industry/2026-10/industry_catalog.parquet")))
    ids = cat.loc[cat.level.eq(1), "industry_index"].unique()
    assert len(ids) == 31
    index_urls = {f"index_{i}.json": f"{API}?swindexcode={i}&page=1&page_size=10000" for i in ids}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda x: fetch(*x), index_urls.items()))
    urls = {**{k: BASE + v for k, v in FILES.items()}, "shenwan_industry.zip": ARCHIVE, **index_urls}
    manifest = {
        k: {"url": v, "sha256": hashlib.sha256((CACHE / k).read_bytes()).hexdigest()}
        for k, v in urls.items()
    }
    (CACHE / "downloaded.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if (HERE / "source_hashes.json").exists():
        expected = json.loads((HERE / "source_hashes.json").read_text(encoding="utf-8"))
        assert expected == manifest, (
            "Publisher has refreshed a file; select the saved vintage for reproduction."
        )


if __name__ == "__main__":
    download()
