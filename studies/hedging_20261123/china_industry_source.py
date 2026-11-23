"""Recover the dated CAPCO publication and its two issuer classifications from the public archive."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from functools import lru_cache
import json
import re
import subprocess
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import pandas as pd
import requests

from provider_audit import OUT
from split_policy import HERE

ROOT = OUT / "china_industry_capco"
SITE = "https://www.capco.org.cn/"
INDEX = SITE + "#/services/articleList?parentId=147&categoryId=127&expanded=116"
VINTAGES = {
    "2023H1": ("2024-02-08", "46318a4cc28644fc9504c761540dc241"),
    "2023H2": ("2024-04-03", "0ca8986fa29344898e01e24b27948051"),
    "2024H1": ("2024-09-30", "7ec325221eb64b409772b5527c7f16a5"),
    "2024H2": ("2025-04-18", "a34890d258e6473b8b61593ffeb8a9cf"),
    "2025H1": ("2025-09-30", "29adc9e66d844d6fba0001bb2cdc529c"),
}
MANIFEST = HERE / "china_industry_sources.csv"


def retrieve(path, url, magic):
    if path.exists():
        data = path.read_bytes()
    else:
        res = requests.get(url, timeout=(12, 60))
        res.raise_for_status()
        if urlsplit(res.url).hostname != urlsplit(url).hostname:
            raise ValueError(f"unexpected CAPCO distribution host for {url}")
        data = res.content
        if not data.startswith(magic):
            raise ValueError(f"unexpected content for {url}")
        staging = path.with_suffix(path.suffix + ".tmp")
        staging.write_bytes(data)
        staging.replace(path)
    if not data.startswith(magic):
        raise ValueError(f"invalid local source {path}")
    return data


def fetch(vintage):
    folder = ROOT / vintage
    folder.mkdir(parents=True, exist_ok=True)
    day, article_id = VINTAGES[vintage]
    article = SITE + f"dataFile/zsxfb/hyfl/hyfljg/{article_id}.js"
    raw = retrieve(folder / "article.js", article, b"export const allData")
    meta = json.loads(raw.decode().split("=", 1)[1].strip().rstrip(";"), strict=False)
    title = vintage[:4] + ("年上半年" if vintage.endswith("1") else "年下半年") + "上市公司行业分类结果"
    if (meta["date"], meta["title"], meta["source"]) != (day, title, "中国上市公司协会"):
        raise ValueError(f"unexpected publication metadata for {vintage}")
    records = []
    for mode, label in (("code", "按股票代码排序"), ("industry", "按行业排序")):
        anchors = BeautifulSoup(meta["text"], "html.parser").select("a[href]")
        links = [a["href"].strip() for a in anchors if label in a.get_text(strip=True)]
        if len(links) != 1 or urlsplit(links[0]).hostname != "sp.capco.org.cn":
            raise ValueError(f"expected one CAPCO {label} attachment")
        path = folder / (mode + ".pdf")
        pdf = retrieve(path, links[0], b"%PDF")
        records.append(dict(vintage=vintage, published=day, sort=mode, article=article,
                            article_sha256=sha256(raw).hexdigest(), url=links[0], bytes=len(pdf),
                            sha256=sha256(pdf).hexdigest(), retrieved_utc=datetime.fromtimestamp(
                                path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")))
        subprocess.run(["pdftotext", "-layout", str(path), str(path.with_suffix(".txt"))], check=True)
    return records


SECURITY = re.compile(r"(?<![0-9A-Za-z])([0-9]{6})(?![0-9])")
DIVISION = re.compile(r"(?<!\S)([0-9]{2})(?!\S)")


def extract(text, mode):
    out = {}
    for page in text.split("\f"):
        division = None
        for line in page.splitlines():
            symbol = SECURITY.search(line)
            segment = line if not symbol else (
                line[symbol.end():] if mode == "code" else line[:symbol.start()]
            )
            labels = DIVISION.findall(segment)
            if labels:
                division = int(labels[-1])
            if symbol:
                if (mode == "code" and len(labels) != 1) or division is None:
                    raise ValueError(f"ambiguous classification row {line}")
                if symbol[1] in out:
                    raise ValueError(f"duplicate issuer {symbol[1]}")
                out[symbol[1]] = division
    return out


@lru_cache(maxsize=5)
def classifications(vintage):
    records = pd.read_csv(MANIFEST).query("vintage == @vintage").set_index("sort")
    maps = []
    for mode in ("code", "industry"):
        pdf = ROOT / vintage / (mode + ".pdf")
        if sha256(pdf.read_bytes()).hexdigest() != records.loc[mode, "sha256"]:
            raise ValueError(f"unverified source {pdf}")
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode()
        maps.append(extract(text, mode))
    if len(maps[0]) < 5000 or maps[0] != maps[1]:
        raise ValueError(f"the two official sort orders disagree in {vintage}")
    return maps[0]


def known_codes(date, names):
    day = str(pd.Timestamp(date).date())
    if day > "2026-04-03":
        raise ValueError("a later CAPCO vintage must be sourced for this period")
    valid = [v for v, (pub, _) in VINTAGES.items() if pub < day]
    vintage = valid[-1] if valid else None
    lookup = classifications(vintage) if vintage else {}
    return vintage or "unavailable", [lookup.get(code, -1) for code in names]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.parse_args()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        receipts = [r for group in pool.map(fetch, VINTAGES) for r in group]
    rows = pd.DataFrame(receipts)
    if MANIFEST.exists():
        prior = pd.read_csv(MANIFEST)
        assert prior.sha256.tolist() == rows.sha256.tolist(), "CAPCO vintage changed"
    if not MANIFEST.exists():
        rows.to_csv(MANIFEST, index=False)
    print({v: len(classifications(v)) for v in VINTAGES})
