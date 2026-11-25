"""Fetch and decode Sina's monthly per-minute ETF archive; never substitute a daily price."""

import ast
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from market_sources import ROOT

CANDIDATES = ("159915", "510300", "510500", "159845", "159939")
CODES = (*CANDIDATES, "159928")  # Consumer ETF retained in the earlier daily archive.
END = pd.Timestamp("2026-11-24")
DATA = ROOT / "data/cn_etf_1430_close"
ARCHIVE = DATA / "sina"
DECODER = "https://raw.githubusercontent.com/akfamily/akshare/688ba21d94b429f178fcb81544d77f8ec8603ba4/akshare/stock/cons.py"
BASE = "https://huggingface.co/datasets/neigezhu/china-etf-1min-ohlcv/resolve/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d/data/etf_1m"
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "client"):
        client = requests.Session()
        client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(total=4, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
            ),
        )
        LOCAL.client = client
    return LOCAL.client


def download(job):
    code, month = job
    symbol = ("sh" if code[0] == "5" else "sz") + code
    folder = ARCHIVE / code
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (month + ".json")
    if dest.exists():
        return
    url = f"https://finance.sina.com.cn/realstock/company/{symbol}/hisdata/{month[:4]}/{month[5:]}.js"
    r = session().get(url, timeout=(10, 30))
    if r.status_code == 404:
        return
    r.raise_for_status()
    match = re.search(r'var\s+MLC_\w+\s*=\s*"([A-Za-z0-9+/=,]*)"', r.text)
    if not match:
        raise ValueError((code, month, r.text[:100]))
    records = [v for v in match[1].split(",") if v]
    if records:
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(records), encoding="ascii")
        tmp.replace(dest)


def decoder():
    src = DATA / "decoder.js"
    if not src.exists():
        r = session().get(DECODER, timeout=30)
        r.raise_for_status()
        tree = ast.parse(r.content.decode("utf-8"))
        body = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "hk_js_decode"
        )
        src.write_text(body, encoding="utf-8")
    return src


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    decoder()
    jobs = []
    for code in CODES:
        old = pd.read_csv(ROOT / "outputs/20261124_cn_fee_objective/fund_quotes" / (code + ".csv"))
        start = max(pd.Timestamp(old.date.iloc[0]), pd.Timestamp("2013-01-01"))
        jobs += [(code, str(m)) for m in pd.period_range(start, END, freq="M")]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, jobs))
    print("archive months", sum(1 for _ in ARCHIVE.glob("*/*.json")), "requested", len(jobs))


if __name__ == "__main__":
    main()
