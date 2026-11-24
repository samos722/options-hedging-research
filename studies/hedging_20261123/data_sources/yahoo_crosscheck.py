"""Secondary current-snapshot check, preserving Yahoo chart response bytes locally."""
import hashlib
import json
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pandas as pd
import yfinance as yf
from curl_cffi import requests

from provider_audit import OUT


class RecordingSession(requests.Session):
    def request(self, method, url, **kwargs):
        response = super().request(method, url, **kwargs)
        if "/v8/finance/chart/" in url:
            raw = response.content
            digest = hashlib.sha256(raw).hexdigest()
            target = OUT/"yahoo_raw"/(digest+".json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            # No cookie endpoints, tokens, headers or account identifiers are saved.
            query = {k: v for k, v in kwargs.get("params", {}).items() if k != "crumb"}
            entry = dict(source_url=urlsplit(url)._replace(query="", fragment="").geturl(),
                query=query, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                response_status=response.status_code, bytes=len(raw), sha256=digest,
                parser="yfinance "+yf.__version__, source_vintage="current snapshot",
                use="Local research cross-check; not redistributed")
            with (OUT/"yahoo_manifest.jsonl").open("a") as f:
                f.write(json.dumps(entry)+"\n")
        return response


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for symbol in ("000155.SZ", "000938.SZ", "300180.SZ", "300308.SZ", "002434.SZ", "510500.SS", "159915.SZ"):
        file = OUT/("yahoo_"+symbol+".csv")
        if file.exists():
            d = pd.read_csv(file, index_col=0, parse_dates=True)
        else:
            ticker = yf.Ticker(symbol, session=RecordingSession(impersonate="chrome"))
            d = ticker.history(start="2013-01-01", end="2026-10-31", auto_adjust=False,
                back_adjust=False, repair=False, actions=True, keepna=True, timeout=20)
            if d.empty:
                summary.append(dict(symbol=symbol, status="empty_response"))
                continue
            assert d.index.is_unique
            d.to_csv(file)
        summary.append(dict(symbol=symbol, status="downloaded", rows=len(d),
                            first_date=str(d.index.min()), last_date=str(d.index.max()),
                            zero_volume=int(d.Volume.eq(0).sum()),
                            splits=int(d["Stock Splits"].ne(0).sum()), dividends=int(d.Dividends.ne(0).sum())))
        print(symbol, len(d), str(d.index.max()), flush=True)
    pd.DataFrame(summary).to_csv(OUT/"yahoo_coverage.csv", index=False)


if __name__ == "__main__":
    run()
