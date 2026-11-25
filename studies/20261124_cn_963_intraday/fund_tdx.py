"""Read the published TDX historical minute feed with pytdx 1.72 (optional data dependency)."""

import json
import numpy as np

from fund_minutes import DATA

HOSTS = [("180.153.18.170", 7709), ("180.153.18.172", 80)]


def minute(code, day, raw_close, volume, low, high):
    dest = DATA / "tdx" / code / (day.strftime("%Y%m%d") + ".json")
    if not dest.exists():
        from pytdx.hq import TdxHq_API

        dest.parent.mkdir(parents=True, exist_ok=True)
        for host, port in HOSTS:
            api = TdxHq_API()
            try:
                if not api.connect(host, port, time_out=7):
                    continue
                bars = api.get_history_minute_time_data(
                    int(code.startswith("5")), code, int(day.strftime("%Y%m%d"))
                )
                if not bars or len(bars) != 240:
                    continue
                # These ETFs quote in thousandths. The client decodes the wire integer in hundredths.
                prices = [round(b["price"] / 10, 3) for b in bars]
                lots = [b["vol"] for b in bars]
                if abs(prices[-1] - raw_close) > 0.00051 or abs(sum(lots) * 100 - volume) > max(
                    200, volume * 0.0001
                ):
                    continue
                doc = dict(code=code, date=day.strftime("%Y-%m-%d"), prices=prices, lots=lots)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(doc, separators=(",", ":")), encoding="ascii")
                tmp.replace(dest)
                break
            finally:
                api.disconnect()
    if not dest.is_file():
        return np.nan
    doc = json.loads(dest.read_bytes())
    p = doc["prices"]
    assert doc["date"] == str(day.date()) and doc["code"] == code and len(p) == 240
    assert abs(p[-1] - raw_close) < 0.00051 and abs(sum(doc["lots"]) * 100 - volume) <= max(
        200, volume * 0.0001
    )
    # 09:31..11:30 followed by 13:01..15:00. 14:30 is the 210th observation.
    assert low - 0.00101 <= p[209] <= high + 0.00101
    return p[209]
