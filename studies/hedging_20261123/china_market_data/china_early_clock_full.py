"""Checkpoint eleven business days for three books; cap the direct feed at two reader connections."""

from concurrent.futures import ThreadPoolExecutor
from time import sleep

from china_market_data.china_early_clock import STARTS, book
from china_market_data.china_early_clock_probe import HOST, market_ticks, tdx_library


def collect(jobs):
    api = None
    try:
        for start, c, day in jobs:
            for attempt in range(3):
                try:
                    if api is None:
                        api = tdx_library()(raise_exception=True)
                        if not api.connect(HOST, 7709, time_out=12):
                            raise ConnectionError(HOST)
                    market_ticks(api, c, day)
                    break
                except Exception:
                    if api is not None:
                        api.disconnect()
                    api = None
                    if attempt == 2:
                        raise
                    sleep(1 + attempt)
    finally:
        if api is not None:
            api.disconnect()


if __name__ == "__main__":
    for start in STARTS:
        days, names, *_ = book(start)
        jobs = [(start, c, d) for d in days[120:] for c in names]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(collect, [jobs[i::2] for i in range(2)]))
        print(start, "signed", len(jobs), flush=True)
