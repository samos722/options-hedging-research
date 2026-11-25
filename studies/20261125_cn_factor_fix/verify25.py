# Acceptance checks 3 and 4: unaffected months reproduce the old ledgers; the independent replay matches the new ones.

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEWROOT = ROOT / "outputs" / HERE.name
sys.path.insert(0, str(HERE.parent / "20261124_cn_963_intraday"))
import market_sources  # noqa: E402

OLDCACHE = market_sources.CACHE
market_sources.CACHE = NEWROOT / OLDCACHE.name
sys.path.insert(0, str(HERE.parent / "20261125_cn_library_audit"))
import replay24  # noqa: E402
from stock_ledger import replay  # noqa: E402

AFFECTED = json.loads((HERE / "affected_months.json").read_text())
KEY21 = "A15W_100_none_0_none"


def main():
    p = replay24.load()
    report = {}
    quiet = [m for m in p.starts if m != 201601 and m not in AFFECTED]
    picks = [quiet[i] for i in np.linspace(0, len(quiet) - 1, 8).astype(int)]
    worst = 0.0
    for m in picks:
        z = replay24.prepare(p, m)
        names, cash, plans = replay(z)
        with np.load(OLDCACHE / "paths_final" / f"{m}.npz") as f:
            assert f["names"].tolist() == list(names)
            worst = max(worst, np.abs(cash - f["cash"]).max(), np.abs(plans - f["plans"]).max())
    report["unaffected_months_checked"] = picks
    report["unaffected_max_gap_cny"] = float(worst)
    labels = list(replay24.LIBRARY)
    shared = [k for k in labels if k != "A15W"]
    stock = book = a15 = 0.0
    for m in AFFECTED:
        z = replay24.prepare(p, m)
        mine = replay24.run(z, replay24.LIBRARY)
        with np.load(market_sources.CACHE / "paths_final" / f"{m}.npz") as f:
            names = f["names"].tolist()
            stock = max(stock, np.abs(mine[:, :-1] - f["cash"][:, [names.index(k) for k in shared], :2]).max())
        mybooks = replay24.books(z, mine)
        with np.load(market_sources.CACHE / "books_final" / f"{m}.npz") as f:
            names = f["names"].tolist()
            for g in replay24.GROUPS:
                book = max(book, np.abs(mybooks[g][:, :-1] - f[g][:, [names.index(k) for k in shared], :2]).max())
        for g in replay24.GROUPS:
            path = NEWROOT / ("20261124_cn_tail_repair" if g in ("r100", "C03") else "20261124_cn_full_library/21") / f"{m}.npz"
            with np.load(path) as f:
                a15 = max(a15, np.abs(mybooks[g][:, -1] - f[g][:, f["names"].tolist().index(KEY21), :2]).max())
    report.update(affected_months=len(AFFECTED), independent_stock_gap_cny=float(stock), independent_book_gap_cny=float(book), independent_a15w_gap_cny=float(a15))
    (HERE / "verification.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
