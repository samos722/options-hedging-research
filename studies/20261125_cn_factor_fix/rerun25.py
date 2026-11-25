# Run the unchanged study 20-23 cache builders on the rebuilt panel, writing only under outputs/20261125_cn_factor_fix.

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEWROOT = ROOT / "outputs" / HERE.name
STUDIES = HERE.parent
S20 = STUDIES / "20261124_cn_963_intraday"
sys.path.insert(0, str(S20))
import market_sources  # noqa: E402

OLDCACHE = market_sources.CACHE
market_sources.CACHE = NEWROOT / OLDCACHE.name
import cohorts  # noqa: E402

FIELDS = ("valid", "close", "mid", "sd", "adv", "units", "hist", "delta", "width", "option", "fix", "last", "phase")


def affected_months():
    path = HERE / "affected_months.json"
    if path.exists():
        return json.loads(path.read_text())
    new = cohorts.load()
    cohorts.CACHE = OLDCACHE
    old = cohorts.load()
    cohorts.CACHE = market_sources.CACHE
    out = []
    for m in new.starts:
        if m == 201601:
            continue
        a, b = cohorts.prepare(old, m), cohorts.prepare(new, m)
        same = all(np.allclose(getattr(a, k), getattr(b, k), rtol=1e-11, atol=1e-13, equal_nan=True) for k in FIELDS)
        same = same and all(np.array_equal(a.books[g], b.books[g]) for g in a.books)
        if not same:
            out.append(m)
    path.write_text(json.dumps(out))
    return out


def call(module, argv=()):
    sys.argv = [module.__name__, *argv]
    start = time.time()
    module.main()
    print(f"stage {module.__name__} done in {time.time() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*")
    parser.add_argument("--threads", default="14")
    args = parser.parse_args()
    months = set(args.only or affected_months())
    print("months to rebuild:", len(months), min(months), max(months), flush=True)
    load = cohorts.load

    def limited():
        p = load()
        p.starts = {m: i for m, i in p.starts.items() if m in months}
        return p

    cohorts.load = limited
    import cache_paths
    import book_cash
    import book_risk_cash
    import etf_replay
    import retry_cash

    call(cache_paths)
    call(book_cash)
    call(book_risk_cash, ["--threads", args.threads])
    call(etf_replay, ["--threads", args.threads])
    call(retry_cash)
    # retry_cash rewrites a tracked sample table from the months it saw; put the published one back.
    subprocess.run(["git", "checkout", "--", "studies/20261124_cn_963_intraday/sample.csv"], cwd=ROOT, check=True)
    sys.path.insert(0, str(STUDIES / "20261124_cn_tail_repair"))
    import hybrid_ledger

    hybrid_ledger.OUT = NEWROOT / hybrid_ledger.OUT.name
    import run_hybrids

    call(run_hybrids, ["--threads", args.threads])
    sys.path.insert(0, str(STUDIES / "20261124_cn_tail_frontier"))
    import families22

    assert families22.OUT.parent == NEWROOT
    # families22 keeps its monthly loop under the script guard; this is the same loop.
    start = time.time()
    families22.set_num_threads(int(args.threads))
    panel = hybrid_ledger.load()
    funds = {code: hybrid_ledger.fund(code) for code in hybrid_ledger.CODES}
    families22.OUT.mkdir(parents=True, exist_ok=True)
    for m in panel.starts:
        path = families22.OUT / f"{m}.npz"
        if m == 201601 or path.exists():
            continue
        d, values = families22.month(hybrid_ledger.prepare(panel, m), funds)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, names=families22.NAMES, daily=d, **dict(zip(hybrid_ledger.GROUP, np.split(values, 2))))
        tmp.replace(path)
        print(m, flush=True)
    print(f"stage families22 done in {time.time() - start:.0f}s", flush=True)
    sys.path.insert(0, str(STUDIES / "20261124_cn_full_library"))
    import library23

    assert library23.OUT.parent == NEWROOT
    every = library23.months
    library23.months = lambda y: [m for m in every(y) if m in months]
    call(library23)


if __name__ == "__main__":
    main()
