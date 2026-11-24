"""Inspect July 20 FIZZ from three dated TAQ files, never reading past 15:45."""

from hashlib import sha256
import json
import numpy as np
import pandas as pd

from us_risk.us_renewal_2018_gaps import july_boundary
from us_risk.us_renewal_2018_source import BASE, snapshot
from us_market_data.us_style_checks import source_csv
from us_option_pilot import cached

START = "2018-07-10"
DATE = "2018-07-20"
NAME = 76839
ROOT = BASE / START / "renewal_july_supplement"
END = "AND time_m >= '15:43:54' AND (time_m < '15:45:00' OR (time_m='15:45:00' AND time_m_nano=0))"


def extracts():
    params = ("FIZZ",)
    cq = cached(
        "consolidated_quotes",
        """SELECT time_m,time_m_nano,ex,bid,ask,bidsiz,asksiz,
              qu_cond,natbbo_ind,qu_cancel,qu_source,secstat_ind,natl_bbo_luld
              FROM taqm_2018.cqm_20180720 WHERE sym_root=%s AND sym_suffix IS NULL """
        + END
        + " ORDER BY time_m,time_m_nano,qu_seqnum",
        params,
        ROOT,
        timeout_seconds=240,
    )
    nb = cached(
        "original_nbbo",
        """SELECT time_m,time_m_nano,ex,bid,ask,best_bid,best_ask,
              best_bidsiz,best_asksiz,qu_cond,nbbo_qu_cond,best_ask_qu_cond,qu_cancel,qu_source,
              secstat_ind,natbbo_ind,luld_nbbo_indicator FROM taqm_2018.nbbom_20180720
              WHERE sym_root=%s AND sym_suffix IS NULL """
        + END
        + " ORDER BY time_m,time_m_nano,qu_seqnum",
        params,
        ROOT,
        timeout_seconds=240,
    )
    return cq, nb


def timestamp(frame):
    return pd.to_timedelta(frame.time_m) + pd.to_timedelta(frame.time_m_nano, unit="ns")


def verified_quote():
    """Return the private midpoint with an aggregate, clock-audited receipt."""
    master = source_csv(BASE / START / "taq", "master_20180720")
    master = master[master.symbol_15.eq("FIZZ")]
    crsp = source_csv(BASE / START / "market", "asset_quotes_history")
    crsp = crsp[crsp.date.eq(DATE) & crsp.permno.eq(NAME)]
    assert (
        len(master) == len(crsp) == 1
        and master.cta_symbol.item() == crsp.ticker.item() == "FIZZ"
    )
    assert master.sec_type.item() == "A" and master.test_symbol_flag.item() == "N"
    assert str(master.cusip.item())[:8] == str(crsp.cusip.item())[:8] == "63501710"
    slot = snapshot(START).query("date == @DATE and permno == @NAME")
    assert len(slot) == 1 and slot.strict_map.item() and pd.isna(slot.mid.item())
    cq, nb = extracts()
    raw = july_boundary()
    assert len(raw) == len(nb) == 1
    tick = timestamp(raw).item()
    cutoff = pd.Timedelta("15:45:00")
    assert timestamp(nb).item() == tick and 60e9 < (cutoff - tick).value <= 90e9
    for quotes in (cq, nb, raw):
        assert timestamp(quotes).le(cutoff).all()
        assert quotes.qu_cond.eq("R").all()
    assert nb.qu_source.item() == "N" and nb.natbbo_ind.item() == 2
    assert nb.nbbo_qu_cond.fillna("").isin(["", "R", "RR"]).all()
    assert nb.best_ask_qu_cond.fillna("").isin(["", "R", "RR"]).all()
    assert (
        nb.luld_nbbo_indicator.item() == "A"
        and nb.secstat_ind.isna().all()
        and nb.qu_cancel.isna().all()
    )
    assert raw.nbbo_qu_cond.fillna("").isin(["", "R", "RR"]).all()
    assert cq.secstat_ind.isna().all() and cq.qu_cancel.isna().all()
    assert cq.natl_bbo_luld.eq("A").all() and cq.qu_source.eq("N").all()
    at = cq[timestamp(cq) == tick]
    after = cq[timestamp(cq) > tick]
    assert len(at) == 1 and at.ex.item() == nb.ex.item() and at.natbbo_ind.item() == 2
    assert (
        len(after) > 0 and after.natbbo_ind.eq(0).all()
    )  # UTP: no change to national BBO.
    np.testing.assert_array_equal(
        raw[["best_bid", "best_ask"]], nb[["best_bid", "best_ask"]]
    )
    np.testing.assert_array_equal(
        raw[["best_bidsizeshares", "best_asksizeshares"]].to_numpy(),
        nb[["best_bidsiz", "best_asksiz"]].to_numpy() * 100,
    )
    bid, ask = raw[["best_bid", "best_ask"]].iloc[0]
    mid = (ask + bid) / 2
    assert (
        0 < bid <= ask
        and (ask - bid) / mid <= 0.02
        and raw.best_bidsizeshares.item() > 0
        and raw.best_asksizeshares.item() > 0
    )
    receipt = dict(
        start=START,
        date=DATE,
        ticker="FIZZ",
        sip_time_et=str(tick).split()[-1],
        age_seconds=(cutoff - tick).value / 1e9,
        original_nbbo_rows=len(nb),
        complete_latest_states=len(raw),
        cq_messages=len(cq),
        later_cq_no_nbbo_change=len(after),
        later_venues=after.ex.nunique(),
        latest_later_cq_et=str(timestamp(after).max()).split()[-1],
    )
    blobs = {}
    for path in sorted(ROOT.glob("*.json")):
        digest = sha256(path.with_suffix(".csv").read_bytes()).hexdigest()
        assert digest == json.loads(path.read_text())["sha256"]
        blobs[path.name] = (digest, sha256(path.read_bytes()).hexdigest())
    assert len(blobs) == 2
    receipt["supplement_sha256"] = sha256(
        json.dumps(blobs, sort_keys=True).encode()
    ).hexdigest()
    return mid, receipt


if __name__ == "__main__":
    print(verified_quote()[1])
