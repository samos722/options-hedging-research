"""Characterize a missing registered clock without filling it using an older record."""

from us_option_pilot import cached
from us_market_data.us_long_pool import CACHE


def july_boundary():
    folder = CACHE / "2018" / "2018-07-10" / "renewal_missing"
    return cached(
        "fizz_last_before_1545",
        """WITH ix AS (
        SELECT time_m,time_m_nano,trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,
            best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
            dense_rank() OVER(ORDER BY time_m DESC,time_m_nano DESC NULLS FIRST) AS r
        FROM taqm_2018.complete_nbbo_20180720 WHERE sym_root=%s AND sym_suffix IS NULL
        AND time_m BETWEEN '15:30:00' AND '15:45:00' AND (time_m<'15:45:00' OR time_m_nano=0))
        SELECT * FROM ix WHERE r=1 ORDER BY best_bid,best_ask""",
        ("FIZZ",),
        folder,
        timeout_seconds=240,
    )


if __name__ == "__main__":
    print(july_boundary()[["time_m", "time_m_nano", "qu_cond"]].to_string(index=False))
