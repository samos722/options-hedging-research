"""Point-in-time industry identities and nested commercial-bank/nonbank matched books."""
from functools import lru_cache

import numpy as np
import pandas as pd

from split_policy import HERE
from us_option_pilot import cached
from us_market_data.us_style_pool import CACHE as STYLE, opening, starts

CACHE = STYLE.parent / "us_banks_2022"
FUND_LABELS = ("SPY", "QQQ", "KBE", "IGV")


@lru_cache(maxsize=12)
def industry(start):
    pool = opening(start).dropna(subset=["adv", "dlycap"]).copy()
    source = cached("industry", """SELECT d.permno,d.siccd AS daily_sic,
        n.siccd AS name_sic,n.namedt,n.nameendt
        FROM crsp.dsf_v2 d LEFT JOIN crsp.dsenames n ON n.permno=d.permno
          AND d.dlycaldt BETWEEN n.namedt AND n.nameendt
        WHERE d.dlycaldt=%s AND d.permno=ANY(%s) ORDER BY d.permno,n.namedt""",
        (start, pool.permno.astype(int).tolist()), CACHE/start)
    assert set(source.permno)==set(pool.permno)
    unique = source[~source.permno.duplicated(keep=False)].set_index("permno")
    aligned = unique.daily_sic.eq(unique.name_sic) & unique.daily_sic.between(100,9999)
    pool["sic"] = unique.daily_sic.where(aligned)
    pool["daily_sic"] = unique.daily_sic
    pool["name_sic"] = unique.name_sic
    funds = cached("industry_funds", """SELECT ticker,permno,cusip,securitysubtype,dlybid,dlyask,dlyclose,
        dlyvol,tradingstatusflg FROM crsp.dsf_v2 WHERE dlycaldt=%s AND ticker=ANY(%s) ORDER BY ticker""",
        (start,list(FUND_LABELS)), CACHE/start)
    assert set(funds.ticker)==set(FUND_LABELS) and funds.ticker.is_unique and funds.permno.is_unique
    assert (funds.securitysubtype.eq("ETF") & funds.tradingstatusflg.eq("A") & funds.dlybid.gt(0)
            & funds.dlyask.ge(funds.dlybid) & funds.dlyclose.gt(0) & funds.dlyvol.gt(0)).all()
    return pool,funds


@lru_cache(maxsize=12)
def fixed(start, sector):
    p,_ = industry(start)
    if sector == "commercial_banks":
        select=p.sic.between(6020,6029)
        eligible_control=p.sic.notna() & ~p.sic.between(6000,6099)
    elif sector == "computer_services":
        select=p.daily_sic.between(7370,7379) & p.name_sic.between(7370,7379)
        eligible_control=(p.daily_sic.between(100,9999) & p.daily_sic.floordiv(100).eq(p.name_sic.floordiv(100))
                          & ~p.daily_sic.between(7370,7379) & ~p.name_sic.between(7370,7379))
    else:
        raise ValueError(sector)
    banks = p.index[select].to_numpy()
    bank = np.random.default_rng(2026112352+int(start[5:7])).permutation(banks)[:100]
    controls = p.index[eligible_control].to_numpy()
    x = np.log(p[["adv","dlycap"]])
    y = (x-x.mean())/x.std(ddof=0)
    assert p.index.is_monotonic_increasing
    candidates=y.loc[controls].to_numpy()
    taken = np.zeros(len(controls),dtype=bool)
    paired,distance=[],[]
    for pid in bank:
        d=np.linalg.norm(candidates-y.loc[pid].to_numpy(),axis=1)
        d[taken]=np.inf
        j=int(np.argmin(d))
        assert np.isfinite(d[j])
        taken[j]=True
        paired.append(controls[j])
        distance.append(d[j])
    return np.asarray(bank),np.asarray(paired),np.asarray(distance)


def main():
    rows=[]
    for start in starts():
        p,funds=industry(start)
        for sector in ("commercial_banks","computer_services"):
            banks,controls,distance=fixed(start,sector)
            for n in (50,100):
                row=dict(start=start,sector=sector,names=n,sector_draw_available=len(banks),eligible=len(p),verified_sic=p.sic.notna().sum(),
                         commercial_banks=p.sic.between(6020,6029).sum(),
                         broader_depositories=p.sic.between(6020,6099).sum(),
                         computer_services=int((p.daily_sic.between(7370,7379) & p.name_sic.between(7370,7379)).sum()),
                         prepackaged_software=int((p.daily_sic.eq(7372)&p.name_sic.eq(7372)).sum()),
                         three_digit_bank_agreement=int((p.daily_sic.between(6020,6029)&p.name_sic.between(6020,6029)).sum()),
                         formed=len(banks)>=n,quoted_funds=len(funds))
                if row["formed"]:
                    bank,control=p.loc[banks[:n]],p.loc[controls[:n]]
                    w=control.daily_sic.floordiv(100).value_counts(normalize=True)
                    row.update(control_two_digit_groups=len(w),control_largest_industry=w.max(),
                               control_industry_hhi=w@w,median_match_distance=np.median(distance[:n]),
                               max_match_distance=np.max(distance[:n]),
                               median_sector_adv_mm=bank.adv.median()/1e6,
                               median_control_adv_mm=control.adv.median()/1e6,
                               median_sector_cap_bn=bank.dlycap.median()/1e6,
                               median_control_cap_bn=control.dlycap.median()/1e6)
                rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/"us_industry_capacity.csv",index=False)
    print(summary[["start","sector","names","commercial_banks","computer_services","formed"]].to_string(index=False))


if __name__=="__main__":
    main()
