"""Compare registered policies on identical months; report sensitivity to any one month."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from split_policy import HERE


def summarize(g):
    daily=g.daily_pnl_bp.to_numpy()
    alt=g.alt_pnl_bp.to_numpy()
    gains=g.net_gain_bp.to_numpy()
    np.testing.assert_allclose(alt-daily,gains,atol=1e-7)
    loo=(gains.sum()-gains)/(len(g)-1) if len(g)>1 else np.array([np.nan])
    return dict(windows=len(g),months="|".join(g.start),fallback=int(g.fallback.sum()),
                net_gain_bp=gains.mean(),positive=int((gains>1e-7).sum()),negative=int((gains< -1e-7).sum()),
                cost_saved_bp=g.cost_saved_bp.mean(),gross_gain_bp=g.gross_holding_gain_bp.mean(),
                daily_tickets=g.daily_tickets.mean(),tickets=g.tickets.mean(),
                leave_one_min_mean_bp=loo.min(),leave_one_max_mean_bp=loo.max(),
                min_mean_omits=g.start.iloc[gains.argmax()] if len(g)>1 else "",
                worst_relative_bp=gains.min(),worst_daily_loss_bp=-daily.min(),worst_loss_bp=-alt.min(),
                worst_loss_change_bp=daily.min()-alt.min(),down_iv_worst_bp=g.market_down_iv_up.max(),
                common_shortfall_worst_bp=g.common_relative.max())


def main(prefix):
    w=pd.read_csv(HERE/f"{prefix}_windows.csv.gz")
    frames=[]
    if w.adv_band.eq("mixed").all():
        frames.append(("same_dates_sizes", w, ["names"], ["adv_band","cap_band"]))
    else:
        for a in ("high","low"):
            frames.append(("same_dates_cap_bands",w[w.adv_band.eq(a)],["cap_band"],["adv_band","names"]))
        for c in ("large","small"):
            frames.append(("same_dates_turnover_bands",w[w.cap_band.eq(c)],["adv_band"],["cap_band","names"]))
        frames.append(("same_dates_sizes",w,["names"],["adv_band","cap_band"]))
    out=[]
    for contrast,df,pair_keys,level in frames:
        for key,g in df.groupby(level+["size_rule","method"]):
            dates=g.groupby(pair_keys).start.unique().tolist()
            shared=set.intersection(*(set(m) for m in dates)) if len(dates)==2 else set()
            for _,h in g[g.start.isin(shared)].groupby(pair_keys):
                h=h.sort_values("start")
                meta=h.iloc[0][["year","adv_band","cap_band","names","size_rule","method"]].to_dict()
                out.append(dict(contrast=contrast,**meta,**summarize(h)))
    r=pd.DataFrame(out)
    r.to_csv(HERE/f"{prefix}_comparisons.csv",index=False)
    print(prefix,len(r),"date-matched comparisons")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",choices=["us_guard_2024","us_guard_2022","us_guard_2022_adjusted"])
    main(parser.parse_args().prefix)
