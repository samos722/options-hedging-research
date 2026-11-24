"""Score an untouched copy of realized positions using a disjoint historical covariance."""
from dataclasses import replace
import numpy as np
import pandas as pd
from order_selection import replay_book
from order_walkforward import resamples
from size_execution import prepared_books
from split_policy import HERE


def main():
    rows = []
    for entry, _, path in prepared_books():
        if path is None:
            continue
        returns = path.history_returns
        assert len(returns)==120
        both = [np.cov(returns[parity::2],rowvar=False) for parity in (0,1)]
        for fold, train_cov in enumerate(both):
            n = entry["names"]
            other_cov = both[1-fold][:n,:n]
            subpath = replace(path,sigma=np.sqrt(train_cov.diagonal()))
            for r in replay_book(entry,train_cov,subpath,150e6,validation_cov=other_cov):
                method = "random" if r["rule"].startswith("random") else r["rule"]
                rows.append({**entry,"fold":fold,"method":method,"rule":r["rule"],
                    "used":r["post_var_bp2"],"other":r["validation_post_var_bp2"],
                    "squared":r["realized_sum_squares_bp2"],"ten":r["D_bp"]**2})
    keys = ["signal","adv_band","cap_band","names","method"]
    bydate = pd.DataFrame(rows).groupby(keys,as_index=False)[["used","other","squared","ten"]].mean()
    bydate.to_csv(HERE/"order_covariance_windows.csv.gz",index=False,float_format="%.12g",
                  compression={"method":"gzip","mtime":0})
    results = []
    for key,g in bydate.groupby(keys[1:]):
        g = g.sort_values("signal")
        draws = resamples(len(g))
        used,other = g.used.to_numpy(),g.other.to_numpy()
        effect = np.sqrt(other[draws].mean(1))-np.sqrt(used[draws].mean(1))
        lo, hi = np.quantile(effect,[.025,.975])
        results.append(dict(zip(keys[1:],key)) | dict(windows=len(g),
            used_risk_bp=np.sqrt(used.mean()),other_risk_bp=np.sqrt(other.mean()),
            other_minus_used_bp=np.sqrt(other.mean())-np.sqrt(used.mean()),diff_lo=lo,diff_hi=hi,
            daily_squares_rms_bp=np.sqrt(g.squared.mean()),actual_rms_bp=np.sqrt(g.ten.mean())))
    s = pd.DataFrame(results)
    s.to_csv(HERE/"order_covariance_summary.csv",index=False)
    print(s.query("names==100")[["adv_band","cap_band","method","used_risk_bp","other_risk_bp","diff_lo","diff_hi"]].round(2).to_string(index=False))


if __name__=="__main__":
    main()
