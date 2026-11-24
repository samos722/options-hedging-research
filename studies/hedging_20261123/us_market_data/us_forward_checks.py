"""Independently verify complete books using holdings paths and spread sums."""
import numpy as np
import pandas as pd

from split_policy import HERE
from us_market_data.us_forward import ROOT, WINDOWS, calendar
from us_option_pilot import fetch_book


def verify(windows):
    windows = windows.set_index(["start","names"])
    dates = calendar()
    checked = 0
    for start, end in WINDOWS:
        pool, book, options, stocks, _ = fetch_book(start, end, ROOT/start)
        for n in (50, 100):
            row = windows.loc[(start, n)]
            assert len(pool) == row.issuer_pool
            if row.status != "complete":
                assert pd.isna(row.carry_relative_net_gain_bp)
                continue
            b = book.iloc[:n]
            def stock(field):
                return stocks.pivot(index="date", columns="permno", values=field).loc[dates[start],b.permno].to_numpy()
            def call(field):
                return options.pivot(index="date", columns="optionid", values=field).loc[dates[start],b.optionid].to_numpy()
            ask, bid = stock("dlyask"), stock("dlybid")
            mid = (ask+bid)/2
            dividends = np.nan_to_num(stock("dlyorddivamt")) + np.nan_to_num(stock("dlynonorddivamt"))
            move = np.diff(mid,axis=0) + dividends[1:]
            raw = pd.DataFrame(call("delta"))
            valid = raw.where(raw.ge(0) & raw.le(1))
            call_bid, call_ask = call("best_bid"), call("best_offer")
            initial_premium = 100*call_bid[0].sum()
            scale = 1e4/(100*mid[0].sum())
            for policy, signals in [("carry",valid.ffill()), ("skip",valid)]:
                for h, label in [(1,"daily"),(2,"alternate")]:
                    target = np.floor(100*signals.shift(1)+.5)
                    target.iloc[0] = np.floor(100*valid.iloc[0]+.5)
                    target.loc[target.index.to_series().mod(h).ne(0) & (target.index != len(target)-1)] = np.nan
                    shares = target.ffill().to_numpy()
                    trades = np.diff(shares,axis=0)
                    spreads = (abs(trades)*(ask-bid)[1:]/2).sum()
                    gross_stock = (shares[:-1]*move).sum()
                    balance = initial_premium + gross_stock - spreads
                    metrics = {
                        "tickets": np.count_nonzero(trades),
                        "spread_bp": spreads*scale,
                        "marked_pnl_bp": (balance-50*(call_ask[-1]+call_bid[-1]).sum())*scale,
                        "buyback_pnl_bp": (balance-100*call_ask[-1].sum())*scale,
                    }
                    for name, result in metrics.items():
                        np.testing.assert_allclose(row[f"{policy}_{label}_{name}"],result,atol=1e-9,rtol=1e-10)
                    checked += 1
    return checked


def main():
    strict = pd.read_csv(HERE/"us_forward_windows.csv")
    added = pd.read_csv(HERE/"us_forward_actions_windows.csv")
    full = pd.concat([strict.loc[~strict.start.isin(added.start)],added],ignore_index=True)
    print("Verified strict frequency/policy/book ledgers:",verify(strict))
    print("Verified ledgers with confirmed adjustments:",verify(full))


if __name__=="__main__":
    main()
