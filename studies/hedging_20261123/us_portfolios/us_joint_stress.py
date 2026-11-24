"""Post-close stress on holdings from the frozen 15:45 listed-option experiment."""
import numpy as np
import pandas as pd

from us_portfolios.us_joint_data import load
from us_joint_hedge import BP, Market, call_value
from us_joint_run import Account, HERE, replay

CASES = ("market_up_iv_up", "market_down_iv_up", "largest_issuer_jump", "iv_up")
POLICIES = ("daily", "alternate", "stocks", "joint")


def shock(m, k, case):
    n = m.n
    move = np.zeros_like(m.mid[k])
    iv_jump = np.zeros(n)
    if case == "market_up_iv_up":
        move[:] = .10
        iv_jump[:] = .10
    elif case == "market_down_iv_up":
        move[:] = -.10
        iv_jump[:] = .15
    elif case == "largest_issuer_jump":
        idx = np.argmax(m.mid[0, :n] * m.contracts[0])
        move[idx] = .30
        iv_jump[idx] = .20
    elif case == "iv_up":
        iv_jump[:] = .10
    else:
        raise ValueError(case)
    t = (m.expiry-m.dates[k]).days.to_numpy()/365
    s = m.mid[k, :n]
    v = m.iv[k]
    strike = m.strikes[k]
    option_move = 100*(m.contracts[k] @ (call_value(s*(1+move[:n]), strike, v+iv_jump, t) -
                       call_value(s, strike, v, t)))
    return m.mid[k]*move, option_move


def run(start, n):
    m = Market(load(start, n))
    _, j, traces = replay(m, "preclose", debug=True)
    orders = {(k, method): qty for k, method, qty in traces}
    journals = j.set_index(["k", "method"])
    initial = Account(m)
    held = {k: initial.held.copy() for k in POLICIES}
    rows = []
    for k in range(len(m.dates)-1):
        for method in POLICIES:
            if k:
                held[method] += orders[k, method]
        for case in CASES:
            asset_move, option_move = shock(m, k, case)
            for method in POLICIES:
                current = journals.loc[(k, method), "wealth_bp"] if k else initial.pnl*BP/m.net_notional
                rel_move = (held[method]-held["daily"])@asset_move*BP/m.net_notional
                if case == "iv_up":
                    assert rel_move == 0.
                pnl = current + (held[method]@asset_move-option_move)*BP/m.net_notional
                rows.append(dict(k=k, date=m.dates[k], case=case, method=method, stressed_pnl_bp=pnl,
                                 instantaneous_relative_bp=rel_move))
    x = pd.DataFrame(rows)
    summary = x.groupby(["case","method"],as_index=False).agg(
        worst_stressed_pnl_bp=("stressed_pnl_bp","min"),
        worst_paired_instantaneous_bp=("instantaneous_relative_bp","min"))
    base = summary[summary.method.eq("daily")].set_index("case").worst_stressed_pnl_bp
    summary["extra_worst_loss_bp"] = summary.case.map(base)-summary.worst_stressed_pnl_bp
    return summary.assign(start=start, names=n, development=start[:7]=="2024-06")


def main():
    coverage = pd.read_csv(HERE/"us_joint_coverage.csv")
    accepted = coverage[coverage.status.eq("complete") & coverage.preclose_ready]
    rows = [run(r.start, r.names) for r in accepted.itertuples()]
    w = pd.concat(rows, ignore_index=True)
    assert not w.duplicated(["start","names","case","method"]).any()
    w.to_csv(HERE/"us_joint_stress_windows.csv", index=False)
    summary = (w[~w.development].groupby(["names","case","method"],as_index=False)
               .agg(windows=("start","size"),worst_stressed_loss_bp=("worst_stressed_pnl_bp",lambda x:-x.min()),
                    mean_difference_in_worst_loss_bp=("extra_worst_loss_bp","mean"),
                    worst_paired_instantaneous_bp=("worst_paired_instantaneous_bp","min")))
    base = summary[summary.method.eq("daily")].set_index(["names","case"]).worst_stressed_loss_bp
    summary["worst_loss_change_bp"] = summary.worst_stressed_loss_bp-summary.set_index(
        ["names","case"]).index.map(base)
    summary.to_csv(HERE/"us_joint_stress_summary.csv", index=False)
    print(summary.query("method=='joint'")[["names","case","windows","worst_stressed_loss_bp",
          "worst_loss_change_bp","worst_paired_instantaneous_bp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
