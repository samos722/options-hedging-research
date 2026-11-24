"""Next-close timing for the frozen high-volatility, low-volatility and high-turnover books."""
import numpy as np
import pandas as pd

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
from portfolio_methods import lagged_execution as engine
import split_policy as sp

CASES = (("highvol", "split"), ("lowvol", "split"), ("large", "split"), ("large", "N7"))
CONTROL_KEYS = ("V", "Vx", "Tr", "cost_daily", "cost_policy", "fees_saved",
                "impact_saved", "gross_diff", "Tr_daily", "cost_saved")


def run(part):
    data = engine.load_part(part)
    labels, wins = data["labels"], data["windows"]
    fields = [data["paths"][k] for k in sp.PATH_FIELDS]
    same7, same_track7, _ = engine.contract_results(*fields, lagged=False, period=7)
    lag7, track7, diag7 = engine.contract_results(*fields, lagged=True, period=7)
    np.testing.assert_allclose(same7, sp.contract_results(*fields, 7), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(lag7[:, 7], data["lagged"][:, sp.DAILY])
    np.testing.assert_array_equal(diag7[:, 7], data["diagnostics"][:, sp.DAILY])
    first7 = diag7[:, :, engine.FIRST_FILL]
    assert np.all((first7 == -1) | (first7 >= 1)) and np.all(first7 == first7[:, :1])
    rows = []
    for group, rule in CASES:
        period = 7 if rule == "N7" else 5
        tag = f"anniv_{part}_{group}" + ("" if group == "highvol" else "_" + rule)
        lag, same = (lag7, same7) if period == 7 else (data["lagged"], data["same"])
        tracking, same_track = (track7, same_track7) if period == 7 else (data["tracking"], data["same_tracking"])
        diag = diag7 if period == 7 else data["diagnostics"]
        feature = data["paths"][sp.GROUPS[group][1]][:, 0]
        values, err = [], 0.
        with np.load(av.CACHE / (tag + ".npz")) as ref:
            assert np.array_equal(labels, ref["wins"].astype(str))
            originals = {k: ref[k] for k in CONTROL_KEYS}
        for j, (idx, phase) in enumerate(sp.stock_draws(wins, labels, feature, group)):
            if period == 7:
                phase = np.random.default_rng([9000, 7, j]).integers(0, 7, size=idx.shape)
            else:
                phase[:, sp.N_SLOW:] = sp.DAILY
            archived = sp.aggregate(same[idx, phase], same[idx, period])
            for key in CONTROL_KEYS:
                delta = np.max(np.abs(archived[key] - originals[key][j]))
                err = max(err, delta)
                if delta > 1e-7:
                    raise ValueError(f"Same-close control failed for {part}, {group}, {rule}, {j}, {key}: {delta}")
            out = sp.aggregate(lag[idx, phase], lag[idx, period])
            np.testing.assert_allclose(out["V"], out["gross_diff"] + out["cost_saved"], rtol=0, atol=1e-10)
            out["tracking_error"] = tracking[idx, phase].mean(1)
            out["daily_tracking_error"] = tracking[idx, period].mean(1)
            out["same_tracking_error"] = same_track[idx, phase].mean(1)
            out["same_daily_tracking_error"] = same_track[idx, period].mean(1)
            out["blocked_open_attempts"] = diag[idx, phase, engine.BLOCKED_OPEN].mean(1)
            out["open_names_at_end"] = (diag[idx, phase, engine.END_HOLDING] != 0).sum(1)
            values.append(out)
        saved = {k: np.stack([row[k] for row in values]) for k in values[0]}
        np.savez_compressed(av.CACHE / f"lagged_{part}_{group}_{rule}.npz", wins=labels, **saved)
        for scope, keep in av.scopes(part, labels):
            subset = {k:v[keep] for k,v in saved.items()}
            budget = data["budgets"][scope]
            row = sp.summarize(group, part, 0, scope, subset, labels[keep], budget)
            row.update(rule=rule, same_mean_V=originals["V"][keep].mean(),
                       same_ES=sp.tail_mean(originals["V"][keep]), same_ESx=sp.tail_mean(originals["Vx"][keep]),
                       same_mean_Tr=originals["Tr"][keep].mean(), max_same_check_error=err)
            if part in cr.STRESS:
                av.independently_check_stress(subset, labels[keep], budget, row)
            rows.append(row)
            print(group, rule, part, scope, row["mean_V"], row["ES"], row.get("L12_incl", ""), flush=True)
    return rows


if __name__ == "__main__":
    all_rows = [row for part in sp.PARTS for row in run(part)]
    pd.DataFrame(all_rows).to_csv(sp.HERE / "lagged_styles.csv", index=False)
