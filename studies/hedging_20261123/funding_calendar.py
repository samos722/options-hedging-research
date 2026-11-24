"""Frozen-policy ACT/365 mark-financing sensitivity; not a broker cash ledger."""
import math

import numpy as np
import pandas as pd
from numba import njit

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
from portfolio_methods import lagged_execution as engine
from portfolio_methods import random50_anniversary as r50
import split_policy as sp

CASES = (("r50", "N5"), ("small", "split"), ("large", "split"),
         ("lowvol", "split"), ("highvol", "split"), ("large", "N7"))
OLD, CAL, OLD_EX, CAL_EX, LONG_GAP, END = range(6)


@njit
def replay(S, delta, sd, adv, limits, roll, mask, weekly, event, days, period):
    """Independent positions plus original metrics and separate financing terms."""
    n = len(S)
    out = np.zeros((n, period + 1, 5))
    fund = np.zeros((n, period + 1, 6))
    for i in range(n):
        life = int(mask[i].sum())
        for phase in range(period + 1):
            h, pending, opened, count = 0.0, False, False, 0
            for t in range(life):
                target = delta[i, t-1] if t > 0 and not roll[i, t] else 0.0
                due = ((t + phase) % period == 0) or pending
                execute = t > 0 and (phase == period or roll[i, t] or due or
                    (not opened and not roll[i, t]) or
                    (weekly[i, t] and abs(h - target) > .05))
                next_h = target if execute else h
                if (limits[i, t] > 0 and next_h > h) or (limits[i, t] < 0 and next_h < h):
                    next_h = h
                pending = t > 0 and due and next_h != target
                trade = next_h - h
                opened = opened or trade != 0
                count += trade != 0
                cash = abs(trade) * S[i, t]
                root = math.sqrt(cash * 3e6 / adv[i, t] + 1e-10)
                fee = cash * (.0002 if trade > 0 else .0007)
                impact = cash * .2 * sd[i, t] * root * min(1., root / math.sqrt(.001))
                pnl, old, cal = 0.0, 0.0, 0.0
                if t:
                    marked = h * S[i, t-1]
                    pnl = h * (S[i, t] - S[i, t-1])
                    old = marked * .02 / 252
                    cal = marked * .02 * (days[i, t] - days[i, t-1]) / 365
                    if days[i, t] - days[i, t-1] > 7:
                        fund[i, phase, LONG_GAP] += cal - old
                out[i, phase, sp.GROSS] += pnl - old
                out[i, phase, sp.FEES] += fee
                out[i, phase, sp.IMPACT] += impact
                fund[i, phase, OLD] += old
                fund[i, phase, CAL] += cal
                if not event[i, t]:
                    out[i, phase, sp.NET_EX_EVENT] += pnl - old - fee - impact
                    fund[i, phase, OLD_EX] += old
                    fund[i, phase, CAL_EX] += cal
                h = next_h
            out[i, phase, :4] *= 1e4
            out[i, phase, sp.TRADES] = max(count - 1, 0) * 252.0 / life
            fund[i, phase, :5] *= 1e4
            fund[i, phase, END] = h
    return out, fund


def unit_checks():
    # Buy 0.5 at t=1, then hold across a 30-calendar-day gap until liquidation.
    shape = (1, 3)
    ones, zeros = np.ones(shape), np.zeros(shape)
    roll = np.array([[False, False, True]])
    out, f = replay(ones, ones*.5, zeros, ones*1e8, zeros, roll, ones,
                    zeros.astype(bool), zeros.astype(bool), np.array([[0, 1, 31]]), 5)
    np.testing.assert_allclose(f[0, :, OLD], .5*.02/252*1e4)
    np.testing.assert_allclose(f[0, :, CAL], .5*.02*30/365*1e4)
    np.testing.assert_allclose(out[0, :, sp.GROSS], -f[0, :, OLD])
    np.testing.assert_allclose(f[0, :, END], 0)
    # If the opening buy is blocked, no financing can be charged.
    limits = zeros.copy()
    limits[0, 1] = 1
    out, f = replay(ones, ones*.5, zeros, ones*1e8, limits, roll, ones,
                    zeros.astype(bool), zeros.astype(bool), np.array([[0, 1, 31]]), 5)
    np.testing.assert_array_equal(f, 0)


def selections(part, data, group, rule):
    windows, labels = data["windows"], data["labels"]
    if group == "r50":
        for idx, phase in r50.books(part, windows, labels):
            yield idx[:200], phase
        return
    feature = data["paths"][sp.GROUPS[group][1]][:, 0]
    for j, (idx, phase) in enumerate(sp.stock_draws(windows, labels, feature, group)):
        if rule == "N7":
            phase = np.random.default_rng([9000, 7, j]).integers(0, 7, size=idx.shape)
        else:
            phase[:, 50:] = 5
        yield idx, phase


def run(part):
    data = engine.load_part(part)
    paths, labels, dm = data["paths"], data["labels"], data["dm"]
    offset, ordinal, _ = av.date_table(dm)
    days = np.zeros_like(dm, dtype=np.int64)
    days[dm > 0] = ordinal[dm[dm > 0] - offset]
    fields = [paths[k] for k in sp.PATH_FIELDS]
    results, audits = [], []
    for period in (5, 7):
        reference, _, diagnostics = (data["lagged"], data["tracking"], data["diagnostics"]) if period == 5 else engine.contract_results(*fields, period=7)
        old, financing = replay(*fields, days, period)
        err = float(np.max(np.abs(old - reference)))
        np.testing.assert_allclose(old, reference, atol=1e-7, rtol=0)
        np.testing.assert_allclose(financing[:, :, END], diagnostics[:, :, engine.END_HOLDING], atol=0, rtol=0)
        corrected = old.copy()
        correction = financing[:, :, CAL] - financing[:, :, OLD]
        corrected[:, :, sp.GROSS] -= correction
        corrected[:, :, sp.NET_EX_EVENT] -= financing[:, :, CAL_EX] - financing[:, :, OLD_EX]
        daily_f = financing[:, period]
        audits.append(dict(part=part, period=period, contracts=len(dm),
            max_original_metric_error_bp=err, max_abs_funding_change_bp=float(np.abs(correction).max()),
            mean_daily_funding_old_bp=daily_f[:, OLD].mean(), mean_daily_funding_calendar_bp=daily_f[:, CAL].mean(),
            max_calendar_gap_days=int(np.diff(days, axis=1)[paths["mask"][:, 1:] > 0].max()),
            mean_daily_long_gap_change_bp=daily_f[:, LONG_GAP].mean()))
        for group, rule in CASES:
            if (7 if rule == "N7" else 5) != period:
                continue
            values = []
            for idx, phase in selections(part, data, group, rule):
                before = sp.aggregate(old[idx, phase], old[idx, period])
                after = sp.aggregate(corrected[idx, phase], corrected[idx, period])
                f = financing[idx, phase].mean(1)
                f0 = financing[idx, period].mean(1)
                dV = (f0[:, CAL] - f0[:, OLD]) - (f[:, CAL] - f[:, OLD])
                np.testing.assert_allclose(after["V"] - before["V"], dV, atol=1e-9, rtol=0)
                np.testing.assert_array_equal(after["cost_saved"], before["cost_saved"])
                row = {"old_V": before["V"], "old_Vx": before["Vx"], "V": after["V"], "Vx": after["Vx"],
                       "cost_saved": before["cost_saved"], "funding_policy_old": f[:, OLD], "funding_policy_calendar": f[:, CAL],
                       "funding_daily_old": f0[:, OLD], "funding_daily_calendar": f0[:, CAL],
                       "funding_policy_change": f[:, CAL]-f[:, OLD], "funding_daily_change": f0[:, CAL]-f0[:, OLD],
                       "paired_change": dV, "paired_long_gap_change": f0[:, LONG_GAP]-f[:, LONG_GAP]}
                values.append(row)
            saved = {k: np.stack([v[k] for v in values]) for k in values[0]}
            if group != "r50":
                tag = "random" if group == "small" else rule
                with np.load(av.CACHE/f"lagged_{part}_{group}_{tag}.npz") as z:
                    assert np.array_equal(labels, z["wins"].astype(str))
                    for key in ("V", "Vx"):
                        np.testing.assert_allclose(saved["old_"+key], z[key], atol=1e-7, rtol=0)
            np.savez_compressed(av.CACHE/f"funding_{part}_{group}_{rule}.npz", wins=labels, **saved)
            for scope, keep in av.scopes(part, labels):
                s = {k: v[keep] for k, v in saved.items()}
                budget = data["budgets"][scope]
                row = dict(part=part, group=group, rule=rule, scope=scope, books=s["V"].size, budget=budget)
                row.update({"mean_"+k: v.mean() for k, v in s.items()})
                row.update({"ES_"+k: cr.tail(s[k]) for k in ("old_V", "V", "old_Vx", "Vx")})
                row["max_abs_paired_change"] = np.abs(s["paired_change"]).max()
                if group == "r50":
                    prev = pd.read_csv(sp.HERE/"lagged_execution.csv").set_index(["part", "scope"]).loc[(part, scope)]
                    np.testing.assert_allclose([row["mean_old_V"], row["ES_old_V"]], [prev.mean_V, prev.ES], atol=1e-7, rtol=0)
                if part in cr.STRESS:
                    for prefix in ("old_", ""):
                        incl, joint = av.block12(labels[keep], {"V": s[prefix+"V"], "Vx": s[prefix+"Vx"]}, budget)
                        row[prefix+"L12_incl"], row[prefix+"L12_joint"] = incl, joint
                results.append(row)
                print(part, group, rule, scope, "paired bp", round(row["mean_paired_change"], 4),
                      "ES", round(row["ES_old_V"], 3), round(row["ES_V"], 3), flush=True)
    return results, audits


if __name__ == "__main__":
    unit_checks()
    rows, audits = [], []
    for part in sp.PARTS:
        r, a = run(part)
        rows.extend(r)
        audits.extend(a)
        pd.DataFrame(rows).to_csv(sp.HERE/"funding_calendar.csv", index=False)
        pd.DataFrame(audits).to_csv(sp.HERE/"funding_contract_audit.csv", index=False)
