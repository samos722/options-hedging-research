"""Recompute the two preregistered split books using stock-specific contract anniversaries."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import ndtr

from portfolio_methods import calendar_risk as cr
import split_policy as sp
from portfolio_methods.sector_policy import legacy_budget_draws

HERE = Path(__file__).resolve().parents[1]
CACHE = sp.P3 / "anniversary_20261123"
GROUPS = ("small", "highvol")


@njit
def prepare(S, sd, limits, dm, oldlife, offset, ordinals, anniversaries):
    delta = np.zeros_like(S)
    roll = np.zeros(S.shape, np.bool_)
    mask = np.zeros_like(roll)
    # 0 = first eligible liquidation observed, 1 = no close at/past expiry, 2 = only blocked closes.
    status = np.ones(len(S), np.int8)
    blocked_closes = np.zeros(len(S), np.int32)
    days_until_exit = np.full(len(S), -1, np.int32)
    for i in range(len(S)):
        end_day = anniversaries[dm[i, 0] - offset]
        for t in range(oldlife[i]):
            mask[i, t] = True
            remaining = end_day - ordinals[dm[i, t] - offset]
            if remaining <= 0:
                roll[i, t] = True
                if limits[i, t] >= 0:
                    status[i] = 0
                    days_until_exit[i] = -remaining
                    break
                status[i] = 2
                blocked_closes[i] += 1
                continue
            tau = remaining / 365.0
            vol = sd[i, t] * math.sqrt(252.0)
            forward_log = math.log(S[i, t]) + 0.02 * tau
            if vol == 0.0:
                delta[i, t] = 1.0 if forward_log > 0 else (0.5 if forward_log == 0 else 0.0)
            else:
                d1 = (forward_log + 0.5 * vol * vol * tau) / (vol * math.sqrt(tau))
                delta[i, t] = 0.5 * math.erfc(-d1 / math.sqrt(2.0))
    return delta, roll, mask, status, blocked_closes, days_until_exit


@njit
def open_positions(delta, mask, limits, week_end, roll, status, period=5):
    """Replay holdings on unresolved paths, retaining mark-to-market at last available close."""
    result = np.zeros((len(status), period + 1))
    for i in range(len(status)):
        if status[i] == 0:
            continue
        life = int(mask[i].sum())
        for p in range(period + 1):
            holding = 0.0
            pending = False
            for t in range(life):
                target = delta[i, t]
                due = (t + p) % period == 0 or pending
                reset = p == period or t == 0 or roll[i, t] or due or (
                    week_end[i, t] and abs(holding - target) > .05)
                if reset and not ((target > holding and limits[i, t] > 0) or
                                  (target < holding and limits[i, t] < 0)):
                    holding = target
                if t > 0:
                    pending = due and holding != target
            result[i, p] = holding
    return result


def date_table(dm):
    unique = np.unique(dm[dm > 0])
    dates = pd.to_datetime(unique.astype(str), format="%Y%m%d")
    offset = unique[0]
    ordinals = np.zeros(unique[-1] - offset + 1, dtype=np.int64)
    anniversaries = ordinals.copy()
    ordinals[unique - offset] = dates.to_numpy(dtype="datetime64[D]").astype(int)
    anniversaries[unique - offset] = (dates + pd.DateOffset(years=1)).to_numpy(dtype="datetime64[D]").astype(int)
    return offset, ordinals, anniversaries


def verify_delta(paths, dm, oldlife, dates):
    offset, ordinals, anniversaries = dates
    rng = np.random.default_rng(20261123)
    i = rng.integers(len(dm), size=3000)
    t = (rng.random(len(i)) * oldlife[i]).astype(int)
    day = ordinals[dm[i, t] - offset]
    tau = (anniversaries[dm[i, 0] - offset] - day) / 365.0
    before = (tau > 0) & (paths["sd"][i, t] > 0)
    tau = tau[before]
    i, t = i[before], t[before]
    vol = np.asarray(paths["sd"][i, t], dtype=float) * np.sqrt(252.0)
    spot = np.asarray(paths["S"][i, t], dtype=float)
    d1 = (np.log(spot) + (.02 + vol**2 / 2) * tau) / (vol * np.sqrt(tau))
    np.testing.assert_allclose(paths["delta"][i, t], ndtr(d1), rtol=1e-12, atol=1e-14)


def verify_exit(dm, limits, oldlife, dates, mask, roll, status, delay):
    """Independently resolve the first eligible sale from padded observed dates, one cohort row at a time."""
    offset, ordinals, anniversaries = dates
    for i, life in enumerate(oldlife):
        day = ordinals[dm[i, :life] - offset]
        due = anniversaries[dm[i, 0] - offset]
        eligible = np.flatnonzero((day >= due) & (limits[i, :life] >= 0))
        n = eligible[0] + 1 if len(eligible) else life
        expected_state = 0 if len(eligible) else (2 if day[-1] >= due else 1)
        assert status[i] == expected_state and mask[i].sum() == n
        assert np.array_equal(roll[i, :n], day[:n] >= due)
        assert delay[i] == (day[n - 1] - due if len(eligible) else -1)


def budgets(part, wins, labels, original_cost, new_cost, archived_cost):
    """Random 50 daily cost. Check conditional expectation and exact saved step-308 permutations."""
    rs = np.random.default_rng({"h1617": 2361, "early": 2362, "late": 2363, "h1315": 2364}[part])
    old_by_month, new_by_month = [], []
    old_picked, new_picked = [], []
    anchor_old, anchor_new = [], []
    picks272 = iter(legacy_budget_draws(part, wins, labels)) if part != "h1315" else None
    with np.load(sp.P3 / "final_book308" / f"book_{part}_50.npz") as ctrl:
        assert np.array_equal(labels, ctrl["wins"].astype(str))
        for j, label in enumerate(labels):
            ids = np.flatnonzero(wins == label)
            selected = ids[np.argsort(rs.random((500, len(ids))), axis=1)[:, :50]]
            anchor = next(picks272) if picks272 is not None else selected
            anchor_old.append(archived_cost[anchor].mean(axis=1))
            anchor_new.append(new_cost[anchor].mean(axis=1))
            saved = ctrl["C0|每日对冲"][j]
            np.testing.assert_allclose(archived_cost[selected].mean(1), saved, atol=.00005, rtol=0)
            old_by_month.append(original_cost[ids].mean())
            new_by_month.append(new_cost[ids].mean())
            old_picked.append(original_cost[selected].mean(1))
            new_picked.append(new_cost[selected].mean(1))
    old_picked, new_picked = np.array(old_picked), np.array(new_picked)
    old_by_month, new_by_month = np.array(old_by_month), np.array(new_by_month)
    anchor_old, anchor_new = np.array(anchor_old), np.array(anchor_new)
    original_budget = cr.budgets()[part]
    np.testing.assert_allclose(anchor_old.mean(), original_budget, atol=1e-7, rtol=0)
    result = {}
    for scope, keep in scopes(part, labels):
        chosen = anchor_new[keep].mean()
        result[scope] = dict(budget=float(chosen), estimate="archived_308" if part == "h1315" else "recovered_272",
                             archived_draws_old=anchor_old[keep].mean(), archived_draws_new=chosen,
                             expected_old=old_by_month[keep].mean(), expected_new=new_by_month[keep].mean(),
                             draws308_old=old_picked[keep].mean(), draws308_new=new_picked[keep].mean(),
                             archived_full_budget=original_budget, archived_c0_error=np.max(np.abs(original_cost - archived_cost)))
    return result


def scopes(part, labels):
    yield "full", np.ones(len(labels), bool)
    if part == "late":
        yield "trim", ~np.isin(labels, sorted(cr.CUTOFF))


def terminal_rows(part, group, labels, windows, statuses, blocked, delay, openpos, dm, dates, members=None):
    rows = []
    offset, ordinals, annivs = dates
    maxday = ordinals[dm.max() - offset]
    for j, label in enumerate(labels):
        ids = np.flatnonzero(windows == label) if members is None else members[j]
        st = statuses[ids]
        closed = st == 0
        data_asof = annivs[dm[ids, 0] - offset] <= maxday
        rows.append(dict(part=part, group=group, cohort=label, unique_contracts=len(ids),
                         closed=closed.sum(), no_observed_expiry_close=(st == 1).sum(),
                         expired_by_part_end_no_close=((st == 1) & data_asof).sum(),
                         only_blocked_exit=(st == 2).sum(), any_exit_limitdown=(blocked[ids] > 0).sum(),
                         delay_gt30=(delay[ids] > 30).sum(), delay_gt90=(delay[ids] > 90).sum(),
                         longest_exit_delay=int(delay[ids].max()),
                         daily_open=(openpos[ids, sp.DAILY] != 0).sum(),
                         any_phase_open=(openpos[ids] != 0).any(1).sum()))
    return rows


def block12(labels, saved, budget):
    draws = cr.monthly_weights(tuple(labels), 12)
    inc = cr.Distribution(saved["V"]).passes(draws, budget)
    exc = cr.Distribution(saved["Vx"]).passes(draws, budget)
    return float(inc.mean()), float((inc & exc).mean())


def independently_check_stress(saved, labels, budget, summary):
    """Directly expand every draw and evaluate its empirical 5% tail, independent of weighted-tail code."""
    decisions = []
    for counts in cr.monthly_weights(tuple(labels), 12):
        indices = np.repeat(np.arange(len(labels)), counts)
        flags = []
        for key in ("V", "Vx"):
            obs = saved[key][indices].ravel()
            cutoff = np.percentile(obs, 5)
            flags.append(obs.mean() >= 0 and obs[obs <= cutoff].mean() >= -budget)
        decisions.append((flags[0], all(flags)))
    np.testing.assert_array_equal(np.mean(decisions, axis=0), [summary["L12_incl"], summary["L12_joint"]])


def run(part, styles=False):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as arr:
        windows = arr["window"].astype(str)
        archived_cost = arr["c0"].astype(float) * 1e4
        paths = {k: arr[k] for k in sp.PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz") as cal:
        dm = cal["dm"]
    original = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS))
    original7 = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS), 7) if styles else None
    original_cost = original[:, sp.DAILY, sp.FEES] + original[:, sp.DAILY, sp.IMPACT]
    oldlife = paths["mask"].sum(1).astype(int)
    assert np.array_equal(dm > 0, paths["mask"] > 0)
    assert np.all(np.diff(dm, axis=1)[dm[:, 1:] > 0] > 0)
    assert np.all((paths["S"][dm > 0] > 0) & (paths["sd"][dm > 0] >= 0))
    dates = date_table(dm)
    paths["delta"], paths["roll"], paths["mask"], status, blocked, delay = prepare(
        paths["S"], paths["sd"], paths["lim"], dm, oldlife, *dates)
    verify_delta(paths, dm, oldlife, dates)
    verify_exit(dm, paths["lim"], oldlife, dates, paths["mask"], paths["roll"], status, delay)
    openpos = open_positions(paths["delta"], paths["mask"], paths["lim"], paths["mk"], paths["roll"], status)
    actual = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS))
    actual7 = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS), 7) if styles else None
    open7 = open_positions(paths["delta"], paths["mask"], paths["lim"], paths["mk"], paths["roll"], status, 7) if styles else None
    labels = np.unique(windows)
    newlife = paths["mask"].sum(1)
    new_cost = actual[:, sp.DAILY, sp.FEES] + actual[:, sp.DAILY, sp.IMPACT]
    budget = budgets(part, windows, labels, original_cost, new_cost, archived_cost)
    assert budget["full"]["archived_c0_error"] < .01
    terminal = terminal_rows(part, "all", labels, windows, status, blocked, delay, openpos, dm, dates)
    rows, replays = [], []
    cases = (("large", "split"), ("lowvol", "split"), ("large", "N7")) if styles else tuple((g, "split") for g in GROUPS)
    for group, rule_name in cases:
        period = 7 if rule_name == "N7" else 5
        nslow = 100 if rule_name == "N7" else 50
        old_out, new_out, pos = (original7, actual7, open7) if period == 7 else (original, actual, openpos)
        same_denom_tr = new_out[:, :, sp.TRADES] * (newlife / oldlife)[:, None]
        pairs, members = [], []
        max_errors = {}
        with np.load(sp.P3 / "final_book348" / f"book_{part}_{group}_N{period}.npz") as n5, np.load(
                sp.CACHE / f"fixedsplit_{part}_{group}.npz") as split:
            assert np.array_equal(labels, n5["wins"].astype(str)) and np.array_equal(labels, split["wins"].astype(str))
            feat = paths[sp.GROUPS[group][1]][:, 0]
            for j, (idx, ph) in enumerate(sp.stock_draws(windows, labels, feat, group)):
                if period == 7:
                    ph = np.random.default_rng([9000, 7, j]).integers(0, 7, size=idx.shape)
                daily, slow = old_out[idx, period], old_out[idx, ph]
                mix = np.concatenate([slow[:, :50], daily[:, 50:]], axis=1)
                references = [(f"N{period}", sp.aggregate(slow, daily), n5)]
                if period == 5:
                    references.append(("split", sp.aggregate(mix, daily), split))
                for rule, stats, archive in references:
                    for key, val in stats.items():
                        if key in archive:
                            k = rule + "_" + key
                            max_errors[k] = max(max_errors.get(k, 0.0), np.max(np.abs(val - archive[key][j])))
                daily, slow = new_out[idx, period], new_out[idx, ph]
                mix = np.concatenate([slow[:, :nslow], daily[:, nslow:]], axis=1)
                metrics = sp.aggregate(mix, daily)
                metrics["Tr_old_life"] = np.concatenate(
                    [same_denom_tr[idx[:, :nslow], ph[:, :nslow]], same_denom_tr[idx[:, nslow:], period]], axis=1).mean(1)
                metrics["daily_Tr_old_life"] = same_denom_tr[idx, period].mean(1)
                positions = np.concatenate([pos[idx[:, :nslow], ph[:, :nslow]], pos[idx[:, nslow:], period]], axis=1)
                metrics["open_names"] = (positions != 0).sum(1)
                metrics["daily_open_names"] = (pos[idx, period] != 0).sum(1)
                metrics["unsettled_names"] = (status[idx] != 0).sum(1)
                pairs.append(metrics)
                members.append(np.unique(idx))
        assert max(max_errors.values()) < 1e-5, max_errors
        replays.append(dict(part=part, group=group, rule=rule_name, **max_errors))
        if period == 5:
            terminal += terminal_rows(part, group, labels, windows, status, blocked, delay, openpos, dm, dates, members)
        saved = {key: np.stack([r[key] for r in pairs]) for key in pairs[0]}
        np.testing.assert_allclose(saved["V"], saved["cost_saved"] + saved["gross_diff"], atol=1e-10)
        cache_name = f"anniv_{part}_{group}" + (f"_{rule_name}" if styles else "")
        np.savez_compressed(CACHE / f"{cache_name}.npz", wins=labels, **saved)
        for scope, keep in scopes(part, labels):
            scoped = {k: v[keep] for k, v in saved.items()}
            row = sp.summarize(group, part, 0, scope, scoped, labels[keep], budget[scope]["budget"])
            if styles:
                row["rule"] = rule_name
            old_budget = budget[scope]["archived_full_budget"]
            row["archived_budget"] = old_budget
            row["archived_budget_pass"] = min(row["mean_V"], row["mean_Vx"]) >= 0 and min(row["ES"],row["ESx"]) >= -old_budget
            if part in cr.STRESS:
                row["archived_budget_L12_incl"], row["archived_budget_L12_joint"] = block12(labels[keep], scoped, old_budget)
                independently_check_stress(scoped, labels[keep], budget[scope]["budget"], row)
            rows.append(row)
            print(group, rule_name, part, scope, {k: round(row.get(k, 0), 4) for k in ("mean_V", "ES", "ESx", "budget", "L12_incl", "L12_joint")}, flush=True)
    return rows, terminal, replays, [dict(part=part, scope=k, **v) for k,v in budget.items()]


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--styles", action="store_true", help="Run the large and low-volatility extension")
    styles = parser.parse_args().styles
    prefix = "anniversary_styles" if styles else "anniversary"
    CACHE.mkdir(parents=True, exist_ok=True)
    outputs = {"summary": [], "terminal": [], "replay": [], "budgets": []}
    for part in sp.PARTS:
        for items, addition in zip(outputs.values(), run(part, styles)):
            items.extend(addition)
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(HERE / f"{prefix}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
