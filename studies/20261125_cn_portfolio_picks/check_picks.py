"""Reprice only the frozen portfolio choices and pair each book with its daily hedge."""

import json
import sys
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S23 = HERE.parent / "20261124_cn_full_library"
S25 = HERE.parent / "20261125_cn_factor_fix"
sys.path.insert(0, str(S23))
from library23 import GROUPS, months, old
from rank23 import BASE
from recheck23 import accruals, locations, resampled_es
from verify_frontier import replay
import book_risk_cash as risk
import cohorts

NEW = ROOT / "outputs" / S25.name
LOCAL = ROOT / "outputs" / HERE.name
ORIGINAL = cohorts.CACHE
FIXED = NEW / ORIGINAL.name
PICKS = dict(r50="R20-496", r100="R22-045", large="R20-500", small="R22-045",
             highvol="R20-500", lowvol="R20-440", C03="R22-590", C08="R20-454",
             C02="R20-464", C04="R20-445")
ETF = ("r100", "small", "C03")
CAT = pd.read_csv(S23 / "catalog.csv")
RULE = CAT.set_index("sid").rule


def net_edge(z):
    """Use the original risk simulator for the low-volatility books only."""
    ids = z.books["lowvol"]
    periods = np.select([z.sd[:, 0] < 0.0223, z.sd[:, 0] < 0.0289], [10, 20], 40)
    ph = np.zeros_like(ids)
    month_index = (z.m // 100 - 2013) * 12 + z.m % 100 - 1
    for k in (10, 20, 40):
        draws = np.random.default_rng([9000, k, month_index]).integers(k, size=ids.shape)
        ph[periods[ids] == k] = draws[periods[ids] == k]
        if k == 20:
            ph20 = draws
    data, hist, week = risk.tape(z)
    sectors = np.unique(z.p.industry[z.valid], return_inverse=True)[1]
    all_cash = risk.run(
        ids, risk.book_beta(z.hist, ids), risk.correlation_ranks(z.hist, ids)[0] < ids.shape[1] // 2,
        sectors, ph, ph20, periods, data, hist, week, z.dt - z.start, z.option, 0.000220669181424236,
    )
    return all_cash[:, -1], all_cash[:, risk.HARD.index("net_edge")]


def check_pair(base, candidate):
    pair = np.stack([base, candidate], axis=1)
    assert pair.shape == (500, 2, 3) and np.isfinite(pair).all()
    return pair


def build():
    LOCAL.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((HERE / "inputs.json").read_text())
    affected = set(inputs["affected_months"])
    for folder, key in [(ORIGINAL, "old_panel_sha256"), (FIXED, "corrected_panel_sha256")]:
        with (folder / "panel.npz").open("rb") as panel_file:
            if file_digest(panel_file, "sha256").hexdigest() != inputs[key]:
                raise ValueError(f"Panel does not match the frozen study input: {folder}")
    lookups = {g: locations(CAT, g) for g in PICKS}
    original_panel = cohorts.load()
    cohorts.CACHE = FIXED
    try:
        panel = cohorts.load()
    finally:
        cohorts.CACHE = ORIGINAL
    funds = {"159915": old.fund("159915")}
    for year in range(2013, 2026):
        for m in months(year):
            dest = LOCAL / f"{m}.npz"
            if dest.exists():
                continue
            result = {}
            if m in (201301, 202001):
                z = cohorts.prepare(original_panel, m)
                for g in (*ETF, "lowvol"):
                    b, c = net_edge(z) if g == "lowvol" else replay(z, g, RULE[PICKS[g]], funds)
                    ref = accruals(m, g, lookups[g], [BASE, PICKS[g]])
                    np.testing.assert_allclose(check_pair(b, c), ref, atol=0.002, rtol=0)
            if m not in affected:
                for g, sid in PICKS.items():
                    result[g] = accruals(m, g, lookups[g], [BASE, sid])
            else:
                z = cohorts.prepare(panel, m)
                with np.load(FIXED / "books_final" / f"{m}.npz") as f:
                    names = list(f["names"])
                    for g, sid in PICKS.items():
                        book = f[g]
                        b = book[:, names.index("daily")]
                        if g in ETF:
                            replay_base, c = replay(z, g, RULE[sid], funds)
                            np.testing.assert_allclose(b, replay_base, atol=0.002, rtol=0)
                        elif g == "lowvol":
                            risk_file = FIXED / "risk" / f"{m}.npz"
                            if risk_file.exists():
                                with np.load(risk_file) as f2:
                                    c = f2[g][:, list(f2["names"]).index(RULE[sid])]
                            else:
                                replay_base, c = net_edge(z)
                                np.testing.assert_allclose(b, replay_base, atol=0.002, rtol=0)
                        else:
                            c = book[:, names.index(RULE[sid])]
                        result[g] = check_pair(b, c)
            tmp = dest.with_suffix(".partial.npz")
            np.savez(tmp, **result)
            tmp.replace(dest)
        print("checked", year, flush=True)


def score():
    annual, summaries = [], []
    for g, sid in PICKS.items():
        rng = np.random.default_rng(4838)
        all_pass = np.ones(1000, dtype=bool)
        pass_months = 0
        unit = GROUPS[g] * cohorts.N / 10000
        for year in range(2013, 2026):
            dates = months(year)
            blocks = []
            for m in dates:
                with np.load(LOCAL / f"{m}.npz") as f:
                    blocks.append(f[g])
            cash = np.stack(blocks)
            assert cash.shape == (len(dates), 500, 2, 3) and np.isfinite(cash).all()
            net = cash[:, :, :, 0]
            count = len(dates) * 500
            k = count // 20
            flat = net.reshape(count, 2)
            fee, linear = cash.mean(axis=(0, 1))[:, 1:].T
            mean_values = flat.mean(axis=0)
            tail_values = np.sort(flat, axis=0)[:k].mean(axis=0)
            gain = np.diff(mean_values).item() / unit
            tail = np.diff(tail_values).item() / unit
            month_means = net.mean(axis=1)
            month_tails = np.sort(net, axis=1)[:, :25].mean(axis=1)
            pass_months += ((month_means[:, 1] >= month_means[:, 0]) & (month_tails[:, 1] > month_tails[:, 0])).sum()
            weights = rng.multinomial(len(dates), np.ones(len(dates)) / len(dates), size=len(all_pass))
            labels = np.repeat(np.arange(len(dates)), 500)
            es = []
            for j in (0, 1):
                ix = np.argsort(flat[:, j])
                es.append(resampled_es(flat[ix, j], labels[ix], weights, k))
            all_pass &= (weights @ (month_means[:, 1] - month_means[:, 0]) >= 0) & (es[1] > es[0])
            annual.append(dict(group=g, sid=sid, year=year, books=count,
                               daily_mean_cny=mean_values[0], rule_mean_cny=mean_values[1],
                               daily_tail_cny=tail_values[0], rule_tail_cny=tail_values[1], gain_bp=gain,
                               tail_gain_bp=tail, saved_bp=(fee[0]-fee[1])/unit,
                               linear_saved_bp=(linear[0]-linear[1])/unit))
        a = pd.DataFrame(annual[-13:])
        weighted = lambda col: np.average(a[col], weights=a.books)
        summaries.append(dict(group=g, sid=sid, books=a.books.sum(), joint_years=((a.gain_bp>=0)&(a.tail_gain_bp>0)).sum(),
                              gain_bp=weighted("gain_bp"), saved_bp=weighted("saved_bp"), linear_saved_bp=weighted("linear_saved_bp"),
                              holding_bp=weighted("gain_bp")-weighted("saved_bp"), min_mean_bp=a.gain_bp.min(),
                              min_tail_bp=a.tail_gain_bp.min(), weak_tail_year=int(a.loc[a.tail_gain_bp.idxmin(), "year"]),
                              joint_months=pass_months, boot_pass=all_pass.mean()))
    a = pd.DataFrame(annual)
    s = pd.DataFrame(summaries)
    assert len(a) == 130 and len(s) == 10 and s.books.eq(77000).all()
    for table, name in [(a, "annual"), (s, "picks")]:
        table.to_csv(HERE / (name + ".csv"), index=False, float_format="%.9f", lineterminator="\n")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    set_num_threads(4)
    build()
    score()
