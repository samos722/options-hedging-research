"""Full factorial stock-only replay on the corrected panel; CNY cash in local monthly caches."""
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path.insert(0, str(STUDIES / "20261125_cn_stock_only_picks"))
from ledgers32 import MONTHS, OUTPUTS, SIZE, place, stores
from replay32 import N, load, prepare
from rules import fee, linear_fee, lot_order

OUT = OUTPUTS / HERE.name
PERIODS = (3, 5, 10, 15)
OFF, DELTA, SYM, ASYM, WW = range(5)
CODES = ("0", "D", "S", "A", "W")
LABEL = ("不额外交易", "直接回 Delta", "对称 0.05，越界回 Delta", "买 0.04／卖 0.10，越界回 Delta", "1 倍 WW，越界到带边")
CELLS = list(product(PERIODS, (DELTA, SYM, ASYM, WW), (OFF, SYM, ASYM, WW)))
BENCH = "R20-311"
SPECS = np.asarray([(1, DELTA, OFF), *CELLS], dtype=np.int64)
LIMIT_CNY = 0.002


def cell_id(n, due, weekend):
    return f"{n:02d}-{CODES[due]}-{CODES[weekend]}"


def previous_name(n, due, weekend):
    tags = {SYM:"F", ASYM:"U", WW:"W"}
    if due == DELTA:
        return f"every{n}" if weekend == OFF else f"A{n}{tags[weekend]}_100_none_0_none"
    if weekend == OFF:
        return f"B{n}{tags[due]}_100_none_0_none"
    return ""


def make_menu():
    old = pd.read_csv(STUDIES / "20261125_cn_rule_parameters/parameters.csv").set_index("原规则名")
    rows = []
    for n, due, weekend in CELLS:
        name = previous_name(n, due, weekend)
        old_id = old.at[name, "同参数在池代表ID"] if name else ""
        rows.append(dict(grid_id=cell_id(n,due,weekend), period=n, due=CODES[due], weekend=CODES[weekend],
                         due_operation=LABEL[due], weekend_operation=LABEL[weekend], historical_id=old_id))
    menu = pd.DataFrame(rows)
    assert len(menu) == menu.grid_id.nunique() == 64
    assert (menu.historical_id != "").sum() == 28
    return menu


@njit(cache=True)
def destination(action, position, target, width):
    gap = target - position
    if action == DELTA:
        return target
    if action == WW:
        return min(max(position, target - width), target + width)
    if action == SYM and abs(gap) > 0.05:
        return target
    if action == ASYM and (gap > 0.04 or gap < -0.10):
        return target
    return position


@njit(cache=True, parallel=True)
def stock_cash(close, delta, width, units, sd, adv, lim, last, fix, option, phase, week, specs):
    cash = np.empty((len(close), len(specs), 3))
    for i in prange(len(close)):
        for k, (period, due_action, weekend_action) in enumerate(specs):
            held = prev_price = costs = linear = 0.0
            net = option[i] * N
            opened = pending = False
            quote = -1
            for t in range(last[i]+1):
                px = close[i,t]
                if not np.isfinite(px):
                    continue
                if quote >= 0:
                    net += held * (px - prev_price - 0.02/252 * prev_price) * N
                quote += 1
                prev_price = px
                final = t >= fix[i]
                if not final and not np.isfinite(delta[i,t]):
                    continue

                due = False
                if final:
                    target = 0.0
                elif not opened:
                    target = delta[i,t]
                else:
                    due = (quote + phase[i]) % period == 0 or pending
                    action = due_action if due else weekend_action if week[t] else OFF
                    target = destination(action, held, delta[i,t], width[i,t])

                order = lot_order(target-held, held, final, units[i,t], units[i,t])
                blocked = lim[i,t]*order > 0
                pending = due and blocked
                if order != 0 and not blocked:
                    charge = fee(order, px, sd[i,t], adv[i,t])*N
                    costs += charge
                    linear += linear_fee(order, px)*N
                    net -= charge
                    held += order
                    opened = True
                if final and abs(held)<1e-11:
                    break
            cash[i,k,0] = net if abs(held)<1e-9 else np.nan
            cash[i,k,1] = costs
            cash[i,k,2] = linear
    return cash


def reference_cash(z, cash):
    checks = []
    every_idx = [0] + [CELLS.index((n,DELTA,OFF))+1 for n in PERIODS]
    every_names = ["daily"] + [f"every{n}" for n in PERIODS]
    with np.load(place("20261124_cn_963_intraday/paths_final",z.m)) as f:
        np.testing.assert_array_equal(z.valid, f["valid"])
        names = f["names"].tolist()
        expected = f["cash"][:,[names.index(s) for s in every_names]]
        error = np.max(np.abs(cash[:,every_idx] - expected))
        assert error < LIMIT_CNY, (z.m,"stock",error)
        checks.append(error)

    named = [(j,previous_name(*cell)) for j,cell in enumerate(CELLS,start=1)]
    mixed = [(j,name) for j,name in named if name.startswith(("A","B"))]
    assert len(mixed)==24
    results = {}
    with ExitStack() as stack:
        sources = {}
        for group in SIZE:
            # Loop through the 50/100 stocks in original book order, using compensated accuracy of float64.
            ids = z.books[group]
            books = np.zeros((len(ids),len(SPECS),3))
            for slot in ids.T:
                books += cash[slot]
            for stage, cols, rule_names in ((20,every_idx,every_names),
                                           (21,[j for j,_ in mixed],[s for _,s in mixed])):
                folder = stores(group,stage)[0]
                if folder not in sources:
                    archive = stack.enter_context(np.load(place(folder,z.m)))
                    names = archive["names"].tolist()
                    sources[folder] = archive, [names.index(s) for s in rule_names]
                archive, indices = sources[folder]
                expected = archive[group][:,indices,:3]
                error = np.max(np.abs(books[:,cols] - expected))
                assert error < LIMIT_CNY, (z.m,group,stage,error)
                checks.append(error)
            results[group] = books
    return results, max(checks)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    menu = make_menu()
    menu.to_csv(HERE/"grid.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    panel = load()
    for i, m in enumerate(MONTHS):
        path = OUT/f"{m}.npz"
        if path.exists():
            continue
        z = prepare(panel,m)
        cash = stock_cash(z.close,z.delta,z.width,z.units,z.sd,z.adv,z.tape("limit"),
                          z.last,z.fix,z.option,z.phase,z.p.week[z.ii],SPECS)
        assert np.isfinite(cash).all(), m
        books, error = reference_cash(z,cash)
        tmp = OUT/f"{m}.tmp.npz"
        np.savez(tmp, **books, max_error_cny=error, eligible_names=len(z.valid),
                 ids=[BENCH,*menu.grid_id])
        tmp.replace(path)
        if i == 0 or (i+1)%25 == 0 or i+1 == len(MONTHS):
            print(f"{i+1}/{len(MONTHS)} vintages complete; checked {m}, {error:.8f} CNY",flush=True)


if __name__=="__main__":
    set_num_threads(min(8,get_num_threads()))
    with threadpool_limits(1, user_api="blas"):
        run()
