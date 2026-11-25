"""Stock-path settings for the repository's fixed menu; composite rules reference these paths."""

from itertools import product
import sys
from market_sources import HERE

sys.path.insert(0, str(HERE.parent / "20261124_cn_fee_objective"))
# Export the archived cost, allocation and ETF settings to every ledger from the same source.
import paths as legacy  # noqa: F401
from portfolio_paths import PAIRS, ALLOCATIONS, correlation_ranks  # noqa: F401
from funds import NAMES as FUND_STOCK, OVER  # noqa: F401
from dynamic import fee, linear_fee, lot_order  # noqa: F401
from mixing import intent, SHARES  # noqa: F401

# kind: regular checks, WW, market-period checks, phased quote-day checks, combined
# period and weekend, rotational bands, regimes, cumulative gamma, lag, sleeve, no stock.
REG, WW, MARKET, PERIOD, GRID, ROT, REGIME, CUM, LAG, SPLIT, NONE = range(11)
ALL, END, FRI, WEDEND, BI0, BI1, WEDG, WEDS, BIG, MON, TUE, WED, THU, ENDT, ENDH, EPU, NEVER = range(17)
SPECS = {}


def add(name, kind=REG, cal=ALL, buy=0.0, sell=None, frac=1.0, period=0, phase=-1, aux=0):
    SPECS[name] = (kind, cal, buy, buy if sell is None else sell, frac, period, phase, aux)


add("daily")
add("open_close", cal=NEVER)
add("no_stock", NONE)
for h in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
    add("band" + f"{h:.3f}"[2:].rstrip("0"), buy=h)
for h in (0.005, 0.01, 0.02):
    for side in ("buy", "sell"):
        add(
            "slow_" + side + f"{h:.3f}"[2:].rstrip("0"),
            buy=h if side == "buy" else 0,
            sell=h if side == "sell" else 0,
        )
for h in (0.03, 0.05):
    for side in ("buys", "sells"):
        add(
            f"band{round(h * 100):02}_slow_{side}",
            buy=h if side == "buys" else 0,
            sell=h if side == "sells" else 0,
        )
for name, cal, h in [
    ("week00", END, 0),
    ("week03", END, 0.03),
    ("week05", END, 0.05),
    ("week08", END, 0.08),
    ("wk03", END, 0.03),
    ("wk08", END, 0.08),
    ("wk12", END, 0.12),
    ("week025", END, 0.025),
    ("week075", END, 0.075),
    ("week10", END, 0.1),
    ("wedfri05", WEDEND, 0.05),
    ("bi0", BI0, 0.05),
    ("bi1", BI1, 0.05),
    ("biweek05", BI0, 0.05),
    ("wed_gamma", WEDG, 0.05),
    ("wed_stress", WEDS, 0.05),
    ("bi_gamma", BIG, 0.05),
    ("C2t", ENDT, 0.05),
    ("C2h", ENDH, 0.05),
    ("E1r60", EPU, 0.05),
]:
    add(name, cal=cal, buy=h)
for lbl, cal in zip(("mon", "tue", "wed", "thu"), (MON, TUE, WED, THU)):
    add("wk_" + lbl + "05", cal=cal, buy=0.05)
for v in (0.03, 0.05, 0.08):
    add("week05_edge" if v == 0.05 else f"edge{round(100 * v):02}", cal=END, buy=v, frac=-1)
for b, s in [(3, 8), (8, 3), (2, 6), (2, 10), (4, 6), (4, 10)]:
    add(f"buy{b:02}sell{s:02}", cal=END, buy=b / 100, sell=s / 100)
for v in (10, 15, 20, 30):
    for dest, f in [("edge", -1), ("target", 1)]:
        add(f"daily_b{v}_{dest}", buy=v / 100, frac=f)
for v in (5, 10):
    for f in (25, 50, 75):
        add(f"week_b{v}_fill{f}", cal=END, buy=v / 100, frac=f / 100)
for b, s in [(5, 15), (10, 20)]:
    add(f"week_edge_buy{b}_sell{s}", cal=END, buy=b / 100, sell=s / 100, frac=-1)
for n, h in product((5, 10, 20, 40), (5, 10, 20)):
    for dest, f in [("edge", -1), ("target", 1)]:
        add(f"m{n}_b{h}_{dest}", MARKET, buy=h / 100, frac=f, period=n)
for n in (2, 3, 5, 7, 10, 15, 20, 30, 40, 60):
    add("every" + str(n), PERIOD, period=n)
    if n in (5, 10):
        for side in ("buys", "sells"):
            add(f"every{n}_slow_{side}", PERIOD, period=n, aux=1 if side == "buys" else -1)
for side in ("buys", "sells"):
    add(f"week05_slow_{side}", cal=END, buy=0.05, aux=1 if side == "buys" else -1)
for n in (5, 7):
    for ph in range(n):
        add(f"_slot{n}_{ph}", GRID, END, 0.05, period=n, phase=ph)
for n in (5, 7, 10, 15, 20):
    for h in (0.05, 0.075, 0.1):
        add(f"period{n}_week{h:g}", GRID, END, h, period=n)
for n, h in product((7, 10, 15, 20, 30, 0), (0.05, 0.075, 0.1, 0.15, 9.0)):
    if n or h < 9:
        for tag, cal in (("Fri", FRI), ("End", END)):
            add(f"grid_{tag}_n{n}_h{h:g}", GRID, cal, h, period=n)
for name, cal, mult in [("ww300", END, 1)] + [
    (f"WW{tag}{k}", cal, k) for tag, cal in (("w", END), ("d", ALL)) for k in (1, 2, 4, 8, 16)
]:
    add(name, WW, cal, mult, frac=-1)
for a in (10, 30, 100, 300, 1000, 3000, 10000):
    add(f"WW277_lambda{a}", WW, END, (0.0007 * 300 / (0.00045 * a)) ** (1 / 3), frac=-1)
for tag, cal in (("week", END), ("daily", ALL)):
    for k in (1, 2, 4, 8, 16):
        add(f"branch_WW_{tag}_x{k}", WW, cal, k * (0.0007 * 300 / (0.00045 * 1000)) ** (1 / 3), frac=-1)
for i in (10, 15, 20, 30):
    add(f"week05_cap{i}", cal=END, buy=0.05, aux=i)
for a, j in [("buy", 101), ("sell", 102)]:
    add(f"week05_{a}cap10", cal=END, buy=0.05, aux=j)
add("partial20", frac=0.2)
for name, slot in [
    ("partial", 2),
    ("market_switch", 9),
    ("policy_switch", 10),
    ("market_band", 18),
    ("policy_band", 19),
    ("gamma_band", 20),
    ("_stack_low", 21),
    ("_stack_high", 22),
]:
    add(name, REGIME, aux=slot)
for slot in [*range(3, 9), *range(11, 17)]:
    add(f"_reg{slot}", REGIME, aux=slot)
for wkey, base in (("015", 0.015), ("020", 0.020), ("025", 0.025), ("ww", -1.0)):
    for n in (1, 2, 3):
        for ph in range(n):
            for guard in (0, 1, 2):
                add(f"_rot{wkey}_{n}_{ph}_{guard}", ROT, buy=base, period=n, phase=ph, aux=guard)
for h in (0.0225, 0.01625):
    add(f"_b{h}", buy=h)
for j, w in enumerate(SHARES):
    for high in (0, 1):
        add(f"_s{j}_{high}", SPLIT, buy=w, sell=0.0125 if high else 0.025)
for name, period, cal, idio in [
    ("lag5", 5, NEVER, 0),
    ("lag5_idio", 5, NEVER, 1),
    ("lag10_idio", 10, NEVER, 1),
    ("week05_idio", 0, END, 1),
    ("biweek05_idio", 0, BI0, 1),
]:
    add(name, LAG, cal, 0.05, period=period, aux=idio)
add("cum_gamma", CUM, buy=0.075)
