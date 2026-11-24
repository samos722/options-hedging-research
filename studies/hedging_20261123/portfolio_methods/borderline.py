"""Post-hoc Monte Carlo precision check for the two borderline original recommendations."""
import numpy as np
import pandas as pd

from portfolio_methods.calendar_risk import CUTOFF, HERE, Distribution, budgets, load_book, month_number


def draw_counts(size, batch, rng):
    # The geometric-block construction is equivalent to restarting at each step with p=1/12.
    rows = np.arange(batch)
    w = np.zeros((batch, size), dtype=np.int64)
    position = rng.integers(size, size=batch)
    w[rows, position] += 1
    for _ in range(1, size):
        restart = rng.random(batch) < 1 / 12
        position = np.where(restart, rng.integers(size, size=batch), (position + 1) % size)
        w[rows, position] += 1
    return w


def check(group, part, trim):
    wins, v, vx, _ = load_book(group, "N5", part)
    keep = [i for i, w in enumerate(wins) if not trim or w not in CUTOFF]
    months = np.array([month_number(wins[i]) for i in keep])
    months -= months.min()
    size = int(months.max() + 1)
    rng = np.random.default_rng(np.random.SeedSequence([79001, size]))
    budget = budgets()[part]
    incl, excl = Distribution(v[keep]), Distribution(vx[keep])
    success = np.zeros(2, dtype=int)
    for _ in range(40):
        counts = np.ascontiguousarray(draw_counts(size, 5000, rng)[:, months])
        a, b = incl.passes(counts, budget), excl.passes(counts, budget)
        success += [a.sum(), (a & b).sum()]
    prob, joint = success / 200000
    return dict(group=group, part=part, scope="trim" if trim else "full", draws=200000,
                p_incl=prob, p_joint=joint, mc_halfwidth=1.96*np.sqrt(prob*(1-prob)/200000))


if __name__ == "__main__":
    rows = [check("ind_elec", "h1315", False), check("div", "late", False), check("div", "late", True)]
    pd.DataFrame(rows).to_csv(HERE / "borderline.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
