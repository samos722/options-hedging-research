"""Annual absolute tails and pooled paired tails from the corrected, frozen books."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALL_RULES = HERE.parent / "20261124_cn_full_library"
FIX = HERE.parent / "20261125_cn_factor_fix"
PICKS = HERE.parent / "20261125_cn_portfolio_picks"
LEDGERS = ROOT / "outputs" / PICKS.name
NAMES = dict(r50=50, r100=100, large=100, small=100, highvol=100, lowvol=100,
             C03=50, C08=50, C02=50, C04=50)
MONTHS = np.array([y * 100 + m for y in range(2013, 2026)
                   for m in range(1, 12 if y == 2025 else 13) if y * 100 + m != 201601])


def check_all_gates():
    """Reconstitute the complete 25 gate matrix from 23 plus all audited flag flips."""
    keys = ["group", "sid", "year"]
    old = pd.read_csv(ALL_RULES / "annual.csv.gz", usecols=keys + ["gain_bp", "tail_gain_bp"]).set_index(keys)
    flips = pd.read_csv(FIX / "flipped_cells.csv").set_index(keys)
    assert old.index.is_unique and flips.index.is_unique and len(old) == 10 * 1841 * 13
    gates = (old.gain_bp >= 0) & (old.tail_gain_bp > 0)
    assert gates.loc[flips.index].eq(flips.ok).all() and flips.ok.ne(flips.ok_new).all()
    gates.loc[flips.index] = flips.ok_new
    qualified = gates.groupby(level=["group", "sid"]).sum().eq(13)
    counts = qualified.groupby(level="group").sum()
    published = pd.read_csv(FIX / "winners.csv").set_index("group").passing_after
    assert counts.eq(published).all()
    return qualified, counts


def es(values, axis=0):
    count = values.shape[axis]
    assert count % 20 == 0 and np.isfinite(values).all()
    k = count // 20
    return np.sort(values, axis=axis).take(np.arange(k), axis=axis).mean(axis=axis)


def median_tail_book(gains):
    """Return month offset and zero-based row of a representative relative loss."""
    assert gains.shape == (len(MONTHS), 500)
    flat = gains.reshape(-1)
    bottom = np.argsort(flat, kind="stable")[:len(flat) // 20]
    target = np.median(flat[bottom])
    bottom_row = bottom[np.abs(flat[bottom] - target).argmin()]
    return np.unravel_index(bottom_row, gains.shape)


def build():
    listed = pd.read_csv(PICKS / "picks.csv").set_index("group")
    published = pd.read_csv(PICKS / "annual.csv").set_index(["group", "year"])
    qualified, counts = check_all_gates()
    metrics, losses = [], []
    for g, stocks in NAMES.items():
        sid = listed.loc[g, "sid"]
        assert qualified.loc[g, sid]
        unit = stocks * 3_000_000 / 10_000
        blocks = []
        for m in MONTHS:
            with np.load(LEDGERS / f"{m}.npz", allow_pickle=False) as f:
                blocks.append(f[g])
        cash = np.stack(blocks) / unit
        assert cash.shape == (154, 500, 2, 3) and np.isfinite(cash).all()
        base, rule = cash[:, :, 0], cash[:, :, 1]
        gains = rule[:, :, 0] - base[:, :, 0]
        saved = base[:, :, 1] - rule[:, :, 1]
        linear = base[:, :, 2] - rule[:, :, 2]
        gross = gains - saved
        annual = []
        for year in range(2013, 2026):
            subset = cash[MONTHS // 100 == year, :, :, 0].reshape(-1, 2)
            b, c = subset.mean(axis=0)
            bt, ct = es(subset)
            annual.append((year, c-b, ct-bt, ct, bt))
            ref = published.loc[(g, year)]
            np.testing.assert_allclose(np.array([b,c,bt,ct]) * unit,
                                       ref[["daily_mean_cny", "rule_mean_cny", "daily_tail_cny", "rule_tail_cny"]].to_numpy(float),
                                       atol=1e-5, rtol=0)
        a = pd.DataFrame(annual, columns=["year", "gain", "gap", "candidate", "daily"])
        assert ((a.gain >= 0) & (a.gap > 0)).all()
        worst = a.loc[a.candidate.idxmin()]
        weak = a.loc[a.gap.idxmin()]
        np.testing.assert_allclose([gains.mean(), saved.mean(), linear.mean()],
                                   listed.loc[g, ["gain_bp", "saved_bp", "linear_saved_bp"]].to_numpy(float), atol=1e-8, rtol=0)
        metrics.append(dict(group=g, sid=sid, cny_per_bp=unit, eligible_settings=int(counts[g]), joint_years=len(a),
                            books=gains.size, gain_bp=gains.mean(), saved_bp=saved.mean(), linear_saved_bp=linear.mean(),
                            impact_saved_bp=(saved-linear).mean(), gross_incl_funding_bp=gross.mean(),
                            abs_worst_year=int(worst.year), abs_rule_es_bp=worst.candidate, abs_daily_es_bp=worst.daily,
                            paired_es_bp=es(gains.reshape(-1)), paired_count=gains.size//20, weak_margin_year=int(weak.year),
                            min_year_es_margin_bp=weak.gap, min_year_mean_gain_bp=a.gain.min()))
        j, i = median_tail_book(gains)
        losses.append(dict(group=g, case="loss", month=MONTHS[j], book0=i))
    for records, name in [(metrics, "metrics"), (losses, "loss_cases")]:
        pd.DataFrame(records).to_csv(HERE / (name + ".csv"), index=False, float_format="%.9f", lineterminator="\n")


if __name__ == "__main__":
    build()
