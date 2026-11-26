"""Record the decisions using the 83 settled training cohorts alone."""

import numpy as np
import pandas as pd
from run50 import CELLS, HERE, OUT, POLICIES, TRAIN, prev


def main():
    audit = pd.read_csv(TRAIN / "training_dates.csv")
    months = audit.loc[audit.included, "month"].to_numpy()
    assert len(months) == 83 and (months < 202001).all()
    rows = []
    for key in [*prev.GROUPS, "large_csi"]:
        g = "large" if key == "large_csi" else key
        total = np.zeros(len(CELLS))
        eligible = np.ones(len(CELLS), dtype=bool)
        for year in np.unique(months // 100):
            cash = []
            for month in months[months // 100 == year]:
                with np.load(OUT / f"{month}.npz") as f:
                    cash.append(f[key][:, :, 0])
            cash = np.concatenate(cash) / (300 * prev.SIZE[g])
            gain = (cash[:, :-1] - cash[:, [-1]]).sum(axis=0)
            tail = np.sort(cash, axis=0)[: len(cash) // 20].mean(axis=0)
            eligible &= (gain >= 0) & (tail[:-1] > tail[-1])
            total += gain
        idx = int(np.argmax(np.where(eligible, total, -np.inf)))
        rows.append(
            [
                key,
                POLICIES[idx] if eligible.any() else "daily",
                int(eligible.sum()),
                total[idx] / (len(months) * 500) if eligible.any() else 0.0,
            ]
        )
    frame = pd.DataFrame(rows, columns=["group", "id", "eligible", "train_gain_bp"])
    frame.to_csv(HERE / "train_frozen.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
