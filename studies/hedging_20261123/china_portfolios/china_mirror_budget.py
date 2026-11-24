"""Transfer the separately registered common-date probability comparison to Shenzhen."""

import numpy as np
from china_portfolios.china_mirror_summary import read, save, subgroups, top_mean
from portfolio_methods.paired_tv import PairedBudget, weighted_es


def run():
    w = read("windows")
    rows, weights = [], []
    cohorts = dict(subgroups(w))
    main = [
        (k, cohorts[k])
        for k in ["2024_25_50", "2024_25_100", "stress_2020_50", "fixed_2026_12"]
    ]
    common = set(cohorts["2024_25_50"].signal) & set(cohorts["2024_25_100"].signal)
    assert len(common) == 37
    for scope, g in main[:2]:
        main.append((scope + "_common", g[g.signal.isin(common)]))
    for scope, g in main:
        loss = g.pivot(index="signal", columns="method", values="loss_bp").sort_index()
        for method in ["ref02", "sym03", "buy04", "sell04"]:
            test = PairedBudget(loss.daily, loss[method])
            for rho in [0.0, 0.01, 0.025, 0.05]:
                mean = test.worst_mean(rho)
                risk = test.worst_es(rho)
                np.testing.assert_allclose(
                    mean.value, mean.weights @ (loss.daily - loss[method]), atol=1e-8
                )
                es0 = weighted_es(loss.daily.to_numpy(), risk.weights)
                es1 = weighted_es(loss[method].to_numpy(), risk.weights)
                np.testing.assert_allclose(es1 - es0, risk.value, atol=1e-8)
                if rho == 0:
                    np.testing.assert_allclose(
                        [es0, es1],
                        top_mean(loss[["daily", method]].to_numpy().T),
                        atol=1e-8,
                    )
                meta = dict(scope=scope, method=method, rho=rho, windows=len(loss))
                rows.append(
                    meta
                    | dict(
                        min_net_bp=mean.value,
                        max_es_gap_bp=risk.value,
                        daily_es_at_max_bp=es0,
                        candidate_es_at_max_bp=es1,
                    )
                )
                for target, bound in [("min_net", mean), ("max_es", risk)]:
                    assert test.radius(bound.weights) <= rho + 1e-8
                    for day, p in zip(loss.index, bound.weights):
                        if abs(p - 1 / len(loss)) > 1e-8:
                            weights.append(
                                meta
                                | dict(
                                    target=target,
                                    signal=day,
                                    from_weight=1 / len(loss),
                                    to_weight=p,
                                )
                            )
    save("budget", rows)
    save("budget_weights", weights)


if __name__ == "__main__":
    run()
