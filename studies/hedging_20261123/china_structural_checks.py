"""Independently enumerate signed ticket fills, mark shocks and publication timing."""

from types import SimpleNamespace

import numpy as np

from china_industry_source import extract, known_codes
from china_structural import mark_floor


def verify():
    rng = np.random.default_rng(3271)
    for _ in range(35):
        n = 6
        units, spot = rng.uniform(0.1, 2, (2, n))
        base, alt = rng.integers(-2, 3, size=(2, n))
        buy, sell = rng.random((2, 9, n)) > 0.3
        shocks = rng.uniform(-0.19, 0.33, (11, n))

        def executed(q, i):
            return [q[j] if (buy[i, j] if q[j] > 0 else sell[i, j]) else 0 for j in range(n)]

        hist = SimpleNamespace(first_buy=buy, first_sell=sell)
        fills = np.array([executed(base, i) for i in range(len(buy))])
        forecast = SimpleNamespace(hist=hist, first_order=base, units=units, r1=fills)
        adversarial = [0.0]
        for i in range(len(buy)):
            a = executed(alt, i)
            for shock in shocks:
                adversarial.append(sum((a[j] - fills[i, j]) * units[j] * spot[j] * shock[j] for j in range(n)))
        np.testing.assert_allclose(mark_floor(forecast, alt, spot, shocks), min(adversarial), atol=2e-14)
        assert mark_floor(forecast, base, spot, shocks) == 0
    assert known_codes("2024-02-08", ["000001"]) == ("unavailable", [-1])
    # A repeated issuer or an unlabelled page boundary must remain visible.
    for sample in ("01   002772 众兴\n02   002772 众兴", "01   002772 众兴\f002695 惠家"):
        try:
            extract(sample, "industry")
        except ValueError:
            continue
        raise AssertionError("ambiguous issuer classification accepted")
    print("Verified scalar signed-fill marks, zero deviations and CAPCO date/parse boundaries.")


if __name__ == "__main__":
    verify()
