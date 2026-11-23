"""Independently enumerate signed ticket fills, mark shocks and publication timing."""

from argparse import ArgumentParser
from hashlib import sha256
import re
import subprocess
from types import SimpleNamespace

import numpy as np

from china_industry_source import ROOT, extract, known_codes, retrieve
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


FILINGS = [
    ('000537', '2024-04-30/1219916583', '2023H1', 44, 'D44', '02fe5b109d4d0a3c94192cfdb409a2ec66572c29a99bb2e2f523d0fe4dc11e18'),
    ('002872', '2024-04-26/1219835984', '2023H1', 27, 'CE27', '8047803d07aa1b06fa6f5f2750fcbdeb47353a973be46bf4417e94dbf8441992'),
    ('601028', '2024-10-16/1221395732', '2024H1', 9, 'B09', '01113ab23b16f8e2acdf0a0e40689c06d07b52249ce731ac6cb39574d962a7d0'),
]


def issuer_filings():
    # Public notices issued near the classification date provide a second publisher.
    from china_industry_source import classifications
    base = ROOT / "issuer_filings"
    base.mkdir(parents=True, exist_ok=True)
    for ticker, path, vintage, division, tag, digest in FILINGS:
        pdf = base / (ticker + ".pdf")
        data = retrieve(pdf, "https://static.cninfo.com.cn/finalpage/" + path + ".PDF", b"%PDF")
        assert sha256(data).hexdigest() == digest
        text = re.sub(r"\s+", "", subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode())
        period = vintage[:4] + ("年上半年" if vintage.endswith("1") else "年下半年")
        phrase = period + "上市公司行业分类结果"
        assert ticker in text and phrase in text
        around = text.index(phrase)
        assert tag in text[max(0, around-100):around+125]
        assert classifications(vintage)[ticker] == division
    assert classifications("2023H2")["601028"] == 51
    print("Verified three issuer disclosures, including the prior wholesale classification of 601028.")


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--issuer-filings", action="store_true")
    verify()
    if args.parse_args().issuer_filings:
        issuer_filings()
