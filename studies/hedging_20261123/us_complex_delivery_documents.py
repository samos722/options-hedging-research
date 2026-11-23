"""Pinned official documents supporting complex delivery terms; originals stay in the ignored cache."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import requests

from provider_audit import OUT


ROOT = OUT / "us_complex_delivery_early" / "notices"
DOCUMENTS = {
    "goog_dtc_0775": ("2015-04-27", "https://www.dtcc.com/-/media/Files/pdf/2015/4/27/0775-15.pdf"),
    "goog_occ_36629": (
        "2015-04-24",
        "https://www.miaxglobal.com/sites/default/files/alert-files/GOOG_Distribution_36629.pdf",
    ),
    "ppl_occ_36769": (
        "2015-05-18",
        "https://www.miaxglobal.com/sites/default/files/alert-files/PPL_Distribution_36769.pdf",
    ),
    "ppl_8937": (
        "2015-06-04",
        "https://www.pplweb.com/wp-content/uploads/2015/06/PPL-Form-8397-Signed-v6-Talen-website-addition-2015-06-04.pdf",
    ),
    "mas_occ_36919": (
        "2015-06-17",
        "https://www.miaxglobal.com/sites/default/files/alert-files/MAS_Distribution_36919.pdf",
    ),
    "mas_tax": (
        "2015-07-10",
        "https://s1.q4cdn.com/387119661/files/doc_downloads/spin_off_tax/TopBuild-Tax-Basis-Instructions.pdf",
    ),
    "nyx_8937": (
        "2013-12-06",
        "https://s2.q4cdn.com/154085107/files/doc_downloads/corporate_actions/nyse-euronext-form-8937-report-of-organizational-actions-affecting-basis-of-securities-signed-12-6-13.pdf",
    ),
    "kmr_quarterly": (
        "2013-10-30",
        "https://s24.q4cdn.com/126708163/files/doc_financials/2013/q3/KMI_3Q_Rpt_2013.pdf",
    ),
}

# Original publisher URLs above. Old sites have moved; these are fixed archived copies of their PDFs.
ARCHIVE = {
    "goog_dtc_0775": "https://web.archive.org/web/20201127201455id_/https://www.dtcc.com/-/media/Files/pdf/2015/4/27/0775-15.pdf",
    "ppl_8937": "https://web.archive.org/web/20150919020030id_/http://www.pplweb.com/wp-content/uploads/2015/06/PPL-Form-8397-Signed-v6-Talen-website-addition-2015-06-04.pdf",
    "mas_tax": "https://web.archive.org/web/20200921145825id_/https://s1.q4cdn.com/387119661/files/doc_downloads/spin_off_tax/TopBuild-Tax-Basis-Instructions.pdf",
}


def document(key, fetch=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    date, url = DOCUMENTS[key]
    pdf, meta = ROOT / (key + ".pdf"), ROOT / (key + ".json")
    if not meta.is_file():
        if not fetch:
            raise FileNotFoundError(key)
        result = requests.get(ARCHIVE.get(key, url), timeout=30)
        result.raise_for_status()
        if not result.content.startswith(b"%PDF-"):
            raise ValueError(f"{key}: source did not return a PDF")
        with NamedTemporaryFile(dir=ROOT, delete=False) as handle:
            handle.write(result.content)
            stage = Path(handle.name)
        stage.replace(pdf)
        m = dict(
            source=url,
            response_url=result.url,
            document_date=date,
            retrieved_utc=datetime.now(timezone.utc).isoformat(),
            sha256=sha256(result.content).hexdigest(),
            bytes=len(result.content),
        )
        temp = meta.with_suffix(".tmp")
        temp.write_text(json.dumps(m, indent=2))
        temp.replace(meta)
    m = json.loads(meta.read_text())
    assert (
        m["source"] == url
        and m["document_date"] == date
        and m["sha256"] == sha256(pdf.read_bytes()).hexdigest()
    )
    return m


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    for key in DOCUMENTS:
        print(key, document(key, args.fetch)["sha256"])
