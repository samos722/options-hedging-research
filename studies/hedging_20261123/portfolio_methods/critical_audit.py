"""Read-only checks of raw data, archived tail statistics, and intraday availability."""
import ast
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio_methods import calendar_risk as cr
from split_policy import CMS, HERE


def audit():
    records = []
    for folder in ("etf_daily", "minute30_hf", "minute30", "minute30_bs", "stocks", "stocks_raw", "prices"):
        paths = [p for p in (CMS/"data"/folder).iterdir() if p.is_file() and not p.name.startswith(".")]
        bad = 0
        for p in paths:
            with p.open("rb") as f:
                head = f.read(16)
            zero_prefix = bool(head) and not any(head)
            bad += zero_prefix
            if folder == "etf_daily":
                content = p.read_bytes()
                records.append(dict(folder=folder, file=p.name, bytes=len(content),
                    check="entire_file", all_nul=bool(content) and not any(content)))
        records.append(dict(folder=folder, file="ALL", check="first_16_bytes_only",
                            files=len(paths), zero_prefix=bad))
    pd.DataFrame(records).to_csv(HERE/"raw_data_audit.csv", index=False)

    tail_rows = []
    for group in cr.TYPES:
        for rule in cr.RULES:
            for part in cr.PARTS:
                _, v, vx, _ = cr.load_book(group, rule, part)
                for field, arr in (("V", v), ("Vx", vx)):
                    flat = np.sort(arr.ravel())
                    assert len(flat) % 20 == 0
                    exact = flat[:len(flat)//20].mean()
                    tail_rows.append(dict(group=group, rule=rule, part=part, field=field,
                        books=len(flat), boundary_tie=flat[len(flat)//20-1] == flat[len(flat)//20],
                        difference_bp=cr.tail(arr)-exact))
    t = pd.DataFrame(tail_rows)
    t.to_csv(HERE/"tail_definition_audit.csv", index=False)

    # Execute only the original pure _read function; stub its raw-file reader.
    # The module's absent dependencies are deliberately not imported.
    src = CMS/"src/final_intraday176.py"
    tree = ast.parse(src.read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_read")
    assert isinstance(fn.body[0], ast.ImportFrom) and fn.body[0].names[0].name == "p3_timing"
    fn.body = fn.body[1:]  # Replace only the unavailable reader import with a stub.
    hm = ("10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30")
    frame = pd.DataFrame({"day": ["2020-01-02 "+h for h in (*hm, "15:00")], "open": 100., "close": 100.})
    state = {"frame": frame}
    env = {"pd": pd, "np": np, "HM": hm,
           "PT": SimpleNamespace(_read30=lambda *args: state["frame"].copy())}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), env)
    complete = len(env["_read"]("SYNTHETIC", CMS))
    state["frame"] = frame.iloc[:-1]
    preclose = len(env["_read"]("SYNTHETIC", CMS))
    assert complete == 1 and preclose == 0
    summary = dict(
        tail_comparisons=len(t), max_tail_difference_bp=t.difference_bp.abs().max(),
        intraday_complete_day_rows=complete, intraday_same_1430_information_without_1500_rows=preclose,
        missing_historical_sources=[p for p in ("src/config.py", "src/final_etf236.py", "src/etf_daily.py") if not (CMS/p).exists()],
        interpretation="Original whole-day _read cannot directly serve a causal 14:30 availability mask; this does not establish bias in every historical close-based test.")
    (HERE/"critical_audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    audit()
