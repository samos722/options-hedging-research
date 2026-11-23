"""Maintain navigation and a metadata-only inventory; never run research code."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LINKS = {
    ROOT.parent / "README.md": "cms/WORKSPACE.md",
    ROOT.parent / "GOAL.md": "cms/GOAL.md",
    ROOT.parent / "reports": "cms/deliverables",
    ROOT / "deliverables/01_current_research.pdf": "../studies/hedging_20261123/hedging_report.pdf",
    ROOT / "deliverables/02_historical_classification.pdf": "../outputs/report_etf236/call_分类账_推荐规则报告.pdf",
    ROOT / "deliverables/03_user_supplied_classification.pdf": "../archive/imports/20261123/call_分类账_推荐规则报告.pdf",
}
PAGES = ["GOAL.md", "README.md", "WORKSPACE.md", "docs/README.md",
         "docs/CURRENT_STATE.md", "deliverables/README.md", "archive/README.md",
         "maintenance/README.md", "src/README.md", "report/README.md"]
EXCLUDE = {".git", "__pycache__", ".venv", "node_modules", ".DS_Store"}


def links():
    for path, target in LINKS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            if os.readlink(path) != target:
                raise ValueError(f"Existing link differs: {path}")
        elif path.exists():
            raise ValueError(f"Will not replace existing file: {path}")
        else:
            path.symlink_to(target)
    print(f"Navigation links ready: {len(LINKS)}")


def check():
    for path, target in LINKS.items():
        if not path.is_symlink() or os.readlink(path) != target or not path.exists():
            raise ValueError(f"Broken or unexpected navigation link: {path}")
    manifest = json.loads((ROOT / "maintenance/organization_moves.json").read_text())
    for row in manifest["moves"]:
        p = ROOT / row["new_path"]
        if p.stat().st_size != row["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Moved source changed: {p}")
    count = 0
    for page in PAGES:
        path = ROOT / page
        # WORKSPACE.md is rendered via the parent workspace README link.
        base = ROOT.parent if page == "WORKSPACE.md" else path.parent
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            target = unquote(target.strip("<>").split("#", 1)[0])
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            if not (base / target).exists():
                raise ValueError(f"Broken link in {page}: {target}")
            count += 1
    print(f"Verified {len(LINKS)} shortcuts, {len(manifest['moves'])} source checksums, {count} document links.")


def inventory():
    rows, totals = [], defaultdict(lambda: {"files": 0, "bytes": 0, "symlinks": 0, "extensions": Counter()})
    excluded_outputs = {"maintenance/inventory.json", "docs/FILE_INVENTORY.md"}
    for base, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE)
        for name in sorted(files):
            if name in EXCLUDE:
                continue
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel in excluded_outputs:
                continue
            st = path.lstat()
            row = {"path": rel, "bytes": st.st_size, "symlink": path.is_symlink()}
            if path.is_symlink():
                row["target"] = os.readlink(path)
                row["target_exists"] = path.exists()
            rows.append(row)
            group = rel.split("/")[0] if "/" in rel else "(root files)"
            total = totals[group]
            if row["symlink"]:
                total["symlinks"] += 1
            else:
                total["files"] += 1
                total["bytes"] += st.st_size
                total["extensions"][path.suffix or "no extension"] += 1
    now = datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")
    payload = {"generated_at": now, "root": str(ROOT), "excludes": sorted(EXCLUDE),
               "notes": "Metadata only; no directory symlinks followed. Inventory outputs excluded.",
               "totals": dict(totals), "files": rows}
    (ROOT / "maintenance/inventory.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 文件清点", "", f"生成时间：{now}。通过 `maintenance/workspace.py inventory` 生成。", "",
             "按全目录元数据清点；排除Git内部、Python缓存、环境、node_modules和Finder元数据。符号链接单列，不重复计算目标。", "",
             "| 目录 | 普通文件数 | 大小（GiB） | 符号链接 | 主要扩展名 |",
             "|---|---:|---:|---:|---|"]
    for name, total in sorted(totals.items()):
        ext = ", ".join(f"{k}: {v}" for k, v in total["extensions"].most_common(4))
        lines.append(f"| `{name}` | {total['files']:,} | {total['bytes']/1024**3:.3f} | {total['symlinks']} | {ext} |")
    size = sum(t["bytes"] for t in totals.values())
    count = sum(t["files"] for t in totals.values())
    lines.extend(["", f"合计：{count:,} 个普通文件，{size/1024**3:.2f} GiB。清单自身不计入。", "",
                  "完整逐文件路径和大小保存在本地 `maintenance/inventory.json`，不纳入Git。", "",
                  "大小不代表研究资格：`data_ext2/`、`data_ext3/`及含退市股票的目录属于历史存留；整理不将它们自动纳入当前样本。", "",
                  "`data/`含个股日线、分钟线、ETF日线等，但目录存在不证明覆盖完整、时间戳可用或等同于真实业务数据。", "",
                  "[返回项目首页](../README.md) · [整理记录](../maintenance/README.md)"])
    (ROOT / "docs/FILE_INVENTORY.md").write_text("\n".join(lines) + "\n")
    print(f"Inventoried {count:,} regular files, {size/1024**3:.2f} GiB; raw data contents not read.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("links", "check", "inventory"))
    args = parser.parse_args()
    {"links": links, "check": check, "inventory": inventory}[args.action]()
