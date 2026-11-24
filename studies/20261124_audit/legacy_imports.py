"""List the early-research modules that scripts under src/ and report/ import but the repository lacks.

src/ and report/ are multi-directory packages (see their __init__.py), so a module counts as
present when any file of that name exists anywhere inside the package. Standard library only.
Writes legacy_missing_modules.csv here.
"""

import ast
import csv
import io
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGES = ("src", "report")


def present(root, package):
    folder = root / package
    return {p.stem for p in folder.rglob("*.py")} | {p.name for p in folder.iterdir() if p.is_dir()}


def scan(root):
    have = {package: present(root, package) for package in PACKAGES}
    importers = defaultdict(set)
    scripts = 0
    for package in PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            scripts += 1
            name = path.relative_to(root).as_posix()
            for node in ast.walk(ast.parse(path.read_bytes())):
                wanted = []
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level == 1:
                        wanted = [(package, module.split(".")[0])] if module else [(package, a.name) for a in node.names]
                    elif node.level == 0 and module.split(".")[0] in have:
                        owner, _, rest = module.partition(".")
                        wanted = [(owner, rest.split(".")[0])] if rest else [(owner, a.name) for a in node.names]
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if parts[0] in have and len(parts) > 1:
                            wanted.append((parts[0], parts[1]))
                for owner, module in wanted:
                    if module not in have[owner]:
                        importers[f"{owner}.{module}"].add(name)
    blocked = set().union(*importers.values()) if importers else set()
    with (HERE / "legacy_missing_modules.csv").open("w", encoding="utf-8", newline="\n") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["missing_module", "importing_scripts", "example_importer"])
        for module, users in sorted(importers.items(), key=lambda item: (-len(item[1]), item[0])):
            writer.writerow([module, len(users), sorted(users)[0]])
    print(f"{scripts} scripts under src/ and report/; {len(blocked)} import at least one of {len(importers)} missing modules")


if __name__ == "__main__":
    archive = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=zip",
                                       "pre-prune-20261124", *PACKAGES])
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(io.BytesIO(archive)) as package:
        package.extractall(folder)
        scan(Path(folder))
