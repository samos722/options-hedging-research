"""Verify selected private release bundles and restore them below this repository."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def digest(source, sink=None):
    sha = hashlib.sha256()
    while block := source.read(1024 * 1024):
        sha.update(block)
        if sink is not None:
            sink.write(block)
    return sha.hexdigest()


def valid(path, meta):
    if not path.is_file() or path.stat().st_size != int(meta["bytes"]):
        return False
    with path.open("rb") as source:
        return digest(source) == meta["sha256"]


def restore(z, entry, meta, verify_only):
    name = entry.filename
    parts = PurePosixPath(name).parts
    if (entry.file_size != int(meta["bytes"]) or not parts or ".." in parts
            or ":" in name or "\\" in name or name.startswith("/") or ".git" in parts):
        raise ValueError(name)
    dest = ROOT.joinpath(*parts)
    if dest.resolve() != dest or not dest.is_relative_to(ROOT):
        raise ValueError(name)
    if verify_only:
        with z.open(entry) as src:
            if digest(src) != meta["sha256"]:
                raise ValueError(name)
        return
    if dest.exists():
        if valid(dest, meta):
            return
        raise FileExistsError(f"Local file differs, preserving it: {dest}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as sink, z.open(entry) as source:
            if digest(source, sink) != meta["sha256"]:
                raise ValueError(name)
        dest.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", default="", help="e.g. 04- for the four Call studies")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    bundles = {r["file"]: r for r in rows("assets.csv") if r["file"].startswith(args.prefix)}
    if not bundles:
        parser.error("No such bundle prefix")
    files = {k: {} for k in bundles}
    for r in rows("files.csv"):
        if r["archive"] in bundles:
            files[r["archive"]][r["path"]] = r
    for key, meta in bundles.items():
        if not valid(args.directory / key, meta):
            raise ValueError(f"Missing or corrupt archive: {key}")
    for key, expected in files.items():
        with ZipFile(args.directory / key) as z:
            if len(z.infolist()) != len(expected) or set(z.namelist()) != set(expected):
                raise ValueError(key)
            for entry in z.infolist():
                restore(z, entry, expected[entry.filename], args.verify_only)
        print("OK", key, len(expected), flush=True)


if __name__ == "__main__":
    main()
