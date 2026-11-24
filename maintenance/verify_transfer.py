"""Check SHA-256 for every file in a portable workspace, without modifying it."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path, PurePosixPath


def verify(root, manifest):
    failures = checked = 0
    seen = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            sha, name = line.rstrip("\r\n").split("  ", 1)
            relative = PurePosixPath(name)
            if (
                len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in name
                or ":" in name
                or name in seen
            ):
                raise ValueError(f"Invalid manifest entry {name!r}")
            seen.add(name)
            path = root.joinpath(*relative.parts)
            try:
                with path.open("rb") as f:
                    digest = hashlib.sha256()
                    while buf := f.read(4 * 1024 * 1024):
                        digest.update(buf)
                if digest.hexdigest() != sha:
                    raise ValueError("SHA-256 differs")
            except (OSError, ValueError) as exc:
                print(f"{relative}  {exc}", flush=True)
                failures += 1
            checked += 1
            if checked % 10000 == 0:
                print(f"Checked {checked:,} files", flush=True)
    if not checked or failures:
        raise SystemExit(f"{failures} failures in {checked:,} files")
    print(f"Verified {checked:,} files")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "SHA256SUMS.txt",
    )
    m = p.parse_args().manifest.resolve()
    verify(m.parent, m)
