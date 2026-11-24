"""Keep the navigation pages honest: check every Markdown link and refresh the copies beside the repository."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
DESKTOP_HOME = ROOT / "maintenance/.desktop-home.md"
HOME_TEMPLATE = ROOT / "maintenance/WORKSPACE.md"
# Pages shown in the folder that contains the repository, and the repository page each one mirrors.
DESKTOP_LINKS = {
    ROOT.parent / "README.md": DESKTOP_HOME,
    ROOT.parent / "AGENTS.md": ROOT / "AGENTS.md",
    ROOT.parent / "HANDOFF.md": ROOT / "HANDOFF.md",
    ROOT.parent / "GOAL.md": ROOT / "docs/GOAL.md",
    ROOT.parent / "WINDOWS.md": ROOT / "maintenance/WINDOWS.md",
    ROOT.parent / "reports": ROOT / "deliverables",
}
MARKDOWN_LINK = re.compile(r"\]\(([^)]+)\)")
SKIP = {".git", ".venv", "outputs", "data", "data_ext", "data_ext2", "data_ext3", "external", "report"}


def relative_target(path, target):
    return Path(os.path.relpath(target, path.parent)).as_posix()


def portable_alias_content(path, target):
    """Copy a page with its links resolved from the copy's own folder."""
    if target.suffix.lower() != ".md" or target == DESKTOP_HOME:
        return target.read_bytes()

    def rebase(match):
        ref = match.group(1)
        if ref.startswith(("#", "/", "mailto:")) or "://" in ref:
            return match.group(0)
        url, sep, anchor = ref.partition("#")
        relative = relative_target(path, target.parent / unquote(url.strip("<>")))
        return "](" + quote(relative, safe="/.%_-") + sep + anchor + ")"

    return MARKDOWN_LINK.sub(rebase, target.read_text(encoding="utf-8")).encode("utf-8")


def members(target):
    return [item for item in target.iterdir() if item.is_file() and not item.name.startswith(".")]


def matches_alias(path, target):
    if path.is_symlink():
        return path.exists() and os.readlink(path) == relative_target(path, target)
    if target.is_dir():
        return path.is_dir() and all(matches_alias(path / item.name, item) for item in members(target))
    return path.is_file() and path.read_bytes() == portable_alias_content(path, target)


def links():
    """Write or refresh the copies in the parent folder. Extra files there are reported, never removed."""
    home = portable_alias_content(ROOT.parent / "README.md", HOME_TEMPLATE).decode("utf-8")
    if not DESKTOP_HOME.is_file() or DESKTOP_HOME.read_text(encoding="utf-8") != home:
        # Windows refuses to truncate a hidden file opened for writing; update it in place.
        with DESKTOP_HOME.open("r+" if DESKTOP_HOME.is_file() else "w", encoding="utf-8", newline="") as stream:
            stream.write(home)
            stream.truncate()
    for path, target in DESKTOP_LINKS.items():
        if matches_alias(path, target):
            continue
        if path.is_symlink():
            if path.name in ("GOAL.md", "WINDOWS.md") and os.readlink(path) == relative_target(path, ROOT / path.name):
                path.unlink()
                path.symlink_to(relative_target(path, target))
                continue
            raise ValueError(f"Unexpected shortcut, remove it by hand: {path}")
        if os.name != "nt" and not path.exists():
            path.symlink_to(relative_target(path, target), target_is_directory=target.is_dir())
            continue
        if target.is_dir():
            path.mkdir(exist_ok=True)
        for item, page in [(path / s.name, s) for s in members(target)] if target.is_dir() else [(path, target)]:
            if not matches_alias(item, page):
                item.write_bytes(portable_alias_content(item, page))
                print(f"Refreshed copy: {item}")
    reports = ROOT.parent / "reports"
    extra = [p.name for p in sorted(reports.iterdir()) if not (ROOT / "deliverables" / p.name).is_file()] if reports.is_dir() else []
    if extra:
        print("Not in deliverables any more, left in place:", ", ".join(extra))
    print(f"Navigation copies ready: {len(DESKTOP_LINKS)}")


def pages():
    try:
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.md"], capture_output=True, check=True).stdout
        found = [ROOT / name for name in listed.decode("utf-8").split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        found = [p for p in ROOT.rglob("*.md") if not SKIP & set(p.relative_to(ROOT).parts)]
    return [p for p in found if p.is_file()]


def check(local=False):
    """Every relative link in every tracked page must resolve; with --local the parent copies must be current."""
    checked = [(page, page.parent) for page in pages()]
    if local:
        if not DESKTOP_HOME.is_file() or DESKTOP_HOME.read_bytes() != portable_alias_content(ROOT.parent / "README.md", HOME_TEMPLATE):
            raise ValueError("Stale desktop README. Run: python maintenance/workspace.py links")
        for path, target in DESKTOP_LINKS.items():
            if not matches_alias(path, target):
                raise ValueError(f"Stale copy: {path}. Run: python maintenance/workspace.py links")
        checked.append((DESKTOP_HOME, ROOT.parent))
    count = 0
    for page, base in checked:
        for target in MARKDOWN_LINK.findall(page.read_text(encoding="utf-8")):
            target = unquote(target.strip("<>").split("#", 1)[0])
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            if not (base / target).exists():
                raise ValueError(f"Broken link in {page.relative_to(ROOT.parent)}: {target}")
            count += 1
    print(f"Verified {count} links in {len(checked)} pages.")


if __name__ == "__main__":
    # A redirected Windows console may use a code page that cannot encode report names.
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check_command = commands.add_parser("check", help="Verify every Markdown link")
    check_command.add_argument("--local", action="store_true", help="Also require current copies in the parent folder")
    commands.add_parser("links", help="Write or refresh the copies in the parent folder")
    args = parser.parse_args()
    if args.action == "check":
        check(local=args.local)
    else:
        links()
