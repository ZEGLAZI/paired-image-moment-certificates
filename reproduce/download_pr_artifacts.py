#!/usr/bin/env python3
"""Obtain and verify the exact archives used by the current PR manuscript.

New archives are stored as immutable byte parts in this repository. Historical
S1--S8 are read from their original public GitHub release. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "ZEGLAZI/paired-image-moment-certificates"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def current_ref() -> str:
    """Use a checkout's commit, or the manifest's branch for a source export."""
    try:
        subprocess.run(["git", "cat-file", "-e", "HEAD:data/pr/manifest.json"],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "main"


def public_download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "PR-moment-certificates-reproduction/1"})
    with urlopen(request, timeout=120) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)


def obtain(entry: dict, output: Path, ref: str) -> None:
    target = output / entry["name"]
    if target.exists():
        if digest(target) != entry["sha256"]:
            raise RuntimeError(f"Existing archive has a different digest: {target}. Preserve or move it before retrying.")
        print(f"Verified existing {target.name}", flush=True)
        return
    fd, temporary_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".partial", dir=output)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        if "parts" in entry:
            with temporary.open("wb") as assembled:
                for part in entry["parts"]:
                    relative = Path(part["path"])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"Invalid manifest path: {relative}")
                    local = ROOT / relative
                    downloaded = None
                    if not local.is_file():
                        fd, name = tempfile.mkstemp(prefix="pr-byte-part-", dir=output)
                        os.close(fd)
                        downloaded = Path(name)
                        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{quote(ref, safe='')}/{quote(relative.as_posix(), safe='/')}"
                        try:
                            public_download(url, downloaded)
                        except BaseException:
                            downloaded.unlink(missing_ok=True)
                            raise
                        local = downloaded
                    try:
                        if local.stat().st_size != part["bytes"] or digest(local) != part["sha256"]:
                            raise RuntimeError(f"Part integrity failure: {relative}")
                        with local.open("rb") as source:
                            shutil.copyfileobj(source, assembled, length=1024 * 1024)
                    finally:
                        if downloaded is not None:
                            downloaded.unlink(missing_ok=True)
        else:
            public_download(entry["url"], temporary)
        if digest(temporary) != entry["sha256"]:
            raise RuntimeError(f"Archive integrity failure: {target.name}")
        if "bytes" in entry and temporary.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"Archive size failure: {target.name}")
        os.replace(temporary, target)
        print(f"Assembled and verified {target.name} ({target.stat().st_size:,} bytes)", flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("archives"))
    parser.add_argument("--only", action="append", default=[], metavar="ID_OR_FILENAME",
                        help="Select one archive; repeat to select several. Default: all PR and historical archives.")
    parser.add_argument("--ref", default=None, help="Git commit or ref for missing repository parts; default: this checkout.")
    parser.add_argument("--list", action="store_true", help="List available IDs without downloading.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/pr/manifest.json").read_text())
    entries = manifest["archives"]
    for line in (ROOT / "reproduce/article_archives.sha256").read_text().splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        entries.append({"id": "legacy_" + name.split("_", 1)[0].lower(), "name": name,
                        "sha256": checksum, "url": f"https://github.com/{REPOSITORY}/releases/download/cviu-v1.19/{quote(name)}"})
    if args.only:
        known = {value for entry in entries for value in (entry["id"], entry["name"])}
        unknown = set(args.only) - known
        if unknown:
            parser.error("Unknown selection: " + ", ".join(sorted(unknown)))
        entries = [e for e in entries if e["id"] in args.only or e["name"] in args.only]
    if args.list:
        for entry in entries:
            print(f"{entry['id']}\t{entry['name']}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    ref = args.ref or current_ref()
    for entry in entries:
        obtain(entry, args.output, ref)
    print(f"Verified {len(entries)} archive(s).", flush=True)


if __name__ == "__main__":
    main()
