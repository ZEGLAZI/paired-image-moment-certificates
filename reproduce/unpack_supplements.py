"""Verify the experimental archives, then extract them for the replay scripts."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="directory containing the supplementary ZIP files")
    parser.add_argument("destination", type=Path, help="new or empty extraction directory")
    parser.add_argument("--all", action="store_true", help="include S7 and S8 in dedicated directories")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "evidence.sha256"
    if args.all:
        manifest = manifest.parent / "reproduce" / "article_archives.sha256"
    entries = [line.split(maxsplit=1) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    for expected, name in entries:
        with (args.archives / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
    if args.destination.exists() and any(args.destination.iterdir()):
        raise FileExistsError(f"Use an empty directory for extraction: {args.destination}")
    args.destination.mkdir(parents=True, exist_ok=True)
    for _, name in entries:
        supplement = name.split("_")[0]
        folder = args.destination / supplement if supplement in ("S5", "S6", "S7", "S8") else args.destination
        with ZipFile(args.archives / name) as archive:
            archive.extractall(folder)
        print(f"Verified and extracted {name} to {folder}")


if __name__ == "__main__":
    main()
