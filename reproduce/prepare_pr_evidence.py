#!/usr/bin/env python3
"""Extract verified study archives into separate, non-overwriting work areas."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import zipfile
from download_pr_artifacts import ROOT, digest

STUDIES = {
    "comparison": ["PR_Experiences_CPU_2026-12-09.zip"],
    "native": ["PR_Realisation_Native_Code_et_Certificats.zip"],
    "completion400": ["Prototype_PR_Confirmation_400.zip"],
    "continuation": ["PR_Continuation_Code_and_Results.zip"],
    "imagenet400": ["IJCV_400_ImageNetV2_Donnees_Et_Selection_2026_12_08.zip", "IJCV_400_ImageNetV2_Protocole_Gele_Et_Code_2026_12_08.zip"],
    "vit": ["IJCV_GPU_V2_Audit_Consolide_Preuves_et_Code_2026_12_08.zip"],
}

def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            if member.is_dir():
                continue
            data = source.read(member)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Different existing member: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("archives"))
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    parser.add_argument("--study", choices=list(STUDIES), action="append", required=True)
    args = parser.parse_args()
    known = {e["name"]: e for e in json.loads((ROOT / "data/pr/manifest.json").read_text())["archives"]}
    for study in dict.fromkeys(args.study):
        output = args.output / study
        if output.exists():
            raise FileExistsError(f"Choose a new output directory; {output} already exists.")
        for name in STUDIES[study]:
            path = args.archives / name
            if digest(path) != known[name]["sha256"]:
                raise ValueError(f"Archive integrity failure: {name}")
            safe_extract(path, output)
        print(f"Prepared {study}: {output}")

if __name__ == "__main__":
    main()
