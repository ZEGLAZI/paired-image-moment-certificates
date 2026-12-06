"""Expand the public data into the directories used by the paper's replay commands."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


def main(output):
    repo=Path(__file__).resolve().parents[1]
    output=output.resolve()
    if output==repo or output in (repo/"src",repo/"data"):
        raise ValueError("Choose a separate extraction directory")
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((repo/"data/manifest.json").read_text())
    for row in manifest:
        archive=repo/"data"/row["file"]
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(f"Archive differs: {row['file']}")
        with zipfile.ZipFile(archive) as source:
            for name in source.namelist():
                target=(output/name).resolve()
                if not target.is_relative_to(output) or target==output:
                    raise ValueError(f"Unexpected member {name}")
            source.extractall(output)
    for supplement in ("S5","S6"):
        shutil.copytree(repo/"src"/supplement,output/supplement,dirs_exist_ok=True)
    print("S1--S4 derived tables and S5--S6 complete experimental evidence ready:",output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
