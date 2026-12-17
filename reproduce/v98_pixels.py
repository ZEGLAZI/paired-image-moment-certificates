"""Replay both S8 panels using the current public, curated native archive.

The original inventory includes one prose export utility absent from this release.
Match that one omission against the pinned curation record. Check all remaining
file digests and leave the pixel, model, proof and timing checks unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from prepare_pr_evidence import safe_extract

NATIVE = "PR_Realisation_Native_Code_et_Certificats.zip"
CPU = "PR_Experiences_CPU_2026-12-09.zip"
SHA = {NATIVE: "83dcc9747258ca1a0e2041d7e0c07b2c9e3d195867b54e24d749f6bce0904bef",
       CPU: "460019849e0b046e8fd016fc2fe0033d9e9f155a6d703ff30556674f9a77c985"}
OMISSION = "3d0c8066e047db0dac352c4b05b6967283514562d13096cafefa2c47561a00cc"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(test, label):
    if not test:
        raise ValueError(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    require(__debug__, "Keep Python assertions enabled")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    require(not any(work.iterdir()), "Use a fresh directory")
    for archive in SHA:
        require(digest(args.archives / archive) == SHA[archive], archive)
    native = work / "native"
    safe_extract(args.archives / NATIVE, native)
    safe_extract(args.archives / CPU, work / "comparison")
    base = native / "research/pr_extension"
    study = work / "comparison" / CPU[:-4]
    folder = study / "equal_cpu_work"
    original = folder / "replay_new_witnesses.py"
    curation = json.loads((native / "PUBLIC_CURATION.json").read_text())
    omitted = [r for r in curation["omitted_members"] if r["sha256"] == OMISSION]
    require(len(omitted) == 1 and omitted[0]["reason"].startswith("Prose-only"), "curation record")
    rel = str(Path(omitted[0]["path"]).relative_to("research/pr_extension"))
    require(not (base / rel).exists(), "unexpected export utility")
    # Change one inventory loop only in a local copy. Archive bytes are untouched.
    before = "for relative,digest in protocol['code_sha256'].items():check_hash(base/relative,digest,relative)"
    after = ("for relative,digest in protocol['code_sha256'].items():\n"
             f"        if (relative,digest) == {(rel, OMISSION)!r}:\n"
             "            identities['omitted_prose'] = dict(path=relative, historical_sha256=digest)\n"
             "            continue\n"
             "        check_hash(base/relative,digest,relative)")
    src = original.read_text()
    require(src.count(before) == 1, "unexpected verifier version")
    replay = folder / "replay_curated.py"
    replay.write_text(src.replace(before, after))
    receipt = {"archives": SHA, "historical_omission": omitted[0], "original": digest(original),
               "working_copy": digest(replay), "panels": {}}
    for panel, protocol, name, limit, distinct in [
        ("primary","PRIMARY50","CIFAR-10",218,123),
        ("transfer","CIFAR10_1","CIFAR-10.1",91,54),
    ]:
        frozen = folder / ("FROZEN_" + protocol + ".json")
        files = json.loads(frozen.read_text())["code_sha256"]
        require(len(files) == 115 and files.get(rel) == OMISSION, "frozen inventory")
        for path, sha in files.items():
            if path != rel:
                require(digest(base / path) == sha, path)
        out = folder / ("checked_" + panel)
        if panel == "primary":
            opts = ["--panel","inputs/primary50.npz","--manifest",
                    base / "phase7/fresh_validation/primary50_manifest.json"]
        else:
            opts = ["--panel","scope_validation/cifar10_1/cifar10_1_panel20_unscored.npz",
                    "--manifest","scope_validation/cifar10_1/CIFAR10_1_PANEL20_MANIFEST.json",
                    "--adapter","scope_validation/native_cifar10_1_adapter.py"]
        subprocess.run([sys.executable, "-B", replay, "--dataset", name, "--native-root", native,
                        "--protocol", frozen, "--run-root", folder / ("runs_" + panel),
                        "--out", out, *opts], cwd=study, check=True)
        record = out / "REPLAY_SUMMARY.json"
        r = json.loads(record.read_text())
        require(r["total_pairs_revalidated"] == limit and
                r["distinct_unordered_source_pairs_across_arms"] == distinct and
                r["all_saved_events_numerically_identical"], panel)
        receipt["panels"][panel] = dict(retained_files=114, events=limit, distinct_pairs=distinct,
                                       receipt=str(record.relative_to(work)), sha256=digest(record))
    (work / "pixel_checks.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("PASS: 309 saved events, 177 distinct pairs. No new search or timing run.")


if __name__ == "__main__":
    main()
