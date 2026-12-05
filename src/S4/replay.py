"""Verify the supplement manifest and regenerate the certificate tables without image downloads."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        sumhex, name = line.split("  ", 1)
        if digest(ROOT / name) != sumhex:
            raise ValueError("Digest mismatch: " + name)
    print("All archive members match the manifest.", flush=True)
    scripts = ROOT / "source"
    base = ROOT / "results"
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with tempfile.TemporaryDirectory() as work:
        result = Path(work) / "results"
        shutil.copytree(base, result)
        native = result / "native"
        runs = [
            (
                "audit_norb.py",
                [result],
                [
                    "audit/norb_summary.csv",
                    "audit/norb_locked_stereo.csv",
                    "audit/norb_independent_replay.csv",
                ],
            ),
            ("audit_native.py", [native], ["native/native_independent_replay.csv"]),
            ("audit_sliding.py", [native], ["native/sliding_independent_replay.csv"]),
            (
                "native_transfer.py",
                [native],
                ["native/frozen_transfer_cases.csv", "native/frozen_transfer_summary.csv"],
            ),
            (
                "fixed_bank.py",
                [native],
                ["native/fixed_bank_cases.csv", "native/fixed_bank_summary.csv"],
            ),
        ]
        for script, args, tables in runs:
            for t in tables:
                (result / t).unlink()
            subprocess.run(
                [sys.executable, str(scripts / script), *map(str, args)], env=env, check=True
            )
            for t in tables:
                if digest(result / t) != digest(base / t):
                    raise ValueError("Replayed table differs: " + t)
    print(
        "All nine archived certificate and transfer tables reproduced byte for byte.", flush=True
    )


if __name__ == "__main__":
    main()
