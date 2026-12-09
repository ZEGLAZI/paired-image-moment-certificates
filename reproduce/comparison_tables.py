"""Reconstruct Table S17 by running the deposited, unchanged CPU analysis.

Only protocols, source panels, source/arm records and the frozen analysis code
are extracted. Deposited coverage tables and replay reports are not inputs.
The caller verifies the complete companion ZIP against its pinned SHA-256.
All derived files, including the analysis plots, live in a temporary directory.
No constructor, classifier or full moment-tensor verifier is executed here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory


COMPARISON = "PR_Experiences_CPU_2026-12-09.zip"
PACKAGE = "PR_Experiences_CPU_2026-12-09/"
BUDGETS = [1, 5, 15, 30, 60, 180]
PANELS = (
    ("CIFAR-10", 50, "primary", "FROZEN_PRIMARY50.json", "inputs/primary50.npz"),
    ("CIFAR-10.1", 20, "transfer", "FROZEN_CIFAR10_1.json",
     "scope_validation/cifar10_1/cifar10_1_panel20_unscored.npz"),
)
FILES = {
    "equal_cpu_work/analyze_equal_cpu.py",
    "equal_cpu_work/ANALYSIS_PLAN.json",
    *("equal_cpu_work/" + panel[3] for panel in PANELS),
    *(panel[4] for panel in PANELS),
}
RUN_PREFIXES = ("equal_cpu_work/runs_primary/", "equal_cpu_work/runs_transfer/")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract_analysis_inputs(archive, destination):
    """Keep the frozen script's file layout without importing saved analyses."""
    extracted = set()
    for member in archive.infolist():
        if member.is_dir() or not member.filename.startswith(PACKAGE):
            continue
        relative = member.filename[len(PACKAGE):]
        if relative not in FILES and not relative.startswith(RUN_PREFIXES):
            continue
        path = PurePosixPath(relative)
        require(not path.is_absolute() and ".." not in path.parts,
                f"Unsafe companion member: {member.filename}")
        require(relative not in extracted, f"Duplicate companion member: {relative}")
        target = destination.joinpath(*path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(member))
        extracted.add(relative)
    require(FILES <= extracted, f"Missing frozen analysis inputs: {sorted(FILES - extracted)}")


def comparison(studies):
    """Return the twelve printed rows from newly reconstructed event analyses."""
    rows = []
    with TemporaryDirectory(prefix="pr-table-s17-") as temporary:
        root = Path(temporary)
        extract_analysis_inputs(studies[COMPARISON], root)
        work = root / "equal_cpu_work"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                           MPLCONFIGDIR=str(root / "matplotlib-cache"))
        for dataset, denominator, panel, protocol, pixels in PANELS:
            output = root / ("reconstructed_" + panel)
            command = [
                sys.executable, "-B", str(work / "analyze_equal_cpu.py"),
                "--run-root", str(work / ("runs_" + panel)),
                "--protocol", str(work / protocol),
                "--panel", str(root / pixels),
                "--analysis-plan", str(work / "ANALYSIS_PLAN.json"),
                "--out", str(output),
            ]
            process = subprocess.run(command, cwd=root, env=environment,
                                     capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(
                    f"Frozen {dataset} analysis failed (exit {process.returncode}). "
                    "Install reproduce/requirements-pr.txt, including Matplotlib, "
                    "and check the diagnostic below.\n"
                    + process.stdout + process.stderr)
            result = json.loads((output / "coverage.json").read_text())
            require(result["status"] == "PASS" and result["dataset"] == dataset
                    and result["denominator"] == denominator,
                    f"Unexpected frozen analysis population: {dataset}")
            require(result["primary_budget_cpu_seconds"] == 30
                    and result["bootstrap"]["replicates"] == 10000
                    and result["bootstrap"]["seed"] == 20261209
                    and result["bootstrap"]["paired_resampling"] is True,
                    f"Unexpected frozen analysis plan: {dataset}")
            coverage = result["coverage"]
            require([row["budget_cpu_seconds"] for row in coverage] == BUDGETS,
                    f"Incomplete budget trajectory: {dataset}")
            for row in coverage:
                require(row["denominator"] == denominator,
                        f"Coverage denominator changed: {dataset}")
                rows.append([
                    int(row["budget_cpu_seconds"]),
                    int(row["reference_certified"]),
                    int(row["coupled_certified"]),
                    # Remove floating subtraction noise while retaining any
                    # non-integer discrepancy with the printed percentages.
                    *[round(float(row[key]), 6) for key in (
                        "coupled_minus_reference_pp", "difference_ci95_lower_pp",
                        "difference_ci95_upper_pp")],
                ])
    return {"S17": rows}
