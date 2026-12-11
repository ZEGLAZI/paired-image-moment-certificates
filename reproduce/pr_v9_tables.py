"""Reconstruct all 29 current PR tables (6 main tables and S1--S23).

The legacy pr_tables.py interface and its expected values remain unchanged.
Its calculators are reused, with legacy main Tables 4 and 5 mapped to current
Tables 5 and 6. Table 6 also reconstructs elapsed time with the same archived
bootstrap plan as the query-count row. The three new companions supply main
Table 4 and Tables S18--S23. Their unchanged aggregation/replay scripts run in
temporary directories, after verification of the complete archive checksums.

These are saved-record checks, not new experiments. S22 and S23 re-extract
measurements from saved pixels and rescore frozen heads. No training, image
search, teacher inference, or new experiment timing is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

import pr_tables as legacy


ROOT = Path(__file__).resolve().parents[1]
FOREST = "Forest_certificate_records.zip"
RECENT = "Recent_method_comparisons.zip"
DELETION = "Fixed_feature_deletion.zip"
TABLES = [str(n) for n in range(1, 7)] + [f"S{n}" for n in range(1, 24)]
PANELS = ["CIFAR-10", "CIFAR-10.1", "CIFAR-10.1_remainder"]
require = legacy.require


def materialize(archive, destination, names):
    """Copy only the requested, checksum-pinned members; never edit the ZIP."""
    counts = Counter(archive.namelist())
    for name in sorted(names):
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts,
                f"Unsafe companion member: {name}")
        require(counts[name] == 1, f"Missing or duplicate companion member: {name}")
        target = destination.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))


def run_script(root, script, *arguments):
    """Run the deposited script with assertions, preserving its source bytes."""
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="0")
    command = [sys.executable, "-B", str(root / script), *map(str, arguments)]
    process = subprocess.run(command, cwd=root, env=environment,
                             capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"Archived {script} failed (exit {process.returncode}).\n"
                           + process.stdout + process.stderr)
    return process.stdout


def forest_tables(studies):
    """Count every recorded source, including failures, and the repair pairs."""
    archive = studies[FOREST]
    names = {"forest_tables.py", "results/five_seconds/panel_manifest.json"}
    names.update(name for name in archive.namelist() if name.endswith(".json")
                 and name.startswith(("results/five_seconds/", "results/repaired/")))
    with TemporaryDirectory(prefix="pr-v9-forest-") as temporary:
        root = Path(temporary)
        materialize(archive, root, names)
        output = run_script(root, "forest_tables.py")
    blocks = output.strip().split("\n\n")
    titles = ["Main Table 4 (five CPU seconds)", "Table S18 (65,536 proposals)",
              "Table S19 (repair)"]
    require(len(blocks) == len(titles), "Unexpected forest table output")
    tables = {}
    for table, title, block in zip(("4", "S18", "S19"), titles, blocks, strict=True):
        heading, contents = block.split("\n", 1)
        require(heading == title, f"Unexpected forest table heading: {heading}")
        rows = list(csv.reader(io.StringIO(contents)))[1:]
        labels = PANELS if table != "S19" else PANELS[:2] + ["Total"]
        require([row[0] for row in rows] == labels, f"Incomplete forest panels: {table}")
        tables[table] = [[int(value) for value in row[1:]] for row in rows]
    return tables


def recent_tables(studies):
    """Aggregate the visual-editor records and both separate forest runs."""
    archive = studies[RECENT]
    names = {"summarize.py", "panel.npz", "affine_coverage.csv", "forest_cpu/coverage.csv"}
    names.update(name for name in archive.namelist() if name.endswith(".json")
                 and name.startswith(("forest_results/source_", "forest_cpu/source_")))
    with TemporaryDirectory(prefix="pr-v9-comparisons-") as temporary:
        root = Path(temporary)
        materialize(archive, root, names)
        run_script(root, "summarize.py")
        result = json.loads((root / "comparison.json").read_text())
        with np.load(root / "panel.npz", allow_pickle=False) as panel:
            require(len(panel["ids"]) == len(set(panel["ids"])) == 200,
                    "Incomplete visual-editor source panel")
            require(np.all(panel["quartet_cert"] <= panel["quartet_switch"]),
                    "Quartet certificate without a switch")
            switches, certified = (int(panel[key].sum())
                                   for key in ("quartet_switch", "quartet_cert"))
    require(result["n_affine"] == 200 and result["n_forest"] == 80,
            "Recent comparison denominators differ")
    visual = [[None, switches, switches, certified]]
    for method in ("eced", "sce"):
        row = result["affine"][method]
        visual.append([int(row[key]) for key in
                       ("terminal_annotated", "pair_budgeted", "exact_switch", "certificate")])
    optimizer = [[int(result["forest"][budget]["arms"][arm]["certified"])
                  for budget in ("2048", "8192", "five_seconds")]
                 for arm in ("blind", "catcma", "forest")]
    return {"S20": visual, "S21": optimizer}


def common_domains(studies):
    """Replay archived RGB proposals; no new edits are optimized or sampled."""
    names = {"replay_domains.py", "audit_affine.py", "panel.npz", "eced_outputs.npz",
             "sce_outputs.npz", "domain_coverage.csv", "domain_examples.csv",
             "reviewer_forest/audit_results.py", "reviewer_forest/inputs/S4_foret_disjointe.zip"}
    with TemporaryDirectory(prefix="pr-v9-domains-") as temporary:
        root = Path(temporary)
        materialize(studies[RECENT], root, names)
        # Without --write, the unchanged script compares every regenerated row
        # (including the five exact ECED radii) against the deposited records.
        run_script(root, "replay_domains.py")
        with (root / "domain_coverage.csv").open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
    require(len(records) == 600, "Incomplete common-domain source records")
    groups = {method: [r for r in records if r["method"] == method]
              for method in ("quartet", "eced", "sce")}
    require(all(len(rows) == len({r["source"] for r in rows}) == 200
                for rows in groups.values()), "Incomplete common-domain panel")
    columns = ("budgeted", "same_other_codes", "box", "box_001", "segment", "segment_001")
    values = [[sum(int(r[column]) for r in groups[method]) for method in groups]
              for column in columns]
    return {"S22": values}


def fixed_deletion(studies):
    """Re-extract saved witnesses and check all 64 fixed-subset groupings."""
    names = {"verify_deletion.py", "measurements.py", "inputs.npz", "provenance.json",
             "published_S23.csv"}
    with TemporaryDirectory(prefix="pr-v9-deletion-") as temporary:
        root = Path(temporary)
        materialize(studies[DELETION], root, names)
        output = root / "reconstructed"
        run_script(root, "verify_deletion.py", "--out", output)
        with (output / "table_S23.csv").open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
    require([r["group"] for r in records] == ["quartet", "guided", "cpu", "unguided"],
            "Unexpected fixed-deletion groups")
    columns = [f"omit_{cell}" for cell in ("TL", "TR", "BL", "BR")]
    columns += [f"best_{n}" for n in range(5)]
    return {"S23": [[int(row[column]) for column in columns] for row in records]}


def natural_context_v9(studies):
    """Retain the legacy rows and restore the current elapsed-time row."""
    previous = legacy.natural_context(studies)
    data = legacy.frame(studies[legacy.GPU], legacy.GPU_THEORY + "all_source_oracles.csv")
    data = data[data.run_kind == "main"].sort_values("ordinal")
    require(data.ordinal.tolist() == list(range(400)), "Incomplete natural-context panel")
    fields = ["audit_wall", "exhaustive_wall", "audit_host_cpu", "exhaustive_host_cpu",
              "audit_logical_queries", "exhaustive_logical_queries"]
    x = data[fields].to_numpy(dtype=np.float64)
    # Identical generator, seed, batching, ratio statistic and percentile rule
    # to the legacy query-count calculator; only its selected cost field differs.
    rng = np.random.Generator(np.random.PCG64DXSM(202612081706))
    sampled = []
    for _ in range(100):
        indices = rng.integers(0, 400, size=(100, 400))
        weights = np.stack([np.bincount(index, minlength=400) for index in indices])
        sampled.append(weights @ x / 400)
    sampled = np.concatenate(sampled)
    costs = []
    for col in (4, 0):
        a, b = x[:, col], x[:, col + 1]
        sa, sb = sampled[:, col], sampled[:, col + 1]
        estimate = 100 * np.sum(b - a) / np.sum(b)
        ci = 100 * np.quantile((sb - sa) / sb, [0.025, 0.975], method="linear")
        costs.append([round(float(estimate), 3), *[round(float(v), 3) for v in ci]])
    require(costs[:1] == previous["5b"], "Legacy query-saving row changed")
    return {"6a": previous["5a"], "6b": costs}


# Each entry gives the unchanged calculator, its archive keys, and its own
# output identifier. Only the presentation identifiers of legacy 4/5 move.
ADDITIONAL = {table: (function, keys, table)
              for table, (function, keys) in legacy.ADDITIONAL.items()
              if table not in ("4", "5")}
ADDITIONAL.update({
    "4": (forest_tables, [FOREST], "4"),
    "5": (legacy.witnesses, [legacy.NATIVE], "4"),
    "6": (natural_context_v9, [legacy.GPU], "6"),
    "S18": (forest_tables, [FOREST], "S18"),
    "S19": (forest_tables, [FOREST], "S19"),
    "S20": (recent_tables, [RECENT], "S20"),
    "S21": (recent_tables, [RECENT], "S21"),
    "S22": (common_domains, [RECENT], "S22"),
    "S23": (fixed_deletion, [DELETION], "S23"),
})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", nargs="+", type=Path, default=[ROOT / "archives"],
                        help="Directories containing the pinned input ZIPs; no downloads occur.")
    parser.add_argument("--table", choices=TABLES, action="append",
                        help="Current table identifier; repeatable. Legacy IDs use pr_tables.py.")
    parser.add_argument("--all", action="store_true", help="Check all 29 current tables (the default).")
    parser.add_argument("--json", type=Path, help="Write the measured rows and check scope to a new JSON file.")
    options = parser.parse_args()
    chosen = TABLES if options.all or not options.table else list(dict.fromkeys(options.table))
    expected = json.loads((ROOT / "reproduce/pr_v9_table_values.json").read_text())
    manifest = legacy.archive_manifest()
    needed = set()
    for table in chosen:
        if table in legacy.HISTORICAL:
            needed.update(legacy.historical.TABLES[legacy.HISTORICAL[table][0]][1])
        else:
            needed.update(ADDITIONAL[table][1])
    output = {"status": "PASS", "scope": __doc__.strip(), "tables": {}, "input_sha256": {}}
    with ExitStack() as stack:
        studies, cached = {}, {}
        for key in sorted(needed):
            require(key in manifest, f"Archive not pinned in pr_archive_inputs.json: {key}")
            name, digest = manifest[key]
            path = next((folder / name for folder in options.archives if (folder / name).is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Missing {name}; run python reproduce/download_pr_artifacts.py first.")
            actual = legacy.historical.digest(path)
            require(actual == digest, f"Archive checksum mismatch: {path}")
            output["input_sha256"][name] = actual
            studies[key] = stack.enter_context(ZipFile(path))
        for table in chosen:
            print(f"Checking current Table {table}...", flush=True)
            if table in legacy.HISTORICAL:
                old_table, old_section = legacy.HISTORICAL[table]
                function = legacy.historical.TABLES[old_table][0]
                if function not in cached:
                    cached[function] = function(studies)
                measured = {table: cached[function][old_section]}
            else:
                function, _, source = ADDITIONAL[table]
                if function not in cached:
                    cached[function] = function(studies)
                measured = {table + key[len(source):]: value
                            for key, value in cached[function].items()
                            if key == source or key in (source + "a", source + "b")}
            require(measured, f"Calculator returned no rows for Table {table}")
            for section, values in measured.items():
                spec = expected[section]
                require(np.array_equal(values, spec["values"]),
                        f"Table {section} differs from manuscript: measured {values}")
                output["tables"][section] = dict(spec, values=np.asarray(values).tolist())
                print(f"\nTable {section}: " + " | ".join(spec["columns"]))
                for label, row in zip(spec["labels"], values, strict=True):
                    print(label + ": " + " | ".join("--" if v is None else f"{v:g}" for v in row))
    output["checked_table_count"] = len(chosen)
    if options.json:
        with options.json.open("x", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)
            handle.write("\n")
    print(f"\nVerified {len(chosen)} current PR tables from deposited records. "
          "No training, image search, or new experiment timing was run.")


if __name__ == "__main__":
    main()
