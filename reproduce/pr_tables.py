"""Reconstruct the current PR tables from deposited study records.

This command aggregates saved observations. Table 4 additionally re-extracts
native pixel costs and the frozen affine winners. Table S17 reruns the frozen
analysis from source/arm events, saved pixels and the class-stratified bootstrap
plan in a temporary directory. It does not rerun searches, train models, invoke
the ViT teacher, or measure new experiment timings.
See PR_TABLE_MAP.md for the input and verification level of every table.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import article_tables as historical
from comparison_tables import COMPARISON, comparison

ROOT = Path(__file__).resolve().parents[1]
NATIVE = "PR_Realisation_Native_Code_et_Certificats.zip"
COMPLETION = "Prototype_PR_Confirmation_400.zip"
GPU = "IJCV_GPU_V2_Audit_Consolide_Preuves_et_Code_2026_12_08.zip"
CONTINUATION = "PR_Continuation_Code_and_Results.zip"
BASE = "research/pr_extension/"
FRESH = BASE + "phase7/fresh_validation/"
GPU_THEORY = ("ijcv_reprise/stage8_natural_context_audit/postprocessing/"
              "kaggle_gpu_v2/supplement_audit_v1/theory/results_v1/")
HISTORICAL = {
    "1": ("1", "1a"), "S3": ("1", "1b"), "S5": ("2", "2"),
    "S6": ("3", "3"), "S7": ("4", "4"), "S8": ("5", "5"),
    "S9": ("6", "6"), "S10": ("7", "7"), "S11": ("B.1", "B.1"),
    "S12": ("B.2", "B.2"), "S13": ("B.3", "B.3"), "S14": ("C.1", "C.1"),
}
TABLES = [str(x) for x in range(1, 6)] + [f"S{x}" for x in range(1, 18)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(archive, name):
    return json.loads(archive.read(name))


def arrays(archive, name):
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def frame(archive, name):
    return historical.frame(archive, name)


def completion(studies):
    archive = studies[COMPLETION]
    counts, timings, budgets = [], [], []
    source_sets = []
    for bank in ("original", "analytic"):
        path = BASE + f"phase5/confirmation_{bank}35/"
        data = frame(archive, path + "sources.csv")
        groups = {}
        for key, group in data.groupby(["operator", "policy"]):
            group = group.set_index("source").sort_index()
            require(len(group) == 400 and group.index.is_unique,
                    f"Incomplete completion panel: {bank}/{key}")
            groups[key] = group
        source_sets.append(set(data.source))
        row = []
        for operator in ("initial", "energy", "pgd"):
            plain, bounded = [groups[operator, policy] for policy in ("plain", "bounded")]
            require(plain.index.equals(bounded.index) and plain.success.equals(bounded.success),
                    f"Plain/bounded positive sets differ for {bank}/{operator}")
            require(np.array_equal(plain.best_source_sse.fillna(-1), bounded.best_source_sse.fillna(-1)),
                    f"Plain/bounded selected costs differ for {bank}/{operator}")
            row.append(int(plain.success.sum()))
            timings.append([round(float(plain.cpu_seconds.sum()), 3),
                            round(float(bounded.cpu_seconds.sum()), 3)])
        counts.append(row)
    require(source_sets[0] == source_sets[1], "Completion chains use different source identities")
    for budget in (30, 35, 40):
        data = frame(archive, BASE + f"phase5/confirmation_original{budget}/sources.csv")
        row = []
        for operator in ("initial", "energy", "pgd"):
            subset = data[data.operator == operator]
            plain = subset[subset.policy == "plain"].set_index("source").sort_index()
            bounded = subset[subset.policy == "bounded"].set_index("source").sort_index()
            require(len(plain) == len(bounded) == 400 and set(plain.index) == source_sets[0],
                    f"Incomplete budget sensitivity panel at {budget} dB")
            require(plain.success.equals(bounded.success), "Budget-sensitivity success sets differ")
            row.append(int(plain.success.sum()))
        budgets.append(row)
    return {"2": counts, "S1": timings, "S2": budgets}


def frozen_confirmation(studies):
    archive = studies[NATIVE]
    freeze = read_json(archive, FRESH + "freeze.json")
    results, coverage, support = {}, [], []
    for bank in ("original", "analytic"):
        path = FRESH + f"run_{bank}/"
        summary = read_json(archive, path + "summary.json")
        panel = freeze["banks"][bank]["panel"]
        ids = freeze["panels"][panel]["selected_source_ids"]
        baseline = {r["source"]: r for r in summary["baseline_sources"]}
        extension = {r["source"]: r for r in summary["extension_sources"]}
        require(len(baseline) == len(ids) == summary["denominator_sources"] and set(baseline) == set(ids),
                f"Wrong frozen denominator for {bank}")
        failures = {sid for sid, row in baseline.items() if not row["baseline_union_success"]}
        require(set(extension) == failures, "Extension was not restricted to reference failures")
        small, large, added = set(), set(), set()
        for sid, record in extension.items():
            location = path + f"extension/source_{sid}/"
            require(read_json(archive, location + "done.json") == record,
                    "Aggregate and per-source extension checkpoints disagree")
            data = arrays(archive, location + "all_witnesses.npz")
            pairs = frame(archive, location + "verified/pairs.csv")
            replay = read_json(archive, location + "verified/summary.json")
            require(hashlib.sha256(archive.read(location + "all_witnesses.npz")).hexdigest()
                    == replay["inputs"][0]["sha256"], "Witness/replay hash mismatch")
            require(len(pairs) == len(data["source"]) == record["all_positive_records"],
                    "Incomplete positive witness rows")
            require(replay["heads"]["affine"]["robust_pairs"] == len(pairs),
                    "A stored positive lacks its recorded robust replay")
            for i, row in enumerate(pairs.itertuples()):
                require(int(data["source"][i]) == sid == int(row.source) and int(row.affine_robust) == 1,
                        "Positive witness/source alignment failed")
                active = int((data["a"][i] != data["b"][i]).reshape(16, 2, 16, 2, 3).any(axis=(1, 3, 4)).sum())
                require(active > 0, "Certified contrast has empty support")
                (small if active <= 6 else large).add(sid)
                added.add(sid)
            require(bool(len(pairs)) == record["extension_success"], "Extension success flag differs")
        base_ids = {sid for sid, record in baseline.items() if record["baseline_union_success"]}
        final = frame(archive, path + "verified_union/sources.csv")
        union_data = arrays(archive, path + "combined_witnesses.npz")
        require(set(union_data["source"].astype(int)) == base_ids | added,
                "Final union does not equal reference plus extension")
        require(len(base_ids) == summary["baseline_successes"] and len(added) == summary["extension_added_count"],
                "Frozen aggregate counts disagree")
        coverage.append([len(ids), len(base_ids), len(added), len(base_ids | added)])
        support.append([len(small), len(large - small), len(base_ids | small), len(base_ids | added)])
        results[bank] = (set(ids), base_ids, added)
    ids, _, _ = results["analytic"]
    primary, base_ids, added = results["original"]
    require(ids <= primary and len(ids) == 20, "The secondary panel is not the frozen subset")
    coverage.append([len(ids), len(base_ids & ids), len(added & ids), len((base_ids | added) & ids)])
    # Historical timing records remain in each archived summary. The final
    # manuscript's Table 3 contains only coverage and support ablation.
    return {"3a": coverage, "3b": support}


def native_codes(images, pre):
    """Frozen S4 disjoint extractor, reproduced here without training imports."""
    x = np.ascontiguousarray(images)
    patches = (x.reshape(-1, 2, 4, 2, 2, 2, 4, 2, 2, 3)
               .transpose(0, 1, 5, 2, 6, 3, 7, 4, 8, 9)
               .reshape(len(x), 4, 64, 12).astype("f8"))
    y = patches @ pre["W"].T
    mean = y.mean(axis=-2)
    centred = y - mean[..., None, :]
    cov = centred.swapaxes(-1, -2) @ centred / 64
    energy = (centred * centred).sum(-1)
    e0 = energy.mean(-1)
    ratio = np.ones_like(e0)
    np.divide((energy * energy).mean(-1), e0 ** 2, out=ratio, where=e0 > 0)
    tri = np.triu_indices(8)
    lower = np.concatenate([mean, cov[..., tri[0], tri[1]]], axis=-1).reshape(len(x), 176)
    raw = np.column_stack((lower, ratio))
    scale = np.array([176 ** -0.5] * 176 + [0.5] * 4)
    return np.rint(np.clip((raw - pre["mu"]) / pre["sigma"], -6, 6) * scale * 2 ** 14).astype("i4")


def witnesses(studies):
    archive = studies[NATIVE]
    pre = arrays(archive, BASE + "data/S4/results/native/native_preprocess.npz")
    model = arrays(archive, BASE + "data/S4/results/native/native_affine_fourth.npz")
    panel = arrays(archive, BASE + "data/S7/inputs/panel.npz")
    original = {int(sid): rgb for sid, rgb in zip(panel["source"], panel["rgb"])}
    constructed = arrays(archive, BASE + "phase7/math_real_bank_separation/native_image_pair.npz")
    cases = [(constructed["source"], constructed["a"], constructed["b"])]
    records = read_json(archive, BASE + "phase7/math_real_witness_audit.json")["cases"]
    for record in records:
        path = BASE + record["archive"]
        require(hashlib.sha256(archive.read(path)).hexdigest() == record["archive_sha256"],
                "Photographic witness hash differs")
        data = arrays(archive, path)
        row = int(record["row"])
        require(int(data["source"][row]) == record["source"], "Wrong photographic witness row")
        cases.append((original[record["source"]], data["a"][row], data["b"][row]))
    rows = []
    for source, a, b in cases:
        require(source.dtype == a.dtype == b.dtype == np.uint8, "Pixels are not native uint8")
        active = int((a != b).reshape(16, 2, 16, 2, 3).any(axis=(1, 3, 4)).sum())
        costs = [int(((v.astype(np.int64) - source) ** 2).sum()) for v in (a, b)]
        pair = int(((a.astype(np.int64) - b) ** 2).sum())
        codes = native_codes(np.stack((a, b)), pre)
        scores = codes.astype(object) @ model["l"].astype(object) + 2 ** 14 * model["b"].astype(object)
        labels = [int(np.argmax(row)) for row in scores]
        rows.append([active, *costs, pair, *labels])
    return {"4": rows}


def natural_context(studies):
    data = frame(studies[GPU], GPU_THEORY + "all_source_oracles.csv")
    data = data[data.run_kind == "main"].sort_values("ordinal")
    require(data.ordinal.tolist() == list(range(400)), "Incomplete or duplicated primary ImageNetV2 attempts")
    eligible = data.eligible.astype(bool)
    constant = eligible & data.global_constant.astype(bool)
    impossible = eligible & (data.oracle_errors >= 37)
    capable_nonconstant = eligible & ~constant & ~impossible
    rows = [[int(mask.sum()), round(100 * int(mask.sum()) / 400, 2)]
            for mask in (constant, capable_nonconstant, impossible, ~eligible)]
    require(data.loc[eligible, "exhaustive_logical_queries"].eq(720).all(), "Exhaustive query denominator differs")
    require(data.loc[eligible & ~impossible, "audit_logical_queries"].eq(720).all(),
            "Compatible family did not receive exhaustive continuation")
    require(np.array_equal(data.loc[eligible, "terminal_reject"], impossible[eligible]),
            "Sequential refusal and exact oracle disagree")
    fields = ["audit_wall", "exhaustive_wall", "audit_host_cpu", "exhaustive_host_cpu",
              "audit_logical_queries", "exhaustive_logical_queries"]
    x = data[fields].to_numpy(dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64DXSM(202612081706))
    sampled = []
    for _ in range(100):
        indices = rng.integers(0, 400, size=(100, 400))
        weights = np.stack([np.bincount(index, minlength=400) for index in indices])
        sampled.append(weights @ x / 400)
    sampled = np.concatenate(sampled)
    costs = []
    # Host elapsed phase times remain in the archives and Supplementary
    # Section S11; the final Table 5 reports image evaluations alone.
    for col in (4,):
        a, b = x[:, col], x[:, col + 1]
        sa, sb = sampled[:, col], sampled[:, col + 1]
        estimate = 100 * np.sum(b - a) / np.sum(b)
        ci = 100 * np.quantile((sb - sa) / sb, [0.025, 0.975], method="linear")
        costs.append([round(float(estimate), 3), *[round(float(v), 3) for v in ci]])
    return {"5a": rows, "5b": costs}


def accuracy(studies):
    archive = studies["S4"]
    labels = arrays(archive, "S4/results/native/native_test.npz")["label"]
    rows = []
    for bank in ("native", "sliding"):
        report = frame(archive, f"S4/results/native/{bank}_accuracy.csv")
        for head in ("affine", "forest"):
            row = []
            for family in ("fourth", "lower"):
                selected = report[(report["head"] == head) & (report.family == family)]
                require(len(selected) == 1 and int(selected.iloc[0].n) == 10000,
                        "Native accuracy numerator/denominator missing")
                correct = int(selected.iloc[0].correct)
                if bank == "native":
                    scores = arrays(archive, f"S4/results/native/native_{head}_{family}_test_scores.npz")["scores"]
                    require(scores.shape == (10000, 10) and int((scores.argmax(1) == labels).sum()) == correct,
                            "Disjoint accuracy differs from per-image stored scores")
                row.append(round(100 * correct / 10000, 2))
            rows.append(row)
    return {"S4": rows}


def context_search(studies):
    archive = studies[CONTINUATION]
    base = "research/ijcv_stage2/context_solver/fresh10/"
    records = read_json(archive, base + "results.json")
    summary = read_json(archive, base + "summary.json")
    require(len(records) == 40 and len({r["source"] for r in records}) == 10,
            "Incomplete context-search domains")
    shared = sum(summary[k] for k in ("shared_initial_setup_cpu_seconds",
                                     "shared_problem_setup_cpu_seconds", "shared_generation_cpu_seconds"))
    rows = []
    for method in ("root", "all", "none", "geometry", "exhaustive"):
        outcomes = [record["methods"][method] for record in records]
        positive = sum(row["best"] is not None for row in outcomes)
        resolved = positive if method == "geometry" else sum(row["complete"] for row in outcomes)
        cpu = sum(row["cpu_seconds"] for row in outcomes)
        rows.append([positive, resolved, round(cpu, 3), round(cpu + shared, 3)])
    return {"S15": rows}


def spatial_followup(studies):
    """Rebuild AUC from exact orbit counts and the original stratified ratio CI."""
    from scipy.stats import t

    archive = studies[CONTINUATION]
    base = "spatial_followup/results_frozen/"
    registry = read_json(archive, base + "source_registry.json")
    metrics = read_json(archive, base + "source_metrics.json")
    checkpoints = read_json(archive, base + "checkpoint_metrics.json")
    analysis = read_json(archive, base + "analysis.json")
    require(len(registry) == 480 and len(metrics) == 8100 and len(checkpoints) == 64800,
            "Incomplete spatial follow-up registry or observations")
    qs = [4, 8, 12, 16, 24, 32, 48, 64]
    selected = [r for r in checkpoints if r["dataset"] == "fashion_mnist"
                and r["capacity_budget"] == 60 and r["method"] in ("optimized", "gradient")]
    points = {(r["model_name"], r["source_key"], r["method"], r["q"]): r for r in selected}
    require(len(points) == len(selected) == 2 * 105 * 2 * 8,
            "Incomplete primary spatial checkpoints")

    def exact_count(value):
        count = round(value * 720)
        require(0 <= count <= 720 and abs(value - count / 720) < 2e-14,
                "A fidelity is not a native 720-orbit count")
        return int(count)

    rows = []
    for model in ("dinov3", "resnet18"):
        sources = sorted((r for r in registry if r["dataset"] == "fashion_mnist" and r["model_name"] == model),
                         key=lambda r: (r["source_label"], r["source_id"]))
        require([r["source_label"] for r in sources] == np.repeat(np.arange(10), 12).tolist(),
                "The 12-per-class sampling design differs")
        require(sum(r["has_family"] for r in sources) == 105, "Spatial construction denominator differs")
        differences = {"auc": [], "oracle": []}
        for source in sources:
            key = source["source_key"]
            if not source["has_family"]:
                for values in differences.values():
                    values.append(None)
                continue
            measured = {}
            for method in ("optimized", "gradient"):
                curve = [points[model, key, method, q] for q in qs]
                counts = [exact_count(r["fidelity"]) for r in curve]
                oracle = exact_count(curve[0]["oracle_fidelity"])
                require(all(exact_count(r["oracle_fidelity"]) == oracle for r in curve),
                        "Spatial oracle changed with the query count")
                auc = Fraction(sum((b - a) * (x + y)
                                   for a, b, x, y in zip(qs, qs[1:], counts, counts[1:])), 2 * 720 * 60)
                measured[method] = {"auc": auc, "oracle": Fraction(oracle, 720)}
            for endpoint in differences:
                differences[endpoint].append(measured["optimized"][endpoint] - measured["gradient"][endpoint])
        for endpoint in ("auc", "oracle"):
            saved = next(r["statistics"] for r in analysis[endpoint + "_contrasts"]
                         if r["dataset"] == "fashion_mnist" and r["model_name"] == model
                         and r["capacity_budget"] == 60 and r["control"] == "gradient")
            populations = saved["population_counts"]
            require(populations == [965] * 4 + [966] * 6,
                    "Spatial finite-population sampling frame differs")
            values = differences[endpoint]
            denominator = Fraction(sum(v is not None for v in values), 120)
            estimate = sum((v for v in values if v is not None), Fraction()) / (120 * denominator)
            residuals = [v - estimate if v is not None else Fraction() for v in values]
            components = []
            for label, population in enumerate(populations):
                group = residuals[12 * label:12 * (label + 1)]
                mean = sum(group, Fraction()) / 12
                variance = sum(((v - mean) ** 2 for v in group), Fraction()) / 11
                components.append(Fraction(population - 12, 100 * population * 12) * variance / denominator ** 2)
            variance = sum(components, Fraction())
            degrees = float(variance ** 2 / sum((c ** 2 / 11 for c in components), Fraction()))
            radius = float(t.ppf(0.975, degrees)) * np.sqrt(float(variance))
            low, high = float(estimate) - radius, float(estimate) + radius
            require(abs(float(estimate) - saved["estimate"]) < 1e-12
                    and abs(low - saved["ci_lower"]) < 1e-12 and abs(high - saved["ci_upper"]) < 1e-12,
                    "Recomputed spatial ratio interval differs from the frozen analysis")
            rows.append([round(100 * v, 3) for v in (float(estimate), low, high)])
    return {"S16": rows}


ADDITIONAL = {
    "2": (completion, [COMPLETION]), "3": (frozen_confirmation, [NATIVE]),
    "4": (witnesses, [NATIVE]), "5": (natural_context, [GPU]),
    "S1": (completion, [COMPLETION]), "S2": (completion, [COMPLETION]),
    "S4": (accuracy, ["S4"]), "S15": (context_search, [CONTINUATION]),
    "S16": (spatial_followup, [CONTINUATION]),
    "S17": (comparison, [COMPARISON]),
}


def archive_manifest():
    result = {}
    for line in (ROOT / "reproduce/article_archives.sha256").read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split()
        result[name.split("_")[0]] = (name, digest)
    for row in json.loads((ROOT / "reproduce/pr_archive_inputs.json").read_text()):
        result[row["name"]] = (row["name"], row["sha256"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", nargs="+", type=Path, default=[ROOT / "archives"],
                        help="Directories containing the downloaded input ZIPs; no model downloads occur.")
    parser.add_argument("--table", choices=TABLES, action="append", help="Current table identifier; repeatable.")
    parser.add_argument("--all", action="store_true", help="Check every current table (the default).")
    parser.add_argument("--json", type=Path, help="Write the measured table rows and check scope to a new JSON file.")
    options = parser.parse_args()
    chosen = TABLES if options.all or not options.table else list(dict.fromkeys(options.table))
    require(all(table in HISTORICAL or table in ADDITIONAL for table in chosen),
            "An input or calculator for a selected table is not yet available; consult PR_TABLE_MAP.md")
    expected = json.loads((ROOT / "reproduce/pr_table_values.json").read_text())
    manifest = archive_manifest()
    needed = set()
    for table in chosen:
        if table in HISTORICAL:
            needed.update(historical.TABLES[HISTORICAL[table][0]][1])
        else:
            needed.update(ADDITIONAL[table][1])
    output = {"status": "PASS", "scope": __doc__.strip(), "tables": {}, "input_sha256": {}}
    with ExitStack() as stack:
        studies, cached = {}, {}
        for key in sorted(needed):
            name, digest = manifest[key]
            path = next((folder / name for folder in options.archives if (folder / name).is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Missing {name}; run python reproduce/download_pr_artifacts.py first.")
            actual = historical.digest(path)
            require(actual == digest, f"Archive checksum mismatch: {path}")
            output["input_sha256"][name] = actual
            studies[key] = stack.enter_context(ZipFile(path))
        for table in chosen:
            if table in HISTORICAL:
                old_table, old_section = HISTORICAL[table]
                function = historical.TABLES[old_table][0]
                if function not in cached:
                    cached[function] = function(studies)
                measured = {table: cached[function][old_section]}
            else:
                function = ADDITIONAL[table][0]
                if function not in cached:
                    cached[function] = function(studies)
                measured = {key: value for key, value in cached[function].items()
                            if key == table or (table in ("3", "5") and key.startswith(table))}
            for section, values in measured.items():
                spec = expected[section]
                require(np.array_equal(values, spec["values"]),
                        f"Table {section} differs from manuscript: measured {values}")
                output["tables"][section] = dict(spec, values=np.asarray(values).tolist())
                print(f"\nTable {section}: " + " | ".join(spec["columns"]))
                for label, row in zip(spec["labels"], values, strict=True):
                    print(label + ": " + " | ".join(f"{v:g}" for v in row))
    output["checked_table_count"] = len(chosen)
    if options.json:
        with options.json.open("x", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)
            handle.write("\n")
    print(f"\nVerified {len(chosen)} current PR tables from deposited records. No neural inference or search was run.")


if __name__ == "__main__":
    main()
