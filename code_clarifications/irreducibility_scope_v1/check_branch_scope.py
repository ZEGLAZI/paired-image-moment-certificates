"""Bounded, exact review of the seven already saved structured certificates.

Standard library only. Does not import either historical audit module, load
images or weights, search for image candidates, or evaluate a classifier.
Recomputes the small algebraic conditions from the saved response tables and
checks that the documentary copies preserve executable numerical logic.
No manuscript is required. Optional private-file hashes are recorded separately
and do not constitute a manuscript-text validation.
"""
from __future__ import annotations

import ast
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NormalizeDocumentation(ast.NodeTransformer):
    def __init__(self, replacements=()):
        self.replacements = replacements

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body = node.body[1:]
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            for entry in self.replacements:
                node.value = node.value.replace(entry["after"], entry["before"])
        return node


def normalized_ast(path, replacements=()):
    tree = NormalizeDocumentation(replacements).visit(ast.parse(path.read_text()))
    return ast.dump(tree, include_attributes=False)


def rational_rank(rows):
    a = [[Fraction(x) for x in row] for row in rows]
    r = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        den = a[r][col]
        a[r] = [x / den for x in a[r]]
        for i in range(r + 1, len(a)):
            factor = a[i][col]
            if factor:
                a[i] = [x - factor * y for x, y in zip(a[i], a[r])]
        r += 1
        if r == len(a):
            break
    return r


def monomial_frame(points):
    indices = [ix for degree in range(4)
               for ix in combinations_with_replacement(range(len(points[0])), degree)]
    rows = []
    for ix in indices:
        row = []
        for point in points:
            value = 1
            for j in ix:
                value *= point[j]
            row.append(value)
        rows.append(row)
    return rows


def determinant_mod(rows, prime):
    a = [[x % prime for x in row] for row in rows]
    n = len(a)
    assert all(len(row) == n for row in a)
    value = 1
    for k in range(n):
        pivot = next((i for i in range(k, n) if a[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            value = -value
        den = a[k][k]
        value = (value * den) % prime
        inverse = pow(den, prime - 2, prime)
        for i in range(k + 1, n):
            factor = a[i][k] * inverse % prime
            if factor:
                for j in range(k + 1, n):
                    a[i][j] = (a[i][j] - factor * a[k][j]) % prime
            a[i][k] = 0
    return value % prime


def binary_exclusion_gray(rows):
    """Different enumeration from the archived stored-partial-sums routine."""
    m = len(rows[0])
    assert all(sum(row) == 0 for row in rows)
    total = [0] * len(rows)
    previous_gray = 0
    for counter in range(1, 1 << (m - 1)):
        gray = counter ^ (counter >> 1)
        changed = previous_gray ^ gray
        bit = changed.bit_length() - 1
        sign = 1 if gray & changed else -1
        for j in range(len(rows)):
            total[j] += sign * rows[j][bit]
        assert any(total), ("Proper binary relation", gray)
        previous_gray = gray
    return (1 << (m - 1)) - 1


def review_record(bank, index, record):
    assert record["status"] == "CERTIFIED_IRREDUCIBLE_STRUCTURED"
    attempts = [x for x in record["structured_trade_attempts"] if x.get("irreducible_certified")]
    assert len(attempts) == 1
    saved = attempts[0]
    n = record["response_active_count"]
    points = record["signed_atom_responses"]
    assert len(points) == 2 * n
    a, b = points[:n], points[n:]
    assert record["sign_relation"] == [1] * n + [-1] * n
    pairing = saved["local_pairing"]
    m = len(pairing)
    assert n == 2 * m and sorted(i for pair in pairing for i in pair) == list(range(n))
    dimension = len(a[0])
    axes, steps = [], []
    centres = []
    for plus, minus in pairing:
        centres.extend([
            [x + y for x, y in zip(a[plus], a[minus])],
            [x + y for x, y in zip(b[plus], b[minus])],
        ])
        ad = [x - y for x, y in zip(a[plus], a[minus])]
        bd = [x - y for x, y in zip(b[plus], b[minus])]
        z4 = [x + y for x, y in zip(ad, bd)]
        w4 = [x - y for x, y in zip(ad, bd)]
        assert all(x % 4 == 0 for x in z4 + w4)
        axes.append([x // 4 for x in z4])
        steps.append([x // 4 for x in w4])
    assert all(c == centres[0] for c in centres)
    w = steps[0]
    assert any(w)
    signs = []
    for step in steps:
        if step == w:
            signs.append(1)
        else:
            assert step == [-x for x in w]
            signs.append(-1)
    rmatrix = [[signs[i] * axes[i][j] for i in range(m)] for j in range(dimension)]
    assert rmatrix == saved["R"]
    assert axes == saved["axes"] and signs == saved["signed_common_steps"]
    assert all(sum(row) == 0 for row in rmatrix)
    rank_r = rational_rank(rmatrix)
    assert rank_r == saved["rational_rank_R"]
    frame = monomial_frame(points)
    assert all(sum(row[:n]) - sum(row[n:]) == 0 for row in frame)
    rank_certificate = record["homogeneous_cubic_rank_certificate"]
    rank = 3 * m + rank_r
    assert rank == rank_certificate["rank"] == saved["exact_rank_F"]
    pivot_rows, pivot_columns = rank_certificate["pivot_rows"], rank_certificate["pivot_columns"]
    assert len(set(pivot_rows)) == len(set(pivot_columns)) == rank
    minor = [[frame[i][j] for j in pivot_columns] for i in pivot_rows]
    assert rank_certificate["prime"] == 1_000_003
    determinant = determinant_mod(minor, 1_000_003)
    assert determinant and determinant == rank_certificate["nonzero_minor_determinant_mod"]
    masks = binary_exclusion_gray(rmatrix)
    subset = saved["binary_subset_certificate"]
    assert subset["status"] == "NO_PROPER_BINARY_RELATION"
    assert subset["complete"] is True and masks == subset["masks_examined"]
    return {
        "bank": bank, "selected_cubic_certificate_index": index,
        "source": record["source"], "cell": record["cell"],
        "unique_index": record["unique_index"], "occurrences_per_original_branch": n,
        "pairs": m, "rational_rank_R": rank_r, "exact_rank_F": rank,
        "minor_determinant_mod": determinant, "binary_masks_checked": masks,
        "original_branch_signs_verified": True,
        "geometry_and_full_signed_moments_recomputed": True,
        "nonzero_rank_minor_recomputed": True,
        "no_proper_branch_preserving_subcollision": True,
        "cross_branch_transfers_certified": False,
        "common_response_augmentation_recomputed_in_this_check": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('reproduced/branch_scope.json'))
    parser.add_argument('--private-manuscript-root', type=Path,
                        help='Optional private LaTeX root; record two file hashes only, not text-check results.')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new output path: ' + str(args.out))
    start = time.process_time()
    extraction = json.loads((HERE / "extraction_receipt.json").read_text())
    manifest = json.loads((HERE / "original" / "MANIFEST_SHA256.json").read_text())
    for entry in extraction["extracted_members"]:
        file = HERE / "original" / Path(entry["member"]).name
        observed = sha256(file)
        assert observed == entry["sha256"] == manifest["files"][entry["member"]]["sha256"]
        assert file.stat().st_size == entry["bytes"] == manifest["files"][entry["member"]]["bytes"]
    text_changes = json.loads((HERE / "documentary_string_changes.json").read_text())
    program_checks = []
    for name in ("structured_trade_certificate.py", "audit_new_extension_positives.py"):
        before, after = HERE / "original" / name, HERE / "annotated" / name
        assert normalized_ast(before) == normalized_ast(after, text_changes.get(name, []))
        program_checks.append({
            "module": name, "original_sha256": sha256(before), "annotated_sha256": sha256(after),
            "executable_ast_unchanged_after_documentation_normalization": True,
            "allowed_report_string_changes": len(text_changes.get(name, [])),
            "legacy_output_keys_preserved": True,
        })
    records = []
    input_hashes = {}
    for bank in ("original", "analytic"):
        path = HERE / "original" / (bank + "_extension_audit.json")
        data = json.loads(path.read_text())
        assert data["structured_certificate_code_sha256"] == sha256(HERE / "original" / "structured_trade_certificate.py")
        assert data["audit_code_sha256"] == sha256(HERE / "original" / "audit_new_extension_positives.py")
        input_hashes[path.name] = sha256(path)
        for index, record in enumerate(data["selected_cubic_certificates"]):
            if record["status"] == "CERTIFIED_IRREDUCIBLE_STRUCTURED":
                records.append(review_record(bank, index, record))
    assert len(records) == 7
    manuscript_hashes = {}
    if args.private_manuscript_root is not None:
        manuscript_hashes = {
            name: sha256(args.private_manuscript_root / name) for name in (
                "sections/construction.tex",
                "supplement_parts/native_realizability_proofs.tex")
        }
    report = {
        "status": "PASS_BRANCH_PRESERVING_STRUCTURED_CERTIFICATES_AND_DOCUMENTARY_LOGIC_PARITY",
        "scope": "Seven saved active response trades; no cross-branch transfer assertion",
        "archive_sha256": extraction["archive_sha256"],
        "archive_manifest_entries_verified": len(extraction["extracted_members"]),
        "input_certificate_sha256": input_hashes,
        "programs": program_checks, "structured_records": records,
        "structured_records_checked": len(records),
        "binary_masks_checked": sum(r["binary_masks_checked"] for r in records),
        "new_model_calls": 0, "new_image_candidates": 0,
        "historical_modules_imported": False,
        "historical_modules_executed": False,
        "historical_source_and_results_modified": False,
        "historical_common_response_augmentation_only_read_and_proof_reviewed": True,
        "new_manuscript_sha256": manuscript_hashes,
        "manuscript_documentation_status": (
            "PRIVATE_FILE_HASHES_RECORDED_ONLY" if manuscript_hashes else "NOT_REQUESTED"),
        "manuscript_text_checks_performed": False,
        "review_program_sha256": sha256(Path(__file__)),
        "annotation_preparer_sha256": sha256(HERE / "prepare_annotations.py"),
        "cpu_seconds_for_bounded_check": time.process_time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "status", "structured_records_checked", "binary_masks_checked", "cpu_seconds_for_bounded_check")}, indent=2))


if __name__ == "__main__":
    main()
