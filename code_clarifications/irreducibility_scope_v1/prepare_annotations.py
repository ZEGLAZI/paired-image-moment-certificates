"""Prepare documentary copies of two archived modules; execute neither.

Original extracted bytes and historical certificate JSON files are read-only.
Only docstrings, comments, and explicitly listed explanatory strings change.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main():
    module = "structured_trade_certificate.py"
    original = (HERE / "original" / module).read_text()
    annotated = replace_once(
        original,
        'all binary subrelations. A larger rational kernel alone is not reducibility.\n"""',
        'all binary subrelations. A larger rational kernel alone is not reducibility.\n\n'
        'SCOPE CLARIFICATION: a subcollision selects occurrences from the original\n'
        'A and B branches. Their branch membership never changes: its coefficients\n'
        'in the unsigned moment matrix are 0 or +1 on A and 0 or -1 on B. No prior\n'
        'matching of selected occurrences is required. The full-kernel equality\n'
        'forces paired binary selection; it does not certify ternary relations\n'
        'that would allow an occurrence to move to the opposite branch.\n'
        'The historical key arbitrary_occurrence_reassignment_covered is retained\n'
        'for compatibility and denotes only this branch-preserving scope.\n"""',
    )
    annotated = replace_once(
        annotated,
        '    """Exhaustive exact sums, using complementation to halve the domain."""',
        '    """Exhaustive exact binary sums, using complement symmetry.\n\n'
        '    In certify(), the columns are the signed response axes R. A binary\n'
        '    mask selects complete pairs under Phi with their original A/B signs.\n'
        '    This routine does not enumerate ternary coefficients or branch flips.\n'
        '    """',
    )
    annotated = replace_once(
        annotated,
        "    conclusion. R's rank is computed exactly over Q with FLINT.\n    \"\"\"",
        "    conclusion. R's rank is computed exactly over Q with FLINT.\n\n"
        "    The arrays a and b retain their original branch identities. For a\n"
        "    subcollision, A rows can only have coefficients 0 or +1 and B rows\n"
        "    only 0 or -1. The pairing is used to establish the full kernel; it\n"
        "    is not an assumed restriction on subcollisions before that proof.\n"
        "    \"\"\"",
    )
    annotated = replace_once(
        annotated,
        "    F=moment_frame(np.concatenate((a,b)))\n",
        "    # Unsigned columns remain ordered A then B. The next check supplies\n"
        "    # their fixed branch signs; no occurrence is transferred or relabelled.\n"
        "    F=moment_frame(np.concatenate((a,b)))\n",
    )
    annotated = replace_once(
        annotated,
        '    if subsets["status"]=="NO_PROPER_BINARY_RELATION":\n',
        '    # Legacy output-key wording below means arbitrary selection WITHIN\n'
        '    # the original branches, not reassignment from A to B or vice versa.\n'
        '    if subsets["status"]=="NO_PROPER_BINARY_RELATION":\n',
    )
    annotated = replace_once(
        annotated,
        "        require_residual=moment_frame(a[selected_rows]).sum(1)-moment_frame(b[selected_rows]).sum(1)\n",
        "        # Positive contributions come from A and negative ones from B,\n"
        "        # exactly as in the original branch-preserving subcollision.\n"
        "        require_residual=moment_frame(a[selected_rows]).sum(1)-moment_frame(b[selected_rows]).sum(1)\n",
    )
    (HERE / "annotated" / module).write_text(annotated)

    driver = "audit_new_extension_positives.py"
    original_driver = (HERE / "original" / driver).read_text()
    annotated_driver = replace_once(
        original_driver,
        'certificate; failure of this rank test is reported as inconclusive.\n"""',
        'certificate; failure of this rank test is reported as inconclusive.\n\n'
        'SCOPE CLARIFICATION: all unit-weight subcollisions retain occurrence\n'
        'membership in the original A and B branches. The legacy output key\n'
        'irreducible_even_after_reassignment_certified denotes selection without\n'
        'a prior matching, not transfers between branches. The structured binary\n'
        'test makes no assertion excluding all ternary signed relations.\n"""',
    )
    annotated_driver = replace_once(
        annotated_driver,
        "def cubic_certificate(engine, entry, a, b, pairing_candidates=()):\n",
        "def cubic_certificate(engine, entry, a, b, pairing_candidates=()):\n"
        '    """Check a realized trade with fixed original A/B membership.\n\n'
        '    Candidate pairings index rows within each branch. The signed moment\n'
        '    relation always has +1 on A and -1 on B. The legacy reassignment\n'
        '    flags retain this scope and the original output schema.\n'
        '    """\n',
    )
    string_changes = [
        (
            "Every arbitrary unit-weight subcollision must therefore be a binary subset of complete pairs, and the complete exact subset enumeration excludes each proper one.",
            "Every unit-weight subcollision selected within the original A and B branches, without changing branch membership or imposing a prior matching, must therefore be a binary subset of complete pairs, and the complete exact subset enumeration excludes each proper one.",
        ),
        (
            "even with arbitrary reassignment of common occurrences.",
            "with arbitrary selection of common occurrences within their original branches.",
        ),
        (
            "including reassignment between branches.",
            "without requiring a prior matching of occurrences and without changing their original branch membership.",
        ),
        (
            "no arbitrary reassignment of common occurrences can split the active contrast into smaller balanced components.",
            "no branch-preserving selection of common occurrences can split the active contrast into smaller balanced components.",
        ),
    ]
    for old, new in string_changes:
        annotated_driver = replace_once(annotated_driver, old, new)
    annotated_driver = replace_once(
        annotated_driver,
        "    relation = np.asarray([1] * n + [-1] * n, dtype=object)\n",
        "    # Branch signs are fixed in the unsigned moment frame [A, B].\n"
        "    relation = np.asarray([1] * n + [-1] * n, dtype=object)\n",
    )
    (HERE / "annotated" / driver).write_text(annotated_driver)

    changes = {driver: [{"before": a, "after": b} for a, b in string_changes]}
    (HERE / "documentary_string_changes.json").write_text(json.dumps(changes, indent=2) + "\n")
    for name in (module, driver):
        a = (HERE / "original" / name).read_text().splitlines(keepends=True)
        b = (HERE / "annotated" / name).read_text().splitlines(keepends=True)
        diff = difflib.unified_diff(a, b, fromfile="original/" + name, tofile="annotated/" + name)
        (HERE / (name + ".documentation.diff")).write_text("".join(diff))

    root = HERE.parents[1]
    for name, rel in (
        ("construction.tex", "sources/sections/construction.tex"),
        ("native_realizability_proofs.tex", "sources/supplement_parts/native_realizability_proofs.tex"),
    ):
        a = (HERE / "manuscript_before" / name).read_text().splitlines(keepends=True)
        b = (root / rel).read_text().splitlines(keepends=True)
        (HERE / (name + ".scope.diff")).write_text("".join(difflib.unified_diff(
            a, b, fromfile="manuscript_before/" + name, tofile=rel)))
    print(json.dumps({
        "status": "DOCUMENTARY_COPIES_PREPARED_NO_MODULE_EXECUTION",
        "annotated_sha256": {n: sha256(HERE / "annotated" / n) for n in (module, driver)},
        "historical_output_fields_preserved": True,
        "historical_certificate_json_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
