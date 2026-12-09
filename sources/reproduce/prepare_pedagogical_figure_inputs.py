"""Copy only archived presentation evidence for the pedagogical figure pass.

No model, descriptor, search or inference is imported or executed. The native
archive members are checked against the historical figure/audit SHA records.
An existing destination must have identical bytes; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_identical(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Refusing to overwrite different evidence: {path}")
    else:
        path.write_bytes(data)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-zip", type=Path, required=True)
    p.add_argument("--output", type=Path,
                   default=SOURCES / "figures" / "pedagogy_inputs")
    args = p.parse_args()
    output = args.output.resolve()
    original_receipt_path = HERE / "native_figures_original_receipt.json"
    original_receipt = json.loads(original_receipt_path.read_text())
    expected = original_receipt["input_sha256"]
    copied = {}
    with zipfile.ZipFile(args.evidence_zip) as archive:
        for member, digest in expected.items():
            data = archive.read(member)
            assert sha(data) == digest, member
            relative = Path(member).relative_to("research/pr_extension")
            write_identical(output / relative, data)
            copied[str(relative)] = {"archive_member": member,
                                     "sha256": digest, "bytes": len(data)}
        audit = json.loads((output / "phase7/math_real_witness_audit.json").read_text())
        case651 = next(c for c in audit["cases"] if c["source"] == 651)
        lineage = case651["lineage"]
        relative = lineage["parent_archive"]
        member = "research/pr_extension/" + relative
        data = archive.read(member)
        assert sha(data) == lineage["parent_archive_sha256"], member
        write_identical(output / relative, data)
        copied[relative] = {"archive_member": member, "sha256": sha(data),
                            "bytes": len(data), "row": lineage["parent_row"]}
    # Figure 1 is inherited as a PDF. Its raster objects are retained exactly;
    # they are not represented as a fresh decoding of the original RGB array.
    figure1 = SOURCES / "figures/Figure_1.pdf"
    data = figure1.read_bytes()
    write_identical(output / "Figure_1_inherited.pdf", data)
    copied["Figure_1_inherited.pdf"] = {
        "source": "sources/figures/Figure_1.pdf", "sha256": sha(data),
        "bytes": len(data), "scope": "Inherited raster objects, not raw RGB source arrays"}
    data = original_receipt_path.read_bytes()
    write_identical(output / "native_figures_original_receipt.json", data)
    copied["native_figures_original_receipt.json"] = {
        "source": "sources/reproduce/native_figures_original_receipt.json",
        "sha256": sha(data), "bytes": len(data)}
    # These rounded values already occur in the inherited introductory text.
    # They describe only the overlapping-window head and are not new outputs.
    intro = SOURCES / "sections/introduction.tex"
    intro_text = intro.read_text()
    for token in ["8.20", "4.74", "179"]:
        assert token in intro_text, token
    annotations = {
        "source_id": 6109,
        "target_statistic_display": {"A": "8.20", "B": "4.74"},
        "head_scope": "overlapping-window affine head only",
        "equal_other_inputs": 179,
        "source_text_sha256_at_preparation": sha(intro.read_bytes()),
        "source_text": "sources/sections/introduction.tex",
        "status": "Existing rounded display values, no new model evaluation"}
    data = (json.dumps(annotations, indent=2) + "\n").encode()
    write_identical(output / "figure1_annotations.json", data)
    copied["figure1_annotations.json"] = {"sha256": sha(data), "bytes": len(data)}
    receipt = {"status": "PASS_ARCHIVED_PRESENTATION_INPUTS",
               "archive_sha256": sha(args.evidence_zip.read_bytes()),
               "archive_filename": args.evidence_zip.name,
               "files": copied, "no_model_queries_or_search": True,
               "script_sha256": sha(Path(__file__).read_bytes())}
    write_identical(output / "input_manifest.json",
                    (json.dumps(receipt, indent=2) + "\n").encode())
    print(json.dumps({"status": receipt["status"], "input_files": len(copied),
                      "bytes": sum(x["bytes"] for x in copied.values())}))


if __name__ == "__main__":
    main()
