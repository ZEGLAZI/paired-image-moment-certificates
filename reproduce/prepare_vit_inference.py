#!/usr/bin/env python3
"""Restore the public scientific GPU-v2 ViT inputs and 400 source files.

Standard library only. Never imports a neural library or starts inference.
All archive, retained dependency and source-image hashes are checked. Six
administrative files in the original freeze are explicitly omitted from the
public profile; original scientific bytes are unchanged. The destination must
be new. A checkpoint is installed only with an explicit optional flag.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "protocol": "IJCV_400_ImageNetV2_Protocole_Gele_Et_Code_2026_12_08.zip",
    "pixels": "IJCV_400_ImageNetV2_Donnees_Et_Selection_2026_12_08.zip",
    "light": "IJCV_GPU_V2_LIGHT(2).zip",
    "audit": "IJCV_GPU_V2_Audit_Consolide_Preuves_et_Code_2026_12_08.zip",
}
COLLECTOR_MEMBER = (
    "ijcv_reprise/stage8_natural_context_audit/postprocessing/"
    "kaggle_gpu_v2/conformity/collect_stage8_gpu_reconstructed.py"
)
CHECKPOINT_URL = "https://download.pytorch.org/models/vit_b_16-c867db91.pth"
CHECKPOINT_BYTES = 346328529
ORIGINAL_GPU_FREEZE_SHA256 = "b376a7292dd39211487994d401c3b19a92152036c1b1f35c5f9abdf6dcf20a68"
ADMINISTRATIVE_OMISSIONS = {
    "PRE_RESULT_IJCV_REVIEW.md": "bd0d755bda614fbe4f2eb789e5bfd6e2614cf70ba60667ed890b002d321d99f4",
    "PRE_RESULT_IJCV_REVIEW_RECEIPT.json": "d918584d9d9d654ec1813191df2979b51484aa0af93f79900737eca876d7946c",
    "root_prelaunch_review.json": "51fbd7745627b9349ab8afcc6505c35f04361f39e6316a6484bf2f390623af3b",
    "backend_pooling_static_review.json": "e83c640a279ae8ac9e4569184091f9570dd43bd005a5d61c4c016688c554b3e5",
    "deliverables/input_checkpoint_verification.json": "58ee10e947f78795a7a72e1497bb090b274ec5b9a8db0e51fddf5651f9429cb6",
    "deliverables/library_input_checkpoint_save_receipt.json": "dae23d1d1ef3bedbed97df9ec2d24d0b1ce0563866d5a6ccfddb8c869e21f7b7",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_relative(name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Invalid archived relative path: {name}")
    return Path(*relative.parts)


def write_verified(root: Path, name: str, payload: bytes, expected: str) -> None:
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Frozen member hash mismatch: {name}")
    target = root / safe_relative(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(payload)


def install_checkpoint(target: Path, expected: str, local: Path | None, download: bool) -> bool:
    if local is None and not download:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".preparing")
    if local is not None:
        if local.stat().st_size != CHECKPOINT_BYTES or digest(local) != expected:
            raise ValueError("The supplied checkpoint does not match the frozen full digest and size")
        with local.open("rb") as source, temporary.open("xb") as output:
            shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
    else:
        request = Request(CHECKPOINT_URL, headers={"User-Agent": "PR-ViT-replay-preparation/1"})
        count = 0
        with urlopen(request, timeout=120) as source, temporary.open("xb") as output:
            while chunk := source.read(4 * 1024 * 1024):
                count += len(chunk)
                if count > CHECKPOINT_BYTES:
                    raise ValueError("Checkpoint download exceeds the frozen byte count")
                output.write(chunk)
    if temporary.stat().st_size != CHECKPOINT_BYTES or digest(temporary) != expected:
        raise ValueError("The checkpoint transfer failed full SHA-256 or size verification")
    if target.exists():
        raise FileExistsError(target)
    temporary.rename(target)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("archives"))
    parser.add_argument("--output", type=Path, required=True, help="New study directory; existing paths are rejected.")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint", type=Path, help="Copy an existing official checkpoint after full verification.")
    checkpoint.add_argument("--download-checkpoint", action="store_true", help="Download the official 346 MB checkpoint; never execute it.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new study directory: {output}")
    manifest = json.loads((ROOT / "data/pr/manifest.json").read_text())
    entries = {entry["name"]: entry for entry in manifest["archives"]}
    paths, archive_receipts = {}, {}
    for key, name in ARCHIVES.items():
        path = args.archives / name
        expected = entries[name]
        observed = digest(path)
        if path.stat().st_size != expected["bytes"] or observed != expected["sha256"]:
            raise ValueError(f"Archive integrity failure: {name}")
        paths[key] = path
        archive_receipts[name] = {"bytes": path.stat().st_size, "sha256": observed}

    with ExitStack() as stack:
        archives = {key: stack.enter_context(zipfile.ZipFile(path)) for key, path in paths.items()}
        freeze_bytes = archives["light"].read("freeze_gpu.json")
        freeze = json.loads(freeze_bytes)
        if hashlib.sha256(freeze_bytes).hexdigest() != ORIGINAL_GPU_FREEZE_SHA256:
            raise ValueError("The historical GPU freeze bytes changed")
        if freeze["status"] != "FROZEN_BEFORE_SELECTED_SOURCE_INFERENCE":
            raise ValueError("The original GPU freeze is missing")
        if len(freeze["files"]) != 325 or len(freeze["source_images"]) != 400:
            raise ValueError("Unexpected frozen dependency or source count")
        curation = json.loads(archives["protocol"].read("PUBLIC_CURATION.json"))
        omitted = curation["omitted_frozen_members"]
        if {row["path"]: row["sha256"] for row in omitted} != ADMINISTRATIVE_OMISSIONS or len(omitted) != 6:
            raise ValueError("The explicit administrative omission list changed")
        if any(freeze["files"].get(name) != expected for name, expected in ADMINISTRATIVE_OMISSIONS.items()):
            raise ValueError("Administrative omissions disagree with the original GPU freeze")
        if any(name in archives["protocol"].namelist() for name in ADMINISTRATIVE_OMISSIONS):
            raise ValueError("Use the public protocol archive without the administrative members")
        retained = {name: expected for name, expected in freeze["files"].items() if name not in ADMINISTRATIVE_OMISSIONS}
        if len(retained) != 319 or curation["retained_frozen_file_count"] != 319:
            raise ValueError("Unexpected public scientific dependency count")
        public_profile = {
            "status": freeze["status"],
            "status_semantics": "Historical compatibility value required by the unchanged collector; it describes the original freeze, not this profile's creation time.",
            "record_scope": "PUBLIC_SCIENTIFIC_EXECUTION_PROFILE_DERIVED_AFTER_ORIGINAL_COLLECTION",
            "public_profile_created_on": "2026-12-09",
            "original_gpu_freeze_sha256": ORIGINAL_GPU_FREEZE_SHA256,
            "original_gpu_freeze_created_at_utc": freeze["created_at_utc"],
            "original_frozen_file_count": 325,
            "retained_frozen_file_count": len(retained),
            "omitted_administrative_members": omitted,
            "original_full_freeze_closure_claimed": False,
            "scientific_code_and_configuration_modified": False,
            "files": retained,
            "source_images": freeze["source_images"],
            "checkpoint": freeze["checkpoint"],
        }
        public_profile_bytes = (json.dumps(public_profile, indent=2, sort_keys=True) + "\n").encode()
        if args.checkpoint is not None:
            if args.checkpoint.stat().st_size != CHECKPOINT_BYTES or digest(args.checkpoint) != freeze["checkpoint"]["sha256"]:
                raise ValueError("The supplied checkpoint does not match the GPU freeze")
        output.mkdir(parents=True, exist_ok=False)
        restored_overrides = {}
        for name, expected in retained.items():
            if name == "collect_stage8.py":
                source, member = "audit", COLLECTOR_MEMBER
            elif name in ("model_backend.py", "execution_config.json"):
                source, member = "light", name
            else:
                source, member = "protocol", name
            write_verified(output, name, archives[source].read(member), expected)
            if source != "protocol":
                restored_overrides[name] = {"archive": ARCHIVES[source], "member": member, "sha256": expected}
        for name, expected in freeze["source_images"].items():
            write_verified(output, name, archives["pixels"].read(name), expected)
        write_verified(output, "freeze_gpu.json", freeze_bytes, hashlib.sha256(freeze_bytes).hexdigest())
        write_verified(output, "freeze_gpu_public.json", public_profile_bytes, hashlib.sha256(public_profile_bytes).hexdigest())
        checkpoint_path = output / safe_relative(freeze["checkpoint"]["relative_path"])
        installed = install_checkpoint(checkpoint_path, freeze["checkpoint"]["sha256"], args.checkpoint, args.download_checkpoint)

    receipt = {
        "status": "PASS_PUBLIC_SCIENTIFIC_GPU_STUDY_ASSEMBLY",
        "scope": "Public scientific profile verification only; six administrative dependencies are explicitly omitted. No image decoding, model loading or inference.",
        "input_archives": archive_receipts,
        "original_gpu_freeze_sha256": hashlib.sha256(freeze_bytes).hexdigest(),
        "public_profile_sha256": hashlib.sha256(public_profile_bytes).hexdigest(),
        "original_frozen_dependency_count": len(freeze["files"]),
        "retained_scientific_dependencies_checked": len(retained),
        "omitted_administrative_members": omitted,
        "original_full_freeze_closure_claimed": False,
        "source_image_files_checked": len(freeze["source_images"]),
        "restored_gpu_members": restored_overrides,
        "retained_scientific_bytes_unchanged": True,
        "historical_freeze_retained_unchanged_as_provenance": True,
        "checkpoint": {**freeze["checkpoint"], "bytes": CHECKPOINT_BYTES, "installed_and_verified": installed},
        "neural_library_imported": False,
        "new_neural_calls": 0,
        "collection_started": False,
    }
    with (output / "INFERENCE_PREPARATION.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in receipt.items() if key not in ("input_archives", "restored_gpu_members")}, indent=2))
    print(f"Prepared study directory: {output}")


if __name__ == "__main__":
    main()
