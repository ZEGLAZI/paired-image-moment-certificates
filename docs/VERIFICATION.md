# Historical verification results — 9 December 2026

This page preserves the checks and document state recorded on 9 December 2026.
Its 22-table numbering and page counts describe that earlier edition. For the
current 29-table interface, use the [V9 version map](PR_CURRENT.md) and
[reproduction guide](REPRODUCING.md). Manuscript files are no longer distributed
in the current repository tree.

These records distinguish reconstruction of deposited measurements, replay from saved pixels, exact arithmetic checks and new neural inference. Each receipt identifies the objects and operations it checked.

## Consolidated manuscript tables

The [historical table receipt](../reproduce/verified_runs/2026-12-09-consolidated/all_tables.json) and [command output](../reproduce/verified_runs/2026-12-09-consolidated/all_tables.log) record a successful reconstruction of **all 22 tables** in that edition, comprising 24 numeric blocks, from 13 checksum-verified archives.

```sh
python reproduce/download_pr_artifacts.py --output archives
python reproduce/pr_tables.py --archives archives --all --json reproduced_tables.json
```

This includes Table S17, reconstructed from the complete source/arm events with the unchanged frozen analysis and bootstrap plan. It also recomputes the native costs and winners in Table 4 and the specified confidence intervals in Tables 5 and S16. It does not run a new search or a neural inference.

At that date, the distributed manuscript and supplement had 35 and 65 pages,
with aligned sources, captions and cross-document links. Those files have since
been removed from the current tree. Historical timing observations remain
available in the archives; the table references on this page retain their
9 December numbering.

## Additional comparison and transfer certificates

The [comparison guide](COMPARISON_AND_TRANSFER.md) provides commands for the separate complete pixel replay. The archived reports cover **218 occurrences (123 distinct pairs)** on CIFAR-10 and **91 occurrences (54 distinct pairs)** on CIFAR-10.1. The source populations remain 50 and 20 images. Repeated occurrences are retained for traceability and do not increase the number of independent sources.

The documented extraction and pixel-replay commands were also executed against the distributed comparison and native archives. The [CIFAR-10 receipt](../reproduce/verified_runs/2026-12-09-consolidated/comparison_primary_pixels.json) and [CIFAR-10.1 receipt](../reproduce/verified_runs/2026-12-09-consolidated/comparison_transfer_pixels.json) both report `PASS`, with every saved event numerically reproduced. These runs verified existing witnesses; they did not search for additional pairs.

## Earlier native and interface checks

The following receipts document the native and interface packages on which the consolidated study builds. Their original dates, input identities and operation counts are retained. The earlier 21-table receipt in the same historical directory describes the preceding manuscript snapshot; the 22-table receipt above superseded its table numbering and row selection before V9 introduced the current 29-table interface.

- **[All stored extension positives](../reproduce/verified_runs/2026-12-09/extension_positive_replay_original.json):** 192 records (181 distinct pairs) and 35 selected structural certificates passed, with the [analytic-bank receipt](../reproduce/verified_runs/2026-12-09/extension_positive_replay_analytic.json) reported separately. Original inputs remained unchanged.
- **[Full native replay](../reproduce/verified_runs/2026-12-09/native_full_replay_receipt.json):** passed the saved photographic witness checks for sources 573 and 651, all **635,376 quadruplet exclusions**, the constructed separation and the lattice replay, including the **228-row saturated integer-kernel basis through Smith invariants**. Archived inputs remained unchanged. This replay used the saved images and frozen native parameters; it did not search for new pairs or train a model.
- **[Branch-preserving structural check](../reproduce/verified_runs/2026-12-09/branch_scope_check.json):** passed all **seven stored structured certificates** and **106,489 binary masks**. The [clarification and checker](../code_clarifications/irreducibility_scope_v1/) preserve each occurrence's original A/B branch. They do not certify transfers across branches. The bounded check makes no classifier calls and does not replace the pixel/margin replay.
- **[Saved ViT interface and label check](../reproduce/verified_runs/2026-12-09/vit_saved_trace_recheck.json):** reconstructed the canonical float32 means and found exactly **20 distinct byte keys** in every eligible family. All **271,799 main** and **12,708 replay** queried labels and top-two class indices agreed with the exhaustive journals. These include **226,102 main** and **10,507 replay** batch-one A calls compared with B batches of at most 32. The maximum top-two score difference was approximately **3.291 × 10⁻⁵**. This check made **zero new neural calls**.
- **[ViT inference preparation](../reproduce/verified_runs/2026-12-09/vit_inference_preparation.json):** restored **319 scientific dependencies and 400 source files** from the public archives, then passed the unchanged collector's help/import and validation checks. A documented public profile omits six administrative records from the original 325-file freeze. It preserves all scientific code, configuration and source-image hashes. No checkpoint was loaded and no fresh inference was performed; the [replay guide](VIT_INFERENCE_REPLAY.md) provides the separate GPU execution command.

The **414 complete exhaustive ViT score matrices are not included**. Their original digests, compact label evidence and call records are retained. The recorded logit hashes show that the full float32 vectors were generally not bitwise identical across the two execution paths. Checking the deposited labels and certificates therefore does not rehash those absent matrices or constitute a new full-weight neural inference. The manuscript and supplement retain this scope explicitly.

All reported experimental CPU times and host elapsed phase times are the original recorded measurements. A replay's runtime is not substituted into the paper. The ViT study's lower image-evaluation count accompanies higher host elapsed phase time and is not reported as a GPU speedup.
