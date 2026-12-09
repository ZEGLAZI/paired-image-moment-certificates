# Moment-Preserving Image Interventions: Exact Realization and Decision Certificates

Oussama Zeglazi and Mohammed Rziza

Code, experimental records and reproducibility instructions for the manuscript prepared for **Pattern Recognition**. The work studies native integer image interventions that preserve specified moments, their source distortion, and certified decision consequences under explicitly defined measurement chains and intervention domains.

- [Manuscript PDF](paper/PR_Revised_Manuscript.pdf)
- [Supplementary PDF](paper/PR_Revised_Supplement.pdf)
- [Complete reproduction guide](docs/REPRODUCING.md)
- [Fresh ViT inference: frozen code, inputs and runtime](docs/VIT_INFERENCE_REPLAY.md)
- [Current table and supplementary-section map](reproduce/PR_TABLE_MAP.md)
- [Editable LaTeX sources and figures](sources/)

The manuscript and supplement identify this repository as the deposit for the code and experimental records. The experimental ZIP files are obtained here; they do not have to be duplicated in the PDF reading copy.

## Reconstruct the current 21 tables

Use Python 3.12. Clone the repository, then run the remaining commands from its root:

```sh
git clone https://github.com/ZEGLAZI/paired-image-moment-certificates.git
cd paired-image-moment-certificates
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduce/requirements-pr.txt
python reproduce/download_pr_artifacts.py --output archives
python reproduce/pr_tables.py --archives archives
```

The final command reconstructs the **five main tables and sixteen supplementary tables**, using their current identifiers `1`–`5` and `S1`–`S16`. It compares the calculated entries with the separately recorded [printed values](reproduce/pr_table_values.json) and fails on a disagreement. To select a table or retain a new receipt:

```sh
python reproduce/pr_tables.py --archives archives --table 3
python reproduce/pr_tables.py --archives archives --table S15 --table S16
python reproduce/pr_tables.py --archives archives --all --json reproduced_tables.json
```

The [table map](reproduce/PR_TABLE_MAP.md) identifies every input, calculation and historical table number. In particular, the program reconstructs the frozen source unions, native witness costs, the source-paired ViT bootstrap intervals and the spatial study's stratified ratio intervals. These calculations use the deposited observations; no model is trained and no new candidate search is run.

A complete first download is substantial. Allow space for both the assembled archives and any extracted working copies. For a selected study, inspect the available archive identifiers and download only the required packages:

```sh
python reproduce/download_pr_artifacts.py --list
python reproduce/download_pr_artifacts.py --output archives --only native
```

The downloader accepts repeated `--only` options. Each selected archive must be available before running the corresponding replay; consult the table map for studies using more than one archive.

## Public archives and historical provenance

The [PR artifact manifest](data/pr/manifest.json) records the additional packages, filenames, byte counts and checksums. Large archives are deposited as numbered byte parts. The download helper reads those parts from a checkout or fetches them at the checkout's Git revision, verifies each part, reconstructs the deposited ZIP bytes and verifies the complete archive. No manual concatenation is required. Existing archives are accepted only when their checksums match.

The eight historical archives **S1–S8** remain available under the unchanged public [release `cviu-v1.19`](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19). The same helper downloads and checks them using the [historical checksum list](reproduce/article_archives.sha256). Archive identifiers S1–S8 are provenance labels; they are independent of the current supplement's section and table numbering. Legacy filenames containing another journal abbreviation identify the original research package, not the current manuscript destination.

The [historical source code](src/) and [historical release instructions](docs/HISTORICAL_RELEASE_README.md) are preserved. The current [LaTeX sources](sources/) produce the two linked PDFs and include the vector figures. Document compilation is separate from experimental replay; Times New Roman must be installed locally and its font binaries are not distributed here.

The [continuation data scope](docs/CONTINUATION_DATA_SCOPE.md) maps every retained group to the reported supplementary studies. It documents the public-benchmark provenance and inspected numerical schemas, and identifies the unreported development records excluded from this deposit.

## Verification beyond table reconstruction

The [complete guide](docs/REPRODUCING.md) provides commands for extraction, the full native replay, all saved extension positives, the earlier 400-source completion study, historical checks and ViT trace verification. It distinguishes four operations:

| Operation | What it checks |
| --- | --- |
| Table reconstruction | Counts, costs and intervals derived from deposited outcome records. |
| Native pixel replay | Measurements, protected statistics, source/pair distortion and frozen affine decision margins recomputed from saved images. |
| Exact arithmetic replay | Stated moment identities, geometric exclusions, ranks, integer-kernel properties and finite certificate objects. |
| Fresh neural inference | The pretrained teacher is executed again under the specified checkpoint, preprocessing and numerical environment. The [ViT replay guide](docs/VIT_INFERENCE_REPLAY.md) restores the original GPU collector and gives commands for a new run. |

The [verification receipts](reproduce/verified_runs/2026-12-09/) record checks completed during this repository finalization. Their commands and scope are given in the [reproduction guide](docs/REPRODUCING.md):

- **[Current tables](reproduce/verified_runs/2026-12-09/pr_all_tables_verification.json):** all **21 tables** passed from the final ZIP archives, including 24 numeric blocks and verified input digests. The saved-record checks do not constitute fresh neural inference.
- **[All stored extension positives](reproduce/verified_runs/2026-12-09/extension_positive_replay_original.json):** 192 records (181 distinct pairs) and 35 selected structural certificates passed, with the [analytic-bank receipt](reproduce/verified_runs/2026-12-09/extension_positive_replay_analytic.json) reported separately. Original inputs remained unchanged.
- **[Full native replay](reproduce/verified_runs/2026-12-09/native_full_replay_receipt.json):** passed the saved photographic witness checks for sources 573 and 651, all **635,376 quadruplet exclusions**, the constructed separation and the lattice replay, including the **228-row saturated integer-kernel basis through Smith invariants**. Archived inputs remained unchanged. This replay used the saved images and frozen native parameters; it did not search for new pairs or train a model.
- **[Branch-preserving structural check](reproduce/verified_runs/2026-12-09/branch_scope_check.json):** passed all **seven stored structured certificates** and **106,489 binary masks**. The [clarification and checker](code_clarifications/irreducibility_scope_v1/) preserve each occurrence's original A/B branch. They do not certify transfers across branches. The bounded check makes no classifier calls and does not replace the pixel/margin replay.
- **[Saved ViT interface and label check](reproduce/verified_runs/2026-12-09/vit_saved_trace_recheck.json):** reconstructed the canonical float32 means and found exactly **20 distinct byte keys** in every eligible family. All **271,799 main** and **12,708 replay** queried labels and top-two class indices agreed with the exhaustive journals. These include **226,102 main** and **10,507 replay** batch-one A calls compared with B batches of at most 32. The maximum top-two score difference was approximately **3.291 × 10⁻⁵**. This check made **zero new neural calls**.
- **[ViT inference preparation](reproduce/verified_runs/2026-12-09/vit_inference_preparation.json):** restored **319 scientific dependencies and 400 source files** from the public archives, then passed the unchanged collector's help/import and validation checks. A documented public profile omits six administrative records from the original 325-file freeze. It preserves all scientific code, configuration and source-image hashes. No checkpoint was loaded and no fresh inference was performed; the [replay guide](docs/VIT_INFERENCE_REPLAY.md) provides the separate GPU execution command.

The **414 complete exhaustive ViT score matrices are not included**. Their original digests, compact label evidence and call records are retained. The recorded logit hashes show that the full float32 vectors were generally not bitwise identical across the two execution paths. Checking the deposited labels and certificates therefore does not rehash those absent matrices or constitute a new full-weight neural inference. The manuscript and supplement retain this scope explicitly.

All reported experimental CPU times and host elapsed phase times are the original recorded measurements. A replay's runtime is not substituted into the paper. The ViT study's lower image-evaluation count accompanies higher host elapsed phase time and is not reported as a GPU speedup.

## Data, checkpoints and citation

Original datasets and pretrained checkpoints retain their respective provider terms and citations. The reproduction guide and study-specific archived instructions identify additional provider inputs needed for photographic re-extraction or fresh neural inference. Downloading these inputs is separate from aggregating the saved results.

Use [CITATION.cff](CITATION.cff) when citing the repository, and identify the Git revision and the experimental packages used.
