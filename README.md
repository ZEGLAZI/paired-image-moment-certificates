# Moment-Matched Image Pairs: Exact Native Construction and Decision Certificates

**Oussama Zeglazi and Mohammed Rziza**

Research code and experimental records, **V9.8**. We construct pairs of 8-bit RGB images that agree in mixed response moments through order three. The programs check the changes in the pixel values, the protected features and the predicted classes. They also test which subsets of the radial inputs can preserve the decisions of a fixed classifier.

[Reproduction guide and table map](reproduce/V98.md) · [Data manifest](data/pr/v98.json) · [Citation](CITATION.cff)

## Check a feature deletion

From a full checkout with Python 3.12, run

```sh
python reproduce/v98.py --example
```

This example uses only the standard library. The program groups 1,064 observations by the retained integer codes for all 16 choices of the four radial inputs. At 95% required agreement, only one of the 15 proper subsets remains possible. The maximum is a bound on these observations. Retraining a classifier on the original labels is a separate experiment.

## Check the records

```sh
python -m pip install -r reproduce/requirements-v98.txt
python reproduce/v98.py --all --work reproduction
```

Use a new working directory. This checks 6 main and 29 supplementary tables, including the original source counts, the integer decision witnesses, predictions of 30 refitted forests and the records of conditional measurements. The first run may download earlier data archives. Use `--extended` in place of `--all` for the five additional studies without those downloads.

The [guide](reproduce/V98.md) separates table checks, verification from pixels, repeated proposal streams, training and timing. Third-party images and checkpoints are subject to their own terms. To cite a computation, record the Git commit, archive hashes, software versions and command.

## Prior evidence

The earlier commands remain available for reproducing V9, which uses a different numbering scheme. See the [V9 guide](docs/REPRODUCING.md), [V9 table map](reproduce/PR_TABLE_MAP.md) and [V9 archive index](docs/PR_CURRENT.md).

<details>
<summary>V9 implementation and archived workflows</summary>

- **Native construction.** The stored constructors operate on integer images with explicit source and inter-image budgets. Common lower-order measurements match between the two variants and may differ from those of their source.
- **Conditional cost and proof checks.** Coupled projection and context-preserving placement have fixed-family scopes. Geometric and integer-kernel verification programs replay the archived proof objects for their stated domains.
- **Decision and fidelity checks.** Pixel replays re-extract measurements and class margins. Fixed-subset enumeration computes the best deterministic decision agreement from the retained observations on each archived image set.

The native experiments test realization, certified coverage and pixel cost. An expanded-reference comparison and a fixed CIFAR-10.1 panel examine additional realizations under the same native model. CNN grids examine score capacity. The complementary ViT study uses classical finite-fibre optimality to examine the information retained by a fixed interface.

## Start with a compact verification

Use **Python 3.12**. From a terminal:

```sh
git clone --depth 1 https://github.com/ZEGLAZI/paired-image-moment-certificates.git
cd paired-image-moment-certificates
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduce/requirements-pr.txt
python reproduce/download_pr_artifacts.py --output archives --only comparison
python reproduce/pr_v9_tables.py --archives archives --table S17 --json reproduced_s17.json
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` in place of `source .venv/bin/activate`.

This reconstructs the twelve rows of **Table S17** from the fixed source records and timestamped events, including its paired bootstrap intervals. The comparison archive is about 5 MB. No GPU, checkpoint or new search is needed. A successful run reports one verified table and writes a `PASS` receipt; choose a fresh JSON filename for another run.

The complete checkout also contains archived pixel evidence. The downloader can select individual studies; `python reproduce/download_pr_artifacts.py --list` lists their identifiers.

The full clone includes about 0.63 GB of current evidence packages. Assembling
all 22 current and historical ZIPs requires about 1.04 GB before extraction,
in addition to the checkout. The 5 MB figure above describes only the S17 ZIP.

## Reconstruct the V9 result tables

To obtain the required records and reconstruct all **29 V9 tables**, numbered 1–6 and S1–S23:

```sh
python reproduce/download_pr_artifacts.py --output archives
python reproduce/pr_v9_tables.py --archives archives --all --json reproduced_v9_tables.json
```

For an existing checkout, preserve the old archive cache and use a new directory, such as `archives_v9`. Curated public packages have new hashes, and the downloader deliberately refuses to overwrite a different archive:

```sh
python reproduce/download_pr_artifacts.py --output archives_v9
python reproduce/pr_v9_tables.py --archives archives_v9 --all --json reproduced_v9_fresh.json
```

The [table-to-code map](reproduce/PR_TABLE_MAP.md) identifies each calculation, input archive and verification scope. The expected printed values are stored separately from the input records. Each command checks archive integrity and stops on a discrepancy.

The earlier `reproduce/pr_tables.py` command retains its **22-table numbering**. Use `pr_v9_tables.py` for V9. The [version map](docs/PR_CURRENT.md#table-numbering-and-the-historical-runner) explains the correspondence with historical commands.

## V9 companion archives

| Archive | Tables and evidence |
| --- | --- |
| [Forest_certificate_records.zip](data/pr/artifacts/forest/) | Table 4; S18–S19; original forest searches, repaired contrasts and unchanged-pair replay |
| [Recent_method_comparisons.zip](data/pr/artifacts/recent/) | S20–S22; local ECED/SCE adaptations, CatCMA comparisons and common-domain checks |
| [Fixed_feature_deletion.zip](data/pr/artifacts/deletion/Fixed_feature_deletion.zip) | S23; pixel verification and all fixed radial subsets on the retained certified pairs |
| [PR_Experiences_CPU_2026-12-09.zip](data/pr/artifacts/comparison/PR_Experiences_CPU_2026-12-09.zip) | S17; the previously deposited affine CPU comparison and transfer records |

[Archive identities and verification scope](docs/PR_CURRENT.md#companion-archives) identify the public packages. Their registry IDs are `forest`, `recent`, `deletion` and `comparison`. The public packaging preserves scientific code and numerical data while excluding manuscript excerpts; [curation receipts](data/pr/curation/) identify the changes. The first three packages extend the repository's evidence coverage; they do not represent experiments newly run for V9. The forest and recent-method ZIPs are stored in byte parts. The download command assembles the original ZIP filenames and verifies their full hashes.

Two denominators need particular care. The original guided forest run certifies **60 of 80 sources**; the later CatCMA timing comparison has **61 of 80**. Table S23 uses the original 60 guided and 35 unguided retained pairs. Its fidelity ceilings count **decisions on those images**, not source coverage or accuracy on new data.

For a self-contained fixed-deletion check:

```sh
python reproduce/download_pr_artifacts.py --output archives --only deletion
python reproduce/pr_v9_tables.py --archives archives --table S23 --json reproduced_s23.json
```

Only `Fixed_feature_deletion.zip` is required for this table. The [reproduction guide](docs/REPRODUCING.md#v9-forest-editor-and-fixed-deletion-companions) gives the separate archive-level pixel and domain replay commands.

## Verification scope

| Verification | What is recomputed | Instructions |
| --- | --- | --- |
| Tables | Counts, costs and intervals from deposited source records | [All table inputs and calculations](reproduce/PR_TABLE_MAP.md) |
| Native certificates | Protected moments, deployed coordinates, pixel costs and exact margins from saved images | [Native pixel and arithmetic replay](docs/REPRODUCING.md#3-replay-the-native-pixel-and-exact-arithmetic-certificates) |
| Additional comparison and transfer | Full trajectories, paired costs and 309 saved witness occurrences across the two fixed panels | [Comparison and transfer guide](docs/COMPARISON_AND_TRANSFER.md) |
| Forest, recent comparisons and fixed deletion | Saved source outcomes, native pixels, common domains and deterministic finite-set fidelity | [V9 companion checks](docs/REPRODUCING.md#v9-forest-editor-and-fixed-deletion-companions) |
| ViT interface | Canonical float32 fibre keys and consistency of saved labels and call records | [Saved-interface verification](docs/REPRODUCING.md#4-fixed-interface-vit-evidence-and-execution-scope) |
| New ViT inference | Fresh teacher evaluations with the specified checkpoint and numerical environment | [Inference replay guide](docs/VIT_INFERENCE_REPLAY.md) |

A table reconstruction, a pixel certificate replay and a new neural inference establish different facts. The current [reproduction guide](docs/REPRODUCING.md) states the scope of each command; the [earlier verification record](docs/VERIFICATION.md) documents the historical checks. The historical full ViT score matrices are not distributed; the saved-label checks and requirements for new inference are documented in the [ViT guide](docs/VIT_INFERENCE_REPLAY.md).

## Repository contents

| Path | Contents |
| --- | --- |
| [`reproduce/`](reproduce/) | Archive acquisition, table reconstruction and verification entry points |
| [`data/pr/`](data/pr/) | Current study archives and their integrity manifest |
| [`src/`](src/) and [`data/`](data/) | Historical study implementations and derived records |
| [`docs/`](docs/) | Reproduction guides, verification scope and data provenance |

The main implementation of the native constructor is supplied in the `native` archive. The reproduction guide gives its extracted paths and execution commands. Historical archive identifiers S1–S8 are study labels, independent of the current table numbers. Their original [release](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19) remains available. Historical titles and filenames in scientific records retain their original wording; the current evidence numbering and public packaging are described in the [version map](docs/PR_CURRENT.md).

## Citation and questions

Use [CITATION.cff](CITATION.cff) and identify the Git revision and experimental packages used. Original datasets, pretrained checkpoints and bundled third-party components retain their provider terms and citations. No project-wide software license is declared in this repository.

For scientific or reproduction questions, [open an issue](https://github.com/ZEGLAZI/paired-image-moment-certificates/issues) with the table or certificate identifier, the command, and the relevant environment details.

</details>
