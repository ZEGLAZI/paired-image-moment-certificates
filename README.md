# Moment-Preserving Image Interventions: Exact Realization and Decision Certificates

**Oussama Zeglazi and Mohammed Rziza**

Research code and experimental records accompanying the manuscript. We construct pairs of native integer images that preserve complete response tensors through degree three, realize a controlled fourth-order contrast, and support different certified class decisions. The construction connects exact statistical constraints to pixel distortion and all-rival class margins.

[Manuscript](paper/PR_Consolidated_Manuscript.pdf) · [Supplement](paper/PR_Consolidated_Supplement.pdf) · [Reproduction guide](docs/REPRODUCING.md) · [Table-to-code map](reproduce/PR_TABLE_MAP.md) · [Citation](CITATION.cff)

![Source image and two native variants with matching protected statistics and different certified decisions.](docs/assets/native_interventions.png)

*Figure 1 of the manuscript. The two variants differ at four pixel positions. Both frozen affine heads certify bird for A and deer for B over their prescribed common input domains.*

## Scientific contributions

- **Exact realization.** Integer constructions preserve the specified lower-order response tensors after image encoding and produce a known fourth-order contrast.
- **Construction and cost guarantees.** Coupled projection and context-preserving placement solve cost subproblems exactly within specified families. Geometric and integer-kernel bounds identify budget or gamut exclusions.
- **Decision consequences.** All-rival margins certify different winners on a common input domain. A sharp, attainable agreement bound characterizes cubic pixel scores on the quartet permutation families.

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
python reproduce/pr_tables.py --archives archives --table S17 --json reproduced_s17.json
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` in place of `source .venv/bin/activate`.

This reconstructs the twelve rows of **Table S17** from the fixed source records and timestamped events, including its paired bootstrap intervals. The comparison archive is about 5 MB. No GPU, checkpoint or new search is needed. A successful run reports one verified table and writes a `PASS` receipt; choose a fresh JSON filename for another run.

The complete checkout also contains archived pixel evidence. The downloader can select individual studies; `python reproduce/download_pr_artifacts.py --list` lists their identifiers.

## Reproduce the article's results

To obtain the required records and reconstruct all **22 tables**—five main tables and S1–S17:

```sh
python reproduce/download_pr_artifacts.py --output archives
python reproduce/pr_tables.py --archives archives --all --json reproduced_tables.json
```

The [table-to-code map](reproduce/PR_TABLE_MAP.md) identifies each calculation, input archive and verification scope. The expected printed values are stored separately from the input records. Each command checks archive integrity and stops on a discrepancy.

| Verification | What is recomputed | Instructions |
| --- | --- | --- |
| Tables | Counts, costs and intervals from deposited source records | [All table inputs and calculations](reproduce/PR_TABLE_MAP.md) |
| Native certificates | Protected moments, deployed coordinates, pixel costs and exact margins from saved images | [Native pixel and arithmetic replay](docs/REPRODUCING.md#3-replay-the-native-pixel-and-exact-arithmetic-certificates) |
| Additional comparison and transfer | Full trajectories, paired costs and 309 saved witness occurrences across the two fixed panels | [Comparison and transfer guide](docs/COMPARISON_AND_TRANSFER.md) |
| ViT interface | Canonical float32 fibre keys and consistency of saved labels and call records | [Saved-interface verification](docs/REPRODUCING.md#4-fixed-interface-vit-evidence-and-execution-scope) |
| New ViT inference | Fresh teacher evaluations with the specified checkpoint and numerical environment | [Inference replay guide](docs/VIT_INFERENCE_REPLAY.md) |

A table reconstruction, a pixel certificate replay and a new neural inference establish different facts. Their commands and recorded outcomes are distinguished in the [verification record](docs/VERIFICATION.md). The historical full ViT score matrices are not distributed; the saved-label checks and requirements for new inference are documented in the [ViT guide](docs/VIT_INFERENCE_REPLAY.md).

## Repository contents

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Manuscript and supplement, with matching cross-document links |
| [`sources/`](sources/) | LaTeX sources, vector figures and build instructions |
| [`reproduce/`](reproduce/) | Archive acquisition, table reconstruction and verification entry points |
| [`data/pr/`](data/pr/) | Current study archives and their integrity manifest |
| [`src/`](src/) and [`data/`](data/) | Historical study implementations and derived records |
| [`docs/`](docs/) | Reproduction guides, verification scope and data provenance |

The main implementation of the native constructor is supplied in the `native` archive. The reproduction guide gives its extracted paths and execution commands. Historical archive identifiers S1–S8 are study labels, independent of the current supplement's section and table numbers. Their original [release](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19) remains available.

## Citation and questions

Use [CITATION.cff](CITATION.cff) and identify the Git revision and experimental packages used. Original datasets, pretrained checkpoints and bundled third-party components retain their provider terms and citations. No project-wide software license is declared in this repository.

For scientific or reproduction questions, [open an issue](https://github.com/ZEGLAZI/paired-image-moment-certificates/issues) with the table or certificate identifier, the command, and the relevant environment details.
