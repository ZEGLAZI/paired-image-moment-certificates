> Historical instructions for `cviu-v1.19`. Relative links have been adapted to this documentation directory; commands still run from the repository root. See [the current PR guide](REPRODUCING.md) for the revised numbering.

# Matched RGB images certify moment dependence and the limits of cubic decision rules

Oussama Zeglazi and Mohammed Rziza

The [CVIU experimental release](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19) contains the eight original study archives (S1–S8). They include the image pairs, fitted galleries, held-out predictions, integer proofs, candidate records and study-specific replay programs. Each ZIP can be downloaded separately under **Assets**. The source corresponding to this release is available under the tag `cviu-v1.19`.

## Reproduce the 11 manuscript tables

Use Python 3.12. Download and unpack the [source at the article tag](https://github.com/ZEGLAZI/paired-image-moment-certificates/archive/refs/tags/cviu-v1.19.zip), or check out that tag with Git. Run these commands from the repository root.

~~~sh
python -m pip install numpy==2.3.5 pandas==2.2.3
python reproduce/article_tables.py
~~~

The second command downloads the necessary archives into `archives/` (about 411 MB in total), verifies [their digests](../reproduce/article_archives.sha256) and reads the records directly from the ZIPs. It prints a labelled row for each result and compares every numeric entry with the [values transcribed from the manuscript](../reproduce/article_values.json). A complete run ends with `Verified 11 manuscript table(s).` A mismatch raises an error.

For one table, append its identifier, for example `python reproduce/article_tables.py --table 5` or `--table C.1`. Only the corresponding files are fetched. If you have already downloaded the ZIPs, use `python reproduce/article_tables.py --archives /path/to/archives` to run offline.

| Table | Study | Inputs and calculation |
| --- | --- | --- |
| 1 | S7 | Pool each candidate's switch, match and robust flags by source. Count candidates before classifier screening. Calculate median CPU times from one recorded generation and scoring pass per source. |
| 2 | S4 | For each destination, count matching measurements, the same ordered winners and jointly robust pairs among the 30 selected source pairs. |
| 3 | S5 | Align the two ResNet records by source ID and count exact degree-four classifications and their intersection under the shared screen. |
| 4 | S6 | Compare the network and cubic predictions on 128 held-out edits per eligible source. Rank and select 40 external or 20 confirmation sources for each rule. |
| 5 | S1, S2, S8 | Match the 5,968 recipes to the reference decisions. Pool by material or specimen. Recalculate the historical column from the original trial logs. |
| 6 | S3 | Count correct-to-error pairs, crossed targets, certified physical pairs and distinct specimens from the specimen records and pair–target decisions. |
| 7 | S4 | Join the small NORB pairs to their tested targets by physical identity, pose and lighting pair. Pool the swap, two-donor and six-donor outcomes. |
| B.1 | S1 | Count switches and certificates on the same 26 retained pairs under five RGB encodings. |
| B.2 | S1, S2 | Sum the recorded endpoint, two-light boundary and gain-sweep outcomes for the five acquisition conditions. |
| B.3 | S1 | Read individual identifications, initial stopping decisions and per-query minimum costs. Form the union of the two control rules. |
| C.1 | S1 | Compare archived historical and reference winners, including the original order of the two labels, for each platform and encoding. |

These commands reproduce the tables from the deposited measurements. A CPU timing in Table 1 is the median of the measured times on the original machine. Re-running generation on another machine produces a new timing measurement.

## Check the proofs, margins and image measurements

After running the table command, extract the eight verified archives once into an empty directory.

~~~sh
python reproduce/unpack_supplements.py archives evidence --all
~~~

S1, S2 and S3 share the root of `evidence/`. The remaining studies are in `evidence/S4/` through `evidence/S8/`. These commands start from the repository root.

~~~sh
python evidence/S5/verify_degree.py evidence/S5/results
python evidence/S6/verify_proofs.py evidence/S6/results/compact_proofs.json
python evidence/S6/verify_audit.py evidence/S5 evidence/S6/results
python reproduce/check_audit_bootstrap.py evidence/S6/results
python evidence/S7/code/verify_tables.py --root evidence/S7
python evidence/S8/verify_revision.py
~~~

The S5 verifier traverses the 890-node proof of the sharp cubic agreement bound and checks the dense ResNet grids. S6 verifies the 34 compact cubic exclusions and the eligible-source held-out predictions. The bootstrap check rebuilds the two paired intervals from the eligible source panels. S7 also checks the alternative candidate budgets and the comparison with the frozen S4 classifiers. The S8 verifier checks the six original-test accuracies against per-image predictions.

For the wavelet scores, the following commands recalculate the all-rival tests for both descriptors of every logged candidate and re-extract the original retained image pairs. The [reference instructions](../src/verification/REFERENCE.md) specify the extraction environment and filter data.

~~~sh
python -m pip install -r evidence/verification/requirements-reference.txt
python -m pip install --no-deps pytorch-wavelets==1.3.0
python evidence/S8/verify_revision.py --margins evidence
python src/verification/reextract_cases.py --evidence evidence --out reproduced/reference
~~~

For a replay from photographs or new network inference, follow the README inside the corresponding archive. S7 includes the 200 source images and fitted classifiers for all three native constructions. S8 stores the dyadic recipes, direction fields, endpoint descriptors and digests. Its README identifies the original Drexel and KTH exposures used for pixel reconstruction. [S5](../src/S5/README.md) and [S6](../src/S6/README.md) specify the pretrained checkpoints, input sources and inference commands.

## Derived data and figure scripts

The smaller [derived dataset](../data/README.md) is available directly in the repository for the degree and audit checks. Its nine compressed files can be expanded with `python reproduce/prepare_evidence.py measured`. The two network examples use the [ResNet figure program](../src/S5/plot_case.py) and the [five-variant CifarNet program](../src/S6/plot_five.py). The [Cloth3 program](../reproduce/figure_cloth3.py) draws the retained wavelet pair and its margins. The [affine-radius calculation](../reproduce/affine_radius.py) keeps the native pairs fixed at each tested radius.
