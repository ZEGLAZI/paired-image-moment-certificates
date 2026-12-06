# Matched RGB images certify moment dependence and the limits of cubic decision rules

Oussama Zeglazi and Mohammed Rziza

Matched RGB pairs isolate a regional fourth-moment ratio in a specified classifier. Permutation families and finite grids of RGB edits address a second question. Can polynomial class scores on all the pixels reproduce the observed decisions? The code verifies the sharp cubic agreement bound and the exclusions obtained on two pretrained ResNets and CifarNet.

## Verify the published measurements from GitHub

The [public dataset](data/README.md) contains the derived S1–S4 tables and the complete S5 and S6 decision grids, held-out predictions and integer proofs. From a Git checkout with Python 3.12, the following commands reproduce the sharp bound, the compact exclusions and the two-panel bootstrap directly from the public files.

~~~sh
python -m pip install numpy==2.3.5
python reproduce/prepare_evidence.py measured
python src/S5/verify_degree.py measured/S5/results
python src/S6/verify_proofs.py data/compact_proofs.json
python src/S6/verify_audit.py src/S5 measured/S6/results
python reproduce/check_audit_bootstrap.py measured/S6/results
~~~

The journal supplements also include the original study materials needed for image-level and frozen-model replays. The instructions below give those file names and commands.

## Get the evidence

The six ZIP files are separate supplementary items prepared for review with the manuscript. This repository provides the source code and a [SHA-256 manifest for all six files](evidence.sha256). The manuscript PDF contains the text and figures. The supplementary ZIP files contain the full evidence for the article, including the image-level checks.

| Item | Version | Supplementary filename | Article results |
| --- | --- | --- | --- |
| S1 | 1.5.2 | `S1_verification_and_KTH.zip` | Wavelet verification, gallery parameters, KTH pairs, historical searches and controls |
| S2 | 1.1 | `S2_Drexel_image_evidence.zip` | Drexel pairs, historical search in Table 5, Figure 4 and archived CPU timings in Figure B.1 |
| S3 | 1.1 | `S3_photographed_pairs.zip` | Recorded-exposure pairs and prototype transfer in Table 6, repeated-exposure checks |
| S4 | 1.1.2 | `S4_native_RGB_and_learned_features.zip` | Native RGB pairs in Figure 1 and Table 1, transfer in Table 2 and lighting tests in Table 7 |
| S5 | 1.0 | `S5_decision_degree_and_fidelity.zip` | Theorem 2, dense ResNet grids in Table 3, Figure 2 and held-out cubic/quartic comparison |
| S6 | 1.0 | `S6_independent_audit_and_compact_proofs.zip` | CifarNet audit in Table 4, five-image exclusion in Figure 3 and compact proofs for all three networks |

Save all six files with these names in a directory called `supplements`. Run the following commands from the repository root with Python 3.12. The first command verifies every archive before extracting any files. It places S1–S3 in a common directory and S4, S5 and S6 in separate subdirectories of `evidence`.

~~~sh
python reproduce/unpack_supplements.py supplements evidence
python -m pip install numpy==2.3.5
~~~

## Check the theorem, CNN exclusions and audit offline

The following checks use NumPy and the archived evidence. They can be run without network access after extraction and installation.

~~~sh
python src/S5/verify_degree.py evidence/S5/results
python src/S6/verify_proofs.py evidence/S6/results/compact_proofs.json
python src/S6/verify_audit.py src/S5 evidence/S6/results
python reproduce/check_audit_bootstrap.py evidence/S6/results
python src/S6/analyze_audit.py evidence/S6/results
~~~

* **Theorem 2 and Table 3.** The verifier traverses the supplied 890-node integer proof. Its optima are 7/8 with half the weight on each family and 33/36 with equal image weights. It also checks the archived polynomial scores and integer exclusions on the dense ResNet grids. Both networks use the ResNet-20 screening rule.
* **Compact verification.** The 34 model–source cases use 1,023 support variants drawn from 19,050 full-grid variants. The compact check establishes the cubic lower bounds on the observed labels. Quartic agreement is checked on the complete grids by the S5 and S6 verifiers. Instructions for re-evaluating the networks on the support pixels are in [S6](src/S6/README.md).
* **Table 4.** Each eligible photograph has 128 held-out network decisions, including photographs outside the original top-ranked sets. `results/external/summary.csv` and `results/confirmation/summary.csv` inside S6 index the per-source NPZ files. The audit inspects 40 of 397 eligible external photographs and 20 of 200 eligible confirmation photographs. The bootstrap check independently rebuilds each source's held-out error count and the paired 95% percentile intervals over 5,000 category-stratified draws per panel. The interval for the external gain over cross-validation alone includes zero. The binary change-of-class screen requires fewer upstream network queries.

For the full inference pipeline from native pixels, use the [S5 instructions](src/S5/README.md) and [S6 instructions](src/S6/README.md). These identify the original images, model checkpoints, environments and commands.

## Reproduce the image and gallery results

~~~sh
python -m pip install -r evidence/verification/requirements-reference.txt
python -m pip install --no-deps pytorch-wavelets==1.3.0
python -m pip install -r evidence/S4/requirements-replay.txt
python evidence/check_tables.py
python evidence/photographs/replay.py --workers 2
python evidence/S4/replay.py
python src/verification/reextract_cases.py --evidence evidence --out reproduced/reference
~~~

`check_tables.py` checks the historical records, including the two gradient controls in Table 5. The reference extractor checks the retained pairs, including unsuccessful encodings. It recovers the ordered winners for all 17 Drexel and nine KTH fine-grid pairs. On the symmetric 16-bit encoding, 16 pairs pass with the reference arithmetic and ten with the historical Linux extraction. Table C.1 gives the comparison. The [reference instructions](src/verification/REFERENCE.md) include a self-check and reconstruction of the KTH images from the provider's source photographs. The [S4 instructions](src/S4/README.md) cover CIFAR-10 and small NORB.

## Regenerate the edited-image figures

Install the S5 replay requirements and prepare the original inputs as described in S5. Run the following from the repository root. The filenames below follow the figure numbers in the manuscript.

~~~sh
python -m pip install -r src/S5/requirements.txt
python src/S5/get_inputs.py inputs
python src/S5/plot_case.py inputs evidence/S5/results Figure_2.pdf
python src/S6/plot_five.py src/S5 inputs evidence/S6/results Figure_3.pdf
python reproduce/figure_cloth3.py evidence --output Figure_4.pdf
python reproduce/affine_radius.py evidence/S4
~~~

Figure 2 shows the external ResNet-20 example. Figure 3 shows five CifarNet decisions along a line. Figure 4 uses the archived Cloth3 images and reference margins. Figure 5 shows the measured KTH cotton pair. The affine-radius script keeps the native pairs fixed at each tested radius.
