# Paired-Image Certificates for Moment Attribution

Oussama Zeglazi and Mohammed Rziza

Code for *Matched RGB images certify when a classifier needs a fourth-order moment*.

The method tests whether a fitted classifier needs one fourth-order measurement to give two images their observed labels. In the native RGB construction, the images have identical pooled filter-response tensors through third order and differ in a specified regional fourth-moment ratio. For each value of that ratio, the verifier checks the winning class against every rival over a common range of the remaining inputs.

The [native RGB and learned-feature experiments](src/S4/README.md) use fitted readouts on CIFAR-10 and small NORB. The wavelet experiments below apply the same decision test to texture galleries. The four supplementary archives supplied with the article contain the fitted models, image inputs and reference tables.

## Reproduce the wavelet result

With Python 3.12 active, run these commands from the repository root.

```sh
python -m pip install -r src/verification/requirements-reference.txt
python -m pip install --no-deps pytorch-wavelets==1.3.0
python src/verification/reextract_cases.py --evidence /path/to/extracted/S1-and-S2 --out reproduced/reference
```

Extract the S1 and S2 ZIP files supplied with the manuscript into the same directory and pass that directory as `--evidence`. The program reads the saved RGB inputs, computes the wavelet features, evaluates the frozen score, checks every rival with interval arithmetic, and compares the new rows with the published reference. It checks ordered winners and failed as well as successful certificates.

| Retained panel | Historical Linux extraction | Reference extraction |
| --- | ---: | ---: |
| Drexel fine grid | 17/17 | 17/17 |
| KTH fine grid | 9/9 | 9/9 |
| Drexel symmetric 16-bit | 4/17 | 9/17 |
| KTH symmetric 16-bit | 6/9 | 7/9 |
| Drexel tabulated estimator | 62/76 | 41/76 |

All 26 fine-grid pairs recover both published classes in their original order. Each passes the margin test against every rival at both endpoints, giving 1,420 comparisons. All three reference CSVs matched byte for byte between two Windows CPU software configurations. S1 provides the per-pair tables and rival margins in `verification/reference_results/`. [Extraction definition and verification commands](src/verification/REFERENCE.md)

## Check the extractor from a Git checkout

The first command below tests the extractor immediately on a generated RGB image. For the second, extract S1 v1.5.2 and download the KTH-TIPS2-b colour TAR from the [KTH data page](https://www.csc.kth.se/cvap/databases/kth-tips/download.html). It rebuilds 18 RGB endpoints from the original light photographs and the signed edits supplied in S1, verifies the pixel digests and checks all 45 KTH outcomes.

```sh
python src/verification/selfcheck_reference.py
python src/verification/kth_from_source.py /path/to/kth-tips2-b_col_200x200.tar --evidence /path/to/extracted/S1
```

## Other experiments

The article supplements contain the input arrays, fitted models, search and timing records. Extract the four archives into one directory. The programs in `src/` follow the same directory layout.

| Supplement | Contents | Command from the extraction directory |
| --- | --- | --- |
| S1 v1.5.2, S2 v1.1 | Wavelet verification, KTH and Drexel pairs, historical searches and controls | `python check_tables.py` |
| S3 v1.1 | Photographed pairs, counterexamples and repeated exposures | `python photographs/replay.py --workers 2` |
| S4 v1.1.2 | Integer RGB, CIFAR-10, small NORB and fitted readouts | `python S4/replay.py` |

Install the requirements in `S4/requirements-replay.txt` for the S3 and S4 commands. Archive digests are in [evidence.sha256](evidence.sha256). S1 and S2 also contain the original search records. The [extraction notes](src/verification/REFERENCE.md) explain how to replay the original software and compare it with the reference calculation.

## Reproduce the revised Cloth3 figure and the affine radius check

Table 3 reports all candidate evaluations with the original PyTorch extractor, including the two gradient controls. The reference replay above checks the retained pairs. Figure 2 uses the reference margins for Cloth3. To redraw its RGB crops and four bars, use S1 and S2 extracted into one directory. For the CIFAR-10 check, pass the extracted S4 directory containing `source/` and `results/`.

```sh
python -m pip install reportlab
python reproduce/figure_cloth3.py /path/to/extracted/S1-and-S2 --output Figure_2.pdf
python reproduce/affine_radius.py /path/to/extracted/S4
```

The radius check keeps the selected images and target cell fixed. At radii 0.0005, 0.001 and 0.002 it certifies 28, 25 and 7 of the 48 disjoint affine pairs, and 11, 8 and 1 of the 30 overlapping affine pairs. The S4 replay requirements cover this check.

## Data sources

The article and the supplement READMEs identify the original providers of the photographs and pretrained weights. Their terms apply to those materials.
