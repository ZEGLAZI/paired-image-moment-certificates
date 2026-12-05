# S3 — Fourth-order measurements in photographed correct/error pairs

Version 1.1 uses the photographed-pair data of evidence release v1.5. The burst writer uses LF in its JSON output so the strict byte comparison also works on Windows. The primary numerical replay starts from measured binary features and the saved gallery parameters. It requires Python 3.12, NumPy, pandas and python-flint 0.9.0. Image re-extraction is a separate, optional source-level check. No network access is needed for the numerical checks.

## Reproduce the results

Extract the three manuscript supplements into one directory. From it run

```
python photographs/replay.py --workers 3
```

This recreates the full 63-specimen candidate scan; recomputes 40,554 pair–target–score outcomes with outward-rounded interval arithmetic on the binary inputs of Equation 3; checks the three exact dyadic covers; repeats the burst calculations from measured features; and checks every fixed-pair and constructed prototype-transfer candidate with exact integer arithmetic. It writes results into a temporary directory, compares against the archived rows and reports any difference. With `--skip-transfer` it performs only the photographed-pair and repeated-frame checks. Independently, `python photographs/transfer/check_numbers.py photographs/transfer/results` checks the prototype transfer.

- `study/frames` pairs a CSV source manifest for each specimen with arrays `x`, `h`, `w`. Their zero-based row indices identify the individual photographs. `x` stores 63 standardized dispersion values and nine shapes. The nine target indices correspond in order to the 4×4, 2×2 and whole-image partitions at each of three wavelet scales (finest first). Class labels are gallery indices in the model archive.
- `study/models` supplies the exact inputs of the two frozen scoring rules. `study/audit` stores proposal and panel rows. `study/certified` stores an interval-checked result for every correct/error pair and target. `corner_no` gives an explicit rival at a crossed endpoint (side 0 is the target of A at observation B). `coordinate_box_no` gives a point in the minimal Cartesian product. `midpoint_no` applies to the colour-only score and midpoint-centred balls. For a `tube_counter`, the archive also specifies the branch, position and rival of a feasible perturbation. `enclose.py` reconstructs and encloses each of these witnesses. Margins in a failure row are upper bounds for explicit refutations; positive-direction rows contain conservative lower bounds.
- `study/summary` contains the exact table denominators, the one-target-per-specimen discovery/test results, positive target records, and each accepted dyadic interval for the JWS cotton example. The intervals tile the full closed segment. `margin_a` and `margin_b` are separate all-rival lower bounds, including the observation uncertainty. The labels A/B refer to the order in the source manifest. Results from alternative targets on one physical pair are counted as one pair in the manuscript table.
- `study/burst` preserves the first enrolment including all geometric exclusions. `study/burst_followup` preserves the amended gallery, original per-image and per-crop hashes, homographies and gate outcomes, calibrated binary radii, all eligible decisions and all negative and positive overlap tests. The headers `fixed` and `calibrated` refer to common-reading checks. `corner` and `segment` concern a directional feature-domain check. The count 94/96 concerns joint repeat-frame overlap in the complete observed similarity and colour features. The regions share one camera and scene. The two arms have separate protocol files. Neither arm changes the parameters of the texture galleries.
- `transfer` includes the earlier 16-bit prototype experiment, its separate protocol texts, the complete trial arrays, retained PNGs, per-category summaries and its own verification scripts. Its constructed RGB pairs are separate from the recorded exposures in `study/frames`.

## Replay from images

The source cameras and acquisition manuals are cited in the paper. For Drexel and KTH, obtain the source archives from the providers, following S1/S2. With the full extraction tree, put the Drexel EXRs under `raw/Drexel` at the paths in `photographs/Drexel.csv`; copy that CSV to `raw/Drexel.csv`. Put KTH PNGs in `raw/KTH` with the names used in `study/frames/KTH_*.csv`. The S1 manifest `external/results/sources.csv` maps these names to the original archive paths. `external/kth.py prepare` is also documented in S1. From the directory containing the extracted supplements, run

```
python photographs/extract.py --evidence . --inputs raw --out measured --workers 3
```

Byte hashes for KTH PNGs and Drexel EXRs are checked during extraction. The single-source Drexel rendering uses the original exposure calibration and RGB mapping. The optional KTH image panel can be redrawn using `python photographs/figure.py photographs/study raw/KTH Figure_2.pdf`. Source photographs are fetched from the providers. The numeric replay is portable without a torch build. Source-level reruns should match the software environment and image providers documented in S1 and S2.

The SIDD-CC reprocessing of SIDD is archived on Hugging Face as `MhdMohammadi/SIDD-CC`. Use the source revision named below to retrieve the 14 noisy sRGB PNGs (about 340 MB). Each is checked against its LFS SHA-256. No averaged reference image or denoised target enters the test. The additional image requirements are OpenCV SIFT, Pillow, PyTorch and the wavelet/compiled dependencies in S1/S2.

```
python photographs/get_bursts.py noisy --revision 5eb2ab6375d7f99f36b59bb5aacb46af18409412
python photographs/burst_features.py --evidence . --photos noisy --out burst_primary --enrolment 8
python photographs/burst_audit.py burst_primary --enrolment 8
python photographs/burst_features.py --evidence . --photos noisy --out burst_followup --enrolment 1
python photographs/burst_audit.py burst_followup --enrolment 1
```

`SHA256SUMS.txt` in this archive identifies each payload member except the checksum file itself. The appendix of the manuscript identifies the complete S3 ZIP. All comparisons are conditional on the specified scores and observations. A point between descriptor endpoints need not correspond to a captured or attainable optical image.
