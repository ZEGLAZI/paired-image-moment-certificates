# Historical derived data: cviu-v1.19

Oussama Zeglazi and Mohammed Rziza

This directory contains numerical measurements from the historical `cviu-v1.19` release, originally accompanying *Matched RGB images certify moment dependence and the limits of cubic decision rules*. For the current manuscript, *Moment-Preserving Image Interventions: Exact Realization and Decision Certificates*, see the [reproduction guide](../docs/REPRODUCING.md) and [current experimental packages](pr/README.md).

All nine ZIP files have SHA-256 digests in [manifest.json](manifest.json). Measurements are grouped by study and source panel. The files inside each archive match the corresponding entries in the historical S1–S6 study archives.

| Files | Contents |
| --- | --- |
| S1–S4 derived tables | Historical per-query and per-trial tables, controls and numerical summaries from S1–S4 |
| S5 measurements and three dense-panel archives | Degree proofs on the 36-image families, ResNet grid decisions and strict score witnesses, held-out surrogate predictions and two-coordinate lighting tests |
| S6 summary, confirmation and two external archives | CifarNet grid measurements, eligible-source held-out winners and predictions, source rankings and the compact proofs for all three networks |
| [Compact proofs](compact_proofs.json) | Standalone integer witnesses for 34 model–source cases |
| [Audit summary](audit_summary.json) | Per-rule source selections, counts and paired intervals |

Run the numerical checks from the repository root with Python 3.12 and NumPy.

~~~sh
python reproduce/prepare_evidence.py measured
python src/S5/verify_degree.py measured/S5/results
python src/S6/verify_proofs.py data/compact_proofs.json
python src/S6/verify_audit.py src/S5 measured/S6/results
python reproduce/check_audit_bootstrap.py measured/S6/results
~~~

The unpacker verifies each archive against the published manifest. The two S6 source indexes are under `measured/S6/results/external/summary.csv` and `measured/S6/results/confirmation/summary.csv`. An NPZ per eligible photograph holds its controls, network predictions and cubic predictions. The cohort CSVs include the three external sources that did not admit four edit directions.

The [historical replay instructions](../docs/HISTORICAL_RELEASE_README.md) index all eight original study archives, the image providers and the public network checkpoints. These sources are needed for re-inference from RGB or extraction of the early wavelet features.
