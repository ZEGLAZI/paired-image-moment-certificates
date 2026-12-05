Wavelet re-extraction on Windows CPU, 5 December 2026

Extract S1 and S2 together. Install the environment of interest and run
    python verification/legacy_reextract.py --out reproduced/platform
The two directories contain its complete per-pair files. The archive comparison
uses the original Linux records in verification/results and jws_lumi/results.
The numerical thresholds are identical in all three configurations.

Windows_PyTorch_2_8 uses Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5,
pandas 2.2.3, SciPy 1.17.0, Pillow 13.0.0, PyWavelets 1.8.0, OpenCV 4.13.0,
pytorch-wavelets 1.3.0, python-flint 0.9.0 and OpenEXR 3.5.5.
Windows_PyTorch_2_13 uses Python 3.14.3, PyTorch 2.13.0+cpu, NumPy 2.4.2,
pandas 3.0.0, SciPy 1.17.0, Pillow 12.3.0, PyWavelets 1.8.0, OpenCV 5.0.0,
pytorch-wavelets 1.3.0, python-flint 0.9.0 and OpenEXR 3.5.5.
The reference configuration is specified in jws_lumi/versions.txt.

encoding.csv gives the original RGB grid and four re-encodings for each of the
26 retained continuous pairs. Filenames, targets and encoding recipes are fixed.
native.csv gives each of the 76 retained pairs for the tabulated wavelet estimator.
galleries.csv reports the maximum difference between rebuilt and archived
coefficients for each model. Interval margins always use the supplied frozen
coefficient arrays. For each tested endpoint the ordinary candidate winner is
checked against every rival. A certificate requires different winners and target
values, a common non-target reading, and both observed and bounded margins above
1e-8. Tabulated-estimator pairs must also have equal non-target shape codes.

To count the last row of the manuscript's software comparison table, select
certified == 1, winner_a == archived_winner_a and winner_b == archived_winner_b.
The per-pair comparison reports a nonzero status if certificate decisions, archived positive winners or native exactness differ
from the reference. All files are written before this status is reported.

In the saved diagnostic CSVs above, the historical column exact records raw-feature equality. The current legacy diagnostic distinguishes raw equality (raw_equal) from an exact winning-pair certificate (exact). The reference replay and results are described in ../REFERENCE.md.
