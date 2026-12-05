Matched RGB images certify when a classifier needs a fourth-order moment
S1 version 1.5.2 with S2 version 1.1.

Reference wavelet replay, Python 3.12

    python -m pip install -r verification/requirements-reference.txt
    python -m pip install --no-deps pytorch-wavelets==1.3.0
    python verification/reextract_cases.py --out reproduced/reference

This command re-extracts all 206 cases from RGB and checks ordered winners,
decisions and margins against verification/reference_results. The 1,420
fine-grid rival comparisons are available separately in fine_grid_rivals.csv.
See verification/REFERENCE.md for the arithmetic definition and for the
independent reconstruction of all nine KTH pairs from the source photographs.
The historical extractor and its original search records follow below.

Extract both archives into the same empty directory. Each uses relative paths and has its own SHA-256 manifest. The source acquisitions remain available from the providers listed in the article. The archives contain derived query records, example RGB arrays, and the gallery inputs required for the short replays.

S1 contains the JWS verifier and the marginal-cost evidence (jws_measure), stronger affine and linear-programming controls (jws_audit), the shared image construction code (jws_lumi), and the KTH-TIPS2b experiment (external). S2 contains the Drexel constructed image pairs, candidate records, camera comparisons, and per-image timing data in jws_lumi/results and jws_lumi/work. Original protocol logs are retained, including the timing of the retrospective ablation and the unequal-size KTH input handling.

The verification/README.txt maps the full score, observed winner, common midpoints,
reduced matrices and native witness assignments to their exact code entry points.
The cell-allocation tables in verification/results/native_grid_*.csv are readable
without running software. The read and unread coordinates of each counterexample
can be inspected by combining its mask and grid indices with these tables.

The five encodings of the 26 retained pairs are reported in the appendix table
on RGB encoding. Its reference rows are in verification/reference_results/encoding.csv.
The original Linux comparison is in verification/results/precision_by_pair.csv.

Auditing the historical software and the other wavelet experiments

Run from the common extraction directory. Python 3.12 was used. Install the
image dependencies listed below and python-flint==0.9.0 for the interval
verifier. Set OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1
for CPU replays. The supplement bundle includes the SHA-256 of each ZIP in SHA256SUMS.txt.
The two commands below check the contents of the extracted archives.

  sha256sum -c S1_SHA256.txt
  sha256sum -c S2_SHA256.txt
  python verification/sanity.py
  python verification/images.py
  python verification/encoding.py
  python verification/minima.py
  python verification/cameras.py
  python verification/timings.py
  python verification/compare.py reproduced
  python check_tables.py
  python jws_measure/verify.py
  python external/verify_kth.py
  python jws_lumi/replay.py
  python external/sensitivity.py
  python figures.py reproduced_figures

check_tables.py reads the saved per-query records and confirms the numerical entries in the main manuscript. jws_measure/verify.py rechecks sufficient masks and all cheaper-subset counterexamples using the saved feature data, including the multi-reference colour-only SVMs. Its two optional sedimentary galleries are carried over from descriptor development and are excluded from the four-gallery result. external/verify_kth.py re-extracts all nine KTH examples and checks the margin and reduced-score formulas through a second computation. jws_lumi/replay.py checks the retained native and continuous Drexel pairs. external/sensitivity.py replays one retained pair per successful specimen at five observation radii and excludes Bark development. figures.py draws both article figures. Source hashes are checked before running scripts that regenerate CSVs or timings, since CSV serialization can vary by package version.

The short table replay needs Python, NumPy and pandas. The image replays also need SciPy, Pillow, PyTorch CPU, PyWavelets, pytorch-wavelets, OpenEXR, OpenCV, threadpoolctl, a C++17 compiler and LAPACK. Matplotlib is required for the figures. Package versions are listed in jws_lumi/versions.txt. Full SVM refitting uses scikit-learn. The published CPU timing panel used one core and single-threaded BLAS. The verifier in verification/ evaluates rigorous real-ball bounds. Its README gives the input convention, counts, rejection conditions and expected tables. The auxiliary legacy replays also use sampled perturbations as implementation checks.

Rebuilding KTH from the photographs

Download the colour 200-pixel KTH-TIPS2b archive from https://www.csc.kth.se/cvap/databases/kth-tips/download.html . For a gzip distribution, decompress the tar container before invoking prepare. Work in a fresh extracted copy. Preserve the supplied records for comparison, then move external/results to a different directory before constructing fresh results. The preparation uses all 44 references. All three KTH query scales and all source hashes are in external/results/sources.csv in the supplied archive.

  python external/kth.py prepare /path/to/KTH-TIPS2-b.tar
  python external/kth.py 0 1
  python external/verify_kth.py

The second command processes all inputs sequentially. Disjoint process indices can optionally be used for parallel execution. Input photos under external/inputs are not necessary for replaying the supplied numerical summaries or accepted image pairs. The retained RGB arrays contain two branches named a and b.

Rebuilding the Drexel image search

Download the full Drexel Texture Database from https://vision.ist.i.kyoto-u.ac.jp/codeanddata/texture/ . The original EXR source IDs and hashes are in jws_lumi/work/exposures.csv. Use one numerical thread per process. Execute the following commands at the common root.

  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python jws_lumi/prepare.py /path/to/drexel-texture-database.tgz
  python jws_measure/prepare_images.py Drexel /path/to/drexel-texture-database.tgz
  python jws_lumi/natural.py 0 1
  python jws_lumi/validate.py 0 1
  python jws_lumi/continuous.py
  python jws_lumi/continuous.py 0 1
  python jws_lumi/ablate.py 0 1
  python jws_lumi/acquired.py
  python jws_lumi/replay.py
  python jws_lumi/summary.py

For camera timings, see jws_lumi/clock_protocol.md and clock.py. Run timing separately from other experiments. A new measurement on different hardware will not reproduce the archived times. For the other source galleries, jws_measure/prepare_images.py accepts a scene name and the original source archive and can check image hashes. The public data deposit for the Nanjing acquisitions is 10.11922/sciencedb.j00001.00097. The COIL-100 source is https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php . The wavelet features used for the reference calculation are implemented in verification/reference_features.py. See verification/REFERENCE.md for the extraction and verification commands.
