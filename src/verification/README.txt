For the reference results in manuscript v1.11, start with REFERENCE.md and run
python verification/reextract_cases.py after extracting S1 and S2 together.
The remaining commands and results below refer to the historical pipeline and
the other numerical panels. Historical PyTorch image re-extraction is sensitive
to the software environment. See platform/README.txt for its diagnostics.

CVIU numerical evidence from release 1.5. Supplied replay scripts S1 v1.5.2 and image evidence S2 v1.1.
Certifying when a texture classifier needs fourth-order colour measurements
Oussama Zeglazi and Mohammed Rziza

Run these commands from the common directory formed by extracting S1 and S2.
The expected tables are in verification/results. By default the commands write
fresh tables to reproduced/, leaving the original records intact.

  python -m pip install python-flint==0.9.0
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python verification/sanity.py
  python verification/images.py
  python verification/encoding.py
  python verification/minima.py
  python verification/cameras.py
  python verification/timings.py
  python verification/compare.py reproduced

See S1_README.txt for the CPU image stack and the original search commands.
The source RGB files and reference evidence for Drexel are divided between the
two archives. No third-party image download is needed for the commands above.

What is checked

Frozen score and image verification

The theorem and verifier interpret Eq. (3) as a real-valued function of the
binary extractor outputs h, f and z and the binary model parameters M, A and
prior. The ordinary floating-point classifier supplies an independently
computed candidate winner. Its agreement with the certified real-score
winner is a recorded implementation check by the authors.

images.py::Frozen reads the reference identities, M=[F,U], A and prior from
verification/inputs/image_galleries.npz. The three stored galleries are Drexel
native, Drexel continuous and KTH continuous. To regenerate this file from the
reference evidence, run "python verification/images.py --export-models
rebuilt_galleries.npz" on one command line. The paper's replay obtained zero
maximum difference between the rebuilt and stored coefficients in all three
galleries. On another machine the coefficient discrepancy, if any, is written
to image_galleries.csv. The certificate always uses the supplied frozen arrays.

images.py::audit_pair re-extracts h, f and z from the retained RGB arrays and
takes the ordinary winner at each endpoint. Arb is used to form the two common
midpoints and the separations from the same binary observations. The target
coordinate on each branch is assigned its own original value. Frozen.branch
rebuilds the normalizer, similarities, full observed margin and perturbation
losses. It requires the observed winner to beat every rival at the guard and
uses the lower endpoint of every ball margin for the tolerance decision.
The rational thresholds are EH=1/100000, EX=1/1000 and guard=1/100000000.
The continuous results cover 17 Drexel materials, nine KTH specimens, 52
branches and 1,420 rival comparisons. All 76 native pairs are also checked
at their recorded exact and tolerance endpoints. The search outcome tables
retain the unsuccessful cases and the matched controls.

Encoding of the retained continuous pairs

encoding.py certifies the original 26 witnesses again and re-encodes each pair at 8 and 16 bits. In rgb8 and rgb16 each image channel is rounded to its nearest integer code (ties to even). In symmetric8 and symmetric16 the RGB midpoint and signed red-channel half-difference are rounded separately. The increment is clipped to the available red and green range and applied with opposite signs in both branches. The integer branches have the same red-plus-green sum and blue channel. All integer arrays pass through a lossless PNG encode/decode step, verified pixel for pixel. The continuous model, original target, radii and guard are fixed. No new search is performed. Each of the 130 cases is evaluated at its common midpoint using the supplied frozen score. The CSV stores the winning labels, separate gates for h and colour, directional bounds on their separations, and the weakest uniform margin. A separation whose interval straddles the gate raises an error. The successful cases are aggregated in the appendix table on integer RGB encoding. Run compare.py after encoding.py and the other main checks to compare all 130 rows with the released records.

Reduced and full scores

minima.py::Gallery.colour_inputs starts with the binary F, U and query f. It
constructs M=[F,U], N^2=f^T f and v=Ff in Arb. Query.__init__ takes the hull
of each contraction with its archived binary counterpart. This enlargement
covers the exact contraction of the specified inputs. For a mask with read
indices S, Query.score_bounds builds the centre, H=sqrt(N^2+sum z_S^2) and
V=[(v+U_S z_S)/H, U_unread] in Arb. Query.quadratic then constructs
Q=V^T diag(d) V, b and a in Arb. No stored approximation of H, V or Q is used
for certification. Double precision may propose a tangent, a shift or a rival.
A positive LDL pivot enclosure or a one-sided Gershgorin bound checks the
spectral shift. The vertex argument is used only when the minimum numerator
is provably nonnegative. The other branch uses a feasible polar vector.

Query.direct_margins implements Eq. (3) through the full M, (f,z) and absolute
class scores. Query.observed_margins compares this computation with the
contracted expression at every recorded query. At each use of a quadratic
bound, the verifier evaluates (a+b^T u+u^T Q u)/39 at the same completed
box midpoint as the direct calculation. The difference must contain zero and
have an absolute upper bound below the decision guard for this diagnostic to
pass. It does not replace the uniform lower bound over the entire box.
The four minimum tables record 3,891 such quadratic comparisons. Their
largest enclosed absolute difference was below 7.5e-17 on the archived run.
full_identity_upper and quadratic_identity_upper are conservative upper
bounds on the absolute differences in score units. The latter is zero when
no quadratic call was needed. CSV bound endpoints are rounded outwards.

Discrete admissibility and minimum cost

minima.py::cell_witness_grid constructs each marginal value from actual cell
assignments. For a group of m cells, m in {16,4,1}, choose adjacent native
binary16 log-shape codes j and j+1 and place t cells at the upper code for
each integer t=0,...,m. The code builds the m entries, pools them, applies the
gallery's frozen standardization and clips to [-12,12] as in the descriptor.
It requires the resulting sorted grid to match the archived grid exactly.
For each grid index, native_grid_<gallery>.csv identifies one generating
lower_code j, cells_at_upper_code t, cell count, pooled value and standardized
value. The hex columns specify exact binary64 values. The codebook indices
are zero-based and refer to jws_measure/results/log_shape_grid.txt read back
at the extractor's binary16 precision.

minima.py::decode_witnesses requires an integer mask in [0,511]. A set bit
means the coordinate has already been measured. Its index must be -1. Every
unread coordinate must carry an integer index in its own reconstructed grid.
The decoder copies the measured coordinates from the query and checks their
binary64 bits after inserting the unread values. Query.cheaper verifies a
strict adverse class margin and checks the complete set of cheaper masks.
The code rejects malformed markers, fractional or out-of-range indices, gaps
in coverage and inconclusive signs. verification/sanity.py exercises these
cases of malformed witness input. Native admissibility is per group; the
mask minimum is evaluated on the product of those marginal domains.
All 1,490 minima cover 153,120 distinct query/strictly-cheaper-mask pairs.
The verifier also checks additional archived counterexamples, for 154,323
in total. A failed bound or replay is reported explicitly.

cameras.py verifies the terminal masks and archived costs for the witness and
gradient orders on 1,113 Drexel and 1,584 KTH recorded exposures. It uses
stored features and masks generated by replaying the source images, plus the
published per-exposure records. A single remaining global native group can
also be checked by exhausting its shape codes. These are separate offline
checks. Their cost is excluded from all latency measurements. To reconstruct
the small numeric inputs from downloaded source photographs, perform the
source preparations described in S1_README.txt, then optionally run

  python verification/camera_inputs.py Drexel jws_lumi/work/sources --out rebuilt
  python verification/camera_inputs.py KTH external/inputs --out rebuilt
  python verification/cameras.py --inputs rebuilt --out reproduced

timings.py reads 2,850 individual observations (95 images, five interleaved
rounds, six methods). It pairs within image and repetition, takes the median of
the paired differences per image, averages equally over the five images of
each material, and bootstraps the resulting 19 material effects. It recreates
six contrasts and the two-sided percentile intervals using the archived seed.
It writes both the per-image paired differences and the aggregate contrasts.
The reported 2.50 ms corresponds to direct extraction minus witness-guided
acquisition in the native Drexel classifier on the original timed hardware.

Reproducing the interval and table checks needs Python 3, NumPy, pandas and
python-flint 0.9.0. Pixel re-extraction additionally uses the wavelet and
image packages in jws_lumi/versions.txt. An eager C++17/LAPACK build is used for online native acquisition. The image-margin and encoding replays use the same full score and gallery layout without building that unused gate. The
minimum checker uses the gallery standardization already employed
by the published image pipeline. If a different numerical stack changes an
upstream extracted feature, the scripts identify the affected record or a
comparison with the stored endpoints. Phenomena inside the optical sensor,
wavelet implementation or training process are outside the interval proof.
