# S4. Native fourth-moment witnesses and transfer to learned representations
S4 v1.1.2 uses the data and fitted models of evidence release v1.5. The replay writes canonical LF-terminated CSV so that byte-for-byte checks also work on Windows. Companion to *Matched RGB images certify when a classifier needs a fourth-order moment*, Oussama Zeglazi and Mohammed Rziza. This archive supports the new native RGB and small NORB results. S1–S3 support the earlier wavelet, texture-camera and stopping-rule results.

## Verify the published evidence
Run with Python 3.12 and numpy, pandas, scipy, scikit-learn and python-flint installed. The recorded versions are in requirements-replay.txt. From this directory run:

    python replay.py

The checker validates SHA-256 for all shipped source and inputs, copies the numerical inputs to a temporary directory, reconstructs the nine certificate/transfer tables and requires them to equal the archived tables byte for byte. It reads stored native arrays and trained models and does not download images, retrain a classifier, or install dependencies. Native pixels, filters, quantizer endpoints and leaf votes are sufficient for the two native integer verifiers. For small NORB the verifier rebuilds learned classifier scores and the six-donor lower bounds from the stored model inputs. The optional reconstruction below starts earlier, at the original photographs. Some numeric results after refitting depend on the numerical libraries; the archived-model decision checks are exact. Small NORB stored inputs are rounded dyadics, and the certificate starts there.

## Files and units
- source/protocol.md and hull_design.md describe the small NORB experiment as specified before fitting. source/native_design.md and sliding_design.md describe the two CIFAR-10 experiments as specified before inspecting their outcomes. The two transfer designs are explicitly follow-up tests, fixed after inspecting the within-model outcomes.
- results/native/native_cohorts.csv and sliding_cohorts.csv give one row for every source and head, including unsuccessful searches. A blind source is one of 20 independently hash-selected images in each original test category. Boundary selection is additional, separate for each disjoint head and excludes the blind sources. Reports on multiple heads use the same physical image IDs.
- The CSV files ending in selected.csv give one recipe per positive source and head. The positive_recipes.csv files list every decision-changing recipe. Witness NPZ files store a three-image uint8 array (original, branch A, branch B) for each selected case. The principal-component bank uses eight learned affine filters. The independent alternative uses eight fixed colour-opponent Haar contrasts. Original CIFAR indices are zero-based, in the official binary test file order.
- Native model files contain integer linear slopes and intercepts or tree topology, twice-tick thresholds and integer leaf votes. The upper endpoint for left children is closed. Source-level scores and the normalization constants are included. Input grids have 14 fractional bits, scores/leaf votes have 16. The PSD metric in this experiment is the identity. The uncertainty box is in standardized model input coordinates with the fourth target fixed.
- results/audit contains full per-pair and per-target NORB records, the physical-object nominations (including empty nominations), and rational margins for every six-donor positive. results/models contains model parameters, each of the 6,750 dyadic feature vectors per camera and head, and the training-object validation and accuracy summaries. Category and instance ID together identify a physical object. Two cameras are separate recorded views of the same official test objects.
- Fixed-pair cross-stride and independent-filter tables in results/native retain the source winner identities, their orientation and the edited cell. The independent-filter verifier also computes raw 12-channel patch moments before the linear filters.

## Recompute from original public inputs
Use a new empty run directory; do not overwrite the evidence directory. The fetching scripts validate the original file digests. Source data and pretrained weights are obtained directly from their publishers.

    python source/fetch.py run/data
    python source/fetch_external.py run/data
    python source/features.py run/data run/features
    python source/fit.py run/features run/results/models
    python source/hull.py run/results --workers 3
    python source/audit_norb.py run/results
    python source/native_model.py run/data/cifar-10-binary.tar.gz run/results/native
    python source/native_search.py run/data/cifar-10-binary.tar.gz run/results/native
    python source/audit_native.py run/results/native
    python source/sliding.py train run/data/cifar-10-binary.tar.gz run/results/native
    python source/sliding.py search run/data/cifar-10-binary.tar.gz run/results/native
    python source/audit_sliding.py run/results/native
    python source/native_transfer.py run/results/native
    python source/fixed_bank.py run/results/native --train-on run/data/cifar-10-binary.tar.gz
    python source/paper_figure.py run/results/native Figure_4.pdf

Use torch 2.6.0 CPU and torchvision 0.21.0 for the frozen-feature extractor; matplotlib is only needed to remake the figure. Set OPENBLAS_NUM_THREADS=2 and OMP_NUM_THREADS=2 for the native and replay scripts. The training probe scripts use training images only, with the original official train/test splits. The complete native search retains distortion-screened recipes. Each 200-image stratum supplies its own denominator. The original source label is only used to require that one branch predict it, without assigning a new human label to an edited image.

## Public sources
- CIFAR-10, Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html
- Small NORB, Yann LeCun, Fu Jie Huang and Léon Bottou. https://cs.nyu.edu/~yann/data/norb-v1.0-small/
- ImageNet-1K V1 ResNet-18 weights, torchvision. https://download.pytorch.org/models/resnet18-f37072fd.pth
