# Reproducing the experiments

Run the commands below from the repository root using Python 3.12. Keep
archive contents unchanged and choose new output directories for each replay.

## 1. Download the identified inputs and prepare the environment

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduce/requirements-pr.txt
python reproduce/download_pr_artifacts.py
```

The complete deposit comprises **19 archives**: eleven current packages identified
in `data/pr/manifest.json`, plus the eight historical study archives. The table
runner uses thirteen of those archives; the others support deeper interface,
execution and neural replay checks. The download helper reconstructs the ZIP
files and checks their digests. The historical `cviu-v1.19` archive names S1–S8
remain unchanged; they are not the current supplement's section or table numbers.

## 2. Reconstruct the five main and seventeen supplementary tables

```sh
python reproduce/pr_tables.py --archives archives
python reproduce/pr_tables.py --archives archives --table 1
python reproduce/pr_tables.py --archives archives --table S15 --table S16
python reproduce/pr_tables.py --archives archives --table S17
```

The first command checks all 22 tables. Any identifier `1`–`5` or `S1`–`S17`
selects the corresponding current table; `--table` can be repeated. To retain
the measured rows and input hashes in a new receipt:

```sh
python reproduce/pr_tables.py --archives archives --all --json pr_table_replay.json
```

The [complete table and section map](../reproduce/PR_TABLE_MAP.md) lists the
input records, calculations and former table identifiers. Calculations are
compared with a separate transcription of the printed values. In particular,
the program reconstructs the frozen source unions, counts contrast support
directly from saved pixels, recomputes Table 4's source/pair squared errors and
frozen affine winners, regenerates Table 5's 10,000 paired bootstrap samples,
reconstructs S16's AUC and stratified ratio intervals from source records, and
reruns the frozen event analysis for S17. The last calculation uses the saved
source/arm events, panels and bootstrap plan, without using the delivered
coverage tables as inputs.

These are checks of deposited observations. Counts do not become independent
observations when the same sources are reused across operators or panels.
The two twenty-image confirmation rows retain their subset relationship to
the primary fifty-image panel.

The [comparison and transfer guide](COMPARISON_AND_TRANSFER.md) gives the
separate pixel-replay and search-regeneration commands for Section 6.5,
Supplementary Section S14 and Table S17. It distinguishes the strengthened
reference from the earlier 37/50 historical reference.

## 3. Replay the native pixel and exact arithmetic certificates

Set the documented numerical-thread and SymPy conventions before importing
the numerical packages, then extract the native realization archive:

```sh
export SYMPY_GROUND_TYPES=python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python reproduce/prepare_pr_evidence.py --archives archives --output evidence --study native
python evidence/native/research/pr_extension/phase7/replay_release_core.py \
  --out evidence/native/research/pr_extension/phase7/replay_full_local
```

The full command rechecks the saved photographic pairs 573 and 651, complete
moments through degree three, 179 protected deployed coordinates, native pixel
budgets, strict affine winners and exact all-rival margins. It also checks the
constructed separation, all 635,376 quadruplets in its stated geometric
exclusion, and the saved saturated integer-kernel certificate for the fixed
source-573 pairing. It needs no GPU, complete CIFAR download, training, HNF or
LLL regeneration. The optional `--quick` flag omits the lattice replay and
therefore does not establish that part of the exclusion.

Reconstruct the detailed confirmation analysis without searching for new pairs:

```sh
python evidence/native/research/pr_extension/phase7/analyze_fresh_validation.py \
  --out evidence/native/research/pr_extension/phase7/fresh_validation/reanalysis_local
```

For all 192 stored extension records, representing 181 distinct pairs, preserve
the original receipts by copying the two verification modules into a new
directory immediately below `phase7`:

```sh
python - <<'PY'
from pathlib import Path
import shutil
phase = Path('evidence/native/research/pr_extension/phase7')
target = phase / 'replay_fresh_audit'
target.mkdir(exist_ok=False)
for name in ('audit_new_extension_positives.py', 'structured_trade_certificate.py'):
    shutil.copy2(phase / 'fresh_audit' / name, target / name)
PY
python evidence/native/research/pr_extension/phase7/replay_fresh_audit/audit_new_extension_positives.py \
  --bank all --require-complete
```

This verifies the stored native positives and the selected structural
certificates. The structured binary-subset test keeps each occurrence in its
original A/B branch; it does not certify arbitrary transfers across branches.
The seven stored structured examples also have a bounded standalone check:

```sh
python code_clarifications/irreducibility_scope_v1/check_branch_scope.py \
  --out reproduced/branch_scope.json
```

The archive's `research/pr_extension/phase7/REPRODUCTION_RELEASE.md` supplies
the separate commands for regenerating the frozen constructor.

The earlier 400-source study has its own package and denominators:

```sh
python reproduce/prepare_pr_evidence.py --archives archives --output evidence --study completion400
python evidence/completion400/research/pr_extension/phase5/replay_confirmation_witnesses.py \
  --run evidence/completion400/research/pr_extension/phase5/confirmation_original35 \
  --model-dir evidence/completion400/research/pr_extension/data/S4/results/native \
  --out reproduced/completion_original35
```

Its README provides the analytic-bank and 30/40 dB commands. These inspect
saved witnesses; they do not run the subsequent coupled-support experiment.

## 4. Fixed-interface ViT evidence and execution scope

```sh
python reproduce/verify_vit_saved.py --archives archives --out reproduced/vit_saved.json
```

This separate command checks the deposited interface/oracle and execution
evidence. Its receipt states which stored objects were read and which
consistency checks passed; it makes no new neural calls. The table-level
aggregation and intervals remain available with `--table 5`.

Table 5 is reconstructed from all 400 primary source records. The consolidated
GPU audit, light records, supplement index/object archives, frozen protocol and
selected ImageNetV2 source files support deeper checks of the representation,
teacher-label oracle, query order and paired execution costs. Its interface is
the specified ordered pair of canonical float32 patch-embedding means, with
exact byte equality; the certificate concerns deterministic decoders of that
fixed interface.

The 414 complete exhaustive floating-point score matrices are not present in
the deposited material. Their original digests and compact label evidence
remain available. Checking the deposited labels, certificates and recorded
costs does not rehash those absent arrays or establish a new full-weight neural
re-inference. The archive documents the exact model and numerical conditions
for a separately undertaken inference replay. Do not treat the table command
as evidence that such a replay was performed.

For new neural evaluations, follow the separate
[ViT inference replay guide](VIT_INFERENCE_REPLAY.md), which distinguishes
preparing the frozen inputs from running the teacher again.

## 5. Historical and continuation studies

Historical exact-degree, wavelet, recorded-light, acquisition and comparator
checks remain available in the eight original study ZIPs. Their old table
command is retained for comparison:

```sh
python reproduce/article_tables.py --archives archives
python reproduce/unpack_supplements.py archives evidence/historical --all
python evidence/historical/S5/verify_degree.py evidence/historical/S5/results
python evidence/historical/S6/verify_proofs.py evidence/historical/S6/results/compact_proofs.json
python evidence/historical/S7/code/verify_tables.py --root evidence/historical/S7
python evidence/historical/S8/verify_revision.py
```

For historical provider-photograph re-extraction, follow the corresponding
archive's dataset and extraction instructions. Aggregating the saved outcomes
does not require a new provider download.

The continuation package retains the separate context-search and internal/
spatial-summary experiments. Table S15 counts forty fixed domains belonging
to ten sources. Table S16 keeps the original Fashion-MNIST conditional
analysis, its 105/120 construction rate, and the unmet 108/120 construction
criterion. Its intervals do not establish that every joint criterion passed.

Extract that package and run its portable saved-evidence check:

```sh
python reproduce/prepare_pr_evidence.py --archives archives --output evidence --study continuation
python -m pip install -r evidence/continuation/requirements.txt
python evidence/continuation/public_replay.py verify --out reproduced/continuation_saved
```

This verifies the complete package manifest, replays the 31 native witness
records representing seven distinct source–pixel pairs, and checks their
moments, protected codes, costs and all-rival margins. It recounts the internal
study's 400 model–source cases from the stored traces, retaining the primary
398/400 mean-value result and its separate two order-16 follow-ups. For the
spatial study it checks the registry and metrics, reconstructs the exact
720-image arrays for all **450 compact families**, and recomputes their abstract
block-symmetry certificates from the complete integer-score label maps. These
checks make no encoder calls.

The numerical replays are separate commands, with fresh output directories:

```sh
python evidence/continuation/public_replay.py internal-certificates \
  --out reproduced/internal_certificates
python evidence/continuation/public_replay.py spatial-estimator --family dinov3:0 \
  --out reproduced/spatial_one_family
python evidence/continuation/public_replay.py spatial-estimator --family all \
  --out reproduced/spatial_all_families
```

The internal command recomputes the 398 primary certificates at their saved
successful orders; `--limit 4` provides a bounded installation check. It is not
a new one-second performance measurement. The spatial commands rerun the
frozen fits, query path and six decoders from cached scores, gradients and
pixels, comparing scientific outputs with the archived records. Their new CPU
timings are kept separate. `dinov3:0` denotes the model and original source
ordinal, not a dataset image identifier; the `all` run can take substantial CPU
time.

The extracted `evidence/continuation/PUBLIC_REPRODUCTION.md` is the current
entry guide. Its sections 3–4 detail the internal and spatial replays, and
section 5 gives optional neural regeneration commands, environments and exact
checkpoint bindings. Additional original protocols are documented at these
paths relative to `evidence/continuation/`:

| Study | Original protocol or regeneration guide |
| --- | --- |
| S15 context search | `research/ijcv_stage2/context_solver/README.md` |
| Internal 400-case traces and certificates | `research/ijcv_stage2/neural_utility/REPRODUCTION.md` and `research/ijcv_stage2/neural_utility/fresh_execution/README.md` |
| S16 spatial follow-up | `PUBLIC_REPRODUCTION.md`, sections 4–5 |

The original forty-source spatial panel retains its selected pixels, protocol
and independent analyses, but its complete original teacher tensors were not
in the recovered analysis volumes. Regenerating those omitted tensors requires
the optional `--panel first40` neural procedure described in the current guide.
This limitation is distinct from the complete 450-family second-panel cache.
The public wrappers preserve historical freezes and write new receipts;
original host-specific paths in historical documentation remain provenance.

## Verification levels and limitations

A table recount checks agreement with recorded observations. A pixel replay
re-extracts measurements and scores from saved images. An arithmetic replay
checks the stated exact relations and proof objects. Fresh neural inference
is a separate operation with its own checkpoint and execution requirements.

Table S4's disjoint accuracies are recomputed from per-image stored scores and
labels. Its overlapping-window accuracies are reconstructed from archived
correct/total counts; the corresponding full per-image overlapping score
arrays are not stored. The classifier code and dataset protocol permit a new
evaluation, which is not claimed by the table check.

All experimental CPU and host elapsed phase times in the tables are the
original recorded measurements. Repeating an experiment on another machine
produces new timings. A replay's own runtime is not substituted into the paper.
In particular, fewer teacher-image evaluations in Table 5 accompany increased
host elapsed phase time; the result is not a GPU speedup claim.
