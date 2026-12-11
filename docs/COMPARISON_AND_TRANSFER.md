# Additional native realizations and targeted transfer

This guide covers manuscript Section 6.5, Supplementary Section S14 and Table S17. The `comparison` archive contains the fixed protocols, source pixels, complete source/arm outcomes, timestamped positive events, native witness pixels and analysis code.

The CIFAR-10 panel reuses the 50 sources from the historical native confirmation. The separate CIFAR-10.1 panel contains 20 images selected before native evaluation. Both use the same frozen measurement chain. The expanded reference includes energy completion and a fixed catalogue-expansion schedule; it differs from the earlier three-component reference that certified 37/50 sources.

## 1. Reconstruct the coverage table

From the repository root, after installing `reproduce/requirements-pr.txt`:

```sh
python reproduce/download_pr_artifacts.py --output archives --only comparison
python reproduce/pr_tables.py --archives archives --table S17 --json reproduced_s17.json
```

The command extracts the original analysis code and its required source records into a temporary directory. It recalculates both complete trajectories and the fixed paired bootstrap, then checks the twelve rows against the printed table. It does not read the archive's calculated coverage tables as inputs. Temporary files and figures are removed automatically.

The primary comparison has no coverage gain: the coupled/reference counts are 39/40 on the 50-source panel and 13/14 on the 20-source panel. At the final prespecified secondary point, they are 46/40 and 18/14. These secondary differences do not establish superiority after the specified multiple-testing correction. Paired pixel costs on common successes are a separate outcome. The full analysis and its interpretation are given in Supplementary Section S14.

## 2. Extract the records and native verifier

The following examples use a Bash shell. Each output directory must be new.

```sh
python reproduce/download_pr_artifacts.py --output archives --only comparison --only native
python reproduce/prepare_pr_evidence.py --archives archives --output evidence --study comparison --study native
```

The comparison archive retains its original top-level folder:

```sh
comparison_root=evidence/comparison/PR_Experiences_CPU_2026-12-09
```

| Path within the comparison package | Contents |
| --- | --- |
| `inputs/primary50.npz` | Exact CIFAR-10 source pixels, labels and IDs |
| `scope_validation/cifar10_1/cifar10_1_panel20_unscored.npz` | Exact transfer panel |
| `equal_cpu_work/FROZEN_PRIMARY50.json` and `FROZEN_CIFAR10_1.json` | Frozen source, code and model bindings |
| `equal_cpu_work/ANALYSIS_PLAN.json` | Endpoints, bootstrap and paired tests |
| `equal_cpu_work/runs_primary/` and `runs_transfer/` | Complete source/arm records, including failures |
| `equal_cpu_work/replay_primary/` and `replay_transfer/` | Original independent pixel-replay reports |

## 3. Verify every saved positive from its pixels

Set the numerical conventions before importing the verification code:

```sh
export SYMPY_GROUND_TYPES=python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python "$comparison_root/equal_cpu_work/replay_new_witnesses.py" \
  --dataset CIFAR-10 --native-root evidence/native \
  --run-root "$comparison_root/equal_cpu_work/runs_primary" \
  --protocol "$comparison_root/equal_cpu_work/FROZEN_PRIMARY50.json" \
  --panel "$comparison_root/inputs/primary50.npz" \
  --manifest evidence/native/research/pr_extension/phase7/fresh_validation/primary50_manifest.json \
  --out "$comparison_root/equal_cpu_work/replay_primary_local"
python "$comparison_root/equal_cpu_work/replay_new_witnesses.py" \
  --dataset CIFAR-10.1 --native-root evidence/native \
  --run-root "$comparison_root/equal_cpu_work/runs_transfer" \
  --protocol "$comparison_root/equal_cpu_work/FROZEN_CIFAR10_1.json" \
  --panel "$comparison_root/scope_validation/cifar10_1/cifar10_1_panel20_unscored.npz" \
  --manifest "$comparison_root/scope_validation/cifar10_1/CIFAR10_1_PANEL20_MANIFEST.json" \
  --adapter "$comparison_root/scope_validation/native_cifar10_1_adapter.py" \
  --out "$comparison_root/equal_cpu_work/replay_transfer_local"
```

The expected counts are **218 pair occurrences, representing 123 distinct pairs**, for CIFAR-10 and **91 occurrences, representing 54 distinct pairs**, for CIFAR-10.1. The repeated occurrences arise from saved improvements and arms; they are not independent source images.

The replay re-extracts the protected moments and deployed coordinates, checks exact all-rival margins, and recomputes pixel costs and supports from the saved uint8 arrays. It uses the original numerical verifier and the fixed native parameters. It makes no new candidate search and does not replace the original search times with replay times.

## 4. Recalculate the complete statistical analysis

To retain the full coverage, paired-cost, stopping-status and plot outputs:

```sh
python "$comparison_root/equal_cpu_work/analyze_equal_cpu.py" \
  --run-root "$comparison_root/equal_cpu_work/runs_primary" \
  --protocol "$comparison_root/equal_cpu_work/FROZEN_PRIMARY50.json" \
  --panel "$comparison_root/inputs/primary50.npz" \
  --analysis-plan "$comparison_root/equal_cpu_work/ANALYSIS_PLAN.json" \
  --out "$comparison_root/equal_cpu_work/analysis_primary_local"
python "$comparison_root/equal_cpu_work/analyze_equal_cpu.py" \
  --run-root "$comparison_root/equal_cpu_work/runs_transfer" \
  --protocol "$comparison_root/equal_cpu_work/FROZEN_CIFAR10_1.json" \
  --panel "$comparison_root/scope_validation/cifar10_1/cifar10_1_panel20_unscored.npz" \
  --analysis-plan "$comparison_root/equal_cpu_work/ANALYSIS_PLAN.json" \
  --out "$comparison_root/equal_cpu_work/analysis_transfer_local"
```

## 5. Generate new search trajectories

The original commands and frozen identities are in `equal_cpu_work/REPRODUCE_EQUAL_CPU.md` inside the extracted comparison package. Search regeneration requires Linux or WSL2 for `ITIMER_PROF`. Reuse the supplied protocols and choose new output directories; do not refreeze the panels to reproduce the reported experiment.

The archived grid is 1, 5, 15, 30, 60 and 180 CPU seconds per source, with 30 seconds primary. Different processors may reach different search states within the same ceiling. A new search therefore produces new execution records, whose witnesses can be checked by the separate pixel verifier.

The public comparison package contains the code, frozen protocols and observations for these checks. Editorial integration notes and manuscript excerpts are excluded from this public copy. The scientific files retain their recorded byte identities; the [curation receipt](../data/pr/curation/cpu_companion_public_curation.json) records the packaging changes and original archive identity. The [V9 version map](PR_CURRENT.md) identifies the current result-table interface.
