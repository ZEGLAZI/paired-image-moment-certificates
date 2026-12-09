# Reproducing the current Pattern Recognition tables

This guide uses the numbering in **Moment-Preserving Image Interventions:
Exact Realization and Decision Certificates** and its single supplementary PDF.
It supersedes the historical table-number map for the current submission.
Historical archives named S1 through S8 are study packages; their names do not
denote supplementary sections or tables.

## Commands

From the repository root, first obtain the checksum-identified archives using
the repository's download command:

```sh
python reproduce/download_pr_artifacts.py
python reproduce/pr_tables.py --archives archives
```

The second command verifies all **five main tables and seventeen supplementary
tables** against `reproduce/pr_table_values.json`. The expected values in that
file are a transcription of the manuscript, not calculation inputs: each
calculator obtains its measurements from the separate deposited study records
and raises an error on a discrepancy. Input ZIP hashes are checked before use.
The command requires Python 3.12 and the packages pinned in
`reproduce/requirements-pr.txt`; S17 also uses Matplotlib through its unchanged
archived analysis.

Select one table or several tables by their **current** identifiers:

```sh
python reproduce/pr_tables.py --archives archives --table 3
python reproduce/pr_tables.py --archives archives --table S15 --table S16
python reproduce/pr_tables.py --archives archives --table S17
python reproduce/pr_tables.py --archives archives --all --json pr_table_replay.json
```

The optional JSON output must be a new file. `--archives` accepts several
directories when the historical and new packages have been kept separately.
There are no model downloads, teacher calls, candidate searches, training runs,
or new experimental timing measurements in this command.

## Current table to deposited evidence

| Current table | Study package | Data and calculation | Historical table identifier |
| --- | --- | --- | --- |
| 1 | Archive S7 | Group saved candidate switch, exact-match and robust flags by source, window scheme, head and construction. | 1a |
| 2 | 400-source completion package | Aggregate the per-source outcomes for initial, energy and gradient completion; check identical source sets and equal plain/bounded outcomes and selected costs. | New native study |
| 3a–b | Native realization package | Reconstruct the frozen source union and its secondary subset; count support from stored A/B pixels; align replay records and hashes. Historical timing observations are documented separately in Supplementary Section S3.4. | Native confirmation |
| 4 | Native realization package | Recompute support and all source/pair squared errors from uint8 pixels; re-extract frozen disjoint features and recompute affine winners using integer score parameters. | New native study |
| 5a–b | Consolidated GPU audit package | Aggregate the 400 primary source rows; retain the five ineligible attempts; recompute the reduction in teacher-image evaluations and the original 10,000 source-paired percentile bootstrap samples. Host elapsed phase times are documented separately in Supplementary Section S11. | Fixed-interface study |
| S1 | 400-source completion package | Sum recorded per-source CPU seconds for each operator and policy; shared seed generation remains excluded as stated in the caption. | New native study |
| S2 | 400-source completion package | Recount the same 400 identities at source thresholds 30, 35 and 40 dB, retaining their matched operator/policy outcomes. | New native study |
| S3 | Archive S7 | Count admissible candidate entries and source coverage; reconstruct median recorded CPU time from generation, synthesis and scoring records. | 1b |
| S4 | Archive S4 | Read native and overlapping accuracy numerators and denominators; additionally recompute all four disjoint accuracies from the stored 10,000-image score arrays and labels. Overlapping rows use archived aggregate counts. | S4 accuracy records |
| S5 | Archive S4 | Aggregate the matching, ordered-winner and joint-certificate flags of the 30 frozen transfer pairs. | 2 |
| S6 | Archive S5 | Align network source identities and screens; count degree-four classifications and their intersection. | 3 |
| S7 | Archive S6 | Recompute held-out disagreements from saved per-image predictions, then rerun the six specified source rankings and inspection budgets. | 4 |
| S8 | Archives S1, S2, S8 | Align 5,968 recipes with reference decisions; aggregate distinct materials/specimens; reconstruct the historical column from historical trial logs. | 5 |
| S9 | Archive S3 | Aggregate recorded-exposure pair/target decisions and physical specimen identities. | 6 |
| S10 | Archive S4 | Align small NORB pair and target identities; count reciprocal swaps and two/six-donor certificates, retaining the object denominator. | 7 |
| S11 | Archive S1 | Recount the same 26 saved pairs under the five encodings. | B.1 |
| S12 | Archives S1, S2 | Aggregate endpoint pairs, boundary-localization records and gain sweeps. | B.2 |
| S13 | Archive S1 | Recount physical identifications and initial stopping decisions; reconstruct the union of controls and average verified minimum costs. | B.3 |
| S14 | Archive S1 | Recount saved platform/extractor certificates and ordered-winner agreement. | C.1 |
| S15 | Continuation package | Recount 40 fixed domains from ten sources, distinguish witnesses from complete resolution, and sum original search and shared-preparation CPU measurements. | Context-search study |
| S16 | Continuation package | Reconstruct the primary Fashion-MNIST AUC from integer correct-label counts on the eight checkpoints; compute exact rational source contrasts, stratified ratio variance with finite-population corrections, and the original approximate Satterthwaite-t intervals. Failed sources remain in the sampling registry. | Spatial follow-up |
| S17 | Comparison and transfer package | Run the unchanged frozen analysis from complete source/arm events, source pixels and protocols; reconstruct both six-budget coverage trajectories and their 10,000 paired, class-stratified bootstrap intervals. Delivered coverage tables are not calculation inputs. | Additional native comparison |

## Package names and paths

The eight historical ZIP names and hashes remain in
`reproduce/article_archives.sha256`. They are published in the unchanged
[`cviu-v1.19` release](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19).
The historical `article_tables.py` command remains usable with its original
numbering; its results are reused and relabelled by `pr_tables.py`.

The additional table inputs are:

- `Prototype_PR_Confirmation_400.zip`, particularly
  `research/pr_extension/phase5/confirmation_{original,analytic}35/` and the
  original-chain 30/40 dB directories.
- `PR_Realisation_Native_Code_et_Certificats.zip`, particularly
  `research/pr_extension/phase7/fresh_validation/`, the archived photographic
  witnesses and the constructed separation.
- `IJCV_GPU_V2_Audit_Consolide_Preuves_et_Code_2026_12_08.zip`, particularly
  `ijcv_reprise/stage8_natural_context_audit/postprocessing/kaggle_gpu_v2/supplement_audit_v1/theory/results_v1/all_source_oracles.csv`.
- `PR_Experiences_CPU_2026-12-09.zip`, with `equal_cpu_work/runs_primary/`,
  `equal_cpu_work/runs_transfer/`, the two frozen protocols, analysis plan and
  source-pixel panels. The [companion guide](../docs/COMPARISON_AND_TRANSFER.md)
  gives the separate certificate replay.
- `PR_Continuation_Code_and_Results.zip`, with the unchanged context records
  under `research/ijcv_stage2/context_solver/fresh10/` and the spatial records
  under `spatial_followup/results_frozen/`.

The table runner's additional archive bindings are in
`reproduce/pr_archive_inputs.json`. The public artifact manifest describes
the remaining pixel, fibre and execution evidence required for deeper replays.

## Supplementary sections and study packages

| Supplementary section | Supporting material |
| --- | --- |
| S1–S2: native proofs and construction protocols | Native realization and 400-source completion packages; branch-membership clarification in the repository. |
| S3: native RGB results | Historical S4/S7, plus native realization witnesses and confirmation records. |
| S4: polynomial decision degree | Historical S5/S6. |
| S5: wavelet attribution | Historical S1/S2/S8. |
| S6: recorded-light attribution | Historical S3/S4. |
| S7–S9: historical protocols, controls and proofs | Historical S1–S8, according to the subsection. |
| S10: exact context search | Continuation package, `research/ijcv_stage2/context_solver/`. |
| S11: natural-image fixed interface | Consolidated GPU audit and its separately identified light/index/object archives; fixed protocol and source files. |
| S12: internal and spatial summaries | Continuation package; spatial follow-up inputs retain their separate populations, protocol and construction criterion. |
| S13: replay instructions | This map, public artifact manifest, package-specific reproduction guides and checking programs. |
| S14: additional certified realizations and transfer | Comparison package; frozen CIFAR-10 and CIFAR-10.1 panels, event trajectories, native witness pixels, analysis and independent replay. |

## What a successful table replay establishes

A successful run establishes agreement between the deposited records and every
printed table entry. For Table 3 it also checks positive-record alignment and
the support of the saved pixels. Table 4 re-extracts the displayed native
costs and winners. Tables 5, S16 and S17 regenerate their specified confidence
intervals rather than copying the reported interval endpoints.

This is distinct from full image/certificate replay or fresh neural inference.
The native realization package supplies `replay_release_core.py` and the saved
positive-pair audit for the stronger integer/rational checks. The fixed-interface
audit has its own fibre, oracle and execution verification programs. Historical
wavelet pixel re-extraction requires the cited provider photographs under their
original terms. Recorded CPU and host elapsed phase times are observations from
the original experiments; a rerun on another machine produces new timings.

For Table S4, the four overlapping-window accuracy entries are reconstructed
from deposited correct/total counts, because that historical archive does not
contain the corresponding full per-image overlapping score arrays. The native
classifier and original dataset protocol are supplied for re-evaluation. This
limitation is not hidden by the table comparison.
