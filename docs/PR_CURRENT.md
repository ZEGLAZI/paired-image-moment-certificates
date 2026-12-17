# V9 code and evidence

> Historical V9 numbering. For V9.8 use the [current reproduction guide](../reproduce/V98.md). It maps the retained studies and the five additional experiments to their inputs.


This page identifies the V9 code and stored records for **Moment-Matched Image Pairs: Exact Native Construction and Decision Certificates**, by Oussama Zeglazi and Mohammed Rziza.

| Item | Current file or entry point |
| --- | --- |
| Current table command | [`reproduce/pr_v9_tables.py`](../reproduce/pr_v9_tables.py) |
| Current expected values | [`reproduce/pr_v9_table_values.json`](../reproduce/pr_v9_table_values.json) |
| Artifact registry | [`data/pr/manifest.json`](../data/pr/manifest.json) |
| V9 code-and-records inventory | [`data/pr/V9_CODE_RECORDS.json`](../data/pr/V9_CODE_RECORDS.json) |
| Four V9 companion digests | [`data/pr/submission_v9.sha256`](../data/pr/submission_v9.sha256) |
| V9 integration verification | [`reproduce/verified_runs/2026-12-11-v9/`](../reproduce/verified_runs/2026-12-11-v9/) |
| Complete public reproduction | [`reproduce/verified_runs/2026-12-11-public/`](../reproduce/verified_runs/2026-12-11-public/) |

Adding the forest, recent-method and deletion companions makes existing evidence accessible under the V9 result identifiers. Their scientific data, programs and numerical results are preserved. Public packaging excludes manuscript excerpts and records the exclusions in curation receipts; the repository update does not add a new experimental campaign.

## Table numbering and the historical runner

The V9 runner checks **29 tables**. The previous `pr_tables.py` and its expected-value file retain their **22-table** behavior for historical instructions. Use the V9 entry point for the current result identifiers:

```sh
python reproduce/download_pr_artifacts.py --output archives
python reproduce/pr_v9_tables.py --archives archives --all --json reproduced_v9.json
```

`--table` accepts `1`–`6` and `S1`–`S23`, and can be repeated. `--archives` accepts one or more directories. The JSON destination must be a new file.

| Earlier `pr_tables.py` identifier | V9 identifier | Evidence |
| --- | --- | --- |
| 1–3 | 1–3 | Same native encoding, completion and coupled-support tables |
| 4 | 5 | Same three native witnesses and their source/pair costs |
| 5 | 6 | Same ViT fixed-interface outcomes and costs |
| S1–S17 | S1–S17 | Same supplementary tables, including the affine CPU comparison S17 |
| Not in the earlier runner | 4, S18, S19 | Original forest guidance, fixed quota and contrast repair |
| Not in the earlier runner | S20, S21, S22 | Recent-method adaptations, forest optimizer comparison and common domains |
| Not in the earlier runner | S23 | Fixed feature deletion on retained certified pairs |

The [complete table map](../reproduce/PR_TABLE_MAP.md) specifies how each current table is reconstructed. Section numbers quoted in frozen protocol files and current table identifiers are separate. Historical S1–S8 ZIP names are study identifiers, independent of both schemes.

## Companion archives

These public packages provide the frozen V9 evidence. The CPU study was already deposited; its public ZIP is now curated alongside the forest and recent-method ZIPs to exclude manuscript excerpts. Those three containers have new public SHA-256 values. The fixed-deletion ZIP retains its original bytes and digest. Scientific code and numerical data are preserved; curation removes document material and updates container-digest bindings. The receipts distinguish these packaging changes from scientific content. The forest and recent-method packages are stored as byte parts, like the larger existing studies. The downloader assembles the complete ZIPs under their original names, selects each package by the registry ID below, and checks its byte size and SHA-256. Splitting changes neither the ZIP bytes nor their complete-archive hashes.

| Registry ID | ZIP | Bytes | Contents and compact command |
| --- | --- | ---: | --- |
| `comparison` | [PR_Experiences_CPU_2026-12-09.zip](../data/pr/artifacts/comparison/PR_Experiences_CPU_2026-12-09.zip) | 5,119,463 | Complete affine source/arm events, panels and pixel records; `python reproduce/pr_v9_tables.py --archives archives --table S17` |
| `forest` | [Forest_certificate_records.zip](../data/pr/artifacts/forest/) | 15,967,567 | Frozen forest, source and witness pixels, source-level outcomes and unchanged-pair replay; `--table 4 --table S18 --table S19` with the V9 runner |
| `recent` | [Recent_method_comparisons.zip](../data/pr/artifacts/recent/) | 29,762,286 | Local editor trajectories, forest comparison records and common-domain evidence; `--table S20 --table S21 --table S22` |
| `deletion` | [Fixed_feature_deletion.zip](../data/pr/artifacts/deletion/Fixed_feature_deletion.zip) | 9,245,905 | Self-contained inputs, frozen measurements and all fixed radial subsets; `--table S23` |

Exact byte sizes are recorded in [`manifest.json`](../data/pr/manifest.json).
The public ZIP digests are also listed in
[`submission_v9.sha256`](../data/pr/submission_v9.sha256). These files identify
the downloadable packages, including any documented curation.

The public packaging is recorded separately for the [CPU companion](../data/pr/curation/cpu_companion_public_curation.json),
[forest companion](../data/pr/curation/forest_public_curation.json) and
[recent-method companion](../data/pr/curation/recent_public_curation.json).
The [container-digest binding diff](../data/pr/curation/container_digest_binding_changes.diff)
identifies the three integrity literals updated for the curated CPU container.
Earlier experiment receipts and provenance entries retain their original
container digests as historical references; current acquisition and integrity
checks use the public manifest.

Inherited manuscript inserts and drafting-only generators were also removed
from the native, 400-source completion and continuation packages. Their
scientific programs, inputs and recorded results remain byte-identical. The
[native](../data/pr/curation/native_editorial_public_curation.json),
[completion](../data/pr/curation/completion400_editorial_public_curation.json)
and [continuation](../data/pr/curation/continuation_editorial_public_curation.json)
receipts identify the excluded members and final public container hashes.

Download selected companions without acquiring unrelated studies:

```sh
python reproduce/download_pr_artifacts.py --output archives --only forest --only recent --only deletion
```

## Outcomes that must remain distinct

**Original forest run and later comparison.** Table 4 reports the original five-second run: 60 guided and 35 unguided successes among 80 additional CIFAR-10.1 sources. Table S18 truncates those recorded streams at 65,536 proposals. The separate CatCMA timing comparison in Table S21 reports 61 guided, 40 CatCMA and 35 unguided successes. Its proposal throughput and timing convention must be read with that protocol.

**Retained pairs and source coverage.** Table S23 operates on four selected sets: 25 affine quartets, 60 guided forest pairs, 177 affine CPU pairs and 35 unguided forest pairs. All images within a set have equal weight. The 177 pairs come from 64 sources; the guided and unguided forest sets share sources and some images. Their decision-fidelity counts are not source-coverage rates and the sets are not pooled. The best single-code deletions allow 46/50 and 118/120 matches on the quartet and guided forest sets; the latter still permits 95% fidelity.

**Exact equality and a common domain.** The post hoc segment test allows correlated variation of unequal non-target inputs. The enclosing-box test permits independent coordinate variation. Table S22 preserves that distinction: passing a segment test is not a claim of exact moment matching.

**Stored evidence and fresh inference.** Recounting source records, re-extracting pixels, verifying exact bounds and running a teacher or search anew establish different facts. The [reproduction guide](REPRODUCING.md) separates these operations. The V9 table runner does not retrain a model or launch a new image search. Original CPU observations stay attached to their original runs.

**Both ViT cost rows.** Table 6b includes the reconstructed 4.431% reduction in teacher-image evaluations and −19.770% relative saving in elapsed GPU-run time. The latter is a time increase, not a speedup. The replay uses the original source-level timing observations and paired intervals.

## Historical files and titles

The earlier `pr_tables.py`, original archive names and [`cviu-v1.19` release](https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/tag/cviu-v1.19) retain their historical roles. Some archive README files use the earlier title *Moment-Preserving Image Interventions: Exact Realization and Decision Certificates*. The forest and recent-method companions retain this wording internally. Scientific records are preserved rather than rewritten merely to rename a title; manuscript excerpts are excluded from the new public packaging as documented by its curation receipts.

This version map defines the current evidence title, numbering and scope. The older [verification record](VERIFICATION.md), [comparison guide](COMPARISON_AND_TRANSFER.md) and [ViT inference guide](VIT_INFERENCE_REPLAY.md) remain useful for their stated historical operations. Use the current table map when translating their earlier unprefixed table numbers.
