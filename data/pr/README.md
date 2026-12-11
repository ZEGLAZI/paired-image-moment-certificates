# Pattern Recognition V9 experimental deposit

`manifest.json` identifies the study packages supporting **Moment-Matched Image
Pairs: Exact Native Construction and Decision Certificates**, evidence edition V9.
Archives are stored as complete ZIPs or immutable byte parts. These parts are
storage units, not independent datasets. The supplied
Python helper reconstructs and verifies each complete ZIP:

```sh
python reproduce/download_pr_artifacts.py --output archives
```

Run this command from the repository root. It uses local parts when available,
so a full checkout does not download the same new packages again. The helper
also obtains the eight original archives from the public `cviu-v1.19` release.
It rejects incorrect parts, incomplete assemblies and different existing ZIPs.

For a selected study, use `--list` and repeat `--only ID`. The archive identifiers
are distinct from the current table identifiers and from historical section
numbers. The complete mapping and replay scope are in
[the table map](../../reproduce/PR_TABLE_MAP.md) and
[the reproduction guide](../../docs/REPRODUCING.md).

## V9 evidence companions

| ID | Archive | V9 tables |
| --- | --- | --- |
| `comparison` | [PR_Experiences_CPU_2026-12-09.zip](artifacts/comparison/PR_Experiences_CPU_2026-12-09.zip) | S17; previously deposited |
| `forest` | [Forest_certificate_records.zip](artifacts/forest/) | 4, S18, S19 |
| `recent` | [Recent_method_comparisons.zip](artifacts/recent/) | S20, S21, S22 |
| `deletion` | [Fixed_feature_deletion.zip](artifacts/deletion/Fixed_feature_deletion.zip) | S23 |

Their exact public SHA-256 values are in [submission_v9.sha256](submission_v9.sha256),
and the artifact registry records each byte size. Public packaging excludes
manuscript excerpts while preserving scientific code and numerical data;
the [curation receipts](curation/) record exclusions and updated container-digest bindings.
The CPU, forest and recent-method ZIPs have new public digests. The deletion
ZIP keeps its original bytes and digest. V9 introduces no new experimental results. The [version map](../../docs/PR_CURRENT.md)
also lists the contents, commands and verification scope.
The [V9 code-and-records inventory](V9_CODE_RECORDS.json) identifies the current edition.

The current entry point is `python reproduce/pr_v9_tables.py --archives archives --all`:
**Tables 1–6 plus S1–S23**. The earlier `pr_tables.py` retains its
22-table numbering. The original forest run has 60 guided successes; the later
CatCMA timing comparison has 61. Table S23 uses retained certified pairs from
the original runs and counts decision agreement on those images, not new-source
coverage.

Frozen archives may retain historical filenames and documentation from earlier
stages of this research. The [current version map](../../docs/PR_CURRENT.md)
defines the V9 evidence numbering. Earlier journal abbreviations in filenames
reflect the history of the project.

Original datasets and third-party checkpoints retain their provider terms. The
deposit includes selected image inputs and derived evidence needed for the
stated saved-record checks; it does not redistribute pretrained model weights.

When updating an existing checkout, preserve the old cache and use a new
archive-output directory, for example `--output archives_v9`, followed by
`--archives archives_v9` in the table commands. The CPU, forest and recent-method
package digests have changed. The helper deliberately preserves existing files
and rejects a ZIP from another recorded edition; it does not overwrite that ZIP.
The [reproduction guide](../../docs/REPRODUCING.md) gives the complete commands.
