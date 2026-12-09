# Pattern Recognition experimental deposit

`manifest.json` identifies the current study packages and their immutable byte
parts. These parts are storage units, not independent datasets. The supplied
Python helper reconstructs and verifies each complete ZIP:

```sh
python reproduce/download_pr_artifacts.py --output archives
```

Run this command from the repository root. It uses local parts when available,
so a full checkout does not download the same new packages again. The helper
also obtains the eight original archives from the public `cviu-v1.19` release.
It rejects incorrect parts, incomplete assemblies and different existing ZIPs.

For a selected study, use `--list` and repeat `--only ID`. The archive identifiers
are distinct from the manuscript's table numbers and from supplementary section
numbers. The complete mapping and replay scope are in
[the table map](../../reproduce/PR_TABLE_MAP.md) and
[the reproduction guide](../../docs/REPRODUCING.md).

Frozen archives may retain historical filenames and documentation from earlier
stages of this research. The current scientific claims and numbering are defined
by the two PDFs under `paper/`, not by those earlier journal abbreviations.

Original datasets and third-party checkpoints retain their provider terms. The
deposit includes selected image inputs and derived evidence needed for the
stated saved-record checks; it does not redistribute pretrained model weights.

When updating an existing checkout, use a new archive-output directory if a
package digest has changed. The helper preserves existing files and rejects a
ZIP from another recorded edition.
