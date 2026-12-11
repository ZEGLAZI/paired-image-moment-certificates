# V9 integration verification — 11 December 2026

These receipts cover the public code-and-records update. They do not report a
new experimental campaign.

| Receipt | Checks performed |
| --- | --- |
| [public_tables.json](public_tables.json) | Tables 4 and S17–S23 reconstructed from the four final public companion ZIPs, with their current SHA-256 values |
| [main_tables_5_6.json](main_tables_5_6.json) | Tables 5 and 6 reconstructed from the unchanged public native and ViT audit packages; both query and elapsed-time rows included |
| [branch_scope_check.json](branch_scope_check.json) | Seven structured certificates and 106,489 masks checked with no manuscript files present |
| [branch_scope_portability.json](branch_scope_portability.json) | Mathematical functions and historical records preserved; default annotation output reproduced without TeX inputs |
| [branch_scope_manifest_check.json](branch_scope_manifest_check.json) | All 18 files in the current clarification manifest present with matching digests |

**Ten of the 29 V9 tables were replayed for this update.** The other nineteen
retain the unchanged legacy calculators and expected values; they were not
rerun as part of this integration check. The legacy `pr_tables.py` and
`pr_table_values.json` remain byte-identical to the previous repository edition.

Each table receipt records the exact input package digests and the values
actually checked. The runner's general scope description covers its available
29-table interface; `checked_table_count` identifies the size of that particular
run. Original experimental CPU and GPU timings are read from archived records.
The verification runtime is not substituted for those measurements.

The mathematical checker records `manuscript_documentation_status` as
`NOT_REQUESTED` and `manuscript_text_checks_performed` as `false`. Its pass status
does not claim to validate manuscript text.
