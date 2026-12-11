# Public reproduction check — 11 December 2026

A fresh public checkout was used to follow the README with Python 3.12 and
its exact pinned dependencies. All 22 public packages were downloaded and
checksum-verified. After the editorial package cleanup, the complete table
command was rerun on commit `05faf5c83b1ea321344d1355cf43b78bfd0ef5a2`.

**PASS: all 29 tables, comprising 31 numeric blocks.** The 143 rows contain
577 cells, including one absent value. Sixteen pinned archives supply these
tables; the remaining packages support the additional evidence checks.

- [Full measured rows and input hashes](all_tables.json)
- [Environment, command and verification scope](environment_and_scope.json)

The original experimental timings are read from archived source records. This
check did not retrain models, search for new image pairs, run fresh teacher
inference or replace those timings with the replay runtime. The historical
[pre-publication integration check](../2026-12-11-v9/) remains available with
its original ten-table scope. This directory adds the complete public replay.
