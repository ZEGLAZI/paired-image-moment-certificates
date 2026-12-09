# Branch membership in the structured irreducibility certificate

This clarification accompanies the revision of Section `sec:irreducibility`
and Supplementary Section `supp:structured-irreducibility`. It changes no
numerical method, saved witness, historical certificate or validation result.

## The certified property

A unit-weight subcollision selects occurrences **within their original A and
B branches**. In the unsigned moment matrix `[A, B]`, its coefficients are
`{0,+1}` on A and `{0,−1}` on B. There is no assumption that a selected
subcollision respects an initially proposed matching. The full-kernel
identity forces the paired selection used by the binary test.

Moving an occurrence to the other branch is a different operation. It permits
ternary coefficients and is not excluded by the structured binary test. The
archived keys `arbitrary_occurrence_reassignment_covered` and
`irreducible_even_after_reassignment_certified` have been preserved for
compatibility. Their scope is explicitly clarified here and in the annotated
modules; they must not be interpreted as certifying cross-branch transfers.

## Files and preservation

- `original/` contains only six relevant, byte-exact archive members plus the
  original SHA manifest. No full archive extraction was performed.
- `annotated/structured_trade_certificate.py` adds comments and docstrings
  stating the fixed signs and the meaning of the historical result key.
- `annotated/audit_new_extension_positives.py` adds the same scope and corrects
  four explanatory strings used in reports. Status names, output keys,
  arithmetic, control flow, stopping rules and numerical constants remain
  unchanged.
- `*.documentation.diff` shows the complete changes to both Python modules.
- `manuscript_before/` and `*.scope.diff` preserve the two previous TeX fragments
  and show their exact corrections.
- `extraction_receipt.json` binds the original ZIP and extracted members.
- `documentary_string_changes.json` explicitly lists the four allowed string
  changes in the driver. This whitelist is used in the AST comparison.
- `branch_scope_review_receipt.json` records the actual bounded review and
  its input/output code hashes.

The original modules and JSON results remain unchanged. The annotated modules
are documentary counterparts of the archived modules, not a new experimental
run. Their hashes necessarily differ, and their explanatory strings or
`__doc__` values may differ; no identity of complete serialized program output
is claimed. No historical certificate has been regenerated under a new hash.

## Small independent check

From this directory, run:

```bash
python check_branch_scope.py
```

The check uses only the Python standard library and the extracted JSON response
tables. It does not import either historical module. It checks:

1. The original member hashes against the archived manifest and the code hashes
   bound into the two saved audit results.
2. Exact equality of executable ASTs after removing docstrings and reversing
   only the four explicitly listed explanatory-string changes.
3. For each of the seven saved structured certificates: branch signs, complete
   occurrence coverage, antipodal geometry, the exact signed-axis matrix,
   rational rank, complete signed cubic moments and the saved nonzero modular
   minor. The geometric upper bound and the minor establish the recorded exact
   active rank.
4. Absence of a proper binary relation, using Gray-code enumeration rather than
   the original stored-partial-sums implementation.

The recorded check passed for all seven certificates and 106,489 masks. This
is a bounded algebraic check of existing response tables, not new model
inference or a candidate search. The common-response augmentation theorem was
read and its branch-preserving scope clarified; its additional rank minors
were not rerun by this small check. It makes no claim to revalidate the
classifier's image extraction, margins or source-distortion checks.

The optional `prepare_annotations.py` script reconstructs the documentary
copies and diffs from the preserved originals. It executes neither module.

## Public entry point (9 December 2026)

The bounded checker accepts `--out reproduced/branch_scope.json` and refuses to replace an existing output. This portability change affects receipt placement only; all certificate calculations and the stored original/annotated modules are unchanged. The two manuscript files whose hashes are recorded are supplied under `sources/`.
