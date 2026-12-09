# Presentation assets from archived evidence

These are new presentation files. The drawing scripts preserve the inherited figures and all research results.
The integrated manuscript separately revises its prose and structure. No model,
descriptor, search, training or inference was run to generate these assets.

## Integration

All four PDFs have a width of **114 mm** and embedded Times New Roman text.
Include them with `width=\linewidth`, including Figure 1: the inherited
`0.94\linewidth` would reduce its smallest text below 8 pt. Heights exclude
manuscript captions.

| Proposed figure | PDF | Height | Smallest text |
|---|---|---:|---:|
| 1, native pair | `native_intervention_overview.pdf` | 46.0 mm | 8.1 pt |
| 2, method | `construction_framework.pdf` | 57.9 mm | 8.0 pt |
| 3, confirmation | `frozen_validation_sse.pdf` | 100.0 mm | 8.0 pt |
| 4, witnesses | `construction_witnesses.pdf` | 68.4 mm | 8.0 pt |

The integrated, numbered captions are exported in
`submission_files/Figure_captions.md` and `submission_files/Figure_captions.tex`.
The new method and witness figures add 126.3 mm of graphic height. The revised
native example adds 9 mm relative to its 37 mm predecessor, while the revised
confirmation plot saves about 18 mm. Thus the net graphic addition is about
117 mm, before captions, spacing and float placement. This does not predict the
final document page count.

## Provenance and exact scope

### Native pair 6109

The original raw source RGB archive was not available among the local figure
inputs. The five existing PDF raster objects (three 143×143 displays, a 120×120
difference display and the 135×9 colour scale) are therefore preserved exactly,
with their two original target-cell frames. No new raw decoding or inferred
zoom is claimed. Decoded-raster SHA values are checked before and after the
layout change.

The rounded values 8.20 and 4.74 and equality of the other 179 inputs already
appear in the inherited introductory text. The new annotation explicitly
limits these displayed target values to the overlapping-window head; they are
not class scores. `pedagogy_inputs/figure1_annotations.json` records that
documentary source and its SHA at preparation.

### Three native witnesses

Only the selected historical rows are displayed. Their full small NPZ inputs
are retained under `pedagogy_inputs/` with their archived SHA records:

- Designed source: `phase7/math_real_bank_separation/native_image_pair.npz`
  and its certificate. The final classes 1/1 and three-tick gap are recorded
  historical results; the caption does not claim a decision switch.
- Source 573: row 5 of
  `phase5/pgd_tuning20/t0.0025_s0.25/witnesses.npz`, with the source pixels from
  `phase5/pilot20_panel.npz`. The exact audit records that the quartet is outside
  the excluded family. No exclusion of all constructions is inferred.
- Source 651: row 89 of
  `phase7/budgeted_exact_axis_paths35/cap_40000/source_651_frontiers.npz` and
  row 151 of `phase7/global_budget40000_source651/frontiers.npz` show the real
  before/after common completion. The plotting code checks the recorded source
  SSE, the bitwise equality of the common changes to A and B, unchanged A−B
  pixels and additional SSE 5,041. Classes are read from the archived exact
  audit, not recomputed.

All ten displayed native RGB arrays are embedded without resampling of their
stored pixels. Their decoded RGB hashes are rechecked in the completed PDF.
Difference displays use the maximum absolute native RGB-channel difference
and explicitly separate scales, 0–2 and 0–36.

### Frozen confirmation

All three coverage stacks and all eleven selected chain/source cost records
are required to equal `native_figures_original_receipt.json`. The CSV and JSON
input hashes also equal that historical receipt. No new inferential statistic
is computed. The plot now labels the right panel as pixel distortion and
explicitly distinguishes SSE from running time. Absence of a six-site point
remains absence in the recorded finite portfolio.

### Method schematic

This is a vector explanatory diagram, not a result or new algorithm. The
highlighted exact projection is conditional on the fixed family and integer
sum/parity constraints. It is followed by finite integer pursuit, common
completion and validation. The separate exact quartet-placement branch is
not misleadingly appended to this coupled constructor. A source-level
impossibility is never inferred from exhaustion or a family exclusion.

## Reproduction

The two new scripts are in `sources/reproduce/`:

```bash
python reproduce/prepare_pedagogical_figure_inputs.py \
  --evidence-zip /path/to/PR_Realisation_Native_Code_et_Certificats.zip
python reproduce/make_pedagogical_figures.py
```

The first command is unnecessary when the supplied `pedagogy_inputs/` is
present. It copies only the required small evidence files, verifies their
historical hashes and refuses to replace different bytes. The drawing command
locates the installed Times New Roman regular and bold files with fontconfig;
`--font-dir` is an explicit alternative. No font files are redistributed.
Dependencies: NumPy, Matplotlib, Pillow, PyMuPDF and ReportLab.

`pedagogical_figure_receipt.json` records hashes, dimensions, fonts, raster
parity and retained numerical records. `pedagogical_visual_review.json` records
the separate visual inspection of all four final renderings. PNG previews in
`pedagogy_render/` are presentation checks, not new evidence. Final placement and the 35-page principal have been checked in the complete
revision dossier; its `validation/` receipts record the page inspections.
