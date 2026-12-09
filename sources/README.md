# Manuscript and supplementary sources

**Moment-Preserving Image Interventions: Exact Realization and Decision Certificates**

Oussama Zeglazi and Mohammed Rziza

These sources produce the manuscript (35 pages, five tables and four figures) and its separately paginated supplement (65 pages, seventeen tables and eight figures). The PDFs are available in [`paper/`](../paper/).

## Contents

- `main.tex`, `sections/`, `references_main.tex`: manuscript.
- `supplement.tex`, `supplement_parts/`, `references_supplement.tex`: supplementary proofs, protocols and results.
- `figures/`: vector figures and the small inputs needed to redraw the presentation assets.
- `submission_files/Figure_captions.md` and `.tex`: numbered figure captions.
- `build.py`: compilation and cross-document reference resolution.
- `MANIFEST_SHA256.txt`: source-file integrity manifest.

Experimental code and records are indexed by the [reproduction guide](../docs/REPRODUCING.md) and [table-to-code map](../reproduce/PR_TABLE_MAP.md). They are separate from these document sources and are not needed for compilation.

## Compile

The manuscript uses **Times New Roman**, with Latin Modern/AMS mathematical fonts. Install Times New Roman locally; its font binaries are not distributed. Use a configured XeLaTeX installation containing the required standard LaTeX packages:

```sh
cd sources
XELATEX=xelatex python build.py
```

A Tectonic installation with the required resources already cached can instead run `python build.py` from this directory. Tectonic uses `--only-cached --untrusted`; missing TeX resources must be installed before compilation. The bundled text/font/caption dependencies and their origins are recorded in [the TeX dependency receipt](validation/TEX_DEPENDENCY_RECEIPT.json).

The build alternates manuscript and supplement compilation to resolve their references. It stops on unresolved references, duplicate labels or overfull boxes. Its outputs are `PR_Consolidated_Manuscript.pdf` and `PR_Consolidated_Supplement.pdf`. Keep both filenames and place the PDFs in the same folder so that the cross-document links continue to work.

The manuscript uses one column, 10-point text, double spacing and A4 paper. The supplement has its own compact layout and S-prefixed numbering. [The format record](validation/PR_FORMAT_COMPLIANCE.json) describes the distributed documents.

## Figures

The [figure guide](figures/PEDAGOGICAL_ASSETS_README.md) describes the archived inputs and native-pixel checks. From `sources/`, the following command redraws the main presentation assets from the included small inputs:

```sh
python -m pip install -r reproduce/requirements-figures.txt
python reproduce/make_pedagogical_figures.py
```

This command makes no model calls. Figure 1 preserves the inherited native-image raster objects; the guide identifies their provenance. The PDF figures used to build the distributed manuscript are already included.
