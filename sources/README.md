# Pattern Recognition manuscript sources

**Title:** Moment-Preserving Image Interventions: Exact Realization and Decision Certificates

**Authors:** Oussama Zeglazi and Mohammed Rziza

**Preparation date:** 9 December 2026.

These editable sources produce the manuscript and its separately paginated supplementary material. The manuscript contains five tables and four figures. The supplement contains the full realization proofs, construction protocols, historical controls, natural-context protocol, further summary results and reproduction instructions.

## Contents

- `main.tex`, `sections/`, `references_main.tex`: manuscript.
- `supplement.tex`, `supplement_parts/`, `references_supplement.tex`: supplementary material, with S-prefixed numbering.
- `figures/`: vector figures, with native image pixels embedded where required.
- `submission_files/`: separate figure captions.
- `build.py`: compilation and cross-document reference resolution. It does not execute experiments or query a model.
- `MANIFEST_SHA256.txt`: integrity manifest of this source delivery.

## Experimental code and records

The public repository is <https://github.com/ZEGLAZI/paired-image-moment-certificates>. Its `docs/REPRODUCING.md` guide maps the current manuscript and supplementary numbering to the historical S1–S8 packages and the additional native, completion, context and continuation studies. The repository provides package acquisition, dependency and replay instructions. Supplementary Section S13 distinguishes table reconstruction, arithmetic certificate checks, pixel replay and fresh model inference.

Experimental inputs are separate from these manuscript sources and are not needed for document compilation. Original datasets and pretrained checkpoints retain their respective provider terms and citations.

## Typography

The main article uses one column, 10-point Times New Roman body and tables, double spacing, 8-point captions and footnotes, a 14-point title, A4 paper, and top/right/bottom/left margins of 43/48/43/48 mm. Standard Latin Modern/AMS fonts supply mathematical symbols. Times New Roman must be installed locally; its font binaries are **not distributed in this source package**.

The supplement retains its separate compact layout and S-prefixed numbering. Its pagination is independent of the manuscript. These files do not assert an editorial decision about how supplementary material is treated under a journal page limit.

## Compile

With a configured XeLaTeX installation containing the standard LaTeX packages and Latin Modern/AMS mathematics:

```bash
XELATEX=xelatex python build.py
```

Alternatively, a prepared Tectonic installation with the required resources already cached can run:

```bash
python build.py
```

Tectonic is invoked with `--only-cached --untrusted`; compilation does not fetch remote dependencies. Install missing standard TeX resources separately or use the configured XeLaTeX command above. The supplied `.clo/.sty/.sto/.cfg` dependencies pin the text/font/caption setup; their versions and origins are recorded in `validation/TEX_DEPENDENCY_RECEIPT.json`.

The script alternates article and supplement compilation to resolve cross-document references. Its outputs are `PR_Revised_Manuscript.pdf` and `PR_Revised_Supplement.pdf`. Keep those names and place both files in the same folder to preserve cross-document PDF links. The script stops on unresolved references, duplicate labels or overfull boxes.

## Figure reconstruction

The four main figures are provided as vector PDFs. `figures/PEDAGOGICAL_ASSETS_README.md` records their archived inputs and native-pixel checks. With the included small `figures/pedagogy_inputs/` files, `python reproduce/make_pedagogical_figures.py` redraws the presentation assets without running a model. Figure 1 preserves the inherited raster objects; it does not reconstruct an unavailable raw source array. Current, numbered captions are in `submission_files/Figure_captions.md` and `.tex`.

## Scientific scope

The finalization aligns Algorithm 1 with the frozen reference and documents public reproducibility access. It changes no mathematical claim, frozen experimental criterion, source selection, class outcome or recorded computational time. A reconstructed table is not a new experiment; verification receipts identify which arithmetic, pixel or model operations were actually executed.

The public source tree excludes submission correspondence and administrative documents. It contains all manuscript and supplement build inputs.
