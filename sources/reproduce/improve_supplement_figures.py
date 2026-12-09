"""Improve the two inherited figure layouts without changing their evidence.

Figure_2 is drawn from the archived Cloth3 arrays and reference-rival CSV using
the original crop and colour-ramp functions. Figure_3 only rearranges existing
vector PDF panels. It does not evaluate a descriptor, classifier or margin.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
import reportlab
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
WIDTH = (210 - 2 * 23) * 72 / 25.4  # supplement's full text width, PDF points


def load_original():
    path = HERE / "original_sources/reproduce/figure_cloth3.py"
    spec = importlib.util.spec_from_file_location("archived_cloth3_figure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cloth3(evidence: Path, output: Path) -> dict:
    original = load_original()
    rival_csv = evidence / "verification/reference_results/fine_grid_rivals.csv"
    arrays = evidence / "jws_lumi/results/continuous/Cloth3_projected.npz"
    margins = original.read_margins(rival_csv)
    with np.load(arrays, allow_pickle=False) as data:
        a, b = data["a"], data["b"]
    if a.shape != (224, 224, 3) or b.shape != a.shape:
        raise ValueError("Unexpected archived Cloth3 image dimensions")
    crop = np.s_[64:160, 64:160]
    delta = (255 * (a[:, :, 0].astype(float) - b[:, :, 0]))[crop]
    limit = np.ceil(np.max(np.abs(delta)) * 10) / 10
    images = [np.rint(np.clip(im[crop], 0, 1) * 255).astype("uint8")
              for im in (a, b)]
    images.append(original.signed_colours(delta / limit))
    ramp = original.signed_colours(np.linspace(-1, 1, 256).reshape(1, -1))

    # Pixel-level equality to the four embedded historical images (including
    # the colour ramp); this tests presentation provenance, not a new model.
    old = fitz.open(HERE / "original_sources/figures/Figure_2.pdf")
    old_images = []
    for info in old[0].get_image_info(xrefs=True):
        pix = fitz.Pixmap(old, info["xref"])
        old_images.append(np.frombuffer(pix.samples, dtype=np.uint8)
                          .reshape(pix.height, pix.width, pix.n)[:, :, :3])
    assert len(old_images) == 4
    for actual, expected in zip([*images, ramp], old_images):
        assert np.array_equal(actual, expected), "Archived figure pixels differ"
    old_text = old[0].get_text()
    for pair in margins:
        for value in pair:
            assert f"{value * 10000:.3f}" in old_text

    fonts = Path(reportlab.__file__).resolve().parent / "fonts"
    pdfmetrics.registerFont(TTFont("SupplementSans", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("SupplementSansBold", str(fonts / "VeraBd.ttf")))
    c = canvas.Canvas(str(output), pagesize=(WIDTH, 310), invariant=1)
    c.setTitle("Drexel Cloth3: archived pixels and reference winner margins")
    c.setAuthor("Oussama Zeglazi and Mohammed Rziza")
    dark, muted = colors.HexColor("#183649"), colors.HexColor("#435B66")
    observed, uniform = colors.HexColor("#B4C7D0"), colors.HexColor("#15675F")
    xs, size, base = [14, 166, 318], 133, 158
    c.setFillColor(dark)
    c.setFont("SupplementSansBold", 10)
    for x, title, rgb in zip(xs,
                            ("A  Predicted Cloth3", "B  Predicted Carpet2",
                             "C  Red difference"), images):
        c.drawString(x, 298, title)
        c.drawImage(ImageReader(Image.fromarray(rgb)), x, base, size, size)
    c.drawImage(ImageReader(Image.fromarray(ramp)), xs[2], 146, size, 5)
    c.setFont("SupplementSans", 9.5)
    for x, label in ((318, f"−{limit:g}"), (384.5, "0"), (451, f"+{limit:g}")):
        c.drawCentredString(x, 134, label)

    c.setFont("SupplementSansBold", 10)
    c.drawString(14, 115, "D  Winner margins")
    c.setFont("SupplementSans", 9.5)
    c.setFillColor(muted)
    c.drawString(131, 115, "(units of 0.0001)")
    for x, colour, label in ((278, observed, "Observed"),
                             (365, uniform, "Uniform bound")):
        c.setFillColor(colour)
        c.rect(x, 115, 8, 6, stroke=0, fill=1)
        c.setFillColor(muted)
        c.drawString(x + 12, 114, label)
    x0, x1, y0, scale = 68, 450, 28, 35
    for tick in (0, 1, 2):
        y = y0 + scale * tick
        c.setStrokeColor(colors.HexColor("#B8C6CA") if not tick
                         else colors.HexColor("#DFE6E7"))
        c.setLineWidth(0.5)
        c.line(x0, y, x1, y)
        c.setFillColor(muted)
        c.setFont("SupplementSans", 9.5)
        c.drawRightString(x0 - 6, y - 3.2, str(tick))
    for center, title, values in zip((170, 348), ("Cloth3", "Carpet2"), margins):
        for offset, colour, value in zip((-20, 20), (observed, uniform), values):
            height = value * 10000 * scale
            c.setFillColor(colour)
            c.rect(center + offset - 9, y0, 18, height, stroke=0, fill=1)
            c.setFillColor(dark)
            c.setFont("SupplementSans", 9.5)
            c.drawCentredString(center + offset, y0 + height + 3,
                               f"{value * 10000:.3f}")
        c.setFont("SupplementSans", 9.5)
        c.drawCentredString(center, y0 - 13, title)
    c.showPage()
    c.save()
    return {"archived_image_arrays_identical": True,
            "displayed_margins_unchanged": True, "margins": margins,
            "colour_limit": float(limit)}


def cotton(output: Path) -> dict:
    source = HERE / "original_sources/figures/Figure_3.pdf"
    old = fitz.open(source)
    document = fitz.open()
    page = document.new_page(width=460, height=397)
    # Original text, vector curves, ticks and embedded raster pixels are kept.
    # Each source panel is only uniformly scaled and translated.
    clips = (fitz.Rect(0, 0, 126, 151),
             fitz.Rect(158, 0, 284, 151),
             fitz.Rect(286, 0, old[0].rect.width, old[0].rect.height))
    photo_scale, plot_scale = 1.14, 1.22
    widths = [clips[0].width * photo_scale, clips[1].width * photo_scale]
    gap = 30
    start = (460 - sum(widths) - gap) / 2
    positions = [
        fitz.Rect(start, 0, start + widths[0], clips[0].height * photo_scale),
        fitz.Rect(start + widths[0] + gap, 0,
                  start + sum(widths) + gap, clips[1].height * photo_scale),
    ]
    plot_w, plot_h = clips[2].width * plot_scale, clips[2].height * plot_scale
    positions.append(fitz.Rect((460 - plot_w) / 2, 184,
                               (460 + plot_w) / 2, 184 + plot_h))
    for target, clip in zip(positions, clips):
        page.show_pdf_page(target, old, 0, clip=clip)
    document.set_metadata({"title": "KTH cotton: unchanged archived panels in two rows",
                           "author": "Oussama Zeglazi and Mohammed Rziza",
                           "subject": "Layout-only vector-panel rearrangement"})
    document.save(output, garbage=4, deflate=True)
    return {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "operation": "uniformly scaled and translated existing PDF panels",
            "photo_scale": photo_scale, "plot_scale": plot_scale,
            "minimum_visible_font_at_supplement_width_pt":
                min(8 * photo_scale, 7.6 * plot_scale) * (.98 * WIDTH / 460)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path,
                        required=True, help="Unpacked historical evidence directory")
    parser.add_argument("--output", type=Path,
                        default=HERE.parent / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Cloth3:", cloth3(args.evidence, args.output / "Figure_2.pdf"))
    print("Cotton:", cotton(args.output / "Figure_3.pdf"))


if __name__ == "__main__":
    main()
