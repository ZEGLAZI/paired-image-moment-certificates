"""Reproduce the published Cloth3 crops and reference margins from S1 and S2."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import reportlab
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


def read_margins(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["panel"] == "Drexel" and r["pair"] == "Cloth3_projected"]
    result = []
    for side, winner in (("a", "Cloth3"), ("b", "Carpet2")):
        branch = [r for r in rows if r["side"] == side]
        if (len(branch) != 19 or len({r["rival"] for r in branch}) != 19
                or any(r["winner"] != winner or r["rival"] == winner for r in branch)):
            raise ValueError(f"Incomplete or inconsistent rival data for {side}")
        result.append((min(float(r["observed"]) for r in branch),
                       min(float(r["bound"]) for r in branch)))
    return result


def signed_colours(values):
    ramp = np.array([[14, 53, 105], [82, 145, 190], [247, 247, 247],
                     [209, 113, 90], [129, 25, 49]], dtype=float)
    stops = np.linspace(-1, 1, len(ramp))
    channels = [np.interp(values, stops, channel) for channel in ramp.T]
    return np.rint(np.stack(channels, axis=-1)).astype("uint8")


def draw(a, b, margins, output):
    fonts = Path(reportlab.__file__).resolve().parent / "fonts"
    pdfmetrics.registerFont(TTFont("FigureSans", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("FigureSansBold", str(fonts / "VeraBd.ttf")))
    c = canvas.Canvas(str(output), pagesize=(532, 152), invariant=1)
    c.setTitle("Drexel Cloth3 image pair and reference winner margins")
    c.setAuthor("Oussama Zeglazi and Mohammed Rziza")
    dark, muted = colors.HexColor("#183649"), colors.HexColor("#435B66")
    observed, uniform = colors.HexColor("#B4C7D0"), colors.HexColor("#15675F")
    x_crops, size, base = [5, 116, 227], 99, 32
    c.setFillColor(dark)
    c.setFont("FigureSansBold", 8.6)
    for x, title in zip([*x_crops,351], ("A  Predicted Cloth3", "B  Predicted Carpet2",
                                         "C  Red difference", "D  Winner margins")):
        c.drawString(x, 138, title)
    crop = np.s_[64:160,64:160]
    delta = (255 * (a[:,:,0].astype(float) - b[:,:,0]))[crop]
    limit = np.ceil(np.max(np.abs(delta)) * 10) / 10
    colour_crops = [np.rint(np.clip(im[crop], 0, 1) * 255).astype("uint8") for im in (a, b)]
    for x, rgb in zip(x_crops, [*colour_crops,signed_colours(delta / limit)]):
        c.drawImage(ImageReader(Image.fromarray(rgb)), x, base, size, size)
    ramp = signed_colours(np.linspace(-1, 1, 256).reshape(1,-1))
    c.drawImage(ImageReader(Image.fromarray(ramp)), x_crops[2], 22, size, 4)
    c.setFont("FigureSans", 7.6)
    for x, label in ((227, f"−{limit:g}"), (276.5, "0"), (326, f"+{limit:g}")):
        c.drawCentredString(x, 12, label)
    c.setFont("FigureSans", 7.0)
    c.setFillColor(muted)
    c.drawString(351, 125, "Margin in units of 10")
    c.setFont("FigureSans", 5.5)
    c.drawString(351 + pdfmetrics.stringWidth("Margin in units of 10","FigureSans",7), 128, "−4")
    x0, x1, y0, scale = 374, 525, 36, 39
    for tick in (0, 1, 2):
        y = y0 + scale*tick
        c.setStrokeColor(colors.HexColor("#B8C6CA") if not tick else colors.HexColor("#DFE6E7"))
        c.setLineWidth(0.5)
        c.line(x0, y, x1, y)
        c.setFillColor(muted)
        c.setFont("FigureSans", 7.5)
        c.drawRightString(x0 - 4, y - 2.5, str(tick))
    for center, title, values in zip((412, 488), ("Cloth3", "Carpet2"), margins):
        for offset, colour, value in zip((-10,10),(observed, uniform),values):
            height = value * 10000 * scale
            c.setFillColor(colour)
            c.rect(center + offset - 6, y0, 12, height, stroke=0, fill=1)
            c.setFillColor(dark)
            c.setFont("FigureSans", 7)
            c.drawCentredString(center + offset, y0 + height + 3, f"{value * 10000:.3f}")
        c.setFont("FigureSans", 8)
        c.drawCentredString(center, y0 - 11, title)
    for x, colour, label in ((380,observed,"Observed"),(450,uniform,"Uniform bound")):
        c.setFillColor(colour)
        c.rect(x, 9.5, 7, 5, stroke=0, fill=1)
        c.setFillColor(muted)
        c.setFont("FigureSans", 7.2)
        c.drawString(x+10,9,label)
    c.showPage()
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path,help="Common extraction directory of S1 and S2.")
    parser.add_argument("--reference",type=Path,help="Alternative reference_replay output directory.")
    parser.add_argument("--output",type=Path,default=Path("figures/Figure_2.pdf"))
    args = parser.parse_args()
    folder = args.reference or args.evidence / "verification/reference_results"
    margins = read_margins(folder / "fine_grid_rivals.csv")
    with np.load(args.evidence / "jws_lumi/results/continuous/Cloth3_projected.npz",allow_pickle=False) as data:
        a, b = data["a"], data["b"]
    if a.shape != (224,224,3) or b.shape != a.shape:
        raise ValueError("Expected the archived full-resolution RGB arrays")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    draw(a,b,margins,args.output)


if __name__ == "__main__":
    main()
