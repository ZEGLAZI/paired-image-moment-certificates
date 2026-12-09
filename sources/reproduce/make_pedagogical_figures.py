"""Compact, presentation-only figures from archived evidence.

Run prepare_pedagogical_figure_inputs.py once from the native archive. This
script thereafter needs only the supplied small inputs and an installed Times
New Roman font. No model, descriptor, optimization or inference is imported.
The diagrams are vector drawings; witness photographs retain native uint8
pixels. Figure 1 instead preserves its inherited PDF raster objects exactly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent
MM = 72 / 25.4
WIDTH = 114 * MM
INK, MUTED = "#26343c", "#52616a"
TEAL, AMBER, GREY, PALE = "#007d86", "#bf692e", "#71848e", "#edf1f3"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def font_paths(directory: Path | None) -> dict:
    result = {}
    for role, filename, style in [("regular", "Times.TTF", "Regular"),
                                  ("bold", "Timesbd.TTF", "Bold")]:
        if directory:
            path = directory / filename
        else:
            proc = subprocess.run(["fc-match", "--format=%{file}",
                                   f"Times New Roman:style={style}"],
                                  capture_output=True, text=True, check=True)
            path = Path(proc.stdout.strip())
        path = path.resolve(strict=True)
        font = FT2Font(str(path))
        assert font.family_name == "Times New Roman", "No silent font substitution"
        assert ("bold" in font.style_name.lower()) == (role == "bold")
        result[role] = {"path": str(path), "sha256": sha(path),
                        "family": font.family_name, "style": font.style_name}
        font_manager.fontManager.addfont(str(path))
        pdfmetrics.registerFont(TTFont("PedaBold" if role == "bold" else "Peda",
                                     str(path)))
    return result


def checked_inputs(inputs: Path) -> dict:
    manifest = json.loads((inputs / "input_manifest.json").read_text())
    assert manifest["status"] == "PASS_ARCHIVED_PRESENTATION_INPUTS"
    for relative, row in manifest["files"].items():
        path = (inputs / relative).resolve(strict=True)
        assert path.is_relative_to(inputs.resolve())
        assert sha(path) == row["sha256"] and path.stat().st_size == row["bytes"]
    return manifest


def raster_signatures(document) -> list:
    rows = []
    for item in document[0].get_image_info(xrefs=True):
        pix = fitz.Pixmap(document, item["xref"])
        rows.append({"width": pix.width, "height": pix.height,
                     "channels": pix.n,
                     "decoded_sha256": hashlib.sha256(pix.samples).hexdigest()})
    return sorted(rows, key=lambda x: (x["width"], x["height"], x["decoded_sha256"]))


def native_overview(inputs: Path, output: Path, fonts: dict) -> dict:
    source = fitz.open(inputs / "Figure_1_inherited.pdf")
    original = source[0]
    items = original.get_image_info(xrefs=True)
    assert len(items) == 5
    signatures = raster_signatures(source)
    target_doc = fitz.open()
    page = target_doc.new_page(width=WIDTH, height=46 * MM)
    page.insert_font(fontname="TNR", fontfile=fonts["regular"]["path"])
    page.insert_font(fontname="TNRB", fontfile=fonts["bold"]["path"])
    font = fitz.Font(fontfile=fonts["regular"]["path"])
    bold = fitz.Font(fontfile=fonts["bold"]["path"])

    def center(text, x, y, size=8.5, is_bold=False):
        f = bold if is_bold else font
        page.insert_text((x-f.text_length(text, fontsize=size)/2, y), text,
                         fontname="TNRB" if is_bold else "TNR", fontsize=size,
                         color=(.149, .204, .235))

    rectangles = []
    for i, title in enumerate(["Source", "A: bird", "B: deer", "Max RGB difference"]):
        left = (2 + 28.5 * i) * MM
        rect = fitz.Rect(left, 5*MM, left+24.5*MM, 29.5*MM)
        rectangles.append(rect)
        page.insert_image(rect, stream=source.extract_image(items[i]["xref"])["image"],
                          keep_proportion=False)
        page.draw_rect(rect, color=(.8, .8157, .8196), width=.35)
        center(title, (rect.x0+rect.x1)/2, 3.4*MM, size=8.5)
    # Carry over both inherited cell frames by their coordinates.
    frames = [d for d in original.get_drawings()
              if d["type"] == "s" and d.get("color")
              and abs(d["color"][0]-.4627451) < 1e-5]
    assert len(frames) == 2
    for frame in frames:
        r = fitz.Rect(frame["rect"])
        candidates = [i for i in range(4) if fitz.Rect(items[i]["bbox"]).contains(r)]
        assert len(candidates) == 1
        i = candidates[0]
        old, new = fitz.Rect(items[i]["bbox"]), rectangles[i]
        def x(v): return new.x0+(v-old.x0)*new.width/old.width
        def y(v): return new.y0+(v-old.y0)*new.height/old.height
        page.draw_rect(fitz.Rect(x(r.x0), y(r.y0), x(r.x1), y(r.y1)),
                       color=frame["color"], width=.8)
    bar = fitz.Rect(rectangles[3].x0, 30.6*MM, rectangles[3].x1, 31.9*MM)
    page.insert_image(bar, stream=source.extract_image(items[4]["xref"])["image"],
                      keep_proportion=False)
    page.draw_rect(bar, color=(0, 0, 0), width=.4)
    for x_value, label in [(bar.x0, "0"), (bar.x1, "36")]:
        center(label, x_value, 35.1*MM, size=8.2)
    for i, label in [(1, "Target statistic: 8.20"), (2, "Target statistic: 4.74")]:
        center(label, (rectangles[i].x0+rectangles[i].x1)/2, 34.8*MM,
               size=8.1, is_bold=True)
    center("Shown targets: overlapping head; 179 other inputs identical.",
           WIDTH/2, 42*MM, size=8.7)
    target_doc.set_metadata({"title": "Native intervention: archived image displays and target statistics",
                             "creator": "Presentation-only, inherited rasters preserved"})
    path = output / "native_intervention_overview.pdf"
    target_doc.save(path, garbage=4, deflate=True)
    target_doc.close()
    revised = fitz.open(path)
    assert raster_signatures(revised) == signatures
    revised.close()
    source.close()
    return {"width_mm": 114, "height_mm": 46,
            "all_five_inherited_raster_objects_preserved": True,
            "raw_source_RGB_not_reconstructed": True,
            "target_values_scope": "overlapping-window head only",
            "target_display_values": ["8.20", "4.74"],
            "equal_other_inputs": 179, "raster_signatures": signatures}


def text(c, x, top_y, value, height, size=8.2, bold=False,
         align="left", colour=INK):
    c.setFont("PedaBold" if bold else "Peda", size)
    c.setFillColor(colors.HexColor(colour))
    method = {"left": c.drawString, "center": c.drawCentredString,
              "right": c.drawRightString}[align]
    method(x, height-top_y, value)


def arrow(c, start, end, height, colour=MUTED):
    x0, y0 = start[0], height-start[1]
    x1, y1 = end[0], height-end[1]
    c.setStrokeColor(colors.HexColor(colour)); c.setFillColor(colors.HexColor(colour))
    c.setLineWidth(.8); c.line(x0, y0, x1, y1)
    delta = np.array([x1-x0, y1-y0], dtype=float)
    delta /= np.linalg.norm(delta)
    cross = np.array([-delta[1], delta[0]])
    tip = np.array([x1, y1]); back = tip-4*delta
    path = c.beginPath(); path.moveTo(*tip)
    path.lineTo(*(back+1.6*cross)); path.lineTo(*(back-1.6*cross)); path.close()
    c.drawPath(path, stroke=0, fill=1)


def framework(output: Path) -> dict:
    height = 164
    c = canvas.Canvas(str(output / "construction_framework.pdf"),
                      pagesize=(WIDTH, height), invariant=1)
    c.setTitle("Coupled construction: finite search and exact conditional projection")
    text(c, WIDTH/2, 10, "Coupled construction: finite outer search", height,
         size=10, bold=True, align="center")
    width, box_h = 98, 43
    xs = [2, (WIDTH-width)/2, WIDTH-width-2]
    ys = [23, 85]
    boxes = [
        (0, 0, "Source and budgets", ["Fixed bank + classifier", "Choose a declared family"]),
        (1, 0, "Exact projection", ["Family + integer sum fixed", "Integer centre/axis parity"]),
        (2, 0, "Integer pursuit", ["Finite search budget", "Retain admissible paths"]),
        (2, 1, "Common completion", ["Same edits in A and B", "A - B unchanged"]),
        (1, 1, "Re-extract and certify", ["Encoded values + budgets", "All rivals; same domain"]),
        (0, 1, "Witness or unresolved", ["Keep validated positives", "No witness at budget end"]),
    ]
    for column, row, title, lines in boxes:
        x, y = xs[column], ys[row]
        exact = column == 1 and row == 0
        c.setFillColor(colors.HexColor("#e9f4f3" if exact else "#f4f6f7"))
        c.setStrokeColor(colors.HexColor(TEAL if exact else "#bac8ce"))
        c.setLineWidth(.8 if exact else .5)
        c.roundRect(x, height-y-box_h, width, box_h, 3, stroke=1, fill=1)
        text(c, x+width/2, y+11.5, title, height, size=8.2,
             bold=True, align="center")
        for i, line in enumerate(lines):
            assert pdfmetrics.stringWidth(line, "Peda", 8.0) <= width-5, line
            text(c, x+width/2, y+24+i*10, line, height, size=8.0, align="center")
    mid_top, mid_bottom = ys[0]+box_h/2, ys[1]+box_h/2
    arrow(c, (xs[0]+width, mid_top), (xs[1], mid_top), height)
    arrow(c, (xs[1]+width, mid_top), (xs[2], mid_top), height)
    arrow(c, (xs[2]+width/2, ys[0]+box_h), (xs[2]+width/2, ys[1]), height)
    arrow(c, (xs[2], mid_bottom), (xs[1]+width, mid_bottom), height)
    arrow(c, (xs[1], mid_bottom), (xs[0]+width, mid_bottom), height)
    text(c, WIDTH/2, 145,
         "Exact minimax distortion within each fixed family.",
         height, size=8.3, align="center")
    text(c, WIDTH/2, 157,
         "Budget exclusions apply to the selected family.",
         height, size=8.3, align="center")
    c.showPage(); c.save()
    return {"width_mm": 114, "height_mm": height/MM,
            "kind": "vector schematic, no measured data",
            "scope": "Coupled constructor; exact quartet placement is a separate branch",
            "minimum_font_pt": 8.0}


def draw_pixels(c, array, x, top_y, size, height, cell=None):
    assert array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3
    c.drawImage(ImageReader(Image.fromarray(array)), x, height-top_y-size,
                width=size, height=size, mask="auto")
    if cell is not None:
        cy, cx = divmod(int(cell), 2)
        c.setLineWidth(.6); c.setStrokeColor(colors.HexColor("#12a9a0"))
        c.rect(x+cx*size/2, height-top_y-(cy+1)*size/2,
               size/2, size/2, fill=0, stroke=1)


def native_cases(inputs: Path) -> tuple[dict, list, dict]:
    audit = json.loads((inputs / "phase7/math_real_witness_audit.json").read_text())
    certificate = json.loads((inputs / "phase7/math_real_bank_separation/certificate.json").read_text())
    synthetic = load_npz(inputs / "phase7/math_real_bank_separation/native_image_pair.npz")
    panel = load_npz(inputs / "phase5/pilot20_panel.npz")
    source_index = {int(source): i for i, source in enumerate(panel["source"])}
    cases = []
    for row in sorted(audit["cases"], key=lambda x: x["source"]):
        archive = inputs / row["archive"]
        assert sha(archive) == row["archive_sha256"]
        raw = load_npz(archive)
        a, b = raw["a"][row["row"]], raw["b"][row["row"]]
        source = panel["rgb"][source_index[row["source"]]]
        cost = [int(np.square(x.astype(np.int64)-source).sum()) for x in [a, b]]
        pair = int(np.square(a.astype(np.int64)-b.astype(np.int64)).sum())
        assert cost == row["source_sse"] and pair == row["pair_sse"]
        item = {"record": row, "source": source, "a": a, "b": b}
        if row["source"] == 651:
            lineage = row["lineage"]
            path = inputs / lineage["parent_archive"]
            assert sha(path) == lineage["parent_archive_sha256"]
            parent = load_npz(path)
            a0, b0 = parent["a"][lineage["parent_row"]], parent["b"][lineage["parent_row"]]
            da = a.astype(np.int64)-a0.astype(np.int64)
            db = b.astype(np.int64)-b0.astype(np.int64)
            assert np.array_equal(da, db), "Completion must be common to both branches"
            assert np.array_equal(a.astype(np.int64)-b, a0.astype(np.int64)-b0)
            assert int(np.square(da).sum()) == lineage["common_completion_added_source_sse"] == 5041
            assert [int(np.square(x.astype(np.int64)-source).sum()) for x in [a0,b0]] == lineage["parent_source_costs"]
            assert lineage["parent_winners"] == [1, 1] and row["robust_winners"] == [9, 0]
            item.update(a0=a0, b0=b0)
        cases.append(item)
    assert certificate["frozen_affine_predictions"] == [1, 1]
    assert certificate["actual_deployed_tick_gap"] == 3
    assert [int(np.square(synthetic[k].astype(np.int64)-synthetic["source"]).sum())
            for k in ["a", "b"]] == certificate["source_costs"] == [32,32]
    return synthetic, cases, certificate


def construction_witnesses(inputs: Path, output: Path) -> dict:
    synthetic, cases, certificate = native_cases(inputs)
    c573 = next(x for x in cases if x["record"]["source"] == 573)
    c651 = next(x for x in cases if x["record"]["source"] == 651)
    height, size = 194, 45
    c = canvas.Canvas(str(output / "construction_witnesses.pdf"),
                      pagesize=(WIDTH, height), invariant=1)
    c.setTitle("Three archived witnesses: realized statistics, family exclusion and common context")
    columns = [1.5, (WIDTH-101)/2, WIDTH-102.5]
    titles = ["(a) Statistic realized", "(b) Restricted family", "(c) Common completion"]
    receipt = []
    for i, x in enumerate(columns):
        center = x+50.5
        text(c, center, 11, titles[i], height, size=8.8, bold=True, align="center")
        if i < 2:
            item = synthetic if i == 0 else c573
            cell = None if i == 0 else 0
            diff = np.max(np.abs(item["a"].astype(np.int16)-item["b"].astype(np.int16)), axis=-1)
            maximum = int(diff.max())
            heat = np.rint(plt.get_cmap("magma")(diff/maximum)[:, :, :3]*255).astype(np.uint8)
            row1 = [item["source"], heat]
            row1_labels = ["Designed" if i == 0 else "Source 573", "RGB diff."]
            row2 = [item["a"], item["b"]]
            row2_labels = ["A: class 1", "B: class 1"] if i == 0 else ["A: ship", "B: cat"]
            for j in range(2):
                xx = x+4+51*j
                text(c, xx+size/2, 26, row1_labels[j], height,
                     size=8, align="center")
                draw_pixels(c, row1[j], xx, 31, size, height, cell=cell)
                text(c, xx+size/2, 98, row2_labels[j], height,
                     size=8, align="center")
                draw_pixels(c, row2[j], xx, 103, size, height, cell=cell)
            ramp = np.rint(plt.get_cmap("magma")(np.linspace(0,1,128))[:, :3]*255).astype(np.uint8)[None]
            c.drawImage(ImageReader(Image.fromarray(ramp)), x+55, height-80.5,
                        width=size, height=2.5)
            text(c, x+55, 89.5, "0", height, size=8)
            text(c, x+100, 89.5, str(maximum), height, size=8, align="right")
            notes = (["Target gap: 3 ticks", "SSE: 32 per branch", "Same class: 1 / 1"] if i == 0 else
                     ["4-site witness outside family", "SSE: 15,742 / 16,070", "ship / cat certified"])
            receipt.append({"panel": i, "source_id": "constructed" if i == 0 else 573,
                            "source_rgb_sha256": digest_array(item["source"]),
                            "a_rgb_sha256": digest_array(item["a"]),
                            "b_rgb_sha256": digest_array(item["b"]),
                            "difference_max_native_RGB": maximum})
        else:
            for j in range(2):
                xx = x+4+51*j
                text(c, xx+size/2, 26, ["Before A: 1", "Before B: 1"][j],
                     height, size=8, align="center")
                draw_pixels(c, c651[["a0", "b0"][j]], xx, 31, size, height, cell=2)
                text(c, xx+size/2, 98, ["A: truck", "B: airplane"][j],
                     height, size=8, align="center")
                draw_pixels(c, c651[["a", "b"][j]], xx, 103, size, height, cell=2)
            text(c, center, 88, "Source 651: common edits", height, size=8, align="center")
            notes = ["Common SSE: +5,041 each", "A - B unchanged", "truck / airplane certified"]
            receipt.append({"panel": i, "source_id": 651,
                            **{key+"_rgb_sha256": digest_array(c651[key]) for key in ["a0","b0","a","b"]},
                            "exact_common_edits_verified": True,
                            "pre_post_difference_identical": True,
                            "common_edit_SSE": 5041})
        for line, note in enumerate(notes):
            assert pdfmetrics.stringWidth(note, "Peda", 8.2) <= 102, note
            text(c, center, 162+11*line, note, height, size=8.2, align="center")
    for xx in [(columns[0]+101+columns[1])/2, (columns[1]+101+columns[2])/2]:
        c.setStrokeColor(colors.HexColor("#d2dadd")); c.setLineWidth(.4)
        c.line(xx, 6, xx, height-18)
    c.showPage(); c.save()
    # All raw photo objects embedded in the PDF retain their array pixels.
    d = fitz.open(output / "construction_witnesses.pdf")
    embedded = {row["decoded_sha256"] for row in raster_signatures(d)}
    expected_arrays = [synthetic[k] for k in ["source","a","b"]]
    expected_arrays += [c573[k] for k in ["source","a","b"]]
    expected_arrays += [c651[k] for k in ["a0","b0","a","b"]]
    assert all(digest_array(a) in embedded for a in expected_arrays)
    d.close()
    return {"width_mm": 114, "height_mm": height/MM,
            "all_ten_native_image_arrays_preserved": True,
            "predictions_read_from_archived_audit_not_recomputed": True,
            "minimum_font_pt": 8, "panels": receipt}


def frozen_validation(inputs: Path, output: Path) -> dict:
    root = inputs / "phase7/fresh_validation/analysis"
    result = json.loads((root / "results_summary.json").read_text())
    receipt = json.loads((inputs / "native_figures_original_receipt.json").read_text())
    with (root / "coverage_by_source.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    subset = set(result["paired_secondary20"]["source_ids"])
    subset_rows = [r for r in records if r["bank"] == "original" and int(r["source"]) in subset]
    assert len(subset_rows) == 20
    low = sum(r["extension_added"] == "1" and bool(r["extension_min_source_sse_at_most6"])
              for r in subset_rows)
    paired = result["paired_secondary20"]["endpoints"]
    stacks = []
    for bank in ["original", "analytic"]:
        row = result["banks"][bank]; count = row["counts"]
        stacks.append([count["baseline_union"], count["extension_added_at_most6"],
                       count["extension_added_above6_only"], row["denominator_sources"]-count["combined"]])
    stacks.insert(1, [paired["baseline_union"]["original"], low,
                      paired["extension_added"]["original"]-low,
                      20-paired["combined"]["original"]])
    selected = [r for r in records if r["extension_added"] == "1"]
    assert stacks == receipt["frozen_validation"]["coverage_stacks"]
    assert selected == receipt["frozen_validation"]["added_source_cost_records"]
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(114/25.4, 100/25.4))
    grid = fig.add_gridspec(1, 2, left=.115, right=.985, bottom=.36, top=.86,
                            width_ratios=[1, 1.28], wspace=.55)
    palette = [GREY, TEAL, AMBER, PALE]
    ax = fig.add_subplot(grid[0, 0])
    for i, (counts, n) in enumerate(zip(stacks, [50,20,20])):
        bottom = 0
        for j, count in enumerate(counts):
            value = 100*count/n
            ax.bar(i, value, bottom=bottom, color=palette[j], width=.65,
                   edgecolor="white", linewidth=.5)
            if count:
                ax.text(i, bottom+value/2, str(count), ha="center", va="center",
                        color=INK if j in [2,3] else "white", fontsize=8.2, weight="bold")
            bottom += value
        ax.text(i, 103.5, f"{n-counts[-1]}/{n}", ha="center", weight="bold", fontsize=8.6)
    ax.set(ylim=(0,113), yticks=[0,25,50,75,100], xlim=(-.55,2.55))
    ax.set_xticks([0,1,2], ["Original\n50 images", "Original\nsame 20", "Analytic\nsame 20"])
    ax.tick_params(axis="x", labelsize=8, length=0, pad=2)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("Sources with a certificate (%)", fontsize=8.3)
    ax.set_title("(a) Frozen coverage", loc="left", fontsize=9.2, pad=25)
    ax = fig.add_subplot(grid[0,1])
    labels = []
    for i, row in enumerate(selected):
        small, large = row["extension_min_source_sse_at_most6"], row["extension_min_source_sse_above6"]
        labels.append(("O" if row["bank"] == "original" else "A")+" "+row["source"])
        if small and large:
            ax.plot([int(small)/1000,int(large)/1000],[i,i],color="#a6b5bc",lw=.8,zorder=1)
        if small: ax.scatter(int(small)/1000,i,s=20,color=TEAL,marker="o",zorder=3)
        if large: ax.scatter(int(large)/1000,i,s=20,color=AMBER,marker="s",zorder=3)
        if not small: ax.text(1,i,"no 6-site found",va="center",fontsize=8,color=MUTED)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis(); ax.set_xlim(0,69); ax.set_xticks([0,20,40,60])
    ax.tick_params(axis="y",labelsize=8,length=0,pad=2)
    ax.tick_params(axis="x",labelsize=8)
    ax.axvline(63.168,color="#6e7c84",linestyle="--",linewidth=.7)
    ax.set_xlabel("Best found worst-source SSE (×10³)",fontsize=8.1,labelpad=3)
    ax.grid(axis="x",alpha=.15)
    ax.set_title("(b) Pixel distortion",loc="left",fontsize=9.2,pad=25)
    ax.legend(handles=[Line2D([],[],linestyle="",marker="o",color=TEAL,label="6 sites"),
                       Line2D([],[],linestyle="",marker="s",color=AMBER,label=">6 sites")],
              loc="lower left",bbox_to_anchor=(-.05,1.01),ncols=2,frameon=False,
              fontsize=8,handletextpad=.2,columnspacing=.8)
    handles=[Patch(color=colour,label=label) for colour,label in zip(palette,
             ["Declared reference", "Added: 6-site witness", "Added: only >6 found", "Unresolved"])]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.08,.16),
               frameon=False,ncols=2,fontsize=8.2,handlelength=1,columnspacing=1.2,
               labelspacing=.5)
    for y, line in [(.114,"The 20-image panels use the same subset of the 50."),
                     (.073,"O/A: original/analytic bank. Dashed line: source SSE budget 63,168."),
                     (.032,"Pixel SSE measures image distortion, not elapsed time.")]:
        fig.text(.115,y,line,fontsize=8.2)
    fig.savefig(output / "frozen_validation_sse.pdf", metadata={
        "Title":"Frozen coverage and observed pixel distortion",
        "Creator":"Matplotlib; unchanged archived CSV/JSON",
        "CreationDate":None, "ModDate":None})
    plt.close(fig)
    return {"width_mm":114,"height_mm":100,
            "coverage_stacks_exactly_equal_historical_receipt":True,
            "all_eleven_source_cost_rows_exactly_equal_historical_receipt":True,
            "scope":"Observed portfolio costs; no runtime or global minimum claim",
            "coverage_stacks":stacks,"cost_rows":selected}


def inspect_pdf(path: Path, render: Path) -> dict:
    doc = fitz.open(path)
    assert len(doc) == 1
    page = doc[0]
    spans = [s for block in page.get_text("dict")["blocks"]
             for line in block.get("lines",[]) for s in line.get("spans",[]) if s["text"].strip()]
    outside = [s["text"] for s in spans if not (page.rect+(-.1,-.1,.1,.1)).contains(fitz.Rect(s["bbox"]))]
    assert not outside, (path.name,outside)
    assert all("\ufffd" not in s["text"] for s in spans)
    page.get_pixmap(matrix=fitz.Matrix(3,3)).save(render/(path.stem+".png"))
    row={"sha256":sha(path),"width_mm":page.rect.width/MM,
         "height_mm":page.rect.height/MM,"text_spans":len(spans),
         "minimum_font_pt":min(s["size"] for s in spans),
         "font_names":sorted({s["font"] for s in spans}),
         "text_bboxes_outside_page":outside}
    doc.close()
    return row


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=SOURCES/"figures/pedagogy_inputs")
    p.add_argument("--output",type=Path,default=SOURCES/"figures")
    p.add_argument("--font-dir",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=checked_inputs(args.inputs)
    fonts=font_paths(args.font_dir)
    results={"native_intervention_overview":native_overview(args.inputs,args.output,fonts),
             "construction_framework":framework(args.output),
             "construction_witnesses":construction_witnesses(args.inputs,args.output),
             "frozen_validation_sse":frozen_validation(args.inputs,args.output)}
    render=args.output/"pedagogy_render"
    render.mkdir(exist_ok=True)
    checks={name:inspect_pdf(args.output/(name+".pdf"),render) for name in results}
    receipt={"status":"PASS_PRESENTATION_PROVENANCE_AND_PDF_BOUNDS",
             "no_model_inference_search_or_new_statistics":True,
             "input_manifest_sha256":sha(args.inputs/"input_manifest.json"),
             "script_sha256":sha(Path(__file__)),"fonts":fonts,
             "figures":results,"pdf_checks":checks,
             "visual_inspection":"Required separately; these are structural checks only"}
    (args.output/"pedagogical_figure_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"status":receipt["status"],"pdfs":checks},indent=2))


if __name__ == "__main__":
    main()
