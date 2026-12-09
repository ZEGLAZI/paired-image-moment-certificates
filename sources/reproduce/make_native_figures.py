"""English submission figures from archived pixels and audited outcomes only.

No classifier import, inference, construction, optimisation or source selection.
Only this submission's figures/ directory is written; phase2--phase7 stay intact.
Each PDF is 16 cm wide, with vector text/plots and embedded native pixel rasters.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "external_evidence" / "pr_extension"
PHASE7 = BASE / "phase7"
OUT = HERE.parent / "figures"
WIDTH = 16 / 2.54
INK = "#26343c"
TEAL = "#007d86"
AMBER = "#bf692e"
GREY = "#71848e"
PALE = "#edf1f3"
INPUTS: set[Path] = set()


def read_json(path: Path):
    INPUTS.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path: Path):
    INPUTS.add(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def read_csv(path: Path):
    INPUTS.add(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": "Matplotlib; archived evidence only"})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def cell_box(ax, cell):
    cy, cx = divmod(int(cell), 2)
    ax.add_patch(Rectangle((16 * cx - .5, 16 * cy - .5), 16, 16,
                           fill=False, edgecolor="#13b3aa", linewidth=1.1))


def photographic_witnesses():
    panel = read_npz(BASE / "phase5" / "pilot20_panel.npz")
    index = {int(source): i for i, source in enumerate(panel["source"])}
    audit = read_json(PHASE7 / "math_real_witness_audit.json")
    cases = sorted(audit["cases"], key=lambda c: c["source"])
    assert [c["source"] for c in cases] == [573, 651]
    names = {0: "airplane", 3: "cat", 8: "ship", 9: "truck"}
    fig = plt.figure(figsize=(WIDTH, 3.64))
    grid = fig.add_gridspec(2, 4, left=.055, right=.965, bottom=.14,
                            top=.91, wspace=.15, hspace=.45)
    receipt = []
    for row, case in enumerate(cases):
        data = read_npz(BASE / case["archive"])
        k = case["row"]
        source = panel["rgb"][index[case["source"]]]
        a, b = data["a"][k], data["b"][k]
        assert source.dtype == a.dtype == b.dtype == np.uint8
        source_costs = [int(np.square(branch.astype(np.int64) - source).sum()) for branch in [a, b]]
        pair_cost = int(np.square(a.astype(np.int64) - b.astype(np.int64)).sum())
        assert source_costs == case["source_sse"] and pair_cost == case["pair_sse"]
        difference = np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=-1)
        labels = [f"Source {case['source']}\nlabel: {names[case['label']]}",
                  f"A: {names[case['robust_winners'][0]]}",
                  f"B: {names[case['robust_winners'][1]]}", "RGB contrast"]
        axs = []
        for column, pixels in enumerate([source, a, b, difference]):
            ax = fig.add_subplot(grid[row, column]); axs.append(ax)
            if column < 3:
                ax.imshow(pixels, interpolation="nearest")
            else:
                im = ax.imshow(pixels, cmap="magma", vmin=0,
                               vmax=max(1, int(difference.max())), interpolation="nearest")
                # An inset colour scale preserves the same image dimensions in all columns.
                cax = ax.inset_axes([.12, -.18, .76, .07])
                cbar = fig.colorbar(im, cax=cax, orientation="horizontal",
                                    ticks=[0, int(difference.max())])
                cbar.ax.tick_params(labelsize=9, length=2, pad=1)
            cell_box(ax, case["cell"])
            ax.set(xticks=[], yticks=[])
            ax.set_title(labels[column], fontsize=9, pad=5)
            for spine in ax.spines.values(): spine.set_visible(False)
        y = .55 if row == 0 else .085
        fig.text(.055, y,
                 f"{case['active_patch_count']} contrast patches; "
                 f"max source SSE {max(source_costs):,}; pair SSE {pair_cost:,}",
                 fontsize=9, color=INK)
        receipt.append({"source": case["source"], "archive": case["archive"], "row": k,
                        "source_sse": source_costs, "pair_sse": pair_cost,
                        "contrast_patches": case["active_patch_count"],
                        "winners": case["robust_winners"],
                        "max_rgb_difference": int(difference.max())})
    fig.text(.055, .025,
             "Titles A/B are model predictions; cyan boxes mark the target cells.",
             fontsize=9, color=INK)
    save(fig, "photographic_witnesses")
    return receipt


def geometric_separation():
    data = read_npz(PHASE7 / "math_real_bank_separation" / "native_image_pair.npz")
    certificate = read_json(PHASE7 / "math_real_bank_separation" / "certificate.json")
    assert certificate["source_costs"] == [32, 32]
    assert certificate["pair_cost"] == 128 and certificate["active_patches"] == 32
    assert certificate["actual_deployed_tick_gap"] == 3
    assert certificate["frozen_affine_predictions"] == [1, 1]
    source, a, b = [data[key] for key in ["source", "a", "b"]]
    assert [int(np.square(x.astype(np.int64) - source).sum()) for x in [a, b]] == [32, 32]
    difference = np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=-1)
    fig = plt.figure(figsize=(WIDTH, 3.52))
    grid = fig.add_gridspec(2, 4, left=.065, right=.965, bottom=.27, top=.92,
                            height_ratios=[1.0, .85], hspace=.55, wspace=.16)
    for column, pixels in enumerate([source, a, b, difference]):
        ax = fig.add_subplot(grid[0, column])
        if column < 3:
            ax.imshow(pixels, interpolation="nearest")
        else:
            im = ax.imshow(pixels, cmap="magma", vmin=0, vmax=2, interpolation="nearest")
            cax = ax.inset_axes([.12, -.18, .76, .07])
            cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 1, 2])
            cbar.ax.tick_params(labelsize=9, length=2, pad=1)
        ax.set_title(["Designed source", "A: source SSE 32", "B: source SSE 32", "Pixel contrast"][column],
                     fontsize=9, pad=5)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values(): spine.set_visible(False)
    ax = fig.add_subplot(grid[1, :2])
    ax.barh([1, 0], [32, 50], color=[TEAL, GREY], height=.45)
    ax.set(yticks=[], xlim=(0, 58), xticks=[0, 25, 50])
    ax.text(1.5, 1, "32-site witness", va="center", fontsize=9, color="white")
    ax.text(1.5, 0, "≤5-site: excluded", va="center", fontsize=9, color="white")
    ax.set_xlabel("Source SSE / exclusion budget", fontsize=9, labelpad=3)
    ax.tick_params(axis="y", labelsize=9, pad=3, length=0)
    ax.text(33, 1, "32", va="center", fontsize=9, weight="bold")
    ax.text(51, 0, "50", va="center", fontsize=9, weight="bold")
    ax.spines["left"].set_visible(False)
    ax = fig.add_subplot(grid[1, 2:]); ax.set_axis_off()
    ax.text(0, .97,
            "Moments 1–3: exactly equal\n"
            "179 non-target codes: identical\n"
            "Target difference: 3 ticks\n"
            "Same predicted class: 1 / 1",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, linespacing=1.45)
    fig.text(.065, .105, "All 635,376 source quadruplets checked by exact arithmetic.", fontsize=9)
    fig.text(.065, .045, "Statistical separation only; this constructed pair does not change the class.",
             fontsize=9, color=INK)
    save(fig, "geometric_separation")
    return {"source_sse": [32, 32], "pair_sse": 128, "contrast_patches": 32,
            "quadruplets": 635376, "exclusion_budget": 50,
            "excluded_component_atoms_per_branch_max": 5,
            "target_tick_gap": 3, "predictions": [1, 1]}


def frozen_validation():
    root = PHASE7 / "fresh_validation" / "analysis"
    result = read_json(root / "results_summary.json")
    assert result["status"] == "PASS"
    records = read_csv(root / "coverage_by_source.csv")
    paired = result["paired_secondary20"]
    subset = set(paired["source_ids"])
    original_subset = [r for r in records if r["bank"] == "original" and int(r["source"]) in subset]
    assert len(original_subset) == 20
    subset_small = sum(r["extension_added"] == "1" and bool(r["extension_min_source_sse_at_most6"])
                       for r in original_subset)
    values = []
    for bank in ["original", "analytic"]:
        d = result["banks"][bank]; c = d["counts"]; n = d["denominator_sources"]
        values.append([c["baseline_union"], c["extension_added_at_most6"],
                       c["extension_added_above6_only"], n-c["combined"]])
    middle = [paired["endpoints"]["baseline_union"]["original"], subset_small,
              paired["endpoints"]["extension_added"]["original"]-subset_small,
              20-paired["endpoints"]["combined"]["original"]]
    stacks = [values[0], middle, values[1]]
    assert stacks == [[37, 6, 2, 5], [14, 4, 0, 2], [1, 2, 1, 16]]
    fig = plt.figure(figsize=(WIDTH, 4.65))
    grid = fig.add_gridspec(1, 2, left=.095, right=.975, bottom=.31, top=.84,
                            width_ratios=[1, 1.28], wspace=.42)
    ax = fig.add_subplot(grid[0, 0]); colors = [GREY, TEAL, AMBER, PALE]
    for i, (counts, n) in enumerate(zip(stacks, [50, 20, 20])):
        bottom = 0
        for j, count in enumerate(counts):
            height = 100 * count / n
            ax.bar(i, height, bottom=bottom, color=colors[j], width=.63,
                   edgecolor="white", linewidth=.7)
            if count:
                ax.text(i, bottom+height/2, str(count), ha="center", va="center",
                        color=INK if j == 3 else "white", fontsize=9, weight="bold")
            bottom += height
        ax.text(i, 103, f"{n-counts[-1]}/{n}", ha="center", fontsize=10, weight="bold")
    ax.set(ylim=(0, 113), yticks=[0, 25, 50, 75, 100], xlim=(-.55, 2.55))
    ax.set_xticks([0, 1, 2], ["Original\n50 images", "Original\nsame 20", "Analytical\nsame 20"])
    ax.tick_params(axis="x", labelsize=9, length=0)
    ax.set_ylabel("Sources with a certificate (%)", fontsize=9)
    ax.set_title("(a) Frozen coverage", fontsize=10, loc="left", pad=33)
    selected = [r for r in records if r["extension_added"] == "1"]
    assert len(selected) == 11
    ax = fig.add_subplot(grid[0, 1])
    labels = []
    for i, row in enumerate(selected):
        small = row["extension_min_source_sse_at_most6"]
        large = row["extension_min_source_sse_above6"]
        labels.append(("O" if row["bank"] == "original" else "A") + " " + row["source"])
        if small and large:
            ax.plot([int(small)/1000, int(large)/1000], [i, i], color="#a6b5bc", lw=1.2, zorder=1)
        if small: ax.scatter(int(small)/1000, i, s=24, marker="o", color=TEAL, zorder=3)
        if large: ax.scatter(int(large)/1000, i, s=24, marker="s", color=AMBER, zorder=3)
        if not small: ax.text(1, i, "no 6-site witness", va="center", fontsize=9, color="#55636c")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis(); ax.set_xlim(0, 69)
    ax.set_xticks([0, 20, 40, 60])
    ax.tick_params(axis="y", labelsize=9, length=0)
    ax.axvline(63.168, color="#6e7c84", linestyle="--", linewidth=.8)
    ax.set_xlabel("Best max-source SSE (×10³)", fontsize=9)
    ax.grid(axis="x", alpha=.15)
    ax.set_title("(b) Added-source costs", fontsize=10, loc="left", pad=33)
    ax.legend(handles=[Line2D([], [], linestyle="", marker="o", color=TEAL, label="6 sites"),
                       Line2D([], [], linestyle="", marker="s", color=AMBER, label=">6 sites")],
              loc="lower left", bbox_to_anchor=(-.05, 1.01), ncols=2, frameon=False,
              fontsize=9, handletextpad=.3, columnspacing=.8)
    handles = [Patch(color=color, label=label) for color, label in zip(colors,
               ["Complete baseline", "Added: 6-site witness", "Added: only >6 found", "No certificate found"])]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.075, .095),
               frameon=False, ncols=2, fontsize=9, handlelength=1, columnspacing=1.2)
    fig.text(.095, .063, "The same 20 images form a prespecified subset of the 50.", fontsize=9)
    fig.text(.095, .025, "O: original bank; A: analytical bank. Dashed line: source budget 63,168.", fontsize=9)
    save(fig, "frozen_validation")
    return {"coverage_stacks": stacks, "stack_order": ["original50", "original20", "analytic20"],
            "components": ["baseline", "added_at_most6", "added_above6_only", "unresolved"],
            "added_source_cost_records": selected,
            "scope": "Observed finite portfolio; no equal-compute or minimum-support claim"}


def main():
    global BASE, PHASE7, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True, type=Path,
                        help="Extracted research/pr_extension directory")
    parser.add_argument("--output", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    BASE = args.evidence_root.resolve()
    PHASE7 = BASE / "phase7"
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white"})
    receipt = {"photographic_witnesses": photographic_witnesses(),
               "geometric_separation": geometric_separation(),
               "frozen_validation": frozen_validation()}
    receipt.update({"no_model_queries_or_search": True, "width_cm": 16,
                    "minimum_label_font_points": 9,
                    "pdf_format": "Vector text/plots; native image pixels embedded as rasters",
                    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "input_sha256": {str(p.relative_to(BASE)):
                                      hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(INPUTS)},
                    "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted(OUT.iterdir()) if p.suffix in [".pdf", ".png"]
                                       and p.stem in ["photographic_witnesses", "geometric_separation", "frozen_validation"]}})
    (OUT / "figure_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "figures": list(receipt["output_sha256"]),
                      "no_model_queries_or_search": True}))


if __name__ == "__main__":
    main()
