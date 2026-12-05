"""Generate Figure 4 from one verified, unchanged native witness."""

from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

root = Path(sys.argv[1])
out = Path(sys.argv[2])
with np.load(root / "sliding_witness_pixels.npz") as f:
    arr = f["affine_6109"]
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.1), gridspec_kw={"wspace": 0.09})
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.2)
titles = ["Source", "A · bird", "B · deer", "|A − B|, max RGB"]
for i, ax in enumerate(axes):
    ax.set_xticks([])
    ax.set_yticks([])
    if i < 3:
        ax.imshow(arr[i], interpolation="nearest")
    else:
        z = np.abs(arr[1].astype(int) - arr[2]).max(-1)
        ax.imshow(z, cmap="magma", vmin=0, vmax=z.max(), interpolation="nearest")
        cbar = fig.colorbar(
            ScalarMappable(norm=Normalize(0, z.max()), cmap="magma"),
            ax=ax,
            location="bottom",
            shrink=0.83,
            pad=0.07,
            fraction=0.095,
            aspect=15,
        )
        cbar.set_ticks([0, z.max()])
        cbar.ax.tick_params(labelsize=7, length=2, pad=1)
    ax.set_title(titles[i], fontsize=10, color="#182636", pad=5)
    for spine in ax.spines.values():
        spine.set_color("#ccd0d1")
        spine.set_linewidth(0.5)
    if i in (0, 3):
        ax.add_patch(
            Rectangle(
                (-0.42, -0.42), 15.85, 15.85, fill=False, edgecolor="#76c6ad", linewidth=1.2
            )
        )
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
