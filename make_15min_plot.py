"""Build a single-column figure of the 15-min interface contour for all
experiments. Designed as a thesis discussion-section figure.

Reads the original .npy contour data (the same source used by
make_master_plot.py) and normalises y by its frame mean. Outputs PNG and
PDF next to this script.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

BASE = Path(__file__).parent
DATA_BASE = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/ff_glass_beads")

experiments = [1, 3, 6, 7, 9, 10]
TIME_KEY = "15min"
TIME_LABEL = "15 min"
LINE_COLOR = "tab:blue"


def storage_dir(exp: int) -> Path:
    if exp == 7:
        return DATA_BASE / "Analysis_ex7_corrected" / "fingers" / "interface-contour-npy" / "storage"
    return DATA_BASE / f"Analysis_ex{exp}" / "fingers" / "interface-contour-npy" / "storage"


def stem_for_time(exp: int, time_key: str) -> str:
    pattern = re.compile(rf"^contour_(DSC\d+)_{re.escape(time_key)}\.png$")
    exp_dir = BASE / f"ex{exp}"
    for p in exp_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            return m.group(1)
    raise FileNotFoundError(f"No PNG for time '{time_key}' in {exp_dir}")


def load_contour(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True)
    if arr.ndim == 3:
        parts = []
        for i, comp in enumerate(arr):
            if i > 0:
                parts.append(np.full((1, 2), np.nan))
            parts.append(np.asarray(comp, dtype=float))
        return np.concatenate(parts, axis=0)
    return np.asarray(arr, dtype=float)


def normalize_y(y: np.ndarray) -> np.ndarray:
    mean = np.nanmean(y)
    if not np.isfinite(mean) or mean == 0:
        return y
    return y / mean


def load_curve(exp: int, time_key: str) -> tuple[np.ndarray, np.ndarray]:
    stem = stem_for_time(exp, time_key)
    arr = load_contour(storage_dir(exp) / f"{stem}.npy")
    return arr[:, 0], normalize_y(arr[:, 1])


# Pre-load and compute shared y- and x-limits across the column.
all_curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
y_min, y_max = np.inf, -np.inf
x_min, x_max = np.inf, -np.inf
for exp in experiments:
    x, y = load_curve(exp, TIME_KEY)
    all_curves[exp] = (x, y)
    y_min = min(y_min, np.nanmin(y))
    y_max = max(y_max, np.nanmax(y))
    x_min = min(x_min, np.nanmin(x))
    x_max = max(x_max, np.nanmax(x))

y_pad = 0.04 * (y_max - y_min)
y_lim = (y_min - y_pad, y_max + y_pad)
x_lim = (x_min, x_max)

# Cell dimensions are tuned so that when LaTeX scales the figure to
# \linewidth (~6.5"), the rendered height is around 8" — fits a thesis
# page with a caption below. Per-panel aspect (~3.9:1) is taller than
# the original 7:1 layout, so the undulations remain visible, but
# flatter than the master plot's 2.3:1 per-panel ratio.
n_rows = len(experiments)
cell_w = 7.0
cell_h = 1.8
left_margin_in = 1.4
top_margin_in = 0.5
fig_w = cell_w + left_margin_in + 0.3
fig_h = n_rows * cell_h + top_margin_in + 0.4

fig, axes = plt.subplots(
    n_rows, 1,
    figsize=(fig_w, fig_h),
    sharex=True, sharey=True,
)
fig.subplots_adjust(
    left=left_margin_in / fig_w,
    right=1 - 0.2 / fig_w,
    top=1 - top_margin_in / fig_h,
    bottom=0.35 / fig_h,
    hspace=0.25,
)

for r, exp in enumerate(experiments):
    ax = axes[r]
    ax.axhline(1.0, color="black", linewidth=0.4, linestyle="--",
               alpha=0.5, zorder=1)
    x, y = all_curves[exp]
    ax.plot(x, y, linewidth=0.7, color=LINE_COLOR, zorder=2)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.tick_params(axis="both", which="major", labelsize=6, length=2)
    if r == 0:
        ax.set_title(TIME_LABEL, fontsize=12, fontweight="bold", pad=4)

# Row labels in the left margin, placed by reading axes positions.
fig.canvas.draw()
for r, exp in enumerate(experiments):
    bbox = axes[r].get_position()
    y_center = (bbox.y0 + bbox.y1) / 2
    fig.text(
        0.025, y_center,
        f"Exp. {exp}",
        ha="center", va="center",
        fontsize=13, fontweight="bold",
        rotation=90,
    )

# Single shared axis label set, matching make_master_plot.py.
fig.supxlabel("x [m]", fontsize=11, y=0.005)
fig.text(
    0.055, 0.5, r"$y\,/\,\langle y \rangle$",
    ha="center", va="center", rotation=90, fontsize=12,
)

out_png = BASE / "master_15min_grid.png"
out_pdf = BASE / "master_15min_grid.pdf"
fig.savefig(out_png, dpi=200)
fig.savefig(out_pdf)
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
