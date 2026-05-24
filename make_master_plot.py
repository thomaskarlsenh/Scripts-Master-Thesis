"""Build a master grid of interface contours for all experiments.

Reads the original .npy contour data directly (not the per-experiment PNGs),
so curves, axes, and labels are all rendered as true vector graphics in
the resulting PDF. The PNG/PDF outputs live next to this script.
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
time_order = ["15min", "1h", "2h", "4h"]
time_labels = {"15min": "15 min", "1h": "1 h", "2h": "2 h", "4h": "4 h"}
time_colors = {
    "15min": "tab:blue",
    "1h": "tab:green",
    "2h": "tab:orange",
    "4h": "tab:purple",
}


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


# Pre-load everything and compute shared y-limits across the whole grid
all_curves: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
y_min, y_max = np.inf, -np.inf
x_min, x_max = np.inf, -np.inf
for exp in experiments:
    for tk in time_order:
        x, y = load_curve(exp, tk)
        all_curves[(exp, tk)] = (x, y)
        y_min = min(y_min, np.nanmin(y))
        y_max = max(y_max, np.nanmax(y))
        x_min = min(x_min, np.nanmin(x))
        x_max = max(x_max, np.nanmax(x))

y_pad = 0.04 * (y_max - y_min)
y_lim = (y_min - y_pad, y_max + y_pad)
x_lim = (x_min, x_max)

n_rows = len(experiments)
n_cols = len(time_order) + 1  # +1 for overlay
cell_w = 3.2
cell_h = 1.4
left_margin_in = 1.4
top_margin_in = 0.5
fig_w = n_cols * cell_w + left_margin_in + 0.3
fig_h = n_rows * cell_h + top_margin_in + 0.4

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(fig_w, fig_h),
    sharex=True, sharey=True,
)
fig.subplots_adjust(
    left=left_margin_in / fig_w,
    right=1 - 0.2 / fig_w,
    top=1 - top_margin_in / fig_h,
    bottom=0.35 / fig_h,
    wspace=0.12,
    hspace=0.25,
)

col_headers = [time_labels[tk] for tk in time_order] + ["Overlay"]

for r, exp in enumerate(experiments):
    for c, tk in enumerate(time_order):
        ax = axes[r, c]
        ax.axhline(1.0, color="black", linewidth=0.4, linestyle="--", alpha=0.5, zorder=1)
        x, y = all_curves[(exp, tk)]
        ax.plot(x, y, linewidth=0.7, color=time_colors[tk], zorder=2)
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.tick_params(axis="both", which="major", labelsize=6, length=2)
        if r == 0:
            ax.set_title(col_headers[c], fontsize=12, fontweight="bold", pad=4)

    # Overlay column
    ax = axes[r, n_cols - 1]
    ax.axhline(1.0, color="black", linewidth=0.4, linestyle="--", alpha=0.5, zorder=1)
    for tk in time_order:
        x, y = all_curves[(exp, tk)]
        ax.plot(x, y, linewidth=0.6, color=time_colors[tk], alpha=0.85, zorder=2,
                label=time_labels[tk])
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.tick_params(axis="both", which="major", labelsize=6, length=2)
    if r == 0:
        ax.set_title(col_headers[-1], fontsize=12, fontweight="bold", pad=4)
        ax.legend(loc="lower right", fontsize=6, framealpha=0.9, handlelength=1.2,
                  borderpad=0.3, labelspacing=0.2)

# Row labels in the left margin, properly placed by reading axes positions.
fig.canvas.draw()
for r, exp in enumerate(experiments):
    bbox = axes[r, 0].get_position()
    y_center = (bbox.y0 + bbox.y1) / 2
    fig.text(
        0.025, y_center,
        f"Exp. {exp}",
        ha="center", va="center",
        fontsize=13, fontweight="bold",
        rotation=90,
    )

# Single shared axis label set
fig.supxlabel("x [m]", fontsize=11, y=0.005)
fig.text(
    0.055, 0.5, r"$y\,/\,\langle y \rangle$",
    ha="center", va="center", rotation=90, fontsize=12,
)

out_png = BASE / "master_contour_grid.png"
out_pdf = BASE / "master_contour_grid.pdf"
fig.savefig(out_png, dpi=200)
fig.savefig(out_pdf)
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
