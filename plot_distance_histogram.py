"""Per-experiment distance histogram: distance from each aqueous-finger
nucleation to the nearest interface tick.

Bin scheme (the supervisor's): [0,1), [1,2), [2,3), [3,5], (5, ∞) mm.
The 3–5 mm bin is inclusive on the right so an exact 5 mm distance is
counted there, not in the open-ended (5, ∞) bin.

Filters
-------
- Finger must nucleate within the first NUCLEATION_WINDOW_MIN minutes.
- Finger must have lifetime ≥ MIN_FINGER_LIFETIME_MIN minutes
  (single-frame paths are detection artifacts — see the bimodal
  lifetime distribution).

Outputs
-------
<RESULTS_DIR>/<exp>/distance_histogram.png  — one PNG per experiment.

Run
---
    python plot_distance_histogram.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from plot_finger_interface_match import (
    DPI,
    Experiment,
    RESULTS_DIR,
    alive_paths_x,
    default_contour_dir,
    default_stats_json,
    load_statistics,
    snap_to_frame,
)


# =============================================================================
# Paths
# =============================================================================

BASE = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/ff_glass_beads")


def ex7_stats_json() -> Path:
    """ex7's 15-min interface segmentation was reprocessed; use the
    corrected statistics file rather than the original."""
    return BASE / "Analysis_ex7_corrected" / "fingers" / "statistics.json"


def ex7_contour_dir() -> Path:
    return BASE / "Analysis_ex7_corrected" / "fingers" / "interface-contour-npy" / "storage"


# =============================================================================
# Experiments
# =============================================================================

EXPERIMENTS: list[Experiment] = [
    Experiment(
        name="ex1", label="ex1 (0.75 mM BTB)", chemistry="0.75 mM BTB",
        color="#1f77b4",
        stats_json=default_stats_json("ex1"),
        contour_dir=default_contour_dir("ex1"),
        target_minutes=[15, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex3", label="ex3 (0.75 mM BTB)", chemistry="0.75 mM BTB",
        color="#2ca02c",
        stats_json=default_stats_json("ex3"),
        contour_dir=default_contour_dir("ex3"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex6", label="ex6 (0.75 mM BTB)", chemistry="0.75 mM BTB",
        color="#17becf",
        stats_json=default_stats_json("ex6"),
        contour_dir=default_contour_dir("ex6"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex7", label="ex7 (0.075 mM BTB, 1/10×)", chemistry="0.075 mM BTB",
        color="#9467bd",
        stats_json=ex7_stats_json(),
        contour_dir=ex7_contour_dir(),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex9", label="ex9 (0.075 mM BTB)", chemistry="0.075 mM BTB",
        color="#ff7f0e",
        stats_json=default_stats_json("ex9"),
        contour_dir=default_contour_dir("ex9"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex10", label="ex10 (0.14 mM BTB + 0.43 mM MRe)", chemistry="benchmark",
        color="#d62728",
        stats_json=default_stats_json("ex10"),
        contour_dir=default_contour_dir("ex10"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
]


# =============================================================================
# Analysis parameters
# =============================================================================

# Filter out single-frame detection artifacts. The lifetime distribution is
# bimodal with a clean gap from ~2 to ~5 min.
MIN_FINGER_LIFETIME_MIN = 5.0

# Only fingers nucleating within the first ~65 min are counted.
NUCLEATION_WINDOW_MIN = 65.0

# Supervisor's bins (mm). 3–5 bin includes 5; >5 is strictly above 5.
BIN_LABELS = ["0–1", "1–2", "2–3", "3–5", "> 5"]

# Plot styling — single colour, thesis-clean.
BAR_COLOR = "#4c78a8"
BAR_EDGE = "black"


# =============================================================================
# Helpers
# =============================================================================

def filtered_nucleation_xs(storage: dict, t_hi_s: float,
                           min_lifetime_min: float) -> np.ndarray:
    """Return the x at first observation of every path that nucleated
    before t_hi_s and has lifetime ≥ min_lifetime_min."""
    xs: list[float] = []
    for key, p in storage.items():
        if not key.startswith("path_") or not isinstance(p, dict):
            continue
        s = p.get("start")
        e = p.get("end")
        coords = p.get("coordinates") or []
        if s is None or e is None or not coords:
            continue
        if s > t_hi_s:
            continue
        if (e - s) / 60.0 < min_lifetime_min:
            continue
        xs.append(float(coords[0][0]))
    return np.asarray(xs)


def histogram_counts(distances: np.ndarray) -> np.ndarray:
    """Bin distances with the 3–5 bin inclusive of 5 mm.

    np.histogram's last bin is the only one closed on the right, which
    would put exact 5 mm hits into the >5 bin — the opposite of what we
    want here. Doing it explicitly keeps the boundary unambiguous.
    """
    return np.array([
        int(np.sum((distances >= 0) & (distances < 1))),
        int(np.sum((distances >= 1) & (distances < 2))),
        int(np.sum((distances >= 2) & (distances < 3))),
        int(np.sum((distances >= 3) & (distances <= 5))),
        int(np.sum(distances > 5)),
    ])


def nearest_distance_mm(xs: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """For each x in xs, return |x − nearest entry in refs| in mm."""
    refs_sorted = np.sort(refs)
    out = np.empty(xs.size, dtype=float)
    for i, x in enumerate(xs):
        j = np.searchsorted(refs_sorted, x)
        cand: list[float] = []
        if j > 0:
            cand.append(refs_sorted[j - 1])
        if j < refs_sorted.size:
            cand.append(refs_sorted[j])
        out[i] = 1000.0 * min(abs(x - c) for c in cand)
    return out


# =============================================================================
# Data collection
# =============================================================================

def compute_distances(exp: Experiment) -> tuple[np.ndarray, int, int] | None:
    """Return (distances_mm, n_ticks, n_fingers) for one experiment, or
    None if the data is unavailable."""
    if not exp.stats_json.is_file():
        print(f"[{exp.name}] skip: stats not found at {exp.stats_json}")
        return None
    data = load_statistics(exp.stats_json)
    times_s = data["times"]
    _, _, iface_t = snap_to_frame(times_s, exp.interface_frame_min)
    _, _, t_window = snap_to_frame(times_s, NUCLEATION_WINDOW_MIN)

    ticks = alive_paths_x(data["interface_paths"]["storage"], iface_t)
    if ticks.size == 0:
        print(f"[{exp.name}] skip: no interface ticks at reference frame")
        return None

    # Allow a small slack past the snapped 65-min frame in case the
    # nearest available frame is slightly earlier (e.g. 64.5 min).
    xs = filtered_nucleation_xs(data["paths"]["storage"],
                                t_window + 30.0,
                                MIN_FINGER_LIFETIME_MIN)
    if xs.size == 0:
        print(f"[{exp.name}] skip: no fingers pass filter")
        return None

    return nearest_distance_mm(xs, ticks), int(ticks.size), int(xs.size)


# =============================================================================
# Plot
# =============================================================================

def draw_histogram(ax, distances: np.ndarray, *,
                   show_xlabel: bool = True,
                   show_ylabel: bool = True,
                   label_fontsize: float = 11,
                   ymax: float | None = None) -> None:
    """Draw one distance histogram on the given axes. Used by both the
    per-experiment figures and the 3x2 summary grid.

    If ymax is given, the y-axis upper limit is fixed to that value
    (so panels in the summary grid share a common scale)."""
    counts = histogram_counts(distances)
    pct = 100.0 * counts / distances.size
    bars = ax.bar(BIN_LABELS, counts, color=BAR_COLOR,
                  edgecolor=BAR_EDGE, linewidth=0.6, width=0.78)
    label_ref = ymax if ymax is not None else max(counts)
    for bar, p in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + label_ref * 0.012,
                f"{p:.1f}%",
                ha="center", va="bottom", fontsize=label_fontsize)
    if show_xlabel:
        ax.set_xlabel("|distance from finger nucleation to nearest interface tick| [mm]")
    if show_ylabel:
        ax.set_ylabel("number of fingers")
    ax.set_ylim(0, (ymax if ymax is not None else max(counts)) * 1.18)
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_one(exp: Experiment, out_path: Path) -> None:
    result = compute_distances(exp)
    if result is None:
        return
    distances, n_ticks, n_fingers = result
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    draw_histogram(ax, distances)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[{exp.name}] wrote {out_path}  (n = {n_fingers}, "
          f"{n_ticks} ticks)")


def plot_summary_grid(out_path: Path) -> None:
    """3-row × 2-column summary of all experiments, written as vector PDF
    for thesis use. All panels share a common y-axis (max count across
    experiments) so bin heights are directly comparable."""
    results: list[tuple[Experiment, np.ndarray, int, int] | None] = []
    for exp in EXPERIMENTS:
        r = compute_distances(exp)
        results.append((exp, *r) if r is not None else None)

    global_max = max(
        (int(histogram_counts(r[1]).max()) for r in results if r is not None),
        default=1,
    )

    fig, axes = plt.subplots(3, 2, figsize=(11.0, 12.0))
    flat = axes.ravel()
    for i, (ax, r) in enumerate(zip(flat, results)):
        if r is None:
            ax.set_visible(False)
            continue
        exp, distances, n_ticks, n_fingers = r
        row, col = i // 2, i % 2
        draw_histogram(
            ax, distances,
            show_xlabel=(row == 2),   # bottom row only
            show_ylabel=(col == 0),   # left column only
            label_fontsize=9.5,
            ymax=global_max,
        )
        ax.set_title(f"{exp.label}   (n = {n_fingers} fingers, "
                     f"{n_ticks} ticks)",
                     fontsize=10, loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[summary] wrote {out_path}  (shared y-max = {global_max})")


# =============================================================================
# Driver
# =============================================================================

def main() -> None:
    for exp in EXPERIMENTS:
        out_dir = RESULTS_DIR / exp.name
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_one(exp, out_dir / "distance_histogram.png")
    # 3x2 vector-PDF summary for the thesis results section.
    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    plot_summary_grid(comparison_dir / "distance_histogram_summary.pdf")


if __name__ == "__main__":
    main()
