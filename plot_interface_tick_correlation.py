"""Qualitative tick-correlation figure for interface undulations vs.
aqueous-finger nucleation sites.

This script is deliberately visual. It complements the quantitative
match/excess/lateral-offset scripts by showing, for each experiment,
where every early nucleating aqueous finger appears relative to every
tracked interface tick.

Figure layout
-------------
Top panel
    Gas-cap interface contour at the reference frame (~15 min). Every
    tracked interface tick is marked directly on the contour.

Bottom panel
    A time-down raster of nucleating aqueous fingers in the first
    ~65 min. Each dot is one newly nucleated finger. Faint vertical
    guide lines show every interface tick. A short horizontal connector
    links each finger to its nearest interface tick; the dot/connector
    colour shows the distance to that nearest tick.

Why this is useful
------------------
The reader can see both the physical contour shape and the x-location
matching at the same time. Close matches form vertical columns under
interface ticks; off-tick nucleations show up immediately as longer
orange/red connectors.

Run
---
    python plot_interface_tick_correlation.py

Outputs
-------
<RESULTS_DIR>/<experiment>/tick_correlation_early.png
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# =============================================================================
# Paths
# =============================================================================

BASE = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/ff_glass_beads")

# Existing helper scripts live here. The script only imports from them; it does
# not modify them.
HELPER_SCRIPT_DIR = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/Claude scripts")
sys.path.insert(0, str(HELPER_SCRIPT_DIR))

# Change this one path if you want the figures somewhere else.
RESULTS_DIR = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/Match_analysis")


from plot_finger_interface_match import (  # noqa: E402
    CONTOUR_BINS,
    DPI,
    Experiment,
    default_contour_dir,
    default_stats_json,
    find_contour_for_frame,
    load_contour,
    load_statistics,
    process_experiment,
    snap_to_frame,
)


# =============================================================================
# Experiments
# =============================================================================

EXPERIMENTS: list[Experiment] = [
    Experiment(
        name="ex1", label="ex1 (0.75 mM BTB)", chemistry="0.75 mM BTB",
        color="#1f77b4",
        stats_json=default_stats_json("ex1"),
        contour_dir=default_contour_dir("ex1"),
        # ex1 has no 25/35 min frames.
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
    # ex7 — 1/10 BTB (0.075 mM). Uncomment when the statistics file is ready:
    Experiment(
        name="ex7", label="ex7 (0.075 mM BTB, 1/10x)", chemistry="0.075 mM BTB",
        color="#9467bd",
        stats_json=default_stats_json("ex7"),
        contour_dir=default_contour_dir("ex7"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
]


# =============================================================================
# Figure controls
# =============================================================================

# The 15 min frame is used as the interface reference. For the first aqueous
# row we show all paths that are alive at the first post-reference frame
# (normally 25 min). Later rows show newly nucleated paths at that timestamp.
#
# ex1 has no 25/35 min frames, so its first row is the closest 45 min frame.
TIME_ROWS_MIN = [25, 35, 45, 55, 65]
FIRST_ROW_MIN_BY_EXPERIMENT = {"ex1": 45}
TIME_SNAP_TOLERANCE_MIN = 6.0

# Distance bins from a nucleation point to its nearest interface tick.
# Colours are chosen for readability in print and on-screen.
DISTANCE_BINS_MM = [
    (0.0, 5.0, "≤ 5 mm", "#1b9e77"),
    (5.0, 10.0, "5-10 mm", "#4c78a8"),
    (10.0, 20.0, "10-20 mm", "#f58518"),
    (20.0, np.inf, "> 20 mm", "#d62728"),
]

# Connector lines use the same hue family as the nearest-tick distance bins,
# but slightly brighter and thinner than the dots.
CONNECTOR_COLOURS = {
    "≤ 5 mm": "#00c8a8",
    "5-10 mm": "#4da3ff",
    "10-20 mm": "#ffb000",
    "> 20 mm": "#ff3b3b",
}

# If True, faint guide lines are drawn for every interface tick. This is the
# key qualitative feature, but you can switch it off if a specific figure is
# too dense.
DRAW_ALL_TICK_GUIDES = True

# Connector lines from each nucleation dot to its nearest interface tick.
DRAW_NEAREST_CONNECTORS = True

# Small vertical jitter separates dots with identical time rows.
ROW_JITTER_MIN = 0.8

# Ignore very short-lived detections in the correlation figure. This keeps the
# visualisation consistent with the thesis definition of persistent aqueous
# fingers while preserving the first-row/later-nucleation layout.
MIN_LIFETIME_MIN = 5.0

# Legend locations inside the lower panel. The default sits near the 65 min row;
# ex9/ex10 are moved because they have more points in the lower-left area.
LEGEND_LOC_BY_EXPERIMENT = {
    "ex9": "lower right",
    "ex10": "center right",
}
DEFAULT_LEGEND_LOC = "lower left"


# =============================================================================
# Data helpers
# =============================================================================

@dataclass
class NucleationEvent:
    x_m: float
    actual_min: float
    row_min: float
    nearest_tick_m: float
    distance_mm: float
    kind: str


def contour_profile(npy_path: Path, x_min: float, x_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a lower-envelope contour profile y(x)."""
    pts = load_contour(npy_path)
    x = pts[:, 0]
    y = pts[:, 1]
    mask = np.isfinite(x) & np.isfinite(y) & (x >= x_min) & (x <= x_max)
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        raise ValueError(f"No contour points in x-range for {npy_path}")

    edges = np.linspace(x_min, x_max, CONTOUR_BINS + 1)
    xc = 0.5 * (edges[:-1] + edges[1:])
    inds = np.clip(np.digitize(x, edges) - 1, 0, CONTOUR_BINS - 1)
    ybin = np.full(CONTOUR_BINS, np.nan)
    for i in range(CONTOUR_BINS):
        sel = inds == i
        if sel.any():
            ybin[i] = y[sel].min()

    valid = ~np.isnan(ybin)
    if valid.sum() < 2:
        raise ValueError(f"Too few contour bins for {npy_path}")
    ybin = np.interp(xc, xc[valid], ybin[valid])
    return xc, ybin


def y_on_profile(xs: np.ndarray, xc: np.ndarray, ybin: np.ndarray) -> np.ndarray:
    if xs.size == 0:
        return np.empty(0)
    return np.interp(xs, xc, ybin)


def nearest_tick(x: float, ticks: np.ndarray) -> tuple[float, float]:
    """Return nearest interface tick and absolute distance in metres."""
    if ticks.size == 0:
        return np.nan, np.nan
    i = int(np.argmin(np.abs(ticks - x)))
    return float(ticks[i]), float(abs(ticks[i] - x))


def time_rows_for_experiment(exp_name: str) -> list[float]:
    first_row = FIRST_ROW_MIN_BY_EXPERIMENT.get(exp_name, TIME_ROWS_MIN[0])
    return [t for t in TIME_ROWS_MIN if t >= first_row]


def snap_to_time_row(actual_min: float, rows_min: list[float]) -> float | None:
    rows = np.asarray(rows_min, dtype=float)
    i = int(np.argmin(np.abs(rows - actual_min)))
    if abs(float(rows[i]) - actual_min) <= TIME_SNAP_TOLERANCE_MIN:
        return float(rows[i])
    return None


def distance_colour(distance_mm: float) -> tuple[str, str]:
    for lo, hi, label, colour in DISTANCE_BINS_MM:
        if lo <= distance_mm < hi:
            return colour, label
    return "0.4", "outside bins"


def is_persistent_finger(path: dict) -> bool:
    """Return True for paths active at least MIN_LIFETIME_MIN."""
    if "start" not in path or "end" not in path:
        return False
    return (float(path["end"]) - float(path["start"])) >= MIN_LIFETIME_MIN * 60.0


def alive_events_at_frame(
    paths_storage: dict,
    t_s: float,
    row_min: float,
    interface_ticks: np.ndarray,
    tol_s: float = 1.0,
) -> list[NucleationEvent]:
    """Return all paths alive at the first aqueous frame.

    This is intentionally not called "nucleation". It is the initial visible
    set of aqueous fingers after the interface reference frame.
    """
    events: list[NucleationEvent] = []
    for key, path in paths_storage.items():
        if not key.startswith("path_") or not isinstance(path, dict):
            continue
        if "time" not in path or "coordinates" not in path:
            continue
        if not is_persistent_finger(path):
            continue

        for i, t in enumerate(path["time"]):
            if abs(float(t) - t_s) >= tol_s:
                continue
            x = float(path["coordinates"][i][0])
            tick, dist = nearest_tick(x, interface_ticks)
            events.append(
                NucleationEvent(
                    x_m=x,
                    actual_min=float(t) / 60.0,
                    row_min=row_min,
                    nearest_tick_m=tick,
                    distance_mm=dist * 1000.0,
                    kind="alive at first row",
                )
            )
            break
    return events


def nucleation_events(
    paths_storage: dict,
    interface_ticks: np.ndarray,
    rows_min: list[float],
    first_row_min: float,
) -> list[NucleationEvent]:
    """Extract later nucleation events from each path's first coordinate."""
    events: list[NucleationEvent] = []
    for key, path in paths_storage.items():
        if not key.startswith("path_") or not isinstance(path, dict):
            continue
        if "start" not in path or "coordinates" not in path or not path["coordinates"]:
            continue
        if not is_persistent_finger(path):
            continue

        actual_min = float(path["start"]) / 60.0
        row_min = snap_to_time_row(actual_min, rows_min)
        if row_min is None or row_min == first_row_min:
            continue

        x = float(path["coordinates"][0][0])
        tick, dist = nearest_tick(x, interface_ticks)
        events.append(
            NucleationEvent(
                x_m=x,
                actual_min=actual_min,
                row_min=row_min,
                nearest_tick_m=tick,
                distance_mm=dist * 1000.0,
                kind="new nucleation",
            )
        )
    events.sort(key=lambda e: (e.row_min, e.x_m))
    return events


# =============================================================================
# Plot
# =============================================================================

def plot_tick_correlation(exp: Experiment, out_path: Path) -> None:
    data = load_statistics(exp.stats_json)
    res = process_experiment(exp)
    if res is None:
        return

    times_s = data["times"]
    iface_idx, iface_min, _ = snap_to_frame(times_s, exp.interface_frame_min)
    npy_path = find_contour_for_frame(exp.contour_dir, iface_idx)
    xc, ybin = contour_profile(npy_path, res.x_min, res.x_max)

    interface_ticks = np.sort(res.refs["all_ticks"])
    interface_y = y_on_profile(interface_ticks, xc, ybin)
    rows_min = time_rows_for_experiment(exp.name)
    first_row_min = rows_min[0]
    _, first_row_actual_min, first_row_t_s = snap_to_frame(times_s, first_row_min)
    first_row_events = alive_events_at_frame(
        data["paths"]["storage"],
        first_row_t_s,
        first_row_min,
        interface_ticks,
    )
    later_events = nucleation_events(
        data["paths"]["storage"],
        interface_ticks,
        rows_min,
        first_row_min,
    )
    events = sorted(first_row_events + later_events, key=lambda e: (e.row_min, e.x_m))

    rng = np.random.default_rng(42)
    jitter = rng.uniform(-ROW_JITTER_MIN, ROW_JITTER_MIN, size=len(events))

    n_events = len(events)
    n_first_row = len(first_row_events)
    n_later = len(later_events)
    n_close = sum(1 for e in events if e.distance_mm <= 5.0)
    close_pct = 100.0 * n_close / n_events if n_events else np.nan
    iface_label_min = int(round(iface_min))
    first_row_label_min = int(round(first_row_min))

    fig = plt.figure(figsize=(15.5, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.55], hspace=0.07)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    fig.subplots_adjust(top=0.97, right=0.98)

    x_min_mm = res.x_min * 1000.0
    x_max_mm = res.x_max * 1000.0
    xc_mm = xc * 1000.0
    ybin_mm = ybin * 1000.0
    tick_mm = interface_ticks * 1000.0

    # Top: contour with every interface tick.
    ax_top.plot(xc_mm, ybin_mm, color="0.18", linewidth=1.8, zorder=3)
    cap_top = float(np.nanmax(ybin_mm)) + 5.5
    ax_top.fill_between(xc_mm, ybin_mm, cap_top, color="#f2b88f", alpha=0.28, zorder=1)
    ax_top.scatter(
        tick_mm, interface_y * 1000.0,
        s=30, facecolor="white", edgecolor="black", linewidths=0.8,
        alpha=0.98, zorder=4,
    )
    ax_top.set_ylabel("interface y [mm]", fontsize=13, fontweight="bold")
    ax_top.tick_params(labelbottom=False, labelsize=11)
    ax_top.grid(True, alpha=0.25)

    # Shared guide lines. All interface ticks are intentionally faint so they
    # provide a visual ruler without taking over the figure.
    if DRAW_ALL_TICK_GUIDES:
        for x in tick_mm:
            ax_top.axvline(x, color="0.70", linewidth=0.45, alpha=0.30, zorder=0)
            ax_bot.axvline(x, color="0.70", linewidth=0.45, alpha=0.30, zorder=0)

    # Bottom: nucleation points by row.
    counts_by_bin = {label: 0 for _, _, label, _ in DISTANCE_BINS_MM}
    for i, event in enumerate(events):
        x_mm = event.x_m * 1000.0
        tick_x_mm = event.nearest_tick_m * 1000.0
        y = event.row_min + jitter[i]
        colour, label = distance_colour(event.distance_mm)
        connector_colour = CONNECTOR_COLOURS.get(label, colour)
        counts_by_bin[label] += 1

        if DRAW_NEAREST_CONNECTORS and np.isfinite(tick_x_mm):
            ax_bot.plot(
                [tick_x_mm, x_mm], [y, y],
                color=connector_colour, alpha=0.95, linewidth=1.75, zorder=2,
                solid_capstyle="round",
            )
        ax_bot.scatter(
            x_mm, y, s=42, color=colour,
            edgecolor="black", linewidth=0.35, alpha=0.92, zorder=3,
        )

    ax_bot.set_yticks(rows_min)
    row_labels = [f"≤{int(rows_min[0])}"] + [f"{int(t)}" for t in rows_min[1:]]
    ax_bot.set_yticklabels(row_labels)
    ax_bot.set_ylim(max(rows_min) + 6.0, min(rows_min) - 6.0)
    ax_bot.set_ylabel("aqueous-frame time [min]\n(time downward)", fontsize=13, fontweight="bold")
    ax_bot.set_xlabel("x-position [mm]", fontsize=13, fontweight="bold")
    ax_bot.tick_params(labelsize=11)
    ax_bot.set_xlim(x_min_mm, x_max_mm)
    ax_bot.grid(True, axis="y", alpha=0.25)
    ax_bot.grid(True, axis="x", alpha=0.13)

    legend_handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=colour, markeredgecolor="black",
            markersize=8.5, label=label,
        )
        for _, _, label, colour in DISTANCE_BINS_MM
    ]
    legend_loc = LEGEND_LOC_BY_EXPERIMENT.get(exp.name, DEFAULT_LEGEND_LOC)
    ax_bot.legend(
        handles=legend_handles,
        loc=legend_loc,
        fontsize=11.5, framealpha=0.94,
        title="Distance to nearest interface tick",
        title_fontsize=12.0,
        borderpad=0.55,
        labelspacing=0.45,
        handlelength=1.4,
        handletextpad=0.65,
        borderaxespad=0.8,
    )

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Driver
# =============================================================================

def main() -> None:
    for exp in EXPERIMENTS:
        if not exp.stats_json.is_file():
            print(f"[{exp.name}] skip: {exp.stats_json} not found")
            continue
        if not exp.contour_dir.is_dir():
            print(f"[{exp.name}] skip: {exp.contour_dir} not found")
            continue
        out_dir = RESULTS_DIR / exp.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "tick_correlation_early.png"
        print(f"[{exp.name}] writing {out_path}")
        plot_tick_correlation(exp, out_path)


if __name__ == "__main__":
    main()
