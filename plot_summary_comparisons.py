"""Cross-experiment summary plots for interface/finger matching.

This script is intentionally separate from the detailed per-experiment
scripts. It produces compact thesis-ready figures for comparing experiments
without repeating the same detailed plot five times.

Outputs
-------
<RESULTS_DIR>/Summary_plots/
    cross_experiment_match_summary.png
    wavelength_scatter_all_timepoints.png
    wavelength_scatter_early_window.png
    lateral_offset_summary.png
    summary_plot_values.csv
    wavelength_timepoint_values.csv
    lateral_offset_values.csv

Run
---
    python plot_summary_comparisons.py
"""
from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# Paths
# =============================================================================

BASE = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/ff_glass_beads")
HELPER_SCRIPT_DIR = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/Claude scripts")
sys.path.insert(0, str(HELPER_SCRIPT_DIR))

RESULTS_DIR = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/Match_analysis")
OUT_DIR = RESULTS_DIR / "Summary_plots"


from plot_finger_interface_match import (  # noqa: E402
    DPI,
    Experiment,
    NULL_SEED,
    alive_paths_x,
    chance_pct,
    default_contour_dir,
    default_stats_json,
    load_statistics,
    match_pct,
    median_spacing_m,
    process_experiment,
    snap_to_frame,
)


# =============================================================================
# Experiments
# =============================================================================

EXPERIMENTS: list[Experiment] = [
    Experiment(
        name="ex1", label="ex1", chemistry="0.75 mM BTB",
        color="#1f77b4",
        stats_json=default_stats_json("ex1"),
        contour_dir=default_contour_dir("ex1"),
        target_minutes=[15, 45, 55, 65],  # ex1 lacks 25/35 min frames
        interface_frame_min=15,
    ),
    Experiment(
        name="ex3", label="ex3", chemistry="0.75 mM BTB",
        color="#2ca02c",
        stats_json=default_stats_json("ex3"),
        contour_dir=default_contour_dir("ex3"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex6", label="ex6", chemistry="0.75 mM BTB",
        color="#17becf",
        stats_json=default_stats_json("ex6"),
        contour_dir=default_contour_dir("ex6"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex7", label="ex7", chemistry="0.075 mM BTB",
        color="#9467bd",
        stats_json=default_stats_json("ex7"),
        contour_dir=default_contour_dir("ex7"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex9", label="ex9", chemistry="0.075 mM BTB",
        color="#ff7f0e",
        stats_json=default_stats_json("ex9"),
        contour_dir=default_contour_dir("ex9"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
    Experiment(
        name="ex10", label="ex10", chemistry="benchmark",
        color="#d62728",
        stats_json=default_stats_json("ex10"),
        contour_dir=default_contour_dir("ex10"),
        target_minutes=[15, 25, 35, 45, 55, 65],
        interface_frame_min=15,
    ),
]


# =============================================================================
# Parameters
# =============================================================================

MATCH_DELTAS_M = (0.005, 0.010)
MATCH_DELTA_LABELS = {0.005: "5 mm", 0.010: "10 mm"}

OFFSET_RANGE_MM = (-10.0, 10.0)
OFFSET_STEP_MM = 1.0
OFFSET_MATCH_DELTA_M = 0.005

BAR_COLOUR_5MM = "#4C78A8"
BAR_COLOUR_10MM = "#F58518"
CHANCE_COLOUR = "#BDBDBD"


# =============================================================================
# Data containers
# =============================================================================

@dataclass
class Summary:
    experiment: str
    chemistry: str
    color: str
    lambda_interface_mm: float
    lambda_aqueous_mean_mm: float
    match_mean: dict[float, float]
    chance: dict[float, float]
    offset_mean_mm: float
    offset_sd_mm: float


# =============================================================================
# Calculations
# =============================================================================

def ordered_results():
    out = []
    for exp in EXPERIMENTS:
        if not exp.stats_json.is_file():
            print(f"[{exp.name}] skip: missing statistics file")
            continue
        print(f"[{exp.name}] processing")
        res = process_experiment(exp)
        if res is not None:
            out.append((exp, res))
    return out


def mean_match_for_delta(res, delta_m: float) -> float:
    vals = [match_pct(xs, res.refs["all_ticks"], delta_m) for xs in res.aqueous_xs]
    return float(np.nanmean(vals))


def chance_for_delta(res, delta_m: float, seed_offset: int) -> float:
    rng = np.random.default_rng(NULL_SEED + seed_offset)
    return chance_pct(res.refs["all_ticks"], res.x_min, res.x_max, delta_m, rng)


def lateral_offsets_for_result(res) -> list[tuple[float, float]]:
    """Return [(target_minute, peak_dx_mm), ...] for early aqueous frames."""
    offsets_m = np.arange(
        OFFSET_RANGE_MM[0],
        OFFSET_RANGE_MM[1] + OFFSET_STEP_MM,
        OFFSET_STEP_MM,
    ) / 1000.0
    vals: list[tuple[float, float]] = []
    refs = res.refs["all_ticks"]
    for minute, xs in zip(res.aqueous_minutes, res.aqueous_xs):
        if xs.size == 0:
            continue
        scores = []
        for dx in offsets_m:
            shifted = xs + dx
            in_roi = (shifted >= res.x_min) & (shifted <= res.x_max)
            if not np.any(in_roi):
                scores.append(np.nan)
                continue
            scores.append(match_pct(shifted[in_roi], refs, OFFSET_MATCH_DELTA_M))
        scores = np.asarray(scores, dtype=float)
        if np.all(np.isnan(scores)):
            continue
        i = int(np.nanargmax(scores))
        vals.append((float(minute), float(offsets_m[i] * 1000.0)))
    return vals


def wavelength_points_for_experiment(exp: Experiment) -> list[dict[str, float | str]]:
    """Use every available frame: lambda(interface at t) vs lambda(aqueous at t)."""
    data = load_statistics(exp.stats_json)
    rows: list[dict[str, float | str]] = []
    for t_s in data["times"]:
        t_min = float(t_s) / 60.0
        iface_x = alive_paths_x(data["interface_paths"]["storage"], float(t_s))
        aq_x = alive_paths_x(data["paths"]["storage"], float(t_s))
        lam_i = median_spacing_m(iface_x)
        lam_a = median_spacing_m(aq_x)
        if not np.isfinite(lam_i) or not np.isfinite(lam_a):
            continue
        rows.append({
            "experiment": exp.name,
            "chemistry": exp.chemistry,
            "time_min": t_min,
            "lambda_interface_mm": lam_i * 1000.0,
            "lambda_aqueous_mm": lam_a * 1000.0,
        })
    return rows


def early_wavelength_points_for_result(exp: Experiment, res) -> list[dict[str, float | str]]:
    """Interface wavelength fixed at the reference frame vs aqueous spacing
    at the early target frames used for the match analysis."""
    lam_i = res.lambda_ref["all_ticks"] * 1000.0
    rows: list[dict[str, float | str]] = []
    for req_min, actual_min, aq_x in zip(
        res.aqueous_minutes,
        res.aqueous_minutes_snapped,
        res.aqueous_xs,
    ):
        lam_a = median_spacing_m(aq_x)
        if not np.isfinite(lam_i) or not np.isfinite(lam_a):
            continue
        rows.append({
            "experiment": exp.name,
            "chemistry": exp.chemistry,
            "target_min": float(req_min),
            "actual_min": float(actual_min),
            "lambda_interface_mm": lam_i,
            "lambda_aqueous_mm": lam_a * 1000.0,
        })
    return rows


def build_summary(results) -> tuple[list[Summary], list[dict], list[dict], list[dict]]:
    summaries: list[Summary] = []
    wavelength_rows: list[dict] = []
    early_wavelength_rows: list[dict] = []
    offset_rows: list[dict] = []

    for idx, (exp, res) in enumerate(results):
        match_mean = {
            d: mean_match_for_delta(res, d)
            for d in MATCH_DELTAS_M
        }
        chance = {
            d: chance_for_delta(res, d, seed_offset=100 * idx + int(d * 100000))
            for d in MATCH_DELTAS_M
        }
        offsets = lateral_offsets_for_result(res)
        offset_values = np.asarray([v for _, v in offsets], dtype=float)
        offset_mean = float(np.nanmean(offset_values)) if offset_values.size else float("nan")
        offset_sd = float(np.nanstd(offset_values, ddof=1)) if offset_values.size > 1 else float("nan")

        for minute, offset_mm in offsets:
            offset_rows.append({
                "experiment": exp.name,
                "chemistry": exp.chemistry,
                "target_min": minute,
                "peak_offset_mm": offset_mm,
            })

        wrows = wavelength_points_for_experiment(exp)
        wavelength_rows.extend(wrows)
        early_wavelength_rows.extend(early_wavelength_points_for_result(exp, res))
        aq_lams = [float(r["lambda_aqueous_mm"]) for r in wrows]

        summaries.append(
            Summary(
                experiment=exp.name,
                chemistry=exp.chemistry,
                color=exp.color,
                lambda_interface_mm=res.lambda_ref["all_ticks"] * 1000.0,
                lambda_aqueous_mean_mm=float(np.nanmean(aq_lams)) if aq_lams else float("nan"),
                match_mean=match_mean,
                chance=chance,
                offset_mean_mm=offset_mean,
                offset_sd_mm=offset_sd,
            )
        )

    return summaries, wavelength_rows, early_wavelength_rows, offset_rows


# =============================================================================
# Plots
# =============================================================================

def plot_match_summary(summaries: list[Summary], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    x = np.arange(len(summaries))
    labels = [s.experiment for s in summaries]
    colours = {0.005: BAR_COLOUR_5MM, 0.010: BAR_COLOUR_10MM}

    for ax, delta in zip(axes, MATCH_DELTAS_M):
        observed = [s.match_mean[delta] for s in summaries]
        chance_vals = [s.chance[delta] for s in summaries]
        width = 0.36
        ax.bar(
            x - width / 2,
            observed,
            width=width,
            color=colours[delta],
            edgecolor="black",
            linewidth=0.6,
            label=f"observed ({MATCH_DELTA_LABELS[delta]})",
        )
        ax.bar(
            x + width / 2,
            chance_vals,
            width=width,
            color=CHANCE_COLOUR,
            edgecolor="black",
            linewidth=0.6,
            hatch="///",
            label="chance",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 105)
        ax.set_title(f"Delta = {MATCH_DELTA_LABELS[delta]}", fontsize=10)
        ax.set_xlabel("experiment")
        ax.grid(True, axis="y", alpha=0.28)
        ax.legend(fontsize=8.5, framealpha=0.95, loc="lower right")

    axes[0].set_ylabel("mean match [%]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_wavelength_scatter(rows: list[dict], summaries: list[Summary], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    colour_map = {s.experiment: s.color for s in summaries}
    for s in summaries:
        pts = [r for r in rows if r["experiment"] == s.experiment]
        if not pts:
            continue
        xi = np.asarray([float(r["lambda_interface_mm"]) for r in pts])
        yi = np.asarray([float(r["lambda_aqueous_mm"]) for r in pts])
        order = np.argsort([float(r["time_min"]) for r in pts])
        ax.plot(xi[order], yi[order], color=s.color, linewidth=0.9, alpha=0.25)
        ax.scatter(
            xi, yi,
            s=34,
            color=s.color,
            edgecolor="black",
            linewidth=0.35,
            alpha=0.78,
            label=s.experiment,
        )

    all_x = np.asarray([float(r["lambda_interface_mm"]) for r in rows])
    all_y = np.asarray([float(r["lambda_aqueous_mm"]) for r in rows])
    lo = float(np.nanmin([all_x.min(), all_y.min()])) - 2.0
    hi = float(np.nanmax([all_x.max(), all_y.max()])) + 2.0
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("interface spacing, lambda [mm]")
    ax.set_ylabel("aqueous-finger spacing, lambda [mm]")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.5, framealpha=0.95, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_early_wavelength_scatter(rows: list[dict], summaries: list[Summary], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    markers = {25.0: "o", 35.0: "s", 45.0: "^", 55.0: "D", 65.0: "P"}

    for s in summaries:
        pts = [r for r in rows if r["experiment"] == s.experiment]
        if not pts:
            continue
        for r in pts:
            t = float(r["target_min"])
            ax.scatter(
                float(r["lambda_interface_mm"]),
                float(r["lambda_aqueous_mm"]),
                s=46,
                marker=markers.get(t, "o"),
                color=s.color,
                edgecolor="black",
                linewidth=0.45,
                alpha=0.86,
            )
        xi = np.asarray([float(r["lambda_interface_mm"]) for r in pts])
        yi = np.asarray([float(r["lambda_aqueous_mm"]) for r in pts])
        order = np.argsort([float(r["target_min"]) for r in pts])
        ax.plot(xi[order], yi[order], color=s.color, linewidth=0.9, alpha=0.25)

    all_x = np.asarray([float(r["lambda_interface_mm"]) for r in rows])
    all_y = np.asarray([float(r["lambda_aqueous_mm"]) for r in rows])
    lo = float(np.nanmin([all_x.min(), all_y.min()])) - 2.0
    hi = float(np.nanmax([all_x.max(), all_y.max()])) + 2.0
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("interface spacing at 15 min, lambda [mm]")
    ax.set_ylabel("aqueous-finger spacing, lambda [mm]")
    ax.grid(True, alpha=0.28)

    exp_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=s.color,
                   markeredgecolor="black", markersize=6, label=s.experiment)
        for s in summaries
        if any(r["experiment"] == s.experiment for r in rows)
    ]
    exp_legend = ax.legend(handles=exp_handles, fontsize=8.5, framealpha=0.95, loc="upper left")
    ax.add_artist(exp_legend)
    time_handles = [
        plt.Line2D([0], [0], marker=m, color="none", markerfacecolor="0.75",
                   markeredgecolor="black", markersize=6, label=f"{int(t)} min")
        for t, m in markers.items()
        if any(abs(float(r["target_min"]) - t) < 1e-9 for r in rows)
    ]
    ax.legend(handles=time_handles, fontsize=8.0, framealpha=0.95, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_lateral_offset(offset_rows: list[dict], summaries: list[Summary], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    x = np.arange(len(summaries))
    rng = np.random.default_rng(7)
    for i, s in enumerate(summaries):
        vals = np.asarray([
            float(r["peak_offset_mm"])
            for r in offset_rows
            if r["experiment"] == s.experiment
        ])
        if vals.size == 0:
            continue
        jitter = rng.uniform(-0.08, 0.08, size=vals.size)
        ax.scatter(
            np.full(vals.size, x[i]) + jitter,
            vals,
            color=s.color,
            edgecolor="black",
            linewidth=0.35,
            s=42,
            alpha=0.9,
            zorder=3,
        )
        mean = float(np.nanmean(vals))
        sd = float(np.nanstd(vals, ddof=1)) if vals.size > 1 else 0.0
        ax.errorbar(
            x[i],
            mean,
            yerr=sd,
            fmt="D",
            color="black",
            ecolor="black",
            elinewidth=1.15,
            capsize=4,
            markersize=5,
            zorder=4,
        )

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels([s.experiment for s in summaries])
    ax.set_xlabel("experiment")
    ax.set_ylabel("peak lateral offset, delta x [mm]")
    ax.grid(True, axis="y", alpha=0.28)
    legend_items = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="0.65",
                   markeredgecolor="black", markersize=6, label="timepoint"),
        plt.Line2D([0], [0], marker="D", color="black", markersize=5,
                   label="mean +/- SD"),
    ]
    ax.legend(handles=legend_items, fontsize=8.5, framealpha=0.95, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# CSV
# =============================================================================

def write_summary_csv(summaries: list[Summary], out_path: Path) -> None:
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "experiment", "chemistry",
            "match_mean_5mm_pct", "chance_5mm_pct",
            "match_mean_10mm_pct", "chance_10mm_pct",
            "lambda_interface_mm", "lambda_aqueous_mean_all_frames_mm",
            "lateral_offset_mean_mm", "lateral_offset_sd_mm",
        ])
        for s in summaries:
            w.writerow([
                s.experiment, s.chemistry,
                f"{s.match_mean[0.005]:.2f}", f"{s.chance[0.005]:.2f}",
                f"{s.match_mean[0.010]:.2f}", f"{s.chance[0.010]:.2f}",
                f"{s.lambda_interface_mm:.2f}",
                f"{s.lambda_aqueous_mean_mm:.2f}",
                f"{s.offset_mean_mm:.2f}",
                f"{s.offset_sd_mm:.2f}" if np.isfinite(s.offset_sd_mm) else "nan",
            ])


def write_rows_csv(rows: list[dict], out_path: Path, fieldnames: list[str]) -> None:
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


# =============================================================================
# Driver
# =============================================================================

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = ordered_results()
    summaries, wavelength_rows, early_wavelength_rows, offset_rows = build_summary(results)

    plot_match_summary(summaries, OUT_DIR / "cross_experiment_match_summary.png")
    plot_wavelength_scatter(summaries=summaries, rows=wavelength_rows,
                            out_path=OUT_DIR / "wavelength_scatter_all_timepoints.png")
    plot_early_wavelength_scatter(
        summaries=summaries,
        rows=early_wavelength_rows,
        out_path=OUT_DIR / "wavelength_scatter_early_window.png",
    )
    plot_lateral_offset(offset_rows, summaries, OUT_DIR / "lateral_offset_summary.png")

    write_summary_csv(summaries, OUT_DIR / "summary_plot_values.csv")
    write_rows_csv(
        wavelength_rows,
        OUT_DIR / "wavelength_timepoint_values.csv",
        ["experiment", "chemistry", "time_min", "lambda_interface_mm", "lambda_aqueous_mm"],
    )
    write_rows_csv(
        early_wavelength_rows,
        OUT_DIR / "wavelength_early_window_values.csv",
        ["experiment", "chemistry", "target_min", "actual_min", "lambda_interface_mm", "lambda_aqueous_mm"],
    )
    write_rows_csv(
        offset_rows,
        OUT_DIR / "lateral_offset_values.csv",
        ["experiment", "chemistry", "target_min", "peak_offset_mm"],
    )
    print(f"[summary] wrote plots and CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
