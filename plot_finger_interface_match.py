"""Match analysis: how well aqueous-CO2 finger positions line up with
gas-cap interface features over time.

Definitions (kept deliberately simple for the MSc thesis)
---------------------------------------------------------
Match %       Fraction of aqueous fingers (alive at time t) whose
              x-position is within ±delta of *any* interface
              reference feature. Reported as a percentage.

Chance %      Same calculation, but with aqueous x-positions drawn
              uniformly at random across the ROI. Tells you how big a
              match % you'd get by pure coincidence given how many
              reference features there are and how wide the ROI is.

Excess %      Match % minus chance %. The "alignment signal" above
              chance. Used to pick a natural delta from the data: it
              peaks at the typical alignment scale.

Wavelength    Median spacing between adjacent sorted x-positions of a
              feature set (interface ticks, deepest troughs, or
              aqueous fingers at time t). One number with units of
              metres.

Reference feature sets compared
-------------------------------
1. "all ticks"       — every interface_paths tick at the reference
                       frame (dense; tens of points across the ROI).
2. "top-10 troughs"  — the 10 most prominent troughs of the contour
                       y(x), i.e. the 10 deepest "fjords" of the
                       gas cap.
3. "top-5 troughs"   — same, top 5.

Outputs per experiment in ``<RESULTS_DIR>/<exp_name>/``
  match_vs_time.png       Headline figure (Fig A).
  match_vs_delta.png      Sensitivity / natural-delta figure (Fig B).
  wavelength.png          Median-spacing comparison (Fig C).
  summary.csv             Per-frame numbers behind Fig A.

Plus combined outputs in ``<RESULTS_DIR>/cross/``
  match_vs_time_all.png   Cross-experiment comparison (Fig D).
  summary_all.csv         One row per experiment with the headline
                          numbers and the wavelengths.

Adding an experiment
--------------------
Append (or uncomment) an ``Experiment`` entry in the ``EXPERIMENTS``
list below. The standard paths
``<BASE>/Analysis_<name>/fingers/statistics.json`` and
``<BASE>/Analysis_<name>/fingers/interface-contour-npy/storage`` are
expected; if your data lives elsewhere, set the fields explicitly.

Run
----
    python plot_finger_interface_match.py
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.signal import find_peaks


# =============================================================================
# Paths
# =============================================================================

BASE = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/ff_glass_beads")

# Where every result lands. Change this one line to redirect everything.
RESULTS_DIR = Path("/Users/thomaskarlsen/Documents/UIB/Energi/H25/Match_analysis")


def analysis_dir(ex: str) -> Path:
    # Experiment 7 uses a corrected 15 min baseline merged from Analysis_ex7_test.
    if ex == "ex7":
        return BASE / "Analysis_ex7_corrected"
    return BASE / f"Analysis_{ex}"


def default_stats_json(ex: str) -> Path:
    return analysis_dir(ex) / "fingers" / "statistics.json"


def default_contour_dir(ex: str) -> Path:
    return analysis_dir(ex) / "fingers" / "interface-contour-npy" / "storage"


# =============================================================================
# Experiments
# =============================================================================

@dataclass
class Experiment:
    name: str                  # short id, used for folder names ("ex1", "ex3", ...)
    label: str                 # for figure legends, e.g. "ex1 (0.75 mM BTB)"
    chemistry: str             # group key (for cross-experiment colouring)
    color: str                 # line colour in Fig D
    stats_json: Path
    contour_dir: Path
    target_minutes: list[float]   # interface_frame_min must be the first entry
    interface_frame_min: float


EXPERIMENTS: list[Experiment] = [
    Experiment(
        name="ex1", label="ex1 (0.75 mM BTB)", chemistry="0.75 mM BTB",
        color="#1f77b4",
        stats_json=default_stats_json("ex1"),
        contour_dir=default_contour_dir("ex1"),
        target_minutes=[15, 45, 55, 65],          # ex1 lacks 25/35 frames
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
        name="ex7", label="ex7 (0.075 mM BTB)", chemistry="0.075 mM BTB",
        color="#9467bd",
        stats_json=default_stats_json("ex7"),
        contour_dir=default_contour_dir("ex7"),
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
        name="ex10", label="ex10 (0.14mM BTB + 0.43mM MRe)", chemistry="benchmark",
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

# Two delta values are reported in the headline figure (Fig A) as
# columns. Express in metres. Default = 1 cm (physical) and 2 cm
# (robustness check).
DELTAS_M = (0.010, 0.020)

# Sensitivity sweep range and resolution for Fig B (the "natural delta"
# plot). 1 mm to 50 mm in 50 steps.
SWEEP_DELTAS_M = np.linspace(0.001, 0.05, 50)

# Reference feature sets to compare.
TOP_N_OPTIONS = (10, 5)         # also "all ticks" implicitly

# If False (recommended), the headline match-vs-time and match-vs-delta
# plots show only the "all interface ticks" reference; the top-N
# references still appear in summary.csv. Flip to True to overlay them.
INCLUDE_TOP_N_IN_PLOTS = False

# Contour binning / trough detection
CONTOUR_BINS = 600

# Chance baseline = uniform random x across the ROI. NULL_N_SAMPLES
# large enough that the chance estimate is much tighter than any
# observed value so the chance curve is essentially noise-free.
NULL_N_SAMPLES = 20000
NULL_SEED = 0

# Warn if a target_minute is more than this far from the nearest
# available frame in times[].
SNAP_TOLERANCE_MIN = 5.0

# -----------------------------------------------------------------------------
# match_vs_time extended view
# -----------------------------------------------------------------------------
# The match_vs_time plot uses *every* available frame after the interface
# reference, with each frame's actual minute snapped onto a fixed ladder
# (15, 25, 35, ..., up to LADDER_MAX_MIN). Other plots (lateral_offset,
# finger_dynamics, etc.) still use the targeted `target_minutes` only.
LADDER_START_MIN = 15.0
LADDER_STEP_MIN = 10.0
LADDER_MAX_MIN = 245.0           # 15 → 245 by 10 covers up to 4 h 5 min

# -----------------------------------------------------------------------------
# Analysis A: lateral-offset (cross-correlation) test
# -----------------------------------------------------------------------------
# For each aqueous frame, shift every finger x by Δx in this range and
# recompute match % against the interface reference. Peak Δx = how far
# the aqueous pattern is systematically offset from the interface.
OFFSET_RANGE_MM = (-10.0, 10.0)
OFFSET_STEP_MM = 1.0
OFFSET_DELTA_M = 0.005          # tolerance Δ used at every offset

# -----------------------------------------------------------------------------
# Analysis D: finger dynamics vs distance to nearest interface tick
# -----------------------------------------------------------------------------
# Only include fingers that nucleated within the first
# DYNAMICS_START_BEFORE_MIN minutes — this guarantees every finger has
# the same maximum potential follow-up time, so lifetime comparisons
# are not biased by late nucleators.
DYNAMICS_START_BEFORE_MIN = 60.0

# Distance bin edges in millimetres. Each finger goes into the bin
# matching its nucleation x's distance to the nearest interface tick at
# the reference frame.
DYNAMICS_DISTANCE_BIN_EDGES_MM = (0.0, 5.0, 10.0, 20.0, 50.0)

# Survival curve: report fraction of fingers still alive at each elapsed
# time since nucleation, up to this maximum. Set to None to use each
# experiment's own longest observation time.
DYNAMICS_SURVIVAL_MAX_MIN = 240.0


# =============================================================================
# Plot styling
# =============================================================================

DPI = 200

COLOR_ALL_TICKS = "#1f3a93"     # deep blue
COLOR_TOP10 = "#e67e22"         # orange
COLOR_TOP5 = "#c0392b"          # red
COLOR_CHANCE = "0.45"           # grey for chance baselines

REF_STYLES = {
    "all_ticks": dict(color=COLOR_ALL_TICKS, linewidth=1.8, marker="o", label="all interface ticks"),
    "top10":     dict(color=COLOR_TOP10,     linewidth=1.8, marker="s", label="top-10 deepest troughs"),
    "top5":      dict(color=COLOR_TOP5,      linewidth=1.8, marker="^", label="top-5 deepest troughs"),
}

CHANCE_KW = dict(color=COLOR_CHANCE, linestyle="--", linewidth=1.2)


# =============================================================================
# Data loading
# =============================================================================

def load_statistics(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def snap_to_frame(times_s: list[float], minute: float) -> tuple[int, float, float]:
    """Return (frame_index, snapped_minute, time_seconds) for the frame closest
    to ``minute``."""
    minutes = np.array(times_s) / 60.0
    idx = int(np.argmin(np.abs(minutes - minute)))
    return idx, float(minutes[idx]), float(times_s[idx])


def alive_paths_x(storage: dict, t_target_s: float, tol_s: float = 1.0) -> np.ndarray:
    """Return x-positions of every path alive at ``t_target_s`` (i.e. that
    has ``t_target_s`` in its ``time`` list)."""
    out = []
    for key, p in storage.items():
        if not key.startswith("path_"):
            continue
        ts = p["time"]
        for i, t in enumerate(ts):
            if abs(t - t_target_s) < tol_s:
                out.append(p["coordinates"][i][0])
                break
    return np.asarray(out)


def load_contour(npy_path: Path) -> np.ndarray:
    arr = np.load(npy_path, allow_pickle=True)
    if arr.ndim == 3:
        parts = [np.asarray(c, dtype=float) for c in arr]
        return np.concatenate(parts, axis=0)
    return np.asarray(arr, dtype=float)


def find_contour_for_frame(contour_dir: Path, frame_idx: int) -> Path:
    files = sorted(contour_dir.glob("*.npy"))
    if frame_idx >= len(files):
        raise IndexError(
            f"frame_idx={frame_idx} out of range: only {len(files)} contour files in {contour_dir}"
        )
    return files[frame_idx]


def deepest_troughs(npy_path: Path, x_min: float, x_max: float, n: int) -> np.ndarray:
    """Return x-positions of the ``n`` most prominent troughs (i.e. deepest
    gas-cap "fjords") in the interface contour at ``npy_path``.

    Bins x into ``CONTOUR_BINS`` bins, takes the minimum y per bin (the
    lowest point of the interface at that x), then runs
    ``scipy.signal.find_peaks`` on the negated profile and keeps the ``n``
    peaks with the largest prominence.
    """
    pts = load_contour(npy_path)
    x = pts[:, 0]; y = pts[:, 1]
    mask = np.isfinite(x) & np.isfinite(y) & (x >= x_min) & (x <= x_max)
    x, y = x[mask], y[mask]
    if x.size == 0:
        return np.empty(0)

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
        return np.empty(0)
    ybin = np.interp(xc, xc[valid], ybin[valid])

    peaks, props = find_peaks(-ybin, prominence=0.0)
    if peaks.size == 0:
        return np.empty(0)
    proms = np.asarray(props["prominences"])
    order = np.argsort(-proms)
    top = peaks[order[: min(n, peaks.size)]]
    return np.sort(xc[top])


# =============================================================================
# Match / wavelength
# =============================================================================

def match_pct(xs: np.ndarray, refs: np.ndarray, delta: float) -> float:
    """% of points in xs whose distance to the nearest ref is <= delta."""
    if xs.size == 0 or refs.size == 0:
        return float("nan")
    refs_sorted = np.sort(refs)
    matched = 0
    for x in xs:
        i = np.searchsorted(refs_sorted, x)
        cand = []
        if i > 0:
            cand.append(refs_sorted[i - 1])
        if i < refs_sorted.size:
            cand.append(refs_sorted[i])
        if any(abs(x - c) <= delta for c in cand):
            matched += 1
    return 100.0 * matched / xs.size


def chance_pct(refs: np.ndarray, x_min: float, x_max: float, delta: float, rng) -> float:
    """% of uniform-random x in ROI that fall within delta of any ref.
    Equal to the fraction of ROI length covered by the union of
    [r-delta, r+delta] intervals (computed by Monte Carlo here)."""
    if refs.size == 0:
        return float("nan")
    xs = rng.uniform(x_min, x_max, size=NULL_N_SAMPLES)
    return match_pct(xs, refs, delta)


def median_spacing_m(xs: np.ndarray) -> float:
    if xs.size < 2:
        return float("nan")
    return float(np.median(np.diff(np.sort(xs))))


def nearest_distance_m(xs: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """For each x in ``xs`` return the unsigned distance to the nearest entry
    of ``refs``. Returns an empty array if ``refs`` is empty."""
    if refs.size == 0:
        return np.full(xs.size, np.nan)
    refs_sorted = np.sort(refs)
    out = np.empty(xs.size, dtype=float)
    for i, x in enumerate(xs):
        j = np.searchsorted(refs_sorted, x)
        cand = []
        if j > 0:
            cand.append(refs_sorted[j - 1])
        if j < refs_sorted.size:
            cand.append(refs_sorted[j])
        out[i] = min(abs(x - c) for c in cand)
    return out


# =============================================================================
# Per-experiment analysis
# =============================================================================

@dataclass
class DynamicsData:
    """Per-finger metrics for Analysis D. Every array has one entry per
    aqueous path in ``data["paths"]["storage"]``."""
    x_start_m: np.ndarray            # x at nucleation
    start_min: np.ndarray            # nucleation time, minutes
    end_min: np.ndarray              # last frame observed alive, minutes
    lifetime_min: np.ndarray         # end - start
    vert_travel_m: np.ndarray        # final vertical_travel_distance
    travel_m: np.ndarray             # final travel_distance (path length)
    dist_to_iface_mm: np.ndarray     # |x_start - nearest interface tick|


@dataclass
class ExpResults:
    name: str
    label: str
    chemistry: str
    color: str
    iface_frame_min: float                   # requested interface minute (e.g. 15)
    iface_frame_min_snapped: float           # actual frame minute used for lookup
    refs: dict[str, np.ndarray]              # "all_ticks" / "top10" / "top5" -> x[]
    aqueous_minutes: list[float]             # REQUESTED minutes, used as plot x-coords
    aqueous_minutes_snapped: list[float]     # actual frame minutes used for lookup
    aqueous_xs: list[np.ndarray]             # x positions of fingers alive at each frame
    # Headline: match% at each delta, for each ref set and each frame.
    #   match_pct[ref][delta_m] -> list aligned with aqueous_minutes
    match_pct: dict[str, dict[float, list[float]]]
    chance_pct: dict[str, dict[float, float]]
    # Sensitivity: avg-over-time match% as a function of delta, per ref.
    sweep_match_pct: dict[str, np.ndarray]   # shape (len(SWEEP_DELTAS_M),)
    sweep_chance_pct: dict[str, np.ndarray]
    # Wavelengths
    lambda_ref: dict[str, float]
    lambda_aqueous: list[float]              # one per aqueous_minutes
    x_min: float
    x_max: float
    # Extended match-vs-time data (every frame after the interface reference,
    # snapped to a clean ladder of timestamps; used only by plot_match_vs_time).
    all_aqueous_minutes: list[float] | None = None         # ladder-snapped labels
    all_aqueous_minutes_actual: list[float] | None = None  # actual frame minutes
    all_aqueous_xs: list[np.ndarray] | None = None
    all_match_pct: dict[str, dict[float, list[float]]] | None = None
    dynamics: "DynamicsData | None" = None   # populated below; used by Analysis D
    times_min: np.ndarray | None = None      # all frame times in minutes (for context)


def compute_dynamics(data: dict, refs_iface: np.ndarray) -> DynamicsData:
    """Build per-finger arrays of lifetime, vertical travel, total travel,
    and distance from nucleation x to the nearest interface tick. Uses every
    path in the JSON regardless of target_minutes — gives the largest
    possible sample for Analysis D."""
    storage = data["paths"]["storage"]
    x_starts: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    vert: list[float] = []
    travel: list[float] = []
    for key, p in storage.items():
        if not key.startswith("path_"):
            continue
        coords = p["coordinates"]
        if not coords:
            continue
        x_starts.append(float(coords[0][0]))
        starts.append(float(p["start"]) / 60.0)
        ends.append(float(p["end"]) / 60.0)
        vt = p.get("vertical_travel_distance") or [0.0]
        tt = p.get("travel_distance") or [0.0]
        vert.append(float(vt[-1]))
        travel.append(float(tt[-1]))
    x_starts_arr = np.asarray(x_starts)
    dist = nearest_distance_m(x_starts_arr, refs_iface) * 1000.0
    starts_arr = np.asarray(starts)
    ends_arr = np.asarray(ends)
    return DynamicsData(
        x_start_m=x_starts_arr,
        start_min=starts_arr,
        end_min=ends_arr,
        lifetime_min=ends_arr - starts_arr,
        vert_travel_m=np.asarray(vert),
        travel_m=np.asarray(travel),
        dist_to_iface_mm=dist,
    )


def process_experiment(exp: Experiment) -> ExpResults | None:
    if not exp.stats_json.is_file():
        print(f"[{exp.name}] skip: statistics.json not found")
        return None

    data = load_statistics(exp.stats_json)
    times_s = data["times"]
    roi = data["paths"]["storage"]["roi"]
    x_min = float(min(roi[0][0], roi[1][0]))
    x_max = float(max(roi[0][0], roi[1][0]))

    if exp.target_minutes[0] != exp.interface_frame_min:
        raise ValueError(f"[{exp.name}] target_minutes[0] must equal interface_frame_min")

    iface_idx, iface_min, iface_t_s = snap_to_frame(times_s, exp.interface_frame_min)

    # Reference sets
    refs: dict[str, np.ndarray] = {}
    refs["all_ticks"] = alive_paths_x(data["interface_paths"]["storage"], iface_t_s)
    if exp.contour_dir.is_dir():
        npy_path = find_contour_for_frame(exp.contour_dir, iface_idx)
        refs["top10"] = deepest_troughs(npy_path, x_min, x_max, 10)
        refs["top5"] = deepest_troughs(npy_path, x_min, x_max, 5)
    else:
        print(f"[{exp.name}] WARNING: contour dir missing, skipping top-N references")
        refs["top10"] = np.empty(0)
        refs["top5"] = np.empty(0)

    # Aqueous frames (skip the reference frame itself).
    # `aqueous_minutes` holds the requested target minutes (e.g. 25, 35, ...)
    # so every experiment is plotted on the same x-ladder regardless of the
    # actual frame timing. The snapped minute is reported in WARNINGs and
    # also saved alongside, for transparency about which frame was used.
    aqueous_minutes: list[float] = []
    aqueous_minutes_snapped: list[float] = []
    aqueous_xs: list[np.ndarray] = []
    for req in exp.target_minutes[1:]:
        _, snap_min, t_s = snap_to_frame(times_s, req)
        if abs(snap_min - req) > SNAP_TOLERANCE_MIN:
            print(f"[{exp.name}] WARNING: requested {req} min snapped to {snap_min:.2f} min")
        xs = alive_paths_x(data["paths"]["storage"], t_s)
        aqueous_minutes.append(float(req))
        aqueous_minutes_snapped.append(snap_min)
        aqueous_xs.append(xs)

    rng = np.random.default_rng(NULL_SEED)

    match_pct_dict: dict[str, dict[float, list[float]]] = {r: {d: [] for d in DELTAS_M} for r in refs}
    chance_pct_dict: dict[str, dict[float, float]] = {r: {} for r in refs}
    for ref_name, ref_xs in refs.items():
        for d in DELTAS_M:
            chance_pct_dict[ref_name][d] = chance_pct(ref_xs, x_min, x_max, d, rng)
        for xs in aqueous_xs:
            for d in DELTAS_M:
                match_pct_dict[ref_name][d].append(match_pct(xs, ref_xs, d))

    # Sensitivity sweep (averaged across aqueous frames for clarity)
    sweep_match: dict[str, np.ndarray] = {}
    sweep_chance: dict[str, np.ndarray] = {}
    for ref_name, ref_xs in refs.items():
        if ref_xs.size == 0:
            sweep_match[ref_name] = np.full_like(SWEEP_DELTAS_M, np.nan, dtype=float)
            sweep_chance[ref_name] = np.full_like(SWEEP_DELTAS_M, np.nan, dtype=float)
            continue
        m_vals = []
        c_vals = []
        for d in SWEEP_DELTAS_M:
            ms = [match_pct(xs, ref_xs, d) for xs in aqueous_xs]
            m_vals.append(float(np.nanmean(ms)))
            c_vals.append(chance_pct(ref_xs, x_min, x_max, d, rng))
        sweep_match[ref_name] = np.asarray(m_vals)
        sweep_chance[ref_name] = np.asarray(c_vals)

    lambda_ref = {r: median_spacing_m(xs) for r, xs in refs.items()}
    lambda_aqueous = [median_spacing_m(xs) for xs in aqueous_xs]

    dynamics = compute_dynamics(data, refs["all_ticks"])
    times_min = np.asarray(times_s, dtype=float) / 60.0

    # --- Extended "all available frames" dataset for plot_match_vs_time ---
    # Skip the interface reference frame; snap every other frame to the
    # nearest tick on the (LADDER_START_MIN, LADDER_STEP_MIN, LADDER_MAX_MIN)
    # ladder so plots from different experiments share an x-axis.
    def _snap_to_ladder(actual_min: float) -> float:
        k = round((actual_min - LADDER_START_MIN) / LADDER_STEP_MIN)
        label = LADDER_START_MIN + LADDER_STEP_MIN * k
        return float(min(max(label, LADDER_START_MIN), LADDER_MAX_MIN))

    all_aq_minutes: list[float] = []
    all_aq_actual: list[float] = []
    all_aq_xs: list[np.ndarray] = []
    for i, t in enumerate(times_s):
        if i == iface_idx:
            continue
        actual = float(t) / 60.0
        if actual > LADDER_MAX_MIN + LADDER_STEP_MIN / 2.0:
            continue   # past the ladder; ignore
        all_aq_minutes.append(_snap_to_ladder(actual))
        all_aq_actual.append(actual)
        all_aq_xs.append(alive_paths_x(data["paths"]["storage"], float(t)))

    all_match: dict[str, dict[float, list[float]]] = {
        r: {d: [] for d in DELTAS_M} for r in refs
    }
    for ref_name, ref_xs in refs.items():
        for xs in all_aq_xs:
            for d in DELTAS_M:
                all_match[ref_name][d].append(match_pct(xs, ref_xs, d))

    return ExpResults(
        name=exp.name, label=exp.label, chemistry=exp.chemistry, color=exp.color,
        iface_frame_min=float(exp.interface_frame_min),
        iface_frame_min_snapped=iface_min,
        refs=refs,
        aqueous_minutes=aqueous_minutes,
        aqueous_minutes_snapped=aqueous_minutes_snapped,
        aqueous_xs=aqueous_xs,
        match_pct=match_pct_dict, chance_pct=chance_pct_dict,
        sweep_match_pct=sweep_match, sweep_chance_pct=sweep_chance,
        lambda_ref=lambda_ref, lambda_aqueous=lambda_aqueous,
        x_min=x_min, x_max=x_max,
        all_aqueous_minutes=all_aq_minutes,
        all_aqueous_minutes_actual=all_aq_actual,
        all_aqueous_xs=all_aq_xs,
        all_match_pct=all_match,
        dynamics=dynamics, times_min=times_min,
    )


# =============================================================================
# Plots
# =============================================================================

def _selected_refs() -> tuple[str, ...]:
    return ("all_ticks", "top10", "top5") if INCLUDE_TOP_N_IN_PLOTS else ("all_ticks",)


def plot_match_vs_time(res: ExpResults, out_path: Path) -> None:
    """Match % vs time for *every* available frame after the interface
    reference. X-axis is the snapped ladder (15, 25, 35, ..., LADDER_MAX_MIN)."""
    if res.all_aqueous_minutes is None or res.all_match_pct is None:
        print(f"[{res.name}] plot_match_vs_time: no extended-frame data, skipping")
        return

    x_labels = res.all_aqueous_minutes
    fig, axes = plt.subplots(1, len(DELTAS_M),
                             figsize=(8.0 * len(DELTAS_M), 4.4), sharey=True)
    if len(DELTAS_M) == 1:
        axes = [axes]
    for ax, delta in zip(axes, DELTAS_M):
        for ref_name in _selected_refs():
            ys = res.all_match_pct[ref_name][delta]
            style = REF_STYLES[ref_name]
            ax.plot(x_labels, ys, **style, markersize=5, zorder=3)
            ax.axhline(res.chance_pct[ref_name][delta], **CHANCE_KW)
        ax.set_xlabel("aqueous-frame time [min]")
        ax.set_title(f"Δ = {delta*1000:g} mm")
        ax.set_ylim(0, 105)
        ax.set_xlim(LADDER_START_MIN, LADDER_MAX_MIN)
        # Major ticks every 30 min, minor every 10 min for readability.
        ax.set_xticks(np.arange(LADDER_START_MIN, LADDER_MAX_MIN + 1, 30))
        ax.set_xticks(np.arange(LADDER_START_MIN, LADDER_MAX_MIN + 1, 10), minor=True)
        ax.grid(True, alpha=0.3, which="major")
        ax.grid(True, alpha=0.15, which="minor")
    axes[0].set_ylabel("match %")

    handles = []
    for ref_name in _selected_refs():
        style = REF_STYLES[ref_name]
        handles.append(Line2D([0], [0], color=style["color"],
                              marker=style["marker"], linewidth=style["linewidth"],
                              label=style["label"]))
    handles.append(Line2D([0], [0], **CHANCE_KW, label="chance baseline"))
    # Place the legend outside the right edge so it never overlaps data.
    axes[-1].legend(handles=handles, loc="center left",
                    bbox_to_anchor=(1.02, 0.5), fontsize=9, framealpha=0.95)

    fig.suptitle(
        f"{res.label}: match % vs time  "
        f"(interface reference at t = {res.iface_frame_min:g} min)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_match_vs_delta(res: ExpResults, out_path: Path) -> None:
    fig, (ax_match, ax_excess) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    deltas_mm = SWEEP_DELTAS_M * 1000

    # Left panel: solid = match (observed), dashed = chance (random aqueous x).
    for ref_name in _selected_refs():
        style = REF_STYLES[ref_name]
        ax_match.plot(deltas_mm, res.sweep_match_pct[ref_name],
                      color=style["color"], linewidth=style["linewidth"],
                      label=f"observed — {style['label']}")
        ax_match.plot(deltas_mm, res.sweep_chance_pct[ref_name],
                      color=style["color"], linewidth=1.2, linestyle="--",
                      alpha=0.7,
                      label=f"chance — {style['label']}")
    ax_match.set_xlabel("tolerance Δ [mm]")
    ax_match.set_ylabel("match %  (mean across aqueous frames)")
    ax_match.set_title("Observed vs chance match % across Δ")
    ax_match.set_ylim(0, 105)
    ax_match.grid(True, alpha=0.3)
    ax_match.legend(fontsize=9, loc="lower right", framealpha=0.95)

    # Right panel: excess = observed - chance. Peak Δ = natural alignment scale.
    natural_deltas_mm = {}
    for ref_name in _selected_refs():
        style = REF_STYLES[ref_name]
        excess = res.sweep_match_pct[ref_name] - res.sweep_chance_pct[ref_name]
        ax_excess.plot(deltas_mm, excess,
                       color=style["color"], linewidth=style["linewidth"],
                       label=style["label"])
        if np.any(np.isfinite(excess)):
            i = int(np.nanargmax(excess))
            natural_deltas_mm[ref_name] = (deltas_mm[i], excess[i])
            ax_excess.axvline(deltas_mm[i], color=style["color"],
                              linestyle=":", alpha=0.6)
    ax_excess.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax_excess.set_xlabel("tolerance Δ [mm]")
    ax_excess.set_ylabel("excess match %  (observed − chance)")
    ax_excess.set_title("Excess vs Δ — peak Δ = natural alignment scale")
    ax_excess.grid(True, alpha=0.3)

    # Natural Δ annotation as the legend itself, top-right corner.
    handles = []
    for ref_name, (dmm, e) in natural_deltas_mm.items():
        style = REF_STYLES[ref_name]
        handles.append(Line2D([0], [0], color=style["color"], linewidth=style["linewidth"],
                              label=f"{style['label']}: Δ* = {dmm:.1f} mm  (excess {e:.1f} pp)"))
    if handles:
        ax_excess.legend(handles=handles, fontsize=9, loc="upper right", framealpha=0.95)

    fig.suptitle(
        f"{res.label}: sensitivity of match % to tolerance Δ",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_wavelength(res: ExpResults, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    aq = np.array(res.lambda_aqueous) * 1000.0    # mm
    ax.plot(res.aqueous_minutes, aq, color="#7f7f7f", marker="o", linewidth=1.8,
            markersize=6, label="aqueous fingers (median spacing)")
    for ref_name in _selected_refs():
        lam = res.lambda_ref[ref_name]
        if np.isfinite(lam):
            style = REF_STYLES[ref_name]
            ax.axhline(lam * 1000.0, color=style["color"], linewidth=1.4,
                       linestyle="--", alpha=0.9,
                       label=f"{style['label']}: λ = {lam*1000:.1f} mm")
    ax.set_xlabel("aqueous-frame time [min]")
    ax.set_ylabel("median adjacent spacing  λ  [mm]")
    ax.set_title(
        f"{res.label}: wavelength comparison  "
        f"(interface at t = {res.iface_frame_min:g} min)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="center left",
              bbox_to_anchor=(1.02, 0.5), framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_cross_experiment(all_res: list[ExpResults], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(DELTAS_M),
                             figsize=(6.5 * len(DELTAS_M), 4.6), sharey=True)
    if len(DELTAS_M) == 1:
        axes = [axes]
    for ax, delta in zip(axes, DELTAS_M):
        for res in all_res:
            ys = res.match_pct["all_ticks"][delta]
            ax.plot(res.aqueous_minutes, ys,
                    color=res.color, marker="o", linewidth=1.8, markersize=6,
                    label=res.label)
            ax.axhline(res.chance_pct["all_ticks"][delta],
                       color=res.color, linestyle="--", linewidth=0.9, alpha=0.5)
        ax.set_xlabel("aqueous-frame time [min]")
        ax.set_title(f"Δ = {delta*1000:g} mm")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("match %")
    axes[-1].legend(fontsize=9, loc="center left",
                    bbox_to_anchor=(1.02, 0.5), framealpha=0.95)
    fig.suptitle(
        "Cross-experiment: match % vs time, reference = all interface ticks at 15 min  "
        "(dashed = each experiment's chance baseline)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Analysis A: lateral-offset plot
# -----------------------------------------------------------------------------

def plot_lateral_offset(res: ExpResults, out_path: Path) -> None:
    """For each aqueous frame, slide every finger x by Δx ∈ [-50, +50] mm and
    recompute match % against the 'all interface ticks' reference at fixed
    tolerance OFFSET_DELTA_M. The peak Δx is the lateral alignment offset:
    Δx = 0 means fingers sit on troughs; Δx != 0 means they sit a constant
    distance to one side.
    """
    refs = res.refs["all_ticks"]
    offsets_m = np.arange(OFFSET_RANGE_MM[0], OFFSET_RANGE_MM[1] + OFFSET_STEP_MM,
                          OFFSET_STEP_MM) / 1000.0
    offsets_mm = offsets_m * 1000.0

    fig, ax = plt.subplots(figsize=(10, 5))

    # Chance baseline at the fixed Δ. Shift doesn't change chance, so one line.
    chance = res.chance_pct["all_ticks"].get(OFFSET_DELTA_M)
    if chance is None:
        rng = np.random.default_rng(NULL_SEED)
        chance = chance_pct(refs, res.x_min, res.x_max, OFFSET_DELTA_M, rng)
    ax.axhline(chance, color=COLOR_CHANCE, linestyle="--", linewidth=1.2,
               label=f"chance ({chance:.1f}%)")

    cmap = plt.colormaps["viridis"]
    peaks_log: list[tuple[float, float]] = []
    n_frames = max(len(res.aqueous_minutes), 1)
    for i, (m, xs) in enumerate(zip(res.aqueous_minutes, res.aqueous_xs)):
        if xs.size == 0:
            continue
        vals = np.full_like(offsets_m, np.nan, dtype=float)
        for j, dx in enumerate(offsets_m):
            shifted = xs + dx
            in_roi = (shifted >= res.x_min) & (shifted <= res.x_max)
            if not in_roi.any():
                continue
            vals[j] = match_pct(shifted[in_roi], refs, OFFSET_DELTA_M)
        if not np.any(np.isfinite(vals)):
            continue
        color = cmap(i / max(1, n_frames - 1))
        ax.plot(offsets_mm, vals, color=color, linewidth=1.7,
                label=f"t = {m:g} min")
        j_peak = int(np.nanargmax(vals))
        ax.plot([offsets_mm[j_peak]], [vals[j_peak]],
                marker="o", markersize=7, markeredgecolor="black",
                markerfacecolor=color, zorder=5)
        peaks_log.append((m, offsets_mm[j_peak]))

    ax.axvline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("lateral shift Δx applied to aqueous fingers [mm]")
    ax.set_ylabel(f"match % at tolerance Δ = {OFFSET_DELTA_M*1000:g} mm")
    ax.set_title(
        f"{res.label}: lateral-offset test "
        f"(peak Δx near 0 = fingers sit on interface ticks)"
    )
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5),
              framealpha=0.95)

    if peaks_log:
        lines = ["peak shift per frame:"]
        for m, p in peaks_log:
            lines.append(f"  t = {m:g} min  →  Δx* = {p:+.1f} mm")
        ax.text(0.02, 0.02, "\n".join(lines), transform=ax.transAxes,
                fontsize=8, verticalalignment="bottom",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Analysis D: finger dynamics vs distance to nearest interface tick
# -----------------------------------------------------------------------------

def _distance_bin_labels() -> list[str]:
    edges = list(DYNAMICS_DISTANCE_BIN_EDGES_MM)
    return [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(len(edges) - 1)]


def _distance_bin_indices(dist_mm: np.ndarray) -> np.ndarray:
    edges = np.asarray(DYNAMICS_DISTANCE_BIN_EDGES_MM)
    idx = np.digitize(dist_mm, edges) - 1
    # Anything outside [edges[0], edges[-1]] -> -1 (excluded).
    idx[idx < 0] = -1
    idx[idx >= len(edges) - 1] = -1
    return idx


def plot_finger_dynamics(res: ExpResults, out_path: Path) -> None:
    """Three-panel figure for Analysis D.

    Only fingers nucleated within the first DYNAMICS_START_BEFORE_MIN minutes
    are included, so every finger has the same maximum potential follow-up
    time. Fingers are grouped by their nucleation-x distance to the nearest
    interface tick at the reference frame (the 'all interface ticks' set).

    Panel 1: mean final vertical travel distance per distance bin.
    Panel 2: mean lifetime per distance bin.
    Panel 3: empirical survival curves — fraction of fingers still alive at
             each elapsed time since their own nucleation — per distance bin.
    """
    dyn = res.dynamics
    if dyn is None or dyn.dist_to_iface_mm.size == 0:
        print(f"[{res.name}] plot_finger_dynamics: no dynamics data, skipping")
        return

    mask = (dyn.start_min <= DYNAMICS_START_BEFORE_MIN) & np.isfinite(dyn.dist_to_iface_mm)
    if not mask.any():
        print(f"[{res.name}] plot_finger_dynamics: no fingers satisfy filter, skipping")
        return

    d = dyn.dist_to_iface_mm[mask]
    lt = dyn.lifetime_min[mask]
    vt = dyn.vert_travel_m[mask] * 1000.0   # to mm
    bin_idx = _distance_bin_indices(d)
    labels = _distance_bin_labels()
    n_bins = len(labels)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    bin_palette = plt.colormaps["viridis"](np.linspace(0.0, 0.85, n_bins))

    # --- Panel 1: vertical travel ---
    ax = axes[0]
    means_vt, sems_vt, ns = [], [], []
    for b in range(n_bins):
        sel = bin_idx == b
        n = int(sel.sum())
        ns.append(n)
        means_vt.append(float(np.mean(vt[sel])) if n else np.nan)
        sems_vt.append(float(np.std(vt[sel]) / np.sqrt(n)) if n > 1 else 0.0)
    bars = ax.bar(labels, means_vt, yerr=sems_vt, capsize=5,
                  color=bin_palette, edgecolor="black", linewidth=0.4)
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                (bar.get_height() if np.isfinite(bar.get_height()) else 0) + 1,
                f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("nucleation distance to nearest interface tick [mm]")
    ax.set_ylabel("mean final vertical travel [mm]")
    ax.set_title("Vertical penetration vs distance to interface")
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: lifetime ---
    ax = axes[1]
    means_lt, sems_lt = [], []
    for b in range(n_bins):
        sel = bin_idx == b
        n = int(sel.sum())
        means_lt.append(float(np.mean(lt[sel])) if n else np.nan)
        sems_lt.append(float(np.std(lt[sel]) / np.sqrt(n)) if n > 1 else 0.0)
    bars = ax.bar(labels, means_lt, yerr=sems_lt, capsize=5,
                  color=bin_palette, edgecolor="black", linewidth=0.4)
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                (bar.get_height() if np.isfinite(bar.get_height()) else 0) + 1,
                f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("nucleation distance to nearest interface tick [mm]")
    ax.set_ylabel("mean lifetime [min]")
    ax.set_title("Finger lifetime vs distance to interface")
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: empirical survival S(τ) per bin ---
    ax = axes[2]
    if DYNAMICS_SURVIVAL_MAX_MIN is not None:
        t_max = float(DYNAMICS_SURVIVAL_MAX_MIN)
    else:
        t_max = float(np.max(lt)) if lt.size else 60.0
    t_grid = np.linspace(0.0, t_max, 121)
    for b in range(n_bins):
        sel = bin_idx == b
        n = int(sel.sum())
        if n < 3:
            continue
        S = np.array([np.mean(lt[sel] >= t) for t in t_grid])
        ax.plot(t_grid, S, color=bin_palette[b], linewidth=1.8,
                label=f"d ∈ [{labels[b]}] mm  (n = {n})")
    ax.set_xlabel("elapsed time since nucleation, τ [min]")
    ax.set_ylabel("fraction still alive  S(τ)")
    ax.set_title("Survival curves by distance bin")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.95)

    fig.suptitle(
        f"{res.label}: finger dynamics — fingers nucleated within "
        f"{DYNAMICS_START_BEFORE_MIN:g} min, grouped by distance to interface",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def write_dynamics_csv(res: ExpResults, out_path: Path) -> None:
    """Per-distance-bin summary table for Analysis D."""
    dyn = res.dynamics
    if dyn is None or dyn.dist_to_iface_mm.size == 0:
        return
    mask = (dyn.start_min <= DYNAMICS_START_BEFORE_MIN) & np.isfinite(dyn.dist_to_iface_mm)
    d = dyn.dist_to_iface_mm[mask]
    lt = dyn.lifetime_min[mask]
    vt = dyn.vert_travel_m[mask] * 1000.0
    bin_idx = _distance_bin_indices(d)
    labels = _distance_bin_labels()

    # Survival to a few elapsed-time thresholds (minutes after nucleation).
    thresholds_min = (30.0, 60.0, 120.0, 180.0, 240.0)

    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        header = [
            "distance_bin_mm", "n_fingers",
            "mean_vert_travel_mm", "sem_vert_travel_mm",
            "mean_lifetime_min", "sem_lifetime_min",
        ]
        for t in thresholds_min:
            header.append(f"survival_to_{int(t)}min")
        w.writerow(header)
        for b, lbl in enumerate(labels):
            sel = bin_idx == b
            n = int(sel.sum())
            if n == 0:
                w.writerow([lbl, 0] + ["nan"] * (len(header) - 2))
                continue
            mvt = float(np.mean(vt[sel]))
            svt = float(np.std(vt[sel]) / np.sqrt(n)) if n > 1 else 0.0
            mlt = float(np.mean(lt[sel]))
            slt = float(np.std(lt[sel]) / np.sqrt(n)) if n > 1 else 0.0
            row = [lbl, n,
                   f"{mvt:.2f}", f"{svt:.2f}",
                   f"{mlt:.2f}", f"{slt:.2f}"]
            for t in thresholds_min:
                row.append(f"{float(np.mean(lt[sel] >= t)):.3f}")
            w.writerow(row)


# =============================================================================
# CSV writers
# =============================================================================

def write_per_experiment_csv(res: ExpResults, out_path: Path) -> None:
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        header = ["frame_min_requested", "frame_min_snapped", "n_fingers", "lambda_aqueous_m"]
        for ref_name in ("all_ticks", "top10", "top5"):
            for d in DELTAS_M:
                header.append(f"match_pct_{ref_name}_d{int(d*1000)}mm")
                header.append(f"chance_pct_{ref_name}_d{int(d*1000)}mm")
        w.writerow(header)
        for i, m in enumerate(res.aqueous_minutes):
            row = [
                f"{m:g}",
                f"{res.aqueous_minutes_snapped[i]:.2f}",
                int(res.aqueous_xs[i].size),
                f"{res.lambda_aqueous[i]:.4f}",
            ]
            for ref_name in ("all_ticks", "top10", "top5"):
                for d in DELTAS_M:
                    row.append(f"{res.match_pct[ref_name][d][i]:.2f}")
                    row.append(f"{res.chance_pct[ref_name][d]:.2f}")
            w.writerow(row)


def write_cross_csv(all_res: list[ExpResults], out_path: Path) -> None:
    """One row per experiment with the headline numbers."""
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        header = [
            "experiment", "chemistry", "iface_frame_min",
            "lambda_iface_all_ticks_mm", "lambda_iface_top10_mm", "lambda_iface_top5_mm",
        ]
        for d in DELTAS_M:
            dm = int(d * 1000)
            header += [
                f"best_time_min_d{dm}mm",
                f"best_match_pct_all_ticks_d{dm}mm",
                f"chance_pct_all_ticks_d{dm}mm",
                f"lambda_aqueous_at_best_t_d{dm}mm_mm",
            ]
        w.writerow(header)
        for res in all_res:
            row = [
                res.name, res.chemistry, f"{res.iface_frame_min:g}",
                f"{res.lambda_ref['all_ticks']*1000:.2f}" if np.isfinite(res.lambda_ref['all_ticks']) else "nan",
                f"{res.lambda_ref['top10']*1000:.2f}" if np.isfinite(res.lambda_ref['top10']) else "nan",
                f"{res.lambda_ref['top5']*1000:.2f}" if np.isfinite(res.lambda_ref['top5']) else "nan",
            ]
            for d in DELTAS_M:
                ys = np.asarray(res.match_pct["all_ticks"][d])
                if ys.size and np.any(np.isfinite(ys)):
                    i_best = int(np.nanargmax(ys))
                    row += [
                        f"{res.aqueous_minutes[i_best]:g}",
                        f"{ys[i_best]:.2f}",
                        f"{res.chance_pct['all_ticks'][d]:.2f}",
                        f"{res.lambda_aqueous[i_best]*1000:.2f}",
                    ]
                else:
                    row += ["nan", "nan", "nan", "nan"]
            w.writerow(row)


# =============================================================================
# Driver
# =============================================================================

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cross_dir = RESULTS_DIR / "cross"
    cross_dir.mkdir(parents=True, exist_ok=True)

    all_res: list[ExpResults] = []
    for exp in EXPERIMENTS:
        print(f"[{exp.name}] processing...")
        res = process_experiment(exp)
        if res is None:
            continue
        out_dir = RESULTS_DIR / exp.name
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_match_vs_time(res, out_dir / "match_vs_time.png")
        plot_match_vs_delta(res, out_dir / "match_vs_delta.png")
        plot_wavelength(res, out_dir / "wavelength.png")
        plot_lateral_offset(res, out_dir / "lateral_offset.png")
        plot_finger_dynamics(res, out_dir / "finger_dynamics.png")
        write_per_experiment_csv(res, out_dir / "summary.csv")
        write_dynamics_csv(res, out_dir / "dynamics_summary.csv")
        print(f"[{exp.name}] wrote 5 PNGs + 2 CSVs to {out_dir}")
        all_res.append(res)

    if all_res:
        plot_cross_experiment(all_res, cross_dir / "match_vs_time_all.png")
        write_cross_csv(all_res, cross_dir / "summary_all.csv")
        print(f"[cross] wrote match_vs_time_all.png + summary_all.csv to {cross_dir}")


if __name__ == "__main__":
    main()
