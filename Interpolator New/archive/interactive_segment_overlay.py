import argparse
import os
import random
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # For saving preview; we'll switch to interactive on demand
import matplotlib.pyplot as plt

import aggregate_overview as base


def build_baseline(
    vehicles_csv: str,
    time_bin_s: int,
    min_samples: int,
    max_time_mins: Optional[float],
    trim_quantile: float,
    # Filters
    drop_stopped: bool,
    min_speed: Optional[float],
    max_speed: Optional[float],
    enforce_monotonic: bool,
    monotonic_tolerance_ft: float,
    # Smoothing
    smooth: str,
    smooth_window_s: int,
    loess_frac: float,
    savgol_poly: int,
) -> Tuple[np.ndarray, np.ndarray]:
    vdf = base.load_vehicle_data(vehicles_csv)
    rel = base.compute_relative(vdf)
    if any([drop_stopped, min_speed is not None, max_speed is not None, enforce_monotonic]):
        rel = base.filter_rel_data(
            rel,
            drop_stopped=drop_stopped,
            min_speed=min_speed,
            max_speed=max_speed,
            enforce_monotonic=enforce_monotonic,
            monotonic_tolerance_m=monotonic_tolerance_ft,
        )
    max_time_s = max_time_mins * 60.0 if max_time_mins is not None else None
    agg = base.aggregate_over_time(
        rel,
        time_bin_s=time_bin_s,
        min_samples=min_samples,
        max_time_s=max_time_s,
        trim_quantile=trim_quantile,
    )
    t_min, _, mean_sm, _ = base.apply_smoothing(
        agg,
        method=smooth,
        time_bin_s=time_bin_s,
        moving_window_s=smooth_window_s,
        loess_frac=loess_frac,
        savgol_window_s=smooth_window_s,
        savgol_poly=savgol_poly,
    )
    return t_min, mean_sm


def build_baseline_from_agg_csv(
    agg_csv_path: str,
    smooth: str,
    time_bin_s: int,
    smooth_window_s: int,
    loess_frac: float,
    savgol_poly: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load an already-computed aggregated overview CSV (e.g., overview_profile_outbound.csv)
    and apply smoothing to obtain the baseline curve."""
    agg = pd.read_csv(agg_csv_path)
    # Ensure required columns exist
    required = {"t_sec", "t_min", "mean_dist_ft"}
    missing = required - set(agg.columns)
    if missing:
        raise ValueError(f"Aggregated CSV missing columns: {sorted(missing)}")
    # Apply smoothing using existing helper
    t_min, _, mean_sm, _ = base.apply_smoothing(
        agg,
        method=smooth,
        time_bin_s=time_bin_s,
        moving_window_s=smooth_window_s,
        loess_frac=loess_frac,
        savgol_window_s=smooth_window_s,
        savgol_poly=savgol_poly,
    )
    return t_min, mean_sm


def pick_random_segment(
    vehicles_csv: str,
    stop_speed_threshold: float,
    stop_min_duration_s: float,
    min_departure_dist_ft: float,
    direction_filter: Optional[str],
    random_seed: Optional[int],
) -> pd.DataFrame:
    vdf = base.load_vehicle_data(vehicles_csv)
    rel_seg = base.compute_relative_segmented(
        vdf,
        direction_filter=direction_filter,
        stop_speed_threshold=stop_speed_threshold,
        stop_min_duration_s=stop_min_duration_s,
        min_departure_dist_ft=min_departure_dist_ft,
    )
    if rel_seg.empty:
        raise RuntimeError("No segments found with current parameters.")
    # Choose a random (trip_id, segment_index) pair to avoid mixing segments across trips
    pairs = rel_seg[["trip_id", "segment_index"]].drop_duplicates()
    rng_state = random_seed if random_seed is not None else random.randrange(0, 1_000_000)
    choice = pairs.sample(1, random_state=rng_state).iloc[0]
    trip = choice["trip_id"]
    seg_id = int(choice["segment_index"])
    seg_df = rel_seg[(rel_seg["trip_id"] == trip) & (rel_seg["segment_index"] == seg_id)].copy()
    seg_df = seg_df.sort_values("t_rel_s")
    return seg_df


def build_segment_for_trip(
    vehicles_csv: str,
    trip_id: str,
    enforce_monotonic: bool,
    monotonic_tolerance_ft: float,
) -> pd.DataFrame:
    """Build a single relative segment for a specific trip_id.

    Uses the same relative-time/distance definition as the aggregated pipeline.
    """
    vdf = base.load_vehicle_data(vehicles_csv)
    g = vdf[vdf["trip_id"].astype(str) == str(trip_id)].copy()
    if g.empty:
        raise RuntimeError(f"No rows found for trip_id={trip_id}")
    g = g.sort_values("timestamp")
    t0 = g["timestamp"].iloc[0]
    d0 = float(g["dist_from_start"].iloc[0])
    g["t_rel_s"] = (g["timestamp"] - t0).dt.total_seconds().astype(float)
    # Respect direction like compute_relative
    direction = g["direction"].iloc[0].lower() if "direction" in g.columns else "outbound"
    if direction == "inbound":
        g["d_rel_ft"] = np.abs(g["dist_from_start"].astype(float) - d0)
    else:
        g["d_rel_ft"] = g["dist_from_start"].astype(float) - d0

    seg_df = g[["trip_id", "t_rel_s", "d_rel_ft"]].copy()
    seg_df = seg_df[(seg_df["t_rel_s"] >= 0) & (seg_df["d_rel_ft"] >= 0)]
    if enforce_monotonic:
        seg_df = base.filter_rel_data(
            seg_df,
            drop_stopped=False,
            min_speed=None,
            max_speed=None,
            enforce_monotonic=True,
            monotonic_tolerance_m=monotonic_tolerance_ft,
        )
    return seg_df.sort_values("t_rel_s")


def make_preview_plot(
    t_min: np.ndarray,
    y_base: np.ndarray,
    seg_df: pd.DataFrame,
    output_png: str,
) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(t_min, y_base, color="navy", linewidth=2.2, label="Aggregated Overview (mean)")
    if not seg_df.empty:
        tx = seg_df["t_rel_s"].to_numpy(dtype=float) / 60.0
        ty = seg_df["d_rel_ft"].to_numpy(dtype=float)
        # Connected red dots
        plt.plot(tx, ty, "o-", color="red", markersize=3.5, linewidth=1.0, label="Random segment (red dots)")
    plt.xlabel("Time since trip start (minutes)")
    plt.ylabel("Distance from trip start (feet)")
    plt.title("Random Segment vs Aggregated Overview")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def run_interactive(
    t_min: np.ndarray,
    y_base: np.ndarray,
    seg_df: pd.DataFrame,
) -> None:
    # Switch backend to interactive if possible
    import importlib
    importlib.reload(matplotlib)
    matplotlib.use("TkAgg", force=True)
    import matplotlib.pyplot as plt2  # re-import after backend switch

    fig, ax = plt2.subplots(figsize=(10, 6))
    ax.plot(t_min, y_base, color="navy", linewidth=2.2, label="Aggregated Overview (mean)")

    tx = seg_df["t_rel_s"].to_numpy(dtype=float) / 60.0
    ty = seg_df["d_rel_ft"].to_numpy(dtype=float)
    # Connected red dots, pickable
    line, = ax.plot(tx, ty, "o-", color="red", markersize=4, linewidth=1.0, label="Segment (red dots)")
    line.set_picker(True)
    line.set_pickradius(6)

    ann = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(10, 10),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.8),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"),
    )
    ann.set_visible(False)

    def on_pick(event):
        if event.artist is not line:
            return
        ind = event.ind[0]
        x = float(tx[ind])
        y = float(ty[ind])
        # Interpolate baseline at x
        y_hat = float(np.interp(x, t_min, y_base))
        err = y - y_hat
        ann.xy = (x, y)
        ann.set_text(f"t={x:.2f} min\nseg={y:.0f} ft\nbase={y_hat:.0f} ft\nerr={err:.0f} ft")
        ann.set_visible(True)
        # Draw a vertical line to the baseline approximation
        for l in ax.lines[1:]:
            if getattr(l, "_is_temp", False):
                l.remove()
        v = ax.plot([x, x], [y_hat, y], color="gray", linestyle="--", linewidth=1.2, alpha=0.8)
        v[0]._is_temp = True
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)
    ax.set_xlabel("Time since trip start (minutes)")
    ax.set_ylabel("Distance from trip start (feet)")
    ax.set_title("Click segment points to see baseline approximation and error")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt2.tight_layout()
    plt2.show()


def main():
    parser = argparse.ArgumentParser(description="Overlay a random station-to-station segment against the aggregated overview and enable interactive point inspection.")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    parser.add_argument("--vehicles-csv", default=default_clean)
    parser.add_argument("--output-preview", default=os.path.join(default_root, "segment_vs_overview_preview.png"))
    # Baseline source
    parser.add_argument("--baseline-agg-csv", type=str, default=None, help="Path to precomputed aggregated overview CSV (e.g., overview_profile_outbound.csv)")
    parser.add_argument("--direction", choices=["inbound", "outbound"], default="outbound", help="Direction filter for random segment selection")
    parser.add_argument("--trip-id", type=str, default=None, help="Specific trip_id to overlay instead of a random segment")
    # Aggregation params
    parser.add_argument("--time-bin-s", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--max-time-mins", type=float, default=None)
    parser.add_argument("--trim-quantile", type=float, default=0.01)
    # Filtering
    parser.add_argument("--drop-stopped", action="store_true")
    parser.add_argument("--min-speed", type=float, default=None)
    parser.add_argument("--max-speed", type=float, default=None)
    parser.add_argument("--enforce-monotonic", action="store_true")
    parser.add_argument("--monotonic-tolerance-ft", type=float, default=20.0)
    # Smoothing
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol", "none"], default="moving")
    parser.add_argument("--smooth-window-s", type=int, default=15)
    parser.add_argument("--loess-frac", type=float, default=0.12)
    parser.add_argument("--savgol-poly", type=int, default=2)
    # Segment detection
    parser.add_argument("--stop-speed-threshold", type=float, default=0.0)
    parser.add_argument("--stop-min-duration-s", type=float, default=10.0)
    parser.add_argument("--segment-min-dist-ft", type=float, default=50.0)
    parser.add_argument("--random-seed", type=int, default=None)
    # Mode
    parser.add_argument("--interactive", action="store_true", help="Launch interactive window for clicking points")

    args = parser.parse_args()

    vehicles_csv = os.path.abspath(args.vehicles_csv)

    # Build baseline
    if args.baseline_agg_csv:
        print(f"Loading baseline from aggregated CSV: {args.baseline_agg_csv}")
        t_min, y_base = build_baseline_from_agg_csv(
            os.path.abspath(args.baseline_agg_csv),
            smooth=args.smooth,
            time_bin_s=args.time_bin_s,
            smooth_window_s=args.smooth_window_s,
            loess_frac=args.loess_frac,
            savgol_poly=args.savgol_poly,
        )
    else:
        print("Building aggregated overview baseline from vehicles CSV ...")
        t_min, y_base = build_baseline(
            vehicles_csv,
            time_bin_s=args.time_bin_s,
            min_samples=args.min_samples,
            max_time_mins=args.max_time_mins,
            trim_quantile=args.trim_quantile,
            drop_stopped=args.drop_stopped,
            min_speed=args.min_speed,
            max_speed=args.max_speed,
            enforce_monotonic=args.enforce_monotonic,
            monotonic_tolerance_ft=args.monotonic_tolerance_ft,
            smooth=args.smooth,
            smooth_window_s=args.smooth_window_s,
            loess_frac=args.loess_frac,
            savgol_poly=args.savgol_poly,
        )

    # Pick segment (specific trip or random)
    if args.trip_id:
        print(f"Building segment for trip_id={args.trip_id} ...")
        seg_df = build_segment_for_trip(
            vehicles_csv,
            trip_id=args.trip_id,
            enforce_monotonic=args.enforce_monotonic,
            monotonic_tolerance_ft=args.monotonic_tolerance_ft,
        )
        print(f"Selected provided trip segment with {len(seg_df)} points")
    else:
        print("Selecting a random station-to-station segment ...")
        seg_df = pick_random_segment(
            vehicles_csv,
            stop_speed_threshold=args.stop_speed_threshold,
            stop_min_duration_s=args.stop_min_duration_s,
            min_departure_dist_ft=args.segment_min_dist_ft,
            direction_filter=args.direction,
            random_seed=args.random_seed,
        )
        print(f"Selected segment with {len(seg_df)} points (segment_index={int(seg_df['segment_index'].iloc[0])})")

    # Save preview
    out_png = os.path.abspath(args.output_preview)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    print("Saving preview image ...")
    make_preview_plot(t_min, y_base, seg_df, out_png)
    print(f"Saved preview: {out_png}")

    # Interactive mode
    if args.interactive:
        run_interactive(t_min, y_base, seg_df)


if __name__ == "__main__":
    main()


