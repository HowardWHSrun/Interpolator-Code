import argparse
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the current working code for aggregation/smoothing in feet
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
            monotonic_tolerance_m=monotonic_tolerance_ft,  # parameter name kept for compat; units now feet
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


def load_new_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "timestamp" not in df.columns or "dist_from_start" not in df.columns or "trip_id" not in df.columns:
        raise ValueError("New data CSV must contain columns: timestamp, dist_from_start, trip_id")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "dist_from_start", "trip_id"])  # type: ignore[arg-type]
    # Distances are already in feet per user's note
    return df


def compute_rel_new(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for trip_id, g in df.groupby("trip_id"):
        g = g.sort_values("timestamp").copy()
        t0 = g["timestamp"].iloc[0]
        d0 = float(g["dist_from_start"].iloc[0])
        g["t_rel_s"] = (g["timestamp"] - t0).dt.total_seconds().astype(float)
        # Data is already in feet - no conversion needed
        g["d_rel_ft"] = g["dist_from_start"].astype(float) - d0
        mask = np.isfinite(g["t_rel_s"]) & np.isfinite(g["d_rel_ft"]) & (g["t_rel_s"] >= 0) & (g["d_rel_ft"] >= 0)
        cols = ["trip_id", "t_rel_s", "d_rel_ft"]
        if "speed" in g.columns:
            cols.append("speed")
        parts.append(g.loc[mask, cols])
    rel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["trip_id", "t_rel_s", "d_rel_ft"])  # type: ignore[list-item]
    return rel


def fit_intercept_adjustment(t_baseline_min: np.ndarray, y_baseline_ft: np.ndarray, new_rel: pd.DataFrame, method: str = "median") -> Tuple[float, float, float, int]:
    # Interpolate baseline at new times; compute residual-based intercept
    x_new_min = new_rel["t_rel_s"].to_numpy(dtype=float) / 60.0
    y_new_ft = new_rel["d_rel_ft"].to_numpy(dtype=float)
    # Only within baseline domain
    x_min = float(np.nanmin(t_baseline_min)) if t_baseline_min.size else 0.0
    x_max = float(np.nanmax(t_baseline_min)) if t_baseline_min.size else 0.0
    mask = (x_new_min >= x_min) & (x_new_min <= x_max)
    x_new_min = x_new_min[mask]
    y_new_ft = y_new_ft[mask]
    if x_new_min.size == 0:
        return 0.0, float("nan"), float("nan"), 0
    y_base_at_new = np.interp(x_new_min, t_baseline_min, y_baseline_ft)
    residuals = y_new_ft - y_base_at_new
    if method == "mean":
        delta = float(np.mean(residuals))
    else:
        delta = float(np.median(residuals))
    rmse_before = float(np.sqrt(np.mean((residuals) ** 2)))
    rmse_after = float(np.sqrt(np.mean((residuals - delta) ** 2)))
    return delta, rmse_before, rmse_after, int(x_new_min.size)


def plot_overlay(
    t_baseline_min: np.ndarray,
    y_baseline_ft: np.ndarray,
    new_rel: Optional[pd.DataFrame],
    delta_ft: Optional[float],
    output_png: str,
    background_max_points: int = 50000,
    station_points: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    station_color: str = "darkred",
    station_size: float = 24.0,
) -> None:
    plt.figure(figsize=(10, 6))
    # Baseline
    plt.plot(t_baseline_min, y_baseline_ft, color="navy", linewidth=2.2, label="Baseline mean (feet)")
    # Shifted baseline
    if delta_ft is not None:
        plt.plot(t_baseline_min, y_baseline_ft + float(delta_ft), color="seagreen", linestyle="--", linewidth=2.0, label=f"Baseline + intercept ({delta_ft:.0f} ft)")
    # New data in background
    if new_rel is not None and not new_rel.empty:
        bx = new_rel["t_rel_s"].to_numpy(dtype=float) / 60.0
        by = new_rel["d_rel_ft"].to_numpy(dtype=float)
        n = bx.size
        if n > background_max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(np.arange(n), size=background_max_points, replace=False)
            bx = bx[idx]
            by = by[idx]
        plt.scatter(bx, by, s=4, alpha=0.15, color="red", edgecolors="none", label="New data (GTFS)")
    # Station markers
    if station_points is not None:
        sx, sy = station_points
        if sx.size and sy.size:
            plt.scatter(sx, sy, s=station_size, color=station_color, edgecolors="white", linewidths=0.5, zorder=4, label="Stations")

    plt.xlabel("Time since trip start (minutes)")
    plt.ylabel("Distance from trip start (feet)")
    plt.title("Baseline trend and new data overlay (feet)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Build a smooth baseline overview (feet), overlay new data, and adjust y-intercept to align.")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    parser.add_argument("--vehicles-csv", default=default_clean)
    parser.add_argument("--new-data-csv", default=None, help="Optional new data CSV to overlay (feet, same schema)")
    parser.add_argument("--output-dir", default=default_root)
    # Aggregation
    parser.add_argument("--time-bin-s", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--max-time-mins", type=float, default=None)
    parser.add_argument("--trim-quantile", type=float, default=0.02)
    # Filtering
    parser.add_argument("--drop-stopped", action="store_true")
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=None)
    parser.add_argument("--enforce-monotonic", action="store_true")
    parser.add_argument("--monotonic-tolerance-ft", type=float, default=10.0)
    # Smoothing
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol", "none"], default="loess")
    parser.add_argument("--smooth-window-s", type=int, default=30)
    parser.add_argument("--loess-frac", type=float, default=0.2)
    parser.add_argument("--savgol-poly", type=int, default=2)
    # Intercept fit
    parser.add_argument("--intercept-method", choices=["median", "mean"], default="median")
    # Station plotting/detection
    parser.add_argument("--plot-stations", action="store_true", help="Overlay detected station locations as dots along the baseline curve")
    parser.add_argument("--detect-stations", action="store_true", help="Write detected station CSV as well")
    parser.add_argument("--station-bin-ft", type=float, default=100.0)
    parser.add_argument("--stop-speed-threshold", type=float, default=0.0)
    parser.add_argument("--stop-min-duration-s", type=float, default=10.0)
    parser.add_argument("--station-marker-size", type=float, default=24.0)
    args = parser.parse_args()

    vehicles_csv = os.path.abspath(args.vehicles_csv)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("Building baseline from current dataset (feet)...")
    t_min, mean_sm = build_baseline(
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

    new_rel = None
    delta = None
    rmse_before = None
    rmse_after = None
    n_used = 0
    if args.new_data_csv:
        print(f"Loading new data to overlay: {args.new_data_csv}")
        new_df = load_new_data(os.path.abspath(args.new_data_csv))
        new_rel = compute_rel_new(new_df)
        # Apply same filtering policy to new data
        if any([args.drop_stopped, args.min_speed is not None, args.max_speed is not None, args.enforce_monotonic]):
            new_rel = base.filter_rel_data(
                new_rel,
                drop_stopped=args.drop_stopped,
                min_speed=args.min_speed,
                max_speed=args.max_speed,
                enforce_monotonic=args.enforce_monotonic,
                monotonic_tolerance_m=args.monotonic_tolerance_ft,
            )
        # Fit intercept adjustment
        delta, rmse_before, rmse_after, n_used = fit_intercept_adjustment(t_min, mean_sm, new_rel, method=args.intercept_method)
        print(f"Fitted intercept (method={args.intercept_method}): {delta:.2f} ft on {n_used} points. RMSE before={rmse_before:.2f}, after={rmse_after:.2f}")

    # Detect and prepare station markers if requested
    station_points = None
    if args.plot_stations:
        stations_df = base.detect_stations(
            base.load_vehicle_data(vehicles_csv),
            direction_filter=None,
            stop_speed_threshold=args.stop_speed_threshold,
            stop_min_duration_s=args.stop_min_duration_s,
            station_bin_ft=args.station_bin_ft,
        )
        if args.detect_stations:
            stations_path = os.path.join(output_dir, "detected_stations_overlay.csv")
            stations_df.to_csv(stations_path, index=False)
            print(f"Wrote detected stations: {stations_path}")
        if not stations_df.empty and t_min.size:
            station_d = stations_df["station_distance_ft"].to_numpy(dtype=float)
            # Map to nearest time on baseline by distance
            idx = np.array([int(np.argmin(np.abs(mean_sm - d))) for d in station_d], dtype=int)
            station_t = t_min[idx]
            station_points = (station_t, station_d)

    png = os.path.join(output_dir, "overlay_approx.png")
    print(f"Saving overlay plot to: {png}")
    plot_overlay(t_min, mean_sm, new_rel, delta, png, station_points=station_points, station_size=args.station_marker_size)

    if delta is not None:
        txt = os.path.join(output_dir, "overlay_summary.txt")
        with open(txt, "w") as f:
            f.write(
                (
                    "Baseline built from current dataset (feet)\n"
                    f"Intercept method: {args.intercept_method}\n"
                    f"Fitted intercept (ft): {delta:.3f}\n"
                    f"RMSE before: {rmse_before:.3f}\n"
                    f"RMSE after: {rmse_after:.3f}\n"
                    f"Points used: {n_used}\n"
                )
            )
        print(f"Wrote summary: {txt}")

    print("Done.")


if __name__ == "__main__":
    main()


