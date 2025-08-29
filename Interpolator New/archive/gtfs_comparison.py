import argparse
import os
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import our existing aggregation functions
import aggregate_overview as base


def parse_gtfs_time(time_str: str) -> pd.Timestamp:
    """Parse GTFS time format like '13:12:21:607' to timestamp"""
    try:
        parts = time_str.split(':')
        if len(parts) == 4:
            hours, minutes, seconds, ms = parts
            time_part = f"{hours}:{minutes}:{seconds}.{ms}"
            return pd.to_datetime(f"2025-08-18 {time_part}")
        else:
            return pd.NaT
    except:
        return pd.NaT


def load_gtfs_acceleration_data(csv_path: str) -> pd.DataFrame:
    """Load GTFS acceleration data and convert to distance-time points"""
    print(f"Loading GTFS acceleration data: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Parse timestamps
    df['timestamp'] = df['time'].apply(parse_gtfs_time)
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp')
    
    # Convert acceleration to numeric
    accel_cols = ['ax (m/s^2)', 'ay (m/s^2)', 'az (m/s^2)', 'aT (m/s^2)']
    for col in accel_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Loaded {len(df)} acceleration samples")
    
    # Calculate time differences
    df['dt'] = df['timestamp'].diff().dt.total_seconds().fillna(0)
    
    # Use total acceleration magnitude for distance (more stable than just ax)
    aT = df['aT (m/s^2)'].fillna(0).to_numpy()
    dt = df['dt'].to_numpy()
    
    # Apply simple filtering to reduce noise
    # Remove extreme acceleration values (likely noise)
    aT = np.clip(aT, -10, 10)  # Clip to reasonable acceleration range
    
    # First integration: acceleration to speed (using absolute values for distance)
    speed = np.zeros_like(aT)
    for i in range(1, len(aT)):
        # Use absolute acceleration for forward motion estimation
        speed[i] = max(0, speed[i-1] + abs(aT[i]) * dt[i])
    
    # Second integration: speed to distance
    distance_m = np.zeros_like(speed)
    for i in range(1, len(speed)):
        distance_m[i] = distance_m[i-1] + speed[i] * dt[i]
    
    # Create relative measurements and convert to feet
    t0 = df['timestamp'].iloc[0]
    d0_m = distance_m[0]
    
    df['t_rel_s'] = (df['timestamp'] - t0).dt.total_seconds()
    df['d_rel_ft'] = (distance_m - d0_m) * 3.28084  # Convert meters to feet
    df['speed_ms'] = speed
    df['distance_m'] = distance_m
    
    # Filter to reasonable data
    mask = (df['t_rel_s'] >= 0) & np.isfinite(df['d_rel_ft']) & np.isfinite(df['t_rel_s'])
    df_clean = df[mask].copy()
    
    print(f"After filtering: {len(df_clean)} samples")
    print(f"Duration: {df_clean['t_rel_s'].max():.1f} seconds ({df_clean['t_rel_s'].max()/60:.1f} minutes)")
    print(f"Distance range: {df_clean['d_rel_ft'].min():.0f} to {df_clean['d_rel_ft'].max():.0f} feet")
    
    return df_clean


def build_baseline_curve(
    vehicles_csv: str,
    time_bin_s: int = 1,
    min_samples: int = 10,
    max_time_mins: Optional[float] = None,
    trim_quantile: float = 0.02,
    drop_stopped: bool = True,
    min_speed: Optional[float] = 1.0,
    enforce_monotonic: bool = True,
    monotonic_tolerance_ft: float = 100.0,
    smooth: str = "loess",
    smooth_window_s: int = 30,
    loess_frac: float = 0.2,
    direction_filter: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the baseline aggregated overview curve"""
    print("Building baseline curve from aggregated data...")
    
    vdf = base.load_vehicle_data(vehicles_csv)
    rel = base.compute_relative(vdf, direction_filter=direction_filter)
    
    if any([drop_stopped, min_speed is not None, enforce_monotonic]):
        rel = base.filter_rel_data(
            rel,
            drop_stopped=drop_stopped,
            min_speed=min_speed,
            max_speed=None,
            enforce_monotonic=enforce_monotonic,
            monotonic_tolerance_m=monotonic_tolerance_ft,  # parameter name kept for compatibility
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
        savgol_poly=2,
    )
    
    print(f"Baseline curve: {len(t_min)} points, max time: {t_min.max():.1f} min, max distance: {mean_sm.max():.0f} ft")
    return t_min, mean_sm


def plot_gtfs_comparison(
    baseline_t_min: np.ndarray,
    baseline_dist_ft: np.ndarray,
    gtfs_data: pd.DataFrame,
    output_path: str,
    max_gtfs_points: int = 20000,
) -> None:
    """Plot baseline curve with GTFS data points overlay"""
    
    plt.figure(figsize=(12, 8))
    
    # Plot baseline curve
    plt.plot(baseline_t_min, baseline_dist_ft, 
             color="navy", linewidth=2.5, label="Aggregated Overview (baseline)", zorder=3)
    
    # Plot GTFS data points (subsample if too many)
    gtfs_t_min = gtfs_data['t_rel_s'].to_numpy() / 60.0
    gtfs_dist_ft = gtfs_data['d_rel_ft'].to_numpy()
    
    n_gtfs = len(gtfs_data)
    if n_gtfs > max_gtfs_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(np.arange(n_gtfs), size=max_gtfs_points, replace=False)
        gtfs_t_min = gtfs_t_min[idx]
        gtfs_dist_ft = gtfs_dist_ft[idx]
        print(f"Subsampled GTFS data to {max_gtfs_points} points for plotting")
    
    plt.scatter(gtfs_t_min, gtfs_dist_ft, 
                s=8, alpha=0.4, color="red", edgecolors="none", 
                label=f"GTFS Interpolator Data ({n_gtfs:,} points)", zorder=2)
    
    plt.xlabel("Time since start (minutes)", fontsize=12)
    plt.ylabel("Distance from start (feet)", fontsize=12)
    plt.title("Aggregated Overview vs GTFS Interpolator Data", fontsize=14)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved comparison plot: {output_path}")


def compute_fit_statistics(
    baseline_t_min: np.ndarray,
    baseline_dist_ft: np.ndarray,
    gtfs_data: pd.DataFrame,
) -> dict:
    """Compute how well the baseline fits the GTFS data"""
    
    gtfs_t_min = gtfs_data['t_rel_s'].to_numpy() / 60.0
    gtfs_dist_ft = gtfs_data['d_rel_ft'].to_numpy()
    
    # Only compare within overlapping time range
    t_min_overlap = max(baseline_t_min.min(), gtfs_t_min.min())
    t_max_overlap = min(baseline_t_min.max(), gtfs_t_min.max())
    
    # Filter GTFS data to overlap range
    mask = (gtfs_t_min >= t_min_overlap) & (gtfs_t_min <= t_max_overlap)
    gtfs_t_overlap = gtfs_t_min[mask]
    gtfs_d_overlap = gtfs_dist_ft[mask]
    
    if len(gtfs_t_overlap) == 0:
        return {"error": "No overlapping time range"}
    
    # Interpolate baseline at GTFS time points
    baseline_interp = np.interp(gtfs_t_overlap, baseline_t_min, baseline_dist_ft)
    
    # Compute statistics
    residuals = gtfs_d_overlap - baseline_interp
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    bias = float(np.mean(residuals))
    
    stats = {
        "n_points": len(gtfs_t_overlap),
        "time_range_min": (t_min_overlap, t_max_overlap),
        "rmse_ft": rmse,
        "mae_ft": mae,
        "bias_ft": bias,
        "baseline_range_ft": (baseline_interp.min(), baseline_interp.max()),
        "gtfs_range_ft": (gtfs_d_overlap.min(), gtfs_d_overlap.max()),
    }
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Compare aggregated overview with GTFS interpolator data")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    
    parser.add_argument("--vehicles-csv", 
                       default=default_clean,
                       help="Vehicle data CSV for baseline")
    parser.add_argument("--gtfs-csv", required=True, 
                       help="GTFS acceleration data CSV")
    parser.add_argument("--output-dir", default=default_root)
    
    # Baseline parameters
    parser.add_argument("--time-bin-s", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--max-time-mins", type=float, default=None)
    parser.add_argument("--trim-quantile", type=float, default=0.02)
    parser.add_argument("--drop-stopped", action="store_true", default=True)
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--enforce-monotonic", action="store_true", default=True)
    parser.add_argument("--monotonic-tolerance-ft", type=float, default=100.0)
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol"], default="loess")
    parser.add_argument("--loess-frac", type=float, default=0.2)
    parser.add_argument("--smooth-window-s", type=int, default=30)
    
    args = parser.parse_args()
    
    vehicles_csv = os.path.abspath(args.vehicles_csv)
    gtfs_csv = os.path.abspath(args.gtfs_csv)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine direction from GTFS filename
    gtfs_filename = os.path.basename(gtfs_csv).lower()
    direction = None
    if "inbound" in gtfs_filename:
        direction = "inbound"
    elif "outbound" in gtfs_filename:
        direction = "outbound"
    
    print(f"Detected direction from filename: {direction}")
    
    # Build baseline
    baseline_t, baseline_d = build_baseline_curve(
        vehicles_csv,
        time_bin_s=args.time_bin_s,
        min_samples=args.min_samples,
        max_time_mins=args.max_time_mins,
        trim_quantile=args.trim_quantile,
        drop_stopped=args.drop_stopped,
        min_speed=args.min_speed,
        enforce_monotonic=args.enforce_monotonic,
        monotonic_tolerance_ft=args.monotonic_tolerance_ft,
        smooth=args.smooth,
        smooth_window_s=args.smooth_window_s,
        loess_frac=args.loess_frac,
        direction_filter=direction,
    )
    
    # Load GTFS data
    gtfs_data = load_gtfs_acceleration_data(gtfs_csv)
    
    # Create comparison plot
    gtfs_name = os.path.splitext(os.path.basename(gtfs_csv))[0]
    plot_path = os.path.join(output_dir, f"gtfs_comparison_{gtfs_name}.png")
    plot_gtfs_comparison(baseline_t, baseline_d, gtfs_data, plot_path)
    
    # Compute fit statistics
    stats = compute_fit_statistics(baseline_t, baseline_d, gtfs_data)
    
    if "error" not in stats:
        print("\nFit Statistics:")
        print(f"  Points compared: {stats['n_points']:,}")
        print(f"  Time range: {stats['time_range_min'][0]:.1f} - {stats['time_range_min'][1]:.1f} minutes")
        print(f"  RMSE: {stats['rmse_ft']:.1f} feet")
        print(f"  MAE: {stats['mae_ft']:.1f} feet")
        print(f"  Bias: {stats['bias_ft']:.1f} feet")
        print(f"  Baseline distance range: {stats['baseline_range_ft'][0]:.0f} - {stats['baseline_range_ft'][1]:.0f} ft")
        print(f"  GTFS distance range: {stats['gtfs_range_ft'][0]:.0f} - {stats['gtfs_range_ft'][1]:.0f} ft")
        
        # Save stats
        stats_path = os.path.join(output_dir, f"gtfs_comparison_stats_{gtfs_name}.txt")
        with open(stats_path, "w") as f:
            f.write("GTFS vs Aggregated Overview Comparison\n")
            f.write("=" * 40 + "\n\n")
            for key, value in stats.items():
                f.write(f"{key}: {value}\n")
        print(f"Saved statistics: {stats_path}")
    else:
        print(f"Error computing statistics: {stats['error']}")
    
    print("Done.")


if __name__ == "__main__":
    main()
