import argparse
import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple
from typing import Tuple


def load_vehicle_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "timestamp" not in df.columns or "dist_from_start" not in df.columns or "trip_id" not in df.columns:
        raise ValueError("CSV must contain columns: timestamp, dist_from_start, trip_id")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "dist_from_start", "trip_id"])  # type: ignore[arg-type]
    if "route_id" in df.columns:
        df = df[df["route_id"].astype(str).str.upper().eq("K")]
    # Ensure numeric types
    df["dist_from_start"] = pd.to_numeric(df["dist_from_start"], errors="coerce")
    if "speed" in df.columns:
        df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
    return df


def compute_relative(df: pd.DataFrame, direction_filter: Optional[str] = None) -> pd.DataFrame:
    parts = []
    for trip_id, g in df.groupby("trip_id"):
        g = g.sort_values("timestamp").copy()
        
        # Filter by direction if specified
        if direction_filter and "direction" in g.columns:
            if g["direction"].iloc[0].lower() != direction_filter.lower():
                continue
                
        t0 = g["timestamp"].iloc[0]
        d0 = float(g["dist_from_start"].iloc[0])
        g["t_rel_s"] = (g["timestamp"] - t0).dt.total_seconds().astype(float)
        
        # Handle direction: inbound goes backwards in distance, outbound goes forward
        direction = g["direction"].iloc[0].lower() if "direction" in g.columns else "outbound"
        if direction == "inbound":
            # For inbound, distance decreases, so use absolute difference
            g["d_rel_ft"] = np.abs(g["dist_from_start"].astype(float) - d0)
        else:
            # For outbound, distance increases normally
            g["d_rel_ft"] = g["dist_from_start"].astype(float) - d0
        
        # Keep non-negative time, finite values, and appropriate distance progression
        mask = np.isfinite(g["t_rel_s"]) & np.isfinite(g["d_rel_ft"]) & (g["t_rel_s"] >= 0) & (g["d_rel_ft"] >= 0)
        cols = ["trip_id", "t_rel_s", "d_rel_ft"]
        if "speed" in g.columns:
            cols.append("speed")
        if "direction" in g.columns:
            cols.append("direction")
        parts.append(g.loc[mask, cols])
    rel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["trip_id", "t_rel_s", "d_rel_ft"])  # type: ignore[list-item]
    return rel


def compute_relative_segmented(
    df: pd.DataFrame,
    direction_filter: Optional[str] = None,
    stop_speed_threshold: float = 0.0,
    stop_min_duration_s: float = 10.0,
    min_departure_dist_ft: float = 50.0,
) -> pd.DataFrame:
    """
    Build relative time/distance segments per station-to-station run.

    A segment starts at the first point after a valid stop where:
      - The vehicle has begun moving (speed > threshold), and
      - It has advanced at least `min_departure_dist_ft` feet since stop end
        (to avoid creeping/door closing noise)

    The segment ends at the start of the next valid stop (stopped for at least `stop_min_duration_s`).
    """
    parts = []
    for trip_id, g in df.groupby("trip_id"):
        g = g.sort_values("timestamp").copy()

        # Filter by direction if specified
        if direction_filter and "direction" in g.columns:
            if g["direction"].iloc[0].lower() != direction_filter.lower():
                continue

        # Prepare arrays
        t0 = g["timestamp"].iloc[0]
        t_sec = (g["timestamp"] - t0).dt.total_seconds().astype(float).to_numpy()
        d_ft = g["dist_from_start"].astype(float).to_numpy()

        if "speed" in g.columns:
            speed = pd.to_numeric(g["speed"], errors="coerce").fillna(0).to_numpy(dtype=float)
            is_moving = speed > float(stop_speed_threshold)
        else:
            # Estimate movement from distance deltas
            dt = np.diff(t_sec)
            dd = np.diff(d_ft)
            # feet per second; consider moving if > 0.1 fps (~0.07 mph)
            est_fps = np.divide(dd, dt, out=np.zeros_like(dd), where=dt > 0)
            is_moving = np.concatenate([[False], est_fps > 0.1])

        n = len(g)
        if n == 0:
            continue

        # Helper to find duration of stop ending at index i (i is first moving index)
        def compute_prior_stop_duration(i: int) -> float:
            j = i - 1
            if j < 0:
                return 0.0
            # Walk back while not moving
            while j >= 0 and not is_moving[j]:
                j -= 1
            # Stop segment is (j+1 .. i-1)
            start_idx = j + 1
            if start_idx <= i - 1:
                return float(t_sec[i] - t_sec[start_idx])
            return 0.0

        # Identify segment starts at departures following a valid stop
        i = 0
        segment_index = 0
        # Determine trip direction if available
        trip_direction = g["direction"].iloc[0].lower() if "direction" in g.columns else None
        while i < n:
            # Find next transition to moving
            while i < n and not is_moving[i]:
                i += 1
            if i >= n:
                break

            # Ensure preceding stop was long enough
            stop_dur = compute_prior_stop_duration(i)
            if stop_dur < float(stop_min_duration_s) and i != 0:
                # Not a station-level stop; skip this moving burst
                i += 1
                continue

            # Determine start index after advancing min_departure_dist_ft since departure
            dep_dist_ft = d_ft[i]
            k = i
            while k < n and (d_ft[k] - dep_dist_ft) < float(min_departure_dist_ft):
                k += 1
            start_idx = i if k >= n else k

            # Now find the next valid stop (stopped long enough)
            m = start_idx + 1
            segment_end_idx = n - 1
            while m < n:
                # Detect start of a stop run
                if not is_moving[m]:
                    # Measure stop duration from m onward
                    j = m
                    while j < n and not is_moving[j]:
                        j += 1
                    stop_start_idx = m
                    stop_end_idx = j - 1
                    stop_duration = float(t_sec[stop_end_idx] - t_sec[stop_start_idx]) if stop_end_idx > stop_start_idx else 0.0
                    if stop_duration >= float(stop_min_duration_s):
                        segment_end_idx = m - 1 if m - 1 >= start_idx else start_idx
                        i = j  # next search resumes after this stop
                        break
                    else:
                        # Short slow-down; treat as moving and continue
                        m = j
                        continue
                m += 1
            else:
                # No subsequent valid stop; advance i to end
                i = n

            # Build relative segment
            if start_idx < n and segment_end_idx >= start_idx:
                t_base = t_sec[start_idx]
                d_base = d_ft[start_idx]
                seg_slice = slice(start_idx, segment_end_idx + 1)

                # Inbound adjustment: ensure distances increase from 0
                if trip_direction == "inbound":
                    d_rel_vals = np.abs(d_ft[seg_slice] - d_base)
                else:
                    d_rel_vals = d_ft[seg_slice] - d_base

                out = {
                    "trip_id": g["trip_id"].iloc[0],
                    "t_rel_s": t_sec[seg_slice] - t_base,
                    "d_rel_ft": d_rel_vals,
                }
                if "speed" in g.columns:
                    out["speed"] = pd.to_numeric(g.loc[g.index[seg_slice], "speed"], errors="coerce").to_numpy(dtype=float)
                if "direction" in g.columns:
                    out["direction"] = g.loc[g.index[seg_slice], "direction"].to_numpy()

                seg_df = pd.DataFrame(out)
                seg_df["segment_index"] = int(segment_index)
                parts.append(seg_df)
                segment_index += 1

        # End while

    rel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["trip_id", "t_rel_s", "d_rel_ft"])  # type: ignore[list-item]
    return rel


def detect_stations(
    df: pd.DataFrame,
    direction_filter: Optional[str] = None,
    stop_speed_threshold: float = 0.0,
    stop_min_duration_s: float = 10.0,
    station_bin_ft: float = 100.0,
) -> pd.DataFrame:
    """
    Detect likely station stop locations by finding sustained stops (>= stop_min_duration_s)
    across trips and clustering them by distance along the route (`dist_from_start`).

    Returns a DataFrame with columns:
      - station_distance_ft (cluster center)
      - n_stops (total stop detections)
      - n_trips (unique trips with a stop)
      - min_distance_ft / max_distance_ft (spread of raw stop distances)
      - direction (if present)
    """
    stops = []
    for trip_id, g in df.groupby("trip_id"):
        g = g.sort_values("timestamp").copy()

        # Direction filter if present
        if direction_filter and "direction" in g.columns:
            if g["direction"].iloc[0].lower() != direction_filter.lower():
                continue

        t0 = g["timestamp"].iloc[0]
        t_sec = (g["timestamp"] - t0).dt.total_seconds().astype(float).to_numpy()
        d_ft = g["dist_from_start"].astype(float).to_numpy()

        if "speed" in g.columns:
            spd = pd.to_numeric(g["speed"], errors="coerce").fillna(0).to_numpy(dtype=float)
            is_stopped = spd <= float(stop_speed_threshold)
        else:
            # Use low movement threshold as proxy for stopped
            dt = np.diff(t_sec)
            dd = np.diff(d_ft)
            fps = np.divide(dd, dt, out=np.zeros_like(dd), where=dt > 0)
            is_stopped = np.concatenate([[True], np.abs(fps) < 0.1])

        n = len(g)
        i = 0
        while i < n:
            # Find start of stop
            while i < n and not is_stopped[i]:
                i += 1
            if i >= n:
                break
            # Walk to end of stop
            j = i
            while j < n and is_stopped[j]:
                j += 1
            # Stop interval is [i, j-1]
            dur = float(t_sec[j - 1] - t_sec[i]) if j - 1 > i else 0.0
            if dur >= float(stop_min_duration_s):
                dist_here = float(np.nanmean(d_ft[i:j]))
                row = {
                    "trip_id": trip_id,
                    "stop_start_s": float(t_sec[i]),
                    "stop_end_s": float(t_sec[j - 1]) if j - 1 < n else float(t_sec[-1]),
                    "duration_s": dur,
                    "stop_distance_ft": dist_here,
                }
                if "direction" in g.columns:
                    row["direction"] = g["direction"].iloc[0]
                stops.append(row)
            i = j

    if not stops:
        return pd.DataFrame(columns=[
            "station_distance_ft", "n_stops", "n_trips", "min_distance_ft", "max_distance_ft", "direction"
        ])

    stops_df = pd.DataFrame(stops)
    # Bin by distance to cluster
    stops_df["station_bin"] = (stops_df["stop_distance_ft"] / float(station_bin_ft)).round().astype(int)

    group_cols = ["station_bin"]
    if "direction" in stops_df.columns:
        group_cols.append("direction")

    agg = stops_df.groupby(group_cols).agg(
        station_distance_ft=("stop_distance_ft", "mean"),
        n_stops=("stop_distance_ft", "size"),
        n_trips=("trip_id", pd.Series.nunique),
        min_distance_ft=("stop_distance_ft", "min"),
        max_distance_ft=("stop_distance_ft", "max"),
    ).reset_index(drop=True)

    # Sort by distance along the line
    agg = agg.sort_values("station_distance_ft").reset_index(drop=True)
    return agg


def aggregate_over_time(
    rel: pd.DataFrame,
    time_bin_s: int = 1,
    min_samples: int = 10,
    max_time_s: Optional[float] = None,
    trim_quantile: float = 0.0,
) -> pd.DataFrame:
    if rel.empty:
        return pd.DataFrame(columns=["t_sec", "t_min", "mean_dist_ft", "median_dist_ft", "std_dist_ft", "count", "mean_speed"])

    # Bin times to nearest multiple of time_bin_s
    t = rel["t_rel_s"].to_numpy(dtype=float)
    t_binned = np.rint(t / float(time_bin_s)).astype(int) * int(time_bin_s)
    rel = rel.copy()
    rel["t_sec"] = t_binned

    if trim_quantile > 0.0:
        trim_q = float(trim_quantile)
        def agg_func(g: pd.DataFrame) -> pd.Series:
            d = g["d_rel_ft"].astype(float)
            ql = d.quantile(trim_q)
            qh = d.quantile(1.0 - trim_q)
            mask = d.between(ql, qh)
            d_trim = d[mask]
            res = {
                "mean_dist_ft": float(d_trim.mean()) if d_trim.size else float("nan"),
                "median_dist_ft": float(d_trim.median()) if d_trim.size else float("nan"),
                "std_dist_ft": float(d_trim.std(ddof=0)) if d_trim.size else float("nan"),
                "count": int(d_trim.size),
            }
            if "speed" in g.columns:
                s = pd.to_numeric(g.loc[mask, "speed"], errors="coerce")
                res["mean_speed"] = float(s.mean()) if s.notna().any() else float("nan")
            return pd.Series(res)
        agg = rel.groupby(["t_sec"]).apply(agg_func).reset_index()
    else:
        group_cols = ["t_sec"]
        agg_dict = {
            "d_rel_ft": ["mean", "median", "std", "count"],
        }
        include_speed = "speed" in rel.columns
        if include_speed:
            agg_dict["speed"] = ["mean"]

        agg = rel.groupby(group_cols).agg(agg_dict)
        # Flatten columns
        agg.columns = ["_".join([c for c in col if c]) for col in agg.columns.values]
        agg = agg.reset_index()

        # Rename
        col_map = {
            "d_rel_ft_mean": "mean_dist_ft",
            "d_rel_ft_median": "median_dist_ft",
            "d_rel_ft_std": "std_dist_ft",
            "d_rel_ft_count": "count",
            "speed_mean": "mean_speed",
        }
        agg = agg.rename(columns=col_map)

    # Filter by min samples
    agg = agg[agg["count"] >= min_samples]

    # Filter by max time if requested
    if max_time_s is not None:
        agg = agg[agg["t_sec"] <= max_time_s]

    agg = agg.sort_values("t_sec")
    agg["t_min"] = agg["t_sec"] / 60.0
    # Replace NaN std with 0 where only one sample
    if "std_dist_ft" in agg.columns:
        agg["std_dist_ft"] = agg["std_dist_ft"].fillna(0.0)
    return agg


def filter_rel_data(
    rel: pd.DataFrame,
    drop_stopped: bool = False,
    min_speed: Optional[float] = None,
    max_speed: Optional[float] = None,
    enforce_monotonic: bool = False,
    monotonic_tolerance_m: float = 20.0,
) -> pd.DataFrame:
    df = rel.copy()
    if "speed" in df.columns:
        df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
        if drop_stopped:
            df = df[df["speed"].fillna(0) > 0]
        if min_speed is not None:
            df = df[df["speed"] >= float(min_speed)]
        if max_speed is not None:
            df = df[df["speed"] <= float(max_speed)]

    if enforce_monotonic:
        keep_indices = []
        for trip_id, g in df.groupby("trip_id"):
            d = g["d_rel_ft"].astype(float).to_numpy()
            cummax = np.maximum.accumulate(d)
            ok = d >= (cummax - float(monotonic_tolerance_m))
            keep_indices.append(g.index[ok])
        if keep_indices:
            kept = np.concatenate([idx.to_numpy() for idx in keep_indices])
            df = df.loc[kept].copy()
            df = df.sort_values(["trip_id", "t_rel_s"])  # restore order
    return df


def _ensure_odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def apply_smoothing(
    agg: pd.DataFrame,
    method: str = "moving",
    time_bin_s: int = 1,
    moving_window_s: int = 15,
    loess_frac: float = 0.1,
    savgol_window_s: int = 31,
    savgol_poly: int = 2,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    # Returns: t_min, mean_sm, std_sm, median_sm
    if agg.empty:
        return np.array([]), None, np.array([]), None

    t_sec = agg["t_sec"].to_numpy(dtype=float)
    t_min = agg["t_min"].to_numpy(dtype=float)
    mean = agg["mean_dist_ft"].to_numpy(dtype=float)
    std = agg["std_dist_ft"].to_numpy(dtype=float) if "std_dist_ft" in agg.columns else None
    median = agg["median_dist_ft"].to_numpy(dtype=float) if "median_dist_ft" in agg.columns else None

    method = method.lower()
    if method == "none":
        return t_min, median, mean, std

    # Estimate points per second based on typical spacing (fall back to 1)
    if len(t_sec) >= 2:
        dt = np.median(np.diff(t_sec))
        pts_per_sec = 1.0 / dt if dt > 0 else 1.0
    else:
        pts_per_sec = 1.0

    if method == "moving":
        # Window in number of points
        window_pts = max(3, int(round(moving_window_s * pts_per_sec)))
        # Use pandas rolling for convenience
        s_mean = pd.Series(mean).rolling(window=window_pts, center=True, min_periods=max(1, window_pts // 2)).mean().to_numpy()
        s_std = pd.Series(std).rolling(window=window_pts, center=True, min_periods=max(1, window_pts // 2)).mean().to_numpy() if std is not None else None
        s_median = pd.Series(median).rolling(window=window_pts, center=True, min_periods=max(1, window_pts // 2)).mean().to_numpy() if median is not None else None
        return t_min, s_median, s_mean, s_std
    elif method == "loess":
        from statsmodels.nonparametric.smoothers_lowess import lowess

        lo_mean = lowess(mean, t_sec, frac=loess_frac, return_sorted=False)
        s_mean = np.asarray(lo_mean, dtype=float)
        s_std = None
        s_median = None
        if std is not None:
            lo_std = lowess(std, t_sec, frac=loess_frac, return_sorted=False)
            s_std = np.asarray(lo_std, dtype=float)
        if median is not None:
            lo_med = lowess(median, t_sec, frac=loess_frac, return_sorted=False)
            s_median = np.asarray(lo_med, dtype=float)
        return t_min, s_median, s_mean, s_std
    elif method == "savgol":
        from scipy.signal import savgol_filter

        window_pts = max(5, int(round(savgol_window_s * pts_per_sec)))
        window_pts = _ensure_odd(min(window_pts, max(5, (len(mean) // 2) * 2 - 1)))
        poly = min(savgol_poly, max(2, window_pts - 1))
        s_mean = savgol_filter(mean, window_length=window_pts, polyorder=poly, mode="interp")
        s_std = savgol_filter(std, window_length=window_pts, polyorder=min(2, poly), mode="interp") if std is not None else None
        s_median = savgol_filter(median, window_length=window_pts, polyorder=poly, mode="interp") if median is not None else None
        return t_min, s_median, s_mean, s_std
    else:
        # Unknown method: fallback to no smoothing
        return t_min, median, mean, std


def plot_overview_series(
    t_min: np.ndarray,
    mean: np.ndarray,
    output_path: str,
    median: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
    show_median: bool = False,
    band: str = "std",
    background: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    background_alpha: float = 0.06,
    background_size: float = 4.0,
    station_points: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    station_color: str = "darkred",
    station_size: float = 24.0,
    snapshot_points: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    snapshot_errors: Optional[np.ndarray] = None,
    snapshot_color: str = "purple",
    snapshot_size: float = 36.0,
) -> None:
    if t_min.size == 0:
        raise ValueError("No data to plot.")
    plt.figure(figsize=(10, 6))
    # Optional raw points in background
    if background is not None:
        bx, by = background
        if bx.size and by.size:
            plt.scatter(bx, by, s=background_size, alpha=background_alpha, color="black", edgecolors="none", label="Raw points")
    plt.plot(t_min, mean, color="navy", linewidth=2.2, label="Mean distance (smoothed)")
    # Optional station markers
    if station_points is not None:
        sx, sy = station_points
        if sx.size and sy.size:
            plt.scatter(sx, sy, s=station_size, color=station_color, edgecolors="white", linewidths=0.5, zorder=4, label="Stations")
    # Optional snapshot time markers with error bars
    if snapshot_points is not None:
        tx, ty = snapshot_points
        if tx.size and ty.size:
            if snapshot_errors is not None and snapshot_errors.size == ty.size:
                plt.errorbar(tx, ty, yerr=snapshot_errors, fmt='o', color=snapshot_color, ecolor=snapshot_color,
                             elinewidth=1.2, capsize=3, markersize=max(2.0, snapshot_size / 6.0), label="Snapshot mean ± std", zorder=5)
            else:
                plt.scatter(tx, ty, s=snapshot_size, color=snapshot_color, edgecolors="white", linewidths=0.5, zorder=5, label="Snapshot mean")
    if show_median and median is not None:
        plt.plot(t_min, median, color="darkorange", linewidth=1.8, alpha=0.8, label="Median distance (smoothed)")
    if band == "std" and std is not None:
        upper = mean + std
        lower = mean - std
        plt.fill_between(t_min, lower, upper, color="navy", alpha=0.15, label="±1 SD (smoothed)")
    plt.xlabel("Time since trip start (minutes)")
    plt.ylabel("Distance from trip start (feet)")
    plt.title("Aggregated Overview: Mean Distance vs Time (feet)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Aggregate mean distance at each time point across trips and plot the overview.")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    parser.add_argument(
        "--vehicles-csv",
        default=default_clean,
        help="Path to the vehicles CSV (cleaned preferred).",
    )
    parser.add_argument("--output-dir", default=default_root, help="Directory for outputs (PNG, CSV)")
    parser.add_argument("--time-bin-s", type=int, default=1, help="Time bin size in seconds for aggregation")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum samples required per time bin")
    parser.add_argument("--max-time-mins", type=float, default=None, help="Optional cutoff in minutes")
    parser.add_argument("--show-median", action="store_true", help="Overlay median distance line")
    parser.add_argument("--direction", choices=["inbound", "outbound"], default=None, help="Filter to specific direction")
    parser.add_argument("--both-directions", action="store_true", help="Generate separate overviews for inbound and outbound")
    # Station-to-station segmentation options
    parser.add_argument("--segment-by-stops", action="store_true", help="Build relative distance/time by station-to-station segments (resets t=0 at departures)")
    parser.add_argument("--stop-speed-threshold", type=float, default=0.0, help="Speed threshold to consider as moving (0 means strictly > 0)")
    parser.add_argument("--stop-min-duration-s", type=float, default=10.0, help="Minimum stopped duration (seconds) to count as a station stop")
    parser.add_argument("--segment-min-dist-ft", type=float, default=50.0, help="Minimum feet after departure before starting a segment (ignore creeping)")
    # Station detection options
    parser.add_argument("--detect-stations", action="store_true", help="Detect and write approximate station locations per direction")
    parser.add_argument("--station-bin-ft", type=float, default=100.0, help="Distance bin size (feet) for station clustering")
    parser.add_argument("--plot-stations", action="store_true", help="Overlay detected station locations as dots along the baseline curve")
    parser.add_argument("--station-marker-size", type=float, default=24.0, help="Marker size for station dots")
    # Snapshot time markers
    parser.add_argument("--snapshot-times-min", type=str, default=None, help="Comma-separated list of times (minutes) to annotate with mean±std markers, e.g. '1,5,10' ")
    parser.add_argument("--snapshot-marker-size", type=float, default=36.0, help="Marker size for snapshot dots")
    # Smoothing and background
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol", "none"], default="moving", help="Smoothing method for the overview curve")
    parser.add_argument("--smooth-window-s", type=int, default=15, help="Window (seconds) for moving average or Savitzky-Golay")
    parser.add_argument("--loess-frac", type=float, default=0.12, help="LOWESS fraction if using loess")
    parser.add_argument("--savgol-poly", type=int, default=2, help="Savitzky-Golay polynomial order")
    parser.add_argument("--background-points", action="store_true", help="Overlay raw data points lightly in the background")
    parser.add_argument("--background-max-points", type=int, default=50000, help="Max number of raw points to plot in background")
    parser.add_argument("--background-alpha", type=float, default=0.06, help="Alpha for background points")
    parser.add_argument("--background-size", type=float, default=4.0, help="Marker size for background points")
    # Relevance filtering
    parser.add_argument("--drop-stopped", action="store_true", help="Drop points with speed == 0 (if present)")
    parser.add_argument("--min-speed", type=float, default=None, help="Drop points below this speed (if present)")
    parser.add_argument("--max-speed", type=float, default=None, help="Drop points above this speed (if present)")
    parser.add_argument("--enforce-monotonic", action="store_true", help="Drop points that decrease distance vs time beyond a tolerance within a trip")
    parser.add_argument("--monotonic-tolerance-m", type=float, default=20.0, help="Tolerance (meters) for monotonic enforcement")
    parser.add_argument("--trim-quantile", type=float, default=0.01, help="Symmetric quantile trim per time bin (0 disables)")
    args = parser.parse_args()

    vehicles_csv = os.path.abspath(args.vehicles_csv)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading vehicles data from: {vehicles_csv}")
    vdf = load_vehicle_data(vehicles_csv)
    print(f"Loaded {len(vdf):,} rows.")

    def run_overview_for_direction(direction_label: str, direction_filter_value):
        print("Computing relative time and distance per trip ...")
        if args.segment_by_stops:
            rel_local = compute_relative_segmented(
                vdf,
                direction_filter=direction_filter_value,
                stop_speed_threshold=args.stop_speed_threshold,
                stop_min_duration_s=args.stop_min_duration_s,
                min_departure_dist_ft=args.segment_min_dist_ft,
            )
        else:
            rel_local = compute_relative(vdf, direction_filter=direction_filter_value)
        print(f"Prepared {len(rel_local):,} relative samples.")
        # Keep a copy of raw (unfiltered) relative data for background dots
        rel_raw_for_background = rel_local.copy()

        # Apply relevance filtering
        if any([
            args.drop_stopped,
            args.min_speed is not None,
            args.max_speed is not None,
            args.enforce_monotonic,
        ]):
            print("Filtering irrelevant/noisy points ...")
            rel_local = filter_rel_data(
                rel_local,
                drop_stopped=args.drop_stopped,
                min_speed=args.min_speed,
                max_speed=args.max_speed,
                enforce_monotonic=args.enforce_monotonic,
                monotonic_tolerance_m=args.monotonic_tolerance_m,
            )
            print(f"Remaining after filtering: {len(rel_local):,} samples.")

        max_time_s_local = args.max_time_mins * 60.0 if args.max_time_mins is not None else None
        print("Aggregating mean distance by time bin ...")
        agg_local = aggregate_over_time(
            rel_local,
            time_bin_s=args.time_bin_s,
            min_samples=args.min_samples,
            max_time_s=max_time_s_local,
            trim_quantile=args.trim_quantile,
        )
        suffix = f"_{direction_label}" if direction_label else ""
        agg_csv_path = os.path.join(output_dir, f"overview_profile{suffix}.csv")
        print(f"Writing aggregated overview CSV to: {agg_csv_path}")
        agg_local.to_csv(agg_csv_path, index=False)

        # Smoothing
        print(f"Applying smoothing: {args.smooth}")
        t_min_local, med_sm_local, mean_sm_local, std_sm_local = apply_smoothing(
            agg_local,
            method=args.smooth,
            time_bin_s=args.time_bin_s,
            moving_window_s=args.smooth_window_s,
            loess_frac=args.loess_frac,
            savgol_window_s=args.smooth_window_s,
            savgol_poly=args.savgol_poly,
        )

        png_path = os.path.join(output_dir, f"overview_profile{suffix}.png")
        print(f"Saving overview plot to: {png_path}")

        background_local = None
        if args.background_points:
            # Build background arrays from RAW relative samples (before filtering)
            rng = np.random.default_rng(42)
            bx = rel_raw_for_background["t_rel_s"].to_numpy(dtype=float) / 60.0
            by = rel_raw_for_background["d_rel_ft"].to_numpy(dtype=float)
            n = bx.size
            if n > args.background_max_points:
                idx = rng.choice(np.arange(n), size=args.background_max_points, replace=False)
                bx = bx[idx]
                by = by[idx]
            background_local = (bx, by)

        # Station detection and plotting
        station_points = None
        if args.detect_stations or args.plot_stations:
            stations_df = detect_stations(
                vdf,
                direction_filter=direction_filter_value,
                stop_speed_threshold=args.stop_speed_threshold,
                stop_min_duration_s=args.stop_min_duration_s,
                station_bin_ft=args.station_bin_ft,
            )
            if args.detect_stations:
                stations_path = os.path.join(output_dir, f"detected_stations_{direction_label}.csv")
                stations_df.to_csv(stations_path, index=False)
                print(f"Wrote detected stations to: {stations_path}")
            if args.plot_stations and not stations_df.empty and t_min_local.size:
                station_d = stations_df["station_distance_ft"].to_numpy(dtype=float)
                # Map station distances to baseline times by nearest distance on mean curve
                mean_arr = mean_sm_local
                t_arr = t_min_local
                idx = np.array([int(np.argmin(np.abs(mean_arr - d))) for d in station_d], dtype=int)
                station_t = t_arr[idx]
                station_points = (station_t, station_d)

        # Snapshot markers at specified times (based on aggregated, unsmoothed stats)
        snapshot_points = None
        snapshot_errors = None
        if args.snapshot_times_min:
            try:
                req_times = [float(x.strip()) for x in args.snapshot_times_min.split(',') if x.strip()]
            except Exception:
                req_times = []
            if len(req_times) > 0 and not agg_local.empty:
                agg_t = agg_local["t_min"].to_numpy(dtype=float)
                means = agg_local["mean_dist_ft"].to_numpy(dtype=float)
                stds = agg_local["std_dist_ft"].to_numpy(dtype=float) if "std_dist_ft" in agg_local.columns else np.zeros_like(means)
                chosen_t = []
                chosen_mean = []
                chosen_std = []
                for t_req in req_times:
                    idx = int(np.argmin(np.abs(agg_t - t_req)))
                    chosen_t.append(agg_t[idx])
                    chosen_mean.append(means[idx])
                    chosen_std.append(stds[idx] if np.isfinite(stds[idx]) else 0.0)
                snapshot_points = (np.array(chosen_t, dtype=float), np.array(chosen_mean, dtype=float))
                snapshot_errors = np.array(chosen_std, dtype=float)

        plot_overview_series(
            t_min_local,
            mean_sm_local,
            png_path,
            median=med_sm_local,
            std=std_sm_local,
            show_median=args.show_median,
            background=background_local,
            background_alpha=args.background_alpha,
            background_size=args.background_size,
            station_points=station_points,
            station_size=args.station_marker_size,
            snapshot_points=snapshot_points,
            snapshot_errors=snapshot_errors,
        )

    # Determine which runs to execute
    if args.both_directions:
        print("Generating overviews for both inbound and outbound directions...")
        run_overview_for_direction("inbound", "inbound")
        run_overview_for_direction("outbound", "outbound")
    else:
        # Use provided direction or all combined if None
        label = args.direction if args.direction else "all"
        run_overview_for_direction(label, args.direction)
    print("Done.")


if __name__ == "__main__":
    main()


