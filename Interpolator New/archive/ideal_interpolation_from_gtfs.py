import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def read_gtfs_with_distances(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Drop unnamed index columns
    drop_cols: List[str] = []
    for c in df.columns:
        if isinstance(c, str) and (c.startswith("Unnamed") or c == ""):
            drop_cols.append(c)
    if drop_cols:
        df = df.drop(columns=drop_cols)

    required = {"timestamp", "dist_ft"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in GTFS CSV: {missing}")

    # Normalize types
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["dist_ft"] = pd.to_numeric(df["dist_ft"], errors="coerce")
    if "vehicle_id" in df.columns:
        df["vehicle_id"] = df["vehicle_id"].astype(str)

    df = df.dropna(subset=["timestamp", "dist_ft"]).sort_values(["vehicle_id", "timestamp"]) if "vehicle_id" in df.columns else df.dropna(subset=["timestamp", "dist_ft"]).sort_values("timestamp")
    return df


def build_ideal_curve(
    ts: np.ndarray,
    d_ft: np.ndarray,
    ema_window_s: float = 30.0,
    max_speed_ftps: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth, monotonic distance curve.

    Returns (t_rel_s, ideal_dist_ft, ideal_speed_ftps) at original sample times.
    """
    # Convert to relative seconds
    t0 = ts[0]
    t_rel = (ts - t0).astype("timedelta64[s]").astype(float)

    # Remove non-increasing time steps by filtering
    keep_idx: List[int] = [0]
    for i in range(1, t_rel.size):
        if t_rel[i] > t_rel[keep_idx[-1]]:
            keep_idx.append(i)
    t_rel = t_rel[keep_idx]
    d_ft = d_ft[keep_idx]

    # Compute raw speeds
    dt = np.diff(t_rel)
    dd = np.diff(d_ft)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = dd / dt
    v = np.where(~np.isfinite(v), 0.0, v)
    v = np.clip(v, 0.0, max_speed_ftps)  # no negative speeds; cap outliers

    # Smooth speeds using EMA in continuous time
    # Convert ema_window_s to alpha per sample: alpha = 1 - exp(-dt/window)
    v_sm = np.empty_like(v)
    if v.size:
        v_sm[0] = v[0]
        for i in range(1, v.size):
            alpha = 1.0 - np.exp(-dt[i - 1] / max(ema_window_s, 1e-6))
            alpha = np.clip(alpha, 0.0, 1.0)
            v_sm[i] = (1 - alpha) * v_sm[i - 1] + alpha * v[i]
    else:
        v_sm = v

    # Integrate smoothed speeds to distance (monotonic by construction)
    ideal_dist = np.empty_like(t_rel)
    ideal_dist[0] = float(d_ft[0])
    for i in range(1, t_rel.size):
        dt_i = t_rel[i] - t_rel[i - 1]
        # use the smoothed speed for the interval ending at i
        step_speed = v_sm[i - 1] if v_sm.size else 0.0
        ideal_dist[i] = ideal_dist[i - 1] + step_speed * dt_i

    # Optional enforce non-decreasing compared to raw (very light touch)
    ideal_dist = np.maximum.accumulate(ideal_dist)

    # Compute corresponding speeds from the ideal curve
    ideal_v = np.zeros_like(ideal_dist)
    if ideal_dist.size > 1:
        ideal_v[1:] = np.diff(ideal_dist) / dt
        ideal_v[0] = ideal_v[1]

    return t_rel, ideal_dist, ideal_v


def resample_to_frequency(
    ts: np.ndarray,
    t_rel_s: np.ndarray,
    ideal_dist_ft: np.ndarray,
    freq_s: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample ideal distance to a uniform time grid using time interpolation."""
    # Build a time-indexed series
    ser = pd.Series(ideal_dist_ft, index=pd.to_datetime(ts))
    full_index = pd.date_range(start=ser.index[0], end=ser.index[-1], freq=f"{int(freq_s)}S")
    ser = ser.reindex(full_index).interpolate(method="time")
    t_rel_dense = (ser.index - ser.index[0]).total_seconds().astype(float)
    d_dense = ser.to_numpy()
    return t_rel_dense, d_dense


def plot_overlay(raw_ts: np.ndarray, raw_d: np.ndarray, ideal_ts: np.ndarray, ideal_d: np.ndarray, title: str, output_png: str) -> None:
    plt.figure(figsize=(11, 7))
    ax = plt.gca()
    ax.scatter(raw_ts, raw_d, s=6, color="#cccccc", alpha=0.6, edgecolors="none", label="GTFS points")
    ax.plot(ideal_ts, ideal_d, color="navy", linewidth=2.2, label="Ideal interpolation")
    ax.set_xlabel("Time")
    ax.set_ylabel("Distance along route (feet)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc="best")
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()


def process_vehicle(df: pd.DataFrame, vehicle_id: str, freq_s: int, ema_window_s: float, max_speed_ftps: float, out_dir: str) -> Tuple[str, str]:
    dfx = df[df.get("vehicle_id", "").astype(str) == str(vehicle_id)].copy()
    if dfx.empty:
        raise ValueError(f"No data for vehicle_id {vehicle_id}")
    dfx = dfx.sort_values("timestamp")
    ts = dfx["timestamp"].to_numpy()
    d = dfx["dist_ft"].to_numpy(dtype=float)

    t_rel, ideal_dist, ideal_v = build_ideal_curve(ts, d, ema_window_s=ema_window_s, max_speed_ftps=max_speed_ftps)

    # Resample to uniform grid for a clean curve
    t_rel_dense, d_dense = resample_to_frequency(ts, t_rel, ideal_dist, freq_s=freq_s)
    ts_dense = pd.to_datetime(ts[0]) + pd.to_timedelta(t_rel_dense, unit="s")

    # Save CSV
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"ideal_interpolation_vehicle_{vehicle_id}.csv")
    out_df = pd.DataFrame({
        "timestamp": ts_dense,
        "t_rel_s": t_rel_dense,
        "ideal_dist_ft": d_dense,
    })
    out_df.to_csv(csv_path, index=False)

    # Plot
    png_path = os.path.join(out_dir, f"ideal_interpolation_vehicle_{vehicle_id}.png")
    plot_overlay(raw_ts=dfx["timestamp"].to_numpy(), raw_d=d, ideal_ts=ts_dense, ideal_d=d_dense, title=f"Ideal interpolation – vehicle {vehicle_id}", output_png=png_path)

    return csv_path, png_path


def main():
    parser = argparse.ArgumentParser(description="Build an ideal, smooth, monotonic interpolation from GTFS distance-time data.")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_gtfs = os.path.join(default_root, "Gio's Data", "gtfs_data_pt_with_dists.csv")
    default_out_dir = os.path.join(default_root, "ideal_outputs")

    parser.add_argument("--input", default=default_gtfs)
    parser.add_argument("--vehicles", default="2072,2134", help="Comma-separated vehicle_ids to process")
    parser.add_argument("--freq-s", type=int, default=1, help="Output sampling frequency in seconds")
    parser.add_argument("--ema-window-s", type=float, default=30.0, help="Exponential moving average window (seconds) applied to speed")
    parser.add_argument("--max-speed-ftps", type=float, default=80.0, help="Speed cap during smoothing (ft/s)")
    parser.add_argument("--out-dir", default=default_out_dir)

    args = parser.parse_args()

    df = read_gtfs_with_distances(args.input)
    vehicles: List[str] = [v.strip() for v in str(args.vehicles).split(',') if v.strip()]

    for vid in vehicles:
        csv_path, png_path = process_vehicle(
            df=df,
            vehicle_id=vid,
            freq_s=args.freq_s,
            ema_window_s=args.ema_window_s,
            max_speed_ftps=args.max_speed_ftps,
            out_dir=args.out_dir,
        )
        print(f"Saved: {csv_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()



