import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_gtfs(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Drop unnamed index-like columns
    drop_cols = [c for c in df.columns if isinstance(c, str) and (c.startswith('Unnamed') or c == '')]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    required = {'timestamp', 'vehicle_id', 'dist_ft'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['vehicle_id'] = df['vehicle_id'].astype(str)
    df['dist_ft'] = pd.to_numeric(df['dist_ft'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'vehicle_id', 'dist_ft']).sort_values(['vehicle_id', 'timestamp'])
    return df


def normalize_trips(df: pd.DataFrame, enforce_monotonic: bool = True) -> Dict[str, pd.DataFrame]:
    trips: Dict[str, pd.DataFrame] = {}
    for vid, g in df.groupby('vehicle_id'):
        g = g.sort_values('timestamp').copy()
        t0 = g['timestamp'].iloc[0]
        d0 = g['dist_ft'].iloc[0]
        g['t_rel_s'] = (g['timestamp'] - t0).dt.total_seconds().astype(float)
        g['d_rel_ft'] = (g['dist_ft'] - d0).astype(float)
        if enforce_monotonic:
            g['d_rel_ft'] = g['d_rel_ft'].cummax()
        trips[vid] = g[['timestamp', 't_rel_s', 'd_rel_ft']].copy()
    return trips


def build_baseline(trips: Dict[str, pd.DataFrame], freq_s: int = 1, max_time_mins: float = 60.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Resample each trip to uniform grid from 0 to common max time
    max_t = 0.0
    for g in trips.values():
        if not g.empty:
            max_t = max(max_t, float(g['t_rel_s'].iloc[-1]))
    max_t = min(max_t, max_time_mins * 60.0)
    grid = np.arange(0.0, max_t + 1e-9, float(freq_s))

    resampled: List[np.ndarray] = []
    for g in trips.values():
        if g.empty:
            continue
        t = g['t_rel_s'].to_numpy(dtype=float)
        d = g['d_rel_ft'].to_numpy(dtype=float)
        if t.size < 2:
            continue
        # Clip to max grid end
        mask = t <= grid[-1]
        t = t[mask]
        d = d[mask]
        # Interpolate distance at uniform grid
        d_i = np.interp(grid, t, d, left=d[0], right=np.nan)
        resampled.append(d_i)

    if not resampled:
        raise ValueError('No trips to build baseline')

    # Stack and compute per-time aggregates ignoring NaNs
    mat = np.vstack(resampled)
    baseline = np.nanmedian(mat, axis=0)
    q10 = np.nanpercentile(mat, 10, axis=0)
    q90 = np.nanpercentile(mat, 90, axis=0)
    return grid, baseline, q10, q90


def fit_intercept_adjustment(t_baseline: np.ndarray, y_baseline: np.ndarray, obs_t: np.ndarray, obs_y: np.ndarray) -> float:
    # Interpolate baseline at observed times
    y_b_at_obs = np.interp(obs_t, t_baseline, y_baseline)
    residuals = obs_y - y_b_at_obs
    if residuals.size == 0:
        return 0.0
    # Robust intercept via median residual
    return float(np.median(residuals))


def make_prediction_plot(
    baseline_t: np.ndarray,
    baseline_y: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
    trip: pd.DataFrame,
    cutoffs_s: List[int],
    title: str,
    output_png: str,
) -> None:
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # Uncertainty band from historical spread
    ax.fill_between(baseline_t / 60.0, q10, q90, color='#d9e6ff', alpha=0.6, label='Historical band (10–90%)')
    ax.plot(baseline_t / 60.0, baseline_y, color='navy', linewidth=2.2, label='Historical baseline (median)')

    t = trip['t_rel_s'].to_numpy(dtype=float)
    d = trip['d_rel_ft'].to_numpy(dtype=float)

    # Plot full actual for reference (thin gray)
    ax.plot(t / 60.0, d, color='#aaaaaa', linewidth=1.0, alpha=0.8, label='Actual (reference)')

    colors = ['crimson', 'seagreen', 'darkorange']
    for i, cutoff in enumerate(cutoffs_s):
        mask = t <= cutoff
        t_obs = t[mask]
        d_obs = d[mask]
        if t_obs.size < 2:
            continue
        delta = fit_intercept_adjustment(baseline_t, baseline_y, t_obs, d_obs)

        # Show observed portion
        ax.plot(t_obs / 60.0, d_obs, color=colors[i % len(colors)], linewidth=1.8, label=f'Observed to {int(cutoff/60)} min')

        # Prediction from cutoff to end using adjusted baseline
        mask_future = baseline_t >= cutoff
        t_future_min = baseline_t[mask_future] / 60.0
        y_future = baseline_y[mask_future] + delta
        ax.plot(t_future_min, y_future, color=colors[i % len(colors)], linestyle='--', linewidth=2.0, label=f'Prediction at {int(cutoff/60)} min')

    ax.set_xlabel('Time since start (minutes)')
    ax.set_ylabel('Distance from start (feet)')
    ax.set_title(title)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='best')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Real-time prediction demo using historical GTFS baseline.')
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_gtfs = os.path.join(default_root, "Gio's Data", 'gtfs_data_pt_with_dists.csv')
    parser.add_argument('--gtfs', default=default_gtfs)
    parser.add_argument('--vehicles', default='2072,2134')
    parser.add_argument('--freq-s', type=int, default=1)
    parser.add_argument('--max-time-mins', type=float, default=60.0)
    parser.add_argument('--cutoffs-min', default='2,5,8', help='Comma-separated minutes for prediction cutoffs')
    parser.add_argument('--out-dir', default=os.path.join(default_root, 'realtime_outputs'))
    args = parser.parse_args()

    df = read_gtfs(args.gtfs)
    trips = normalize_trips(df)
    baseline_t, baseline_y, q10, q90 = build_baseline(trips, freq_s=args.freq_s, max_time_mins=args.max_time_mins)

    vehicles = [v.strip() for v in args.vehicles.split(',') if v.strip()]
    cutoffs = [int(float(m)*60) for m in args.cutoffs_min.split(',') if m.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    for vid in vehicles:
        if vid not in trips:
            print(f"Skipping {vid}: no trip found")
            continue
        trip = trips[vid]
        out_png = os.path.join(args.out_dir, f'realtime_prediction_vehicle_{vid}.png')
        make_prediction_plot(
            baseline_t=baseline_t,
            baseline_y=baseline_y,
            q10=q10,
            q90=q90,
            trip=trip,
            cutoffs_s=cutoffs,
            title=f'Real-time prediction demo – vehicle {vid}',
            output_png=out_png,
        )
        print(f'Saved: {out_png}')


if __name__ == '__main__':
    main()



