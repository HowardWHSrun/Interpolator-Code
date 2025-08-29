import argparse
import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_kline(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Drop unnamed index-like columns
    drop_cols = [c for c in df.columns if isinstance(c, str) and (c.startswith('Unnamed') or c == '')]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    required = {'timestamp', 'trip_id', 'dist_from_start'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['trip_id'] = df['trip_id'].astype(str)
    df['dist_from_start'] = pd.to_numeric(df['dist_from_start'], errors='coerce')
    # Direction is optional but preferred
    if 'direction' in df.columns:
        df['direction'] = df['direction'].astype(str).str.lower()
    df = df.dropna(subset=['timestamp', 'trip_id', 'dist_from_start'])
    df = df.sort_values(['trip_id', 'timestamp'])
    return df


def trips_to_rel(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    trips: Dict[str, pd.DataFrame] = {}
    for tid, g in df.groupby('trip_id'):
        g = g.sort_values('timestamp').copy()
        t0 = g['timestamp'].iloc[0]
        d0 = g['dist_from_start'].iloc[0]
        g['t_rel_s'] = (g['timestamp'] - t0).dt.total_seconds().astype(float)
        g['d_rel_ft'] = (g['dist_from_start'] - d0).astype(float)
        # light monotonic enforcement
        g['d_rel_ft'] = g['d_rel_ft'].cummax()
        keep_cols = ['timestamp', 't_rel_s', 'd_rel_ft']
        if 'direction' in g.columns:
            keep_cols.append('direction')
        trips[str(tid)] = g[keep_cols].copy()
    return trips


def build_baseline(
    trips: Dict[str, pd.DataFrame],
    freq_s: int = 1,
    max_time_mins: float = 60.0,
    direction_filter: Optional[str] = None,
    background_max_points: int = 50000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Determine common time grid
    max_t = 0.0
    def _dir_ok(g: pd.DataFrame) -> bool:
        if direction_filter is None or 'direction' not in g.columns:
            return True
        # majority vote direction within trip
        vals = g['direction'].dropna().astype(str).str.lower()
        if vals.empty:
            return False
        maj = vals.value_counts().idxmax()
        return maj == direction_filter.lower()

    selected: List[pd.DataFrame] = []
    for g in trips.values():
        if not _dir_ok(g):
            continue
        selected.append(g)
        if not g.empty:
            max_t = max(max_t, float(g['t_rel_s'].iloc[-1]))
    max_t = min(max_t, max_time_mins * 60.0)
    grid = np.arange(0.0, max_t + 1e-9, float(freq_s))

    resampled: List[np.ndarray] = []
    bg_t_list: List[np.ndarray] = []
    bg_d_list: List[np.ndarray] = []
    for g in selected:
        if g.empty:
            continue
        t = g['t_rel_s'].to_numpy(dtype=float)
        d = g['d_rel_ft'].to_numpy(dtype=float)
        if t.size < 2:
            continue
        mask = t <= grid[-1]
        t = t[mask]
        d = d[mask]
        d_i = np.interp(grid, t, d, left=d[0], right=np.nan)
        resampled.append(d_i)
        bg_t_list.append(t)
        bg_d_list.append(d)

    if not resampled:
        raise ValueError('No eligible trips to build baseline for the specified subset')

    mat = np.vstack(resampled)
    median = np.nanmedian(mat, axis=0)
    q10 = np.nanpercentile(mat, 10, axis=0)
    q90 = np.nanpercentile(mat, 90, axis=0)
    if bg_t_list:
        bg_t = np.concatenate(bg_t_list)
        bg_d = np.concatenate(bg_d_list)
        # Subsample background points for plotting if too many
        if bg_t.size > background_max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(np.arange(bg_t.size), size=background_max_points, replace=False)
            bg_t = bg_t[idx]
            bg_d = bg_d[idx]
    else:
        bg_t = np.array([], dtype=float)
        bg_d = np.array([], dtype=float)
    return grid, median, q10, q90, bg_t, bg_d


def robust_intercept(baseline_t: np.ndarray, baseline_y: np.ndarray, obs_t: np.ndarray, obs_y: np.ndarray) -> float:
    yb = np.interp(obs_t, baseline_t, baseline_y)
    res = obs_y - yb
    if res.size == 0:
        return 0.0
    return float(np.median(res))


def fit_intercept_and_shift(
    baseline_t: np.ndarray,
    baseline_y: np.ndarray,
    obs_t: np.ndarray,
    obs_y: np.ndarray,
    shift_range_s: int = 60,
    shift_step_s: int = 1,
) -> Tuple[float, float, float]:
    """Return (best_delta_ft, best_shift_s, best_rmse)."""
    best_rmse = float('inf')
    best_delta = 0.0
    best_shift = 0.0
    if obs_t.size < 2:
        return best_delta, best_shift, best_rmse

    shifts = np.arange(-abs(shift_range_s), abs(shift_range_s) + 1e-9, max(1, abs(shift_step_s)))
    for s in shifts:
        yb = np.interp(obs_t + s, baseline_t, baseline_y, left=np.nan, right=np.nan)
        mask = ~np.isnan(yb)
        if mask.sum() < 3:
            continue
        resid = obs_y[mask] - yb[mask]
        delta = float(np.median(resid))
        err = obs_y[mask] - (yb[mask] + delta)
        rmse = float(np.sqrt(np.mean(err * err)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_delta = delta
            best_shift = float(s)
    return best_delta, best_shift, best_rmse


def make_prediction_plot(
    baseline_t: np.ndarray,
    baseline_y: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
    trip: pd.DataFrame,
    cutoffs_s: List[int],
    title: str,
    output_png: str,
    optimize_shift: bool = False,
    shift_range_s: int = 60,
    shift_step_s: int = 1,
    background_points: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    simple_only: bool = True,
    plot_max_min: Optional[float] = None,
) -> None:
    plt.figure(figsize=(12, 8))
    ax = plt.gca()
    # Background points (all trips contributing to baseline)
    if background_points is not None:
        bt, bd = background_points
        if bt.size and bd.size:
            if plot_max_min is not None:
                cap_s = float(plot_max_min) * 60.0
                m_bg = bt <= cap_s
                bt_plot = bt[m_bg]
                bd_plot = bd[m_bg]
            else:
                bt_plot = bt
                bd_plot = bd
            plt.scatter(bt_plot / 60.0, bd_plot, s=3, alpha=0.12, color='gray', edgecolors='none', label='All trips (points)')

    # Historical band and baseline
    if plot_max_min is not None:
        cap_s = float(plot_max_min) * 60.0
        m_b = baseline_t <= cap_s
        bt_plot = baseline_t[m_b]
        by_plot = baseline_y[m_b]
        q10_plot = q10[m_b]
        q90_plot = q90[m_b]
    else:
        bt_plot = baseline_t
        by_plot = baseline_y
        q10_plot = q10
        q90_plot = q90
    ax.fill_between(bt_plot / 60.0, q10_plot, q90_plot, color='#e9f1ff', alpha=0.9, label='Historical 10–90% band')
    ax.plot(bt_plot / 60.0, by_plot, color='navy', linewidth=1.2, alpha=0.5, label='Historical median baseline')

    t = trip['t_rel_s'].to_numpy(dtype=float)
    d = trip['d_rel_ft'].to_numpy(dtype=float)
    # Highlight the selected trip (compare case)
    if plot_max_min is not None:
        m_trip = (t / 60.0) <= float(plot_max_min)
        t_plot = t[m_trip]
        d_plot = d[m_trip]
    else:
        t_plot = t
        d_plot = d
    # Draw trip as red dots for visual comparison
    ax.scatter(t_plot / 60.0, d_plot, s=10, alpha=0.9, color='crimson', edgecolors='white', linewidths=0.2, label='Selected trip (points)')
    # In simple mode, draw only one fitted line (no observed/prediction segments)
    if simple_only:
        if optimize_shift:
            delta, shift_s, _ = fit_intercept_and_shift(
                baseline_t, baseline_y, t, d, shift_range_s=shift_range_s, shift_step_s=shift_step_s
            )
        else:
            delta = robust_intercept(baseline_t, baseline_y, t, d)
            shift_s = 0.0
        fitted_t = (baseline_t + shift_s) / 60.0
        fitted_y = baseline_y + delta
        if plot_max_min is not None:
            m_fit = fitted_t <= float(plot_max_min)
            fitted_t = fitted_t[m_fit]
            fitted_y = fitted_y[m_fit]
        ax.plot(fitted_t, fitted_y, color='navy', linewidth=2.4, label=f'Fitted baseline (Δt={shift_s:.0f}s, Δd={delta:.0f}ft)')
    else:
        # Legacy multi-cutoff mode (kept for completeness)
        colors = ['crimson', 'seagreen', 'darkorange']
        for i, cutoff in enumerate(cutoffs_s):
            obs_mask = t <= cutoff
            t_obs = t[obs_mask]
            d_obs = d[obs_mask]
            if t_obs.size < 2:
                continue
            if optimize_shift:
                delta, shift_s, _ = fit_intercept_and_shift(baseline_t, baseline_y, t_obs, d_obs, shift_range_s=shift_range_s, shift_step_s=shift_step_s)
            else:
                delta = robust_intercept(baseline_t, baseline_y, t_obs, d_obs)
                shift_s = 0.0
            fut_mask = baseline_t >= cutoff
            future_t = baseline_t[fut_mask] + shift_s
            ax.plot(future_t / 60.0, baseline_y[fut_mask] + delta, color=colors[i % len(colors)], linestyle='--', linewidth=2.0, label=f'Prediction at {int(cutoff/60)} min (Δt={shift_s:.0f}s, Δd={delta:.0f}ft)')

    ax.set_xlabel('Time since start (minutes)')
    ax.set_ylabel('Distance from start (feet)')
    ax.set_title(title)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='best')
    if plot_max_min is not None:
        ax.set_xlim(0, float(plot_max_min))
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Real-time predictor using 4_k_line_data_with_trip_id_clean.csv with directional baselines')
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_csv = os.path.join(default_root, '4_k_line_data_with_trip_id_clean.csv')
    parser.add_argument('--kline-csv', default=default_csv)
    parser.add_argument('--current-trip-id', default=None, help='Trip to simulate as real-time (defaults to densest trip)')
    parser.add_argument('--top-n-trips', type=int, default=1, help='If >1, generate outputs for top-N densest trips')
    parser.add_argument('--freq-s', type=int, default=1)
    parser.add_argument('--max-time-mins', type=float, default=60.0)
    parser.add_argument('--cutoffs-min', default='2,5,8')
    parser.add_argument('--out-dir', default=os.path.join(default_root, 'kline_realtime_outputs'))
    parser.add_argument('--optimize-shift', action='store_true', help='Optimize a time shift along with intercept when fitting baseline to observations')
    parser.add_argument('--shift-range-s', type=int, default=60)
    parser.add_argument('--shift-step-s', type=int, default=1)
    parser.add_argument('--background-max-points', type=int, default=50000, help='Max background points to scatter (subsampled)')
    parser.add_argument('--plot-max-mins', type=float, default=None, help='Cap plot to this many minutes (ignore later times)')
    args = parser.parse_args()

    df = load_kline(args.kline_csv)
    trips = trips_to_rel(df)

    # Build list of trips to render
    if args.top_n_trips and args.top_n_trips > 1:
        sizes = df.groupby('trip_id').size().sort_values(ascending=False)
        target_trip_ids = [str(t) for t in sizes.index[: args.top_n_trips].tolist()]
    else:
        if args.current_trip_id:
            target_trip_ids = [str(args.current_trip_id)]
        else:
            sizes = df.groupby('trip_id').size().sort_values(ascending=False)
            target_trip_ids = [str(sizes.index[0])]

    os.makedirs(args.out_dir, exist_ok=True)

    for current_tid in target_trip_ids:
        if current_tid not in trips:
            print(f"Skipping {current_tid}: not found")
            continue
        # Direction of this trip
        direction = None
        if 'direction' in df.columns:
            gdir = df[df['trip_id'] == current_tid]['direction'].dropna().astype(str).str.lower()
            if not gdir.empty:
                direction = gdir.value_counts().idxmax()

        baseline_t, baseline_y, q10, q90, bg_t, bg_d = build_baseline(
            trips,
            freq_s=args.freq_s,
            max_time_mins=args.max_time_mins,
            direction_filter=direction,
            background_max_points=args.background_max_points,
        )
        trip = trips[current_tid]
        cutoffs = [int(float(m) * 60) for m in args.cutoffs_min.split(',') if m.strip()]

        out_png = os.path.join(args.out_dir, f'kline_realtime_prediction_{current_tid}.png')
        make_prediction_plot(
            baseline_t=baseline_t,
            baseline_y=baseline_y,
            q10=q10,
            q90=q90,
            trip=trip,
            cutoffs_s=cutoffs,
            title=f'K-line real-time prediction – trip {current_tid} (dir={direction or "unknown"})',
            output_png=out_png,
            optimize_shift=args.optimize_shift,
            shift_range_s=args.shift_range_s,
            shift_step_s=args.shift_step_s,
            background_points=(bg_t, bg_d),
            plot_max_min=args.plot_max_mins,
        )
        print(f'Saved: {out_png}')


if __name__ == '__main__':
    main()


