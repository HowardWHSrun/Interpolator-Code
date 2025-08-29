#!/usr/bin/env python3
"""
OverviewStatFit.py

Goal
-----
Create one overview plot per direction (Inbound/Outbound) that:
- plots ALL GPS points for a selected full trip, and
- overlays a single statistically smoothed line that represents the best
  approximation across all points (no per-segment interpolation).

Layout matches prior overviews:
1) Distance vs Time (scatter of GPS, one smooth line x(t))
2) Velocity vs Time (GPS scatter, derivative of x(t))
3) Velocity vs Distance (GPS scatter, v(x) from smoothed profile)

Notes
-----
- Uses scipy UnivariateSpline to fit distance vs time with a tunable
  smoothing strength.
- Direction is selected via the same heuristic as `Interpolator.py`:
  choose the trip in each direction with the largest distance span, and
  rebase time so the trip starts at t=0.
- Stations (if available) are plotted as small red dots on all panels at
  the nearest smoothed sample to each station distance.

CLI
---
python3 OverviewStatFit.py --csv data/4_k_line_data_with_trip_id.csv \
                           --smooth-frac 0.02

Outputs
-------
trajectory_analysis_output/Results/overview/
  - inbound_full_trip_overview_statfit.png
  - outbound_full_trip_overview_statfit.png
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from matplotlib import patheffects as pe


# -------------------------- Styling / speed tweaks -------------------------- #
def set_plot_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "font.size": 11,
        # speed / safety
        "path.simplify": True,
        "path.simplify_threshold": 1.0,
        "agg.path.chunksize": 20000,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.34,
    })


def safe_savefig(fig: plt.Figure, path: Path, dpi: int = 220, pad: float = 0.34) -> None:
    fig.canvas.draw()
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=pad, facecolor='white')


# ------------------------------- I/O utilities ------------------------------ #
def ensure_output_dirs(base: Path) -> dict[str, Path]:
    base.mkdir(exist_ok=True)
    dirs = {
        'overview': base / 'overview',
        'reports':  base / 'reports'
    }
    for d in dirs.values():
        d.mkdir(exist_ok=True)
    return dirs


def load_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    need = {'timestamp', 'dist_from_start', 'speed'}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"CSV missing columns: {miss}")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    t0 = df['timestamp'].min()
    df['time_seconds'] = (df['timestamp'] - t0).dt.total_seconds()
    return df


def guess_direction_values(df: pd.DataFrame) -> tuple[object | None, object | None]:
    if 'direction' not in df.columns:
        return (None, None)
    vals = pd.Series(df['direction'].dropna().unique())
    if vals.empty:
        return (None, None)
    if vals.dtype == object:
        lo = vals.astype(str).str.lower()
        # Use non-capturing groups to avoid pandas regex group warning
        inbound = vals[lo.str.contains(r'\b(?:in|ib|inbound)\b', regex=True, na=False)]
        outbound = vals[lo.str.contains(r'\b(?:out|ob|outbound)\b', regex=True, na=False)]
        in_val = inbound.iloc[0] if len(inbound) else (vals.iloc[0] if len(vals) else None)
        out_val = outbound.iloc[0] if len(outbound) else (vals.iloc[1] if len(vals) > 1 else None)
        return (in_val, out_val)
    return (vals.min(), vals.max() if len(vals) > 1 else None)


def pick_full_trip(df: pd.DataFrame, direction_value) -> tuple[str | None, pd.DataFrame | None]:
    if ('trip_id' not in df.columns) or ('direction' not in df.columns):
        return (None, None)
    sub = df[df['direction'] == direction_value].copy()
    if sub.empty:
        return (None, None)
    spans = sub.groupby('trip_id')['dist_from_start'].agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
    if spans.empty:
        return (None, None)
    best = spans.index[0]
    trip = sub[sub['trip_id'] == best].sort_values('timestamp').reset_index(drop=True)
    t0 = trip['time_seconds'].min()
    trip['t_rel'] = trip['time_seconds'] - t0
    return (str(best), trip)


def load_stations(station_csv: str | Path) -> dict[str, list[float]]:
    inbound, outbound = [], []
    try:
        candidates = [Path(station_csv), Path('data') / station_csv, Path('docs/data') / station_csv]
        path = None
        for c in candidates:
            if c.exists():
                path = c
                break
        if path is None:
            return {'inbound': inbound, 'outbound': outbound}
        sdf = pd.read_csv(path)
        def _is_station(v) -> bool:
            try:
                return 'station' in str(v).lower()
            except Exception:
                return False
        for _, r in sdf.iterrows():
            if not _is_station(r.get('type')):
                continue
            try:
                dist_ft = float(r.get('Distance'))
            except Exception:
                continue
            dir_val = str(r.get('Direction') or r.get('direction') or '').strip().lower()
            if not dir_val:
                continue
            if dir_val.startswith('in'):
                inbound.append(dist_ft)
            elif dir_val.startswith('out'):
                outbound.append(dist_ft)
        inbound.sort(); outbound.sort()
        return {'inbound': inbound, 'outbound': outbound}
    except Exception:
        return {'inbound': inbound, 'outbound': outbound}


# ------------------------------ Core smoothing ------------------------------ #
def fit_distance_spline(t: np.ndarray, x_m: np.ndarray, smooth_frac: float = 0.02) -> UnivariateSpline:
    """
    Fit a smoothing spline x(t) to distance (meters) vs time (s).

    smooth_frac controls the overall smoothness via s ≈ smooth_frac * N * var(x).
    This yields a dimensionally consistent residual allowance.
    """
    t = np.asarray(t, dtype=float)
    x_m = np.asarray(x_m, dtype=float)
    N = max(2, len(t))
    var_x = float(np.var(x_m)) if N > 1 else 1.0
    s = max(0.0, smooth_frac * N * var_x)
    # Ensure strictly increasing t for spline stability
    order = np.argsort(t)
    t_sorted = t[order]
    x_sorted = x_m[order]
    # For near-duplicate times, add a tiny epsilon
    eps = np.finfo(float).eps
    for i in range(1, len(t_sorted)):
        if t_sorted[i] <= t_sorted[i - 1]:
            t_sorted[i] = t_sorted[i - 1] + eps
    spl = UnivariateSpline(t_sorted, x_sorted, s=s)
    return spl


def evaluate_profile(spline: UnivariateSpline, t_min: float, t_max: float, num: int = 900) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tt = np.linspace(float(t_min), float(t_max), int(max(20, num)))
    x_m = spline(tt)
    v_ms = spline.derivative(1)(tt)
    # Enforce nonnegative speeds and reasonable caps if needed
    v_ms = np.maximum(v_ms, 0.0)
    return tt, x_m, v_ms


# --------------------------------- Plotting -------------------------------- #
def plot_overview_statfit(trip_df: pd.DataFrame, tt: np.ndarray, x_m: np.ndarray, v_ms: np.ndarray,
                          title: str, out_path: Path, stations_ft: list[float] | None = None,
                          tcol: str = 't_rel',
                          vt_smooth: np.ndarray | None = None, v_of_t_smooth: np.ndarray | None = None,
                          xd_smooth: np.ndarray | None = None, v_of_d_smooth: np.ndarray | None = None,
                          agg_tt: np.ndarray | None = None, agg_x_m: np.ndarray | None = None, agg_v_ms: np.ndarray | None = None) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.12, hspace=0.15)
    fig.suptitle(title, fontweight='bold')

    # 1) Distance vs Time
    ax1.scatter(trip_df[tcol], trip_df['dist_from_start'] * 0.3048, s=6, alpha=0.25, label='GPS', rasterized=True, zorder=1)
    line1, = ax1.plot(tt, x_m, '-', lw=2.6, color='black', alpha=0.95, label='Smoothed', zorder=5)
    line1.set_path_effects([pe.Stroke(linewidth=3.6, foreground='white', alpha=0.9), pe.Normal()])
    # Optional overlay of ALL-trips best-estimate curve
    if agg_tt is not None and agg_x_m is not None and len(agg_tt) and len(agg_x_m):
        line1b, = ax1.plot(agg_tt, agg_x_m, '-', lw=2.3, color='darkorange', alpha=0.95, label='All-trips best estimate', zorder=6)
        line1b.set_path_effects([pe.Stroke(linewidth=3.2, foreground='white', alpha=0.9), pe.Normal()])
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Distance (m)')
    ax1.set_title('Distance vs Time (all points; smoothed line)')
    ax1.legend(loc='upper left')

    # 2) Velocity vs Time
    ax2.scatter(trip_df[tcol], trip_df['speed'], s=6, alpha=0.25, label='GPS', rasterized=True, zorder=1)
    line2, = ax2.plot(tt, v_ms, '-', lw=2.6, color='black', alpha=0.95, label='From smoothed distance (dx/dt)', zorder=5)
    line2.set_path_effects([pe.Stroke(linewidth=3.6, foreground='white', alpha=0.9), pe.Normal()])
    # Optional direct smoothing of speed(t)
    if vt_smooth is not None and v_of_t_smooth is not None and len(vt_smooth) and len(v_of_t_smooth):
        line2b, = ax2.plot(vt_smooth, v_of_t_smooth, '-', lw=2.0, color='teal', alpha=0.95, label='Smoothed speed(t)', zorder=6)
        line2b.set_path_effects([pe.Stroke(linewidth=2.8, foreground='white', alpha=0.9), pe.Normal()])
    ax2.axhline(26.8224, ls='--', lw=1, alpha=0.6, label='Max Velocity (60 mph)')  # 60 mph in m/s
    if agg_tt is not None and agg_v_ms is not None and len(agg_tt) and len(agg_v_ms):
        ax2.plot(agg_tt, agg_v_ms, '-', lw=1.4, color='darkorange', alpha=0.9, label='All-trips best estimate')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.set_title('Velocity vs Time (from smoothed distance)')
    ax2.legend(loc='upper right')

    # 3) Velocity vs Distance
    ax3.scatter(trip_df['dist_from_start'] * 0.3048, trip_df['speed'], s=6, alpha=0.22, color='tab:gray', label='GPS', rasterized=True, zorder=1)
    # Sort by distance for a clean curve
    idx = np.argsort(x_m)
    line3, = ax3.plot(x_m[idx], v_ms[idx], '-', lw=2.6, color='black', alpha=0.95, label='From smoothed distance', zorder=5)
    line3.set_path_effects([pe.Stroke(linewidth=3.6, foreground='white', alpha=0.9), pe.Normal()])
    if xd_smooth is not None and v_of_d_smooth is not None and len(xd_smooth) and len(v_of_d_smooth):
        order = np.argsort(xd_smooth)
        line3b, = ax3.plot(np.asarray(xd_smooth)[order], np.asarray(v_of_d_smooth)[order], '-', lw=2.0, color='purple', alpha=0.95, label='Smoothed speed(distance)', zorder=6)
        line3b.set_path_effects([pe.Stroke(linewidth=2.8, foreground='white', alpha=0.9), pe.Normal()])
    if agg_x_m is not None and agg_v_ms is not None and len(agg_x_m) and len(agg_v_ms):
        idx2 = np.argsort(agg_x_m)
        line3c, = ax3.plot(np.asarray(agg_x_m)[idx2], np.asarray(agg_v_ms)[idx2], '-', lw=2.3, color='darkorange', alpha=0.95, label='All-trips best estimate', zorder=7)
        line3c.set_path_effects([pe.Stroke(linewidth=3.2, foreground='white', alpha=0.9), pe.Normal()])
    ax3.set_xlabel('Distance (m)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.set_title('Velocity vs Distance (from smoothed distance)')
    ax3.legend(loc='upper right')

    # Optional station markers: single red dot at nearest smoothed sample
    try:
        if stations_ft:
            x_ft = x_m / 0.3048
            first1 = first2 = first3 = True
            for dft in stations_ft:
                try:
                    dft = float(dft)
                except Exception:
                    continue
                j = int(np.argmin(np.abs(x_ft - dft)))
                t_j = float(tt[j])
                xj_m = float(x_m[j])
                vj = float(v_ms[j])
                ax1.scatter([t_j], [xj_m], s=32, color='crimson', edgecolors='white', linewidths=0.6,
                            zorder=6, label=('Station' if first1 else None))
                first1 = False
                ax2.scatter([t_j], [vj], s=28, color='crimson', edgecolors='white', linewidths=0.6,
                            zorder=6, label=('Station' if first2 else None))
                first2 = False
                ax3.scatter([xj_m], [vj], s=28, color='crimson', edgecolors='white', linewidths=0.6,
                            zorder=6, label=('Station' if first3 else None))
                first3 = False
    except Exception:
        pass

    safe_savefig(fig, out_path)
    plt.close(fig)


# ------------------------------ Aggregation utils --------------------------- #
def collect_all_points_by_direction(df: pd.DataFrame, direction_value, tcol_out: str = 't_rel') -> pd.DataFrame:
    """Build a combined dataframe of ALL points for a direction with per-trip relative time.

    Returns a dataframe with columns: t_rel, dist_from_start, speed (original units).
    """
    sub = df[df['direction'] == direction_value].copy()
    if sub.empty:
        return pd.DataFrame(columns=[tcol_out, 'dist_from_start', 'speed'])
    pieces = []
    for tid, g in sub.groupby('trip_id'):
        gg = g.sort_values('timestamp').copy()
        if gg.empty:
            continue
        t0 = gg['time_seconds'].min()
        gg[tcol_out] = gg['time_seconds'] - t0
        pieces.append(gg[[tcol_out, 'dist_from_start', 'speed']])
    if not pieces:
        return pd.DataFrame(columns=[tcol_out, 'dist_from_start', 'speed'])
    out = pd.concat(pieces, axis=0, ignore_index=True)
    return out


def fit_generic_smoothing_spline(x: np.ndarray, y: np.ndarray, smooth_frac: float = 0.02) -> UnivariateSpline | None:
    """Generic smoothing spline helper that ensures strictly increasing x.

    Returns a fitted UnivariateSpline or None if inputs are insufficient.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    eps = np.finfo(float).eps
    for i in range(1, len(xs)):
        if xs[i] <= xs[i-1]:
            xs[i] = xs[i-1] + eps
    var_y = float(np.var(ys)) if len(ys) > 1 else 1.0
    s = max(0.0, smooth_frac * len(xs) * var_y)
    try:
        return UnivariateSpline(xs, ys, s=s)
    except Exception:
        return None


# ------------------------------------ Main --------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='4_k_line_data_with_trip_id.csv', help='Input CSV with timestamp, dist_from_start (ft), speed (m/s)')
    parser.add_argument('--stations', default='sfmta_k_line_stop_locations.csv', help='Optional station CSV with Direction/Distance/type=station')
    parser.add_argument('--smooth-frac', type=float, default=0.02, help='Smoothing strength ~ fraction of N * var(x). Higher = smoother')
    parser.add_argument('--outdir', default='trajectory_analysis_output/Results', help='Base output directory')
    parser.add_argument('--scope', choices=['best-trip', 'all-trips'], default='all-trips', help='Use only the best single trip, or aggregate all trips per direction')
    args = parser.parse_args()

    set_plot_style()
    plt.ioff()

    df = load_data(args.csv)
    # Create standard Results/{overview,reports} under the provided base outdir
    dirs = ensure_output_dirs(Path(args.outdir))
    overview_dir = dirs['overview']

    stations = load_stations(args.stations)
    in_val, out_val = guess_direction_values(df)

    for dir_key, dir_val in [("Inbound", in_val), ("Outbound", out_val)]:
        if dir_val is None:
            continue
        if args.scope == 'all-trips':
            # Combine ALL points for this direction (per-trip time rebased to 0)
            points = collect_all_points_by_direction(df, dir_val, tcol_out='t_rel')
            if points.empty or len(points) < 2:
                continue
            t = points['t_rel'].to_numpy(dtype=float)
            x_m = (points['dist_from_start'] * 0.3048).to_numpy(dtype=float)
            spline = fit_distance_spline(t, x_m, smooth_frac=float(args.smooth_frac))
            tt, xs_m, vs_ms = evaluate_profile(spline, float(np.min(t)), float(np.max(t)), num=900)
            # Use speed magnitude
            vs_ms = np.abs(vs_ms)
            # Also smooth speed vs time and speed vs distance directly for a visible smoothed line
            sp_t = fit_generic_smoothing_spline(points['t_rel'].to_numpy(dtype=float), points['speed'].to_numpy(dtype=float), smooth_frac=float(args.smooth_frac))
            vt_smooth, v_of_t_smooth = None, None
            if sp_t is not None:
                vt_smooth = np.linspace(float(np.min(t)), float(np.max(t)), 900)
                v_of_t_smooth = np.maximum(sp_t(vt_smooth), 0.0)
            sp_d = fit_generic_smoothing_spline(points['dist_from_start'].to_numpy(dtype=float) * 0.3048, points['speed'].to_numpy(dtype=float), smooth_frac=float(args.smooth_frac))
            xd_smooth, v_of_d_smooth = None, None
            if sp_d is not None:
                xd_smooth = np.linspace(float(np.min(xs_m)), float(np.max(xs_m)), 900)
                v_of_d_smooth = np.maximum(sp_d(xd_smooth), 0.0)
            station_list = []
            try:
                key = 'inbound' if dir_key.lower().startswith('in') else 'outbound'
                station_list = stations.get(key, [])
            except Exception:
                station_list = []
            title = f"{dir_key} Overview — statistical smoothing across ALL trips (distance spline)"
            fname = f"{dir_key.lower()}_overview_statfit_all.png"
            # The all-trips curve is both the base and the orange overlay (self)
            plot_overview_statfit(points.rename(columns={'t_rel':'t_rel'}), tt, xs_m, vs_ms, title, overview_dir / fname, stations_ft=station_list, tcol='t_rel', vt_smooth=vt_smooth, v_of_t_smooth=v_of_t_smooth, xd_smooth=xd_smooth, v_of_d_smooth=v_of_d_smooth, agg_tt=tt, agg_x_m=xs_m, agg_v_ms=vs_ms)
        else:
            # Best single trip (previous behavior)
            trip_id, trip = pick_full_trip(df, dir_val)
            if trip_id is None or trip is None or len(trip) < 2:
                continue
            t = trip['t_rel'].to_numpy(dtype=float)
            x_m = (trip['dist_from_start'] * 0.3048).to_numpy(dtype=float)
            spline = fit_distance_spline(t, x_m, smooth_frac=float(args.smooth_frac))
            tt, xs_m, vs_ms = evaluate_profile(spline, float(np.min(t)), float(np.max(t)), num=900)
            vs_ms = np.abs(vs_ms)
            station_list = []
            try:
                key = 'inbound' if dir_key.lower().startswith('in') else 'outbound'
                station_list = stations.get(key, [])
            except Exception:
                station_list = []
            title = f"{dir_key} Full Trip Overview (Trip {trip_id}) — statistical smoothing (distance spline)"
            fname = f"{dir_key.lower()}_full_trip_overview_statfit.png"
            # Smoothed lines for speed(t) and speed(distance) as well
            sp_t = fit_generic_smoothing_spline(trip['t_rel'].to_numpy(dtype=float), trip['speed'].to_numpy(dtype=float), smooth_frac=float(args.smooth_frac))
            vt_smooth, v_of_t_smooth = None, None
            if sp_t is not None:
                vt_smooth = np.linspace(float(np.min(tt)), float(np.max(tt)), 900)
                v_of_t_smooth = np.maximum(sp_t(vt_smooth), 0.0)
            sp_d = fit_generic_smoothing_spline(trip['dist_from_start'].to_numpy(dtype=float) * 0.3048, trip['speed'].to_numpy(dtype=float), smooth_frac=float(args.smooth_frac))
            xd_smooth, v_of_d_smooth = None, None
            if sp_d is not None:
                xd_smooth = np.linspace(float(np.min(xs_m)), float(np.max(xs_m)), 900)
                v_of_d_smooth = np.maximum(sp_d(xd_smooth), 0.0)
            # For single-trip plots, also overlay the all-trips best-estimate curve in orange
            # Build the aggregated curve once (points from all trips for this direction)
            points_all = collect_all_points_by_direction(df, dir_val, tcol_out='t_rel')
            agg_tt = agg_xm = agg_vm = None
            if not points_all.empty and len(points_all) > 2:
                t_all = points_all['t_rel'].to_numpy(dtype=float)
                x_all_m = (points_all['dist_from_start'] * 0.3048).to_numpy(dtype=float)
                sp_all = fit_distance_spline(t_all, x_all_m, smooth_frac=float(args.smooth_frac))
                agg_tt, agg_xm, agg_vm = evaluate_profile(sp_all, float(np.min(t_all)), float(np.max(t_all)), num=900)
                agg_vm = np.abs(agg_vm)
            plot_overview_statfit(trip, tt, xs_m, vs_ms, title, overview_dir / fname, stations_ft=station_list, tcol='t_rel', vt_smooth=vt_smooth, v_of_t_smooth=v_of_t_smooth, xd_smooth=xd_smooth, v_of_d_smooth=v_of_d_smooth, agg_tt=agg_tt, agg_x_m=agg_xm, agg_v_ms=agg_vm)

    print("Done. Check the 'trajectory_analysis_output/Results/overview' folder for *_statfit.png files.")


if __name__ == '__main__':
    main()


