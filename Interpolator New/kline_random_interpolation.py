import argparse
import os
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def read_kline(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in df.columns if isinstance(c, str) and (c.startswith('Unnamed') or c == '')]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    required = {'timestamp', 'trip_id', 'dist_from_start'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['trip_id'] = df['trip_id'].astype(str)
    df['dist_from_start'] = pd.to_numeric(df['dist_from_start'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'trip_id', 'dist_from_start']).sort_values(['trip_id', 'timestamp'])
    return df


def choose_random_trip(df: pd.DataFrame, min_points: int = 20, seed: Optional[int] = None) -> str:
    counts = df.groupby('trip_id').size()
    eligible = counts[counts >= int(min_points)].index.to_list()
    if not eligible:
        raise ValueError('No trip has enough points to interpolate')
    rng = np.random.default_rng(seed)
    return str(rng.choice(eligible))


def build_ideal_curve(ts: np.ndarray, d_ft: np.ndarray, ema_window_s: float = 30.0, max_speed_ftps: float = 80.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = ts[0]
    t_rel = (ts - t0).astype('timedelta64[s]').astype(float)

    keep_idx: List[int] = [0]
    for i in range(1, t_rel.size):
        if t_rel[i] > t_rel[keep_idx[-1]]:
            keep_idx.append(i)
    t_rel = t_rel[keep_idx]
    d_ft = d_ft[keep_idx]

    dt = np.diff(t_rel)
    dd = np.diff(d_ft)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = dd / dt
    v = np.where(~np.isfinite(v), 0.0, v)
    v = np.clip(v, 0.0, max_speed_ftps)

    v_sm = np.empty_like(v)
    if v.size:
        v_sm[0] = v[0]
        for i in range(1, v.size):
            alpha = 1.0 - np.exp(-dt[i - 1] / max(ema_window_s, 1e-6))
            alpha = np.clip(alpha, 0.0, 1.0)
            v_sm[i] = (1 - alpha) * v_sm[i - 1] + alpha * v[i]
    else:
        v_sm = v

    ideal = np.empty_like(t_rel)
    ideal[0] = float(d_ft[0])
    for i in range(1, t_rel.size):
        ideal[i] = ideal[i - 1] + v_sm[i - 1] * (t_rel[i] - t_rel[i - 1])
    ideal = np.maximum.accumulate(ideal)

    ideal_v = np.zeros_like(ideal)
    if ideal.size > 1:
        ideal_v[1:] = np.diff(ideal) / dt
        ideal_v[0] = ideal_v[1]
    return t_rel, ideal, ideal_v


def resample_uniform(ts: np.ndarray, ideal_dist_ft: np.ndarray, freq_s: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ser = pd.Series(ideal_dist_ft, index=pd.to_datetime(ts))
    full_index = pd.date_range(start=ser.index[0], end=ser.index[-1], freq=f"{int(freq_s)}s")
    ser = ser.reindex(full_index).interpolate(method='time')
    t_rel_dense = (ser.index - ser.index[0]).total_seconds().astype(float)
    d_dense = ser.to_numpy()
    ts_dense = ser.index.to_numpy()
    return t_rel_dense, d_dense, ts_dense


def plot_overlay(raw_ts: np.ndarray, raw_d: np.ndarray, ts_dense: np.ndarray, d_dense: np.ndarray, title: str, output_png: str) -> None:
    plt.figure(figsize=(11, 7))
    ax = plt.gca()
    ax.scatter(raw_ts, raw_d, s=6, color="#c7c7c7", alpha=0.7, edgecolors='none', label='Raw trip points')
    ax.plot(ts_dense, d_dense, color='navy', linewidth=2.2, label='Ideal interpolation')
    ax.set_xlabel('Time')
    ax.set_ylabel('Distance from start (feet)')
    ax.set_title(title)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    ax.legend(loc='best')
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()


def sanitize(name: str) -> str:
    return ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in name)


def main():
    parser = argparse.ArgumentParser(description='Interpolate a random (or specified) K-line trip from 4_k_line data.')
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_in = os.path.join(default_root, '4_k_line_data_with_trip_id_clean.csv')
    default_out = os.path.join(default_root, 'kline_ideal_outputs')
    parser.add_argument('--input', default=default_in)
    parser.add_argument('--trip-id', default=None, help='Optional specific trip_id to interpolate')
    parser.add_argument('--min-points', type=int, default=20)
    parser.add_argument('--freq-s', type=int, default=1)
    parser.add_argument('--ema-window-s', type=float, default=30.0)
    parser.add_argument('--max-speed-ftps', type=float, default=80.0)
    parser.add_argument('--out-dir', default=default_out)
    args = parser.parse_args()

    df = read_kline(args.input)
    trip_id = args.trip_id or choose_random_trip(df, min_points=args.min_points)
    print(f"Chosen trip_id: {trip_id}")

    g = df[df['trip_id'] == trip_id].sort_values('timestamp').copy()
    ts = g['timestamp'].to_numpy()
    d = g['dist_from_start'].to_numpy(dtype=float)

    t_rel, ideal, _ = build_ideal_curve(ts, d, ema_window_s=args.ema_window_s, max_speed_ftps=args.max_speed_ftps)
    t_rel_dense, d_dense, ts_dense = resample_uniform(ts, ideal, freq_s=args.freq_s)

    os.makedirs(args.out_dir, exist_ok=True)
    safe_trip = sanitize(trip_id)
    csv_path = os.path.join(args.out_dir, f'kline_ideal_{safe_trip}.csv')
    out_df = pd.DataFrame({'timestamp': ts_dense, 't_rel_s': t_rel_dense, 'ideal_dist_ft': d_dense})
    out_df.to_csv(csv_path, index=False)

    png_path = os.path.join(args.out_dir, f'kline_ideal_{safe_trip}.png')
    plot_overlay(raw_ts=ts, raw_d=d, ts_dense=ts_dense, d_dense=d_dense, title=f'K-line ideal interpolation – trip {trip_id}', output_png=png_path)

    print(f"Saved: {csv_path}\nSaved: {png_path}")


if __name__ == '__main__':
    main()



