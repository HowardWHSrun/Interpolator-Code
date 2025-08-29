#!/usr/bin/env python3
"""
Illustration_SmoothTrajectory.py

Purpose
-------
Create a perfect illustrative, smooth, and realistic distance–time trajectory
from sparse points. We synthesize a trip using station distances and a
trapezoidal (accelerate–cruise–brake) speed profile between stops, ensuring
zero speed at stations and smooth phases without sharp corners.

What it does
------------
1) Loads station distances (inbound by default)
2) Builds a piecewise trapezoidal speed profile between consecutive stations
3) Integrates to obtain x(t); samples coarse points (every 60 s) as mock GTFS
4) Outputs a 3-row figure (Distance–Time, Velocity–Time, Acceleration–Time)
   showing coarse points and the smooth continuous trajectory

Output
------
trajectory_analysis_output/Illustrations/smooth_illustration.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from Interpolator import set_plot_style


def load_station_distances(station_csv: str, direction_key: str = 'inbound') -> list[float]:
    try:
        df = pd.read_csv(station_csv)
        def _is_station(v):
            try:
                return 'station' in str(v).lower()
            except Exception:
                return False
        rows = df[df['type'].apply(_is_station)]
        out = []
        for _, r in rows.iterrows():
            dir_val = str(r.get('Direction') or r.get('direction') or '').strip().lower()
            if direction_key.startswith('in') and not dir_val.startswith('in'):
                continue
            if direction_key.startswith('out') and not dir_val.startswith('out'):
                continue
            try:
                out.append(float(r['Distance']))
            except Exception:
                pass
        out = sorted(out)
        return out
    except Exception:
        return []


def synthesize_trapezoidal_profile(stations_ft: list[float],
                                   vmax_ms: float = 22.0,  # ~49 mph
                                   a_ms2: float = 1.0,
                                   b_ms2: float = 1.5,
                                   dwell_s: float = 22.0,
                                   dt: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, x_m, v_ms) for a full trip that stops at each station.

    Distance increases along the trip. Each inter-station segment uses a
    physically consistent accelerate–cruise–brake profile reaching at most
    vmax_ms, with exact stop (v=0) at each station and dwell time at stops.
    """
    if len(stations_ft) < 2:
        stations_m = np.linspace(0, 12000, 9)
    else:
        stations_m = np.array(sorted(stations_ft), dtype=float) * 0.3048
        stations_m = stations_m - stations_m.min()

    t_list, x_list, v_list = [], [], []
    t = 0.0
    x = stations_m[0]

    def append_state(tn, xn, vn):
        t_list.append(tn); x_list.append(xn); v_list.append(vn)

    append_state(t, x, 0.0)

    for i in range(len(stations_m) - 1):
        xf = stations_m[i+1]
        L = float(max(0.0, xf - x))
        d_acc = 0.5 * (vmax_ms**2) / a_ms2
        d_dec = 0.5 * (vmax_ms**2) / b_ms2
        if L > (d_acc + d_dec):
            t_acc = vmax_ms / a_ms2
            t_dec = vmax_ms / b_ms2
            d_cruise = L - (d_acc + d_dec)
            t_cruise = d_cruise / vmax_ms
            n1 = int(max(1, round(t_acc / dt)))
            for k in range(1, n1 + 1):
                v = a_ms2 * (k * dt)
                v = min(v, vmax_ms)
                x += v * dt - 0.5 * a_ms2 * (dt**2)
                t += dt
                append_state(t, x, v)
            n2 = int(max(0, round(t_cruise / dt)))
            for _ in range(n2):
                v = vmax_ms
                x += v * dt
                t += dt
                append_state(t, x, v)
            n3 = int(max(1, round(t_dec / dt)))
            for k in range(n3, 0, -1):
                v = b_ms2 * (k * dt)
                v = min(v, vmax_ms)
                x += v * dt - 0.5 * b_ms2 * (dt**2)
                t += dt
                append_state(t, x, v)
        else:
            v_peak = np.sqrt(2.0 * L / (1.0 / a_ms2 + 1.0 / b_ms2))
            t_acc = v_peak / a_ms2
            t_dec = v_peak / b_ms2
            n1 = int(max(1, round(t_acc / dt)))
            for k in range(1, n1 + 1):
                v = a_ms2 * (k * dt)
                v = min(v, v_peak)
                x += v * dt - 0.5 * a_ms2 * (dt**2)
                t += dt
                append_state(t, x, v)
            n3 = int(max(1, round(t_dec / dt)))
            for k in range(n3, 0, -1):
                v = b_ms2 * (k * dt)
                v = min(v, v_peak)
                x += v * dt - 0.5 * b_ms2 * (dt**2)
                t += dt
                append_state(t, x, v)
        x = xf; append_state(t, x, 0.0)
        nd = int(max(0, round(dwell_s / dt)))
        for _ in range(nd):
            t += dt
            append_state(t, x, 0.0)

    t_arr = np.asarray(t_list, dtype=float)
    x_m = np.asarray(x_list, dtype=float)
    v_ms = np.asarray(v_list, dtype=float)
    return t_arr, x_m, v_ms


def main():
    set_plot_style(); plt.ioff()
    base = Path('trajectory_analysis_output/Illustrations')
    base.mkdir(parents=True, exist_ok=True)

    stations_ft = load_station_distances('sfmta_k_line_stop_locations.csv', direction_key='inbound')
    tg, x_m, v_ms = synthesize_trapezoidal_profile(stations_ft, vmax_ms=22.0, a_ms2=1.0, b_ms2=1.5, dwell_s=22.0, dt=0.5)

    dt = np.gradient(tg)
    dt[dt == 0] = np.finfo(float).eps
    a_ms2 = np.gradient(v_ms) / dt

    # Additional smoothing on velocity for an even softer curve + per-segment distance preservation
    try:
        from scipy.signal import savgol_filter as _savgol
        win = int(max(11, ((len(tg)//80)*2 + 1)))
        if win >= len(tg):
            win = max(11, (len(tg)//3)|1)
        v_soft = _savgol(v_ms, window_length=win, polyorder=3, mode='interp')
        v_soft = np.maximum(v_soft, 0.0)
        # Lock exact zeros at dwell indices
        zero_idx = v_ms < 1e-8
        v_soft[zero_idx] = 0.0
        # Preserve per-interval distance (between consecutive zeros)
        dt0 = float(np.median(np.diff(tg))) if len(tg) > 1 else 0.5
        nz = np.where(zero_idx)[0]
        if len(nz) >= 2:
            start = nz[0]
            for k in range(len(nz)-1):
                i0, i1 = nz[k], nz[k+1]
                if i1 <= i0+1: continue
                area_target = np.trapz(v_ms[i0:i1+1], tg[i0:i1+1])
                area_soft   = np.trapz(v_soft[i0:i1+1], tg[i0:i1+1])
                if area_soft > 0:
                    scale = area_target / area_soft
                    v_soft[i0:i1+1] = np.clip(v_soft[i0:i1+1]*scale, 0.0, None)
        v_plot = v_soft
        # Recompute x and a from the softened velocity
        x_m = np.empty_like(tg)
        x_m[0] = x_m.min() if np.isfinite(x_m.min()) else 0.0
        for i in range(1, len(tg)):
            x_m[i] = x_m[i-1] + 0.5*(v_plot[i-1] + v_plot[i])*(tg[i]-tg[i-1])
        a_ms2 = np.gradient(v_plot) / np.maximum(np.gradient(tg), np.finfo(float).eps)
    except Exception:
        v_plot = v_ms

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), constrained_layout=True)
    fig.suptitle('Illustration — smooth trajectory from sparse points (synthetic)', fontweight='bold')

    coarse_mask = (np.arange(len(tg)) % int(max(1, round(60.0/0.5)))) == 0
    ax1.scatter(tg[coarse_mask], x_m[coarse_mask], s=24, color='tab:gray', alpha=0.7, label='Coarse (mock)')
    ax1.plot(tg, x_m, '-', color='black', lw=2.0, label='Smooth x(t)')
    ax1.set_xlabel('Time (s)'); ax1.set_ylabel('Distance (m)')
    ax1.set_title('Distance vs Time')
    ax1.legend(loc='upper left')

    ax2.scatter(tg[coarse_mask], v_plot[coarse_mask], s=18, color='tab:gray', alpha=0.6, label='Coarse (mock)')
    ax2.plot(tg, v_plot, '-', color='black', lw=2.0, label='Smooth v(t)')
    ax2.axhline(26.8224, ls=':', lw=1.2, alpha=0.7, label='Max speed (60 mph)')
    ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Velocity (m/s)')
    ax2.set_title('Velocity vs Time')
    ax2.legend(loc='upper right')

    # Velocity vs Distance (smooth)
    order = np.argsort(x_m)
    ax3.scatter(x_m[coarse_mask], v_plot[coarse_mask], s=18, color='tab:gray', alpha=0.5, label='Coarse (mock)')
    ax3.plot(x_m[order], v_plot[order], '-', color='black', lw=2.0, label='Smooth v(x)')
    ax3.set_xlabel('Distance (m)'); ax3.set_ylabel('Velocity (m/s)')
    ax3.set_title('Velocity vs Distance')
    ax3.legend(loc='upper right')

    out = base / 'smooth_illustration.png'
    fig.savefig(out, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved illustration to:', str(out))


if __name__ == '__main__':
    main()


