# Interpolator.py
# Full base script: lens-shaped envelopes, reverse allowed, t=0 per trip,
# inbound/outbound detection, safe plotting (no clipping).

import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')
import argparse

# -------------------------- Styling / speed tweaks -------------------------- #
def set_plot_style():
    """Matplotlib defaults tuned for sharp, lightweight figures.
    - Increases DPI for crisp exports
    - Enables path simplification and chunking to speed up rendering
    - Uses tight bbox and padding to avoid clipping labels
    """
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

def safe_savefig(fig, path, dpi=220, pad=0.34):
    """Save a figure without cutting off labels or titles.
    Draws once to finalize layout, then saves with a tight bounding box and
    a white background so figures look clean on all viewers.
    """
    fig.canvas.draw()
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=pad, facecolor='white')

# =============================== MAIN CLASS ================================= #
class TrainTrajectoryInterpolator:
    """Build smooth velocity/distance profiles between GPS points.

    Key ideas used:
    - Per-segment nonlinear model (minimum jerk, exact distance):
      Locally connects two GPS points and guarantees the integrated distance
      matches the next point exactly.
    - Trip-wide local minimum-jerk: One smooth profile over the whole trip
      that balances jerk-minimization with tight distance/speed agreement.

    Behavior:
    - Initializes output folders
    - Loads CSV data and converts speeds (m/s → ft/s for integration)
    - Generates per-segment and trip-wide plots and CSV exports
    """

    def __init__(self, csv_file='4_k_line_data_with_trip_id.csv', output_dir='trajectory_analysis_output', station_csv='sfmta_k_line_stop_locations.csv', enable_global_minjerk: bool = False):
        # Vehicle constraints (Siemens S200). Input speeds in m/s.
        self.MAX_ACCEL_MS2 = 1.3   # m/s^2 (accelerating)
        self.MAX_DECEL_MS2 = 2.2   # m/s^2 (braking)
        self.MAX_SPEED_MPH = 60.0  # for reporting/limits (≈ 26.8224 m/s)

        # Conversions
        self.MPH_TO_FPS = 1.46667      # mph → ft/s
        self.MPH_TO_MPS = 0.44704      # mph → m/s
        self.MPS_TO_MPH = 2.2369362921 # m/s → mph
        self.MPS_TO_FPS = 3.28084      # m/s → ft/s

        # Dynamics in feet-based frame
        self.a  = self.MAX_ACCEL_MS2 * self.MPS_TO_FPS   # ft/s^2 (accelerating)
        self.b  = self.MAX_DECEL_MS2 * self.MPS_TO_FPS   # ft/s^2 (braking)
        self.V  = (self.MAX_SPEED_MPH * self.MPH_TO_FPS) # ft/s (|v| <= V)

        # Endpoint speed tolerance (m/s) for feasible envelopes and likely path
        self.endpoint_speed_tolerance_ms = 0.5
        self.endpoint_speed_tolerance_fps = self.endpoint_speed_tolerance_ms * self.MPS_TO_FPS

        # Dirs + data
        self.output_dir = Path(output_dir)
        # Clean and recreate outputs to avoid stale clutter (safe try/except)
        try:
            if self.output_dir.exists():
                import shutil
                shutil.rmtree(self.output_dir)
        except Exception:
            pass
        self._setup_dirs()
        self.stations = self._load_stations(station_csv)
        self.enable_global_minjerk = bool(enable_global_minjerk)
        self._load(csv_file)

    # ------------------------------ Setup / Load ----------------------------- #
    def _setup_dirs(self):
        """Create output subfolders (overview, segments, data, reports)."""
        self.output_dir.mkdir(exist_ok=True)
        self.dirs = {
            'overview': self.output_dir / 'overview',
            'segments': self.output_dir / 'individual_segments',
            'data':     self.output_dir / 'exported_data',
            'reports':  self.output_dir / 'reports'
        }
        for d in self.dirs.values():
            d.mkdir(exist_ok=True)

    def _load(self, csv_file):
        """Load CSV, sort by time, compute relative time and convert speed.

        Required columns: timestamp, dist_from_start, speed (m/s)
        - timestamp → pandas datetime
        - time_seconds → seconds since start of dataset
        - speed_fps → feet per second (used for integration)
        """
        df = pd.read_csv(csv_file)
        need = {'timestamp','dist_from_start','speed'}
        miss = need - set(df.columns)
        if miss: raise ValueError(f"CSV missing columns: {miss}")

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        t0 = df['timestamp'].min()
        df['time_seconds'] = (df['timestamp'] - t0).dt.total_seconds()
        # Input speed is in m/s; convert to ft/s for interpolation
        df['speed_fps']    = df['speed'] * self.MPS_TO_FPS
        self.df = df
        print(f"Loaded {len(df)} rows; {df['timestamp'].min()} → {df['timestamp'].max()}")

    # ---------------------------- Stations (static) ---------------------------- #
    def _load_stations(self, station_csv):
        """Load station distances (ft) by direction from CSV if available.
        Expected columns include at least: name, Distance, Direction, type.
        Only rows where type contains 'station' are used.
        Returns dict like {'inbound': [...], 'outbound': [...]}.
        """
        inbound, outbound = [], []
        try:
            from pathlib import Path as _Path
            import pandas as _pd
            # try given path; fallback to docs/data path
            candidates = [station_csv,
                          _Path('data') / station_csv,
                          _Path('docs/data') / station_csv]
            path = None
            for c in candidates:
                cp = _Path(c)
                if cp.exists():
                    path = cp
                    break
            if path is None:
                return {'inbound': inbound, 'outbound': outbound}
            df = _pd.read_csv(path)
            # normalize
            def _is_station(v):
                try:
                    return 'station' in str(v).lower()
                except Exception:
                    return False
            for _, r in df.iterrows():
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

    # ------------------------- Forward distances (allow v<0) ----------------- #
    def _fwd_min_dist(self, v1, t):
        """
        Minimal displacement in time t from start, NO REVERSE:
        - Brake at b to 0 as quickly as possible, then wait.
        """
        if t <= 0: return 0.0
        if v1 <= 0: return 0.0
        t_stop = v1 / self.b
        if t <= t_stop:
            return v1*t - 0.5*self.b*t*t
        # stopped, then wait at zero speed
        return 0.5 * v1*v1 / self.b

    def _fwd_max_dist(self, v1, t):
        """Max displacement in time t from start: accelerate at a to +V then cruise."""
        if t <= 0: return 0.0
        t_acc = max(0.0, (self.V - v1) / self.a)
        if t <= t_acc:
            return v1*t + 0.5*self.a*t*t
        s_acc = v1*t_acc + 0.5*self.a*t_acc*t_acc
        return s_acc + self.V*(t - t_acc)

    # ------------------------ Remaining distances (to end) ------------------- #
    def _remain_min_dist(self, v2, dt):
        """
        Minimal distance you must still cover in dt to end at speed v2:
        wait as much as possible, then accelerate at a to v2.
        """
        if dt <= 0: return 0.0
        t_need = abs(v2) / self.a
        if dt >= t_need:
            return 0.5*v2*v2 / self.a
        else:
            u = max(-self.V, v2 - self.a*dt)  # initial speed needed
            return 0.5*(u + v2) * dt

    def _remain_max_dist(self, v2, dt):
        """
        Maximum distance you can still travel in dt and finish at v2:
        run at +V as long as possible, then brake at b to v2.
        """
        if dt <= 0: return 0.0
        t_dec_from_V = max(0.0, (self.V - v2) / self.b)
        if dt >= t_dec_from_V:
            s_cruise = self.V * (dt - t_dec_from_V)
            s_decel  = 0.5*(self.V + v2) * t_dec_from_V
            return s_cruise + s_decel
        else:
            v_peak = min(self.V, v2 + self.b*dt)
            return 0.5*(v_peak + v2) * dt

    # ----------------------- From-start / to-end speed bounds ---------------- #
    def _from_start_speed_bounds(self, v1, t):
        """Reachable speed interval at time t from v1 with |v|<=V and rates (a,b)."""
        # lower bound (allow negative)
        if v1 >= 0:
            t_stop = v1 / self.b
            if t <= t_stop:
                v_min = v1 - self.b*t
            else:
                v_min = max(-self.V, -self.a*(t - t_stop))
        else:
            v_min = max(-self.V, v1 - self.a*t)
        # upper bound
        v_max = min(self.V, v1 + self.a*t)
        return v_min, v_max

    def _to_end_speed_bounds_simple(self, v2, t_to_end):
        """Conservative current-speed interval that can still hit v2 in t_to_end."""
        lo = max(-self.V, v2 - self.a*t_to_end)
        hi = min( self.V, v2 + self.b*t_to_end)
        return lo, hi

    # --------------------------- Core (lens, robust) ------------------------- #
    def calculate_feasible_bounds(self, t1, t2, d1, d2, v1_fps, v2_fps, num_points=120):
        """
        Build a lens by intersecting forward/backward *position* intervals.
        Works for outbound (d2>=d1) and inbound (d2<d1) by normalizing segment
        to increasing-distance frame and transforming back. Reverse allowed.
        """
        T = t2 - t1
        if T <= 0: return None

        # 1) Normalize so distance increases
        sgn = 1.0 if d2 >= d1 else -1.0
        d1n, d2n = sgn * d1, sgn * d2
        v1n, v2n = abs(v1_fps), abs(v2_fps)

        # time grid
        t = np.linspace(t1, t2, num_points)
        tau = t - t1

        # 2) Forward distance bounds
        s_fwd_min = np.array([self._fwd_min_dist(v1n, tt) for tt in tau])
        s_fwd_max = np.array([self._fwd_max_dist(v1n, tt) for tt in tau])
        x_fwd_min = d1n + s_fwd_min
        x_fwd_max = d1n + s_fwd_max

        # 3) Backward remaining distance bounds
        rem = T - tau
        s_rem_min = np.array([self._remain_min_dist(v2n, rr) for rr in rem])
        s_rem_max = np.array([self._remain_max_dist(v2n, rr) for rr in rem])
        x_bwd_min = d2n - s_rem_max
        x_bwd_max = d2n - s_rem_min

        # 4) Lens via intersection in normalized frame
        x_lo_n = np.maximum(x_fwd_min, x_bwd_min)
        x_hi_n = np.minimum(x_fwd_max, x_bwd_max)
        bad = x_lo_n > x_hi_n
        if np.any(bad):
            mid = 0.5 * (x_lo_n + x_hi_n)
            x_lo_n[bad] = mid[bad]
            x_hi_n[bad] = mid[bad]

        # 5) Instantaneous speed bounds (with endpoint tolerance)
        tol = self.endpoint_speed_tolerance_fps
        v_from_start_min = np.maximum(0.0, (v1n - tol) - self.b * tau)
        v_from_start_max = np.minimum( self.V, (v1n + tol) + self.a * tau)
        v_to_end_min     = np.maximum(0.0, (v2n - tol) - self.a * (T - tau))
        v_to_end_max     = np.minimum( self.V, (v2n + tol) + self.b * (T - tau))
        v_lo_n = np.maximum(v_from_start_min, v_to_end_min)
        v_hi_n = np.minimum(v_from_start_max, v_to_end_max)

        # likely speed: minimal-jerk profile within [v_lo_n, v_hi_n]
        v_like_n = (1 - tau/T) * v1n + (tau/T) * v2n
        v_like_n = np.clip(v_like_n, v_lo_n, v_hi_n)
        try:
            import numpy as _np
            from scipy.optimize import minimize as _minimize
            v0 = v_like_n.copy()
            dt = float(T) / max(1, len(tau)-1)
            dt3 = (dt if dt > 0 else 1.0) ** 3

            def obj(v):
                v = _np.asarray(v)
                # jerk approx via third-order finite diff
                if len(v) < 4:
                    jcost = 0.0
                else:
                    j = (v[3:] - 3*v[2:-1] + 3*v[1:-2] - v[:-3]) / dt3
                    jcost = _np.sum(j*j)
                # endpoint soft penalties if beyond tolerance
                e0 = max(0.0, abs(v[0] - v1n) - tol)
                e1 = max(0.0, abs(v[-1] - v2n) - tol)
                pcost = 1e4*(e0*e0 + e1*e1)
                return jcost + pcost

            bounds = list(zip(v_lo_n.tolist(), v_hi_n.tolist()))
            res = _minimize(obj, v0, method='L-BFGS-B', bounds=bounds, options={'maxiter': 200})
            if res.success and _np.all(_np.isfinite(res.x)):
                v_like_n = res.x.astype(float)
            else:
                v_like_n = _np.clip(v0, v_lo_n, v_hi_n)

            # Also compute smooth lower/upper envelopes by preferring bounds but minimizing jerk
            def obj_pref(v, pref):
                v = _np.asarray(v)
                if len(v) < 4:
                    jcost = 0.0
                else:
                    j = (v[3:] - 3*v[2:-1] + 3*v[1:-2] - v[:-3]) / dt3
                    jcost = _np.sum(j*j)
                pcost = 1e-3 * _np.sum((v - pref)**2)
                return jcost + pcost

            # Lower preference towards v_lo_n
            res_lo = _minimize(lambda vv: obj_pref(vv, v_lo_n), v_lo_n, method='L-BFGS-B', bounds=bounds, options={'maxiter': 120})
            v_min_smooth_n = _np.clip(res_lo.x if res_lo.success else v_lo_n, v_lo_n, v_hi_n)
            # Upper preference towards v_hi_n
            res_hi = _minimize(lambda vv: obj_pref(vv, v_hi_n), v_hi_n, method='L-BFGS-B', bounds=bounds, options={'maxiter': 120})
            v_max_smooth_n = _np.clip(res_hi.x if res_hi.success else v_hi_n, v_lo_n, v_hi_n)
        except Exception:
            # Fallback to clipped linear if SciPy unavailable
            v_like_n = np.clip(v_like_n, v_lo_n, v_hi_n)
            v_min_smooth_n = v_lo_n.copy()
            v_max_smooth_n = v_hi_n.copy()
        # Primary: keep velocity profile (minimal jerk) and integrate to position.
        # Adjust only with a global scale k to exactly match required distance, with clipping to [v_lo_n, v_hi_n].
        v_base_n = v_like_n.copy()

        def integrate_velocity(vn: np.ndarray) -> np.ndarray:
            s = np.empty_like(tau)
            s[0] = d1n
            for j in range(1, len(tau)):
                dtj = tau[j] - tau[j-1]
                s[j] = s[j-1] + 0.5 * (vn[j-1] + vn[j]) * dtj
            return s

        def area_for_k(k: float) -> float:
            v_scaled = np.clip(k * v_base_n, v_lo_n, v_hi_n)
            s = integrate_velocity(v_scaled)
            return float(s[-1] - d1n)

        required_area = float(d2n - d1n)
        # If needed, find k via bisection so that the integrated area matches required distance
        k_lo, k_hi = 0.0, 1.0
        # Expand upper bound until area >= required or we hit a practical cap
        while area_for_k(k_hi) < required_area and k_hi < 64.0:
            k_hi *= 1.6
        # If even at large k we cannot reach the area (due to clipping), fall back to v_hi_n
        if area_for_k(k_hi) < required_area - 1e-6:
            v_like_n = v_hi_n.copy()
        else:
            for _ in range(40):
                k_mid = 0.5 * (k_lo + k_hi)
                a_mid = area_for_k(k_mid)
                if abs(a_mid - required_area) < 1e-3:
                    k_lo = k_hi = k_mid
                    break
                if a_mid < required_area:
                    k_lo = k_mid
                else:
                    k_hi = k_mid
            k_star = 0.5 * (k_lo + k_hi)
            v_like_n = np.clip(k_star * v_base_n, v_lo_n, v_hi_n)

        # Integrate final velocity to get likely position; do not clamp x_like inside lens to preserve consistency
        x_like_n = integrate_velocity(v_like_n)

        # 6) Transform back to original frame
        x_min = sgn * x_lo_n
        x_max = sgn * x_hi_n
        x_like = sgn * x_like_n
        x_min, x_max = np.minimum(x_min, x_max), np.maximum(x_min, x_max)
        
        # Enforce exact endpoint constraints
        x_min[0] = x_max[0] = x_like[0] = d1
        x_min[-1] = x_max[-1] = x_like[-1] = d2

        # Report velocity magnitude (no reverse) in mph-equivalent arrays for schema
        v_lo = np.maximum(v_lo_n, 0.0) / self.MPH_TO_FPS
        v_hi = np.maximum(v_hi_n, 0.0) / self.MPH_TO_FPS
        v_like = np.maximum(v_like_n, 0.0) / self.MPH_TO_FPS
        v_lo_smooth = np.maximum(v_min_smooth_n, 0.0) / self.MPH_TO_FPS
        v_hi_smooth = np.maximum(v_max_smooth_n, 0.0) / self.MPH_TO_FPS
        v_min = np.minimum(v_lo, v_hi)
        v_max = np.maximum(v_lo, v_hi)

        return {
            'time': t1 + tau,
            'min_speed': v_min,
            'max_speed': v_max,
            'likely_speed': v_like,
            'min_speed_smooth': v_lo_smooth,
            'max_speed_smooth': v_hi_smooth,
            'min_position': x_min,
            'max_position': x_max,
            'likely_position': x_like
        }

    def calculate_nonlinear_lens_segment(self, t1, t2, d1, d2, v1_fps, v2_fps, num_points=120):
        """Compatibility wrapper for the lens-shaped nonlinear method found in Interpolator1.
        Delegates to calculate_feasible_bounds and returns the same dict schema.
        """
        return self.calculate_feasible_bounds(t1, t2, d1, d2, v1_fps, v2_fps, num_points=num_points)

    def calculate_linear_velocity_segment(self, t1, t2, d1, d2, v1_fps, v2_fps, num_points=120):
        """Per-segment nonlinear min-jerk profile that hits the endpoint distance exactly.

        Intuition:
        - Start with a straight-line speed between endpoint magnitudes.
        - Add a smooth "bump" shaped like 6u(1-u) and solve for its height so the
          signed integral (distance) lands exactly at the next GPS distance.
        - Keep the sign from (d2-d1) so inbound segments integrate correctly.

        Returns a single-band profile (min=max=likely) for simple plotting.
        """
        T = t2 - t1
        if T <= 0:
            return None
        # Preserve travel direction: sign by distance delta
        sgn = 1.0 if d2 >= d1 else -1.0
        t = np.linspace(t1, t2, num_points)
        tau = t - t1
        v1_mag = max(v1_fps, 0.0)
        v2_mag = max(v2_fps, 0.0)
        u = tau / T
        # Base: straight line between endpoints (magnitude)
        v_base_mag = v1_mag + (v2_mag - v1_mag) * u
        # Bump shape integrates to 1 over [0,1]
        g = 6.0 * u * (1.0 - u)

        def integrate_with_a(a_val: float):
            v_mag = v_base_mag + a_val * g
            v_mag = np.clip(v_mag, 0.0, self.V)  # enforce 0 <= v <= Vmax (ft/s)
            v_signed = sgn * v_mag               # **critical for inbound**
            # integrate numerically
            x = np.empty_like(tau)
            x[0] = d1
            for i in range(1, len(tau)):
                dt = tau[i] - tau[i-1]
                x[i] = x[i-1] + 0.5 * (v_signed[i-1] + v_signed[i]) * dt
            return v_mag, v_signed, x

        # Root-find a so that x_end == d2 (sign-aware & robust)
        def f(a: float) -> float:
            _, _, x = integrate_with_a(a)
            return float(x[-1] - d2)

        a_lo, a_hi = -self.V, self.V
        f_lo, f_hi = f(a_lo), f(a_hi)
        tries = 0
        # Expand bounds until we bracket a root or hit limits
        while f_lo * f_hi > 0 and tries < 40:
            # expand towards the side with larger error magnitude
            if abs(f_lo) < abs(f_hi):
                a_hi *= 1.7
                f_hi = f(a_hi)
            else:
                a_lo *= 1.7
                f_lo = f(a_lo)
            tries += 1

        # If still not bracketed, pick the best a on a coarse grid
        if f_lo * f_hi > 0:
            grid = np.linspace(min(a_lo, a_hi), max(a_lo, a_hi), 41)
            vals = [abs(f(a)) for a in grid]
            a_star = float(grid[int(np.argmin(vals))])
            v_mag, v_signed, x_like = integrate_with_a(a_star)
        else:
            # Bisection
            for _ in range(60):
                a_mid = 0.5 * (a_lo + a_hi)
                f_mid = f(a_mid)
                if abs(f_mid) <= 1e-4:
                    a_lo = a_hi = a_mid
                    break
                if f_lo * f_mid <= 0:
                    a_hi, f_hi = a_mid, f_mid
                else:
                    a_lo, f_lo = a_mid, f_mid
            a_star = 0.5 * (a_lo + a_hi)
            v_mag, v_signed, x_like = integrate_with_a(a_star)

        v_mph = np.abs(v_signed) / self.MPH_TO_FPS
        v_ms_signed = v_signed / self.MPS_TO_FPS
        return {
            'time': t1 + tau,
            'min_speed': v_mph,
            'max_speed': v_mph,
            'likely_speed': v_mph,
            'signed_velocity_ms': v_ms_signed,
            'min_position': x_like,
            'max_position': x_like,
            'likely_position': x_like
        }

    def calculate_pure_linear_segment(self, t1, t2, d1, d2, v1_fps, v2_fps, num_points=120):
        """Alternative model for side-by-side visualization:
        - Velocity connects the two endpoint speeds linearly (no bump, no cap)
        - **Signed** by travel direction (increasing distance → +, decreasing → -)
        - Distance is the plain integral of that velocity; may not hit the end dot
        """
        T = t2 - t1
        if T <= 0:
            return None
        sgn = 1.0 if d2 >= d1 else -1.0
        t = np.linspace(t1, t2, num_points)
        tau = t - t1
        v1_mag = max(v1_fps, 0.0)
        v2_mag = max(v2_fps, 0.0)
        u = tau / T
        v_like_mag = v1_mag + (v2_mag - v1_mag) * u
        v_signed = sgn * v_like_mag  # <-- sign by direction
        # integrate numerically to distance
        x_like = np.empty_like(tau)
        x_like[0] = d1
        for i in range(1, len(tau)):
            dt = tau[i] - tau[i-1]
            x_like[i] = x_like[i-1] + 0.5 * (v_signed[i-1] + v_signed[i]) * dt
        v_mph = np.abs(v_signed) / self.MPH_TO_FPS
        v_ms_signed = v_signed / self.MPS_TO_FPS
        return {
            'time': t1 + tau,
            'min_speed': v_mph,
            'max_speed': v_mph,
            'likely_speed': v_mph,
            'signed_velocity_ms': v_ms_signed,
            'min_position': x_like,
            'max_position': x_like,
            'likely_position': x_like
        }

    def calculate_local_minjerk_segment(self, t1: float, t2: float, d1_ft: float, d2_ft: float,
                                        v1_fps: float, v2_fps: float,
                                        data: pd.DataFrame, tcol: str = 't_rel',
                                        distance_tol_frac: float = 0.05, num_points: int = 120):
        """Per-segment local minimum-jerk (5% distance tolerance) using measurement points inside [t1,t2].
        Returns segment dict consistent with other segment calculators.
        """
        try:
            from scipy.optimize import minimize as _minimize
        except Exception:
            return None
        T = t2 - t1
        if not (np.isfinite(T) and T > 0):
            return None
        # Select in-segment measurements; fallback to endpoints only
        seg = data[(data[tcol] >= t1) & (data[tcol] <= t2)].copy()
        if seg.empty or len(seg) < 2:
            mt = np.array([t1, t2], dtype=float)
            mx_m = np.array([d1_ft, d2_ft], dtype=float) * 0.3048
            mv_ms = np.array([v1_fps, v2_fps], dtype=float) / self.MPS_TO_FPS
        else:
            mt = seg[tcol].to_numpy(dtype=float)
            mx_m = (seg['dist_from_start'] * 0.3048).to_numpy(dtype=float)
            mv_ms = seg['speed'].to_numpy(dtype=float)
        # Grid
        t = np.linspace(t1, t2, int(max(10, num_points))).astype(float)
        dt = float(T) / max(1, len(t) - 1)
        # Direction
        sgn = 1.0 if d2_ft >= d1_ft else -1.0
        # Initial guess from measured speeds
        vmax_ms = self.MAX_SPEED_MPH * self.MPH_TO_MPS
        v0 = np.interp(t, mt, mv_ms, left=mv_ms[0], right=mv_ms[-1])
        v0 = np.clip(v0, 0.0, vmax_ms)
        # Tolerances
        speed_tol = 0.5
        # Integrator
        x0_m = float(d1_ft) * 0.3048
        def integrate(v):
            v = np.asarray(v)
            x = np.empty_like(v)
            x[0] = x0_m
            for i in range(1, len(v)):
                x[i] = x[i-1] + sgn * 0.5 * (v[i-1] + v[i]) * dt
            return x
        # Objective: jerk + per-interval distance penalties + speed soft fit + accel caps
        def obj(v):
            v = np.clip(v, 0.0, vmax_ms)
            if len(v) < 4:
                jcost = 0.0
            else:
                j = (v[3:] - 3*v[2:-1] + 3*v[1:-2] - v[:-3])
                jcost = float(np.sum(j*j))
            v_at = np.interp(mt, t, v)
            verr = np.maximum(0.0, np.abs(v_at - mv_ms) - speed_tol)
            vcost = float(np.sum(verr*verr) * 6.0)
            x = integrate(v)
            x_at = np.interp(mt, t, x)
            pcost = 0.0
            for k in range(len(mt)-1):
                dx_pred = x_at[k+1] - x_at[k]
                dx_meas = mx_m[k+1] - mx_m[k]
                tol_k = float(distance_tol_frac) * abs(dx_meas)
                e = max(0.0, abs(dx_pred - dx_meas) - tol_k)
                pcost += e * e
            dvdt = np.gradient(v) / dt
            ap = np.maximum(0.0, dvdt - self.MAX_ACCEL_MS2)
            an = np.maximum(0.0, -dvdt - self.MAX_DECEL_MS2)
            acost = float(np.sum(ap*ap + an*an) * 1.8)
            # Mild endpoint speed soft match
            try:
                ep = 1.0*((max(0.0, abs(v[0]-mv_ms[0]) - speed_tol))**2 + (max(0.0, abs(v[-1]-mv_ms[-1]) - speed_tol))**2)
            except Exception:
                ep = 0.0
            return jcost + vcost + pcost + acost + ep
        res = _minimize(obj, v0, method='L-BFGS-B', bounds=[(0.0, vmax_ms)]*len(v0), options={'maxiter': 60, 'ftol': 1e-6})
        v_opt = v0 if not (res and res.success and np.all(np.isfinite(res.x))) else np.clip(res.x, 0.0, vmax_ms)
        # Nudge to exact endpoint distance
        x_opt = integrate(v_opt)
        err_m = float(d2_ft - d1_ft) * 0.3048 - (x_opt[-1] - x_opt[0])
        v_opt = v_opt + sgn * (err_m / max(1e-6, T))
        x_opt = integrate(v_opt)
        # Build segment dict
        v_ms_signed = v_opt.copy()  # already magnitude; signed needed for mph magnitude
        v_mph_mag = np.abs(v_ms_signed) * self.MPS_TO_MPH
        x_ft = x_opt / 0.3048
        return {
            'time': t,
            'min_speed': v_mph_mag,
            'max_speed': v_mph_mag,
            'likely_speed': v_mph_mag,
            'signed_velocity_ms': v_ms_signed,
            'min_position': x_ft,
            'max_position': x_ft,
            'likely_position': x_ft,
        }

    def calculate_local_minjerk_trip(self, trip_df: pd.DataFrame, tcol: str = 't_rel', station_distances_ft=None, distance_tol_frac: float = 0.05):
        """Trip-wide minimum-jerk velocity with soft agreement to data and accel caps.

        What it optimizes:
        - Jerk (smoothness) via a simple third-difference penalty
        - Speed agreement to measured values within a small tolerance (~0.5 m/s)
        - Distance agreement within ±(distance_tol_frac) of trip span (we use 2%)
        - Acceleration/deceleration caps
        - Mild station dwell preference (slower near station distances)

        Returns a uniform time grid (tg), position in meters (x_m), and velocity in m/s (v_ms).
        """
        try:
            from scipy.optimize import minimize as _minimize
        except Exception:
            return None
        if trip_df.empty:
            return None
        # Measurement arrays
        mt = trip_df[tcol].to_numpy(dtype=float)
        mx_m = (trip_df['dist_from_start'] * 0.3048).to_numpy(dtype=float)
        mv_ms = trip_df['speed'].to_numpy(dtype=float)
        ok = np.isfinite(mt) & np.isfinite(mx_m) & np.isfinite(mv_ms)
        mt, mx_m, mv_ms = mt[ok], mx_m[ok], mv_ms[ok]
        if len(mt) < 2:
            return None
        t0, t1 = float(mt.min()), float(mt.max())
        if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
            return None
        duration = t1 - t0
        # Finer uniform grid for smoother derivatives (~1s step, up to 1600 pts)
        step = max(1.0, duration/800.0)
        N = int(min(1600, max(300, round(duration/step))))
        tg = np.linspace(t0, t1, N).astype(float)
        dt = float(duration) / max(1, N - 1)
        # Direction sign from distances
        sgn = 1.0 if (mx_m[-1] >= mx_m[0]) else -1.0
        # Initial guess: interp speeds
        vmax_ms = self.MAX_SPEED_MPH * self.MPH_TO_MPS
        v0 = np.interp(tg, mt, mv_ms, left=mv_ms[0], right=mv_ms[-1])
        v0 = np.clip(v0, 0.0, vmax_ms)
        # Station distances in meters
        station_m = []
        try:
            if station_distances_ft:
                station_m = [float(d) * 0.3048 for d in station_distances_ft if d is not None and np.isfinite(d)]
        except Exception:
            station_m = []
        # Distance tolerance: ±fraction of trip span
        span_m = max(1e-6, abs(mx_m[-1] - mx_m[0]))
        dist_tol = float(distance_tol_frac) * span_m
        speed_tol = 0.5  # m/s
        a_ms2 = self.MAX_ACCEL_MS2
        b_ms2 = self.MAX_DECEL_MS2
        # Times where measured speed indicates a true stop — enforce v≈0 there
        zero_lock_eps = 0.15  # m/s
        zero_lock_w   = 300.0
        mt_zero = mt[mv_ms <= zero_lock_eps]
        # Integrate helper
        def integrate(v):
            v = np.asarray(v)
            x = np.empty_like(v)
            x[0] = mx_m[0]
            for i in range(1, len(v)):
                x[i] = x[i-1] + sgn * 0.5 * (v[i-1] + v[i]) * dt
            return x
        # Objective: stronger jerk smoothing + soft/robust measurement penalties + gentle accel shaping + accel caps + dwell near stations
        def obj(v):
            v = np.clip(v, 0.0, vmax_ms)
            jcost = 0.0
            scost = 0.0
            if len(v) >= 4:
                j = (v[3:] - 3*v[2:-1] + 3*v[1:-2] - v[:-3]) / (dt**3)
                jerk_w = 10.0
                jcost = jerk_w * float(np.sum(j*j))
            if len(v) >= 5:
                s = (v[4:] - 4*v[3:-1] + 6*v[2:-2] - 4*v[1:-3] + v[:-4]) / (dt**4)
                snap_w = 0.6
                scost = snap_w * float(np.sum(s*s))
            v_at = np.interp(mt, tg, v)
            # Robust (Huber) penalty around zero with tolerance = speed_tol
            rv = np.abs(v_at - mv_ms)
            rv = np.maximum(rv - speed_tol, 0.0)
            delta_v = 1.0
            huber_v = np.where(rv <= delta_v, 0.5*rv*rv, delta_v*(rv - 0.5*delta_v))
            vcost = float(np.sum(huber_v) * 6.0)
            # Harder zero locks at measured stops
            zero_cost = 0.0
            if len(mt_zero):
                v_at0 = np.interp(mt_zero, tg, v)
                zero_cost = zero_lock_w * float(np.sum(v_at0 * v_at0))
            x = integrate(v)
            x_at = np.interp(mt, tg, x)
            rx = np.abs(x_at - mx_m)
            rx = np.maximum(rx - dist_tol, 0.0)
            delta_x = 2.0  # meters (tighter robustness)
            huber_x = np.where(rx <= delta_x, 0.5*rx*rx, delta_x*(rx - 0.5*delta_x))
            xcost = float(np.sum(huber_x) * 1.0)
            dvdt = np.gradient(v) / dt
            # Gentle quadratic penalty on acceleration magnitude to avoid bang-bang
            acc_l2 = 0.15 * float(np.sum(dvdt*dvdt))
            # Endpoint acceleration softness to avoid sharp exit/entry
            end_acc = 0.4 * float(dvdt[0]**2 + dvdt[-1]**2)
            ap = np.maximum(0.0, dvdt - a_ms2)
            an = np.maximum(0.0, -dvdt - b_ms2)
            acost = float(np.sum(ap*ap + an*an) * 1.8) + acc_l2 + end_acc
            dwell_cost = 0.0
            if station_m:
                w = 18.0
                for dm in station_m:
                    idx = np.where(np.abs(x - dm) <= w)[0]
                    if idx.size:
                        dwell_cost += float(np.sum(v[idx] * v[idx]))
                dwell_cost *= 0.5
            # Mild endpoint speed match
            try:
                ep = 1.2*((max(0.0, abs(v[0]-mv_ms[0]) - speed_tol))**2 + (max(0.0, abs(v[-1]-mv_ms[-1]) - speed_tol))**2)
            except Exception:
                ep = 0.0
            return jcost + scost + vcost + xcost + zero_cost + acost + dwell_cost + ep
        # Allow more iterations and a tighter tolerance for smoother convergence
        # Multi-start: run twice with a smoothed initial guess to avoid local wiggles
        import numpy as _np
        def smooth(v, k=7):
            if len(v) < k:
                return v
            w = _np.ones(k)/k
            return _np.convolve(v, w, mode='same')
        v0b = _np.clip(smooth(v0, k=11), 0.0, vmax_ms)
        res1 = _minimize(obj, v0,  method='L-BFGS-B', bounds=[(0.0, vmax_ms)]*len(v0), options={'maxiter': 120, 'ftol': 1e-8})
        res2 = _minimize(obj, v0b, method='L-BFGS-B', bounds=[(0.0, vmax_ms)]*len(v0b), options={'maxiter': 120, 'ftol': 1e-8})
        cand = []
        if res1 and res1.success and _np.all(_np.isfinite(res1.x)):
            cand.append((res1.fun, res1.x))
        if res2 and res2.success and _np.all(_np.isfinite(res2.x)):
            cand.append((res2.fun, res2.x))
        if cand:
            v_opt = _np.clip(min(cand, key=lambda t: t[0])[1], 0.0, vmax_ms)
        else:
            v_opt = v0
        # Final area correction to match last distance
        x_opt = integrate(v_opt)
        err = (mx_m[-1] - x_opt[-1])
        v_opt = v_opt + sgn * (err / max(1e-6, duration))
        x_opt = integrate(v_opt)

        # Post-smoothing to eliminate residual sharp corners while preserving constraints and distance
        try:
            import numpy as _np
            try:
                from scipy.signal import savgol_filter as _savgol
                win = int(max(9, ((N // 50) * 2 + 1)))
                if win >= N:
                    win = max(9, (N // 3) | 1)
                vs = _savgol(v_opt, window_length=win, polyorder=3, mode='interp')
            except Exception:
                k = max(7, (N // 60) | 1)
                w = _np.ones(k) / k
                vs = _np.convolve(v_opt, w, mode='same')
            vs = _np.clip(vs, 0.0, vmax_ms)

            # Enforce accel/decel caps with forward/backward slope capping
            def slope_cap(v_arr):
                v_arr = _np.asarray(v_arr, dtype=float).copy()
                for i in range(1, len(v_arr)):
                    v_arr[i] = min(v_arr[i], v_arr[i-1] + a_ms2 * dt)
                for i in range(len(v_arr)-2, -1, -1):
                    v_arr[i] = min(v_arr[i], v_arr[i+1] + b_ms2 * dt)
                return _np.clip(v_arr, 0.0, vmax_ms)
            vs = slope_cap(vs)

            # Correct distance after smoothing and re-cap once
            x_vs = integrate(vs)
            err2 = (x_opt[-1] - x_vs[-1])
            vs = slope_cap(vs + sgn * (err2 / max(1e-6, duration)))
            v_opt = vs
            x_opt = integrate(v_opt)
        except Exception:
            pass

        return tg, x_opt, v_opt

    def generate_overviews_top_trips(self, per_dir: int = 5):
        """Generate ONLY the local minimum-jerk overview plots for the top-N trips per direction.
        No individual segment plots are produced.
        """
        in_val, out_val = self._guess_direction_values()
        directions = []
        if in_val is not None: directions.append(('Inbound', in_val))
        if out_val is not None: directions.append(('Outbound', out_val))
        for label_prefix, dir_val in directions:
            sub = self.df[self.df['direction'] == dir_val].copy()
            if sub.empty: continue
            spans = sub.groupby('trip_id')['dist_from_start'].agg(lambda s: s.max()-s.min()).sort_values(ascending=False)
            top_ids = [str(x) for x in spans.index[:int(per_dir)]]
            # Stations by direction if available
            stations = []
            try:
                key = 'inbound' if label_prefix.lower().startswith('in') else 'outbound'
                stations = self.stations.get(key, [])
            except Exception:
                stations = []
            for tid in top_ids:
                trip = sub[sub['trip_id'] == tid].sort_values('timestamp').reset_index(drop=True)
                if len(trip) < 2: continue
                t0 = trip['time_seconds'].min()
                trip['t_rel'] = trip['time_seconds'] - t0
                lmj = self.calculate_local_minjerk_trip(trip, tcol='t_rel', station_distances_ft=stations, distance_tol_frac=0.02)
                if not lmj: continue
                tg, x_m, v_ms = lmj
                interps = self._build_interps_from_global_profile(trip, tg, x_m, v_ms, tcol='t_rel', points_per_segment=120)
                self.plot_full_trip_overview_with_bands(
                    trip, interps,
                    title=f"{label_prefix} Full Trip Overview (Trip {tid}) — local minimum-jerk (2% dist tol)",
                    filename=f"{label_prefix.lower()}_trip_{tid}_overview.png",
                    tcol='t_rel', station_distances_ft=stations
                )

    def _build_interps_from_global_profile(self, trip_df: pd.DataFrame, tg: np.ndarray, x_m: np.ndarray, v_ms: np.ndarray, tcol: str = 't_rel', points_per_segment: int = 120):
        """Convert global (tg, x_m, v_ms) arrays to per-segment interp dicts to reuse plotting/export pipeline."""
        interps = []
        t_arr = trip_df[tcol].to_numpy(dtype=float)
        for i in range(len(trip_df) - 1):
            t1 = float(t_arr[i]); t2 = float(t_arr[i+1])
            if not (np.isfinite(t1) and np.isfinite(t2)) or t2 <= t1:
                continue
            tt = np.linspace(t1, t2, int(max(10, points_per_segment)))
            x_seg_m = np.interp(tt, tg, x_m)
            v_seg_ms = np.interp(tt, tg, v_ms)
            x_seg_ft = x_seg_m / 0.3048
            v_seg_mph_mag = np.abs(v_seg_ms) * self.MPS_TO_MPH
            interps.append({
                'time': tt,
                'min_speed': v_seg_mph_mag,
                'max_speed': v_seg_mph_mag,
                'likely_speed': v_seg_mph_mag,
                'signed_velocity_ms': v_seg_ms,
                'min_position': x_seg_ft,
                'max_position': x_seg_ft,
                'likely_position': x_seg_ft,
            })
        return interps

    def calculate_local_minjerk_trip_nonaccumulating(self, trip_df: pd.DataFrame, tcol: str = 't_rel', station_distances_ft=None, distance_tol_frac: float = 0.05):
        """Local minimum-jerk variant that limits distance error per measurement interval (prevents accumulation).
        Distance tolerance is ±distance_tol_frac of each interval's measured distance.
        Returns (tg, x_m, v_ms) or None.
        """
        try:
            from scipy.optimize import minimize as _minimize
        except Exception:
            return None
        if trip_df.empty:
            return None
        mt = trip_df[tcol].to_numpy(dtype=float)
        mx_m = (trip_df['dist_from_start'] * 0.3048).to_numpy(dtype=float)
        mv_ms = trip_df['speed'].to_numpy(dtype=float)
        ok = np.isfinite(mt) & np.isfinite(mx_m) & np.isfinite(mv_ms)
        mt, mx_m, mv_ms = mt[ok], mx_m[ok], mv_ms[ok]
        if len(mt) < 2:
            return None
        t0, t1 = float(mt.min()), float(mt.max())
        if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
            return None
        duration = t1 - t0
        step = max(1.5, duration/500.0)
        N = int(min(900, max(240, round(duration/step))))
        tg = np.linspace(t0, t1, N).astype(float)
        dt = float(duration) / max(1, N - 1)
        sgn = 1.0 if (mx_m[-1] >= mx_m[0]) else -1.0
        vmax_ms = self.MAX_SPEED_MPH * self.MPH_TO_MPS
        v0 = np.interp(tg, mt, mv_ms, left=mv_ms[0], right=mv_ms[-1])
        v0 = np.clip(v0, 0.0, vmax_ms)
        # Stations in meters
        station_m = []
        try:
            if station_distances_ft:
                station_m = [float(d) * 0.3048 for d in station_distances_ft if d is not None and np.isfinite(d)]
        except Exception:
            station_m = []
        speed_tol = 0.5
        a_ms2 = self.MAX_ACCEL_MS2
        b_ms2 = self.MAX_DECEL_MS2
        # Integrator
        def integrate(v):
            v = np.asarray(v)
            x = np.empty_like(v)
            x[0] = mx_m[0]
            for i in range(1, len(v)):
                x[i] = x[i-1] + sgn * 0.5 * (v[i-1] + v[i]) * dt
            return x
        # Objective with per-interval distance penalties
        def obj(v):
            v = np.clip(v, 0.0, vmax_ms)
            if len(v) < 4:
                jcost = 0.0
            else:
                j = (v[3:] - 3*v[2:-1] + 3*v[1:-2] - v[:-3])
                jcost = float(np.sum(j*j))
            v_at = np.interp(mt, tg, v)
            verr = np.maximum(0.0, np.abs(v_at - mv_ms) - speed_tol)
            vcost = float(np.sum(verr*verr) * 6.0)
            x = integrate(v)
            x_at = np.interp(mt, tg, x)
            # per-interval penalties
            pcost = 0.0
            for k in range(len(mt) - 1):
                dx_pred = x_at[k+1] - x_at[k]
                dx_meas = mx_m[k+1] - mx_m[k]
                tol_k = float(distance_tol_frac) * abs(dx_meas)
                e = max(0.0, abs(dx_pred - dx_meas) - tol_k)
                pcost += e * e
            # accel limits
            dvdt = np.gradient(v) / dt
            ap = np.maximum(0.0, dvdt - a_ms2)
            an = np.maximum(0.0, -dvdt - b_ms2)
            acost = float(np.sum(ap*ap + an*an) * 1.8)
            # dwell
            dwell_cost = 0.0
            if station_m:
                w = 18.0
                for dm in station_m:
                    idx = np.where(np.abs(x - dm) <= w)[0]
                    if idx.size:
                        dwell_cost += float(np.sum(v[idx] * v[idx]))
                dwell_cost *= 0.5
            # endpoint speed soft match
            try:
                ep = 1.2*((max(0.0, abs(v[0]-mv_ms[0]) - speed_tol))**2 + (max(0.0, abs(v[-1]-mv_ms[-1]) - speed_tol))**2)
            except Exception:
                ep = 0.0
            return jcost + vcost + pcost + acost + dwell_cost + ep
        res = _minimize(obj, v0, method='L-BFGS-B', bounds=[(0.0, vmax_ms)]*len(v0), options={'maxiter': 70, 'ftol': 1e-6})
        v_opt = v0 if not (res and res.success and np.all(np.isfinite(res.x))) else np.clip(res.x, 0.0, vmax_ms)
        # Mild final area correction
        x_opt = integrate(v_opt)
        err = (mx_m[-1] - x_opt[-1])
        v_opt = v_opt + sgn * (err / max(1e-6, duration))
        x_opt = integrate(v_opt)
        return tg, x_opt, v_opt

    # (Optional alternates removed for speed: Kalman RTS, Monte Carlo, SLSQP)

    # ------------------------------ Plotting -------------------------------- #
    def plot_segment_detail(self, i, data, interp, tcol='t_rel', save=True, label_prefix=""):
        """Save a side-by-side comparison for one segment.

        Rows (consistent axes across rows):
        - Row 1: Nonlinear minimum-jerk per-segment (exact distance)
        - Row 2: Trip-wide local minimum-jerk (2% tolerance)
        """
        r1, r2 = data.iloc[i], data.iloc[i+1]
        # 1) Nonlinear min-jerk (exact distance per segment) is provided as 'interp'
        seg_linear_bump = interp
        # 2) Trip-wide local minimum-jerk slice (lower tolerance)
        seg_lmj_trip = None
        lmj = self.calculate_local_minjerk_trip(data, tcol=tcol, station_distances_ft=None, distance_tol_frac=0.02)
        if lmj:
            tg, x_m, v_ms = lmj
            import numpy as _np
            tt = _np.linspace(r1[tcol], r2[tcol], 120)
            x_seg_m = _np.interp(tt, tg, x_m)
            v_seg_ms = _np.interp(tt, tg, v_ms)
            seg_lmj_trip = {
                'time': tt,
                'min_speed': _np.abs(v_seg_ms) * self.MPS_TO_MPH,
                'max_speed': _np.abs(v_seg_ms) * self.MPS_TO_MPH,
                'likely_speed': _np.abs(v_seg_ms) * self.MPS_TO_MPH,
                'signed_velocity_ms': v_seg_ms,
                'min_position': x_seg_m / 0.3048,
                'max_position': x_seg_m / 0.3048,
                'likely_position': x_seg_m / 0.3048,
            }

        # Compute global axis limits across both methods for consistent comparisons
        import numpy as _np
        methods = [m for m in [seg_linear_bump, seg_lmj_trip] if m]
        if methods:
            t_min = float(min(m['time'][0] for m in methods))
            t_max = float(max(m['time'][-1] for m in methods))
        else:
            t_min, t_max = float(r1[tcol]), float(r2[tcol])

        # Distance (meters) limits across methods and GPS endpoints
        dist_vals_m = []
        for m in methods:
            try:
                dist_vals_m.extend((m['min_position'] * 0.3048).tolist())
                dist_vals_m.extend((m['max_position'] * 0.3048).tolist())
                dist_vals_m.extend((m['likely_position'] * 0.3048).tolist())
            except Exception:
                pass
        dist_vals_m.extend([float(r1['dist_from_start']) * 0.3048, float(r2['dist_from_start']) * 0.3048])
        if dist_vals_m:
            ylo_d = float(_np.min(dist_vals_m))
            yhi_d = float(_np.max(dist_vals_m))
            dy = max(1.0, yhi_d - ylo_d)
            dist_ylim = (ylo_d - 0.05 * dy, yhi_d + 0.05 * dy)
        else:
            dist_ylim = (0.0, 1.0)

        # Velocity (m/s) limits across methods and GPS endpoints
        vel_vals_ms = []
        for m in methods:
            try:
                if 'signed_velocity_ms' in m:
                    vel_vals_ms.extend(_np.abs(_np.asarray(m['signed_velocity_ms'], dtype=float)).tolist())
                else:
                    vel_vals_ms.extend((_np.asarray(m['min_speed'], dtype=float) * self.MPH_TO_MPS).tolist())
                    vel_vals_ms.extend((_np.asarray(m['max_speed'], dtype=float) * self.MPH_TO_MPS).tolist())
                    vel_vals_ms.extend((_np.asarray(m['likely_speed'], dtype=float) * self.MPH_TO_MPS).tolist())
            except Exception:
                pass
        try:
            vel_vals_ms.extend([float(r1['speed']), float(r2['speed'])])
        except Exception:
            pass
        vmax = float(_np.max(vel_vals_ms)) if len(vel_vals_ms) else float(self.MAX_SPEED_MPH * self.MPH_TO_MPS)
        vel_ylim = (0.0, max(0.5, min(max(vmax * 1.05, 1.0), self.MAX_SPEED_MPH * self.MPH_TO_MPS)))

        # Layout: 2 rows x 2 cols (Distance vs Time | Velocity vs Time)
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.12, hspace=0.15)
        fig.suptitle(
            f"{label_prefix}Segment {i+1}\n"
            f"Time: {r1['timestamp'].strftime('%H:%M:%S')} → {r2['timestamp'].strftime('%H:%M:%S')}",
            fontweight='bold'
        )

        def plot_pair(ax_dist, ax_vel, seg, title_left: str, title_right: str):
            if not seg:
                # keep axes visible for consistent limits across rows
                ax_dist.set_title(title_left)
                ax_vel.set_title(title_right)
                ax_dist.set_xlim(t_min, t_max); ax_vel.set_xlim(t_min, t_max)
                ax_dist.set_ylim(dist_ylim[0], dist_ylim[1]); ax_vel.set_ylim(vel_ylim[0], vel_ylim[1])
                return
            # Distance vs time
            min_pos_m = seg['min_position'] * 0.3048
            max_pos_m = seg['max_position'] * 0.3048
            like_pos_m = seg['likely_position'] * 0.3048
            ax_dist.fill_between(seg['time'], min_pos_m, max_pos_m, alpha=0.22, color='lightgray', rasterized=True)
            ax_dist.plot(seg['time'], like_pos_m, 'k-', lw=1.8, alpha=0.9, label='Likely')
            ax_dist.scatter([r1[tcol], r2[tcol]], [r1['dist_from_start']*0.3048, r2['dist_from_start']*0.3048],
                            s=60, color='crimson', label='GPS', zorder=5, rasterized=True)
            ax_dist.set_ylabel('Distance (m)')
            ax_dist.set_title(title_left)
            ax_dist.set_xlim(t_min, t_max)
            ax_dist.set_ylim(dist_ylim[0], dist_ylim[1])
            ax_dist.legend(loc='upper left')
            # Velocity vs time
            if 'signed_velocity_ms' in seg:
                like_ms = _np.abs(seg['signed_velocity_ms'])
            else:
                like_ms = seg['likely_speed'] * self.MPH_TO_MPS
            ax_vel.plot(seg['time'], like_ms, 'k-', lw=1.8, alpha=0.9, label='Likely')
            ax_vel.scatter([r1[tcol], r2[tcol]], [r1['speed'], r2['speed']], s=60, color='crimson', label='GPS', zorder=5, rasterized=True)
            ax_vel.axhline(self.MAX_SPEED_MPH * self.MPH_TO_MPS, ls=':', lw=1, alpha=0.7, label='Max Velocity')
            ax_vel.set_xlabel('Time (s)')
            ax_vel.set_ylabel('Velocity (m/s)')
            ax_vel.set_title(title_right)
            ax_vel.set_xlim(t_min, t_max)
            ax_vel.set_ylim(vel_ylim[0], vel_ylim[1])
            ax_vel.legend(loc='upper right')

        # Row 1: Nonlinear minimum-jerk (exact distance per segment)
        plot_pair(axes[0,0], axes[0,1], seg_linear_bump, 'Distance vs Time — Nonlinear min-jerk (exact distance)', 'Velocity vs Time — Nonlinear min-jerk (exact distance)')
        # Row 2: Local minimum-jerk (trip-wide, lower tol)
        plot_pair(axes[1,0], axes[1,1], seg_lmj_trip, 'Distance vs Time — Local minimum-jerk (trip-wide, low tol)', 'Velocity vs Time — Local minimum-jerk (trip-wide, low tol)')

        if save:
            fn = self.dirs['segments'] / f"{label_prefix.lower()}segment_{i+1:03d}.png"
            safe_savefig(fig, fn)
            plt.close(fig)
            return fn
        else:
            plt.show()

    def plot_full_trip_overview_with_bands(self, trip_df, interps, title, filename, tcol='t_rel', station_distances_ft=None):
        if not interps: return None
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.12, hspace=0.15)
        fig.suptitle(title, fontweight='bold')

        # Distance vs time — overlapping semi-transparent bands (darker where many)
        for p in interps:
            p_min_m = p['min_position'] * 0.3048
            p_max_m = p['max_position'] * 0.3048
            p_like_m = p['likely_position'] * 0.3048
            ax1.fill_between(p['time'], p_min_m, p_max_m,
                             alpha=0.22, color='gray', rasterized=True)
            ax1.plot(p['time'], p_like_m, '-', lw=1.1, alpha=0.80,
                     color='black', rasterized=True)
        ax1.scatter(trip_df[tcol], trip_df['dist_from_start']*0.3048, s=10, alpha=0.65,
                    label='GPS', rasterized=True)
        ax1.set_xlabel('Time (s)')  # starts at 0 for the trip
        ax1.set_ylabel('Distance (m)')
        ax1.set_title('Distance vs Time (lens bands; reverse allowed; overlap → darker)')
        ax1.legend(loc='upper left')

        # Velocity vs time — per-segment feasible bands and likely curve (robust, simpler)
        for p in interps:
            if 'signed_velocity_ms' in p:
                mag = np.abs(p['signed_velocity_ms'])
                p_like_ms = mag
                p_min_s_ms = mag
                p_max_s_ms = mag
            else:
                p_min_s_arr = p.get('min_speed_smooth', p['min_speed'])
                p_max_s_arr = p.get('max_speed_smooth', p['max_speed'])
                p_like_ms = p['likely_speed'] * self.MPH_TO_MPS
                p_min_s_ms = p_min_s_arr * self.MPH_TO_MPS
                p_max_s_ms = p_max_s_arr * self.MPH_TO_MPS
            ax2.fill_between(p['time'], p_min_s_ms, p_max_s_ms, alpha=0.18, color='gray', rasterized=True)
            ax2.plot(p['time'], p_like_ms, '-', lw=1.1, alpha=0.85, color='black', rasterized=True)
        ax2.scatter(trip_df[tcol], trip_df['speed'], s=10, alpha=0.65,
                    label='GPS', rasterized=True)
        ax2.axhline(self.MAX_SPEED_MPH * self.MPH_TO_MPS, ls='--', lw=1, alpha=0.6, label='Max Velocity')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.set_title('Velocity vs Time (feasible bands)')
        ax2.legend(loc='upper right')

        # Overlay a single red dot on the likely curves per station (distance–time, velocity–time, velocity–distance)
        try:
            stations_ft = station_distances_ft or []
            if stations_ft:
                # Build global arrays to map station distance → nearest sample
                all_t, all_xft, all_vms = [], [], []
                for p in interps:
                    all_t.extend([float(x) for x in p['time']])
                    all_xft.extend([float(x) for x in p['likely_position']])
                    if 'signed_velocity_ms' in p:
                        all_vms.extend([abs(float(x)) for x in p['signed_velocity_ms']])
                    else:
                        all_vms.extend([float(x) * self.MPH_TO_MPS for x in p['likely_speed']])
                import numpy as _np
                if len(all_t) and len(all_xft) and len(all_vms) and (len(all_t) == len(all_xft) == len(all_vms)):
                    t_arr = _np.asarray(all_t)
                    x_ft = _np.asarray(all_xft)
                    v_ms = _np.asarray(all_vms)
                    first1 = True
                    first2 = True
                    first3 = True
                    for dft in stations_ft:
                        try:
                            dft = float(dft)
                        except Exception:
                            continue
                        idx = int(_np.argmin(_np.abs(x_ft - dft)))
                        tt = float(t_arr[idx])
                        yy = float(x_ft[idx]) * 0.3048
                        vv = float(v_ms[idx])
                        # Distance vs Time (ax1)
                        ax1.scatter([tt], [yy], s=32, color='crimson', edgecolors='white', linewidths=0.6,
                                    zorder=6, label=('Station' if first1 else None))
                        first1 = False
                        # Velocity vs Time (ax2)
                        ax2.scatter([tt], [vv], s=28, color='crimson', edgecolors='white', linewidths=0.6,
                                    zorder=6, label=('Station' if first2 else None))
                        first2 = False
                        # Velocity vs Distance (ax3)
                        ax3.scatter([yy], [vv], s=28, color='crimson', edgecolors='white', linewidths=0.6,
                                    zorder=6, label=('Station' if first3 else None))
                        first3 = False
        except Exception:
            pass

        # --- Third panel: Velocity vs Distance (likely) ---
        import numpy as _np
        like_d_m, like_v_ms = [], []
        for p in interps:
            d_m = _np.asarray(p['likely_position'], dtype=float) * 0.3048
            if 'signed_velocity_ms' in p:
                v_ms = _np.abs(_np.asarray(p['signed_velocity_ms'], dtype=float))
            else:
                v_ms = _np.asarray(p['likely_speed'], dtype=float) * self.MPH_TO_MPS
            if len(d_m) and len(v_ms) and len(d_m) == len(v_ms):
                like_d_m.append(d_m)
                like_v_ms.append(v_ms)
        if like_d_m:
            like_d_m = _np.concatenate(like_d_m)
            like_v_ms = _np.concatenate(like_v_ms)
            # Sort by distance for a clean line
            idx = _np.argsort(like_d_m)
            ax3.plot(like_d_m[idx], like_v_ms[idx], '-', lw=1.2, color='black', alpha=0.9, label='Likely')
        # Scatter raw points (speed vs distance)
        try:
            ax3.scatter(trip_df['dist_from_start']*0.3048, trip_df['speed'], s=8, alpha=0.35, color='tab:gray', label='GPS')
        except Exception:
            pass
        # Station vertical lines removed; use red dots on all panels instead
        ax3.set_xlabel('Distance (m)')
        ax3.set_ylabel('Velocity (m/s)')
        ax3.set_title('Velocity vs Distance (likely)')
        ax3.legend(loc='upper right')

        out = self.dirs['overview'] / filename
        safe_savefig(fig, out)
        plt.close(fig)
        return out

    # (Removed global minimum-jerk plot per new plan)
    def plot_full_trip_overview_linear(self, trip_df, interps, title, filename, tcol='t_rel'):
        if not interps: return None
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.12, hspace=0.15)
        fig.suptitle(title, fontweight='bold')

        # Distance vs time (alt)
        for p in interps:
            p_min_m = p['min_position'] * 0.3048
            p_max_m = p['max_position'] * 0.3048
            p_like_m = p['likely_position'] * 0.3048
            ax1.fill_between(p['time'], p_min_m, p_max_m, alpha=0.18, color='gray', rasterized=True)
            ax1.plot(p['time'], p_like_m, '-', lw=1.1, alpha=0.85, color='black', rasterized=True)
        ax1.scatter(trip_df[tcol], trip_df['dist_from_start']*0.3048, s=10, alpha=0.65, label='GPS', rasterized=True)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Distance (m)')
        ax1.set_title('Distance vs Time (linear velocity integration)')

        # Velocity vs time (alt)
        for p in interps:
            if 'signed_velocity_ms' in p:
                v_ms = np.abs(p['signed_velocity_ms'])
            else:
                v_ms = p['likely_speed'] * self.MPH_TO_MPS
            ax2.plot(p['time'], v_ms, '-', lw=1.1, alpha=0.85, color='black', rasterized=True)
        try:
            ax2.scatter(trip_df[tcol], trip_df['speed'], s=10, alpha=0.65, label='GPS', rasterized=True)
        except Exception:
            pass
        ax2.axhline(self.MAX_SPEED_MPH * self.MPH_TO_MPS, ls='--', lw=1, alpha=0.6, label='Max Velocity')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.set_title('Velocity vs Time (linear)')
        ax2.set_ylim(0.0, self.MAX_SPEED_MPH * self.MPH_TO_MPS)
        ax2.legend(loc='upper right')

        out = self.dirs['overview'] / filename
        safe_savefig(fig, out)
        plt.close(fig)
        return out

    # ----------------------------- Reports / IO ------------------------------ #
    def generate_segment_report(self, i, data, interp, tcol='t_rel'):
        r1, r2 = data.iloc[i], data.iloc[i+1]
        return {
            'segment_number': i+1,
            'start_time': r1['timestamp'].isoformat(),
            'end_time':   r2['timestamp'].isoformat(),
            'duration_seconds': float(r2[tcol] - r1[tcol]),
            'start_position_ft': float(r1['dist_from_start']),
            'end_position_ft':   float(r2['dist_from_start']),
            'distance_traveled_ft': float(r2['dist_from_start'] - r1['dist_from_start']),
            'start_speed_mph': float(r1['speed'] * self.MPS_TO_MPH),
            'end_speed_mph':   float(r2['speed'] * self.MPS_TO_MPH),
            'min_possible_speed_mph': float(np.min(interp['min_speed'])),
            'max_possible_speed_mph': float(np.max(interp['max_speed'])),
            'avg_likely_speed_mph':   float(np.mean(interp['likely_speed'])),
            'min_possible_velocity_ms': float(np.min(interp['min_speed']) * self.MPH_TO_MPS),
            'max_possible_velocity_ms': float(np.max(interp['max_speed']) * self.MPH_TO_MPS),
            'avg_likely_velocity_ms':   float(np.mean(interp['likely_speed']) * self.MPH_TO_MPS),
            'max_speed_uncertainty_mph': float(np.max(interp['max_speed'] - interp['min_speed'])),
            'vehicle_id': int(r1['vehicle_id']) if 'vehicle_id' in data.columns and pd.notna(r1['vehicle_id']) else None,
            'trip_id':    str(r1['trip_id'])    if 'trip_id'    in data.columns and pd.notna(r1['trip_id'])    else None,
            'direction':  str(r1['direction'])  if 'direction'  in data.columns and pd.notna(r1['direction'])  else None
        }

    def create_summary_report(self, data, interps, seg_reports, label=""):
        summary = {
            'analysis_timestamp': datetime.now().isoformat(),
            'label': label,
            'points': len(data),
            'segments': len(interps),
            'time_range_s': [float(data['t_rel'].min()), float(data['t_rel'].max())],
            'duration_minutes': float((data['t_rel'].max() - data['t_rel'].min())/60.0),
            'distance_ft': float(data['dist_from_start'].max() - data['dist_from_start'].min()),
            'speed_stats': {
                'avg_mph': float((data['speed'] * self.MPS_TO_MPH).mean()),
                'max_mph': float((data['speed'] * self.MPS_TO_MPH).max()),
                'min_mph': float((data['speed'] * self.MPS_TO_MPH).min()),
                'std_mph': float((data['speed'] * self.MPS_TO_MPH).std())
            },
            'velocity_stats_ms': {
                'avg_ms': float(data['speed'].mean()),
                'max_ms': float(data['speed'].max()),
                'min_ms': float(data['speed'].min()),
                'std_ms': float(data['speed'].std())
            },
            'constraints': {
                'a_mph_s': self.MAX_ACCEL_MS2 * self.MPS_TO_MPH,
                'b_mph_s': self.MAX_DECEL_MS2 * self.MPS_TO_MPH,
                'vmax_mph': self.MAX_SPEED_MPH,
                'reverse_allowed': True
            }
        }
        with open(self.dirs['reports'] / f'analysis_summary_{label}.json', 'w') as f:
            json.dump(summary, f, indent=2)
        with open(self.dirs['reports'] / f'analysis_summary_{label}.txt', 'w') as f:
            f.write(json.dumps(summary, indent=2))

    def export_all_data(self, data, interps, label=""):
        data.to_csv(self.dirs['data'] / f'original_gps_points_{label}.csv', index=False)
        rows = []
        for si, p in enumerate(interps, start=1):
            for k in range(len(p['time'])):
                rows.append({
                    'segment': si,
                    'time_s': float(p['time'][k]),
                    'min_speed_mph': float(p['min_speed'][k]),
                    'max_speed_mph': float(p['max_speed'][k]),
                    'likely_speed_mph': float(p['likely_speed'][k]),
                    'min_velocity_ms': float(p['min_speed'][k] * self.MPH_TO_MPS),
                    'max_velocity_ms': float(p['max_speed'][k] * self.MPH_TO_MPS),
                    'likely_velocity_ms': float(p['likely_speed'][k] * self.MPH_TO_MPS),
                    'min_position_ft': float(p['min_position'][k]),
                    'max_position_ft': float(p['max_position'][k]),
                    'likely_position_ft': float(p['likely_position'][k]),
                })
        pd.DataFrame(rows).to_csv(self.dirs['data'] / f'interpolated_trajectories_{label}.csv', index=False)

    # ---------------------------- Direction utils ---------------------------- #
    def _guess_direction_values(self):
        """Return (inbound_value, outbound_value) or (None, None) if not available."""
        if 'direction' not in self.df.columns:
            print("[WARN] No 'direction' column in CSV.")
            return (None, None)
        vals = pd.Series(self.df['direction'].dropna().unique())
        if vals.empty:
            print("[WARN] 'direction' column empty.")
            return (None, None)
        if vals.dtype == object:
            lo = vals.astype(str).str.lower()
            inbound  = vals[lo.str.contains(r'\b(?:in|ib|inbound)\b', regex=True, na=False)]
            outbound = vals[lo.str.contains(r'\b(?:out|ob|outbound)\b', regex=True, na=False)]
            in_val  = inbound.iloc[0]  if len(inbound)  else (vals.iloc[0] if len(vals) else None)
            out_val = outbound.iloc[0] if len(outbound) else (vals.iloc[1] if len(vals) > 1 else None)
            return (in_val, out_val)
        return (vals.min(), vals.max() if len(vals) > 1 else None)

    def _select_full_trip(self, direction_value):
        """Pick the trip in this direction with the largest distance span, rebase time to 0."""
        if ('trip_id' not in self.df.columns) or ('direction' not in self.df.columns):
            print("[WARN] Need 'trip_id' and 'direction' columns to split trips.")
            return (None, None)
        sub = self.df[self.df['direction'] == direction_value].copy()
        if sub.empty: return (None, None)
        spans = sub.groupby('trip_id')['dist_from_start'].agg(lambda s: s.max()-s.min()).sort_values(ascending=False)
        if spans.empty: return (None, None)
        best = spans.index[0]
        trip = sub[sub['trip_id']==best].sort_values('timestamp').reset_index(drop=True)
        t0 = trip['time_seconds'].min()
        trip['t_rel'] = trip['time_seconds'] - t0
        return (best, trip)

    def analyze_trip_by_id(self, trip_id: str, label_prefix: str | None = None, segments_to_plot: int | None = None, generate_plots: bool = True):
        """Analyze a specific trip by exact trip_id, generating all PNGs and CSVs."""
        if 'trip_id' not in self.df.columns:
            print("[ERROR] CSV has no 'trip_id' column.")
            return None
        trip = self.df[self.df['trip_id'] == trip_id].copy()
        if trip.empty or len(trip) < 2:
            print(f"[ERROR] No rows for trip_id={trip_id} or too few points.")
            return None
        trip = trip.sort_values('timestamp').reset_index(drop=True)
        t0 = trip['time_seconds'].min()
        trip['t_rel'] = trip['time_seconds'] - t0
        if label_prefix is None:
            dir_val = str(trip.iloc[0]['direction']) if 'direction' in trip.columns else ''
            lp = 'Inbound' if isinstance(dir_val, str) and dir_val.lower().startswith('in') else 'Outbound'
        else:
            lp = label_prefix
        label = f"{lp}_trip_{trip_id}"
        print(f"\n=== {label} (t starts at 0 s; reverse allowed) ===")
        interps, seg_reports = [], []
        for i in range(len(trip)-1):
            p = self.calculate_linear_velocity_segment(
                trip.iloc[i]['t_rel'], trip.iloc[i+1]['t_rel'],
                trip.iloc[i]['dist_from_start'], trip.iloc[i+1]['dist_from_start'],
                trip.iloc[i]['speed_fps'], trip.iloc[i+1]['speed_fps'],
                num_points=120
            )
            if p:
                interps.append(p)
                seg_reports.append(self.generate_segment_report(i, trip, p, tcol='t_rel'))
                if generate_plots and (segments_to_plot is None or i < segments_to_plot):
                    self.plot_segment_detail(i, trip, p, tcol='t_rel', save=True, label_prefix=f"{lp} ")
        # Keep a copy for the linear+bump overview
        interps_linear_bump = list(interps)
        if generate_plots:
            # Determine stations for this direction (if available)
            stations = []
            try:
                key = 'inbound' if str(lp).lower().startswith('in') else 'outbound'
                stations = self.stations.get(key, [])
            except Exception:
                stations = []
            # Lens (feasible bands) overview
            interps_lens = []
            for j in range(len(trip)-1):
                q = self.calculate_nonlinear_lens_segment(
                    trip.iloc[j]['t_rel'], trip.iloc[j+1]['t_rel'],
                    trip.iloc[j]['dist_from_start'], trip.iloc[j+1]['dist_from_start'],
                    trip.iloc[j]['speed_fps'], trip.iloc[j+1]['speed_fps'], num_points=120)
                if q:
                    interps_lens.append(q)
            if interps_lens:
                pass
            # Nonlinear model minimum jerk (exact distance per segment) overview
            if interps_linear_bump:
                self.plot_full_trip_overview_with_bands(
                    trip, interps_linear_bump,
                    title=f"{lp} Full Trip Overview — Nonlinear model minimum jerk (exact distance per segment)",
                    filename=f"{lp.lower()}_full_trip_overview_minjerk_exact.png",
                    tcol='t_rel', station_distances_ft=stations
                )
            # Local minimum-jerk (distance tolerant) as default for this trip (2% tol)
            lmj = self.calculate_local_minjerk_trip(trip, tcol='t_rel', station_distances_ft=stations, distance_tol_frac=0.02)
            if lmj:
                tg, x_m, v_ms = lmj
                interps_lmj = self._build_interps_from_global_profile(trip, tg, x_m, v_ms, tcol='t_rel', points_per_segment=120)
                self.plot_full_trip_overview_with_bands(
                    trip, interps_lmj,
                    title=f"{lp} Full Trip Overview — local minimum-jerk (2% dist tol)",
                    filename=f"{lp.lower()}_full_trip_overview.png",
                    tcol='t_rel', station_distances_ft=stations
                )
                interps = interps_lmj
            else:
                # Fallback to current segment interps
                self.plot_full_trip_overview_with_bands(
                    trip, interps,
                    title=f"{lp} Full Trip Overview — fallback",
                    filename=f"{lp.lower()}_full_trip_overview.png",
                    tcol='t_rel', station_distances_ft=stations
                )
        if generate_plots:
            # Keep linear as a comparison plot
            interps_alt = []
            for j in range(len(trip)-1):
                alt = self.calculate_pure_linear_segment(
                    trip.iloc[j]['t_rel'], trip.iloc[j+1]['t_rel'],
                    trip.iloc[j]['dist_from_start'], trip.iloc[j+1]['dist_from_start'],
                    trip.iloc[j]['speed_fps'], trip.iloc[j+1]['speed_fps'], num_points=120)
                if alt:
                    interps_alt.append(alt)
            # Skip pure linear overview per request
        self.create_summary_report(trip, interps, seg_reports, label=label)
        self.export_all_data(trip, interps, label=label)
        return trip, interps, seg_reports

    def analyze_direction_full_trip(self, direction_value, label_prefix="Inbound", segments_to_plot: int | None = None):
        trip_id, data = self._select_full_trip(direction_value)
        if trip_id is None or len(data) < 2:
            print(f"[WARN] No full trip for direction={direction_value}")
            return None

        label = f"{label_prefix}_trip_{trip_id}"
        print(f"\n=== {label} (t starts at 0 s; reverse allowed) ===")
        interps, seg_reports = [], []

        for i in range(len(data)-1):
            p = self.calculate_linear_velocity_segment(
                data.iloc[i]['t_rel'], data.iloc[i+1]['t_rel'],
                data.iloc[i]['dist_from_start'], data.iloc[i+1]['dist_from_start'],
                data.iloc[i]['speed_fps'], data.iloc[i+1]['speed_fps'],
                num_points=120
            )
            if p:
                interps.append(p)
                seg_reports.append(self.generate_segment_report(i, data, p, tcol='t_rel'))
                if segments_to_plot is None or i < segments_to_plot:
                    self.plot_segment_detail(i, data, p, tcol='t_rel', save=True, label_prefix=f"{label_prefix} ")

        # Pick station distances for this direction if available
        stations = []
        try:
            key = 'inbound' if str(label_prefix).lower().startswith('in') else 'outbound'
            stations = self.stations.get(key, [])
        except Exception:
            stations = []
        # Lens overview (feasible bands per segment)
        interps_lens = []
        for j in range(len(data)-1):
            q = self.calculate_nonlinear_lens_segment(
                data.iloc[j]['t_rel'], data.iloc[j+1]['t_rel'],
                data.iloc[j]['dist_from_start'], data.iloc[j+1]['dist_from_start'],
                data.iloc[j]['speed_fps'], data.iloc[j+1]['speed_fps'], num_points=120)
            if q:
                interps_lens.append(q)
        if interps_lens:
            pass  # Skip lens overview per request
        # Nonlinear model minimum jerk (exact distance per segment) overview
        if interps:
            self.plot_full_trip_overview_with_bands(
                data, interps,
                title=f"{label_prefix} Full Trip Overview (Trip {trip_id}) — Nonlinear model minimum jerk (exact distance per segment)",
                filename=f"{label_prefix.lower()}_full_trip_overview_minjerk_exact.png",
                tcol='t_rel', station_distances_ft=stations
            )
        # Replace per-segment model with local minimum-jerk trip model
        lmj = self.calculate_local_minjerk_trip(data, tcol='t_rel', station_distances_ft=stations, distance_tol_frac=0.02)
        if lmj:
            tg, x_m, v_ms = lmj
            interps_lmj = self._build_interps_from_global_profile(data, tg, x_m, v_ms, tcol='t_rel', points_per_segment=120)
            self.plot_full_trip_overview_with_bands(
                data, interps_lmj,
                title=f"{label_prefix} Full Trip Overview (Trip {trip_id}) — local minimum-jerk (2% dist tol)",
                filename=f"{label_prefix.lower()}_full_trip_overview.png",
                tcol='t_rel', station_distances_ft=stations
            )
            # overwrite interps for reports/exports
            interps = interps_lmj
        else:
            # fallback to current interps if optimizer fails
            self.plot_full_trip_overview_with_bands(
                data, interps,
                title=f"{label_prefix} Full Trip Overview (Trip {trip_id}) — fallback",
                filename=f"{label_prefix.lower()}_full_trip_overview.png",
                tcol='t_rel', station_distances_ft=stations
            )
        interps_alt = []
        for i in range(len(data)-1):
            alt = self.calculate_pure_linear_segment(
                data.iloc[i]['t_rel'], data.iloc[i+1]['t_rel'],
                data.iloc[i]['dist_from_start'], data.iloc[i+1]['dist_from_start'],
                data.iloc[i]['speed_fps'], data.iloc[i+1]['speed_fps'], num_points=120)
            if alt:
                interps_alt.append(alt)
        # Skip pure linear overview per request
        self.create_summary_report(data, interps, seg_reports, label=label)
        self.export_all_data(data, interps, label=label)
        return data, interps, seg_reports

    def analyze_all_trips(self, segments_to_plot: int | None = 0, generate_plots: bool = False):
        """Interpolate every trip_id present in the CSV and export per-trip CSV + summary.
        By default, skips PNG generation for speed; set generate_plots=True to also save figures.
        """
        if 'trip_id' not in self.df.columns:
            print("[ERROR] CSV has no 'trip_id' column.")
            return
        trip_ids = self.df['trip_id'].dropna().astype(str).unique().tolist()
        print(f"Found {len(trip_ids)} trips. Interpolating all…")
        done = 0
        for tid in trip_ids:
            try:
                self.analyze_trip_by_id(tid, segments_to_plot=segments_to_plot, generate_plots=generate_plots)
                done += 1
            except Exception as e:
                print(f"[WARN] Failed trip_id={tid}: {e}")
        print(f"Completed {done}/{len(trip_ids)} trips. Outputs in {self.output_dir}.")

# =================================== MAIN ================================== #
if __name__ == "__main__":
    print("="*70)
    print("  TRAIN TRAJECTORY INTERPOLATOR — lens envelopes, v can be < 0, t=0 per trip")
    print("="*70)
    set_plot_style()
    plt.ioff()

    parser = argparse.ArgumentParser()
    parser.add_argument('--trip-id', dest='trip_id', default=None, help='Analyze only this exact trip_id')
    parser.add_argument('--all-trips', dest='all_trips', action='store_true', help='Analyze all trips in the CSV (no plots by default)')
    parser.add_argument('--plots', dest='plots', action='store_true', help='When analyzing many trips, also generate PNG plots')
    parser.add_argument('--csv', dest='csv', default='4_k_line_data_with_trip_id.csv')
    args = parser.parse_args()

    ti = TrainTrajectoryInterpolator(
        csv_file=args.csv,
        output_dir='trajectory_analysis_output/Results',
        enable_global_minjerk=False
    )

    if args.all_trips:
        ti.analyze_all_trips(segments_to_plot=0, generate_plots=bool(args.plots))
    elif args.trip_id:
        ti.analyze_trip_by_id(args.trip_id, segments_to_plot=None)
    else:
        inbound_val, outbound_val = ti._guess_direction_values()
        print(f"Detected: inbound={inbound_val}, outbound={outbound_val}")
        if inbound_val is not None:
            ti.analyze_direction_full_trip(inbound_val, label_prefix="Inbound", segments_to_plot=None)
        else:
            print("[WARN] No inbound direction detected.")
        if outbound_val is not None:
            ti.analyze_direction_full_trip(outbound_val, label_prefix="Outbound", segments_to_plot=None)
        else:
            print("[WARN] No outbound direction detected.")

    print("\nDone. Check the 'overview' and 'individual_segments' folders.")