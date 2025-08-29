import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


@st.cache_data(show_spinner=False)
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
    background_max_points: int = 40000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def _dir_ok(g: pd.DataFrame) -> bool:
        if direction_filter is None or 'direction' not in g.columns:
            return True
        vals = g['direction'].dropna().astype(str).str.lower()
        if vals.empty:
            return False
        return vals.value_counts().idxmax() == direction_filter.lower()

    selected: List[pd.DataFrame] = [g for g in trips.values() if _dir_ok(g) and not g.empty]
    if not selected:
        raise ValueError('No trips available to build baseline for the selected subset')

    max_t = min(max(float(g['t_rel_s'].iloc[-1]) for g in selected), max_time_mins * 60.0)
    grid = np.arange(0.0, max_t + 1e-9, float(freq_s))

    resampled: List[np.ndarray] = []
    bg_t_list: List[np.ndarray] = []
    bg_d_list: List[np.ndarray] = []
    for g in selected:
        t = g['t_rel_s'].to_numpy(dtype=float)
        d = g['d_rel_ft'].to_numpy(dtype=float)
        m = t <= grid[-1]
        t = t[m]
        d = d[m]
        if t.size < 2:
            continue
        resampled.append(np.interp(grid, t, d, left=d[0], right=np.nan))
        bg_t_list.append(t)
        bg_d_list.append(d)

    mat = np.vstack(resampled)
    median = np.nanmedian(mat, axis=0)
    q10 = np.nanpercentile(mat, 10, axis=0)
    q90 = np.nanpercentile(mat, 90, axis=0)

    if bg_t_list:
        bt = np.concatenate(bg_t_list)
        bd = np.concatenate(bg_d_list)
        if bt.size > background_max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(np.arange(bt.size), size=background_max_points, replace=False)
            bt = bt[idx]
            bd = bd[idx]
    else:
        bt = np.array([], dtype=float)
        bd = np.array([], dtype=float)

    return grid, median, q10, q90, bt, bd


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
) -> Tuple[float, float]:
    best_rmse = float('inf')
    best_delta = 0.0
    best_shift = 0.0
    if obs_t.size < 2:
        return best_delta, best_shift
    for s in np.arange(-abs(shift_range_s), abs(shift_range_s) + 1e-9, max(1, abs(shift_step_s))):
        yb = np.interp(obs_t + s, baseline_t, baseline_y, left=np.nan, right=np.nan)
        m = ~np.isnan(yb)
        if m.sum() < 3:
            continue
        resid = obs_y[m] - yb[m]
        delta = float(np.median(resid))
        err = obs_y[m] - (yb[m] + delta)
        rmse = float(np.sqrt(np.mean(err * err)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_delta = delta
            best_shift = float(s)
    return best_delta, best_shift


def make_figure(
    baseline_t: np.ndarray,
    baseline_y: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
    bt: np.ndarray,
    bd: np.ndarray,
    trip_t: np.ndarray,
    trip_d: np.ndarray,
    delta: float,
    shift_s: float,
    cap_min: Optional[float] = None,
) -> go.Figure:
    # Cap
    if cap_min is not None:
        cap_s = float(cap_min) * 60.0
        m_b = baseline_t <= cap_s
        baseline_t, baseline_y, q10, q90 = baseline_t[m_b], baseline_y[m_b], q10[m_b], q90[m_b]
        m_bt = bt <= cap_s
        bt, bd = bt[m_bt], bd[m_bt]
        m_trip = trip_t <= cap_s
        trip_t, trip_d = trip_t[m_trip], trip_d[m_trip]

    t_min = baseline_t / 60.0
    t_fit = (baseline_t + shift_s) / 60.0

    fig = go.Figure()
    # Background points
    if bt.size and bd.size:
        fig.add_trace(go.Scatter(
            x=bt / 60.0,
            y=bd,
            mode='markers',
            name='All trips (points)',
            marker=dict(size=3, color='gray', opacity=0.2),
            showlegend=True,
        ))
    # Band (plot lower first then upper with fill)
    fig.add_trace(go.Scatter(x=t_min, y=q10, line=dict(color='rgba(0,0,0,0)'), name='10th', showlegend=False))
    fig.add_trace(go.Scatter(x=t_min, y=q90, line=dict(color='rgba(0,0,0,0)'), fill='tonexty', fillcolor='rgba(207,226,255,0.6)', name='10–90% band'))
    # Baseline median
    fig.add_trace(go.Scatter(x=t_min, y=baseline_y, mode='lines', name='Median baseline', line=dict(color='navy', width=2)))
    # Fitted baseline
    fig.add_trace(go.Scatter(x=t_fit, y=baseline_y + delta, mode='lines', name=f'Fitted baseline (Δt={shift_s:.0f}s, Δd={delta:.0f}ft)',
                             line=dict(color='navy', width=3)))
    # Selected trip points
    fig.add_trace(
        go.Scatter(
            x=trip_t / 60.0,
            y=trip_d,
            mode='markers',
            name='Selected trip (points)',
            marker=dict(
                size=9,
                color='crimson',
                opacity=0.95,
                line=dict(width=0.6, color='white'),
                symbol='circle'
            ),
        )
    )

    fig.update_layout(
        xaxis_title='Time since start (minutes)',
        yaxis_title='Distance from start (feet)',
        template='plotly_white',
        paper_bgcolor='white',
        plot_bgcolor='white',
        legend=dict(orientation='h', y=-0.2),
        margin=dict(l=40, r=20, t=10, b=60),
    )
    if cap_min is not None:
        fig.update_xaxes(range=[0, float(cap_min)])
    return fig


def main():
    st.set_page_config(page_title='K-Line Baseline vs Trip', layout='wide')
    st.title('K-Line Baseline vs Selected Trip')
    # Force light background via CSS (in case global theme is dark)
    st.markdown(
        """
        <style>
        .stApp { background-color: #ffffff; color: #000000; }
        .stSidebar { background-color: #f7f9fc; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    default_root = os.path.dirname(os.path.abspath(__file__))
    default_csv = os.path.join(default_root, '4_k_line_data_with_trip_id_clean.csv')

    with st.sidebar:
        st.header('Data and Options')
        csv_path = st.text_input('K-line CSV', value=default_csv)
        cap_min = st.number_input('Cap plot at (minutes)', min_value=1.0, max_value=120.0, value=43.0, step=1.0)
        optimize_shift = st.checkbox('Optimize time shift', value=True)
        shift_range = st.slider('Shift range (seconds)', min_value=0, max_value=180, value=90, step=5)
        shift_step = st.slider('Shift step (seconds)', min_value=1, max_value=10, value=1, step=1)
        bg_pts = st.number_input('Max background points', min_value=1000, max_value=100000, value=40000, step=1000)

    df = load_kline(csv_path)
    trips = trips_to_rel(df)

    sizes = df.groupby('trip_id').size().sort_values(ascending=False)
    options = [str(t) for t in sizes.index]
    if not options:
        st.warning('No trips found in the dataset.')
        st.stop()
    trip_id = st.selectbox('Select trip_id', options=options, index=0, help='Trip to compare against baseline')

    # Determine direction for selected trip
    direction = None
    if 'direction' in df.columns:
        gdir = df[df['trip_id'] == trip_id]['direction'].dropna().astype(str).str.lower()
        if not gdir.empty:
            direction = gdir.value_counts().idxmax()

    # Build baseline from same direction
    baseline_t, baseline_y, q10, q90, bt, bd = build_baseline(
        trips, freq_s=1, max_time_mins=60.0, direction_filter=direction, background_max_points=int(bg_pts)
    )

    trip = trips[trip_id]
    t = trip['t_rel_s'].to_numpy(dtype=float)
    d = trip['d_rel_ft'].to_numpy(dtype=float)

    # Fit baseline to selected trip
    if optimize_shift:
        delta, shift_s = fit_intercept_and_shift(baseline_t, baseline_y, t, d, shift_range_s=int(shift_range), shift_step_s=int(shift_step))
    else:
        delta = robust_intercept(baseline_t, baseline_y, t, d)
        shift_s = 0.0

    st.caption(f"Direction: {direction or 'unknown'} · Δt={shift_s:.0f}s · Δd={delta:.0f} ft")
    fig = make_figure(baseline_t, baseline_y, q10, q90, bt, bd, t, d, delta, shift_s, cap_min=cap_min)
    st.plotly_chart(fig, use_container_width=True)

    # Optional CSV export
    out_df = pd.DataFrame({
        't_min': baseline_t / 60.0,
        'median_baseline_ft': baseline_y,
        'band_p10_ft': q10,
        'band_p90_ft': q90,
        'fitted_t_min': (baseline_t + shift_s) / 60.0,
        'fitted_baseline_ft': baseline_y + delta,
    })
    st.download_button('Download fitted baseline CSV', data=out_df.to_csv(index=False), file_name=f'fitted_baseline_{trip_id}.csv', mime='text/csv')


if __name__ == '__main__':
    main()


