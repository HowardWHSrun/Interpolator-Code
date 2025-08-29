import argparse
import os
from typing import Iterable, List, Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def _read_csv_drop_unnamed(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Drop unnamed index columns if present
    unnamed = [c for c in df.columns if isinstance(c, str) and c.startswith("Unnamed") or c == ""]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def load_phone_data(csv_path: str) -> pd.DataFrame:
    df = _read_csv_drop_unnamed(csv_path)
    if 'timestamp' not in df.columns or 'dist_ft' not in df.columns:
        raise ValueError("Phone CSV must contain 'timestamp' and 'dist_ft' columns")
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['dist_ft'] = pd.to_numeric(df['dist_ft'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'dist_ft']).sort_values('timestamp')
    return df


def load_gtfs_data(csv_path: str) -> pd.DataFrame:
    df = _read_csv_drop_unnamed(csv_path)
    required = {'timestamp', 'dist_ft'}
    if not required.issubset(df.columns):
        raise ValueError("GTFS CSV must contain 'timestamp' and 'dist_ft' columns")
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['dist_ft'] = pd.to_numeric(df['dist_ft'], errors='coerce')
    if 'vehicle_id' in df.columns:
        df['vehicle_id'] = df['vehicle_id'].astype(str)
    df = df.dropna(subset=['timestamp', 'dist_ft']).sort_values(['vehicle_id', 'timestamp']) if 'vehicle_id' in df.columns else df.dropna(subset=['timestamp', 'dist_ft']).sort_values('timestamp')
    return df


def apply_phone_offsets(df: pd.DataFrame, distance_offset_ft: float, time_shift_seconds: float) -> pd.DataFrame:
    adjusted = df.copy()
    if time_shift_seconds:
        adjusted['timestamp'] = adjusted['timestamp'] + pd.to_timedelta(time_shift_seconds, unit='s')
    if distance_offset_ft:
        adjusted['dist_ft'] = adjusted['dist_ft'] + float(distance_offset_ft)
    return adjusted.sort_values('timestamp')


def plot_distance_time_overlay(
    phone_df: pd.DataFrame,
    gtfs_df: pd.DataFrame,
    output_png: str,
    title: str,
    highlight_vehicle_ids: Optional[Iterable[str]] = None,
    show_others: bool = True,
    phone_label_suffix: str = "",
) -> None:
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # Style for GTFS
    other_color = '#bbbbbb'
    other_alpha = 0.5
    other_lw = 1.0
    highlight_colors = [
        'steelblue',
        'seagreen',
        'darkorange',
        'indianred',
        'mediumpurple',
    ]

    highlight_map = {}
    if highlight_vehicle_ids is not None:
        for i, vid in enumerate(highlight_vehicle_ids):
            highlight_map[str(vid)] = highlight_colors[i % len(highlight_colors)]

    # Plot GTFS data grouped by vehicle (if available)
    if 'vehicle_id' in gtfs_df.columns:
        plotted_other = False
        # Ensure string comparison
        gtfs_df = gtfs_df.copy()
        gtfs_df['vehicle_id'] = gtfs_df['vehicle_id'].astype(str)
        for vid, g in gtfs_df.groupby('vehicle_id'):
            g = g.sort_values('timestamp')
            times = g['timestamp'].to_numpy()
            dists = g['dist_ft'].to_numpy()
            if highlight_vehicle_ids and vid in highlight_map:
                ax.plot(times, dists, color=highlight_map[vid], linewidth=1.8, alpha=0.9, label=f'GTFS vehicle {vid}')
            else:
                if show_others:
                    ax.plot(times, dists, color=other_color, linewidth=other_lw, alpha=other_alpha)
                    plotted_other = True
        if show_others and plotted_other:
            ax.plot([], [], color=other_color, linewidth=other_lw, alpha=other_alpha, label='Other vehicles')
    else:
        # No vehicle grouping; plot all as one series
        ax.plot(gtfs_df['timestamp'].to_numpy(), gtfs_df['dist_ft'].to_numpy(), color='steelblue', linewidth=1.4, alpha=0.8, label='GTFS')

    # Plot phone data
    phone_label = 'Phone (Gio)'
    if phone_label_suffix:
        phone_label = f'{phone_label} {phone_label_suffix}'
    ax.plot(phone_df['timestamp'].to_numpy(), phone_df['dist_ft'].to_numpy(), color='black', linewidth=2.0, alpha=0.9, label=phone_label)

    ax.set_xlabel('Time')
    ax.set_ylabel('Distance along route (feet)')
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
    print(f"Saved overlay to: {output_png}")


def main():
    parser = argparse.ArgumentParser(description='Plot Gio phone distance vs time over GTFS, with direction-specific shifts.')
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.join(default_root, "Gio's Data")

    parser.add_argument('--phone-inbound', default=os.path.join(default_dir, 'k_line_inbound_gps_data_with_dists.csv'))
    parser.add_argument('--phone-outbound', default=os.path.join(default_dir, 'k_line_outbound_gps_data_with_dists.csv'))
    parser.add_argument('--gtfs', default=os.path.join(default_dir, 'gtfs_data_pt_with_dists.csv'))

    parser.add_argument('--outbound-dist-ft', type=float, default=-120.0, help='Distance offset to apply to phone outbound (feet)')
    parser.add_argument('--outbound-time-s', type=float, default=20.0, help='Time shift to apply to phone outbound (seconds, + shifts forward)')
    parser.add_argument('--inbound-dist-ft', type=float, default=45.0, help='Distance offset to apply to phone inbound (feet)')
    parser.add_argument('--inbound-time-s', type=float, default=18.0, help='Time shift to apply to phone inbound (seconds, + shifts forward)')

    parser.add_argument('--highlight-vehicles', default='2072,2134', help='Comma-separated vehicle_ids to highlight')
    parser.add_argument('--include-others', action='store_true', help='Include other vehicles in light gray')

    parser.add_argument('--outbound-output', default=os.path.join(default_root, 'gio_distance_time_outbound.png'))
    parser.add_argument('--inbound-output', default=os.path.join(default_root, 'gio_distance_time_inbound.png'))

    args = parser.parse_args()

    phone_in = load_phone_data(args.phone_inbound)
    phone_out = load_phone_data(args.phone_outbound)
    gtfs = load_gtfs_data(args.gtfs)

    # Prepare highlight list
    hl_list: Optional[List[str]] = None
    if args.highlight_vehicles:
        hl_list = [v.strip() for v in args.highlight_vehicles.split(',') if v.strip()]

    # Apply shifts to phone data only (align Gio to GTFS reference)
    phone_out_adj = apply_phone_offsets(phone_out, args.outbound_dist_ft, args.outbound_time_s)
    phone_in_adj = apply_phone_offsets(phone_in, args.inbound_dist_ft, args.inbound_time_s)

    # Outbound plot
    out_suffix = f"(shift {args.outbound_dist_ft:+.0f} ft, {args.outbound_time_s:+.0f} s)"
    plot_distance_time_overlay(
        phone_df=phone_out_adj,
        gtfs_df=gtfs,
        output_png=args.outbound_output,
        title='Outbound: Distance vs Time (Gio phone adjusted) vs GTFS',
        highlight_vehicle_ids=hl_list,
        show_others=args.include_others,
        phone_label_suffix=out_suffix,
    )

    # Inbound plot
    in_suffix = f"(shift {args.inbound_dist_ft:+.0f} ft, {args.inbound_time_s:+.0f} s)"
    plot_distance_time_overlay(
        phone_df=phone_in_adj,
        gtfs_df=gtfs,
        output_png=args.inbound_output,
        title='Inbound: Distance vs Time (Gio phone adjusted) vs GTFS',
        highlight_vehicle_ids=hl_list,
        show_others=args.include_others,
        phone_label_suffix=in_suffix,
    )


if __name__ == '__main__':
    main()





