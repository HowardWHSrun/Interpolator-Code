import argparse
import os
from typing import List, Tuple

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import xml.etree.ElementTree as ET


def parse_gpx_points(gpx_path: str) -> Tuple[List[float], List[float]]:
    """Parse a GPX file and return latitude and longitude arrays.

    This is namespace-agnostic (supports GPX 1.0/1.1) by matching tag suffixes.
    """
    tree = ET.parse(gpx_path)
    root = tree.getroot()

    lats: List[float] = []
    lons: List[float] = []

    # Iterate all elements and pick track points (trkpt)
    for elem in root.iter():
        tag = elem.tag
        if isinstance(tag, str) and tag.endswith('trkpt'):
            lat_str = elem.get('lat')
            lon_str = elem.get('lon')
            if lat_str is None or lon_str is None:
                continue
            try:
                lat = float(lat_str)
                lon = float(lon_str)
                lats.append(lat)
                lons.append(lon)
            except ValueError:
                # Skip malformed values
                continue

    return lats, lons


def parse_gpx_lat_time(gpx_path: str) -> Tuple[List[pd.Timestamp], List[float]]:
    """Parse a GPX file and return arrays of timestamps and latitudes.

    This is namespace-agnostic (supports GPX 1.0/1.1) by matching tag suffixes.
    """
    tree = ET.parse(gpx_path)
    root = tree.getroot()

    times: List[pd.Timestamp] = []
    lats: List[float] = []

    for trkpt in root.iter():
        tag = getattr(trkpt, "tag", None)
        if not isinstance(tag, str) or not tag.endswith("trkpt"):
            continue
        lat_str = trkpt.get("lat")
        if lat_str is None:
            continue
        lat: float
        try:
            lat = float(lat_str)
        except ValueError:
            continue
        pt_time: pd.Timestamp = None  # type: ignore
        for child in trkpt:
            ctag = getattr(child, "tag", None)
            if isinstance(ctag, str) and ctag.endswith("time"):
                txt = child.text
                if txt is None:
                    continue
                ts = pd.to_datetime(txt, errors="coerce")
                if pd.notna(ts):
                    pt_time = ts  # type: ignore
                break
        if pt_time is not None:
            times.append(pt_time)
            lats.append(lat)

    return times, lats


def load_gtfs_realtime(csv_path: str) -> pd.DataFrame:
    """Load GTFS realtime vehicle CSV with columns including latitude/longitude."""
    df = pd.read_csv(csv_path)
    # Keep only valid lat/lon rows
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        raise ValueError("CSV must contain 'latitude' and 'longitude' columns")
    df = df.dropna(subset=['latitude', 'longitude']).copy()
    # Ensure numeric
    df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    df = df.dropna(subset=['latitude', 'longitude'])
    # Parse timestamp if present
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])
        df = df.sort_values('timestamp')
    return df


def plot_overlay(
    inbound_lats: List[float],
    inbound_lons: List[float],
    outbound_lats: List[float],
    outbound_lons: List[float],
    realtime_df: pd.DataFrame,
    output_png: str,
) -> None:
    plt.figure(figsize=(9, 9))
    ax = plt.gca()

    # Plot GPX tracks
    if outbound_lons and outbound_lats:
        ax.plot(
            outbound_lons,
            outbound_lats,
            color='darkorange',
            linewidth=1.6,
            label='GPX Outbound',
            alpha=0.9,
        )
        ax.scatter(outbound_lons[0], outbound_lats[0], color='darkorange', s=20, marker='o')
        ax.scatter(outbound_lons[-1], outbound_lats[-1], color='darkorange', s=20, marker='s')

    if inbound_lons and inbound_lats:
        ax.plot(
            inbound_lons,
            inbound_lats,
            color='purple',
            linewidth=1.6,
            label='GPX Inbound',
            alpha=0.9,
        )
        ax.scatter(inbound_lons[0], inbound_lats[0], color='purple', s=20, marker='o')
        ax.scatter(inbound_lons[-1], inbound_lats[-1], color='purple', s=20, marker='s')

    # Plot GTFS realtime track
    if not realtime_df.empty:
        ax.plot(
            realtime_df['longitude'].to_numpy(),
            realtime_df['latitude'].to_numpy(),
            color='steelblue',
            linewidth=1.2,
            alpha=0.7,
            label='GTFS Realtime (Vehicle 2134)'
        )

    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('GPX Tracks vs GTFS Realtime Vehicle Path')
    ax.legend(loc='best')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    ax.set_aspect('equal')

    # Tight layout and save
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved overlay plot to: {output_png}")


def plot_lat_time_overlay(
    inbound_times: List[pd.Timestamp],
    inbound_lats: List[float],
    outbound_times: List[pd.Timestamp],
    outbound_lats: List[float],
    realtime_df: pd.DataFrame,
    output_png: str,
) -> None:
    plt.figure(figsize=(11, 7))
    ax = plt.gca()

    # GPX outbound
    if outbound_times and outbound_lats:
        ax.plot(
            outbound_times,
            outbound_lats,
            color='darkorange',
            linewidth=1.6,
            label='GPX Outbound (latitude)',
            alpha=0.9,
        )
    # GPX inbound
    if inbound_times and inbound_lats:
        ax.plot(
            inbound_times,
            inbound_lats,
            color='purple',
            linewidth=1.6,
            label='GPX Inbound (latitude)',
            alpha=0.9,
        )

    # GTFS realtime latitude vs time
    if not realtime_df.empty and 'timestamp' in realtime_df.columns:
        ax.plot(
            realtime_df['timestamp'].to_numpy(),
            realtime_df['latitude'].to_numpy(),
            color='steelblue',
            linewidth=1.2,
            alpha=0.7,
            label='GTFS Realtime (latitude)'
        )

    ax.set_xlabel('Time')
    ax.set_ylabel('Latitude')
    ax.set_title('Latitude vs Time: GPX Inbound/Outbound vs GTFS Realtime')
    ax.legend(loc='best')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)

    # Time axis formatting
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png) or '.', exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved latitude-time plot to: {output_png}")


def plot_lat_time_overlay_grouped(
    inbound_times: List[pd.Timestamp],
    inbound_lats: List[float],
    outbound_times: List[pd.Timestamp],
    outbound_lats: List[float],
    realtime_df: pd.DataFrame,
    output_png: str,
    group_by: str,
    highlight_vehicle_id: str = None,
    highlight_trip_id: str = None,
) -> None:
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # GPX overlays for reference
    if outbound_times and outbound_lats:
        ax.plot(outbound_times, outbound_lats, color='darkorange', linewidth=1.2, alpha=0.9, label='GPX Outbound (lat)')
    if inbound_times and inbound_lats:
        ax.plot(inbound_times, inbound_lats, color='purple', linewidth=1.2, alpha=0.9, label='GPX Inbound (lat)')

    # Group GTFS by requested key
    key = 'trip_id' if group_by == 'trip' else 'vehicle_id'
    other_color = '#bbbbbb'
    other_alpha = 0.4
    other_lw = 0.9
    hi_color = 'steelblue'
    hi_alpha = 0.9
    hi_lw = 1.8

    plotted_other = False
    plotted_hi = False

    for group_value, g in realtime_df.groupby(key):
        g = g.sort_values('timestamp')
        times = g['timestamp'].to_numpy()
        lats = g['latitude'].to_numpy()

        is_highlight = False
        if highlight_trip_id is not None and key == 'trip_id' and str(group_value) == str(highlight_trip_id):
            is_highlight = True
        if highlight_vehicle_id is not None:
            if 'vehicle_id' in g.columns and (g['vehicle_id'].astype(str) == str(highlight_vehicle_id)).any():
                is_highlight = True

        if is_highlight:
            ax.plot(times, lats, color=hi_color, linewidth=hi_lw, alpha=hi_alpha, label=f'Highlighted {key}: {group_value}')
            plotted_hi = True
        else:
            ax.plot(times, lats, color=other_color, linewidth=other_lw, alpha=other_alpha)
            plotted_other = True

    if plotted_other:
        # Add a legend handle for other trips/vehicles
        ax.plot([], [], color=other_color, linewidth=other_lw, alpha=other_alpha, label=f'Other {key}s')

    ax.set_xlabel('Time')
    ax.set_ylabel('Latitude')
    ax.set_title(f'Latitude vs Time grouped by {key} (GTFS) with GPX reference')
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
    print(f"Saved grouped latitude-time plot to: {output_png}")


def main():
    parser = argparse.ArgumentParser(description='Overlay GPX inbound/outbound with GTFS realtime CSV.')
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_inbound = os.path.join(
        default_root,
        'GTFS Interpolator',
        'SFMTA K Line Detailed GPS Data Inbound 2025-08-18-131140_minus7h.gpx',
    )
    default_outbound = os.path.join(
        default_root,
        'GTFS Interpolator',
        'SFMTA K Line Detailed GPS Data Outbound 2025-08-18-121724_minus7h.gpx',
    )
    default_realtime = os.path.join(
        default_root,
        'GTFS Interpolator',
        'gtfs_realtime_vehicle_2134_minus3h.csv',
    )
    default_output = os.path.join(default_root, 'gpx_vs_gtfs_realtime_2134_overlay.png')

    parser.add_argument('--inbound-gpx', default=default_inbound)
    parser.add_argument('--outbound-gpx', default=default_outbound)
    parser.add_argument('--realtime-csv', default=default_realtime)
    parser.add_argument('--output', default=default_output)
    parser.add_argument('--mode', choices=['map', 'lat-time'], default='map', help='Plot mode: geographic map (lon vs lat) or latitude vs time')
    parser.add_argument('--vehicle-id', default=None, help='Filter GTFS realtime to a specific vehicle_id')
    parser.add_argument('--trip-id', default=None, help='Filter GTFS realtime to a specific trip_id')
    parser.add_argument('--group-by', choices=['none', 'trip', 'vehicle'], default='none', help='Group GTFS lines by trip or vehicle')
    parser.add_argument('--include-others', action='store_true', help='When grouping, include all trips/vehicles and highlight selected one(s)')

    args = parser.parse_args()
    realtime_df = load_gtfs_realtime(args.realtime_csv)
    # Optional filtering (skip when including others and grouping)
    if not args.include_others or args.group_by == 'none':
        if args.vehicle_id is not None and len(str(args.vehicle_id)) and 'vehicle_id' in realtime_df.columns:
            realtime_df = realtime_df[realtime_df['vehicle_id'].astype(str) == str(args.vehicle_id)]
        if args.trip_id is not None and len(str(args.trip_id)) and 'trip_id' in realtime_df.columns:
            realtime_df = realtime_df[realtime_df['trip_id'].astype(str) == str(args.trip_id)]

    if args.mode == 'lat-time':
        in_times, in_lats = parse_gpx_lat_time(args.inbound_gpx)
        out_times, out_lats = parse_gpx_lat_time(args.outbound_gpx)
        if args.group_by != 'none':
            plot_lat_time_overlay_grouped(
                in_times,
                in_lats,
                out_times,
                out_lats,
                realtime_df,
                args.output,
                group_by=args.group_by,
                highlight_vehicle_id=str(args.vehicle_id) if args.vehicle_id is not None else None,
                highlight_trip_id=str(args.trip_id) if args.trip_id is not None else None,
            )
        else:
            plot_lat_time_overlay(
                in_times,
                in_lats,
                out_times,
                out_lats,
                realtime_df,
                args.output,
            )
    else:
        inbound_lats, inbound_lons = parse_gpx_points(args.inbound_gpx)
        outbound_lats, outbound_lons = parse_gpx_points(args.outbound_gpx)
        plot_overlay(
            inbound_lats,
            inbound_lons,
            outbound_lats,
            outbound_lons,
            realtime_df,
            args.output,
        )


if __name__ == '__main__':
    main()




