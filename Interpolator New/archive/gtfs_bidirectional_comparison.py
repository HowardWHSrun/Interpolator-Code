import argparse
import os
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

# Import our smart analysis functions
from gtfs_smart_analysis import (
    load_and_clean_gtfs, 
    detect_transit_phases, 
    estimate_distance_from_phases,
    TransitPhase
)
import aggregate_overview as base


@dataclass
class DirectionData:
    name: str
    gtfs_times: np.ndarray
    gtfs_distances: np.ndarray
    baseline_times: Optional[np.ndarray]
    baseline_distances: Optional[np.ndarray]
    phases: List
    color: str


def load_baseline_for_direction(vehicles_csv: str, direction: str, **kwargs) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load baseline data for a specific direction"""
    try:
        print(f"Loading baseline for {direction}...")
        vdf = base.load_vehicle_data(vehicles_csv)
        rel = base.compute_relative(vdf, direction_filter=direction)
        
        if len(rel) < 100:  # Not enough data
            print(f"  Warning: Only {len(rel)} samples for {direction} direction")
            return None, None
        
        # Apply filtering
        rel = base.filter_rel_data(
            rel,
            drop_stopped=kwargs.get('drop_stopped', True),
            min_speed=kwargs.get('min_speed', 1.0),
            enforce_monotonic=kwargs.get('enforce_monotonic', True),
            monotonic_tolerance_m=kwargs.get('monotonic_tolerance_ft', 33),
        )
        
        if len(rel) < 50:
            print(f"  Warning: Only {len(rel)} samples after filtering for {direction}")
            return None, None
        
        # Aggregate
        agg = base.aggregate_over_time(
            rel,
            time_bin_s=kwargs.get('time_bin_s', 1),
            min_samples=kwargs.get('min_samples', 5),  # Lower threshold
            trim_quantile=kwargs.get('trim_quantile', 0.02),
        )
        
        if len(agg) < 10:
            print(f"  Warning: Only {len(agg)} time bins for {direction}")
            return None, None
        
        # Apply smoothing
        t_min, _, mean_sm, _ = base.apply_smoothing(
            agg,
            method=kwargs.get('smooth', 'loess'),
            loess_frac=kwargs.get('loess_frac', 0.3),  # More aggressive smoothing
            moving_window_s=kwargs.get('smooth_window_s', 60),
        )
        
        print(f"  {direction} baseline: {len(t_min)} points, max distance: {mean_sm.max():.0f} ft")
        return t_min, mean_sm
        
    except Exception as e:
        print(f"  Error loading {direction} baseline: {e}")
        return None, None


def estimate_distance_simple(df: pd.DataFrame, window_size: int = 51,
                             acc_col: str = 'ax_clean', zupt_at_col: str = 'aT_clean',
                             zupt_threshold: float = 0.08, zupt_min_duration_s: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate distance by smoothing forward acceleration and integrating with simple ZUPT."""
    times = df['t_rel_s'].to_numpy(dtype=float)
    if acc_col in df.columns:
        acc = pd.to_numeric(df[acc_col], errors='coerce').fillna(0).to_numpy(dtype=float)
    else:
        acc = np.zeros_like(times)

    # Ensure odd window and within bounds
    win = max(5, window_size)
    if win % 2 == 0:
        win += 1
    win = min(win, len(acc) if len(acc) % 2 == 1 else max(5, len(acc) - 1))
    acc_smooth = signal.savgol_filter(acc, window_length=win, polyorder=2, mode='interp') if len(acc) >= 5 else acc

    # Integrate to speed and distance
    dt = np.diff(times, prepend=times[0])
    speed = np.zeros_like(acc_smooth)
    for i in range(1, len(acc_smooth)):
        speed[i] = max(0.0, speed[i-1] + acc_smooth[i] * dt[i])
        # light damping when near-zero acceleration
        if abs(acc_smooth[i]) < 0.05:
            speed[i] *= 0.999

    # Simple ZUPT: zero speed during sustained low total acceleration windows
    if zupt_at_col in df.columns:
        aT = pd.to_numeric(df[zupt_at_col], errors='coerce').fillna(0).to_numpy(dtype=float)
        stopped = aT < float(zupt_threshold)
        start = None
        for i, s in enumerate(stopped):
            if s and start is None:
                start = i
            if (not s or i == len(stopped) - 1) and start is not None:
                end = i if not s else i
                if times[end] - times[start] >= zupt_min_duration_s:
                    speed[start:end+1] = 0.0
                start = None

    distance_m = np.cumsum(speed * dt)
    distance_ft = distance_m * 3.28084
    return times, distance_ft


def analyze_gtfs_file(gtfs_csv: str, direction_name: str, color: str, vehicles_csv: str, use_phases: bool = False, **kwargs) -> DirectionData:
    """Analyze a single GTFS file"""
    print(f"\nAnalyzing {direction_name} GTFS data...")
    
    # Load and analyze GTFS
    gtfs_df = load_and_clean_gtfs(gtfs_csv)
    if use_phases:
        phases = detect_transit_phases(gtfs_df, window_size=kwargs.get('window_size', 100))
        gtfs_times, gtfs_distances = estimate_distance_from_phases(phases)
    else:
        phases = []
        gtfs_times, gtfs_distances = estimate_distance_simple(gtfs_df)
    
    print(f"  GTFS {direction_name}: {gtfs_distances.max():.0f} feet, {gtfs_times.max()/60:.1f} min")
    
    # Load baseline
    baseline_times, baseline_distances = load_baseline_for_direction(
        vehicles_csv, direction_name.lower(), **kwargs
    )
    
    return DirectionData(
        name=direction_name,
        gtfs_times=gtfs_times,
        gtfs_distances=gtfs_distances,
        baseline_times=baseline_times,
        baseline_distances=baseline_distances,
        phases=phases,
        color=color
    )


def create_bidirectional_comparison_plot(
    inbound_data: DirectionData,
    outbound_data: DirectionData,
    output_path: str,
    simple: bool = False
) -> None:
    """Create bidirectional comparison plot. If simple=True, make a single overlay plot without phases."""
    if simple:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        # Plot GTFS data
        ax.plot(inbound_data.gtfs_times / 60.0, inbound_data.gtfs_distances, 
                color=inbound_data.color, linewidth=2, alpha=0.85,
                label=f'GTFS {inbound_data.name} ({inbound_data.gtfs_distances.max():.0f} ft)')
        ax.plot(outbound_data.gtfs_times / 60.0, outbound_data.gtfs_distances, 
                color=outbound_data.color, linewidth=2, alpha=0.85,
                label=f'GTFS {outbound_data.name} ({outbound_data.gtfs_distances.max():.0f} ft)')
        # Baselines if available
        if inbound_data.baseline_times is not None:
            ax.plot(inbound_data.baseline_times, inbound_data.baseline_distances, 
                    color=inbound_data.color, linewidth=2.5, linestyle='--', alpha=0.9,
                    label=f'Baseline {inbound_data.name} ({inbound_data.baseline_distances.max():.0f} ft)')
        if outbound_data.baseline_times is not None:
            ax.plot(outbound_data.baseline_times, outbound_data.baseline_distances, 
                    color=outbound_data.color, linewidth=2.5, linestyle='--', alpha=0.9,
                    label=f'Baseline {outbound_data.name} ({outbound_data.baseline_distances.max():.0f} ft)')
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Distance (feet)')
        ax.set_title('GTFS Distance vs Baseline (Inbound & Outbound)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved bidirectional comparison: {output_path}")
        return

    # Full plot with phases and summary
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    # Top left: Distance vs Time comparison
    ax1 = axes[0, 0]
    ax1.plot(inbound_data.gtfs_times / 60.0, inbound_data.gtfs_distances, 
             color=inbound_data.color, linewidth=2, alpha=0.8,
             label=f'GTFS {inbound_data.name} ({inbound_data.gtfs_distances.max():.0f} ft)')
    ax1.plot(outbound_data.gtfs_times / 60.0, outbound_data.gtfs_distances, 
             color=outbound_data.color, linewidth=2, alpha=0.8,
             label=f'GTFS {outbound_data.name} ({outbound_data.gtfs_distances.max():.0f} ft)')
    if inbound_data.baseline_times is not None:
        ax1.plot(inbound_data.baseline_times, inbound_data.baseline_distances, 
                color=inbound_data.color, linewidth=2.5, linestyle='--', alpha=0.9,
                label=f'Baseline {inbound_data.name} ({inbound_data.baseline_distances.max():.0f} ft)')
    if outbound_data.baseline_times is not None:
        ax1.plot(outbound_data.baseline_times, outbound_data.baseline_distances, 
                color=outbound_data.color, linewidth=2.5, linestyle='--', alpha=0.9,
                label=f'Baseline {outbound_data.name} ({outbound_data.baseline_distances.max():.0f} ft)')
    ax1.set_xlabel('Time (minutes)')
    ax1.set_ylabel('Distance (feet)')
    ax1.set_title('Distance vs Time: GTFS vs Baseline Comparison')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # Top right: Phase analysis for inbound
    ax2 = axes[0, 1]
    plot_phase_analysis(ax2, inbound_data, f'{inbound_data.name} Transit Phases')
    # Bottom left: Phase analysis for outbound  
    ax3 = axes[1, 0]
    plot_phase_analysis(ax3, outbound_data, f'{outbound_data.name} Transit Phases')
    # Bottom right: Summary statistics
    ax4 = axes[1, 1]
    create_summary_table(ax4, inbound_data, outbound_data)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved bidirectional comparison: {output_path}")


def plot_phase_analysis(ax, direction_data: DirectionData, title: str):
    """Plot phase analysis for one direction"""
    
    phase_colors = {
        TransitPhase.STOPPED: 'red',
        TransitPhase.ACCELERATING: 'green', 
        TransitPhase.CRUISING: 'blue',
        TransitPhase.BRAKING: 'orange'
    }
    
    y_pos = 0.5
    legend_added = set()
    
    for phase in direction_data.phases:
        label = phase.phase.value if phase.phase not in legend_added else ""
        if label:
            legend_added.add(phase.phase)
            
        ax.barh(y_pos, phase.duration, 
               left=phase.start_time / 60.0,
               height=0.3,
               color=phase_colors[phase.phase],
               alpha=0.7,
               label=label)
    
    ax.set_xlabel('Time (minutes)')
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def create_summary_table(ax, inbound_data: DirectionData, outbound_data: DirectionData):
    """Create summary statistics table"""
    
    ax.axis('off')
    
    # Prepare data
    summary_data = []
    
    # GTFS data
    summary_data.append(['', 'Inbound', 'Outbound'])
    summary_data.append(['GTFS Duration (min)', 
                        f'{inbound_data.gtfs_times.max()/60:.1f}',
                        f'{outbound_data.gtfs_times.max()/60:.1f}'])
    summary_data.append(['GTFS Distance (ft)', 
                        f'{inbound_data.gtfs_distances.max():.0f}',
                        f'{outbound_data.gtfs_distances.max():.0f}'])
    summary_data.append(['GTFS Distance (miles)', 
                        f'{inbound_data.gtfs_distances.max()/5280:.1f}',
                        f'{outbound_data.gtfs_distances.max()/5280:.1f}'])
    
    # Baseline data
    inbound_baseline_dist = inbound_data.baseline_distances.max() if inbound_data.baseline_distances is not None else 0
    outbound_baseline_dist = outbound_data.baseline_distances.max() if outbound_data.baseline_distances is not None else 0
    
    summary_data.append(['Baseline Distance (ft)', 
                        f'{inbound_baseline_dist:.0f}' if inbound_baseline_dist > 0 else 'N/A',
                        f'{outbound_baseline_dist:.0f}' if outbound_baseline_dist > 0 else 'N/A'])
    
    # Ratios
    inbound_ratio = inbound_data.gtfs_distances.max() / inbound_baseline_dist if inbound_baseline_dist > 0 else 0
    outbound_ratio = outbound_data.gtfs_distances.max() / outbound_baseline_dist if outbound_baseline_dist > 0 else 0
    
    summary_data.append(['GTFS/Baseline Ratio', 
                        f'{inbound_ratio:.2f}' if inbound_ratio > 0 else 'N/A',
                        f'{outbound_ratio:.2f}' if outbound_ratio > 0 else 'N/A'])
    
    # Phase counts
    for phase_type in TransitPhase:
        inbound_count = sum(1 for p in inbound_data.phases if p.phase == phase_type)
        outbound_count = sum(1 for p in outbound_data.phases if p.phase == phase_type)
        summary_data.append([f'{phase_type.value.capitalize()} Phases', 
                           f'{inbound_count}', f'{outbound_count}'])
    
    # Create table
    table = ax.table(cellText=summary_data[1:], 
                    colLabels=summary_data[0],
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(len(summary_data[0])):
        table[(0, i)].set_facecolor('#E6E6FA')
        table[(0, i)].set_text_props(weight='bold')
    
    ax.set_title('Summary Statistics', fontweight='bold', pad=20)


def main():
    parser = argparse.ArgumentParser(description="Bidirectional GTFS vs Baseline comparison")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    
    parser.add_argument("--inbound-csv", required=True, help="Inbound GTFS CSV")
    parser.add_argument("--outbound-csv", required=True, help="Outbound GTFS CSV")
    parser.add_argument("--vehicles-csv", 
                       default=default_clean)
    parser.add_argument("--output-dir", default=default_root)
    parser.add_argument("--window-size", type=int, default=100)
    
    # Baseline parameters
    parser.add_argument("--time-bin-s", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol"], default="loess")
    parser.add_argument("--loess-frac", type=float, default=0.3)
    parser.add_argument("--drop-stopped", action="store_true", default=True)
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--enforce-monotonic", action="store_true", default=True)
    parser.add_argument("--monotonic-tolerance-ft", type=float, default=33)
    
    parser.add_argument("--no-phases", action="store_true", help="Disable transit phase detection and produce a single overlay plot")

    args = parser.parse_args()
    
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Analyze both directions
    inbound_data = analyze_gtfs_file(
        args.inbound_csv, "Inbound", "purple", args.vehicles_csv, use_phases=(not args.no_phases), **vars(args)
    )
    
    outbound_data = analyze_gtfs_file(
        args.outbound_csv, "Outbound", "darkorange", args.vehicles_csv, use_phases=(not args.no_phases), **vars(args)
    )
    
    # Create comparison plot
    plot_path = os.path.join(output_dir, "gtfs_bidirectional_comparison.png")
    create_bidirectional_comparison_plot(inbound_data, outbound_data, plot_path, simple=args.no_phases)
    
    # Save detailed summary
    summary_path = os.path.join(output_dir, "bidirectional_summary.txt")
    with open(summary_path, "w") as f:
        f.write("GTFS Bidirectional Analysis Summary\n")
        f.write("=" * 40 + "\n\n")
        
        for direction_data in [inbound_data, outbound_data]:
            f.write(f"{direction_data.name} Analysis:\n")
            f.write(f"  GTFS Duration: {direction_data.gtfs_times.max()/60:.1f} minutes\n")
            f.write(f"  GTFS Distance: {direction_data.gtfs_distances.max():.0f} feet ({direction_data.gtfs_distances.max()/5280:.2f} miles)\n")
            
            if direction_data.baseline_distances is not None:
                f.write(f"  Baseline Distance: {direction_data.baseline_distances.max():.0f} feet\n")
                ratio = direction_data.gtfs_distances.max() / direction_data.baseline_distances.max()
                f.write(f"  GTFS/Baseline Ratio: {ratio:.2f}\n")
            else:
                f.write(f"  Baseline: No data available\n")
            if direction_data.phases:
                f.write(f"  Transit Phases:\n")
                for phase_type in TransitPhase:
                    count = sum(1 for p in direction_data.phases if p.phase == phase_type)
                    total_time = sum(p.duration for p in direction_data.phases if p.phase == phase_type)
                    f.write(f"    {phase_type.value}: {count} segments, {total_time:.1f}s\n")
            f.write("\n")
    
    print(f"\nBidirectional Analysis Complete!")
    print(f"Inbound:  {inbound_data.gtfs_distances.max():.0f} ft ({inbound_data.gtfs_distances.max()/5280:.1f} mi)")
    print(f"Outbound: {outbound_data.gtfs_distances.max():.0f} ft ({outbound_data.gtfs_distances.max()/5280:.1f} mi)")
    print(f"Saved: {plot_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

