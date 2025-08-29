import argparse
import os
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

# Import our smart analysis functions
from gtfs_smart_analysis import (
    parse_gtfs_time,
    TransitPhase,
    PhaseSegment,
    detect_transit_phases,
    estimate_distance_from_phases
)
import aggregate_overview as base


def load_gtfs_data(csv_path: str) -> pd.DataFrame:
    """Load and clean GTFS acceleration data for movement analysis"""
    print(f"Loading GTFS data: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Parse timestamps
    df['timestamp'] = df['time'].apply(parse_gtfs_time)
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp')
    
    # Convert accelerations to numeric and clean
    accel_cols = ['ax (m/s^2)', 'ay (m/s^2)', 'az (m/s^2)', 'aT (m/s^2)']
    for col in accel_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Calculate relative time in seconds
    t0 = df['timestamp'].iloc[0]
    df['t_rel_s'] = (df['timestamp'] - t0).dt.total_seconds()
    
    # Clean extreme values (sensor noise)
    df['aT_clean'] = np.clip(df['aT (m/s^2)'], 0, 5)
    df['ax_clean'] = np.clip(df['ax (m/s^2)'], -3, 3)
    
    print(f"Loaded {len(df)} samples over {df['t_rel_s'].max():.1f} seconds ({df['t_rel_s'].max()/60:.1f} minutes)")
    return df


def estimate_speed_profile(df: pd.DataFrame, phases: List[PhaseSegment]) -> np.ndarray:
    """Estimate speed profile based on transit phases"""
    
    # Create speed array matching the original data points
    speeds = np.zeros(len(df))
    times = df['t_rel_s'].to_numpy()
    
    # Realistic transit speeds (feet per second)
    CRUISE_SPEED_FPS = 30  # ~20 mph
    ACCEL_SPEED_FPS = 20   # ~14 mph during acceleration
    
    for phase in phases:
        # Find data points within this phase
        mask = (times >= phase.start_time) & (times <= phase.end_time)
        phase_indices = np.where(mask)[0]
        
        if len(phase_indices) == 0:
            continue
            
        if phase.phase == TransitPhase.STOPPED:
            speeds[phase_indices] = 0
            
        elif phase.phase == TransitPhase.ACCELERATING:
            # Gradual speed increase
            n_points = len(phase_indices)
            phase_speeds = np.linspace(0, ACCEL_SPEED_FPS, n_points)
            speeds[phase_indices] = phase_speeds
            
        elif phase.phase == TransitPhase.CRUISING:
            speeds[phase_indices] = CRUISE_SPEED_FPS
            
        elif phase.phase == TransitPhase.BRAKING:
            # Gradual speed decrease
            n_points = len(phase_indices)
            phase_speeds = np.linspace(CRUISE_SPEED_FPS, 0, n_points)
            speeds[phase_indices] = phase_speeds
    
    return speeds


def load_approximation_data(vehicles_csv: str, direction: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load the aggregated approximation data for comparison"""
    try:
        print(f"Loading approximation data for {direction}...")
        vdf = base.load_vehicle_data(vehicles_csv)
        
        # Filter to direction first
        if direction and "direction" in vdf.columns:
            vdf_dir = vdf[vdf["direction"].str.lower() == direction.lower()].copy()
        else:
            vdf_dir = vdf.copy()
        
        print(f"  Raw {direction} rows: {len(vdf_dir)}")
        
        if len(vdf_dir) < 100:
            print(f"  Warning: Only {len(vdf_dir)} rows for {direction} direction")
            return None, None
        
        # Use proper trip-based relative approach for both directions
        print(f"  Using trip-based relative approach for {direction}...")
        rel = base.compute_relative(vdf_dir, direction_filter=None)  # Already filtered by direction
        print(f"  Relative {direction} samples: {len(rel)}")
        
        if len(rel) < 100:
            print(f"  Warning: Only {len(rel)} relative samples for {direction}")
            return None, None
        
        # Apply lenient filtering for both directions
        if direction.lower() == "inbound":
            # More lenient filtering for inbound
            rel = base.filter_rel_data(
                rel,
                drop_stopped=False,
                min_speed=None,
                enforce_monotonic=False,
                monotonic_tolerance_m=200,
            )
        else:
            # Normal filtering for outbound
            rel = base.filter_rel_data(
                rel,
                drop_stopped=True,
                min_speed=1.0,
                enforce_monotonic=True,
                monotonic_tolerance_m=33,
            )
        
        print(f"  After filtering {direction}: {len(rel)} samples")
        
        if len(rel) < 50:
            print(f"  Warning: Only {len(rel)} samples after filtering for {direction}")
            return None, None
        
        # Aggregate with appropriate settings
        if direction.lower() == "inbound":
            agg = base.aggregate_over_time(
                rel,
                time_bin_s=5,  # Larger bins for inbound
                min_samples=2,  # Lower threshold
                trim_quantile=0.0,  # No trimming
            )
        else:
            agg = base.aggregate_over_time(
                rel,
                time_bin_s=2,
                min_samples=5,
                trim_quantile=0.01,
            )
        
        print(f"  {direction} time bins: {len(agg)}")
        
        if len(agg) < 5:
            print(f"  Warning: Only {len(agg)} time bins for {direction}")
            return None, None
        
        # Apply smoothing
        t_min, _, mean_sm, _ = base.apply_smoothing(
            agg,
            method="loess",
            loess_frac=0.4 if direction.lower() == "inbound" else 0.3,  # More aggressive smoothing for inbound
            moving_window_s=60,
        )
        
        print(f"  {direction} approximation: {len(t_min)} points, max distance: {mean_sm.max():.0f} ft")
        return t_min, mean_sm
        
    except Exception as e:
        print(f"  Error loading {direction} approximation: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def create_train_movement_visualization(
    df: pd.DataFrame,
    phases: List[PhaseSegment],
    distance_times: np.ndarray,
    distances: np.ndarray,
    approx_times: Optional[np.ndarray],
    approx_distances: Optional[np.ndarray],
    direction: str,
    output_path: str
) -> None:
    """Create comprehensive train movement visualization"""
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # Get estimated speeds
    speeds = estimate_speed_profile(df, phases)
    times_min = df['t_rel_s'] / 60.0
    
    # Top plot: Acceleration patterns
    ax1 = axes[0]
    
    # Plot raw acceleration data (lightly)
    ax1.plot(times_min, df['aT (m/s^2)'], color='lightgray', alpha=0.5, linewidth=0.5, label='Raw Total Acceleration')
    
    # Plot cleaned/smoothed acceleration
    window_size = min(100, len(df)//20)
    if window_size >= 5:
        aT_smooth = signal.savgol_filter(df['aT_clean'], window_size, 2)
        ax1.plot(times_min, aT_smooth, color='red', linewidth=1.5, label='Smoothed Acceleration')
    
    ax1.set_ylabel('Acceleration (m/s²)')
    ax1.set_title('Train Acceleration Profile')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, times_min.max())
    
    # Middle plot: Estimated speed
    ax2 = axes[1]
    
    # Convert speed to mph for readability
    speeds_mph = speeds * 2.23694  # fps to mph
    ax2.plot(times_min, speeds_mph, color='blue', linewidth=2, label='Estimated Speed')
    
    # Color-code by transit phase
    phase_colors = {
        TransitPhase.STOPPED: 'red',
        TransitPhase.ACCELERATING: 'green', 
        TransitPhase.CRUISING: 'blue',
        TransitPhase.BRAKING: 'orange'
    }
    
    # Add phase background colors
    for phase in phases:
        start_min = phase.start_time / 60.0
        end_min = phase.end_time / 60.0
        ax2.axvspan(start_min, end_min, 
                   color=phase_colors[phase.phase], 
                   alpha=0.2, 
                   label=phase.phase.value if phase == phases[0] or phase.phase != phases[phases.index(phase)-1].phase else "")
    
    ax2.set_ylabel('Speed (mph)')
    ax2.set_title('Estimated Train Speed with Transit Phases')
    ax2.grid(True, alpha=0.3)
    
    # Create legend for phases (avoid duplicates)
    handles, labels = ax2.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax2.legend(by_label.values(), by_label.keys())
    ax2.set_xlim(0, times_min.max())
    
    # Bottom plot: Distance traveled (in feet)
    ax3 = axes[2]
    
    distance_times_min = distance_times / 60.0
    
    # Plot GTFS estimated distance
    ax3.plot(distance_times_min, distances, color='red', linewidth=2.5, 
             label=f'GTFS Train Movement ({distances.max():.0f} ft)', alpha=0.8)
    
    # Plot approximation data if available
    if approx_times is not None and approx_distances is not None:
        ax3.plot(approx_times, approx_distances, color='navy', linewidth=2.5, linestyle='--',
                 label=f'Aggregated Approximation ({approx_distances.max():.0f} ft)', alpha=0.9)
    
    # Add markers for significant distance points on GTFS data
    if len(distances) > 0:
        quarter_points = [0.25, 0.5, 0.75, 1.0]
        max_dist = distances.max()
        for q in quarter_points:
            target_dist = q * max_dist
            if target_dist > 0:
                # Find closest point
                idx = np.argmin(np.abs(distances - target_dist))
                ax3.plot(distance_times_min[idx], distances[idx], 'o', 
                        markersize=8, color='darkred', alpha=0.7)
                ax3.annotate(f'{q*100:.0f}%\n({target_dist:.0f} ft)', 
                           xy=(distance_times_min[idx], distances[idx]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, alpha=0.8)
    
    ax3.set_xlabel('Time (minutes)')
    ax3.set_ylabel('Distance (feet)')
    ax3.set_title(f'{direction.capitalize()} Distance Comparison (GTFS: {distances.max():.0f} ft)')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Set x-axis to show both datasets properly
    max_time = max(distance_times_min.max(), approx_times.max() if approx_times is not None else 0)
    ax3.set_xlim(0, max_time)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved train movement visualization: {output_path}")


def analyze_movement_statistics(df: pd.DataFrame, phases: List[PhaseSegment], distances: np.ndarray) -> dict:
    """Analyze train movement statistics"""
    
    total_time = df['t_rel_s'].max()
    total_distance = distances.max()
    
    # Phase statistics
    phase_stats = {}
    for phase_type in TransitPhase:
        phase_segments = [p for p in phases if p.phase == phase_type]
        total_time_phase = sum(p.duration for p in phase_segments)
        phase_stats[phase_type.value] = {
            'segments': len(phase_segments),
            'total_time': total_time_phase,
            'percentage': (total_time_phase / total_time) * 100
        }
    
    # Average speeds
    avg_speed_fps = total_distance / total_time if total_time > 0 else 0
    avg_speed_mph = avg_speed_fps * 2.23694
    
    return {
        'total_time_minutes': total_time / 60.0,
        'total_distance_feet': total_distance,
        'average_speed_mph': avg_speed_mph,
        'phase_breakdown': phase_stats
    }


def main():
    parser = argparse.ArgumentParser(description="Visualize train movement from GTFS acceleration data")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    
    parser.add_argument("--gtfs-csv", required=True, help="GTFS acceleration CSV file")
    parser.add_argument("--vehicles-csv", 
                       default=default_clean,
                       help="Vehicle data CSV for approximation comparison")
    parser.add_argument("--output-dir", default=default_root)
    parser.add_argument("--window-size", type=int, default=100, 
                       help="Smoothing window size for phase detection")
    
    args = parser.parse_args()
    
    gtfs_csv = os.path.abspath(args.gtfs_csv)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine direction from filename
    gtfs_filename = os.path.basename(gtfs_csv).lower()
    direction = "outbound"  # default
    if "inbound" in gtfs_filename:
        direction = "inbound"
    elif "outbound" in gtfs_filename:
        direction = "outbound"
    
    print(f"Detected direction: {direction}")
    
    # Load and analyze GTFS data
    gtfs_df = load_gtfs_data(gtfs_csv)
    phases = detect_transit_phases(gtfs_df, window_size=args.window_size)
    distance_times, distances = estimate_distance_from_phases(phases)
    
    # Load approximation data for comparison
    approx_times, approx_distances = load_approximation_data(args.vehicles_csv, direction)
    
    # Create visualization
    gtfs_name = os.path.splitext(os.path.basename(gtfs_csv))[0]
    plot_path = os.path.join(output_dir, f"train_movement_{gtfs_name}.png")
    
    create_train_movement_visualization(
        gtfs_df, phases, distance_times, distances, 
        approx_times, approx_distances, direction, plot_path
    )
    
    # Analyze and save statistics
    stats = analyze_movement_statistics(gtfs_df, phases, distances)
    
    print(f"\nTrain Movement Analysis:")
    print(f"  Duration: {stats['total_time_minutes']:.1f} minutes")
    print(f"  Distance: {stats['total_distance_feet']:.0f} feet ({stats['total_distance_feet']/5280:.1f} miles)")
    print(f"  Average Speed: {stats['average_speed_mph']:.1f} mph")
    
    # Show comparison with approximation if available
    if approx_distances is not None:
        print(f"\nComparison with Approximation:")
        print(f"  GTFS Distance: {stats['total_distance_feet']:.0f} feet")
        print(f"  Approximation Distance: {approx_distances.max():.0f} feet")
        ratio = stats['total_distance_feet'] / approx_distances.max() if approx_distances.max() > 0 else 0
        print(f"  GTFS/Approximation Ratio: {ratio:.2f}")
    print(f"\nPhase Breakdown:")
    for phase, data in stats['phase_breakdown'].items():
        print(f"  {phase.capitalize()}: {data['segments']} segments, {data['total_time']:.1f}s ({data['percentage']:.1f}%)")
    
    # Save detailed statistics
    stats_path = os.path.join(output_dir, f"train_movement_stats_{gtfs_name}.txt")
    with open(stats_path, "w") as f:
        f.write("Train Movement Analysis\n")
        f.write("=" * 25 + "\n\n")
        f.write(f"File: {os.path.basename(gtfs_csv)}\n")
        f.write(f"Duration: {stats['total_time_minutes']:.1f} minutes\n")
        f.write(f"Distance: {stats['total_distance_feet']:.0f} feet ({stats['total_distance_feet']/5280:.1f} miles)\n")
        f.write(f"Average Speed: {stats['average_speed_mph']:.1f} mph\n\n")
        
        if approx_distances is not None:
            f.write("Comparison with Approximation:\n")
            f.write(f"  GTFS Distance: {stats['total_distance_feet']:.0f} feet\n")
            f.write(f"  Approximation Distance: {approx_distances.max():.0f} feet\n")
            ratio = stats['total_distance_feet'] / approx_distances.max() if approx_distances.max() > 0 else 0
            f.write(f"  GTFS/Approximation Ratio: {ratio:.2f}\n\n")
        f.write("Phase Breakdown:\n")
        for phase, data in stats['phase_breakdown'].items():
            f.write(f"  {phase.capitalize()}:\n")
            f.write(f"    Segments: {data['segments']}\n")
            f.write(f"    Total Time: {data['total_time']:.1f} seconds\n")
            f.write(f"    Percentage: {data['percentage']:.1f}%\n\n")
    
    print(f"Saved statistics: {stats_path}")
    print("Analysis complete!")


if __name__ == "__main__":
    main()
