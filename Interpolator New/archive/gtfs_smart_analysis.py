import argparse
import os
from typing import Tuple, List, Optional
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

# Import our baseline aggregation functions
import aggregate_overview as base


class TransitPhase(Enum):
    STOPPED = "stopped"
    ACCELERATING = "accelerating"
    CRUISING = "cruising"
    BRAKING = "braking"


@dataclass
class PhaseSegment:
    start_time: float
    end_time: float
    phase: TransitPhase
    avg_acceleration: float
    duration: float


def parse_gtfs_time(time_str: str) -> pd.Timestamp:
    """Parse GTFS time format like '13:12:21:607' to timestamp"""
    try:
        parts = time_str.split(':')
        if len(parts) == 4:
            hours, minutes, seconds, ms = parts
            time_part = f"{hours}:{minutes}:{seconds}.{ms}"
            return pd.to_datetime(f"2025-08-18 {time_part}")
        else:
            return pd.NaT
    except:
        return pd.NaT


def load_and_clean_gtfs(csv_path: str) -> pd.DataFrame:
    """Load GTFS acceleration data and clean it"""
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
    
    # Clean extreme values (likely sensor noise)
    df['aT_clean'] = np.clip(df['aT (m/s^2)'], 0, 5)  # Reasonable transit acceleration range
    df['ax_clean'] = np.clip(df['ax (m/s^2)'], -3, 3)  # Forward/backward acceleration
    
    print(f"Loaded {len(df)} samples over {df['t_rel_s'].max():.1f} seconds")
    return df


def detect_transit_phases(df: pd.DataFrame, window_size: int = 50) -> List[PhaseSegment]:
    """
    Detect transit phases based on acceleration patterns
    
    Strategy:
    - Use moving averages to smooth noise
    - Classify phases based on acceleration thresholds
    - Merge similar adjacent phases
    """
    
    # Smooth the acceleration data
    aT_smooth = signal.savgol_filter(df['aT_clean'].values, 
                                    window_length=min(window_size, len(df)//10), 
                                    polyorder=2)
    ax_smooth = signal.savgol_filter(df['ax_clean'].values, 
                                    window_length=min(window_size, len(df)//10), 
                                    polyorder=2)
    
    # Define thresholds based on typical transit behavior
    STOPPED_THRESHOLD = 0.1      # m/s² - very low total acceleration
    ACCEL_THRESHOLD = 0.3        # m/s² - forward acceleration
    BRAKE_THRESHOLD = -0.3       # m/s² - backward acceleration
    
    phases = []
    current_phase = None
    phase_start_idx = 0
    
    for i, (aT, ax) in enumerate(zip(aT_smooth, ax_smooth)):
        # Determine current phase
        if aT < STOPPED_THRESHOLD:
            new_phase = TransitPhase.STOPPED
        elif ax > ACCEL_THRESHOLD:
            new_phase = TransitPhase.ACCELERATING
        elif ax < BRAKE_THRESHOLD:
            new_phase = TransitPhase.BRAKING
        else:
            new_phase = TransitPhase.CRUISING
        
        # If phase changed, record the previous segment
        if current_phase is not None and new_phase != current_phase:
            end_time = df['t_rel_s'].iloc[i-1]
            start_time = df['t_rel_s'].iloc[phase_start_idx]
            duration = end_time - start_time
            
            if duration > 1.0:  # Only keep segments longer than 1 second
                avg_accel = np.mean(ax_smooth[phase_start_idx:i])
                phases.append(PhaseSegment(
                    start_time=start_time,
                    end_time=end_time,
                    phase=current_phase,
                    avg_acceleration=avg_accel,
                    duration=duration
                ))
            
            phase_start_idx = i
        
        current_phase = new_phase
    
    # Add the final segment
    if current_phase is not None:
        end_time = df['t_rel_s'].iloc[-1]
        start_time = df['t_rel_s'].iloc[phase_start_idx]
        duration = end_time - start_time
        
        if duration > 1.0:
            avg_accel = np.mean(ax_smooth[phase_start_idx:])
            phases.append(PhaseSegment(
                start_time=start_time,
                end_time=end_time,
                phase=current_phase,
                avg_acceleration=avg_accel,
                duration=duration
            ))
    
    print(f"Detected {len(phases)} transit phases:")
    for phase_type in TransitPhase:
        count = sum(1 for p in phases if p.phase == phase_type)
        total_time = sum(p.duration for p in phases if p.phase == phase_type)
        print(f"  {phase_type.value}: {count} segments, {total_time:.1f}s total")
    
    return phases


def estimate_distance_from_phases(phases: List[PhaseSegment]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate distance traveled based on transit phases
    
    Strategy:
    - Use realistic speed profiles for each phase type
    - STOPPED: 0 distance
    - ACCELERATING: gradual speed increase (0 to cruise speed)
    - CRUISING: constant moderate speed
    - BRAKING: gradual speed decrease (cruise speed to 0)
    """
    
    # Realistic transit speeds (in feet per second)
    CRUISE_SPEED_FPS = 30  # ~20 mph typical city transit
    MAX_ACCEL_SPEED_FPS = 25  # ~17 mph during acceleration
    
    time_points = []
    distance_points = []
    cumulative_distance = 0.0
    
    for phase in phases:
        # Create time points for this phase
        n_points = max(10, int(phase.duration * 2))  # At least 10 points, or 2 per second
        phase_times = np.linspace(phase.start_time, phase.end_time, n_points)
        
        if phase.phase == TransitPhase.STOPPED:
            # No distance gained while stopped
            phase_distances = np.full(n_points, cumulative_distance)
            
        elif phase.phase == TransitPhase.ACCELERATING:
            # Gradual acceleration from 0 to cruise speed
            # Distance = 0.5 * a * t^2 + v0 * t (but use realistic speeds)
            max_speed = min(MAX_ACCEL_SPEED_FPS, CRUISE_SPEED_FPS)
            # Linear speed increase over the phase duration
            speeds = np.linspace(0, max_speed, n_points)
            # Distance is integral of speed (trapezoidal approximation)
            dt = phase.duration / (n_points - 1)
            distances = np.cumsum(speeds * dt)
            phase_distances = cumulative_distance + distances
            
        elif phase.phase == TransitPhase.CRUISING:
            # Constant speed
            speed = CRUISE_SPEED_FPS
            distances = np.linspace(0, speed * phase.duration, n_points)
            phase_distances = cumulative_distance + distances
            
        elif phase.phase == TransitPhase.BRAKING:
            # Gradual deceleration from cruise speed to 0
            initial_speed = CRUISE_SPEED_FPS
            # Linear speed decrease over the phase duration
            speeds = np.linspace(initial_speed, 0, n_points)
            dt = phase.duration / (n_points - 1)
            distances = np.cumsum(speeds * dt)
            phase_distances = cumulative_distance + distances
        
        time_points.extend(phase_times)
        distance_points.extend(phase_distances)
        
        # Update cumulative distance for next phase
        cumulative_distance = phase_distances[-1]
    
    return np.array(time_points), np.array(distance_points)


def plot_gtfs_analysis(
    gtfs_times: np.ndarray,
    gtfs_distances: np.ndarray,
    phases: List[PhaseSegment],
    baseline_times: Optional[np.ndarray] = None,
    baseline_distances: Optional[np.ndarray] = None,
    output_path: str = "gtfs_analysis.png"
) -> None:
    """Create comprehensive analysis plot"""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Top plot: Distance vs Time comparison
    ax1 = axes[0]
    
    # Plot GTFS estimated distance
    ax1.plot(gtfs_times / 60.0, gtfs_distances, 
             color='red', linewidth=2, label='GTFS Estimated Distance', alpha=0.8)
    
    # Plot baseline if provided
    if baseline_times is not None and baseline_distances is not None:
        ax1.plot(baseline_times, baseline_distances, 
                color='navy', linewidth=2.5, label='Baseline Overview', alpha=0.9)
    
    ax1.set_xlabel('Time (minutes)')
    ax1.set_ylabel('Distance (feet)')
    ax1.set_title('Distance vs Time Comparison')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Bottom plot: Transit phases
    ax2 = axes[1]
    
    phase_colors = {
        TransitPhase.STOPPED: 'red',
        TransitPhase.ACCELERATING: 'green', 
        TransitPhase.CRUISING: 'blue',
        TransitPhase.BRAKING: 'orange'
    }
    
    y_pos = 0.5
    for phase in phases:
        ax2.barh(y_pos, phase.duration, 
                left=phase.start_time / 60.0,
                height=0.3,
                color=phase_colors[phase.phase],
                alpha=0.7,
                label=phase.phase.value if phase == phases[0] or phase.phase != phases[phases.index(phase)-1].phase else "")
    
    ax2.set_xlabel('Time (minutes)')
    ax2.set_ylabel('Transit Phases')
    ax2.set_title('Detected Transit Phases')
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    
    # Create legend for phases (avoid duplicates)
    handles, labels = ax2.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax2.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved analysis plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Smart GTFS acceleration analysis with phase detection")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_clean = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    
    parser.add_argument("--gtfs-csv", required=True, help="GTFS acceleration CSV file")
    parser.add_argument("--vehicles-csv", 
                       default=default_clean,
                       help="Vehicle data for baseline comparison")
    parser.add_argument("--output-dir", default=default_root)
    parser.add_argument("--window-size", type=int, default=50, 
                       help="Smoothing window size for phase detection")
    
    # Baseline parameters
    parser.add_argument("--compare-baseline", action="store_true", 
                       help="Include baseline comparison in plot")
    parser.add_argument("--time-bin-s", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--smooth", choices=["moving", "loess", "savgol"], default="loess")
    parser.add_argument("--loess-frac", type=float, default=0.2)
    
    args = parser.parse_args()
    
    gtfs_csv = os.path.abspath(args.gtfs_csv)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and analyze GTFS data
    gtfs_df = load_and_clean_gtfs(gtfs_csv)
    phases = detect_transit_phases(gtfs_df, window_size=args.window_size)
    gtfs_times, gtfs_distances = estimate_distance_from_phases(phases)
    
    print(f"GTFS Analysis Results:")
    print(f"  Total duration: {gtfs_times.max():.1f} seconds ({gtfs_times.max()/60:.1f} minutes)")
    print(f"  Estimated distance: {gtfs_distances.max():.0f} feet ({gtfs_distances.max()/5280:.2f} miles)")
    
    # Load baseline for comparison if requested
    baseline_times = None
    baseline_distances = None
    
    if args.compare_baseline:
        # Determine direction from filename
        gtfs_filename = os.path.basename(gtfs_csv).lower()
        direction = None
        if "inbound" in gtfs_filename:
            direction = "inbound"
        elif "outbound" in gtfs_filename:
            direction = "outbound"
        
        print(f"Loading baseline for direction: {direction}")
        
        try:
            from gtfs_comparison import build_baseline_curve
            baseline_times, baseline_distances = build_baseline_curve(
                args.vehicles_csv,
                time_bin_s=args.time_bin_s,
                min_samples=args.min_samples,
                direction_filter=direction,
                smooth=args.smooth,
                loess_frac=args.loess_frac,
            )
            print(f"Baseline: {baseline_distances.max():.0f} feet max distance")
        except Exception as e:
            print(f"Could not load baseline: {e}")
    
    # Create output plot
    gtfs_name = os.path.splitext(os.path.basename(gtfs_csv))[0]
    plot_path = os.path.join(output_dir, f"gtfs_smart_analysis_{gtfs_name}.png")
    
    plot_gtfs_analysis(
        gtfs_times, gtfs_distances, phases,
        baseline_times, baseline_distances,
        plot_path
    )
    
    # Save phase summary
    summary_path = os.path.join(output_dir, f"gtfs_phase_summary_{gtfs_name}.txt")
    with open(summary_path, "w") as f:
        f.write("GTFS Smart Analysis Summary\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"File: {os.path.basename(gtfs_csv)}\n")
        f.write(f"Duration: {gtfs_times.max():.1f} seconds ({gtfs_times.max()/60:.1f} minutes)\n")
        f.write(f"Estimated Distance: {gtfs_distances.max():.0f} feet ({gtfs_distances.max()/5280:.2f} miles)\n\n")
        
        f.write("Phase Breakdown:\n")
        for phase_type in TransitPhase:
            phase_segments = [p for p in phases if p.phase == phase_type]
            count = len(phase_segments)
            total_time = sum(p.duration for p in phase_segments)
            f.write(f"  {phase_type.value.capitalize()}: {count} segments, {total_time:.1f}s total\n")
        
        if baseline_times is not None:
            f.write(f"\nBaseline Comparison:\n")
            f.write(f"  Baseline max distance: {baseline_distances.max():.0f} feet\n")
            f.write(f"  GTFS/Baseline ratio: {gtfs_distances.max() / baseline_distances.max():.2f}\n")
    
    print(f"Saved summary: {summary_path}")
    print("Analysis complete!")


if __name__ == "__main__":
    main()

