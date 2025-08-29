# Interpolator — Offline HTML/JS + Python tools

This repo contains two ways to run the train trajectory interpolator:

- Offline browser app (no server): `web/index.html` and the GitHub Pages mirror at `docs/index.html`
- Python analysis scripts (plots, reports) around `Interpolator.py`

## What it does

Takes timestamped GPS points (time, distance, speed) and fills the motion between points using a physics-aware, smooth profile so the motion looks realistic. You get:

- Distance vs Time and Velocity vs Time charts
- CSV of interpolated trajectories (browser version: optional; Python version always writes CSVs and JSON summaries)

## Data format (CSV)

Required columns:
- `timestamp`: ISO-like string or epoch seconds
- `dist_from_start`: distance in feet
- `speed`: speed in meters/second

Optional columns:
- `trip_id`: to filter a single trip in multi-trip CSVs
- `direction`, `vehicle_id`: used by Python tools for auto-selection and labeling

## Methods

- 2% local minimum-jerk (trip-wide): produces a smooth velocity profile across the entire trip that agrees with measurements within a tight distance tolerance (2%) and respects approximate acceleration limits. Displayed by the web app.
- Segment-wise nonlinear min-jerk (exact distance per segment): solves each interval to exactly hit next GPS distance with smooth velocity; used in Python for comparisons.

Constraints/limits consistent with Siemens S200:
- Max accel: 1.3 m/s², Max decel: 2.2 m/s², Max speed: 60 mph

## Running the offline web app

Open locally (macOS example):
```bash
open "web/index.html"
```
Or visit the GitHub Pages mirror:
- `https://howardwhsrun.github.io/Interpolator/`

Steps:
1) Upload a CSV (schema above). If `trip_id` exists you can select one; otherwise the whole file is used.
2) Click Interpolate to render Distance–Time and Velocity–Time.
3) Use the charts interactively: mouse wheel to zoom, drag to pan, double-click to reset. Red points are the original data; black lines are the minimal-jerk fit.

## Running the Python tool

Dependencies:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run on a CSV:
```bash
python3 Interpolator.py --csv data/4_k_line_data_with_trip_id.csv --plots
```
Outputs (under `trajectory_analysis_output/Results`):
- `overview/*.png`: trip overviews
- `individual_segments/*.png`: per-segment figures
- `exported_data/*.csv`: interpolated values and original points
- `reports/*.json` and `.txt`: analysis summaries

## Project layout

- `web/index.html`: Offline HTML/JS app (in-browser CSV parsing + 2% local minimal-jerk interpolation with zoom/pan charts)
- `docs/index.html`: Copy of the web app for GitHub Pages hosting
- `Interpolator.py`: Main Python analysis/interpolation pipeline
- `archive/`, `trajectory_analysis_output/`: reference artifacts and outputs
- `requirements.txt`: Python dependencies

## Notes

- Browser app performs an approximate local minimum-jerk optimizer tailored for in-browser use, aligned with the Python method’s constraints and 2% distance tolerance.
- Speed input must be in meters/second; distances in feet.


