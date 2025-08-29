## K-Line Real-Time Distance Predictor

This project builds a historical baseline from `4_k_line_data_with_trip_id_clean.csv` and generates real-time distance predictions that adapt to observed data while reflecting the typical travel profile.

### Setup

1. Python 3.9+
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Data

- Historical trips: `4_k_line_data_with_trip_id_clean.csv`
  - Required columns: `timestamp`, `trip_id`, `dist_from_start` (feet)

### Run: Real-Time Prediction Demo

Generate a baseline from all trips and simulate real-time predictions for a specific or the densest trip:

```bash
python kline_realtime_predictor.py \
  --kline-csv "4_k_line_data_with_trip_id_clean.csv" \
  --current-trip-id "<optional_trip_id>" \
  --cutoffs-min "2,5,8" \
  --out-dir "kline_realtime_outputs"
```

- Output: `kline_realtime_outputs/kline_realtime_prediction_<trip_id>.png`
- The plot shows the historical median baseline with a 10–90% band and rolling predictions as if only the first N minutes were observed.

### Optional: Ideal Interpolation for a Random Trip

```bash
python kline_random_interpolation.py \
  --input "4_k_line_data_with_trip_id_clean.csv" \
  --out-dir "kline_ideal_outputs"
```

### Notes

- Baseline is built by normalizing each trip to time/distance relative to its start, resampling to a uniform grid, and taking the median across trips. Predictions align the baseline to observations using a robust intercept (median residual) and extend forward.

