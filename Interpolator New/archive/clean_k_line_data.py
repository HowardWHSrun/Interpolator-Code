import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd


def _round_half_up(values: np.ndarray) -> np.ndarray:
    # Half-up for any real numbers
    return np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5))


def round_speed_column(df: pd.DataFrame, rounding: str = "bankers") -> Tuple[pd.DataFrame, int]:
    if "speed" not in df.columns:
        return df, 0
    series = pd.to_numeric(df["speed"], errors="coerce")
    before = series.copy()

    if rounding == "half-up":
        rounded = pd.Series(_round_half_up(series.to_numpy(dtype=float)), index=series.index)
    elif rounding == "bankers":
        rounded = pd.Series(np.rint(series.to_numpy(dtype=float)), index=series.index)
    else:
        raise ValueError("rounding must be one of: 'bankers', 'half-up'")

    # Coerce to pandas nullable integer to preserve NaNs
    df["speed"] = rounded.astype("Int64")
    # Count changes on non-null rows by comparing numeric values
    changed_mask = before.notna() & (before.astype(float) != rounded.astype(float))
    changed = int(changed_mask.sum())
    return df, changed


def main():
    parser = argparse.ArgumentParser(description="Clean K-line CSV by rounding speed to nearest integer.")
    default_root = os.path.dirname(os.path.abspath(__file__))
    default_in = os.path.join(default_root, "4_k_line_data_with_trip_id copy.csv")
    default_out = os.path.join(default_root, "4_k_line_data_with_trip_id_clean.csv")
    parser.add_argument("--input", default=default_in, help="Path to input CSV")
    parser.add_argument("--output", default=default_out, help="Path to write cleaned CSV")
    parser.add_argument(
        "--rounding",
        choices=["bankers", "half-up"],
        default="bankers",
        help="Nearest-integer rule: bankers uses ties-to-even (np.rint); half-up uses conventional .5 up",
    )
    args = parser.parse_args()

    inp = os.path.abspath(args.input)
    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print(f"Loading: {inp}")
    df = pd.read_csv(inp)
    if "timestamp" in df.columns:
        # Ensure timestamps remain parseable; do not alter values in CSV
        pd.to_datetime(df["timestamp"], errors="coerce")

    df2, changed = round_speed_column(df, rounding=args.rounding)
    print(f"Rounding rule: {args.rounding}. Rows with speed modified: {changed}")

    print(f"Writing cleaned CSV to: {out}")
    df2.to_csv(out, index=False)
    print("Done.")


if __name__ == "__main__":
    main()


