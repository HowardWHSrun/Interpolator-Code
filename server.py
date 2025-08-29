import io
import os
import json
import uuid
import shutil
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse, JSONResponse
from starlette.staticfiles import StaticFiles

# Reuse the existing interpolator
from Interpolator import TrainTrajectoryInterpolator, set_plot_style


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "sessions"
WEB_DIR = BASE_DIR / "web"
SESSIONS_DIR.mkdir(exist_ok=True)
WEB_DIR.mkdir(exist_ok=True)


def parse_hms_to_seconds(hms: str) -> int:
    try:
        if pd.isna(hms):
            return None  # type: ignore
        parts = str(hms).strip().split(":")
        if len(parts) != 3:
            return None  # type: ignore
        hh, mm, ss = (int(parts[0]), int(parts[1]), int(parts[2]))
        return hh * 3600 + mm * 60 + ss
    except Exception:
        return None  # type: ignore


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in meters between two lat/lon points."""
    R = 6371000.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(R * c)


def prepare_trip_dataframe(gtfs_dir: Path, trip_id: str) -> pd.DataFrame:
    """Build a DataFrame with columns: timestamp, dist_from_start (ft), speed (m/s), trip_id, direction.

    - Uses stop_times.txt + stops.txt for geometry and timing
    - Computes cumulative distance along stops using haversine
    - Sets speed to 0 at stops (dwell). This is acceptable for the interpolator.
    """
    stop_times_path = gtfs_dir / "stop_times.txt"
    stops_path = gtfs_dir / "stops.txt"
    trips_path = gtfs_dir / "trips.txt"
    if not (stop_times_path.exists() and stops_path.exists() and trips_path.exists()):
        raise HTTPException(status_code=400, detail="GTFS zip missing required files: stop_times.txt, stops.txt, trips.txt")

    st = pd.read_csv(stop_times_path, dtype=str)
    stops = pd.read_csv(stops_path, dtype=str)
    trips = pd.read_csv(trips_path, dtype=str)

    st = st[st["trip_id"] == trip_id].copy()
    if st.empty:
        raise HTTPException(status_code=404, detail=f"trip_id {trip_id} not found in stop_times.txt")

    # Prefer departure_time, fallback to arrival_time
    dep_sec = st["departure_time"].apply(parse_hms_to_seconds)
    arr_sec = st["arrival_time"].apply(parse_hms_to_seconds)
    time_sec = dep_sec.fillna(arr_sec)

    st["time_s"] = time_sec
    # Ensure order by stop_sequence
    try:
        st["stop_sequence"] = st["stop_sequence"].astype(int)
    except Exception:
        pass
    st = st.sort_values(["stop_sequence", "time_s"]).reset_index(drop=True)
    st = st[pd.notna(st["time_s"])].copy()
    if len(st) < 2:
        raise HTTPException(status_code=400, detail="Not enough timed stops in selected trip (need at least 2)")

    # Join stop lat/lon
    stops_sub = stops[["stop_id", "stop_lat", "stop_lon"]].copy()
    st = st.merge(stops_sub, on="stop_id", how="left")
    if st[["stop_lat", "stop_lon"]].isna().any().any():
        raise HTTPException(status_code=400, detail="Missing lat/lon for one or more stops in stops.txt")

    # Compute cumulative distance along stops
    lat = st["stop_lat"].astype(float).to_numpy()
    lon = st["stop_lon"].astype(float).to_numpy()
    dist_m = np.zeros(len(st), dtype=float)
    for i in range(1, len(st)):
        dist_m[i] = dist_m[i-1] + haversine_meters(lat[i-1], lon[i-1], lat[i], lon[i])
    dist_ft = dist_m * 3.28084

    # Time axis as datetime starting at an arbitrary epoch (UTC)
    t0 = int(st["time_s"].iloc[0])
    rel = st["time_s"].astype(int) - t0
    base = datetime(1970, 1, 1)
    timestamps = [base + timedelta(seconds=int(s)) for s in rel]

    # Speed: set to 0 at stops (dwell). Interpolator uses endpoint speeds per segment.
    speed_ms = np.zeros(len(st), dtype=float)

    # Direction name (optional)
    dir_name = None
    try:
        trip_row = trips[trips["trip_id"] == trip_id].iloc[0]
        direction_id = str(trip_row.get("direction_id", "")).strip()
        if direction_id == "1":
            dir_name = "Inbound"
        elif direction_id == "0":
            dir_name = "Outbound"
    except Exception:
        dir_name = None

    df = pd.DataFrame({
        "timestamp": timestamps,
        "dist_from_start": dist_ft,
        "speed": speed_ms,
        "trip_id": [trip_id] * len(st),
    })
    if dir_name is not None:
        df["direction"] = dir_name
    return df


def extract_gtfs_to_session(uploaded_zip: UploadFile, session_dir: Path) -> Path:
    gtfs_dir = session_dir / "gtfs"
    gtfs_dir.mkdir(parents=True, exist_ok=True)
    zip_path = session_dir / "gtfs.zip"
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(uploaded_zip.file, f)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(gtfs_dir)
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid ZIP archive")
    return gtfs_dir


def build_trip_index(gtfs_dir: Path) -> List[Dict[str, Any]]:
    trips_path = gtfs_dir / "trips.txt"
    stop_times_path = gtfs_dir / "stop_times.txt"
    routes_path = gtfs_dir / "routes.txt"
    if not (trips_path.exists() and stop_times_path.exists()):
        raise HTTPException(status_code=400, detail="GTFS zip missing required files: trips.txt and stop_times.txt")
    trips = pd.read_csv(trips_path, dtype=str)
    st = pd.read_csv(stop_times_path, dtype=str)
    # Keep trips that appear in stop_times with at least 2 rows
    counts = st.groupby("trip_id").size()
    valid_trip_ids = set(counts[counts >= 2].index.tolist())
    trips = trips[trips["trip_id"].isin(valid_trip_ids)].copy()

    routes = None
    if routes_path.exists():
        try:
            routes = pd.read_csv(routes_path, dtype=str)
        except Exception:
            routes = None
    items: List[Dict[str, Any]] = []
    for _, r in trips.iterrows():
        route_id = r.get("route_id")
        route_short = None
        route_long = None
        if routes is not None and route_id is not None and str(route_id) in routes["route_id"].astype(str).values:
            rr = routes[routes["route_id"].astype(str) == str(route_id)].iloc[0]
            route_short = rr.get("route_short_name")
            route_long = rr.get("route_long_name")
        items.append({
            "trip_id": r.get("trip_id"),
            "route_id": route_id,
            "route_short_name": route_short,
            "route_long_name": route_long,
            "direction_id": r.get("direction_id"),
            "headsign": r.get("trip_headsign"),
            "shape_id": r.get("shape_id"),
        })
    return items


app = FastAPI(title="GTFS Interpolator API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _on_startup():
    set_plot_style()


@app.get("/", response_class=HTMLResponse)
def root_html():
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text("utf-8"))
    return HTMLResponse("<h1>GTFS Interpolator</h1><p>Upload GTFS at /web/index.html</p>")


@app.post("/api/gtfs/upload")
async def upload_gtfs(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a GTFS .zip file")
    session_id = str(uuid.uuid4())
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    gtfs_dir = extract_gtfs_to_session(file, session_dir)
    trips = build_trip_index(gtfs_dir)
    # Persist index
    with open(session_dir / "trips_index.json", "w") as f:
        json.dump({"session_id": session_id, "trips": trips}, f, indent=2)
    return {"session_id": session_id, "trips": trips}


@app.post("/api/interpolate")
async def interpolate(body: Dict[str, Any] = Body(...)):
    session_id = body.get("session_id")
    trip_id = body.get("trip_id")
    if not session_id or not trip_id:
        raise HTTPException(status_code=400, detail="Missing session_id or trip_id")
    session_dir = SESSIONS_DIR / str(session_id)
    gtfs_dir = session_dir / "gtfs"
    if not gtfs_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found or expired")

    # Prepare CSV for the selected trip
    prepared_dir = session_dir / "prepared"
    results_dir = session_dir / "results"
    prepared_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    csv_path = prepared_dir / f"trip_{trip_id}.csv"

    df = prepare_trip_dataframe(gtfs_dir, str(trip_id))
    df.to_csv(csv_path, index=False)

    # Run the interpolator for this single trip
    out_dir = results_dir / f"trip_{trip_id}"
    out_dir.mkdir(exist_ok=True)
    try:
        ti = TrainTrajectoryInterpolator(csv_file=str(csv_path), output_dir=str(out_dir / "Results"), enable_global_minjerk=False)
        ti.analyze_trip_by_id(str(trip_id), segments_to_plot=None, generate_plots=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Interpolation failed: {e}")

    # Zip results
    mem_buf = io.BytesIO()
    with zipfile.ZipFile(mem_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        base = out_dir / "Results"
        if base.exists():
            for root, _, files in os.walk(base):
                for name in files:
                    fp = Path(root) / name
                    arcname = str(fp.relative_to(out_dir))
                    zf.write(fp, arcname)
    mem_buf.seek(0)
    filename = f"interpolation_{trip_id}.zip"
    return StreamingResponse(mem_buf, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename={filename}"})


# --------------------------- CSV-based workflow --------------------------- #

def _validate_csv_columns(df: pd.DataFrame):
    need = {"timestamp", "dist_from_start", "speed"}
    miss = need - set(df.columns)
    if miss:
        raise HTTPException(status_code=400, detail=f"CSV missing columns: {sorted(miss)}")


@app.post("/api/csv/upload")
async def upload_csv(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    if not name.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")
    session_id = str(uuid.uuid4())
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    csv_path = session_dir / "input.csv"
    with open(csv_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        df = pd.read_csv(csv_path)
        _validate_csv_columns(df)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")
    trip_ids: List[str] = []
    if "trip_id" in df.columns:
        trip_ids = (
            df["trip_id"].dropna().astype(str).unique().tolist()
        )
    with open(session_dir / "csv_meta.json", "w") as f:
        json.dump({"session_id": session_id, "trip_ids": trip_ids}, f, indent=2)
    return {"session_id": session_id, "trip_ids": trip_ids}


@app.post("/api/csv/interpolate")
async def interpolate_csv(body: Dict[str, Any] = Body(...)):
    session_id = body.get("session_id")
    trip_id = body.get("trip_id")
    all_trips = bool(body.get("all_trips", False))
    plots = bool(body.get("plots", True))
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id")
    session_dir = SESSIONS_DIR / str(session_id)
    csv_path = session_dir / "input.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Session not found or CSV not uploaded")

    results_dir = session_dir / "results_csv"
    results_dir.mkdir(exist_ok=True)
    out_dir = results_dir / "run"
    out_dir.mkdir(exist_ok=True)
    try:
        ti = TrainTrajectoryInterpolator(csv_file=str(csv_path), output_dir=str(out_dir / "Results"), enable_global_minjerk=False)
        if trip_id:
            ti.analyze_trip_by_id(str(trip_id), segments_to_plot=None, generate_plots=plots)
        elif all_trips:
            if "trip_id" in ti.df.columns:
                ti.analyze_all_trips(segments_to_plot=0, generate_plots=plots)
            else:
                # Fallback: run default inbound/outbound selection
                in_val, out_val = ti._guess_direction_values()
                if in_val is not None:
                    ti.analyze_direction_full_trip(in_val, label_prefix="Inbound", segments_to_plot=None)
                if out_val is not None:
                    ti.analyze_direction_full_trip(out_val, label_prefix="Outbound", segments_to_plot=None)
        else:
            # Default behavior: guess directions and run both if present
            in_val, out_val = ti._guess_direction_values()
            if in_val is not None:
                ti.analyze_direction_full_trip(in_val, label_prefix="Inbound", segments_to_plot=None)
            if out_val is not None:
                ti.analyze_direction_full_trip(out_val, label_prefix="Outbound", segments_to_plot=None)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Interpolation failed: {e}")

    mem_buf = io.BytesIO()
    with zipfile.ZipFile(mem_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        base = out_dir / "Results"
        if base.exists():
            for root, _, files in os.walk(base):
                for name in files:
                    fp = Path(root) / name
                    arcname = str(fp.relative_to(out_dir))
                    zf.write(fp, arcname)
    mem_buf.seek(0)
    filename = "interpolation_results.zip"
    return StreamingResponse(mem_buf, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename={filename}"})

# Serve static web assets (if created)
if WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


