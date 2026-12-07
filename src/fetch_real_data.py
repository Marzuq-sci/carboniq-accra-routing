"""
CarbonIQ v3.0 Fast Real Public Data Ingestion Pipeline (Greater Accra).

Bypasses OSMnx Overpass rate-limit/polygon hangs by:
  - Caching the simplified OSM graph directly to GraphML on first load.
  - Querying Overpass directly with lightweight `out center tags;` JSON
    (35s HTTP timeout, two public mirrors, cached to data/raw/accra_osm_pois.json).
  - Running multi-core vectorized KD-tree spatial joins across all 80k+ edges.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from typing import Dict, Tuple

import numpy as np
import osmnx as ox
import pandas as pd
import requests
from scipy.spatial import cKDTree

RAW_DIR = os.path.join("data", "raw")
PROC_DIR = os.path.join("data", "processed")

NORTH, SOUTH, EAST, WEST = 5.715, 5.545, -0.130, -0.300
DEG_TO_KM = 111.0

LI2519_LIMIT: Dict[str, float] = {
    "motorway": 100.0,
    "motorway_link": 90.0,
    "trunk": 90.0,
    "trunk_link": 50.0,
    "primary": 50.0,
    "primary_link": 50.0,
    "secondary": 50.0,
    "secondary_link": 50.0,
    "tertiary": 50.0,
    "tertiary_link": 50.0,
    "residential": 30.0,
    "living_street": 30.0,
    "unclassified": 30.0,
}


def fetch_zenodo_air_quality() -> Tuple[Dict[str, Tuple[cKDTree, np.ndarray, str]], Dict[str, object]]:
    print("[1/4] Loading Zenodo Record 11509913 (Alli et al. 2023 Accra PM2.5 & BC)...", flush=True)
    local_csvs = sorted(
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith(".csv") and ("pm_" in f.lower() or "bc_" in f.lower())
    )
    if len(local_csvs) < 4:
        meta = requests.get("https://zenodo.org/api/records/11509913", timeout=30).json()
        for f_info in meta.get("files", []):
            fname = f_info["key"]
            if not fname.lower().endswith(".csv"):
                continue
            out_p = os.path.join(RAW_DIR, fname)
            if not os.path.exists(out_p):
                print(f"  Downloading {fname} ({f_info['size'] / 1e6:.1f} MB)...", flush=True)
                r = requests.get(f_info["links"]["self"], timeout=180)
                r.raise_for_status()
                with open(out_p, "wb") as fh:
                    fh.write(r.content)
        local_csvs = sorted(
            f for f in os.listdir(RAW_DIR)
            if f.lower().endswith(".csv") and ("pm_" in f.lower() or "bc_" in f.lower())
        )

    trees: Dict[str, Tuple[cKDTree, np.ndarray, str]] = {}
    audit: Dict[str, object] = {}
    for fname in local_csvs:
        df = pd.read_csv(os.path.join(RAW_DIR, fname))
        lat_col = next(c for c in df.columns if c.lower().startswith("lat"))
        lon_col = next(c for c in df.columns if c.lower().startswith("lon"))
        val_col = [c for c in df.columns if c not in (lat_col, lon_col) and c.lower() != "id"][0]
        coords = df[[lat_col, lon_col]].to_numpy(dtype=float)
        vals = df[val_col].to_numpy(dtype=float)
        trees[fname] = (cKDTree(coords), vals, val_col)
        audit[fname] = {
            "rows": int(len(df)),
            "col": val_col,
            "mean": round(float(np.nanmean(vals)), 3),
            "median": round(float(np.nanmedian(vals)), 3),
            "max": round(float(np.nanmax(vals)), 3),
        }
        print(f"  Loaded {fname}: rows={len(df)}, col={val_col}, mean={audit[fname]['mean']}", flush=True)
    return trees, audit


def fetch_accra_gtfs() -> Tuple[cKDTree, np.ndarray, Dict[str, int]]:
    print("[2/4] Loading Accra GTFS (AMA Dept. of Transport / DT4A)...", flush=True)
    zip_path = os.path.join(RAW_DIR, "GTFS_Accra.zip")
    if not os.path.exists(zip_path):
        for url in [
            "https://gitlab.com/digitaltransport/data/africa/accra/-/raw/master/GTFS/GTFS_Accra.zip?inline=false",
            "https://git.digitaltransport4africa.org/data/africa/accra/raw/master/GTFS/GTFS_Accra.zip?inline=false",
        ]:
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and r.content[:2] == b"PK":
                    with open(zip_path, "wb") as fh:
                        fh.write(r.content)
                    break
            except Exception as exc:
                print(f"  Mirror failed ({url}): {exc}", flush=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        stops_df = pd.read_csv(zf.open("stops.txt"), dtype={"stop_id": str}).dropna(subset=["stop_lat", "stop_lon"])
        stop_times_df = pd.read_csv(
            zf.open("stop_times.txt"), usecols=["trip_id", "stop_id"], dtype={"trip_id": str, "stop_id": str}
        )
        trips_df = pd.read_csv(
            zf.open("trips.txt"), usecols=["route_id", "trip_id"], dtype={"route_id": str, "trip_id": str}
        )

    counts = stop_times_df.groupby("stop_id")["trip_id"].nunique().rename("daily_trotro_trips")
    stops_df = stops_df.merge(counts, on="stop_id", how="left").fillna({"daily_trotro_trips": 0})
    tree = cKDTree(stops_df[["stop_lat", "stop_lon"]].to_numpy(dtype=float))
    trips_arr = stops_df["daily_trotro_trips"].to_numpy(dtype=float)
    audit = {
        "stops": int(len(stops_df)),
        "routes": int(trips_df["route_id"].nunique()),
        "trips": int(len(trips_df)),
    }
    print(f"  Loaded Accra GTFS: {audit['stops']} stops, {audit['routes']} routes, {audit['trips']} trips", flush=True)
    return tree, trips_arr, audit


def fetch_fast_overpass_pois() -> Dict[str, np.ndarray]:
    poi_cache = os.path.join(RAW_DIR, "accra_osm_pois.json")
    data = None

    if os.path.exists(poi_cache):
        print("  Loaded cached OSM POIs from data/raw/accra_osm_pois.json", flush=True)
        with open(poi_cache, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        ql = f"""[out:json][timeout:25];
(
  nwr["amenity"="fuel"]({SOUTH},{WEST},{NORTH},{EAST});
  nwr["amenity"="charging_station"]({SOUTH},{WEST},{NORTH},{EAST});
  node["highway"="crossing"]({SOUTH},{WEST},{NORTH},{EAST});
  node["highway"="traffic_signals"]({SOUTH},{WEST},{NORTH},{EAST});
  node["highway"="stop"]({SOUTH},{WEST},{NORTH},{EAST});
  nwr["shop"="car_repair"]({SOUTH},{WEST},{NORTH},{EAST});
);
out center tags;"""
        headers = {
            "User-Agent": "CarbonIQ-Accra-Research/3.0 (University of Ghana)",
            "Accept": "application/json, text/plain, */*",
        }
        mirrors = [
            "https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        ]
        for url in mirrors:
            try:
                t0 = time.perf_counter()
                print(f"  Querying Overpass POIs ({url})...", flush=True)
                r = requests.post(url, data={"data": ql}, headers=headers, timeout=35)
                if r.status_code == 200:
                    parsed = r.json()
                    if parsed.get("elements"):
                        data = parsed
                        with open(poi_cache, "w", encoding="utf-8") as fh:
                            json.dump(data, fh)
                        print(f"  Received {len(data['elements'])} real OSM POIs in {time.perf_counter()-t0:.1f}s", flush=True)
                        break
                print(f"  Mirror HTTP {r.status_code}, trying next...", flush=True)
            except Exception as exc:
                print(f"  Mirror failed ({exc}), trying next...", flush=True)

    buckets: Dict[str, list] = {"fuel": [], "cross": [], "stop": [], "repair": []}
    if data:
        for el in data.get("elements", []):
            lat = el.get("lat") if "lat" in el else el.get("center", {}).get("lat")
            lon = el.get("lon") if "lon" in el else el.get("center", {}).get("lon")
            if lat is None or lon is None:
                continue
            tags = el.get("tags", {})
            if tags.get("amenity") in ("fuel", "charging_station"):
                buckets["fuel"].append((float(lat), float(lon)))
            if tags.get("highway") in ("crossing", "traffic_signals"):
                buckets["cross"].append((float(lat), float(lon)))
            if tags.get("highway") == "stop":
                buckets["stop"].append((float(lat), float(lon)))
            if tags.get("shop") == "car_repair":
                buckets["repair"].append((float(lat), float(lon)))

    return {
        k: (np.array(v, dtype=float) if v else np.empty((0, 2), dtype=float))
        for k, v in buckets.items()
    }


def parse_osm_speed(raw_val, fallback: float) -> float:
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return fallback
    if isinstance(raw_val, list):
        raw_val = raw_val[0]
    digits = "".join(ch for ch in str(raw_val) if ch.isdigit() or ch == ".")
    return float(digits) if digits else fallback


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.overpass_rate_limit = False
    ox.settings.requests_timeout = 45

    aq_trees, aq_audit = fetch_zenodo_air_quality()
    gtfs_tree, gtfs_trips, gtfs_audit = fetch_accra_gtfs()

    graph_path = os.path.join(PROC_DIR, "accra_osm_drive.graphml")
    print("[3/4] Loading Greater Accra OpenStreetMap drivable graph...", flush=True)
    if os.path.exists(graph_path):
        print(f"  Loading saved GraphML from {graph_path}...", flush=True)
        G = ox.load_graphml(graph_path)
    else:
        try:
            G = ox.graph_from_bbox(bbox=(WEST, SOUTH, EAST, NORTH), network_type="drive", simplify=True)
        except TypeError:
            G = ox.graph_from_bbox(NORTH, SOUTH, EAST, WEST, network_type="drive", simplify=True)
        G = ox.truncate.largest_component(G, strongly=True)
        ox.save_graphml(G, graph_path)
        print(f"  Saved GraphML cache to {graph_path}", flush=True)

    print(f"  Real OSM Graph: {G.number_of_nodes()} intersections, {G.number_of_edges()} directed segments", flush=True)

    pois = fetch_fast_overpass_pois()
    poi_audit = {
        "fuel_and_ev": int(len(pois["fuel"])),
        "crossings_and_signals": int(len(pois["cross"])),
        "stop_signs": int(len(pois["stop"])),
        "car_repair_hubs": int(len(pois["repair"])),
    }
    print(f"  Real OSM POIs: {poi_audit}", flush=True)

    print("[4/4] Vectorized spatial join across all road segments...", flush=True)
    edges_list = list(G.edges(keys=True, data=True))
    n_e = len(edges_list)

    u_ids = np.empty(n_e, dtype=np.int64)
    v_ids = np.empty(n_e, dtype=np.int64)
    mid_coords = np.empty((n_e, 2), dtype=float)
    dists = np.empty(n_e, dtype=float)
    hws = []
    v_li = np.empty(n_e, dtype=float)
    v_raw = np.empty(n_e, dtype=float)

    for i, (u, v, _, data) in enumerate(edges_list):
        u_ids[i] = int(u)
        v_ids[i] = int(v)
        mid_coords[i, 0] = 0.5 * (float(G.nodes[u]["y"]) + float(G.nodes[v]["y"]))
        mid_coords[i, 1] = 0.5 * (float(G.nodes[u]["x"]) + float(G.nodes[v]["x"]))
        dists[i] = float(data.get("length", 50.0)) / 1000.0
        hw = data.get("highway", "unclassified")
        if isinstance(hw, list):
            hw = hw[0]
        hws.append(hw)
        v_lim = LI2519_LIMIT.get(hw, 50.0)
        v_li[i] = v_lim
        v_raw[i] = parse_osm_speed(data.get("maxspeed"), v_lim)

    aq_cols: Dict[str, np.ndarray] = {}
    for _, (tree, vals, vcol) in aq_trees.items():
        _, idxs = tree.query(mid_coords, k=1, workers=-1)
        aq_cols[vcol] = np.round(vals[idxs], 3)

    gtfs_hits = gtfs_tree.query_ball_point(mid_coords, r=0.35 / DEG_TO_KM, workers=-1)
    trotro_trips = np.array([gtfs_trips[h].sum() if h else 0.0 for h in gtfs_hits], dtype=float)

    fuel_detour = cKDTree(pois["fuel"]).query(mid_coords, k=1, workers=-1)[0] * DEG_TO_KM if len(pois["fuel"]) else np.full(n_e, 1.5)
    n_cross = np.array([len(h) for h in cKDTree(pois["cross"]).query_ball_point(mid_coords, r=0.15 / DEG_TO_KM, workers=-1)], dtype=int) if len(pois["cross"]) else np.zeros(n_e, dtype=int)
    n_stop = np.array([len(h) for h in cKDTree(pois["stop"]).query_ball_point(mid_coords, r=0.15 / DEG_TO_KM, workers=-1)], dtype=int) if len(pois["stop"]) else np.zeros(n_e, dtype=int)
    repair_dist = cKDTree(pois["repair"]).query(mid_coords, k=1, workers=-1)[0] * DEG_TO_KM if len(pois["repair"]) else np.full(n_e, 3.0)
    tow_eta = np.round(10.0 + (repair_dist / 25.0) * 60.0, 1)

    df_real = pd.DataFrame({
        "edge_id": np.arange(n_e, dtype=int),
        "u_osmid": u_ids,
        "v_osmid": v_ids,
        "highway": hws,
        "distance_km": np.round(dists, 4),
        "v_li2519_kmh": v_li,
        "v_osm_raw_kmh": v_raw,
        "gtfs_trotro_trips_350m": np.round(trotro_trips, 1),
        "fuel_ev_detour_km": np.round(fuel_detour, 3),
        "osm_crossings_signals": n_cross,
        "osm_stop_signs": n_stop,
        "repair_hub_dist_km": np.round(repair_dist, 3),
        "tow_eta_min": tow_eta,
        "mid_lat": np.round(mid_coords[:, 0], 6),
        "mid_lon": np.round(mid_coords[:, 1], 6),
        **aq_cols,
    })

    out_csv = os.path.join(PROC_DIR, "accra_osm_zenodo_gtfs_edges.csv")
    df_real.to_csv(out_csv, index=False)

    summary = {
        "bbox": {"north": NORTH, "south": SOUTH, "east": EAST, "west": WEST},
        "osm_nodes": int(G.number_of_nodes()),
        "osm_edges": int(G.number_of_edges()),
        "osm_overspeed_tags_count": int((df_real["v_osm_raw_kmh"] > df_real["v_li2519_kmh"]).sum()),
        "pois": poi_audit,
        "gtfs": gtfs_audit,
        "zenodo_11509913": aq_audit,
    }
    summary_path = os.path.join("data", "real_data_audit_summary.json")
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(f"\n[PASS] Finished in {time.perf_counter() - t_start:.1f}s -> saved:", flush=True)
    print(f"  - {out_csv} ({len(df_real)} edges)", flush=True)
    print(f"  - {graph_path}", flush=True)
    print(f"  - {summary_path}", flush=True)
    print("\nSummary statistics:", flush=True)
    print(df_real.describe().T[["count", "mean", "50%", "max"]].to_string(), flush=True)
    print("\nAudit JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

