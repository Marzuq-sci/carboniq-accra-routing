"""
Fetch real Greater Accra OpenStreetMap POIs via HDX (Humanitarian Data Exchange)
HOTOSM Ghana Points of Interest export (ODbL, direct CDN download).
"""

from __future__ import annotations

import json
import os
import zipfile
from typing import List

import geopandas as gpd
import osmnx as ox
import requests

RAW_DIR = os.path.join("data", "raw")
GRAPH_PATH = os.path.join("data", "processed", "accra_osm_drive.graphml")
POI_CACHE = os.path.join(RAW_DIR, "accra_osm_pois.json")

NORTH, SOUTH, EAST, WEST = 5.715, 5.545, -0.130, -0.300


def extract_pois_from_cached_graph() -> List[dict]:
    if not os.path.exists(GRAPH_PATH):
        return []
    G = ox.load_graphml(GRAPH_PATH)
    elems: List[dict] = []
    for nid, d in G.nodes(data=True):
        hw = str(d.get("highway", "")).lower()
        if hw in ("traffic_signals", "crossing", "stop"):
            elems.append({
                "type": "node",
                "id": int(nid),
                "lat": float(d["y"]),
                "lon": float(d["x"]),
                "tags": {"highway": hw},
            })
    print(f"  [Local GraphML] Extracted {len(elems)} signal/crossing/stop nodes", flush=True)
    return elems


def find_hdx_hotosm_poi_url() -> tuple[str, str]:
    api = "https://data.humdata.org/api/3/action/package_search"
    params = {"q": "hotosm ghana points of interest", "rows": 10}
    print("  Querying HDX CKAN API for HOTOSM Ghana Points of Interest...", flush=True)
    r = requests.get(api, params=params, timeout=30)
    r.raise_for_status()
    results = r.json().get("result", {}).get("results", [])

    pkg = None
    for cand in results:
        title = str(cand.get("title", "")).lower()
        name = str(cand.get("name", "")).lower()
        if "points of interest" in title and ("ghana" in title or "gha" in name):
            pkg = cand
            break
    if pkg is None and results:
        pkg = results[0]
    if pkg is None:
        raise RuntimeError("Could not locate HOTOSM Ghana Points of Interest on HDX.")

    print(f"  Found HDX dataset: {pkg.get('title')} ({pkg.get('name')})", flush=True)
    resources = pkg.get("resources", [])

    def score_res(res: dict) -> int:
        fmt = str(res.get("format", "")).lower()
        url = str(res.get("download_url") or res.get("url") or "").lower()
        name = str(res.get("name", "")).lower()
        if "point" in name or "points" in url:
            bonus = 100
        elif "polygon" in name or "polygons" in url:
            bonus = 20
        else:
            bonus = 50
        if "geojson" in fmt or "geojson" in url:
            return bonus + 40
        if "geopackage" in fmt or "gpkg" in url:
            return bonus + 30
        if "shp" in fmt or "shp" in url:
            return bonus + 20
        return 0

    best = sorted(resources, key=score_res, reverse=True)[0]
    dl_url = best.get("download_url") or best.get("url")
    fname = best.get("name") or os.path.basename(dl_url.split("?")[0])
    print(f"  Selected resource: {fname} ({best.get('format')})", flush=True)
    return dl_url, fname


def download_and_extract_hdx_pois() -> List[dict]:
    os.makedirs(RAW_DIR, exist_ok=True)
    dl_url, _ = find_hdx_hotosm_poi_url()
    ext = ".zip" if ".zip" in dl_url.lower() else (".gpkg" if "gpkg" in dl_url.lower() else ".geojson")
    local_path = os.path.join(RAW_DIR, "hotosm_gha_pois" + ext)

    if not os.path.exists(local_path) or os.path.getsize(local_path) < 50_000:
        print(f"  Downloading {dl_url} ...", flush=True)
        with requests.get(dl_url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(local_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=512 * 1024):
                    if chunk:
                        fh.write(chunk)
        print(f"  Downloaded {os.path.getsize(local_path) / 1e6:.2f} MB -> {local_path}", flush=True)

    read_paths: List[str] = []
    if local_path.endswith(".zip"):
        ext_dir = os.path.join(RAW_DIR, "hotosm_gha_pois_extracted")
        os.makedirs(ext_dir, exist_ok=True)
        with zipfile.ZipFile(local_path, "r") as zf:
            zf.extractall(ext_dir)
        for root_d, _, files in os.walk(ext_dir):
            for f in files:
                if f.lower().endswith((".geojson", ".gpkg", ".shp")):
                    read_paths.append(os.path.join(root_d, f))
    else:
        read_paths.append(local_path)

    elems: List[dict] = []
    for rp in read_paths:
        print(f"  Reading {os.path.basename(rp)} clipped to Greater Accra bbox...", flush=True)
        gdf = gpd.read_file(rp, bbox=(WEST, SOUTH, EAST, NORTH))
        if gdf.empty:
            continue
        cols_lower = {c.lower(): c for c in gdf.columns}
        am_col = cols_lower.get("amenity")
        sh_col = cols_lower.get("shop")
        hw_col = cols_lower.get("highway")

        pts = gdf.geometry.to_crs(epsg=32630).centroid.to_crs(epsg=4326)
        for (_, row), pt in zip(gdf.iterrows(), pts):
            tags = {}
            if am_col and str(row[am_col]).lower() in ("fuel", "charging_station"):
                tags["amenity"] = str(row[am_col]).lower()
            if sh_col and str(row[sh_col]).lower() in ("car_repair", "tyres", "car_parts"):
                tags["shop"] = "car_repair"
            if hw_col and str(row[hw_col]).lower() in ("crossing", "traffic_signals", "stop"):
                tags["highway"] = str(row[hw_col]).lower()
            if tags:
                elems.append({
                    "type": "node",
                    "lat": float(pt.y),
                    "lon": float(pt.x),
                    "tags": tags,
                })

    print(f"  [HDX HOTOSM OK] Extracted {len(elems)} real Greater Accra POIs", flush=True)
    return elems


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    elems = extract_pois_from_cached_graph()
    elems.extend(download_and_extract_hdx_pois())

    seen = set()
    dedup = []
    for el in elems:
        lat, lon = el.get("lat"), el.get("lon")
        if lat is None or lon is None:
            continue
        key = (round(float(lat), 5), round(float(lon), 5), tuple(sorted(el.get("tags", {}).items())))
        if key not in seen:
            seen.add(key)
            dedup.append(el)

    counts = {
        "fuel_and_ev": sum(1 for e in dedup if e["tags"].get("amenity") in ("fuel", "charging_station")),
        "crossings_and_signals": sum(1 for e in dedup if e["tags"].get("highway") in ("crossing", "traffic_signals")),
        "stop_signs": sum(1 for e in dedup if e["tags"].get("highway") == "stop"),
        "car_repair_hubs": sum(1 for e in dedup if e["tags"].get("shop") == "car_repair"),
    }
    with open(POI_CACHE, "w", encoding="utf-8") as fh:
        json.dump({"elements": dedup}, fh)

    print(f"[PASS] Saved {len(dedup)} deduplicated real OSM POIs to {POI_CACHE}", flush=True)
    print(f"       Breakdown: {counts}", flush=True)


if __name__ == "__main__":
    main()
