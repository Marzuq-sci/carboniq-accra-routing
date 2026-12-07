# Data Sources, Attribution & Provenance Ledger (v3.0 - 100% Real Public Data)

CarbonIQ v3.0 replaces all synthetic road geometry and corridor air-quality
assumptions with verifiable, publicly accessible Greater Accra empirical
datasets and late-2026 Ghanaian statutory instruments.

## 1. Public Empirical Datasets (Third-Party Open Data)

| Layer | Dataset & Primary Source | Access / Identifier | License | Coverage Used in CarbonIQ v3.0 |
| :--- | :--- | :--- | :--- | :--- |
| **Air Quality (PM2.5 & Black Carbon)** | Alli et al. (2023), *Science of the Total Environment* (University of Ghana / GAMA Air Pollution Study) | Zenodo Record `11509913` (`https://zenodo.org/records/11509913`) | CC-BY-4.0 | 4 high-resolution spatial CSV surfaces (`PM_Non-Har.csv`, `PM_Har.csv`, `BC_Non-Har.csv`, `BC_Har.csv`; 150,188 points each) capturing Harmattan vs. Non-Harmattan exposure |
| **Drivable Street Network** | OpenStreetMap Contributors via OSMnx (`graph_from_bbox`) | `https://www.openstreetmap.org/` (bbox `5.545-5.715 N`, `-0.300 to -0.130 E`) | ODbL 1.0 | 31,162 intersections and 80,387 directed street segments across Greater Accra; identifies 4,194 raw `maxspeed` tags exceeding L.I. 2519 limits |
| **Public Transit (Trotro) Schedules** | Accra Metropolitan Assembly (AMA) Dept. of Transport / Digital Transport for Africa (DT4A) / TUMI | Mobility Database `mdb-881` (`GTFS_Accra.zip`) | ODbL 1.0 | 4,171 stops, 277 routes, 554 trips joined within 350 m of every road segment to drive empirical BPR congestion |
| **Urban Points of Interest (POIs)** | Humanitarian OpenStreetMap Team (HOTOSM) Ghana Points of Interest via Humanitarian Data Exchange (HDX) + OSM GraphML intersection tags | `https://data.humdata.org/` (CKAN: `hotosm ghana points of interest`) | ODbL 1.0 | Real fuel/EV stations (`amenity=fuel/charging_station`), auto-repair recovery hubs (`shop=car_repair`), traffic signals, pedestrian crossings, and stop signs |

## 2. Statutory, Economic & Rail Benchmarks (Ghana, 2025-2026)

| Domain | Primary Authority & Instrument | Verified Parameters |
| :--- | :--- | :--- |
| **Speed Limits & Automated Enforcement** | Road Traffic (Amendment) Act, 2025 (Act 1153); Road Traffic Regulations, 2026 (L.I. 2519, Regs. 211-212); Ghana Police MTTD TraffiTech-GH (live Nov 1, 2026) | 30 km/h residential/school/market zones; 50 km/h urban arterials; 90 km/h highways; 100 km/h motorways; statutory fine tiers GHS 120 / 240 / 300 |
| **Breakdown Towing Clearance** | National Road Safety Authority (NRSA) Compulsory Vehicle Towing Policy (effective Jan 2027) | <= 30 min clearance in urban centres; <= 60 min on highways |
| **Energy & EV Charging Tariffs** | Public Utilities Regulatory Commission (PURC) Ghana Gazette (Apr 1, 2026); Energy Commission Public EV Registry; Dec 2026 Accra pump fuel prices | Gazetted `SLT-EV CHARGING` tariff GHS 2.016/kWh; unified economic numeraire in Ghana Cedis per trip (GHS/trip) |
| **Railway Corridors** | Ghana Railway Development Authority (GRDA) & Ghana Railway Company Ltd. (GRCL) | Active Tema-Mpakadan standard gauge (launched Oct 1, 2025; Tema-Afienya 23.7 km); limited narrow-gauge Tema-Accra (27.0 km); inactive Eastern Line Accra-Nsawam (34.5 km) |

## 3. Reproducibility & File Hygiene

- Large raw archives (`data/raw/`, `data/processed/`, `cache/`) are excluded from Git via `.gitignore` and regenerated on demand by running `python -m src.fetch_hdx_pois` and `python -m src.fetch_real_data`.
- Compact audit artifacts (`data/real_data_audit_summary.json` and `data/accra_real_contracted_corridors.csv`) are committed directly so reviewers can inspect and re-run Stage B/C/D immediately without external downloads.
