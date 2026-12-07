# CarbonIQ v3.0: Law-Compliant Urban Routing, MILP/QUBO/VNA Scaling & Multi-Modal Decarbonization (Greater Accra)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marzuq-sci/carboniq-accra-routing/blob/main/notebooks/02_Algorithm_Benchmark_Colab.ipynb)

Publication-grade, 100% real-data routing and decarbonization benchmark for Greater Accra, Ghana.
Evaluates **80,387 real OpenStreetMap street segments** joined with **Alli et al. (2023) Zenodo PM2.5 & Black Carbon grids**, **Accra GTFS trotro demand**, and **HDX HOTOSM Ghana POIs** under Ghana's **Act 1153 / L.I. 2519** speed caps, **TraffiTech-GH** enforcement, **NRSA Jan 2027** towing clearance, and **GRDA** rail counterfactuals.

---

## Repository Map for Auditors

```text
carboniq-accra-routing/
|-- data/
|   |-- real_data_audit_summary.json          # Committed audit ledger (31,162 nodes, 80,387 edges, GTFS, Zenodo)
|   |-- accra_real_contracted_corridors.csv   # Committed real contracted Madina->Circle subgraph (Stage B/C)
|   |-- ghana_speed_limits_and_towing.csv     # Act 1153 / L.I. 2519 & NRSA statutory schedule
|   |-- fuel_and_ev_stations_accra.csv        # Energy Commission EV registry reference
|-- src/
|   |-- fetch_hdx_pois.py                     # Step 1a: Fetches real OSM POIs via HDX HOTOSM + local GraphML
|   |-- fetch_real_data.py                    # Step 1b: Joins OSM + Zenodo 11509913 + Accra GTFS + POIs
|   |-- real_accra_benchmark.py               # Step 2: Runs Stages A, B, C, D & exports publication figures
|   |-- data_loader.py                        # Unified GHS/trip economic cost model & compliance auditor
|   |-- baseline_ridehail.py                  # Fair two-tier ride-hailing proxies (Raw vs. Law-Compliant)
|   |-- baseline_classical.py                 # Greedy Nearest-Neighbour & Edge-Based Line-Graph Dijkstra
|   |-- baseline_milp.py                      # Certified exact classical fleet solver (HiGHS MILP)
|   |-- qubo_compiler.py                      # Canonical QUBO compiler, Exact 2^N, multi-seed SA & audit
|   |-- vna_solver.py                         # Autoregressive PyTorch GRU Variational Neural Annealing (VNA)
|-- tests/
|   |-- test_routing_suite.py                 # Automated unit & mathematical equivalence verification
|-- DATA_SOURCES.md                           # Complete dataset licenses, DOIs & statutory provenance ledger
|-- CITATION.cff                              # Machine-readable academic citation metadata (v3.0.0)

# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify mathematical & compliance invariants (Dijkstra == Exact QUBO == HiGHS MILP)
python tests/test_routing_suite.py

# 3. Fetch & spatially join live Greater Accra public datasets (OSM, Zenodo 11509913, Accra GTFS, HDX POIs)
python -m src.fetch_real_data
python -m src.fetch_hdx_pois
python -m src.fetch_real_data

# 4. Run full 4-stage empirical benchmark (Stage A City-Wide, Stage B MILP/QUBO/VNA, Stage C Antithetic MC, Stage D GRDA Rail)
python -m src.real_accra_benchmark

Set-Location "C:\Projects\carboniq-accra-routing"

# 1. Confirm Step 1 & 2 files exist before proceeding
Test-Path .\src\real_accra_benchmark.py, .\DATA_SOURCES.md

# 2. Write README.md cleanly (using ~~~ fences so PowerShell here-string closes intact)
@'
# CarbonIQ v3.0: Law-Compliant Urban Routing, MILP/QUBO/VNA Scaling & Multi-Modal Decarbonization (Greater Accra)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marzuq-sci/carboniq-accra-routing/blob/main/notebooks/02_Algorithm_Benchmark_Colab.ipynb)

Publication-grade, 100% real-data routing and decarbonization benchmark for Greater Accra, Ghana.
Evaluates **80,387 real OpenStreetMap street segments** joined with **Alli et al. (2023) Zenodo PM2.5 & Black Carbon grids**, **Accra GTFS trotro demand**, and **HDX HOTOSM Ghana POIs** under Ghana's **Act 1153 / L.I. 2519** speed caps, **TraffiTech-GH** enforcement, **NRSA Jan 2027** towing clearance, and **GRDA** rail counterfactuals.

---

## Repository Map for Auditors

~~~text
carboniq-accra-routing/
|-- data/
|   |-- real_data_audit_summary.json          # Committed audit ledger (31,162 nodes, 80,387 edges, GTFS, Zenodo)
|   |-- accra_real_contracted_corridors.csv   # Committed real contracted Madina->Circle subgraph (Stage B/C)
|   |-- ghana_speed_limits_and_towing.csv     # Act 1153 / L.I. 2519 & NRSA statutory schedule
|   |-- fuel_and_ev_stations_accra.csv        # Energy Commission EV registry reference
|-- src/
|   |-- fetch_hdx_pois.py                     # Step 1a: Fetches real OSM POIs via HDX HOTOSM + local GraphML
|   |-- fetch_real_data.py                    # Step 1b: Joins OSM + Zenodo 11509913 + Accra GTFS + POIs
|   |-- real_accra_benchmark.py               # Step 2: Runs Stages A, B, C, D & exports publication figures
|   |-- data_loader.py                        # Unified GHS/trip economic cost model & compliance auditor
|   |-- baseline_ridehail.py                  # Fair two-tier ride-hailing proxies (Raw vs. Law-Compliant)
|   |-- baseline_classical.py                 # Greedy Nearest-Neighbour & Edge-Based Line-Graph Dijkstra
|   |-- baseline_milp.py                      # Certified exact classical fleet solver (HiGHS MILP)
|   |-- qubo_compiler.py                      # Canonical QUBO compiler, Exact 2^N, multi-seed SA & audit
|   |-- vna_solver.py                         # Autoregressive PyTorch GRU Variational Neural Annealing (VNA)
|-- tests/
|   |-- test_routing_suite.py                 # Automated unit & mathematical equivalence verification
|-- DATA_SOURCES.md                           # Complete dataset licenses, DOIs & statutory provenance ledger
|-- CITATION.cff                              # Machine-readable academic citation metadata (v3.0.0)
~~~

---

## Step-by-Step Reproducibility Guide

~~~bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify mathematical & compliance invariants (Dijkstra == Exact QUBO == HiGHS MILP)
python tests/test_routing_suite.py

# 3. Fetch & spatially join live Greater Accra public datasets (OSM, Zenodo 11509913, Accra GTFS, HDX POIs)
python -m src.fetch_real_data
python -m src.fetch_hdx_pois
python -m src.fetch_real_data

# 4. Run full 4-stage empirical benchmark (Stage A City-Wide, Stage B MILP/QUBO/VNA, Stage C Antithetic MC, Stage D GRDA Rail)
python -m src.real_accra_benchmark
~~~

Generated tables and figures are written to `results/`:
- `results/real_stageA_citywide_od.csv` (10 real Accra O-D pairs x Harmattan & Non-Harmattan)
- `results/real_stageB_milp_qubo_vna.csv` (HiGHS MILP vs. Exact 2^N vs. 10-seed SA vs. 5-seed PyTorch VNA)
- `results/real_stageC_monte_carlo.json` (200-trial Antithetic Monte Carlo sensitivity check)
- `results/real_stageD_grda_rail.csv` (Empirical GRDA modal-shift counterfactuals)
- `results/figures/fig_real_accra_benchmark.pdf` (3-panel publication figure)

---

## Authors (University of Ghana)

- **Marzuq Yussif Etsie Adam** (`myeadam@st.ug.edu.gh` | ORCID: `0009-0003-3230-3663`)
- **Ryan Nii Akwei Brown** (`rnabrown001@st.ug.edu.gh`)
- **Wisdom Nana-Abena Ogbonna** (`wnogbonna@st.ug.edu.gh`)
- **Nadia Olabimpe Ibrahim** (`noibrahim@st.ug.edu.gh`)
- **Sakibu Mumuni** (`smumuni022@st.ug.edu.gh`)
- **Jeremy Elikplim Komla Azumah** (`jekazumah001@st.ug.edu.gh`)

---

## Data Sources & Acknowledgments

We gratefully acknowledge the researchers, civic agencies, and open-data communities whose public datasets make this Greater Accra benchmark fully reproducible:

- **Air Quality Surfaces (PM2.5 & Black Carbon):** A. S. Alli et al. (2023), *Science of the Total Environment* / University of Ghana GAMA Air Pollution Study, Zenodo Record `11509913` (`https://zenodo.org/records/11509913`, CC-BY-4.0).
- **Road Network & Points of Interest:** OpenStreetMap contributors (`https://www.openstreetmap.org/`, ODbL 1.0) accessed via `OSMnx`, and the Humanitarian OpenStreetMap Team (HOTOSM) Ghana Points of Interest dataset hosted on the Humanitarian Data Exchange (`https://data.humdata.org/`, ODbL 1.0).
- **Public Transit Schedules:** Accra Metropolitan Assembly (AMA) Department of Transport, Digital Transport for Africa (DT4A), TUMI, and MobilityData (`mdb-881`, Accra GTFS, ODbL 1.0).
- **Regulatory, Tariff & Rail Records:** Parliament of Ghana & Ministry of Transport (Act 1153 & L.I. 2519), Ghana Police Service MTTD (TraffiTech-GH), National Road Safety Authority (NRSA), Public Utilities Regulatory Commission (PURC), Energy Commission of Ghana, and Ghana Railway Development Authority (GRDA).
- **Algorithmic Foundations:** HiGHS open-source MILP solver (`scipy.optimize.milp`) and Variational Neural Annealing (Hibat-Allah et al., *Nature Machine Intelligence*, 2021).

See [`DATA_SOURCES.md`](DATA_SOURCES.md) for the complete provenance ledger and parameter table.
