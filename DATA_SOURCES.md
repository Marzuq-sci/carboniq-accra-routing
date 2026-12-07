# Data Sources, Attribution & Provenance Ledger (v2)

Every CSV table in data/ separates statutory and empirical ground truth from
calibrated synthetic scenario parameters via an explicit data_provenance column.

## 1. Statutory & Regulatory Sources (Ghana)

| Parameter | Primary Authority & Legal Instrument | Scope Used in Model |
| :--- | :--- | :--- |
| Speed Limits & Camera Fines | Road Traffic (Amendment) Act, 2025 (Act 1153); Road Traffic Regulations, 2026 (L.I. 2519, Regs. 211-212); Ghana Police MTTD TraffiTech-GH (live Nov 1, 2026) | 30 km/h schools/markets/health/worship zones; 50 km/h urban/feeder; 90 km/h highways; 100 km/h motorways; 10-25 penalty units at GHS 12/unit |
| Breakdown Clearance & Towing | National Road Safety Authority (NRSA) Compulsory Vehicle Towing Policy (effective Jan 2027) | <= 30 min clearance in urban centres; <= 60 min on highways |
| Public EV Charging Stations | Energy Commission of Ghana Public EV Registry & Kofa Swap & Go | IJANU 60 kW dual CCS2/GB/T (Dizengoff), POBAD (A&C Mall), TotalEnergies (Liberation Rd), Palace Mall (Spintex), Kempinski, Kofa Swap |

## 2. Railway Network Status (GRDA / GRCL, Late 2026)

| Corridor | Late-2026 Status | Attribution & Model Tag |
| :--- | :--- | :--- |
| Tema Harbour -- Afienya -- Adomi (96.7 km Standard Gauge) | Active daily passenger shuttles (launched Oct 1, 2025; GHS 15 Tema-Afienya) | ACTIVE_RAIL (GRDA) |
| Tema Community 1 -- Odaw (Circle) -- Accra Central (Narrow Gauge) | Limited scheduled service (2 trains/day Mon-Sat) | LIMITED_ACTIVE_RAIL (GRCL / GRDA) |
| Accra (Circle) -- Nsawam (Eastern Commuter Line) | Not running; infrastructure partly built (~17 months once funded, GRDA May 2026) | INACTIVE_RAIL (GRDA) |

## 3. Economic Numeraire & Synthetic Stress-Test Generation

* All edge cost components in src/data_loader.py share one dimensionally consistent
  economic numeraire: Ghana Cedis per trip (GHS/trip).
* Corridor distances follow OpenStreetMap (ODbL) and GhanaPostGPS geometry; PM2.5
  baselines follow empirical GAMA corridor medians (54.90 ug/m^3 hotspots, 34.26 ug/m^3
  interchanges, 16.75-32.0 ug/m^3 residential bypasses).
* Columns tagged CALIBRATED_SYNTHETIC and scaled networks produced by src/data_generator.py
  are stress-tested via a 200-trial Antithetic Monte Carlo sweep (+/- 25% log-normal noise).
