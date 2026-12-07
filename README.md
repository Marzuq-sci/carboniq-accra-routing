# CarbonIQ v2: Law-Compliant Urban Routing, MILP/QUBO/VNA Scaling & Multi-Modal Decarbonization (Greater Accra)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marzuq-sci/carboniq-accra-routing/blob/main/notebooks/02_Algorithm_Benchmark_Colab.ipynb)

Reproducible CSV suite, seeded synthetic generator (src/data_generator.py), unified GHS/trip
cost compiler, fair two-tier ride-hailing baselines, exact HiGHS MILP fleet benchmark,
multi-seed QUBO/VNA feasibility audits, graph-coupled counterfactuals, and 200-trial Antithetic
Monte Carlo sensitivity analysis.

## Authors (University of Ghana)

* Marzuq Yussif Etsie Adam (myeadam@st.ug.edu.gh | ORCID: 0009-0003-3230-3663)
* Ryan Nii Akwei Brown (rnabrown001@st.ug.edu.gh)
* Wisdom Nana-Abena Ogbonna (wnogbonna@st.ug.edu.gh)
* Nadia Olabimpe Ibrahim (noibrahim@st.ug.edu.gh)
* Sakibu Mumuni (smumuni022@st.ug.edu.gh)
* Jeremy Elikplim Komla Azumah (jekazumah001@st.ug.edu.gh)

## Quickstart

~~~bash
pip install -r requirements.txt
python tests/test_routing_suite.py
python -m src.scenario_sweeps
~~~
