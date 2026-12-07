"""Reviewer-2-proofed experimental harness: scaling vs MILP, graph-coupled counterfactuals & Antithetic MC."""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np

from .data_loader import CorridorSegment, EconomicCostConfig, clone_segment, load_accra_network
from .baseline_ridehail import solve_ridehail_compliant_eta, solve_ridehail_unclamped_eta
from .baseline_classical import solve_edge_based_dijkstra, solve_greedy_nearest_neighbour
from .baseline_milp import solve_fleet_milp_exact
from .qubo_compiler import (
    audit_fleet_bitvector,
    build_multi_vehicle_qubo,
    solve_qubo_sa,
    solve_single_vehicle_qubo_exact,
    solve_single_vehicle_qubo_sa,
)
from .vna_solver import HAS_TORCH, solve_qubo_vna, solve_single_vehicle_vna


def run_multi_seed_scaling_benchmark(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    fleet_sizes: List[int],
    num_seeds: int = 10,
    run_vna: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, List[float]]]:
    rows: List[Dict[str, object]] = []
    traces: Dict[str, List[float]] = {}

    for K in fleet_sizes:
        milp_res = solve_fleet_milp_exact(road_segments, origin, destination, cfg, num_vehicles=K)
        opt_e = float(milp_res["optimal_objective_ghs"])
        n_vars = int(milp_res["num_route_vars"])
        Q_f, off_f, A, b = build_multi_vehicle_qubo(road_segments, origin, destination, cfg, num_vehicles=K)

        rows.append({
            "K": K,
            "N_vars": n_vars,
            "solver": "HiGHS MILP (Exact)",
            "feasibility_pct": 100.0,
            "mean_energy_ghs": round(opt_e, 2),
            "std_energy_ghs": 0.0,
            "gap_pct": 0.0,
            "mean_runtime_ms": round(float(milp_res["runtime_ms"]), 2),
        })

        sa_energies, sa_feas, sa_times = [], 0, []
        for s in range(num_seeds):
            t0 = time.perf_counter()
            z, e, tr = solve_qubo_sa(Q_f, off_f, sweeps=300, restarts=16, seed=100 + s)
            sa_times.append((time.perf_counter() - t0) * 1000.0)
            aud = audit_fleet_bitvector(z, road_segments, A, b, K)
            if aud["feasible"]:
                sa_feas += 1
                sa_energies.append(e)
            if s == 0 and K == 3:
                traces["sa_K3"] = tr

        sa_mean = float(np.mean(sa_energies)) if sa_energies else float("nan")
        sa_std = float(np.std(sa_energies, ddof=1)) if len(sa_energies) > 1 else 0.0
        sa_gap = 100.0 * (sa_mean - opt_e) / max(opt_e, 1e-6) if sa_energies else float("nan")
        rows.append({
            "K": K,
            "N_vars": n_vars,
            "solver": f"QUBO SA ({num_seeds} seeds)",
            "feasibility_pct": round(100.0 * sa_feas / num_seeds, 1),
            "mean_energy_ghs": round(sa_mean, 2) if sa_energies else "INFEASIBLE",
            "std_energy_ghs": round(sa_std, 2) if sa_energies else "N/A",
            "gap_pct": round(sa_gap, 2) if sa_energies else "N/A",
            "mean_runtime_ms": round(float(np.mean(sa_times)), 2),
        })

        if run_vna and HAS_TORCH:
            vna_energies, vna_feas, vna_times = [], 0, []
            for s in range(num_seeds):
                t0 = time.perf_counter()
                z, e, tr = solve_qubo_vna(Q_f, off_f, n_warmup=60, n_anneal_steps=100, seed=200 + s)
                vna_times.append((time.perf_counter() - t0) * 1000.0)
                aud = audit_fleet_bitvector(z, road_segments, A, b, K)
                if aud["feasible"]:
                    vna_feas += 1
                    vna_energies.append(e)
                if s == 0 and K == 3:
                    traces["vna_K3"] = tr

            vna_mean = float(np.mean(vna_energies)) if vna_energies else float("nan")
            vna_std = float(np.std(vna_energies, ddof=1)) if len(vna_energies) > 1 else 0.0
            vna_gap = 100.0 * (vna_mean - opt_e) / max(opt_e, 1e-6) if vna_energies else float("nan")
            rows.append({
                "K": K,
                "N_vars": n_vars,
                "solver": f"PyTorch VNA ({num_seeds} seeds)",
                "feasibility_pct": round(100.0 * vna_feas / num_seeds, 1),
                "mean_energy_ghs": round(vna_mean, 2) if vna_energies else "INFEASIBLE",
                "std_energy_ghs": round(vna_std, 2) if vna_energies else "N/A",
                "gap_pct": round(vna_gap, 2) if vna_energies else "N/A",
                "mean_runtime_ms": round(float(np.mean(vna_times)), 2),
            })

    return rows, traces


def run_graph_coupled_counterfactuals(
    road_segments: List[CorridorSegment],
    rail_segments: List[CorridorSegment],
    cfg: EconomicCostConfig,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for detour_km in [0.25, 0.75, 1.50, 3.00, 6.00]:
        mod_roads = [clone_segment(s, fuel_station_detour_km=detour_km) for s in road_segments]
        rep = solve_edge_based_dijkstra(mod_roads, "Circle_Neoplan", "Adjen_Kotoku_BSF", cfg)
        deadhead_day = 2.0 * detour_km * 500.0
        rows.append({
            "experiment": "coupled_station_spacing",
            "scenario": f"{detour_km:.2f}_km",
            "metric_a": rep["total_cost_ghs"],
            "metric_b": round((deadhead_day * 0.245 * 300.0) / 1000.0, 2),
            "metric_c": round((deadhead_day * 0.062 * 300.0) / 1000.0, 2),
            "notes": rep["route_str"],
        })

    q_cap = 45.0
    for dens in [15, 30, 45, 60, 75, 90]:
        iota_bpr = 1.0 + 0.15 * ((dens / q_cap) ** 4)
        mod_roads = []
        for s in road_segments:
            if s.from_node == "Circle_Neoplan" and s.to_node == "Achimota":
                tau_free = s.distance_km / s.speed_limit_kmh
                mod_roads.append(clone_segment(s, commercial_veh_per_km=float(dens), tau_observed_hr=tau_free * iota_bpr))
            else:
                mod_roads.append(s)
        rep = solve_edge_based_dijkstra(mod_roads, "Circle_Neoplan", "Adjen_Kotoku_BSF", cfg)
        diesel_pkm = 92.0 * (0.65 + 0.35 * iota_bpr)
        ev40_pkm = 0.60 * diesel_pkm + 0.40 * 28.0
        rows.append({
            "experiment": "coupled_bpr_density",
            "scenario": f"{dens}_veh_km",
            "metric_a": round(iota_bpr, 3),
            "metric_b": round(diesel_pkm, 2),
            "metric_c": round(ev40_pkm, 2),
            "notes": f"Route={rep['route_str']} (GHS {rep['total_cost_ghs']})",
        })

    road_co2_map = {
        "Tema-Mpakadan Std Gauge (DMU)": 109.0,
        "Accra-Tema Narrow Gauge Rail": 112.0,
        "Accra-Nsawam Eastern Commuter": 108.0,
    }
    road_pm25_map = {
        "Tema-Mpakadan Std Gauge (DMU)": 0.042,
        "Accra-Tema Narrow Gauge Rail": 0.048,
        "Accra-Nsawam Eastern Commuter": 0.046,
    }
    for mode_label, allowed_statuses in [
        ("Road_Only", set()),
        ("Active_Rail_Only", {"ACTIVE_RAIL"}),
        ("Full_GRDA_Reactivation", {"ACTIVE_RAIL", "LIMITED_ACTIVE_RAIL", "INACTIVE_RAIL"}),
    ]:
        active_rails = [r for r in rail_segments if r.rail_status in allowed_statuses]
        mm_graph = list(road_segments) + active_rails
        rep_nsawam = solve_edge_based_dijkstra(mm_graph, "Circle_Neoplan", "Nsawam", cfg)
        rep_tema = solve_edge_based_dijkstra(mm_graph, "Circle_Neoplan", "Tema_Harbour", cfg)
        saved_tco2_yr = 0.0
        saved_pm25_day = 0.0
        for r in active_rails:
            diverted = r.daily_pax_demand * r.distance_km * 0.35
            saved_tco2_yr += (diverted * (road_co2_map[r.corridor_name] - r.co2_g_per_pkm) * 300.0) / 1e6
            saved_pm25_day += (diverted * (road_pm25_map[r.corridor_name] - 0.008)) / 1000.0
        rows.append({
            "experiment": "coupled_grda_rail",
            "scenario": mode_label,
            "metric_a": round(saved_tco2_yr, 1),
            "metric_b": round(saved_pm25_day, 2),
            "metric_c": round(float(rep_nsawam["total_cost_ghs"]) + float(rep_tema["total_cost_ghs"]), 2),
            "notes": f"Nsawam={rep_nsawam['route_str']} | Tema={rep_tema['route_str']}",
        })

    return rows


def run_antithetic_monte_carlo_robustness(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    num_trials: int = 200,
    sigma_lognorm: float = 0.25,
    seed: int = 2026,
) -> Dict[str, object]:
    assert num_trials % 2 == 0, "num_trials must be even for antithetic pairing"
    rng = np.random.default_rng(seed)
    half = num_trials // 2
    n_e = len(road_segments)

    Z_pos = rng.standard_normal((half, n_e, 3))
    Z_all = np.concatenate([Z_pos, -Z_pos], axis=0)
    mults = np.exp(sigma_lognorm * Z_all - 0.5 * (sigma_lognorm ** 2))

    base_rep = solve_edge_based_dijkstra(road_segments, origin, destination, cfg)
    base_route = tuple(base_rep["edge_ids"])

    opt_costs, slcp_savings_pct = [], []
    stable_count = 0

    for t in range(num_trials):
        perturbed = []
        for idx, s in enumerate(road_segments):
            m_air, m_tow, m_fric = mults[t, idx]
            perturbed.append(
                clone_segment(
                    s,
                    pm25_ug_m3=max(5.0, s.pm25_ug_m3 * float(m_air)),
                    nox_ug_m3=max(5.0, s.nox_ug_m3 * float(m_air)),
                    towing_eta_min=max(5.0, s.towing_eta_min * float(m_tow)),
                    police_checkpoints=max(0, int(round(s.police_checkpoints * float(m_fric)))),
                    pedestrian_crossings=max(0, int(round(s.pedestrian_crossings * float(m_fric)))),
                    stop_signs=max(0, int(round(s.stop_signs * float(m_fric)))),
                )
            )
        rep_opt = solve_edge_based_dijkstra(perturbed, origin, destination, cfg)
        rep_eta = solve_ridehail_compliant_eta(perturbed, origin, destination, cfg)
        c_opt = float(rep_opt["total_cost_ghs"])
        c_eta = float(rep_eta["total_cost_ghs"])
        opt_costs.append(c_opt)
        slcp_savings_pct.append(100.0 * (c_eta - c_opt) / max(c_eta, 1e-6))
        if tuple(rep_opt["edge_ids"]) == base_route:
            stable_count += 1

    pair_savings = 0.5 * (np.array(slcp_savings_pct[:half]) + np.array(slcp_savings_pct[half:]))
    mean_save = float(np.mean(pair_savings))
    sem_save = float(np.std(pair_savings, ddof=1) / np.sqrt(half))
    arr_opt = np.array(opt_costs)

    return {
        "num_trials": num_trials,
        "sampling_method": "Antithetic Log-Normal (sigma=0.25)",
        "route_stability_pct": round(100.0 * stable_count / num_trials, 1),
        "mean_opt_cost_ghs": round(float(np.mean(arr_opt)), 2),
        "p95_tail_cost_ghs": round(float(np.percentile(arr_opt, 95)), 2),
        "mean_cost_reduction_vs_compliant_eta_pct": round(mean_save, 2),
        "ci95_halfwidth_pct": round(1.96 * sem_save, 2),
        "sem_pct": round(sem_save, 3),
    }


def run_full_benchmark_suite(
    data_dir: str = "data",
    results_dir: str = "results",
    run_vna: bool = True,
    num_seeds: int = 10,
    mc_trials: int = 200,
) -> Dict[str, object]:
    os.makedirs(results_dir, exist_ok=True)
    road_segments, rail_segments = load_accra_network(data_dir)
    cfg = EconomicCostConfig()
    origin, destination = "Madina", "Adjen_Kotoku_BSF"

    single_reports = [
        solve_ridehail_unclamped_eta(road_segments, origin, destination, cfg),
        solve_ridehail_compliant_eta(road_segments, origin, destination, cfg),
        solve_greedy_nearest_neighbour(road_segments, origin, destination, cfg),
        solve_edge_based_dijkstra(road_segments, origin, destination, cfg),
        solve_single_vehicle_qubo_exact(road_segments, origin, destination, cfg),
        solve_single_vehicle_qubo_sa(road_segments, origin, destination, cfg, seed=42),
    ]
    if run_vna and HAS_TORCH:
        single_reports.append(solve_single_vehicle_vna(road_segments, origin, destination, cfg, seed=42))

    all_keys: List[str] = []
    for r in single_reports:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(os.path.join(results_dir, "algorithm_comparison_summary.csv"), "w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, fieldnames=all_keys, restval="")
        w.writeheader()
        for r in single_reports:
            rc = dict(r)
            rc["edge_ids"] = "|".join(str(x) for x in r["edge_ids"])
            w.writerow(rc)

    scaling_rows, traces = run_multi_seed_scaling_benchmark(
        road_segments, origin, destination, cfg, fleet_sizes=[1, 3, 6, 10], num_seeds=num_seeds, run_vna=run_vna
    )
    with open(os.path.join(results_dir, "scaling_milp_qubo_vna.csv"), "w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scaling_rows[0].keys()))
        w.writeheader()
        w.writerows(scaling_rows)

    cf_rows = run_graph_coupled_counterfactuals(road_segments, rail_segments, cfg)
    with open(os.path.join(results_dir, "scenario_sweeps_results.csv"), "w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cf_rows[0].keys()))
        w.writeheader()
        w.writerows(cf_rows)

    mc_summary = run_antithetic_monte_carlo_robustness(road_segments, origin, destination, cfg, num_trials=mc_trials)
    with open(os.path.join(results_dir, "monte_carlo_robustness.json"), "w", encoding="ascii") as fh:
        json.dump(mc_summary, fh, indent=2)
        fh.write("\n")

    with open(os.path.join(results_dir, "convergence_traces.json"), "w", encoding="ascii") as fh:
        json.dump(traces, fh)

    return {
        "single_vehicle": single_reports,
        "scaling": scaling_rows,
        "counterfactuals": cf_rows,
        "monte_carlo": mc_summary,
    }


if __name__ == "__main__":
    out = run_full_benchmark_suite(run_vna=HAS_TORCH, num_seeds=10, mc_trials=200)
    print("Saved all v2 CSV/JSON summaries into results/.")
