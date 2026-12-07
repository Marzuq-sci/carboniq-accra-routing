"""Automated verification tests for CarbonIQ v2 (Fair Baselines, MILP, QUBO, Monte Carlo)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import EconomicCostConfig, load_accra_network
from src.data_generator import generate_layered_accra_corridor
from src.baseline_ridehail import solve_ridehail_compliant_eta, solve_ridehail_unclamped_eta
from src.baseline_classical import solve_edge_based_dijkstra
from src.baseline_milp import solve_fleet_milp_exact
from src.qubo_compiler import solve_single_vehicle_qubo_exact
from src.scenario_sweeps import run_antithetic_monte_carlo_robustness


def run_tests() -> None:
    road_segments, rail_segments = load_accra_network("data")
    assert len(road_segments) == 17, f"Expected 17 road segments, got {len(road_segments)}"
    assert len(rail_segments) == 3, f"Expected 3 rail corridors, got {len(rail_segments)}"

    cfg = EconomicCostConfig()
    r_unclamped = solve_ridehail_unclamped_eta(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg)
    r_compliant = solve_ridehail_compliant_eta(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg)
    r_dijk = solve_edge_based_dijkstra(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg)
    r_qubo = solve_single_vehicle_qubo_exact(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg)
    r_milp1 = solve_fleet_milp_exact(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg, num_vehicles=1)
    r_milp3 = solve_fleet_milp_exact(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg, num_vehicles=3)

    assert not r_unclamped["fully_compliant"]
    assert r_compliant["turn_violations"] == 0
    assert r_dijk["fully_compliant"]
    assert r_qubo["edge_ids"] == r_dijk["edge_ids"]
    assert abs(r_milp1["optimal_objective_ghs"] - r_dijk["total_cost_ghs"]) < 1e-3
    assert r_milp3["feasible"]

    gen_segs, g_orig, g_dest = generate_layered_accra_corridor(num_layers=4, nodes_per_layer=3, seed=42)
    assert len(gen_segs) > 10
    assert solve_fleet_milp_exact(gen_segs, g_orig, g_dest, cfg, num_vehicles=3)["feasible"]

    mc = run_antithetic_monte_carlo_robustness(road_segments, "Madina", "Adjen_Kotoku_BSF", cfg, num_trials=40)
    assert mc["route_stability_pct"] > 50.0
    print("ALL CARBONIQ v2 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
