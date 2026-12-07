"""Certified exact classical fleet benchmark via HiGHS MILP (scipy.optimize.milp)."""

from __future__ import annotations

import time
from typing import Dict, List
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .data_loader import CorridorSegment, EconomicCostConfig, evaluate_segment_cost


def solve_fleet_milp_exact(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    num_vehicles: int = 3,
    herd_penalty_ghs: float = 35.0,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    nodes = sorted(set([s.from_node for s in road_segments] + [s.to_node for s in road_segments]))
    node_idx = {name: i for i, name in enumerate(nodes)}
    eid_to_pos = {s.edge_id: idx for idx, s in enumerate(road_segments)}

    n_nodes = len(nodes)
    n_edges = len(road_segments)
    n_x = num_vehicles * n_edges

    pair_list = [(k1, k2) for k1 in range(num_vehicles) for k2 in range(k1 + 1, num_vehicles)]
    n_y = len(pair_list) * n_edges
    n_vars = n_x + n_y

    costs = np.array([evaluate_segment_cost(s, cfg)["total_cost_ghs"] for s in road_segments], dtype=float)
    c_obj = np.zeros(n_vars, dtype=float)
    for k in range(num_vehicles):
        c_obj[k * n_edges : (k + 1) * n_edges] = costs
    c_obj[n_x:] = herd_penalty_ghs

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_x] = 1

    rows, lbs, ubs = [], [], []
    b_vec = np.zeros(n_nodes, dtype=float)
    b_vec[node_idx[origin]] = 1.0
    b_vec[node_idx[destination]] = -1.0

    for k in range(num_vehicles):
        for i in range(n_nodes):
            row = np.zeros(n_vars, dtype=float)
            for pos, s in enumerate(road_segments):
                if node_idx[s.from_node] == i:
                    row[k * n_edges + pos] += 1.0
                if node_idx[s.to_node] == i:
                    row[k * n_edges + pos] -= 1.0
            rows.append(row)
            lbs.append(b_vec[i])
            ubs.append(b_vec[i])

    if cfg.enforce_turn_restrictions:
        for pos, s in enumerate(road_segments):
            if s.turn_restriction_type == "NO_UTURN" and s.banned_next_edge_id in eid_to_pos:
                q_pos = eid_to_pos[s.banned_next_edge_id]
                for k in range(num_vehicles):
                    row = np.zeros(n_vars, dtype=float)
                    row[k * n_edges + pos] = 1.0
                    row[k * n_edges + q_pos] = 1.0
                    rows.append(row)
                    lbs.append(-np.inf)
                    ubs.append(1.0)

    y_idx = n_x
    for k1, k2 in pair_list:
        for e in range(n_edges):
            row = np.zeros(n_vars, dtype=float)
            row[k1 * n_edges + e] = 1.0
            row[k2 * n_edges + e] = 1.0
            row[y_idx] = -1.0
            rows.append(row)
            lbs.append(-np.inf)
            ubs.append(1.0)
            y_idx += 1

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(np.vstack(rows), lbs, ubs),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")

    x_sol = np.rint(res.x[:n_x]).astype(int)
    routes = []
    edge_counts: Dict[int, int] = {}
    for k in range(num_vehicles):
        sl = x_sol[k * n_edges : (k + 1) * n_edges]
        eids = [road_segments[i].edge_id for i, v in enumerate(sl) if v == 1]
        routes.append(eids)
        for eid in eids:
            edge_counts[eid] = edge_counts.get(eid, 0) + 1

    overlap_pairs = sum(cnt * (cnt - 1) // 2 for cnt in edge_counts.values())
    return {
        "solver": "HiGHS MILP (Exact OR)",
        "num_vehicles": num_vehicles,
        "num_route_vars": n_x,
        "optimal_objective_ghs": round(float(res.fun), 4),
        "feasible": True,
        "overlap_pairs": int(overlap_pairs),
        "routes": routes,
        "runtime_ms": round(dt_ms, 3),
    }
