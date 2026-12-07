"""Canonical QUBO compiler, exact 2^N solver, multi-seed SA, and feasibility auditor."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple
import numpy as np

from .data_loader import CorridorSegment, EconomicCostConfig, evaluate_segment_cost, score_route


def build_routing_qubo(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    lambda_flow: float = 350.0,
    lambda_turn: float = 900.0,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    nodes = sorted(set([s.from_node for s in road_segments] + [s.to_node for s in road_segments]))
    node_idx = {name: i for i, name in enumerate(nodes)}
    eid_to_pos = {s.edge_id: idx for idx, s in enumerate(road_segments)}

    n_nodes = len(nodes)
    n_edges = len(road_segments)

    b = np.zeros(n_nodes, dtype=float)
    b[node_idx[origin]] = 1.0
    b[node_idx[destination]] = -1.0

    A = np.zeros((n_nodes, n_edges), dtype=float)
    Q = np.zeros((n_edges, n_edges), dtype=float)
    offset = 0.0

    for pos, seg in enumerate(road_segments):
        A[node_idx[seg.from_node], pos] = 1.0
        A[node_idx[seg.to_node], pos] = -1.0
        Q[pos, pos] += evaluate_segment_cost(seg, cfg)["total_cost_ghs"]

    for i in range(n_nodes):
        out_p = [pos for pos, s in enumerate(road_segments) if node_idx[s.from_node] == i]
        in_p = [pos for pos, s in enumerate(road_segments) if node_idx[s.to_node] == i]
        bi = b[i]

        for eo in out_p:
            Q[eo, eo] += lambda_flow * (1.0 - 2.0 * bi)
        for ei in in_p:
            Q[ei, ei] += lambda_flow * (1.0 + 2.0 * bi)

        for a in range(len(out_p)):
            for k in range(a + 1, len(out_p)):
                p, q = (out_p[a], out_p[k]) if out_p[a] < out_p[k] else (out_p[k], out_p[a])
                Q[p, q] += 2.0 * lambda_flow

        for a in range(len(in_p)):
            for k in range(a + 1, len(in_p)):
                p, q = (in_p[a], in_p[k]) if in_p[a] < in_p[k] else (in_p[k], in_p[a])
                Q[p, q] += 2.0 * lambda_flow

        for eo in out_p:
            for ei in in_p:
                if eo == ei:
                    Q[eo, eo] += -2.0 * lambda_flow
                else:
                    p, q = (eo, ei) if eo < ei else (ei, eo)
                    Q[p, q] += -2.0 * lambda_flow

        offset += lambda_flow * (bi ** 2)

    if cfg.enforce_turn_restrictions:
        for pos, seg in enumerate(road_segments):
            if seg.turn_restriction_type == "NO_UTURN" and seg.banned_next_edge_id in eid_to_pos:
                q_pos = eid_to_pos[seg.banned_next_edge_id]
                p, q = (pos, q_pos) if pos < q_pos else (q_pos, pos)
                Q[p, q] += lambda_turn

    return Q, offset, A, b


def build_multi_vehicle_qubo(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    num_vehicles: int = 3,
    herd_penalty_ghs: float = 35.0,
    lambda_flow: float = 350.0,
    lambda_turn: float = 900.0,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    Q_single, off_single, A, b = build_routing_qubo(
        road_segments, origin, destination, cfg, lambda_flow=lambda_flow, lambda_turn=lambda_turn
    )
    n = Q_single.shape[0]
    total = num_vehicles * n
    Q_fleet = np.zeros((total, total), dtype=float)
    for k in range(num_vehicles):
        s = k * n
        Q_fleet[s : s + n, s : s + n] = Q_single

    for e in range(n):
        for k1 in range(num_vehicles):
            for k2 in range(k1 + 1, num_vehicles):
                Q_fleet[k1 * n + e, k2 * n + e] += herd_penalty_ghs

    return Q_fleet, num_vehicles * off_single, A, b


def audit_fleet_bitvector(
    z: np.ndarray,
    road_segments: List[CorridorSegment],
    A: np.ndarray,
    b: np.ndarray,
    num_vehicles: int,
) -> Dict[str, object]:
    n_edges = len(road_segments)
    eid_to_pos = {s.edge_id: idx for idx, s in enumerate(road_segments)}
    max_flow_res = 0.0
    turn_viols = 0
    for k in range(num_vehicles):
        xk = z[k * n_edges : (k + 1) * n_edges].astype(float)
        res = float(np.linalg.norm(A @ xk - b))
        max_flow_res = max(max_flow_res, res)
        for pos, seg in enumerate(road_segments):
            if seg.turn_restriction_type == "NO_UTURN" and seg.banned_next_edge_id in eid_to_pos:
                q_pos = eid_to_pos[seg.banned_next_edge_id]
                if int(xk[pos]) == 1 and int(xk[q_pos]) == 1:
                    turn_viols += 1
    return {
        "feasible": (max_flow_res < 1e-6 and turn_viols == 0),
        "max_flow_residual": round(max_flow_res, 6),
        "turn_violations": int(turn_viols),
    }


def solve_qubo_exact(Q: np.ndarray, offset: float = 0.0) -> Tuple[np.ndarray, float]:
    n = Q.shape[0]
    if n > 18:
        raise ValueError(f"Exact 2^N enumeration limited to N <= 18 (got N={n}).")
    num_states = 1 << n
    ints = np.arange(num_states, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    energies = np.einsum("ij,jk,ik->i", bits, Q, bits) + offset
    best = int(np.argmin(energies))
    return bits[best].astype(int), float(energies[best])


def solve_qubo_sa(
    Q: np.ndarray,
    offset: float = 0.0,
    sweeps: int = 400,
    restarts: int = 24,
    seed: int = 42,
) -> Tuple[np.ndarray, float, List[float]]:
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    Q_sym = Q + Q.T - np.diag(np.diag(Q))
    diag = np.diag(Q).copy()

    best_x = np.zeros(n, dtype=int)
    best_e = float("inf")
    betas = np.geomspace(0.02, 4.0, sweeps)
    trace = np.full(sweeps, np.inf, dtype=float)

    for _ in range(restarts):
        x = rng.integers(0, 2, size=n)
        e = float(x @ Q @ x) + offset
        for s_idx, beta in enumerate(betas):
            for idx in rng.permutation(n):
                old_v = x[idx]
                new_v = 1 - old_v
                coupling = float(np.dot(Q_sym[idx], x) - Q_sym[idx, idx] * old_v)
                delta_e = (new_v - old_v) * (diag[idx] + coupling)
                if delta_e <= 0.0 or rng.random() < math.exp(-min(50.0, beta * delta_e)):
                    x[idx] = new_v
                    e += delta_e
                    if e < best_e:
                        best_e = e
                        best_x = x.copy()
            if best_e < trace[s_idx]:
                trace[s_idx] = best_e

    return best_x, best_e, trace.tolist()


def decode_ordered_edges(
    road_segments: List[CorridorSegment],
    bitvector: np.ndarray,
    origin: str,
    destination: str,
) -> List[int]:
    active = [road_segments[i].edge_id for i, v in enumerate(bitvector) if int(v) == 1]
    by_id = {s.edge_id: s for s in road_segments}
    ordered: List[int] = []
    rem = list(active)
    curr = origin
    guard = 0
    while curr != destination and rem and guard < len(active) + 2:
        guard += 1
        nxt = next((eid for eid in rem if by_id[eid].from_node == curr), None)
        if nxt is None:
            break
        ordered.append(nxt)
        rem.remove(nxt)
        curr = by_id[nxt].to_node
    ordered.extend(rem)
    return ordered


def solve_single_vehicle_qubo_exact(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    Q, offset, A, b = build_routing_qubo(road_segments, origin, destination, cfg)
    x_opt, energy = solve_qubo_exact(Q, offset)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ordered = decode_ordered_edges(road_segments, x_opt, origin, destination)
    rep = score_route("4a. CarbonIQ QUBO (Exact 2^N)", road_segments, ordered, cfg, dt_ms)
    rep["qubo_energy_ghs"] = round(energy, 4)
    rep["flow_residual_l2"] = round(float(np.linalg.norm(A @ x_opt - b)), 6)
    return rep


def solve_single_vehicle_qubo_sa(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    seed: int = 42,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    Q, offset, A, b = build_routing_qubo(road_segments, origin, destination, cfg)
    x_opt, energy, _ = solve_qubo_sa(Q, offset, sweeps=350, restarts=24, seed=seed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ordered = decode_ordered_edges(road_segments, x_opt, origin, destination)
    rep = score_route("4b. CarbonIQ QUBO (Simulated Annealing)", road_segments, ordered, cfg, dt_ms)
    rep["qubo_energy_ghs"] = round(energy, 4)
    rep["flow_residual_l2"] = round(float(np.linalg.norm(A @ x_opt - b)), 6)
    return rep
