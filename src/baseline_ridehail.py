"""Two-tier ride-hailing baselines: 1a Unclamped Raw-GPS ETA & 1b Law-Compliant ETA."""

from __future__ import annotations

import time
from typing import Dict, List
import networkx as nx

from .data_loader import CorridorSegment, EconomicCostConfig, evaluate_segment_cost, score_route


def solve_ridehail_unclamped_eta(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    audit_cfg: EconomicCostConfig,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    G = nx.DiGraph()
    for seg in road_segments:
        G.add_edge(seg.from_node, seg.to_node, weight=seg.tau_observed_hr, edge_id=seg.edge_id)

    node_path = nx.shortest_path(G, source=origin, target=destination, weight="weight")
    edge_ids = [G[u][v]["edge_id"] for u, v in zip(node_path[:-1], node_path[1:])]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return score_route("1a. Ride-Hail Unclamped ETA (Raw GPS)", road_segments, edge_ids, audit_cfg, dt_ms)


def solve_ridehail_compliant_eta(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    audit_cfg: EconomicCostConfig,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    LG = nx.DiGraph()
    SRC = "__SRC__"
    DST = "__DST__"

    evals = {s.edge_id: evaluate_segment_cost(s, audit_cfg) for s in road_segments}
    legal_segs = [s for s in road_segments if evals[s.edge_id]["overspeed_kmh"] <= 1e-6]

    for s in legal_segs:
        w_eta = max(s.tau_observed_hr, evals[s.edge_id]["tau_legal_hr"])
        if s.from_node == origin:
            LG.add_edge(SRC, s.edge_id, weight=w_eta)
        if s.to_node == destination:
            LG.add_edge(s.edge_id, DST, weight=0.0)

    for s_in in legal_segs:
        for s_out in legal_segs:
            if s_in.to_node != s_out.from_node:
                continue
            if s_in.banned_next_edge_id == s_out.edge_id and s_in.turn_restriction_type == "NO_UTURN":
                continue
            w_eta = max(s_out.tau_observed_hr, evals[s_out.edge_id]["tau_legal_hr"])
            LG.add_edge(s_in.edge_id, s_out.edge_id, weight=w_eta)

    path = nx.dijkstra_path(LG, source=SRC, target=DST, weight="weight")
    edge_ids = [n for n in path if isinstance(n, int)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return score_route("1b. Ride-Hail Law-Compliant ETA (OSRM)", road_segments, edge_ids, audit_cfg, dt_ms)
