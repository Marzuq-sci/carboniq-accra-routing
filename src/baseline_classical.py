"""Classical single-vehicle baselines: Greedy Nearest-Neighbour & Line-Graph Dijkstra."""

from __future__ import annotations

import time
from typing import Dict, List
import networkx as nx

from .data_loader import CorridorSegment, EconomicCostConfig, evaluate_segment_cost, score_route


def solve_greedy_nearest_neighbour(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    curr = origin
    visited = {origin}
    chosen: List[int] = []
    guard = 0

    while curr != destination and guard < len(road_segments) + 2:
        guard += 1
        candidates = [s for s in road_segments if s.from_node == curr and s.to_node not in visited]
        if not candidates:
            break
        if cfg.enforce_turn_restrictions and chosen:
            prev_seg = next(s for s in road_segments if s.edge_id == chosen[-1])
            legal_cands = [
                s for s in candidates
                if not (prev_seg.banned_next_edge_id == s.edge_id and prev_seg.turn_restriction_type == "NO_UTURN")
            ]
            if legal_cands:
                candidates = legal_cands

        best_seg = min(candidates, key=lambda s: evaluate_segment_cost(s, cfg)["total_cost_ghs"])
        chosen.append(best_seg.edge_id)
        curr = best_seg.to_node
        visited.add(curr)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return score_route("2. Greedy Nearest-Neighbour", road_segments, chosen, cfg, dt_ms)


def solve_edge_based_dijkstra(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    LG = nx.DiGraph()
    SRC = "__SRC__"
    DST = "__DST__"

    costs = {s.edge_id: evaluate_segment_cost(s, cfg)["total_cost_ghs"] for s in road_segments}

    for s in road_segments:
        if s.from_node == origin:
            LG.add_edge(SRC, s.edge_id, weight=costs[s.edge_id])
        if s.to_node == destination:
            LG.add_edge(s.edge_id, DST, weight=0.0)

    for s_in in road_segments:
        for s_out in road_segments:
            if s_in.to_node != s_out.from_node:
                continue
            if (
                cfg.enforce_turn_restrictions
                and s_in.banned_next_edge_id == s_out.edge_id
                and s_in.turn_restriction_type == "NO_UTURN"
            ):
                continue
            LG.add_edge(s_in.edge_id, s_out.edge_id, weight=costs[s_out.edge_id])

    raw_path = nx.dijkstra_path(LG, source=SRC, target=DST, weight="weight")
    edge_ids = [node for node in raw_path if isinstance(node, int)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return score_route("3. Edge-Based Line-Graph Dijkstra", road_segments, edge_ids, cfg, dt_ms)
