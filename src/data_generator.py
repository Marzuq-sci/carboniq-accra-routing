"""Seeded synthetic Greater Accra corridor generator for controlled scalability tests."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .data_loader import CorridorSegment


def generate_layered_accra_corridor(
    num_layers: int = 4,
    nodes_per_layer: int = 3,
    seed: int = 42,
) -> Tuple[List[CorridorSegment], str, str]:
    rng = np.random.default_rng(seed)
    origin = "Hub_Origin"
    dest = "Hub_Dest"
    segments: List[CorridorSegment] = []
    eid = 0

    layer_nodes = [[origin]]
    for l in range(1, num_layers):
        layer_nodes.append([f"L{l}_N{j}" for j in range(nodes_per_layer)])
    layer_nodes.append([dest])

    for l in range(len(layer_nodes) - 1):
        src_list = layer_nodes[l]
        dst_list = layer_nodes[l + 1]
        for u_idx, u in enumerate(src_list):
            for v_idx, v in enumerate(dst_list):
                if len(src_list) > 1 and len(dst_list) > 1 and abs(u_idx - v_idx) > 1:
                    continue
                dist = float(np.round(rng.uniform(2.5, 8.5), 2))
                is_clean = (v_idx == len(dst_list) - 1)
                if is_clean:
                    pm25 = float(np.round(rng.lognormal(np.log(28.0), 0.18), 1))
                    nox = float(np.round(pm25 * 1.25, 1))
                    iota = float(rng.uniform(1.15, 1.45))
                    tow_eta = float(np.round(rng.uniform(14.0, 26.0), 1))
                    pol, ped, stp = int(rng.integers(0, 2)), int(rng.integers(1, 4)), int(rng.integers(1, 3))
                else:
                    pm25 = float(np.round(rng.lognormal(np.log(82.0), 0.22), 1))
                    nox = float(np.round(pm25 * 1.30, 1))
                    iota = float(rng.uniform(1.80, 3.20))
                    tow_eta = float(np.round(rng.uniform(15.0, 42.0), 1))
                    pol, ped, stp = int(rng.integers(1, 4)), int(rng.integers(3, 7)), int(rng.integers(2, 5))

                v_lim = 50.0
                tau_obs = float(np.round((dist / v_lim) * iota, 4))
                segments.append(
                    CorridorSegment(
                        edge_id=eid,
                        from_node=u,
                        to_node=v,
                        corridor_name=f"{u}->{v}",
                        mode="ROAD",
                        rail_status="ROAD",
                        distance_km=dist,
                        road_class="URBAN_50",
                        speed_limit_kmh=v_lim,
                        tau_observed_hr=tau_obs,
                        towing_eta_min=tow_eta,
                        nrsa_tow_threshold_min=30.0,
                        fuel_station_detour_km=float(np.round(rng.uniform(0.5, 2.8), 2)),
                        commercial_veh_per_km=float(np.round(rng.uniform(22.0, 68.0), 1)),
                        pm25_ug_m3=pm25,
                        nox_ug_m3=nox,
                        co2_g_per_pkm=float(np.round(90.0 + 0.35 * pm25, 1)),
                        daily_pax_demand=int(rng.integers(12000, 45000)),
                        key_hub_tag="CALIBRATED_SYNTHETIC_GEN",
                        police_checkpoints=pol,
                        pedestrian_crossings=ped,
                        stop_signs=stp,
                    )
                )
                eid += 1

    if len(segments) >= 5:
        first_e = segments[0]
        nxt_e = next((s for s in segments if s.from_node == first_e.to_node), None)
        if nxt_e is not None:
            first_e.banned_next_edge_id = nxt_e.edge_id
            first_e.turn_restriction_type = "NO_UTURN"

    return segments, origin, dest
