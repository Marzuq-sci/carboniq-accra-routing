"""CSV loader and dimensionally consistent GHS/trip generalized edge-cost compiler."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple


@dataclass
class CorridorSegment:
    edge_id: int
    from_node: str
    to_node: str
    corridor_name: str
    mode: str
    rail_status: str
    distance_km: float
    road_class: str
    speed_limit_kmh: float
    tau_observed_hr: float
    towing_eta_min: float
    nrsa_tow_threshold_min: float
    fuel_station_detour_km: float
    commercial_veh_per_km: float
    pm25_ug_m3: float
    nox_ug_m3: float
    co2_g_per_pkm: float
    daily_pax_demand: int
    key_hub_tag: str
    police_checkpoints: int = 0
    pedestrian_crossings: int = 0
    stop_signs: int = 0
    banned_next_edge_id: int = -1
    turn_restriction_type: str = "NONE"


@dataclass
class EconomicCostConfig:
    c_energy_ghs_per_km: float = 1.65
    s_pm25_ghs_per_km_ug: float = 0.018
    s_nox_ghs_per_km_ug: float = 0.009
    p_cam_detection: float = 0.45
    c_kinetic_ghs_per_dv2: float = 0.06
    c_idle_ghs_per_min: float = 0.85
    t_pol_min: float = 2.0
    t_ped_min: float = 0.65
    t_stop_min: float = 0.85
    r_tow_max_ghs: float = 4.50
    p_breakdown_leg: float = 0.04
    c_tow_delay_ghs_min: float = 18.0
    p_refuel_trip: float = 0.25
    vehicle_speed_cap_kmh: float = 100.0
    enforce_speed_limit: bool = True
    enforce_turn_restrictions: bool = True
    enforce_friction_and_towing: bool = True
    min_edge_cost_ghs: float = 1.0


def load_accra_network(data_dir: str = "data") -> Tuple[List[CorridorSegment], List[CorridorSegment]]:
    corridors_path = os.path.join(data_dir, "accra_road_rail_corridors.csv")
    friction_path = os.path.join(data_dir, "turn_restrictions_and_friction.csv")

    friction_map: Dict[int, Dict[str, str]] = {}
    with open(friction_path, "r", encoding="ascii") as fh:
        for row in csv.DictReader(fh):
            friction_map[int(row["edge_id"])] = row

    road_segments: List[CorridorSegment] = []
    rail_segments: List[CorridorSegment] = []

    with open(corridors_path, "r", encoding="ascii") as fh:
        for row in csv.DictReader(fh):
            eid = int(row["edge_id"])
            f = friction_map.get(eid, {})
            seg = CorridorSegment(
                edge_id=eid,
                from_node=row["from_node"],
                to_node=row["to_node"],
                corridor_name=row["corridor_name"],
                mode=row["mode"],
                rail_status=row["rail_status"],
                distance_km=float(row["distance_km"]),
                road_class=row["road_class"],
                speed_limit_kmh=float(row["speed_limit_kmh"]),
                tau_observed_hr=float(row["tau_observed_hr"]),
                towing_eta_min=float(row["towing_eta_min"]),
                nrsa_tow_threshold_min=float(row["nrsa_tow_threshold_min"]),
                fuel_station_detour_km=float(row["fuel_station_detour_km"]),
                commercial_veh_per_km=float(row["commercial_veh_per_km"]),
                pm25_ug_m3=float(row["pm25_ug_m3"]),
                nox_ug_m3=float(row["nox_ug_m3"]),
                co2_g_per_pkm=float(row["co2_g_per_pkm"]),
                daily_pax_demand=int(row["daily_pax_demand"]),
                key_hub_tag=row["key_hub_tag"],
                police_checkpoints=int(f.get("police_checkpoints", 0)),
                pedestrian_crossings=int(f.get("pedestrian_crossings", 0)),
                stop_signs=int(f.get("stop_signs", 0)),
                banned_next_edge_id=int(f.get("banned_next_edge_id", -1)),
                turn_restriction_type=f.get("turn_restriction_type", "NONE"),
            )
            if seg.mode == "ROAD":
                road_segments.append(seg)
            else:
                rail_segments.append(seg)

    return road_segments, rail_segments


def statutory_traffitech_fine_ghs(overspeed_kmh: float) -> float:
    if overspeed_kmh < 5.0:
        return 0.0
    if overspeed_kmh <= 20.0:
        return 120.0
    if overspeed_kmh <= 30.0:
        return 240.0
    return 300.0


def evaluate_segment_cost(seg: CorridorSegment, cfg: Optional[EconomicCostConfig] = None) -> Dict[str, float]:
    c = cfg or EconomicCostConfig()
    v_lim = min(seg.speed_limit_kmh, c.vehicle_speed_cap_kmh)
    tau_legal = seg.distance_km / max(v_lim, 1.0)
    v_req = seg.distance_km / max(seg.tau_observed_hr, 1e-6)
    overspeed = max(0.0, v_req - v_lim)
    fine = statutory_traffitech_fine_ghs(overspeed)

    if c.enforce_speed_limit:
        tau_eff = max(seg.tau_observed_hr, tau_legal)
        iota = max(1.0, tau_eff / tau_legal)
        c_speed = (c.p_cam_detection * fine + c.c_kinetic_ghs_per_dv2 * (overspeed ** 2)) if overspeed > 1e-6 else 0.0
    else:
        tau_eff = seg.tau_observed_hr
        iota = tau_eff / tau_legal
        c_speed = 0.0

    c_energy = seg.distance_km * c.c_energy_ghs_per_km
    c_slcp = iota * seg.distance_km * (
        c.s_pm25_ghs_per_km_ug * seg.pm25_ug_m3
        + c.s_nox_ghs_per_km_ug * seg.nox_ug_m3
    )
    delay_min = (
        c.t_pol_min * seg.police_checkpoints
        + c.t_ped_min * seg.pedestrian_crossings
        + c.t_stop_min * seg.stop_signs
    )
    c_friction = c.c_idle_ghs_per_min * delay_min

    if seg.towing_eta_min <= seg.nrsa_tow_threshold_min:
        margin = 1.0 - (seg.towing_eta_min / max(seg.nrsa_tow_threshold_min, 1.0))
        r_tow = -c.r_tow_max_ghs * margin
    else:
        r_tow = c.p_breakdown_leg * c.c_tow_delay_ghs_min * (seg.towing_eta_min - seg.nrsa_tow_threshold_min)

    c_fuel = 2.0 * seg.fuel_station_detour_km * c.p_refuel_trip * c.c_energy_ghs_per_km

    if c.enforce_friction_and_towing:
        total_ghs = max(c.min_edge_cost_ghs, c_energy + c_slcp + c_speed + c_friction + r_tow + c_fuel)
    else:
        total_ghs = max(c.min_edge_cost_ghs, c_energy + c_slcp + c_speed)

    return {
        "v_lim": v_lim,
        "v_req": v_req,
        "overspeed_kmh": overspeed,
        "tau_legal_hr": tau_legal,
        "tau_eff_hr": tau_eff,
        "iota": iota,
        "c_energy_ghs": c_energy,
        "c_slcp_ghs": c_slcp,
        "c_speed_ghs": c_speed,
        "c_friction_ghs": c_friction,
        "r_tow_ghs": r_tow,
        "c_fuel_ghs": c_fuel,
        "total_cost_ghs": total_ghs,
        "est_fine_ghs": fine,
    }


def score_route(
    method: str,
    road_segments: List[CorridorSegment],
    chosen_edge_ids: List[int],
    cfg: Optional[EconomicCostConfig] = None,
    runtime_ms: float = 0.0,
) -> Dict[str, object]:
    c = cfg or EconomicCostConfig()
    by_id = {s.edge_id: s for s in road_segments}
    chosen = [by_id[eid] for eid in chosen_edge_ids]

    dist_km = 0.0
    claimed_min = 0.0
    legal_min = 0.0
    c_slcp = 0.0
    total_ghs = 0.0
    fine_ghs = 0.0
    speed_viols = 0
    turn_viols = 0
    max_tow_eta = 0.0
    nrsa_ok = True

    for idx, seg in enumerate(chosen):
        ev = evaluate_segment_cost(seg, c)
        dist_km += seg.distance_km
        claimed_min += seg.tau_observed_hr * 60.0
        legal_min += max(seg.tau_observed_hr, ev["tau_legal_hr"]) * 60.0
        c_slcp += ev["c_slcp_ghs"]
        total_ghs += ev["total_cost_ghs"]
        fine_ghs += ev["est_fine_ghs"]
        max_tow_eta = max(max_tow_eta, seg.towing_eta_min)
        if seg.towing_eta_min > seg.nrsa_tow_threshold_min:
            nrsa_ok = False
        if ev["overspeed_kmh"] > 1e-6:
            speed_viols += 1
        if idx + 1 < len(chosen):
            nxt = chosen[idx + 1]
            if seg.banned_next_edge_id == nxt.edge_id and seg.turn_restriction_type == "NO_UTURN":
                turn_viols += 1

    return {
        "method": method,
        "edge_ids": chosen_edge_ids,
        "route_str": " -> ".join(s.corridor_name for s in chosen),
        "distance_km": round(dist_km, 2),
        "claimed_eta_min": round(claimed_min, 2),
        "legal_floor_min": round(legal_min, 2),
        "slcp_ghs": round(c_slcp, 4),
        "total_cost_ghs": round(total_ghs, 4),
        "speed_violations": speed_viols,
        "turn_violations": turn_viols,
        "nrsa_tow_ok": nrsa_ok,
        "max_towing_eta_min": round(max_tow_eta, 1),
        "est_fine_ghs": round(fine_ghs, 0),
        "fully_compliant": (speed_viols == 0 and turn_viols == 0 and nrsa_ok),
        "runtime_ms": round(runtime_ms, 3),
    }


def clone_segment(seg: CorridorSegment, **kwargs) -> CorridorSegment:
    return replace(seg, **kwargs)
