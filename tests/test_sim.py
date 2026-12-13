"""Unit, invariant, redirection, and hand-checked verification tests for Module 3 (src/sim.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.city import CityModel, build_synthetic_city, load_config
from src.demand import Call, DemandGenerator
from src.sim import AmbulanceStatus, Decision, Simulator, interpolate_polyline, nearest_free_dispatch


def test_hand_checked_tiny_map_with_queue() -> None:
    """Verify exact response times and queue waits on a 2x2 grid by hand."""
    city = build_synthetic_city(num_zones=4, grid_spacing_km=3.0, speed_kph=30.0, min_intra_zone_minutes=2.0)
    # 2x2 grid: intra=3.0 min, adjacent=6.0 min, diagonal=12.0 min; hospitals at [0, 2, 3].
    calls = [
        Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=0, on_scene_min=4.0, dropoff_min=3.0),
        Call(call_id=1, time_min=1.0, abs_hour=17.0 + 1 / 60, zone_id=3, on_scene_min=5.0, dropoff_min=2.0),
        Call(call_id=2, time_min=5.0, abs_hour=17.0 + 5 / 60, zone_id=2, on_scene_min=4.0, dropoff_min=2.0),
    ]
    sim = Simulator(
        city=city,
        calls=calls,
        fleet_size=2,
        target_response_minutes=8.0,
        allow_repositioning=False,
        initial_zones=[0, 3],
        record_events=True,
    )
    m = sim.run_policy(nearest_free_dispatch)

    assert m.num_calls == 3
    assert m.num_served == 3
    assert np.allclose(m.response_times, [3.0, 3.0, 14.0], atol=1e-6)
    assert np.isclose(m.mean_response_min, 20.0 / 3.0, atol=1e-6)
    assert np.isclose(m.share_within_target, 2.0 / 3.0, atol=1e-6)
    assert np.isclose(m.mean_queue_wait_min, 8.0 / 3.0, atol=1e-6)
    assert all(a.status == AmbulanceStatus.IDLE for a in sim.ambulances)


def test_mid_trip_redirection_and_stale_event_guard() -> None:
    """Verify a repositioning ambulance redirects smoothly mid-trip without stale standby jumps."""
    city = build_synthetic_city(num_zones=9, grid_spacing_km=3.0, speed_kph=30.0, min_intra_zone_minutes=2.0)
    # Single unit starts at zone 0; Call 0 ends at hospital zone 0 at t = 3 + 2 + 3 + 2 = 10.0 min.
    calls = [
        Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=0, on_scene_min=2.0, dropoff_min=2.0),
        Call(call_id=1, time_min=22.0, abs_hour=17.0 + 22 / 60, zone_id=4, on_scene_min=2.0, dropoff_min=2.0),
    ]
    sim = Simulator(
        city=city,
        calls=calls,
        fleet_size=1,
        target_response_minutes=15.0,
        allow_repositioning=True,
        max_reposition_moves_per_job=1,
        initial_zones=[0],
        record_events=True,
    )

    def repo_to_corner(s: Simulator, d: Decision) -> int:
        return 8  # (0,0) -> (2,2), 24 min trip (t=10.0 to t=34.0)

    m = sim.run_policy(nearest_free_dispatch, repo_to_corner)
    assert m.num_served == 2
    assert m.num_repositions == 1
    assert m.num_redirects == 1

    # At t=22.0 (halfway along L-shaped route 0 -> 2 -> 8), unit is at zone 2; t(2, 4) = 12.0 min.
    assert np.isclose(m.response_times[1], 12.0, atol=1e-6)

    redirect_events = [e for e in sim.events if e["type"] == "trip_started" and e.get("redirected")]
    assert len(redirect_events) == 1
    ev = redirect_events[0]
    expected_mid = interpolate_polyline(city.route_polyline(0, 8), 0.5)
    assert np.allclose(ev["polyline"][0], expected_mid, atol=1e-6)
    assert all(a.status == AmbulanceStatus.IDLE for a in sim.ambulances)


def test_simulator_invariants_and_move_budget_synthetic() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    for seed in (0, 1, 2):
        calls = gen.generate_calls(city, seed=seed, scenario="normal")

        # Without repositioning
        sim_a = Simulator(city=city, calls=calls, fleet_size=4, target_response_minutes=10.0, allow_repositioning=False)
        ma = sim_a.run_policy(nearest_free_dispatch)
        assert ma.num_served == len(calls)
        assert ma.num_repositions == 0
        assert all(a.status == AmbulanceStatus.IDLE for a in sim_a.ambulances)

        # With repositioning: move budget caps total repositions <= num_calls, and no-op adds 0 travel time
        sim_noop = Simulator(
            city=city,
            calls=calls,
            fleet_size=4,
            target_response_minutes=10.0,
            allow_repositioning=True,
            max_reposition_moves_per_job=1,
            record_events=True,
        )
        m_noop = sim_noop.run_policy(nearest_free_dispatch, lambda s, d: int(d.unit_zone or 0))
        assert m_noop.num_served == len(calls)
        assert m_noop.num_repositions == 0
        assert m_noop.total_reposition_min == 0.0

        # Active repositioning to zone 4
        sim_b = Simulator(
            city=city,
            calls=calls,
            fleet_size=4,
            target_response_minutes=10.0,
            allow_repositioning=True,
            max_reposition_moves_per_job=1,
            record_events=True,
        )
        mb = sim_b.run_policy(nearest_free_dispatch, lambda s, d: 4)
        assert mb.num_served == len(calls)
        assert mb.num_repositions <= len(calls)
        assert all(a.status == AmbulanceStatus.IDLE for a in sim_b.ambulances)

        # Verify event log is JSON-serializable and monotonic in time
        times = [e["time_min"] for e in sim_b.events]
        assert times == sorted(times)
        json.dumps(sim_b.events)


def test_delhi_ncr_smoke_simulation() -> None:
    city_dir = Path("data/city")
    if not (city_dir / "travel_time_matrix.npy").exists():
        return

    cfg = load_config("config/default.yaml")
    city = CityModel.load(city_dir)
    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=0, scenario="normal")

    sim = Simulator(
        city=city,
        calls=calls,
        fleet_size=int(cfg["sim"]["fleet_size"]),
        target_response_minutes=float(cfg["sim"]["target_response_minutes"]),
        allow_repositioning=False,
    )
    m = sim.run_policy(nearest_free_dispatch)
    assert m.num_calls == len(calls)
    assert m.num_served == len(calls)
    assert m.mean_response_min > 0.0
    assert m.p90_response_min >= m.mean_response_min
    assert 0.0 <= m.share_within_target <= 1.0
    assert all(a.status == AmbulanceStatus.IDLE for a in sim.ambulances)


def test_traffic_curve_and_priority_queueing() -> None:
    """Verify evening traffic slows travel relative to night, and Critical calls jump Standard calls in queue."""
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=4, grid_spacing_km=3.0, speed_kph=30.0, min_intra_zone_minutes=2.0)
    traffic_curve = cfg["sim"]["traffic_curve"]

    call_single = [Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=3, on_scene_min=4.0, dropoff_min=2.0, priority=1)]
    m_evening = Simulator(
        city=city,
        calls=call_single,
        fleet_size=1,
        initial_zones=[0],
        start_hour=17.0,
        traffic_curve=traffic_curve,
    ).run_policy(nearest_free_dispatch)
    m_night = Simulator(
        city=city,
        calls=call_single,
        fleet_size=1,
        initial_zones=[0],
        start_hour=23.0,
        traffic_curve=traffic_curve,
    ).run_policy(nearest_free_dispatch)
    assert m_evening.mean_response_min > m_night.mean_response_min

    # Queue priority test: 1 ambulance busy serving Call 0; Call 1 (Standard) arrives before Call 2 (Critical).
    # Call 2 (Critical) must be served before Call 1 (Standard).
    calls = [
        Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=0, on_scene_min=10.0, dropoff_min=5.0, priority=1),
        Call(call_id=1, time_min=1.0, abs_hour=17.0, zone_id=0, on_scene_min=2.0, dropoff_min=2.0, priority=2),
        Call(call_id=2, time_min=2.0, abs_hour=17.0, zone_id=0, on_scene_min=2.0, dropoff_min=2.0, priority=1),
    ]
    sim_prio = Simulator(
        city=city,
        calls=calls,
        fleet_size=1,
        initial_zones=[0],
        record_events=True,
    )
    m_prio = sim_prio.run_policy(nearest_free_dispatch)
    served_order = [e["call_id"] for e in sim_prio.events if e["type"] == "call_served"]
    assert served_order == [0, 2, 1]
    assert m_prio.num_critical == 2
    assert m_prio.num_standard == 1


def test_no_ambulance_teleport_after_hospital_dropoff() -> None:
    """Verify units retain actual hospital coordinates across drop-off, idle, queued dispatch, and repositioning."""
    base_city = build_synthetic_city(num_zones=9, grid_spacing_km=3.0, speed_kph=30.0, min_intra_zone_minutes=2.0, seed=7)
    offset_hospitals = [
        {**h, "lon": float(h["lon"]) + 0.015, "lat": float(h["lat"]) - 0.012}
        for h in base_city.hospitals
    ]
    offset_city = CityModel(
        zones=base_city.zones.copy(),
        travel_time_matrix=base_city.travel_time_matrix.copy(),
        route_polylines=base_city.route_polylines,
        hospitals=offset_hospitals,
        stations=base_city.stations,
        meta=base_city.meta,
    )

    # Calls cover: (0) intra-zone hospital then queued call immediately after dropoff,
    # (2) inter-zone hospital then unit_idle, (3) later dispatch departing from offset hospital.
    calls = [
        Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=0, on_scene_min=3.0, dropoff_min=2.0, priority=1),
        Call(call_id=1, time_min=5.0, abs_hour=17.0 + 5 / 60, zone_id=4, on_scene_min=3.0, dropoff_min=2.0, priority=1),
        Call(call_id=2, time_min=8.0, abs_hour=17.0 + 8 / 60, zone_id=1, on_scene_min=3.0, dropoff_min=2.0, priority=1),
        Call(call_id=3, time_min=60.0, abs_hour=18.0, zone_id=5, on_scene_min=3.0, dropoff_min=2.0, priority=2),
    ]

    for allow_repo in (False, True):
        sim = Simulator(
            city=offset_city,
            calls=calls,
            fleet_size=1,
            target_response_minutes=15.0,
            allow_repositioning=allow_repo,
            initial_zones=[0],
            record_events=True,
        )
        m_offset = sim.run_policy(
            nearest_free_dispatch,
            (lambda s, d: 8) if allow_repo else None,
        )

        # Verify zero metrics drift compared to centroid-aligned hospitals
        sim_base = Simulator(
            city=base_city,
            calls=calls,
            fleet_size=1,
            target_response_minutes=15.0,
            allow_repositioning=allow_repo,
            initial_zones=[0],
        )
        m_base = sim_base.run_policy(
            nearest_free_dispatch,
            (lambda s, d: 8) if allow_repo else None,
        )
        assert np.isclose(m_offset.mean_response_min, m_base.mean_response_min, atol=1e-9)
        assert np.isclose(m_offset.p90_response_min, m_base.p90_response_min, atol=1e-9)
        assert np.isclose(m_offset.share_within_target, m_base.share_within_target, atol=1e-9)

        # Walk event timeline to verify strict [lon, lat] continuity (zero teleports)
        z0 = offset_city.zones.iloc[0]
        cur_pos = [float(z0["lon"]), float(z0["lat"])]
        saw_idle_at_offset_hospital = False
        last_mode = None

        for ev in sim.events:
            if ev["type"] == "trip_started":
                poly = ev["polyline"]
                assert len(poly) >= 2
                if not ev.get("redirected"):
                    assert np.allclose(poly[0], cur_pos, atol=1e-6)
                last_mode = ev["mode"]
                cur_pos = list(poly[-1])
                if last_mode == "to_hospital":
                    hosp = offset_city.nearest_hospital(ev["src_zone"])
                    assert np.allclose(cur_pos, [hosp["lon"], hosp["lat"]], atol=1e-6)
            elif ev["type"] == "unit_idle":
                assert "lon" in ev and "lat" in ev
                assert np.allclose([ev["lon"], ev["lat"]], cur_pos, atol=1e-6)
                if last_mode == "to_hospital":
                    z_cent = offset_city.zones.iloc[int(ev["zone_id"])]
                    dist_from_centroid = abs(ev["lon"] - float(z_cent["lon"])) + abs(ev["lat"] - float(z_cent["lat"]))
                    assert dist_from_centroid > 0.01
                    saw_idle_at_offset_hospital = True

        assert saw_idle_at_offset_hospital

    # Verify departing from an offset hospital joins the closest onward vertex instead of backtracking to centroid
    from src.sim import _attach_start_pos

    z0 = offset_city.zones.iloc[0]
    hosp_pos = [float(z0["lon"]) + 0.015, float(z0["lat"]) - 0.012]
    onward_vertex = [float(z0["lon"]) + 0.015, float(z0["lat"])]
    dest_vertex = [float(z0["lon"]) + 0.030, float(z0["lat"])]
    base_route = [[float(z0["lon"]), float(z0["lat"])], onward_vertex, dest_vertex]
    anchored = _attach_start_pos(hosp_pos, base_route)
    assert np.allclose(anchored[0], hosp_pos, atol=1e-6)
    assert np.allclose(anchored[1], onward_vertex, atol=1e-6)
    assert len(anchored) == 3
