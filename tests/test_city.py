"""Unit tests for Module 1 (src/city.py) and default configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import osmnx as ox

from src.city import CityModel, build_synthetic_city, load_config


def test_default_config_loads() -> None:
    cfg = load_config("config/default.yaml")
    for section in ("city", "demand", "sim", "rl"):
        assert section in cfg
    assert cfg["city"]["num_zones"] == 40
    assert len(cfg["demand"]["hourly_curve"]) == 24


def test_osmnx_api_surface_available() -> None:
    assert callable(ox.graph.graph_from_place)
    assert callable(ox.truncate.largest_component)
    assert callable(ox.routing.add_edge_speeds)
    assert callable(ox.routing.add_edge_travel_times)
    assert callable(ox.distance.nearest_nodes)
    assert callable(ox.features.features_from_place)
    assert callable(ox.features.features_from_bbox)
    assert callable(ox.load_graphml)
    assert callable(ox.save_graphml)


def test_synthetic_city_properties() -> None:
    city = build_synthetic_city(num_zones=9, grid_spacing_km=3.0, speed_kph=30.0, seed=42)
    z = city.num_zones
    assert z == 9
    assert city.travel_time_matrix.shape == (z, z)
    assert np.all(np.isfinite(city.travel_time_matrix))
    assert np.all(city.travel_time_matrix > 0)

    # Diagonal intra-zone time is strictly positive and less than adjacent inter-zone time (6.0 min)
    diag = np.diag(city.travel_time_matrix)
    assert np.all(diag >= 2.0)
    assert np.all(diag < 6.0)

    # Triangle inequality for all triples
    for i in range(z):
        for j in range(z):
            for k in range(z):
                assert city.travel_time(i, k) <= city.travel_time(i, j) + city.travel_time(j, k) + 1e-9

    # Demand weights sum to 1.0 and are strictly positive
    weights = city.zones["demand_weight"].to_numpy()
    assert np.all(weights > 0)
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)

    # Polylines exist for every (src, dst) pair and start/end at zone centres
    for i in range(z):
        loni, lati = float(city.zones.iloc[i]["lon"]), float(city.zones.iloc[i]["lat"])
        for j in range(z):
            lonj, latj = float(city.zones.iloc[j]["lon"]), float(city.zones.iloc[j]["lat"])
            poly = city.route_polyline(i, j)
            assert len(poly) >= 2
            assert np.allclose(poly[0], [loni, lati], atol=1e-6)
            assert np.allclose(poly[-1], [lonj, latj], atol=1e-6)


def test_nearest_zone_and_nearest_hospital() -> None:
    city = build_synthetic_city(num_zones=9, seed=7)
    for _, row in city.zones.iterrows():
        assert city.nearest_zone(float(row["lat"]), float(row["lon"])) == int(row["zone_id"])

    for z_id in range(city.num_zones):
        hosp = city.nearest_hospital(z_id)
        min_time = min(city.travel_time(z_id, int(h["zone_id"])) for h in city.hospitals)
        assert np.isclose(city.travel_time(z_id, int(hosp["zone_id"])), min_time)


def test_city_save_and_load_roundtrip(tmp_path: Path) -> None:
    city = build_synthetic_city(num_zones=9, seed=123)
    saved_dir = city.save(tmp_path / "city_cache")
    loaded = CityModel.load(saved_dir)

    assert loaded.num_zones == city.num_zones
    assert np.allclose(loaded.travel_time_matrix, city.travel_time_matrix)
    assert loaded.zones["zone_id"].tolist() == city.zones["zone_id"].tolist()
    assert np.allclose(loaded.zones["demand_weight"].to_numpy(), city.zones["demand_weight"].to_numpy())
    assert loaded.route_polylines == city.route_polylines
    assert loaded.hospitals == city.hospitals
    assert loaded.stations == city.stations
    assert loaded.meta == city.meta
