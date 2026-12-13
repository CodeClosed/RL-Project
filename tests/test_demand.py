"""Unit and statistical tests for Module 2 (src/demand.py)."""

from __future__ import annotations

import numpy as np

from src.city import build_synthetic_city, load_config
from src.demand import DemandGenerator


def test_demand_determinism_and_invariants() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    calls_a = gen.generate_calls(city, seed=10, scenario="normal", start_hour=17.0, window_hours=4.5)
    calls_b = gen.generate_calls(city, seed=10, scenario="normal", start_hour=17.0, window_hours=4.5)
    calls_c = gen.generate_calls(city, seed=11, scenario="normal", start_hour=17.0, window_hours=4.5)

    assert calls_a == calls_b
    assert calls_a != calls_c
    assert len(calls_a) > 0

    times = [c.time_min for c in calls_a]
    assert times == sorted(times)
    for idx, c in enumerate(calls_a):
        assert c.call_id == idx
        assert 0.0 <= c.time_min < 4.5 * 60.0
        assert 0 <= c.zone_id < city.num_zones
        assert c.on_scene_min >= 1.0
        assert c.dropoff_min >= 1.0


def test_demand_matches_theoretical_rate_and_zone_weights() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    # Window 17:00 to 21:30 (4.5 hours): exact theoretical count
    curve = cfg["demand"]["hourly_curve"]
    base = cfg["demand"]["base_calls_per_hour"]
    expected_total = base * (curve[17] + curve[18] + curve[19] + curve[20] + 0.5 * curve[21])

    counts = []
    zone_hist = np.zeros(city.num_zones, dtype=np.float64)
    for seed in range(200):
        calls = gen.generate_calls(city, seed=seed, scenario="normal", start_hour=17.0, window_hours=4.5)
        counts.append(len(calls))
        for c in calls:
            zone_hist[c.zone_id] += 1.0

    mean_count = float(np.mean(counts))
    assert abs(mean_count - expected_total) / expected_total < 0.05

    empirical_weights = zone_hist / zone_hist.sum()
    target_weights = city.zones["demand_weight"].to_numpy()
    assert np.max(np.abs(empirical_weights - target_weights)) < 0.025


def test_demand_scenarios() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    n_seeds = 120
    normal_counts = []
    rush_counts = []
    shifted_counts = []
    normal_zone_hist = np.zeros(city.num_zones, dtype=np.float64)
    shifted_zone_hist = np.zeros(city.num_zones, dtype=np.float64)
    surge_zone = 4
    surge_window_calls_normal = 0
    surge_window_calls_surge = 0

    for seed in range(n_seeds):
        c_norm = gen.generate_calls(city, seed=seed, scenario="normal", start_hour=17.0, window_hours=4.0)
        c_rush = gen.generate_calls(
            city, seed=seed, scenario="rush_hour", start_hour=17.0, window_hours=4.0, rush_multiplier=1.5
        )
        c_shift = gen.generate_calls(city, seed=seed, scenario="shifted", start_hour=17.0, window_hours=4.0)
        c_surge = gen.generate_calls(
            city,
            seed=seed,
            scenario="local_surge",
            start_hour=17.0,
            window_hours=4.0,
            surge_zone=surge_zone,
            surge_multiplier=5.0,
            surge_start_min=60.0,
            surge_end_min=180.0,
        )

        normal_counts.append(len(c_norm))
        rush_counts.append(len(c_rush))
        shifted_counts.append(len(c_shift))

        for c in c_norm:
            normal_zone_hist[c.zone_id] += 1.0
            if c.zone_id == surge_zone and 60.0 <= c.time_min < 180.0:
                surge_window_calls_normal += 1
        for c in c_shift:
            shifted_zone_hist[c.zone_id] += 1.0
        for c in c_surge:
            if c.zone_id == surge_zone and 60.0 <= c.time_min < 180.0:
                surge_window_calls_surge += 1

    # 17:00-21:00 is entirely within evening peak (17 <= h < 21) -> ~1.5x normal
    ratio = float(np.mean(rush_counts)) / float(np.mean(normal_counts))
    assert 1.40 <= ratio <= 1.60

    # Local surge increases calls in surge_zone during [60, 180) strongly (~5x)
    assert surge_window_calls_surge > 3.5 * surge_window_calls_normal

    # Shifted preserves total rate while noticeably changing spatial distribution
    shift_rate_ratio = float(np.mean(shifted_counts)) / float(np.mean(normal_counts))
    assert 0.95 <= shift_rate_ratio <= 1.05
    norm_p = normal_zone_hist / normal_zone_hist.sum()
    shift_p = shifted_zone_hist / shifted_zone_hist.sum()
    assert np.max(np.abs(norm_p - shift_p)) > 0.03


def test_priorities_and_all_hours_rush() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    # Heavy Load & Congestion ("rush_hour") scales volume even at 23:00 Late Night
    night_norm = [len(gen.generate_calls(city, seed=s, scenario="normal", start_hour=23.0, window_hours=3.0)) for s in range(60)]
    night_rush = [len(gen.generate_calls(city, seed=s, scenario="rush_hour", start_hour=23.0, window_hours=3.0, rush_multiplier=1.5)) for s in range(60)]
    assert float(np.mean(night_rush)) > 1.3 * float(np.mean(night_norm))

    # Calls contain both Critical (1) and Standard (2) priorities
    calls = gen.generate_calls(city, seed=42, scenario="normal", start_hour=17.0, window_hours=4.5)
    priorities = {c.priority for c in calls}
    assert priorities == {1, 2}
