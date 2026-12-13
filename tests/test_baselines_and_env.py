"""Unit and integration tests for Module 4 (src/baselines.py and src/env.py)."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO

from src.baselines import BASELINES, run_baseline
from src.city import build_synthetic_city, load_config
from src.demand import DemandGenerator
from src.env import AmbulanceDispatchEnv, make_masked_env


def test_nearest_free_baseline_synthetic() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=5, scenario="normal")

    assert list(BASELINES.keys()) == ["nearest_free"]
    m, _ = run_baseline("nearest_free", city, calls, fleet_size=12, target_response_minutes=10.0)
    assert m.num_calls == len(calls)
    assert m.num_served == len(calls)
    assert m.mean_response_min > 0.0
    assert m.p90_response_min >= m.mean_response_min
    assert m.num_repositions == 0


def test_gymnasium_check_env_versions_a_and_b() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    for version in ("A", "B"):
        env = AmbulanceDispatchEnv(city, gen, cfg, version=version, fleet_size=4)
        check_env(env, skip_render_check=True)


def test_action_masks_and_fleet_size_invariance() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=3, scenario="normal")

    shapes = set()
    for fleet_size in (10, 20, 30):
        env = AmbulanceDispatchEnv(
            city,
            gen,
            cfg,
            version="B",
            fleet_size=fleet_size,
            fixed_calls=calls,
            strict_mask=True,
        )
        obs, _ = env.reset(seed=0)
        shapes.add(obs.shape)
        k = env.k_nearest
        z = city.num_zones

        seen_dispatch = False
        seen_reposition = False
        done = False
        while not done:
            mask = env.action_masks()
            assert mask.any()
            if env._decision is not None and env._decision.kind == "dispatch":
                seen_dispatch = True
                assert not mask[k:].any()
                action = int(np.flatnonzero(mask)[0])
            elif env._decision is not None and env._decision.kind == "reposition":
                seen_reposition = True
                assert not mask[:k].any()
                assert not mask[k + z :].any()
                assert mask[k : k + z].all()
                action = int(k + (env._decision.unit_zone or 0))
            else:
                assert not mask[: k + z].any()
                assert mask[k + z :].any()
                action = int(np.flatnonzero(mask)[0])
            obs, _, done, _, _ = env.step(action)

        assert seen_dispatch and seen_reposition

    assert len(shapes) == 1


def test_env_action_zero_matches_nearest_free_baseline() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=7, scenario="normal")

    baseline_metrics, _ = run_baseline(
        "nearest_free",
        city,
        calls,
        fleet_size=4,
        target_response_minutes=float(cfg["sim"]["target_response_minutes"]),
        standard_target_response_minutes=float(cfg["sim"].get("standard_target_response_minutes", 15.0)),
        start_hour=gen.default_start_hour,
        traffic_curve=cfg["sim"].get("traffic_curve"),
    )

    env = AmbulanceDispatchEnv(city, gen, cfg, version="A", fleet_size=4, fixed_calls=calls)
    env.reset(seed=0)
    done = False
    info = {}
    while not done:
        _, _, done, _, info = env.step(0)

    env_metrics = info["metrics"]
    assert env_metrics.num_served == baseline_metrics.num_served
    assert np.allclose(env_metrics.response_times, baseline_metrics.response_times, atol=1e-6)
    assert np.isclose(env_metrics.mean_response_min, baseline_metrics.mean_response_min, atol=1e-6)


def test_maskable_ppo_smoke_versions_a_and_b() -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    for version in ("A", "B"):
        masked_env = make_masked_env(city, gen, cfg, version=version, fleet_size=4)
        model = MaskablePPO(
            "MlpPolicy",
            masked_env,
            n_steps=32,
            batch_size=16,
            n_epochs=2,
            seed=42,
            verbose=0,
        )
        model.learn(total_timesteps=64)


def test_env_priority_traffic_and_mexclp_potential() -> None:
    from src.demand import Call

    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    calls = [
        Call(call_id=0, time_min=10.0, abs_hour=17.16, zone_id=4, on_scene_min=8.0, dropoff_min=5.0, priority=1),
        Call(call_id=1, time_min=40.0, abs_hour=17.66, zone_id=0, on_scene_min=8.0, dropoff_min=5.0, priority=2),
    ]
    env = AmbulanceDispatchEnv(city, gen, cfg, version="B", fleet_size=4, fixed_calls=calls)
    obs_crit, _ = env.reset(seed=0)
    assert env.sim is not None
    assert env.sim.traffic_curve is not None

    pot = env._compute_mexclp_potential()
    assert 0.0 <= pot <= 1.0

    z = city.num_zones
    k = env.k_nearest
    q = env.q_candidates
    # global_feats starts after zone_feats (8*z), cand_feats (6*k), queue_feats (5*q)
    ctx_offset = 8 * z + 6 * k + 5 * q
    # call_is_critical is at global_feats[3]
    assert np.isclose(obs_crit[ctx_offset + 3], 1.0)

    # Step until second call dispatch decision (priority=2 standard)
    done = False
    obs_std = None
    while not done:
        dec = env._decision
        if dec is not None and dec.kind == "dispatch" and dec.call_id == 1:
            break
        mask = env.action_masks()
        act = int(np.flatnonzero(mask)[0])
        obs_std, _, done, _, _ = env.step(act)
    # After stepping past call 0, we hit either reposition or call 1 dispatch
    while not done and (env._decision is None or env._decision.kind != "dispatch"):
        mask = env.action_masks()
        act = int(np.flatnonzero(mask)[0])
        obs_std, _, done, _, _ = env.step(act)

    assert obs_std is not None
    assert env._decision is not None and env._decision.call_id == 1
    assert np.isclose(obs_std[ctx_offset + 3], 0.0)


def test_deep_score_policy_smoke_and_save_load(tmp_path) -> None:
    from src.policy import DeepScoreMaskablePolicy

    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    masked_env = make_masked_env(city, gen, cfg, version="B", fleet_size=4)
    model = MaskablePPO(
        DeepScoreMaskablePolicy,
        masked_env,
        n_steps=32,
        batch_size=16,
        n_epochs=2,
        policy_kwargs={
            "num_zones": city.num_zones,
            "k_nearest": int(cfg["rl"]["k_nearest"]),
            "q_candidates": int(cfg["rl"]["q_candidates"]),
            "version": "B",
            "hidden_dim": 32,
        },
        seed=42,
        verbose=0,
    )
    model.learn(total_timesteps=64)
    ckpt = tmp_path / "deep_score_B.zip"
    model.save(ckpt)
    loaded = MaskablePPO.load(ckpt)
    obs, _ = masked_env.reset(seed=0)
    action, _ = loaded.predict(obs, action_masks=masked_env.env.action_masks(), deterministic=True)
    assert masked_env.env.action_masks()[int(action)]


def test_queue_dispatch_strict_critical_first_and_small_fleet() -> None:
    from src.demand import Call
    from src.sim import Simulator

    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    calls = [
        Call(call_id=0, time_min=0.0, abs_hour=17.0, zone_id=0, on_scene_min=5.0, dropoff_min=3.0, priority=1),
        Call(call_id=1, time_min=1.0, abs_hour=17.01, zone_id=4, on_scene_min=5.0, dropoff_min=3.0, priority=2),
        Call(call_id=2, time_min=2.0, abs_hour=17.03, zone_id=8, on_scene_min=5.0, dropoff_min=3.0, priority=1),
        Call(call_id=3, time_min=3.0, abs_hour=17.05, zone_id=2, on_scene_min=5.0, dropoff_min=3.0, priority=1),
    ]
    sim = Simulator(
        city,
        calls,
        fleet_size=1,
        target_response_minutes=8.0,
        allow_repositioning=True,
        allow_queue_dispatch=True,
    )
    dec = sim.reset()
    assert dec is not None and dec.kind == "dispatch"
    res = sim.step(dec.available_units[0])
    assert res.decision is not None and res.decision.kind == "queue_dispatch"
    assert res.decision.queued_call_ids == [2, 3]

    gen = DemandGenerator(cfg)
    env = AmbulanceDispatchEnv(city, gen, cfg, version="B", fleet_size=2, strict_mask=True)
    obs, _ = env.reset(seed=0)
    seen_q = False
    done = False
    while not done:
        mask = env.action_masks()
        if env._decision is not None and env._decision.kind == "queue_dispatch":
            seen_q = True
        act = int(np.flatnonzero(mask)[0])
        obs, _, done, _, _ = env.step(act)
    assert seen_q
    assert env.last_metrics() is not None and env.last_metrics().num_served == env.last_metrics().num_calls
