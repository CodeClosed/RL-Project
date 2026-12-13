"""Tests for Module 6 (src/export_replay.py, src/server.py, and web/)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.city import build_synthetic_city, load_config
from src.demand import DemandGenerator
from src.export_replay import export_replay_json
from src.server import create_app


def test_export_replay_json_schema(tmp_path: Path) -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)
    out = tmp_path / "replay_test.json"

    dest = export_replay_json(
        city,
        gen,
        cfg,
        seed=10,
        fleet_size=10,
        policies=["nearest_free"],
        out_path=out,
    )
    assert dest.exists()
    with dest.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["meta"]["seed"] == 10
    assert data["meta"]["fleet_size"] == 10
    assert len(data["zones"]) == 9
    assert len(data["hospitals"]) >= 1
    assert set(data["runs"].keys()) == {"nearest_free"}

    for pol_data in data["runs"].values():
        assert len(pol_data["initial_units"]) == 10
        events = pol_data["events"]
        assert len(events) > 0
        times = [e["time_min"] for e in events]
        assert times == sorted(times)
        assert pol_data["metrics"]["num_served"] == data["meta"]["num_calls"]


def test_fastapi_endpoints_and_websocket_live(tmp_path: Path) -> None:
    city = build_synthetic_city(num_zones=9, seed=42)
    app = create_app("config/default.yaml", city=city, models_dir=tmp_path)
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "maplibre-gl" in res_html.text
    assert "Delhi NCR Ambulance Dispatcher" in res_html.text
    assert "PPO" not in res_html.text
    assert "RL vs" not in res_html.text

    res_meta = client.get("/api/meta")
    assert res_meta.status_code == 200
    meta = res_meta.json()
    assert meta["num_zones"] == 9
    assert meta["policies"] == ["nearest_free"]

    res_bad = client.get("/api/replays/not_found.json")
    assert res_bad.status_code == 404

    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"policy": "nearest_free", "scenario": "local_surge", "seed": 12, "fleet_size": 10})
        init_msg = ws.receive_json()
        assert init_msg["type"] == "init"
        assert init_msg["meta"]["scenario"] == "local_surge"
        assert len(init_msg["initial_units"]) == 10

        events_count = 0
        complete_msg = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "events":
                events_count += len(msg["events"])
            elif msg["type"] == "complete":
                complete_msg = msg
                break

        assert events_count > 0
        assert complete_msg is not None
        assert complete_msg["metrics"]["num_served"] == init_msg["meta"]["num_calls"]


def test_replay_and_server_with_rl_checkpoint(tmp_path: Path) -> None:
    from sb3_contrib import MaskablePPO
    from src.env import make_masked_env

    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    gen = DemandGenerator(cfg)

    masked_env = make_masked_env(city, gen, cfg, version="B", fleet_size=10)
    model = MaskablePPO(
        "MlpPolicy",
        masked_env,
        n_steps=32,
        batch_size=16,
        n_epochs=2,
        seed=42,
        verbose=0,
    )
    model.learn(total_timesteps=32)
    ckpt_path = tmp_path / "ppo_version_B_best.zip"
    model.save(ckpt_path)

    replay_out = tmp_path / "replay_rl.json"
    dest = export_replay_json(
        city,
        gen,
        cfg,
        seed=10,
        fleet_size=10,
        policies=["nearest_free", "ppo_B"],
        model_paths={"ppo_B": ckpt_path},
        out_path=replay_out,
    )
    assert dest.exists()
    with dest.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert set(data["runs"].keys()) == {"nearest_free", "ppo_B"}
    assert data["runs"]["ppo_B"]["metrics"]["num_served"] == data["meta"]["num_calls"]

    app = create_app("config/default.yaml", city=city, models_dir=tmp_path)
    client = TestClient(app)
    meta = client.get("/api/meta").json()
    assert "ppo_B" in meta["policies"]

    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"policy": "ppo_B", "scenario": "normal", "seed": 12, "fleet_size": 10})
        init_msg = ws.receive_json()
        assert init_msg["type"] == "init"
        assert init_msg["meta"]["policy"] == "ppo_B"

        events_count = 0
        complete_msg = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "events":
                events_count += len(msg["events"])
            elif msg["type"] == "complete":
                complete_msg = msg
                break

        assert events_count > 0
        assert complete_msg is not None
        assert complete_msg["metrics"]["num_served"] == init_msg["meta"]["num_calls"]
