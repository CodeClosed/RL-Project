"""FastAPI and WebSocket backend serving the MapLibre UI, saved replays, and live runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.baselines import BASELINES
from src.city import CityModel, build_synthetic_city, load_config
from src.demand import DemandGenerator, VALID_SCENARIOS
from src.export_replay import run_policy_for_replay, serialize_city_payload


def create_app(
    config_path: str | Path = "config/default.yaml",
    *,
    city: CityModel | None = None,
    web_dir: str | Path = "web",
    models_dir: str | Path = "results/models",
) -> FastAPI:
    """Create the FastAPI app serving replay JSONs, live WebSocket streams, and static UI."""
    cfg = load_config(config_path)
    if city is None:
        cache_dir = Path(cfg["city"]["cache_dir"])
        if (cache_dir / "travel_time_matrix.npy").exists():
            city = CityModel.load(cache_dir)
        else:
            city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    demand_gen = DemandGenerator(cfg)
    city_payload = serialize_city_payload(city)
    web_path = Path(web_dir)
    replays_dir = web_path / "replays"
    if not web_path.exists():
        web_path.mkdir(parents=True, exist_ok=True)
    if not replays_dir.exists():
        replays_dir.mkdir(parents=True, exist_ok=True)
    models_path = Path(models_dir)
    model_paths = {
        "ppo_A": models_path / "ppo_version_A_best.zip",
        "ppo_B": models_path / "ppo_version_B_best.zip",
    }

    app = FastAPI(title="Delhi NCR Ambulance Dispatcher")

    def available_policies() -> list[str]:
        return list(BASELINES.keys()) + [name for name, p in model_paths.items() if p.exists()]

    @app.get("/api/meta")
    def get_meta() -> dict[str, Any]:
        replays = sorted(p.name for p in replays_dir.glob("*.json"))
        return {
            "city": city.meta.get("name", "Delhi NCR"),
            "num_zones": city.num_zones,
            "fleet_size_default": int(cfg["sim"]["fleet_size"]),
            "target_response_minutes": float(cfg["sim"]["target_response_minutes"]),
            "window_hours": demand_gen.window_hours,
            "default_start_hour": demand_gen.default_start_hour,
            "policies": available_policies(),
            "scenarios": list(VALID_SCENARIOS),
            "replays": replays,
            **city_payload,
        }

    @app.get("/api/replays/{filename}")
    def get_replay(filename: str) -> JSONResponse:
        if ".." in filename or "/" in filename or "\\" in filename or not filename.endswith(".json"):
            raise HTTPException(status_code=400, detail="Invalid replay filename")
        target = (replays_dir / filename).resolve()
        if target.parent != replays_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="Replay not found")
        with target.open("r", encoding="utf-8") as f:
            return JSONResponse(content=json.load(f))

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                req = await websocket.receive_json()
                policy = str(req.get("policy", "nearest_free"))
                if policy not in available_policies():
                    policy = "nearest_free"
                scenario = str(req.get("scenario", "normal"))
                if scenario not in VALID_SCENARIOS:
                    scenario = "normal"

                start_hour = float(req.get("start_hour", demand_gen.default_start_hour))
                fleet_size = max(1, min(20, int(req.get("fleet_size", cfg["sim"]["fleet_size"]))))
                seed = int(req.get("seed", int(np.random.default_rng().integers(0, 100_000))))
                surge_zone = req.get("surge_zone")
                if scenario == "local_surge" and surge_zone is None:
                    surge_zone = int(np.argmax(city.zones["demand_weight"].to_numpy()))

                calls = demand_gen.generate_calls(
                    city,
                    seed=seed,
                    scenario=scenario,
                    start_hour=start_hour,
                    surge_zone=int(surge_zone) if surge_zone is not None else None,
                )
                run_data = run_policy_for_replay(
                    policy,
                    city,
                    demand_gen,
                    cfg,
                    calls,
                    fleet_size=fleet_size,
                    scenario=scenario,
                    start_hour=start_hour,
                    model_paths=model_paths,
                )

                events = run_data["events"]
                max_event_time = max(
                    (ev["time_min"] for ev in events),
                    default=demand_gen.window_hours * 60.0,
                )
                traffic_curve = [float(x) for x in cfg["sim"].get("traffic_curve", [1.0] * 24)]
                traffic_scale = (
                    float(cfg["sim"].get("rush_traffic_multiplier", 1.25))
                    if scenario == "rush_hour"
                    else 1.0
                )
                await websocket.send_json(
                    {
                        "type": "init",
                        "meta": {
                            "city": city.meta.get("name", "Delhi NCR"),
                            "policy": policy,
                            "scenario": scenario,
                            "seed": seed,
                            "start_hour": start_hour,
                            "window_hours": demand_gen.window_hours,
                            "duration_min": float(max(demand_gen.window_hours * 60.0, max_event_time)),
                            "fleet_size": fleet_size,
                            "target_response_minutes": float(cfg["sim"]["target_response_minutes"]),
                            "standard_target_response_minutes": float(
                                cfg["sim"].get("standard_target_response_minutes", 15.0)
                            ),
                            "traffic_curve": traffic_curve,
                            "traffic_scale": traffic_scale,
                            "num_calls": len(calls),
                            "surge_zone": int(surge_zone) if surge_zone is not None else None,
                            "bounds": city_payload["bounds"],
                            "center": city_payload["center"],
                        },
                        "zones": city_payload["zones"],
                        "hospitals": city_payload["hospitals"],
                        "stations": city_payload["stations"],
                        "initial_units": run_data["initial_units"],
                    }
                )

                chunk_size = 50
                for idx in range(0, len(events), chunk_size):
                    await websocket.send_json({"type": "events", "events": events[idx : idx + chunk_size]})

                await websocket.send_json({"type": "complete", "metrics": run_data["metrics"]})
        except WebSocketDisconnect:
            return

    app.mount("/", StaticFiles(directory=str(web_path), html=True), name="web")
    return app


app = create_app()
