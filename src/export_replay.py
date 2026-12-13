"""Export paired simulation runs as JSON event logs for the MapLibre replay dashboard."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sb3_contrib import MaskablePPO

from src.baselines import BASELINES, run_baseline
from src.city import CityModel, build_synthetic_city, load_config
from src.demand import Call, DemandGenerator, VALID_SCENARIOS
import src.policy  # noqa: F401
from src.sim import SimMetrics, Simulator
from src.train import evaluate_rl_policy

DEFAULT_MODEL_PATHS: dict[str, Path] = {
    "ppo_A": Path("results/models/ppo_version_A_best.zip"),
    "ppo_B": Path("results/models/ppo_version_B_best.zip"),
}


def serialize_city_payload(city: CityModel) -> dict[str, Any]:
    """Extract lightweight city metadata, zones, hospitals, and stations for web rendering."""
    zones_df = city.zones
    lons = zones_df["lon"].to_numpy(dtype=float)
    lats = zones_df["lat"].to_numpy(dtype=float)
    bounds = [float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max())]
    center = [float(lons.mean()), float(lats.mean())]

    has_area = "area_km2" in zones_df.columns
    has_poly = "polygon_coords" in zones_df.columns
    zones = []
    for _, row in zones_df.iterrows():
        z_item: dict[str, Any] = {
            "zone_id": int(row["zone_id"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "demand_weight": float(row["demand_weight"]),
        }
        if has_area and row["area_km2"] is not None:
            z_item["area_km2"] = float(row["area_km2"])
        if has_poly and isinstance(row["polygon_coords"], list):
            z_item["polygon_coords"] = row["polygon_coords"]
        zones.append(z_item)
    return {
        "bounds": bounds,
        "center": center,
        "zones": zones,
        "hospitals": city.hospitals,
        "stations": city.stations,
    }


def _metrics_dict(m: SimMetrics) -> dict[str, Any]:
    d = asdict(m)
    d.pop("response_times", None)
    return d


def run_policy_for_replay(
    policy: str,
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    calls: list[Call],
    *,
    fleet_size: int | None = None,
    scenario: str = "normal",
    start_hour: float | None = None,
    model_paths: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run one policy with event recording enabled and return initial units, events, and metrics."""
    sim_cfg = config["sim"]
    eff_fleet = int(fleet_size if fleet_size is not None else sim_cfg["fleet_size"])
    target_min = float(sim_cfg["target_response_minutes"])
    std_target_min = float(sim_cfg.get("standard_target_response_minutes", 15.0))
    eff_start_hour = float(demand_gen.default_start_hour if start_hour is None else start_hour)
    traffic_curve = sim_cfg.get("traffic_curve")
    traffic_scale = float(sim_cfg.get("rush_traffic_multiplier", 1.25)) if scenario == "rush_hour" else 1.0
    move_budget = int(sim_cfg.get("max_reposition_moves_per_job", 1))
    drain_end = bool(sim_cfg.get("drain_queue_at_end", True))

    if policy in BASELINES:
        metrics, sim = run_baseline(
            policy,
            city,
            calls,
            fleet_size=eff_fleet,
            target_response_minutes=target_min,
            standard_target_response_minutes=std_target_min,
            start_hour=eff_start_hour,
            traffic_curve=traffic_curve,
            traffic_scale=traffic_scale,
            max_reposition_moves_per_job=move_budget,
            drain_queue_at_end=drain_end,
            record_events=True,
        )
    elif policy in ("ppo_A", "ppo_B"):
        resolved_map = {**DEFAULT_MODEL_PATHS, **(model_paths or {})}
        model_path = Path(resolved_map[policy])
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint for '{policy}' not found at {model_path}")
        model = MaskablePPO.load(model_path, device="cpu")
        version = "A" if policy == "ppo_A" else "B"
        metrics, sim = evaluate_rl_policy(
            model,
            city,
            demand_gen,
            config,
            calls,
            version=version,
            fleet_size=eff_fleet,
            scenario=scenario,
            start_hour=eff_start_hour,
            record_events=True,
        )
    else:
        raise ValueError(f"Unknown policy '{policy}'")

    initial_units = []
    for amb in sim.ambulances:
        z_row = city.zones.iloc[int(amb.home_station_zone)]
        initial_units.append(
            {
                "unit_id": int(amb.unit_id),
                "zone_id": int(amb.home_station_zone),
                "lon": float(z_row["lon"]),
                "lat": float(z_row["lat"]),
            }
        )

    return {
        "initial_units": initial_units,
        "events": sim.events,
        "metrics": _metrics_dict(metrics),
    }


def export_replay_json(
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    *,
    seed: int = 2000,
    scenario: str = "normal",
    start_hour: float | None = None,
    fleet_size: int | None = None,
    policies: list[str] | None = None,
    model_paths: dict[str, str | Path] | None = None,
    out_path: str | Path = "web/replays/delhi_ncr_seed2000.json",
) -> Path:
    """Generate a replay JSON comparing active dispatch policies on an identical call sequence."""
    sim_cfg = config["sim"]
    s_hour = float(demand_gen.default_start_hour if start_hour is None else start_hour)
    eff_fleet = int(fleet_size if fleet_size is not None else sim_cfg["fleet_size"])
    target_min = float(sim_cfg["target_response_minutes"])
    std_target_min = float(sim_cfg.get("standard_target_response_minutes", 15.0))
    traffic_curve = [float(x) for x in sim_cfg.get("traffic_curve", [1.0] * 24)]
    traffic_scale = float(sim_cfg.get("rush_traffic_multiplier", 1.25)) if scenario == "rush_hour" else 1.0
    calls = demand_gen.generate_calls(city, seed=seed, scenario=scenario, start_hour=s_hour)

    chosen = ["nearest_free"] if policies is None else list(policies)

    runs = {
        pol: run_policy_for_replay(
            pol,
            city,
            demand_gen,
            config,
            calls,
            fleet_size=eff_fleet,
            scenario=scenario,
            start_hour=s_hour,
            model_paths=model_paths,
        )
        for pol in chosen
    }

    city_payload = serialize_city_payload(city)
    max_event_time = max(
        (ev["time_min"] for r in runs.values() for ev in r["events"]),
        default=demand_gen.window_hours * 60.0,
    )
    payload = {
        "meta": {
            "city": city.meta.get("name", "Delhi NCR"),
            "seed": int(seed),
            "scenario": scenario,
            "start_hour": s_hour,
            "window_hours": demand_gen.window_hours,
            "duration_min": float(max(demand_gen.window_hours * 60.0, max_event_time)),
            "fleet_size": eff_fleet,
            "target_response_minutes": target_min,
            "standard_target_response_minutes": std_target_min,
            "traffic_curve": traffic_curve,
            "traffic_scale": traffic_scale,
            "surge_zone": None,
            "num_calls": len(calls),
            "bounds": city_payload["bounds"],
            "center": city_payload["center"],
        },
        "zones": city_payload["zones"],
        "hospitals": city_payload["hospitals"],
        "stations": city_payload["stations"],
        "runs": runs,
    }

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paired replay JSON for the MapLibre UI.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=2000, help="Call generation seed.")
    parser.add_argument("--scenario", default="normal", choices=VALID_SCENARIOS, help="Demand scenario.")
    parser.add_argument("--start-hour", type=float, default=None, help="Window start hour.")
    parser.add_argument("--fleet-size", type=int, default=None, help="Optional fleet size override.")
    parser.add_argument("--out", default="web/replays/delhi_ncr_seed2000.json", help="Output JSON path.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic grid city.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["city"]["cache_dir"])
    if not args.synthetic and (cache_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(cache_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    gen = DemandGenerator(cfg)
    dest = export_replay_json(
        city,
        gen,
        cfg,
        seed=args.seed,
        scenario=args.scenario,
        start_hour=args.start_hour,
        fleet_size=args.fleet_size,
        out_path=args.out,
    )
    print(json.dumps({"exported": str(dest), "size_bytes": dest.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
