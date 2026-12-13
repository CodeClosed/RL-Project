"""Baseline dispatch policy (Nearest First)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.city import CityModel, build_synthetic_city, load_config
from src.demand import Call, DemandGenerator
from src.sim import Decision, SimMetrics, Simulator, nearest_free_dispatch


@dataclass(frozen=True)
class BaselineSpec:
    """Configuration for a named baseline policy."""

    name: str
    dispatch_fn: Callable[[Simulator, Decision], int]
    reposition_fn: Callable[[Simulator, Decision], int] | None
    allow_repositioning: bool


BASELINES: dict[str, BaselineSpec] = {
    "nearest_free": BaselineSpec(
        name="nearest_free",
        dispatch_fn=nearest_free_dispatch,
        reposition_fn=None,
        allow_repositioning=False,
    ),
}


def run_baseline(
    name: str,
    city: CityModel,
    calls: list[Call],
    *,
    fleet_size: int = 20,
    target_response_minutes: float = 8.0,
    standard_target_response_minutes: float = 15.0,
    start_hour: float = 17.0,
    traffic_curve: list[float] | np.ndarray | None = None,
    traffic_scale: float = 1.0,
    max_reposition_moves_per_job: int = 1,
    drain_queue_at_end: bool = True,
    record_events: bool = False,
) -> tuple[SimMetrics, Simulator]:
    """Run a named baseline on a fixed call sequence and return metrics plus simulator instance."""
    if name not in BASELINES:
        raise ValueError(f"Unknown baseline '{name}'. Expected one of {tuple(BASELINES)}")

    spec = BASELINES[name]
    sim = Simulator(
        city=city,
        calls=calls,
        fleet_size=fleet_size,
        target_response_minutes=target_response_minutes,
        standard_target_response_minutes=standard_target_response_minutes,
        start_hour=start_hour,
        traffic_curve=traffic_curve,
        traffic_scale=traffic_scale,
        allow_repositioning=spec.allow_repositioning,
        max_reposition_moves_per_job=max_reposition_moves_per_job,
        drain_queue_at_end=drain_queue_at_end,
        record_events=record_events,
    )
    metrics = sim.run_policy(spec.dispatch_fn, spec.reposition_fn)
    return metrics, sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Nearest First dispatch across paired seeds.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--city-dir", default=None, help="Path to cached CityModel.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of paired seeds to evaluate.")
    parser.add_argument("--scenario", default="normal", help="Demand scenario.")
    parser.add_argument("--fleet-size", type=int, default=None, help="Optional fleet size override.")
    parser.add_argument("--target-min", type=float, default=None, help="Optional target minutes override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    city_dir = Path(args.city_dir) if args.city_dir else Path(cfg["city"]["cache_dir"])
    if (city_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(city_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    gen = DemandGenerator(cfg)
    sim_cfg = cfg["sim"]
    fleet_size = int(args.fleet_size if args.fleet_size is not None else sim_cfg["fleet_size"])
    target_min = float(args.target_min if args.target_min is not None else sim_cfg["target_response_minutes"])
    std_target_min = float(sim_cfg.get("standard_target_response_minutes", 15.0))
    traffic_curve = sim_cfg.get("traffic_curve")
    traffic_scale = float(sim_cfg.get("rush_traffic_multiplier", 1.25)) if args.scenario == "rush_hour" else 1.0
    move_budget = int(sim_cfg.get("max_reposition_moves_per_job", 1))

    call_sets = [gen.generate_calls(city, seed=s, scenario=args.scenario) for s in range(args.seeds)]

    results: dict[str, dict[str, float]] = {}
    for name in BASELINES:
        metrics_list = [
            run_baseline(
                name,
                city,
                calls,
                fleet_size=fleet_size,
                target_response_minutes=target_min,
                standard_target_response_minutes=std_target_min,
                start_hour=gen.default_start_hour,
                traffic_curve=traffic_curve,
                traffic_scale=traffic_scale,
                max_reposition_moves_per_job=move_budget,
            )[0]
            for calls in call_sets
        ]
        results[name] = {
            "mean_response_min": float(np.mean([m.mean_response_min for m in metrics_list])),
            "p90_response_min": float(np.mean([m.p90_response_min for m in metrics_list])),
            "share_within_target": float(np.mean([m.share_within_target for m in metrics_list])),
            "mean_queue_wait_min": float(np.mean([m.mean_queue_wait_min for m in metrics_list])),
            "mean_repositions": float(np.mean([m.num_repositions for m in metrics_list])),
        }

    print(
        json.dumps(
            {
                "city": city.meta.get("name"),
                "scenario": args.scenario,
                "seeds": args.seeds,
                "fleet_size": fleet_size,
                "target_response_minutes": target_min,
                "baselines": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
