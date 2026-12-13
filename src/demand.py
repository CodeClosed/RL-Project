"""Demand model: piecewise-constant non-homogeneous Poisson call generator and test scenarios."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.city import CityModel, build_synthetic_city, load_config

VALID_SCENARIOS = ("normal", "rush_hour", "local_surge", "shifted")


@dataclass(frozen=True)
class Call:
    """Single simulated emergency call."""

    call_id: int
    time_min: float
    abs_hour: float
    zone_id: int
    on_scene_min: float
    dropoff_min: float
    priority: int = 1


class DemandGenerator:
    """Generates emergency call sequences across zones and time windows."""

    def __init__(self, config: dict[str, Any]) -> None:
        demand_cfg = config["demand"]
        self.window_hours: float = float(demand_cfg.get("window_hours", 4.5))
        self.default_start_hour: float = float(demand_cfg.get("default_start_hour", 17.0))
        self.base_calls_per_hour: float = float(demand_cfg.get("base_calls_per_hour", 12.0))
        self.hourly_curve: np.ndarray = np.asarray(demand_cfg["hourly_curve"], dtype=np.float64)
        if self.hourly_curve.shape != (24,):
            raise ValueError(f"hourly_curve must have 24 entries, got {self.hourly_curve.shape}")

        self.on_scene_mean: float = float(demand_cfg.get("on_scene_minutes_mean", 10.0))
        self.on_scene_std: float = float(demand_cfg.get("on_scene_minutes_std", 3.0))
        self.dropoff_mean: float = float(demand_cfg.get("hospital_dropoff_minutes_mean", 8.0))
        self.dropoff_std: float = float(demand_cfg.get("hospital_dropoff_minutes_std", 2.5))
        self.critical_probability: float = float(demand_cfg.get("critical_probability", 0.35))
        self.surge_critical_probability: float = float(demand_cfg.get("surge_critical_probability", 0.60))

    def _base_zone_weights(self, city: CityModel, scenario: str, shift_seed: int) -> np.ndarray:
        weights = city.zones["demand_weight"].to_numpy(dtype=np.float64).copy()
        weights /= weights.sum()
        if scenario == "shifted":
            z = len(weights)
            perm = np.random.default_rng(shift_seed).permutation(z)
            if z > 1 and np.array_equal(perm, np.arange(z)):
                perm = np.roll(perm, 1)
            weights = weights[perm]
        return weights

    def _hourly_multiplier(self, abs_hour: float, scenario: str, rush_multiplier: float) -> float:
        hour_idx = int(abs_hour % 24.0)
        mult = float(self.hourly_curve[hour_idx])
        if scenario == "rush_hour":
            mult *= rush_multiplier
        return mult

    def expected_zone_rates(
        self,
        city: CityModel,
        time_min: float,
        start_hour: float,
        scenario: str = "normal",
        *,
        window_hours: float | None = None,
        rush_multiplier: float = 1.5,
        surge_zone: int | None = None,
        surge_multiplier: float = 5.0,
        surge_start_min: float | None = None,
        surge_end_min: float | None = None,
        shift_seed: int = 999,
    ) -> np.ndarray:
        """Return expected calls/hour per zone at offset time_min from window start."""
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {VALID_SCENARIOS}")

        win_min = float(window_hours if window_hours is not None else self.window_hours) * 60.0
        abs_hour = (start_hour + time_min / 60.0) % 24.0
        weights = self._base_zone_weights(city, scenario, shift_seed=shift_seed)
        hour_mult = self._hourly_multiplier(abs_hour, scenario, rush_multiplier=rush_multiplier)
        rates = self.base_calls_per_hour * hour_mult * weights

        if scenario == "local_surge":
            z_surge = 0 if surge_zone is None else int(surge_zone)
            if not (0 <= z_surge < city.num_zones):
                raise ValueError(f"surge_zone {z_surge} out of bounds for {city.num_zones} zones")
            mid = 0.5 * win_min
            s_start = max(0.0, mid - 60.0) if surge_start_min is None else float(surge_start_min)
            s_end = min(win_min, mid + 60.0) if surge_end_min is None else float(surge_end_min)
            if s_start <= time_min < s_end:
                rates[z_surge] *= surge_multiplier

        return rates

    def _segment_boundaries(
        self,
        start_hour: float,
        window_min: float,
        scenario: str,
        surge_start_min: float | None,
        surge_end_min: float | None,
    ) -> list[float]:
        """Compute sorted time boundaries (in minutes) where Poisson rates are constant on each sub-interval."""
        pts = {0.0, window_min}
        # Next integer hour boundary after start_hour
        first_hour_offset = (np.floor(start_hour) + 1.0 - start_hour) * 60.0
        t = float(first_hour_offset) if first_hour_offset > 1e-9 else 60.0
        while t < window_min - 1e-9:
            pts.add(round(t, 9))
            t += 60.0

        if scenario == "local_surge":
            mid = 0.5 * window_min
            s_start = max(0.0, mid - 60.0) if surge_start_min is None else float(surge_start_min)
            s_end = min(window_min, mid + 60.0) if surge_end_min is None else float(surge_end_min)
            for b in (s_start, s_end):
                if 0.0 < b < window_min:
                    pts.add(b)

        return sorted(pts)

    def generate_calls(
        self,
        city: CityModel,
        seed: int,
        scenario: str = "normal",
        start_hour: float | None = None,
        window_hours: float | None = None,
        *,
        rush_multiplier: float = 1.5,
        surge_zone: int | None = None,
        surge_multiplier: float = 5.0,
        surge_start_min: float | None = None,
        surge_end_min: float | None = None,
        shift_seed: int = 999,
    ) -> list[Call]:
        """Generate a deterministic, time-sorted sequence of emergency calls for a simulation window."""
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {VALID_SCENARIOS}")

        rng = np.random.default_rng(seed)
        s_hour = float(self.default_start_hour if start_hour is None else start_hour)
        w_hours = float(self.window_hours if window_hours is None else window_hours)
        window_min = w_hours * 60.0

        resolved_surge_zone = surge_zone
        if scenario == "local_surge" and resolved_surge_zone is None:
            resolved_surge_zone = int(rng.integers(0, city.num_zones))

        boundaries = self._segment_boundaries(
            start_hour=s_hour,
            window_min=window_min,
            scenario=scenario,
            surge_start_min=surge_start_min,
            surge_end_min=surge_end_min,
        )

        raw_events: list[tuple[float, int]] = []
        for t0, t1 in zip(boundaries[:-1], boundaries[1:]):
            dt_hours = (t1 - t0) / 60.0
            if dt_hours <= 0.0:
                continue
            mid_t = 0.5 * (t0 + t1)
            rates = self.expected_zone_rates(
                city,
                time_min=mid_t,
                start_hour=s_hour,
                scenario=scenario,
                window_hours=w_hours,
                rush_multiplier=rush_multiplier,
                surge_zone=resolved_surge_zone,
                surge_multiplier=surge_multiplier,
                surge_start_min=surge_start_min,
                surge_end_min=surge_end_min,
                shift_seed=shift_seed,
            )
            total_rate = float(rates.sum())
            if total_rate <= 0.0:
                continue

            count = int(rng.poisson(total_rate * dt_hours))
            if count == 0:
                continue

            probs = rates / total_rate
            times = rng.uniform(t0, t1, size=count)
            zones = rng.choice(city.num_zones, size=count, p=probs)
            for tm, zn in zip(times.tolist(), zones.tolist()):
                raw_events.append((float(tm), int(zn)))

        raw_events.sort(key=lambda pair: pair[0])

        mid = 0.5 * window_min
        s_start = max(0.0, mid - 60.0) if surge_start_min is None else float(surge_start_min)
        s_end = min(window_min, mid + 60.0) if surge_end_min is None else float(surge_end_min)

        calls: list[Call] = []
        for cid, (t_min, z_id) in enumerate(raw_events):
            on_scene = max(1.0, float(rng.normal(self.on_scene_mean, self.on_scene_std)))
            dropoff = max(1.0, float(rng.normal(self.dropoff_mean, self.dropoff_std)))
            in_surge_window = (
                scenario == "local_surge"
                and resolved_surge_zone is not None
                and z_id == resolved_surge_zone
                and s_start <= t_min < s_end
            )
            p_crit = self.surge_critical_probability if in_surge_window else self.critical_probability
            priority = 1 if float(rng.random()) < p_crit else 2
            calls.append(
                Call(
                    call_id=cid,
                    time_min=t_min,
                    abs_hour=(s_hour + t_min / 60.0) % 24.0,
                    zone_id=z_id,
                    on_scene_min=on_scene,
                    dropoff_min=dropoff,
                    priority=priority,
                )
            )
        return calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and summarize simulated emergency calls.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--city-dir", default=None, help="Path to cached CityModel (defaults to synthetic if absent).")
    parser.add_argument("--scenario", default="normal", choices=VALID_SCENARIOS, help="Demand scenario.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--start-hour", type=float, default=None, help="Window start hour (0-24).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    city_dir = Path(args.city_dir) if args.city_dir else Path(cfg["city"]["cache_dir"])
    if (city_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(city_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=args.seed, scenario=args.scenario, start_hour=args.start_hour)
    zone_counts = np.bincount([c.zone_id for c in calls], minlength=city.num_zones).tolist()
    summary = {
        "city": city.meta.get("name"),
        "scenario": args.scenario,
        "seed": args.seed,
        "num_calls": len(calls),
        "first_call_min": calls[0].time_min if calls else None,
        "last_call_min": calls[-1].time_min if calls else None,
        "zone_counts": zone_counts,
        "sample_call": asdict(calls[0]) if calls else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
