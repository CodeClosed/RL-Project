"""Gymnasium and MaskablePPO environment wrapper for ambulance dispatch and repositioning."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib.common.wrappers import ActionMasker

from src.city import CityModel
from src.demand import Call, DemandGenerator
from src.sim import AmbulanceStatus, Decision, SimMetrics, Simulator


class AmbulanceDispatchEnv(gym.Env):
    """Event-driven Gymnasium environment for Version A (dispatch) and Version B (dispatch + reposition)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        city: CityModel,
        demand_gen: DemandGenerator,
        config: dict[str, Any],
        *,
        version: str = "A",
        scenario: str = "normal",
        randomize_scenarios: list[str] | None = None,
        fleet_size: int | None = None,
        fleet_sizes: list[int] | None = None,
        start_hours: list[float] | None = None,
        fixed_calls: list[Call] | None = None,
        strict_mask: bool = False,
        seed_offset: int = 0,
        record_events: bool = False,
    ) -> None:
        super().__init__()
        if version not in ("A", "B"):
            raise ValueError(f"version must be 'A' or 'B', got {version!r}")

        self.city = city
        self.demand_gen = demand_gen
        self.config = config
        self.version = version
        self.scenario = scenario
        self.randomize_scenarios = list(randomize_scenarios) if randomize_scenarios is not None else None
        self.start_hours = list(start_hours) if start_hours is not None else None
        self.fixed_calls = list(fixed_calls) if fixed_calls is not None else None
        self.strict_mask = bool(strict_mask)
        self.seed_offset = int(seed_offset)
        self.record_events = bool(record_events)

        sim_cfg = config["sim"]
        rl_cfg = config["rl"]

        self.fleet_size = int(fleet_size if fleet_size is not None else sim_cfg["fleet_size"])
        self.fleet_sizes = [int(f) for f in fleet_sizes] if fleet_sizes is not None else None
        self._active_fleet_size = self.fleet_size
        self.target_response_minutes = float(sim_cfg["target_response_minutes"])
        self.standard_target_response_minutes = float(sim_cfg.get("standard_target_response_minutes", 15.0))
        self.traffic_curve = sim_cfg.get("traffic_curve")
        self.rush_traffic_multiplier = float(sim_cfg.get("rush_traffic_multiplier", 1.25))
        self.max_reposition_moves_per_job = int(sim_cfg.get("max_reposition_moves_per_job", 1))
        self.drain_queue_at_end = bool(sim_cfg.get("drain_queue_at_end", True))

        self.k_nearest = int(rl_cfg.get("k_nearest", 5))
        self.q_candidates = int(rl_cfg.get("q_candidates", 8))
        self.gamma = float(rl_cfg.get("gamma", 0.99))
        self.late_penalty = float(rl_cfg.get("late_penalty", 5.0))
        self.reposition_penalty_per_min = float(rl_cfg.get("reposition_penalty_per_min", 0.05))
        self.critical_reward_weight = float(rl_cfg.get("critical_reward_weight", 2.0))
        self.standard_reward_weight = float(rl_cfg.get("standard_reward_weight", 1.0))
        self.coverage_shaping_coef = float(rl_cfg.get("coverage_shaping_coef", 1.5))
        self.mexclp_busy_prob = float(rl_cfg.get("mexclp_busy_prob", 0.35))
        self.survival_tau_min = float(rl_cfg.get("survival_tau_min", 15.0))

        z = self.city.num_zones
        self._zone_weights = self.city.zones["demand_weight"].to_numpy(dtype=np.float64)
        self._zone_weights = self._zone_weights / self._zone_weights.sum()

        self.num_zone_feats = 8
        self.num_cand_feats = 6
        self.num_queue_feats = 5
        self.num_global_feats = 7
        obs_dim = (
            self.num_zone_feats * z
            + self.num_cand_feats * self.k_nearest
            + self.num_queue_feats * self.q_candidates
            + self.num_global_feats
        )
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        n_actions = self.k_nearest if self.version == "A" else self.k_nearest + z + self.q_candidates
        self.action_space = spaces.Discrete(n_actions)

        self._episode_counter = 0
        self._sim: Simulator | None = None
        self._decision: Decision | None = None
        self._sorted_candidates: list[int] = []
        self._sorted_queue_candidates: list[int] = []
        self._start_hour = float(self.demand_gen.default_start_hour)
        self._recent_call_counts = np.zeros(z, dtype=np.float64)
        self._call_ptr = 0
        self._prev_potential: float = 0.0
        self._last_metrics: SimMetrics | None = None

    @property
    def sim(self) -> Simulator | None:
        """Return the underlying Simulator instance."""
        return self._sim

    def last_metrics(self) -> SimMetrics | None:
        """Return SimMetrics from the most recently completed (or active) episode."""
        if self._sim is not None:
            return self._sim.metrics()
        return self._last_metrics

    def _update_call_history(self) -> None:
        if self._sim is None:
            return
        calls = self._sim.calls
        now = self._sim.now
        while self._call_ptr < len(calls) and calls[self._call_ptr].time_min <= now + 1e-9:
            self._recent_call_counts[calls[self._call_ptr].zone_id] += 1.0
            self._call_ptr += 1

    def _blended_demand_weights(self) -> np.ndarray:
        """Return normalized zone demand weights blended with recent observed call counts."""
        total_recent = float(self._recent_call_counts.sum())
        if total_recent > 0.0:
            emp = self._recent_call_counts / total_recent
            blended = 0.7 * self._zone_weights + 0.3 * emp
            s = float(blended.sum())
            return blended / s if s > 0.0 else self._zone_weights
        return self._zone_weights

    def _compute_survival_potential(self, exclude_unit_id: int | None = None) -> tuple[float, np.ndarray]:
        """Compute smooth Erkut survival potential in [0, 1] and per-zone min travel minutes."""
        z = self.city.num_zones
        if self._sim is None:
            return 0.0, np.full(z, 120.0, dtype=np.float64)

        mult = self._sim.traffic_multiplier(self._sim.now)
        avail_eff_zones: list[int] = []
        for amb in self._sim.ambulances:
            if exclude_unit_id is not None and amb.unit_id == exclude_unit_id:
                continue
            if amb.status in (AmbulanceStatus.IDLE, AmbulanceStatus.REPOSITIONING):
                eff_zone = (
                    amb.active_trip.dst_zone
                    if (amb.status == AmbulanceStatus.REPOSITIONING and amb.active_trip is not None)
                    else amb.zone_id
                )
                avail_eff_zones.append(int(eff_zone))

        if avail_eff_zones:
            min_dist = (self.city.travel_time_matrix[avail_eff_zones, :] * mult).min(axis=0)
        else:
            min_dist = np.full(z, 120.0, dtype=np.float64)

        weights = self._blended_demand_weights()
        phi = float(np.dot(weights, np.exp(-min_dist / self.survival_tau_min)))
        return phi, min_dist

    def _compute_mexclp_potential(self) -> float:
        """Compute bounded smooth survival potential in [0, 1] across city zones."""
        phi, _ = self._compute_survival_potential()
        return phi

    def _build_obs(self, decision: Decision | None) -> np.ndarray:
        z = self.city.num_zones
        k = self.k_nearest
        q = self.q_candidates

        zone_feats = np.zeros((z, self.num_zone_feats), dtype=np.float32)
        cand_feats = np.zeros((k, self.num_cand_feats), dtype=np.float32)
        queue_feats = np.zeros((q, self.num_queue_feats), dtype=np.float32)

        self._sorted_candidates = []
        self._sorted_queue_candidates = []
        sim = self._sim
        call_is_critical = 0.0
        traffic_mult = 1.0
        if sim is not None:
            self._update_call_history()
            traffic_mult = sim.traffic_multiplier(sim.now)
            weights = self._blended_demand_weights()
            avail_zone_counts = np.zeros(z, dtype=np.int32)
            avail_unit_zones: dict[int, int] = {}
            exclude_uid = decision.unit_id if (decision is not None and decision.kind == "reposition") else None

            idle_counts = np.zeros(z, dtype=np.float32)
            soon_free_counts = np.zeros(z, dtype=np.float32)
            for amb in sim.ambulances:
                if amb.status in (AmbulanceStatus.IDLE, AmbulanceStatus.REPOSITIONING):
                    eff_zone = (
                        amb.active_trip.dst_zone
                        if (amb.status == AmbulanceStatus.REPOSITIONING and amb.active_trip is not None)
                        else amb.zone_id
                    )
                    idle_counts[eff_zone] += 1.0
                    _, cur_zone = sim.unit_position_and_zone(amb.unit_id, sim.now)
                    avail_unit_zones[amb.unit_id] = cur_zone
                    avail_zone_counts[cur_zone] += 1
                else:
                    if amb.busy_until - sim.now <= 15.0:
                        eff_zone = amb.active_trip.dst_zone if amb.active_trip is not None else amb.zone_id
                        soon_free_counts[eff_zone] += 1.0

            denom = float(max(self._active_fleet_size, 1))
            zone_feats[:, 0] = np.clip(idle_counts / denom, 0.0, 1.0)
            zone_feats[:, 1] = np.clip(soon_free_counts / denom, 0.0, 1.0)
            zone_feats[:, 4] = np.clip((weights * z / 3.0).astype(np.float32), 0.0, 1.0)

            phi_base, base_min_dist = self._compute_survival_potential(exclude_unit_id=exclude_uid)
            zone_feats[:, 5] = np.clip((base_min_dist / 60.0).astype(np.float32), 0.0, 1.0)

            if decision is not None and decision.kind == "dispatch":
                assert decision.call_zone is not None
                call_zone = int(decision.call_zone)
                zone_feats[call_zone, 2] = 1.0
                zone_feats[:, 6] = np.clip(
                    (self.city.travel_time_matrix[call_zone, :] * traffic_mult / 60.0).astype(np.float32),
                    0.0,
                    1.0,
                )
                call_obj = sim.calls_by_id.get(int(decision.call_id)) if decision.call_id is not None else None
                is_crit = call_obj is not None and call_obj.priority == 1
                call_is_critical = 1.0 if is_crit else 0.0
                call_target = (
                    self.target_response_minutes
                    if (call_obj is None or is_crit)
                    else self.standard_target_response_minutes
                )
                sorted_units = sorted(
                    decision.available_units,
                    key=lambda uid: (sim.travel_time_to_zone(uid, call_zone), uid),
                )[:k]
                self._sorted_candidates = sorted_units

                for idx, uid in enumerate(sorted_units):
                    u_zone = avail_unit_zones[uid]
                    travel = sim.travel_time_to_zone(uid, call_zone)
                    is_sole = 1.0 if avail_zone_counts[u_zone] == 1 else 0.0
                    w_scaled = min(float(self._zone_weights[u_zone]) * z / 3.0, 1.0)
                    phi_without, _ = self._compute_survival_potential(exclude_unit_id=uid)
                    surv_loss = max(0.0, phi_base - phi_without)
                    cand_feats[idx, 0] = min(travel / 60.0, 1.0)
                    cand_feats[idx, 1] = is_sole
                    cand_feats[idx, 2] = w_scaled
                    cand_feats[idx, 3] = 1.0
                    cand_feats[idx, 4] = 1.0 if travel <= call_target else 0.0
                    cand_feats[idx, 5] = min(surv_loss * 10.0, 1.0)
            elif decision is not None and decision.kind == "reposition":
                assert decision.unit_zone is not None
                unit_z = int(decision.unit_zone)
                zone_feats[unit_z, 3] = 1.0
                zone_feats[:, 6] = np.clip(
                    (self.city.travel_time_matrix[unit_z, :] * traffic_mult / 60.0).astype(np.float32),
                    0.0,
                    1.0,
                )
                base_surv_vec = np.exp(-base_min_dist / self.survival_tau_min)
                cand_dists = self.city.travel_time_matrix * traffic_mult
                new_mins = np.minimum(base_min_dist[None, :], cand_dists)
                new_surv_vecs = np.exp(-new_mins / self.survival_tau_min)
                gains = (new_surv_vecs - base_surv_vec[None, :]) @ weights
                zone_feats[:, 7] = np.clip((gains * 10.0).astype(np.float32), -1.0, 1.0)
            elif decision is not None and decision.kind == "queue_dispatch":
                assert decision.unit_zone is not None
                unit_z = int(decision.unit_zone)
                zone_feats[unit_z, 3] = 1.0
                zone_feats[:, 6] = np.clip(
                    (self.city.travel_time_matrix[unit_z, :] * traffic_mult / 60.0).astype(np.float32),
                    0.0,
                    1.0,
                )
                queued_ids = list(decision.queued_call_ids or [])
                sorted_q = sorted(
                    queued_ids,
                    key=lambda cid: (
                        sim.effective_travel_time(unit_z, sim.calls_by_id[cid].zone_id, sim.now),
                        sim.calls_by_id[cid].time_min,
                        cid,
                    ),
                )[:q]
                self._sorted_queue_candidates = sorted_q
                if sorted_q:
                    call_is_critical = 1.0 if sim.calls_by_id[sorted_q[0]].priority == 1 else 0.0
                for idx, cid in enumerate(sorted_q):
                    c_obj = sim.calls_by_id[cid]
                    travel = sim.effective_travel_time(unit_z, c_obj.zone_id, sim.now)
                    wait = max(0.0, sim.now - c_obj.time_min)
                    queue_feats[idx, 0] = min(travel / 60.0, 1.0)
                    queue_feats[idx, 1] = min(wait / 120.0, 1.0)
                    queue_feats[idx, 2] = 1.0 if c_obj.priority == 1 else 0.0
                    queue_feats[idx, 3] = min(float(weights[c_obj.zone_id]) * z / 3.0, 1.0)
                    queue_feats[idx, 4] = 1.0

            queue_norm = min(len(sim.pending_queue) / 10.0, 1.0)
            abs_hour = (self._start_hour + sim.now / 60.0) % 24.0
        else:
            zone_feats[:, 4] = np.clip((self._zone_weights * z / 3.0).astype(np.float32), 0.0, 1.0)
            zone_feats[:, 5] = 1.0
            queue_norm = 0.0
            abs_hour = self._start_hour % 24.0

        dec_is_repo = 1.0 if (decision is not None and decision.kind == "reposition") else 0.0
        dec_is_queue = 1.0 if (decision is not None and decision.kind == "queue_dispatch") else 0.0
        angle = 2.0 * math.pi * (abs_hour / 24.0)
        global_feats = np.array(
            [
                dec_is_repo,
                dec_is_queue,
                queue_norm,
                call_is_critical,
                min(traffic_mult / 2.0, 1.0),
                math.sin(angle),
                math.cos(angle),
            ],
            dtype=np.float32,
        )

        obs = np.concatenate(
            [
                zone_feats.reshape(-1),
                cand_feats.reshape(-1),
                queue_feats.reshape(-1),
                global_feats,
            ]
        ).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    def action_masks(self) -> np.ndarray:
        """Return boolean mask of currently valid actions for MaskablePPO."""
        z = self.city.num_zones
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self._decision is None:
            mask[0] = True
            return mask

        if self._decision.kind == "dispatch":
            n_cand = min(len(self._sorted_candidates), self.k_nearest)
            if n_cand > 0:
                mask[:n_cand] = True
            else:
                mask[0] = True
        elif self._decision.kind == "reposition":
            mask[self.k_nearest : self.k_nearest + z] = True
        elif self._decision.kind == "queue_dispatch":
            q_start = self.k_nearest + z
            n_q = min(len(self._sorted_queue_candidates), self.q_candidates)
            if n_q > 0:
                mask[q_start : q_start + n_q] = True
            else:
                mask[q_start] = True
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        ep_seed = int(seed) if seed is not None else self.seed_offset + self._episode_counter
        self._episode_counter += 1

        if options and "start_hour" in options:
            self._start_hour = float(options["start_hour"])
        elif self.start_hours:
            self._start_hour = float(self.np_random.choice(self.start_hours))
        else:
            self._start_hour = float(self.demand_gen.default_start_hour)

        if self.randomize_scenarios:
            active_scenario = str(self.np_random.choice(self.randomize_scenarios))
        else:
            active_scenario = self.scenario

        if self.fixed_calls is not None:
            calls = self.fixed_calls
        else:
            calls = self.demand_gen.generate_calls(
                self.city,
                seed=ep_seed,
                scenario=active_scenario,
                start_hour=self._start_hour,
            )

        if self.fleet_sizes:
            self._active_fleet_size = int(self.np_random.choice(self.fleet_sizes))
        else:
            self._active_fleet_size = self.fleet_size

        self._recent_call_counts = np.zeros(self.city.num_zones, dtype=np.float64)
        self._call_ptr = 0
        traffic_scale = self.rush_traffic_multiplier if active_scenario == "rush_hour" else 1.0
        self._sim = Simulator(
            city=self.city,
            calls=calls,
            fleet_size=self._active_fleet_size,
            target_response_minutes=self.target_response_minutes,
            standard_target_response_minutes=self.standard_target_response_minutes,
            start_hour=self._start_hour,
            traffic_curve=self.traffic_curve,
            traffic_scale=traffic_scale,
            allow_repositioning=(self.version == "B"),
            allow_queue_dispatch=(self.version == "B"),
            max_reposition_moves_per_job=self.max_reposition_moves_per_job,
            drain_queue_at_end=self.drain_queue_at_end,
            record_events=self.record_events,
        )
        self._decision = self._sim.reset()
        self._prev_potential = self._compute_mexclp_potential()
        obs = self._build_obs(self._decision)
        return obs, {"episode_seed": ep_seed, "num_calls": len(calls)}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("Call reset() before step().")

        act = int(action)
        if self._decision is None:
            metrics = self._sim.metrics()
            self._last_metrics = metrics
            return self._build_obs(None), 0.0, True, False, {"metrics": metrics}

        z = self.city.num_zones
        mask = self.action_masks()
        if not (0 <= act < self.action_space.n) or not mask[act]:
            if self.strict_mask:
                raise ValueError(f"Invalid masked action {act} for decision {self._decision.kind}")
            if self._decision.kind == "dispatch":
                act = 0
            elif self._decision.kind == "reposition":
                act = self.k_nearest + int(self._decision.unit_zone or 0)
            else:
                act = self.k_nearest + z

        if self._decision.kind == "dispatch":
            sim_action = self._sorted_candidates[act]
        elif self._decision.kind == "reposition":
            sim_action = act - self.k_nearest
        else:
            sim_action = self._sorted_queue_candidates[act - (self.k_nearest + z)]

        res = self._sim.step(sim_action)
        self._decision = res.decision

        reward = 0.0
        for out in res.dispatch_outcomes:
            w = self.critical_reward_weight if out.priority == 1 else self.standard_reward_weight
            reward -= w * (out.response_time_min / 10.0)
            if not out.met_target:
                reward -= w * (self.late_penalty / 10.0)
        if res.reposition_outcome is not None and res.reposition_outcome.travel_min > 0.0:
            reward -= (self.reposition_penalty_per_min * res.reposition_outcome.travel_min) / 10.0

        new_potential = self._compute_mexclp_potential()
        if not res.done and self.coverage_shaping_coef != 0.0:
            reward += self.coverage_shaping_coef * (self.gamma * new_potential - self._prev_potential)
        self._prev_potential = new_potential

        obs = self._build_obs(self._decision)
        info: dict[str, Any] = {}
        if res.done:
            metrics = self._sim.metrics()
            self._last_metrics = metrics
            info["metrics"] = metrics
        return obs, float(reward), bool(res.done), False, info


def make_masked_env(
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    *,
    version: str = "A",
    scenario: str = "normal",
    randomize_scenarios: list[str] | None = None,
    fleet_size: int | None = None,
    fleet_sizes: list[int] | None = None,
    start_hours: list[float] | None = None,
    fixed_calls: list[Call] | None = None,
    seed_offset: int = 0,
) -> ActionMasker:
    """Create an AmbulanceDispatchEnv wrapped with SB3-Contrib's ActionMasker."""
    env = AmbulanceDispatchEnv(
        city=city,
        demand_gen=demand_gen,
        config=config,
        version=version,
        scenario=scenario,
        randomize_scenarios=randomize_scenarios,
        fleet_size=fleet_size,
        fleet_sizes=fleet_sizes,
        start_hours=start_hours,
        fixed_calls=fixed_calls,
        seed_offset=seed_offset,
    )
    return ActionMasker(env, lambda e: e.action_masks())
