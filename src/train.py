"""MaskablePPO training and validation checkpointing for Version A and Version B agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from src.baselines import run_baseline
from src.city import CityModel, build_synthetic_city, load_config
from src.demand import Call, DemandGenerator
from src.env import AmbulanceDispatchEnv, make_masked_env
from src.policy import DeepScoreMaskablePolicy
from src.sim import AmbulanceStatus, Decision, SimMetrics, Simulator


def _survival_teacher_reposition(
    env: AmbulanceDispatchEnv,
    decision: Decision,
    *,
    travel_weight: float = 0.002,
) -> int:
    """Choose standby zone maximizing smooth survival potential gain minus small travel cost."""
    assert env.sim is not None
    assert decision.unit_zone is not None
    sim = env.sim
    unit_zone = int(decision.unit_zone)
    mult = sim.traffic_multiplier(sim.now)
    _, base_min_dist = env._compute_survival_potential(exclude_unit_id=decision.unit_id)
    weights = env._blended_demand_weights()

    base_surv = np.exp(-base_min_dist / env.survival_tau_min)
    cand_dists = env.city.travel_time_matrix * mult
    new_mins = np.minimum(base_min_dist[None, :], cand_dists)
    gains = (np.exp(-new_mins / env.survival_tau_min) - base_surv[None, :]) @ weights

    travel_costs = cand_dists[unit_zone, :].copy()
    travel_costs[unit_zone] = 0.0
    scores = gains - float(travel_weight) * travel_costs
    return int(np.argmax(scores))


def _survival_teacher_dispatch(env: AmbulanceDispatchEnv, decision: Decision) -> int:
    """Choose candidate index: nearest for Critical calls, survival-aware trade-off for Standard calls."""
    if len(env._sorted_candidates) <= 1 or env.sim is None or decision.call_id is None:
        return 0
    call = env.sim.calls_by_id.get(int(decision.call_id))
    if call is None or call.priority == 1:
        return 0

    assert decision.call_zone is not None
    call_zone = int(decision.call_zone)
    phi_base, _ = env._compute_survival_potential()
    best_idx = 0
    best_cost = float("inf")
    for idx, uid in enumerate(env._sorted_candidates):
        travel = env.sim.travel_time_to_zone(uid, call_zone)
        phi_without, _ = env._compute_survival_potential(exclude_unit_id=uid)
        surv_loss = max(0.0, phi_base - phi_without)
        cost = (travel / 60.0) + 0.5 * surv_loss
        if cost < best_cost:
            best_cost = cost
            best_idx = idx
    return best_idx


def _coverage_heuristic_reposition(sim: Simulator, decision: Decision) -> int:
    """Move newly free unit to maximise expected demand newly covered within threshold."""
    assert decision.unit_id is not None
    assert decision.unit_zone is not None

    city = sim.city
    z_count = city.num_zones
    threshold = float(sim.target_response_minutes)
    weights = city.zones["demand_weight"].to_numpy(dtype=np.float64)

    covered = np.zeros(z_count, dtype=bool)
    for amb in sim.ambulances:
        if amb.unit_id == decision.unit_id:
            continue
        if amb.status == AmbulanceStatus.IDLE:
            eff_zone = amb.zone_id
        elif amb.status == AmbulanceStatus.REPOSITIONING:
            eff_zone = amb.active_trip.dst_zone if amb.active_trip is not None else amb.zone_id
        else:
            continue
        covered |= city.travel_time_matrix[eff_zone, :] <= threshold

    uncovered_weights = np.where(~covered, weights, 0.0)
    if float(uncovered_weights.sum()) <= 1e-12:
        return int(decision.unit_zone)

    unit_zone = int(decision.unit_zone)
    reach = city.travel_time_matrix <= threshold
    gains = reach @ uncovered_weights

    best_zone = unit_zone
    best_key = (-float(gains[unit_zone]), 0.0, unit_zone)
    for cand in range(z_count):
        travel = 0.0 if cand == unit_zone else float(city.travel_time_matrix[unit_zone, cand])
        key = (-float(gains[cand]), travel, cand)
        if key < best_key:
            best_key = key
            best_zone = cand
    return best_zone


def _build_decision_reason(env: AmbulanceDispatchEnv, act: int, obs: np.ndarray) -> str | None:
    """Build a concise human-readable explanation for an RL policy decision."""
    dec = env._decision
    sim = env.sim
    if dec is None or sim is None:
        return None
    z = env.city.num_zones
    k = env.k_nearest
    q = env.q_candidates
    z_end = env.num_zone_feats * z
    c_end = z_end + env.num_cand_feats * k

    if dec.kind == "dispatch":
        cand_feats = obs[z_end:c_end].reshape(k, env.num_cand_feats)
        idx = max(0, min(act, k - 1))
        travel = float(cand_feats[idx, 0]) * 60.0
        call_obj = sim.calls_by_id.get(int(dec.call_id)) if dec.call_id is not None else None
        is_crit = call_obj is not None and call_obj.priority == 1
        if idx == 0:
            return (
                f"Critical SLA priority (nearest unit, {travel:.1f}m)"
                if is_crit
                else f"Nearest available unit ({travel:.1f}m)"
            )
        saved = max(0.0, (float(cand_feats[0, 5]) - float(cand_feats[idx, 5])) / 10.0)
        return f"Coverage-preserving (#{idx + 1} nearest, {travel:.1f}m, +{saved:.3f} survival kept)"

    if dec.kind == "reposition":
        dst_z = act - k
        src_z = int(dec.unit_zone or 0)
        if dst_z == src_z or not (0 <= dst_z < z):
            return None
        zone_feats = obs[:z_end].reshape(z, env.num_zone_feats)
        gain = float(zone_feats[dst_z, 7]) / 10.0
        travel = float(zone_feats[dst_z, 6]) * 60.0
        return f"Survival reposition Z{src_z} -> Z{dst_z} ({gain:+.3f} survival, {travel:.1f}m)"

    if dec.kind == "queue_dispatch":
        q_idx = max(0, min(act - (k + z), q - 1))
        queue_feats = obs[c_end : c_end + env.num_queue_feats * q].reshape(q, env.num_queue_feats)
        travel = float(queue_feats[q_idx, 0]) * 60.0
        wait = float(queue_feats[q_idx, 1]) * 120.0
        is_crit = float(queue_feats[q_idx, 2]) > 0.5
        prefix = "Critical-first queue match" if is_crit else "Queue match"
        return f"{prefix} ({travel:.1f}m, waited {wait:.1f}m)"

    return None


def evaluate_rl_policy(
    model: MaskablePPO,
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    calls: list[Call],
    *,
    version: str = "A",
    fleet_size: int | None = None,
    scenario: str = "normal",
    start_hour: float | None = None,
    record_events: bool = False,
) -> tuple[SimMetrics, Simulator]:
    """Run a trained MaskablePPO policy deterministically on a fixed call sequence."""
    env = AmbulanceDispatchEnv(
        city=city,
        demand_gen=demand_gen,
        config=config,
        version=version,
        scenario=scenario,
        fleet_size=fleet_size,
        fixed_calls=calls,
        strict_mask=True,
        record_events=record_events,
    )
    reset_options = {"start_hour": float(start_hour)} if start_hour is not None else None
    obs, _ = env.reset(seed=0, options=reset_options)
    done = False
    info: dict[str, Any] = {}
    while not done:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        act = int(action)
        reason = _build_decision_reason(env, act, obs) if record_events else None
        prev_len = len(env.sim.events) if (record_events and env.sim is not None) else 0
        obs, _, done, _, info = env.step(act)
        if record_events and reason is not None and env.sim is not None:
            for ev in env.sim.events[prev_len:]:
                if ev.get("type") == "trip_started" and ev.get("mode") in ("to_call", "reposition"):
                    ev["reason"] = reason

    assert env.sim is not None
    metrics = info.get("metrics") or env.sim.metrics()
    return metrics, env.sim


class ValidationCheckpointCallback(BaseCallback):
    """Evaluate on held-out validation seeds and save the best checkpoint by mean response time."""

    def __init__(
        self,
        *,
        city: CityModel,
        demand_gen: DemandGenerator,
        config: dict[str, Any],
        val_call_sets: list[list[Call]],
        version: str,
        fleet_size: int | None,
        eval_freq: int,
        best_model_path: Path,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.city = city
        self.demand_gen = demand_gen
        self.config = config
        self.val_call_sets = val_call_sets
        self.version = version
        self.fleet_size = fleet_size
        self.eval_freq = int(max(1, eval_freq))
        self.best_model_path = best_model_path
        self.best_mean_response = float("inf")
        self._last_eval_step = 0
        self.history: list[dict[str, float]] = []

        sim_cfg = config["sim"]
        eff_fleet = int(fleet_size if fleet_size is not None else sim_cfg["fleet_size"])
        self._ref_means = [
            run_baseline(
                "nearest_free",
                city,
                calls,
                fleet_size=eff_fleet,
                target_response_minutes=float(sim_cfg["target_response_minutes"]),
                standard_target_response_minutes=float(sim_cfg.get("standard_target_response_minutes", 15.0)),
                start_hour=demand_gen.default_start_hour,
                traffic_curve=sim_cfg.get("traffic_curve"),
            )[0].mean_response_min
            for calls in val_call_sets
        ]

    def _run_validation(self) -> None:
        assert isinstance(self.model, MaskablePPO)
        metrics_list = [
            evaluate_rl_policy(
                self.model,
                self.city,
                self.demand_gen,
                self.config,
                calls,
                version=self.version,
                fleet_size=self.fleet_size,
            )[0]
            for calls in self.val_call_sets
        ]
        mean_resp = float(np.mean([m.mean_response_min for m in metrics_list]))
        p90_resp = float(np.mean([m.p90_response_min for m in metrics_list]))
        share_target = float(np.mean([m.share_within_target for m in metrics_list]))
        crit_mean = float(np.mean([m.critical_mean_response_min for m in metrics_list]))
        win_rate = float(
            np.mean([m.mean_response_min < ref for m, ref in zip(metrics_list, self._ref_means)])
        )
        tau_min = float(self.config.get("rl", {}).get("survival_tau_min", 15.0))
        surv_score = float(
            np.mean(
                [
                    float(np.mean(np.exp(-np.asarray(m.response_times, dtype=np.float64) / tau_min)))
                    if m.response_times
                    else 1.0
                    for m in metrics_list
                ]
            )
        )

        self.logger.record("val/mean_response_min", mean_resp)
        self.logger.record("val/p90_response_min", p90_resp)
        self.logger.record("val/share_within_target", share_target)
        self.logger.record("val/critical_mean_response_min", crit_mean)
        self.logger.record("val/survival_score", surv_score)
        self.logger.record("val/win_rate_vs_nearest", win_rate)

        self.history.append(
            {
                "timesteps": float(self.num_timesteps),
                "mean_response_min": mean_resp,
                "p90_response_min": p90_resp,
                "share_within_target": share_target,
                "critical_mean_response_min": crit_mean,
                "survival_score": surv_score,
                "win_rate_vs_nearest": win_rate,
            }
        )
        if mean_resp < self.best_mean_response:
            self.best_mean_response = mean_resp
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.best_model_path)

    def _on_training_start(self) -> None:
        self._run_validation()

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_validation()
        return True

    def _on_training_end(self) -> None:
        if not self.history:
            self._run_validation()


def warm_start_bc(
    model: MaskablePPO,
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    *,
    version: str = "B",
    fleet_size: int | None = None,
    bc_episodes: int = 60,
    bc_epochs: int = 25,
    bc_lr: float = 3e-3,
    bc_batch_size: int = 128,
    seed: int = 42,
) -> dict[str, float]:
    """Pre-train MaskablePPO's actor head via masked Behavior Cloning on coverage_heuristic."""
    env = AmbulanceDispatchEnv(
        city=city,
        demand_gen=demand_gen,
        config=config,
        version=version,
        fleet_size=fleet_size,
        strict_mask=True,
    )
    start_hours = [6.0, 17.0, 22.0]
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []

    for ep in range(bc_episodes):
        sh = start_hours[ep % len(start_hours)]
        obs, _ = env.reset(seed=ep, options={"start_hour": sh})
        done = False
        travel_w = float(config.get("rl", {}).get("reposition_teacher_travel_weight", 0.002))
        while not done:
            decision = env._decision
            if decision is None:
                break
            mask = env.action_masks()
            if decision.kind == "dispatch":
                expert_action = _survival_teacher_dispatch(env, decision)
            elif decision.kind == "reposition":
                target_z = _survival_teacher_reposition(env, decision, travel_weight=travel_w)
                expert_action = env.k_nearest + int(target_z)
            else:
                expert_action = env.k_nearest + env.city.num_zones
            obs_list.append(obs.copy())
            mask_list.append(mask.copy())
            act_list.append(int(expert_action))
            obs, _, done, _, _ = env.step(expert_action)

    n_samples = len(obs_list)
    if n_samples == 0:
        return {"bc_samples": 0.0, "bc_final_loss": 0.0, "bc_accuracy": 0.0}

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    mask_arr = np.asarray(mask_list, dtype=bool)
    act_arr = np.asarray(act_list, dtype=np.int64)

    policy = model.policy
    if hasattr(policy.mlp_extractor, "actor_parameters"):
        actor_params = (
            list(policy.pi_features_extractor.parameters())
            + list(policy.mlp_extractor.actor_parameters())
            + list(policy.action_net.parameters())
        )
    else:
        actor_params = (
            list(policy.pi_features_extractor.parameters())
            + list(policy.mlp_extractor.policy_net.parameters())
            + list(policy.action_net.parameters())
        )
    optimizer = torch.optim.Adam(actor_params, lr=bc_lr)
    rng = np.random.default_rng(seed)

    policy.set_training_mode(True)
    final_loss = 0.0
    for _ in range(bc_epochs):
        perm = rng.permutation(n_samples)
        epoch_losses: list[float] = []
        for start in range(0, n_samples, bc_batch_size):
            idx = perm[start : start + bc_batch_size]
            obs_t = torch.as_tensor(obs_arr[idx], device=model.device)
            act_t = torch.as_tensor(act_arr[idx], device=model.device)
            dist = policy.get_distribution(obs_t, action_masks=mask_arr[idx])
            loss = -dist.log_prob(act_t).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        final_loss = float(np.mean(epoch_losses))

    policy.set_training_mode(False)
    with torch.no_grad():
        obs_t = torch.as_tensor(obs_arr, device=model.device)
        dist = policy.get_distribution(obs_t, action_masks=mask_arr)
        preds = dist.distribution.probs.argmax(dim=-1).cpu().numpy()
        bc_acc = float(np.mean(preds == act_arr))

    return {
        "bc_samples": float(n_samples),
        "bc_final_loss": final_loss,
        "bc_accuracy": bc_acc,
    }


def train_agent(
    config: dict[str, Any],
    city: CityModel,
    *,
    version: str = "A",
    policy_type: str = "deep_score",
    domain_randomize: bool = False,
    total_timesteps: int = 50_000,
    fleet_size: int | None = None,
    val_seeds: int = 10,
    eval_freq: int = 5_000,
    n_steps: int = 512,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    ent_coef: float = 0.01,
    clip_range: float = 0.2,
    warm_start: bool = False,
    bc_episodes: int = 60,
    bc_epochs: int = 25,
    bc_lr: float = 3e-3,
    seed: int = 42,
    out_dir: str | Path = "results/models",
    tb_log_dir: str | Path | None = "results/tb_logs",
    verbose: int = 0,
) -> dict[str, Any]:
    """Train a MaskablePPO agent (Version A or Version B) with held-out validation checkpointing."""
    if policy_type not in ("deep_score", "mlp"):
        raise ValueError(f"policy_type must be 'deep_score' or 'mlp', got {policy_type!r}")

    demand_gen = DemandGenerator(config)
    rl_cfg = config.get("rl", {})
    gamma = float(rl_cfg.get("gamma", 0.99))
    k_nearest = int(rl_cfg.get("k_nearest", 5))
    q_candidates = int(rl_cfg.get("q_candidates", 8))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_path = out_path / f"ppo_version_{version}_best.zip"
    final_path = out_path / f"ppo_version_{version}_final.zip"
    meta_path = out_path / f"ppo_version_{version}_train_meta.json"

    train_hours = [6.0, 12.0, 17.0, 22.0] if domain_randomize else [6.0, 17.0, 22.0]
    rand_scenarios = ["normal", "normal", "rush_hour", "local_surge"] if domain_randomize else None
    rand_fleets = [6, 10, 15, 20] if (domain_randomize and fleet_size is None) else None

    masked_env = make_masked_env(
        city,
        demand_gen,
        config,
        version=version,
        scenario="normal",
        randomize_scenarios=rand_scenarios,
        fleet_size=fleet_size,
        fleet_sizes=rand_fleets,
        start_hours=train_hours,
        seed_offset=0,
    )

    val_call_sets = [
        demand_gen.generate_calls(city, seed=1000 + s, scenario="normal")
        for s in range(val_seeds)
    ]
    callback = ValidationCheckpointCallback(
        city=city,
        demand_gen=demand_gen,
        config=config,
        val_call_sets=val_call_sets,
        version=version,
        fleet_size=fleet_size,
        eval_freq=eval_freq,
        best_model_path=best_path,
        verbose=verbose,
    )

    tb_str = None
    if tb_log_dir is not None:
        tb_path = Path(tb_log_dir)
        tb_path.mkdir(parents=True, exist_ok=True)
        tb_str = str(tb_path)

    if policy_type == "deep_score":
        policy_cls: Any = DeepScoreMaskablePolicy
        policy_kwargs: dict[str, Any] | None = {
            "num_zones": city.num_zones,
            "k_nearest": k_nearest,
            "q_candidates": q_candidates,
            "version": version,
            "hidden_dim": 64,
        }
    else:
        policy_cls = "MlpPolicy"
        policy_kwargs = None

    model = MaskablePPO(
        policy_cls,
        masked_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        ent_coef=ent_coef,
        clip_range=clip_range,
        policy_kwargs=policy_kwargs,
        seed=seed,
        tensorboard_log=tb_str,
        verbose=verbose,
    )

    bc_stats: dict[str, float] | None = None
    if warm_start:
        bc_stats = warm_start_bc(
            model,
            city,
            demand_gen,
            config,
            version=version,
            fleet_size=fleet_size,
            bc_episodes=bc_episodes,
            bc_epochs=bc_epochs,
            bc_lr=bc_lr,
            seed=seed,
        )

    model.learn(
        total_timesteps=int(total_timesteps),
        callback=callback,
        tb_log_name=f"ppo_version_{version}",
    )
    model.save(final_path)

    meta = {
        "version": version,
        "policy_type": policy_type,
        "domain_randomize": bool(domain_randomize),
        "city": city.meta.get("name"),
        "fleet_size": int(fleet_size if fleet_size is not None else config["sim"]["fleet_size"]),
        "total_timesteps": int(total_timesteps),
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "gamma": gamma,
        "ent_coef": float(ent_coef),
        "clip_range": float(clip_range),
        "warm_start": bool(warm_start),
        "bc_stats": bc_stats,
        "seed": int(seed),
        "val_seeds": int(val_seeds),
        "best_val_mean_response_min": float(callback.best_mean_response),
        "best_model_path": str(best_path),
        "final_model_path": str(final_path),
        "val_history": callback.history,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MaskablePPO agent (Version A or Version B).")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--version", default="A", choices=("A", "B"), help="Agent version.")
    parser.add_argument("--policy-type", default="deep_score", choices=("deep_score", "mlp"), help="Policy architecture.")
    parser.add_argument("--domain-randomize", action="store_true", help="Mix normal/rush/surge scenarios during training.")
    parser.add_argument("--timesteps", type=int, default=50_000, help="Total training timesteps.")
    parser.add_argument("--fleet-size", type=int, default=None, help="Optional fleet size override.")
    parser.add_argument("--val-seeds", type=int, default=10, help="Number of validation seeds.")
    parser.add_argument("--eval-freq", type=int, default=5_000, help="Validation frequency in timesteps.")
    parser.add_argument("--n-steps", type=int, default=512, help="Rollout steps per update.")
    parser.add_argument("--batch-size", type=int, default=64, help="PPO minibatch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy coefficient.")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range.")
    parser.add_argument("--warm-start-bc", action="store_true", help="Warm-start actor via behavior cloning.")
    parser.add_argument("--bc-episodes", type=int, default=60, help="Number of BC demonstration episodes.")
    parser.add_argument("--bc-epochs", type=int, default=25, help="Number of BC training epochs.")
    parser.add_argument("--bc-lr", type=float, default=3e-3, help="Behavior cloning learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Training random seed.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic grid city.")
    parser.add_argument("--out-dir", default="results/models", help="Output directory for model checkpoints.")
    parser.add_argument("--verbose", type=int, default=1, help="SB3 verbosity level.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["city"]["cache_dir"])
    if not args.synthetic and (cache_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(cache_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    meta = train_agent(
        cfg,
        city,
        version=args.version,
        policy_type=args.policy_type,
        domain_randomize=args.domain_randomize,
        total_timesteps=args.timesteps,
        fleet_size=args.fleet_size,
        val_seeds=args.val_seeds,
        eval_freq=args.eval_freq,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        clip_range=args.clip_range,
        warm_start=args.warm_start_bc,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        bc_lr=args.bc_lr,
        seed=args.seed,
        out_dir=args.out_dir,
        verbose=args.verbose,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
