"""30-seed paired ablation: Nearest-First vs. OR Survival Heuristic vs. Trained Residual PPO (Version B)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO

from src.baselines import run_baseline
from src.city import CityModel, load_config
from src.demand import DemandGenerator
from src.env import make_masked_env
from src.evaluate import paired_comparison, summarize_metric
from src.policy import DeepScoreMaskablePolicy
from src.sim import SimMetrics
from src.train import evaluate_rl_policy


def build_zero_residual_or_heuristic(
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
) -> MaskablePPO:
    """Create an untrained Residual DeepScoreMaskablePolicy representing the pure OR physics prior."""
    rl_cfg = config.get("rl", {})
    masked_env = make_masked_env(city, demand_gen, config, version="B")
    return MaskablePPO(
        DeepScoreMaskablePolicy,
        masked_env,
        policy_kwargs={
            "num_zones": city.num_zones,
            "k_nearest": int(rl_cfg.get("k_nearest", 5)),
            "q_candidates": int(rl_cfg.get("q_candidates", 8)),
            "version": "B",
            "hidden_dim": 64,
        },
        seed=42,
        verbose=0,
    )


def run_ablation(
    config_path: str | Path = "config/default.yaml",
    *,
    model_b_path: str | Path = "results/models/ppo_version_B_best.zip",
    out_path: str | Path = "results/ablation_or_vs_rl.json",
    num_seeds: int = 30,
    seed_start: int = 2000,
) -> dict[str, Any]:
    """Compare nearest_free, zero-residual OR heuristic, and trained ppo_B across 5 slices."""
    cfg = load_config(config_path)
    city = CityModel.load(cfg["city"]["cache_dir"])
    gen = DemandGenerator(cfg)
    sim_cfg = cfg["sim"]
    tau_min = float(cfg.get("rl", {}).get("survival_tau_min", 15.0))
    target_min = float(sim_cfg["target_response_minutes"])
    std_target_min = float(sim_cfg.get("standard_target_response_minutes", 15.0))
    traffic_curve = sim_cfg.get("traffic_curve")
    move_budget = int(sim_cfg.get("max_reposition_moves_per_job", 1))
    drain_end = bool(sim_cfg.get("drain_queue_at_end", True))

    or_model = build_zero_residual_or_heuristic(city, gen, cfg)
    rl_model = MaskablePPO.load(model_b_path)
    test_seeds = list(range(seed_start, seed_start + num_seeds))

    slices = [
        ("normal_fleet20", "normal", 20),
        ("normal_fleet6", "normal", 6),
        ("rush_hour_fleet20", "rush_hour", 20),
        ("local_surge_fleet20", "local_surge", 20),
        ("shifted_fleet20", "shifted", 20),
    ]

    report: dict[str, Any] = {"num_seeds": num_seeds, "test_seeds": test_seeds, "slices": {}}
    metric_fields = (
        "mean_response_min",
        "p90_response_min",
        "share_within_target",
        "critical_mean_response_min",
        "critical_share_within_target",
        "mean_queue_wait_min",
        "num_repositions",
    )

    for slice_name, scen, fleet in slices:
        t_scale = float(sim_cfg.get("rush_traffic_multiplier", 1.25)) if scen == "rush_hour" else 1.0
        call_sets = {s: gen.generate_calls(city, seed=s, scenario=scen) for s in test_seeds}

        metrics_by_pol: dict[str, list[SimMetrics]] = {
            "nearest_free": [],
            "or_survival_heuristic": [],
            "ppo_B": [],
        }
        surv_by_pol: dict[str, list[float]] = {k: [] for k in metrics_by_pol}

        for s in test_seeds:
            calls = call_sets[s]
            m_nf, _ = run_baseline(
                "nearest_free",
                city,
                calls,
                fleet_size=fleet,
                target_response_minutes=target_min,
                standard_target_response_minutes=std_target_min,
                start_hour=gen.default_start_hour,
                traffic_curve=traffic_curve,
                traffic_scale=t_scale,
                max_reposition_moves_per_job=move_budget,
                drain_queue_at_end=drain_end,
            )
            m_or, _ = evaluate_rl_policy(
                or_model,
                city,
                gen,
                cfg,
                calls,
                version="B",
                fleet_size=fleet,
                scenario=scen,
                start_hour=gen.default_start_hour,
            )
            m_rl, _ = evaluate_rl_policy(
                rl_model,
                city,
                gen,
                cfg,
                calls,
                version="B",
                fleet_size=fleet,
                scenario=scen,
                start_hour=gen.default_start_hour,
            )

            for pname, m in (("nearest_free", m_nf), ("or_survival_heuristic", m_or), ("ppo_B", m_rl)):
                metrics_by_pol[pname].append(m)
                surv = (
                    float(np.mean(np.exp(-np.asarray(m.response_times, dtype=np.float64) / tau_min)))
                    if m.response_times
                    else 1.0
                )
                surv_by_pol[pname].append(surv)

        summary: dict[str, Any] = {}
        for pname, ms in metrics_by_pol.items():
            summary[pname] = {f: summarize_metric([float(getattr(m, f)) for m in ms]) for f in metric_fields}
            summary[pname]["expected_survival_score"] = summarize_metric(surv_by_pol[pname])

        rl_means = [m.mean_response_min for m in metrics_by_pol["ppo_B"]]
        or_means = [m.mean_response_min for m in metrics_by_pol["or_survival_heuristic"]]
        nf_means = [m.mean_response_min for m in metrics_by_pol["nearest_free"]]

        paired_rl_vs_or = {
            "mean_response_min": paired_comparison(rl_means, or_means),
            "p90_response_min": paired_comparison(
                [m.p90_response_min for m in metrics_by_pol["ppo_B"]],
                [m.p90_response_min for m in metrics_by_pol["or_survival_heuristic"]],
            ),
            "critical_mean_response_min": paired_comparison(
                [m.critical_mean_response_min for m in metrics_by_pol["ppo_B"]],
                [m.critical_mean_response_min for m in metrics_by_pol["or_survival_heuristic"]],
            ),
            "expected_survival_score": paired_comparison(surv_by_pol["ppo_B"], surv_by_pol["or_survival_heuristic"]),
            "win_rate_rl_vs_or": float(np.mean([r < o for r, o in zip(rl_means, or_means)])),
            "win_rate_rl_vs_nf": float(np.mean([r < n for r, n in zip(rl_means, nf_means)])),
        }
        report["slices"][slice_name] = {
            "scenario": scen,
            "fleet_size": fleet,
            "summary": summary,
            "paired_rl_vs_or": paired_rl_vs_or,
        }

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-seed ablation: Nearest vs OR Heuristic vs Residual PPO.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--model-b", default="results/models/ppo_version_B_best.zip")
    parser.add_argument("--out", default="results/ablation_or_vs_rl.json")
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    rep = run_ablation(args.config, model_b_path=args.model_b, out_path=args.out, num_seeds=args.seeds)
    for name, sdata in rep["slices"].items():
        nf = sdata["summary"]["nearest_free"]["mean_response_min"]["mean"]
        orh = sdata["summary"]["or_survival_heuristic"]["mean_response_min"]["mean"]
        rl = sdata["summary"]["ppo_B"]["mean_response_min"]["mean"]
        p_rl_or = sdata["paired_rl_vs_or"]["mean_response_min"]["p_value"]
        diff_rl_or = sdata["paired_rl_vs_or"]["mean_response_min"]["mean_diff"]
        win_or = sdata["paired_rl_vs_or"]["win_rate_rl_vs_or"]
        win_nf = sdata["paired_rl_vs_or"]["win_rate_rl_vs_nf"]
        print(
            f"{name:22s} | NF={nf:6.2f}m | OR={orh:6.2f}m | RL={rl:6.2f}m | RL-OR={diff_rl_or:+6.2f}m (p={p_rl_or:.2e}, win_OR={win_or*100:.0f}%, win_NF={win_nf*100:.0f}%)"
        )


if __name__ == "__main__":
    main()
