"""Paired multi-seed policy evaluation, 95% confidence intervals, and report figures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from scipy import stats

from src.baselines import BASELINES, run_baseline
from src.city import CityModel, build_synthetic_city, load_config
from src.demand import DemandGenerator, VALID_SCENARIOS
import src.policy  # noqa: F401
from src.sim import SimMetrics
from src.train import evaluate_rl_policy

POLICY_LABELS = {
    "nearest_free": "Nearest free",
    "return_to_base": "Return to base",
    "coverage_heuristic": "Coverage heuristic",
    "ppo_A": "PPO (Version A)",
    "ppo_B": "PPO (Version B)",
}


def summarize_metric(values: list[float]) -> dict[str, float]:
    """Compute mean, sample std, and 95% t-interval for a list of seed metrics."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_half": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_half = t_crit * std / math.sqrt(n)
    else:
        ci_half = 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_half": float(ci_half),
        "ci95_low": float(mean - ci_half),
        "ci95_high": float(mean + ci_half),
    }


def paired_comparison(policy_vals: list[float], ref_vals: list[float]) -> dict[str, float]:
    """Compute paired difference summary (policy - ref) and two-sided paired t-test p-value."""
    p_arr = np.asarray(policy_vals, dtype=np.float64)
    r_arr = np.asarray(ref_vals, dtype=np.float64)
    diffs = p_arr - r_arr
    diff_stats = summarize_metric(diffs.tolist())
    if len(diffs) < 2 or np.allclose(diffs, 0.0) or diff_stats["std"] <= 1e-12:
        p_value = 1.0
    else:
        _, p_val = stats.ttest_rel(p_arr, r_arr)
        p_value = float(p_val) if np.isfinite(p_val) else 1.0
    return {
        "mean_diff": diff_stats["mean"],
        "ci95_half": diff_stats["ci95_half"],
        "p_value": p_value,
    }


def _plot_bar_metrics(summary: dict[str, dict[str, Any]], out_path: Path, target_min: float) -> None:
    policies = list(summary.keys())
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    specs = [
        ("mean_response_min", "Mean Response Time (min)", 1.0),
        ("p90_response_min", "90th Percentile Response (min)", 1.0),
        ("share_within_target", f"Within {target_min:.0f} min (%)", 100.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(policies))
    colors = ["#6c757d", "#4c72b0", "#2ca02c", "#ff7f0e", "#d62728"]

    for ax, (metric_key, title, scale) in zip(axes, specs):
        means = [summary[p][metric_key]["mean"] * scale for p in policies]
        errs = [summary[p][metric_key]["ci95_half"] * scale for p in policies]
        ax.bar(x, means, yerr=errs, capsize=4, color=colors[: len(policies)], alpha=0.88)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_response_distributions(
    all_response_times: dict[str, list[float]],
    out_path: Path,
    target_min: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for policy, times in all_response_times.items():
        if not times:
            continue
        sorted_t = np.sort(np.asarray(times, dtype=np.float64))
        cdf = np.arange(1, len(sorted_t) + 1) / float(len(sorted_t))
        ax.plot(sorted_t, cdf * 100.0, label=POLICY_LABELS.get(policy, policy), linewidth=2.0)

    ax.axvline(target_min, color="black", linestyle="--", linewidth=1.2, label=f"Target ({target_min:.0f} min)")
    ax.set_xlabel("Response Time (minutes)")
    ax.set_ylabel("Calls Reached (%)")
    ax.set_title("Empirical Response-Time Distribution Across Test Seeds")
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_policies(
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    *,
    test_seeds: list[int],
    scenario: str = "normal",
    fleet_size: int | None = None,
    model_a_path: str | Path | None = None,
    model_b_path: str | Path | None = None,
    out_dir: str | Path = "results",
    tag: str = "eval",
    make_plots: bool = True,
) -> dict[str, Any]:
    """Evaluate all baselines and available RL checkpoints on identical test call sequences."""
    sim_cfg = config["sim"]
    eff_fleet = int(fleet_size if fleet_size is not None else sim_cfg["fleet_size"])
    target_min = float(sim_cfg["target_response_minutes"])
    std_target_min = float(sim_cfg.get("standard_target_response_minutes", 15.0))
    traffic_curve = sim_cfg.get("traffic_curve")
    traffic_scale = float(sim_cfg.get("rush_traffic_multiplier", 1.25)) if scenario == "rush_hour" else 1.0
    move_budget = int(sim_cfg.get("max_reposition_moves_per_job", 1))
    drain_end = bool(sim_cfg.get("drain_queue_at_end", True))

    call_sets = {s: demand_gen.generate_calls(city, seed=s, scenario=scenario) for s in test_seeds}

    loaded_models: dict[str, tuple[str, MaskablePPO]] = {}
    if model_a_path is not None and Path(model_a_path).exists():
        loaded_models["ppo_A"] = ("A", MaskablePPO.load(model_a_path))
    if model_b_path is not None and Path(model_b_path).exists():
        loaded_models["ppo_B"] = ("B", MaskablePPO.load(model_b_path))

    policy_names = list(BASELINES.keys()) + list(loaded_models.keys())
    per_seed_rows: list[dict[str, Any]] = []
    per_policy_metrics: dict[str, list[SimMetrics]] = {p: [] for p in policy_names}
    per_policy_survival: dict[str, list[float]] = {p: [] for p in policy_names}
    all_response_times: dict[str, list[float]] = {p: [] for p in policy_names}
    tau_min = float(config.get("rl", {}).get("survival_tau_min", 15.0))

    for seed in test_seeds:
        calls = call_sets[seed]
        for pname in policy_names:
            if pname in BASELINES:
                m, _ = run_baseline(
                    pname,
                    city,
                    calls,
                    fleet_size=eff_fleet,
                    target_response_minutes=target_min,
                    standard_target_response_minutes=std_target_min,
                    start_hour=demand_gen.default_start_hour,
                    traffic_curve=traffic_curve,
                    traffic_scale=traffic_scale,
                    max_reposition_moves_per_job=move_budget,
                    drain_queue_at_end=drain_end,
                )
            else:
                ver, model = loaded_models[pname]
                m, _ = evaluate_rl_policy(
                    model,
                    city,
                    demand_gen,
                    config,
                    calls,
                    version=ver,
                    fleet_size=eff_fleet,
                    scenario=scenario,
                    start_hour=demand_gen.default_start_hour,
                )

            surv_score = (
                float(np.mean(np.exp(-np.asarray(m.response_times, dtype=np.float64) / tau_min)))
                if m.response_times
                else 1.0
            )
            per_policy_metrics[pname].append(m)
            per_policy_survival[pname].append(surv_score)
            all_response_times[pname].extend(m.response_times)
            per_seed_rows.append(
                {
                    "seed": seed,
                    "policy": pname,
                    "scenario": scenario,
                    "fleet_size": eff_fleet,
                    "num_calls": m.num_calls,
                    "num_served": m.num_served,
                    "mean_response_min": m.mean_response_min,
                    "p90_response_min": m.p90_response_min,
                    "share_within_target": m.share_within_target,
                    "expected_survival_score": surv_score,
                    "critical_mean_response_min": m.critical_mean_response_min,
                    "critical_share_within_target": m.critical_share_within_target,
                    "standard_mean_response_min": m.standard_mean_response_min,
                    "standard_share_within_target": m.standard_share_within_target,
                    "mean_queue_wait_min": m.mean_queue_wait_min,
                    "num_repositions": m.num_repositions,
                    "total_reposition_min": m.total_reposition_min,
                    "num_redirects": m.num_redirects,
                }
            )

    summary: dict[str, dict[str, Any]] = {}
    metric_fields = (
        "mean_response_min",
        "p90_response_min",
        "share_within_target",
        "critical_mean_response_min",
        "critical_share_within_target",
        "standard_mean_response_min",
        "standard_share_within_target",
        "mean_queue_wait_min",
        "num_repositions",
        "total_reposition_min",
    )
    for pname in policy_names:
        ms = per_policy_metrics[pname]
        summary[pname] = {
            field: summarize_metric([float(getattr(m, field)) for m in ms])
            for field in metric_fields
        }
        summary[pname]["expected_survival_score"] = summarize_metric(per_policy_survival[pname])

    paired: dict[str, dict[str, Any]] = {}
    for ref in ("nearest_free", "coverage_heuristic"):
        if ref not in per_policy_metrics:
            continue
        ref_means = [m.mean_response_min for m in per_policy_metrics[ref]]
        ref_p90s = [m.p90_response_min for m in per_policy_metrics[ref]]
        ref_shares = [m.share_within_target for m in per_policy_metrics[ref]]
        ref_crit_means = [m.critical_mean_response_min for m in per_policy_metrics[ref]]
        ref_crit_shares = [m.critical_share_within_target for m in per_policy_metrics[ref]]
        ref_surv = per_policy_survival[ref]
        paired[ref] = {}
        for pname in policy_names:
            if pname == ref:
                continue
            paired[ref][pname] = {
                "mean_response_min": paired_comparison(
                    [m.mean_response_min for m in per_policy_metrics[pname]],
                    ref_means,
                ),
                "p90_response_min": paired_comparison(
                    [m.p90_response_min for m in per_policy_metrics[pname]],
                    ref_p90s,
                ),
                "share_within_target": paired_comparison(
                    [m.share_within_target for m in per_policy_metrics[pname]],
                    ref_shares,
                ),
                "critical_mean_response_min": paired_comparison(
                    [m.critical_mean_response_min for m in per_policy_metrics[pname]],
                    ref_crit_means,
                ),
                "critical_share_within_target": paired_comparison(
                    [m.critical_share_within_target for m in per_policy_metrics[pname]],
                    ref_crit_shares,
                ),
                "expected_survival_score": paired_comparison(
                    per_policy_survival[pname],
                    ref_surv,
                ),
            }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / f"eval_{tag}_per_seed.csv"
    json_path = out_path / f"eval_{tag}.json"
    pd.DataFrame(per_seed_rows).to_csv(csv_path, index=False)

    outputs: dict[str, str] = {"csv": str(csv_path), "json": str(json_path)}
    if make_plots:
        bars_path = out_path / f"fig_{tag}_bars.png"
        dist_path = out_path / f"fig_{tag}_dist.png"
        _plot_bar_metrics(summary, bars_path, target_min)
        _plot_response_distributions(all_response_times, dist_path, target_min)
        outputs["fig_bars"] = str(bars_path)
        outputs["fig_dist"] = str(dist_path)

    report = {
        "tag": tag,
        "city": city.meta.get("name"),
        "scenario": scenario,
        "fleet_size": eff_fleet,
        "target_response_minutes": target_min,
        "num_seeds": len(test_seeds),
        "test_seeds": test_seeds,
        "summary": summary,
        "paired_vs_reference": paired,
        "outputs": outputs,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def run_robustness_suite(
    city: CityModel,
    demand_gen: DemandGenerator,
    config: dict[str, Any],
    *,
    test_seeds: list[int],
    model_a_path: str | Path | None = None,
    model_b_path: str | Path | None = None,
    out_dir: str | Path = "results",
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run main comparison, fleet-size sweep (10, 20, 30), and scenario stress tests."""
    suite_reports: dict[str, Any] = {}
    for fleet in (10, 20, 30):
        tag = f"normal_fleet{fleet}"
        suite_reports[tag] = evaluate_policies(
            city,
            demand_gen,
            config,
            test_seeds=test_seeds,
            scenario="normal",
            fleet_size=fleet,
            model_a_path=model_a_path,
            model_b_path=model_b_path,
            out_dir=out_dir,
            tag=tag,
            make_plots=make_plots,
        )

    for scen in ("rush_hour", "local_surge", "shifted"):
        tag = f"{scen}_fleet{config['sim']['fleet_size']}"
        suite_reports[tag] = evaluate_policies(
            city,
            demand_gen,
            config,
            test_seeds=test_seeds,
            scenario=scen,
            fleet_size=None,
            model_a_path=model_a_path,
            model_b_path=model_b_path,
            out_dir=out_dir,
            tag=tag,
            make_plots=make_plots,
        )

    suite_path = Path(out_dir) / "eval_suite_summary.json"
    with suite_path.open("w", encoding="utf-8") as f:
        json.dump(suite_reports, f, indent=2)
    return suite_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired multi-seed policy evaluation and figure export.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--seeds", type=int, default=30, help="Number of test seeds.")
    parser.add_argument("--seed-start", type=int, default=2000, help="Starting test seed.")
    parser.add_argument("--scenario", default="normal", choices=VALID_SCENARIOS, help="Demand scenario.")
    parser.add_argument("--fleet-size", type=int, default=None, help="Optional fleet size override.")
    parser.add_argument("--model-a", default="results/models/ppo_version_A_best.zip", help="Version A checkpoint path.")
    parser.add_argument("--model-b", default="results/models/ppo_version_B_best.zip", help="Version B checkpoint path.")
    parser.add_argument("--out-dir", default="results", help="Output directory for CSV, JSON, and figures.")
    parser.add_argument("--tag", default="eval", help="Output filename tag.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    parser.add_argument("--suite", action="store_true", help="Run full fleet-size and scenario robustness suite.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic grid city.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["city"]["cache_dir"])
    if not args.synthetic and (cache_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(cache_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    demand_gen = DemandGenerator(cfg)
    test_seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    if args.suite:
        reports = run_robustness_suite(
            city,
            demand_gen,
            cfg,
            test_seeds=test_seeds,
            model_a_path=args.model_a,
            model_b_path=args.model_b,
            out_dir=args.out_dir,
            make_plots=not args.no_plots,
        )
        print(json.dumps({k: v["outputs"] for k, v in reports.items()}, indent=2))
    else:
        report = evaluate_policies(
            city,
            demand_gen,
            cfg,
            test_seeds=test_seeds,
            scenario=args.scenario,
            fleet_size=args.fleet_size,
            model_a_path=args.model_a,
            model_b_path=args.model_b,
            out_dir=args.out_dir,
            tag=args.tag,
            make_plots=not args.no_plots,
        )
        print(json.dumps({"outputs": report["outputs"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
