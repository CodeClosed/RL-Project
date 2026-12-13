"""End-to-end tests for Module 5 (src/train.py and src/evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.city import build_synthetic_city, load_config
from src.demand import DemandGenerator
from src.evaluate import evaluate_policies, paired_comparison, summarize_metric
from src.train import train_agent


def test_summarize_and_paired_comparison() -> None:
    s = summarize_metric([10.0, 12.0, 14.0])
    assert s["n"] == 3
    assert s["mean"] == 12.0
    assert s["ci95_low"] < s["mean"] < s["ci95_high"]

    same = paired_comparison([10.0, 11.0, 12.0], [10.0, 11.0, 12.0])
    assert same["mean_diff"] == 0.0
    assert same["p_value"] == 1.0


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    demand_gen = DemandGenerator(cfg)

    models_dir = tmp_path / "models"
    tb_dir = tmp_path / "tb"
    eval_dir = tmp_path / "results"

    for version in ("A", "B"):
        meta = train_agent(
            cfg,
            city,
            version=version,
            total_timesteps=128,
            fleet_size=10,
            val_seeds=2,
            eval_freq=64,
            n_steps=64,
            batch_size=32,
            seed=42,
            out_dir=models_dir,
            tb_log_dir=tb_dir,
            verbose=0,
        )
        assert Path(meta["best_model_path"]).exists()
        assert Path(meta["final_model_path"]).exists()
        assert (models_dir / f"ppo_version_{version}_train_meta.json").exists()
        assert len(meta["val_history"]) >= 1

    report = evaluate_policies(
        city,
        demand_gen,
        cfg,
        test_seeds=[2000, 2001, 2002],
        scenario="normal",
        fleet_size=10,
        model_a_path=models_dir / "ppo_version_A_best.zip",
        model_b_path=models_dir / "ppo_version_B_best.zip",
        out_dir=eval_dir,
        tag="smoke",
        make_plots=True,
    )

    assert set(report["summary"].keys()) == {
        "nearest_free",
        "ppo_A",
        "ppo_B",
    }
    assert "critical_mean_response_min" in report["summary"]["nearest_free"]
    assert "critical_share_within_target" in report["summary"]["nearest_free"]
    assert "expected_survival_score" in report["summary"]["nearest_free"]
    assert "nearest_free" in report["paired_vs_reference"]

    csv_path = Path(report["outputs"]["csv"])
    json_path = Path(report["outputs"]["json"])
    bars_path = Path(report["outputs"]["fig_bars"])
    dist_path = Path(report["outputs"]["fig_dist"])

    for p in (csv_path, json_path, bars_path, dist_path):
        assert p.exists() and p.stat().st_size > 0

    df = pd.read_csv(csv_path)
    assert len(df) == 3 * 3
    assert "critical_mean_response_min" in df.columns
    assert "critical_share_within_target" in df.columns
    assert "expected_survival_score" in df.columns
    with json_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["num_seeds"] == 3


def test_warm_start_bc_smoke(tmp_path: Path) -> None:
    cfg = load_config("config/default.yaml")
    city = build_synthetic_city(num_zones=9, seed=42)
    meta = train_agent(
        cfg,
        city,
        version="B",
        total_timesteps=64,
        fleet_size=10,
        val_seeds=2,
        eval_freq=64,
        n_steps=64,
        batch_size=32,
        warm_start=True,
        bc_episodes=2,
        bc_epochs=2,
        seed=42,
        out_dir=tmp_path / "models_bc",
        tb_log_dir=None,
        verbose=0,
    )
    assert meta["warm_start"] is True
    assert meta["bc_stats"] is not None
    assert meta["bc_stats"]["bc_samples"] > 0
    assert Path(meta["best_model_path"]).exists()
