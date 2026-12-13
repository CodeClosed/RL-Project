# RL Ambulance Dispatch and Repositioning (Delhi NCR)

An event-driven ambulance dispatch and repositioning simulator on the Delhi NCR road network (`10,304` OpenStreetMap nodes, `19,352` edges, `40` zones, `536` hospitals), paired with a **3-Decision Physics-Informed Residual Deep Score `MaskablePPO`** agent (`ppo_B`), a dispatch-only ablation (`ppo_A`), a Nearest-First baseline (`nearest_free`), and a dual-map MapLibre GL JS live & replay visualization.

## Headline Results (30 Paired Test Seeds: `2000–2029`)

| Slice | `nearest_free` Mean RT | `ppo_A` Mean RT | `ppo_B` Mean RT | `ppo_B` Gain & Win Rate vs NF |
| --- | ---: | ---: | ---: | --- |
| **Normal (`fleet = 20`)** | 28.91 min | 28.10 min | **24.67 min** | **−4.24 min** (`29/30` seeds, `p = 9.06e-07`) |
| **Low Fleet (`fleet = 6`)** | 229.56 min | 228.94 min | **164.57 min** | **−64.98 min** (`30/30` seeds, `p = 3.33e-20`) |
| **Rush Hour (`fleet = 20`)** | 94.38 min | 94.80 min | **62.53 min** | **−31.85 min** (`30/30` seeds, `p = 2.62e-17`) |
| **Local Surge (`fleet = 20`)** | 30.15 min | 29.45 min | **26.56 min** | **−3.60 min** (`27/30` seeds, `p = 2.79e-07`) |
| **Shifted Hotspots (`fleet = 20`)** | 28.62 min | 28.51 min | **25.57 min** | **−3.04 min** (`25/30` seeds, `p = 1.03e-04`) |

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the full technical report, literature review, and 7-slice ablation tables, and [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for a 2-minute live demo walkthrough.

## Repository Layout

```text
RL_Project/
  config/            # City, zones, demand, and RL reward/shaping weights (default.yaml)
  data/city/         # Cached Delhi NCR graph, zone table, travel-time matrix, polylines
  src/
    city.py          # Road graph, zone clustering, travel-time matrix, hospitals & stations
    demand.py        # Non-homogeneous Poisson call generator and scenarios
    sim.py           # Event-driven simulator (dispatch, reposition, Critical-first queue_dispatch)
    env.py           # Gymnasium wrapper with smooth survival potential and action masking
    policy.py        # Physics-informed Residual DeepScoreMaskablePolicy
    baselines.py     # Nearest-First baseline policy (nearest_free)
    train.py         # MaskablePPO training, optional BC warm-start, validation checkpointing
    evaluate.py      # Paired multi-seed evaluation, 95% CIs, p-values, and PNG plots
    export_replay.py # Replay JSON exporter for the dual-map dashboard
    server.py        # FastAPI and WebSocket backend for live mode
  tests/             # 29 pytest unit and integration tests
  web/               # MapLibre GL JS dual-map live and replay dashboard
  results/           # Trained checkpoints (results/models/), CSV/JSON evals, and PNG plots
  PROJECT_REPORT.md  # Full technical report and literature review
  DEMO_SCRIPT.md     # 2-minute live presentation script
```

## Quick Start

Use the project virtual environment `.venv`:

```powershell
# 1. Run the full test suite (29 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Launch the live dual-map dashboard at http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000
```

## City Model, Training & Evaluation

```powershell
# Rebuild synthetic grid city or Delhi NCR road-network cache
.\.venv\Scripts\python.exe -m src.city --synthetic --config config/default.yaml
.\.venv\Scripts\python.exe -m src.city --config config/default.yaml

# Train Version A (dispatch-only) and Version B (3-decision: dispatch + reposition + queue_dispatch)
.\.venv\Scripts\python.exe -m src.train --version A --policy-type deep_score --domain-randomize --timesteps 20000 --eval-freq 5000 --n-steps 512 --batch-size 64 --lr 1e-4 --ent-coef 0.002 --val-seeds 10
.\.venv\Scripts\python.exe -m src.train --version B --policy-type deep_score --domain-randomize --timesteps 25000 --eval-freq 5000 --n-steps 512 --batch-size 64 --lr 1e-4 --ent-coef 0.002 --val-seeds 10

# Run 30-seed paired evaluation with bar and CDF plots
.\.venv\Scripts\python.exe -m src.evaluate --seeds 30 --seed-start 2000 --scenario normal --fleet-size 20 --model-a results/models/ppo_version_A_best.zip --model-b results/models/ppo_version_B_best.zip --tag suite_normal_fleet20

# Export a 3-policy replay JSON for the web dashboard
.\.venv\Scripts\python.exe -c "from src.city import CityModel, load_config; from src.demand import DemandGenerator; from src.export_replay import export_replay_json; cfg = load_config('config/default.yaml'); city = CityModel.load(cfg['city']['cache_dir']); export_replay_json(city, DemandGenerator(cfg), cfg, seed=2000, scenario='normal', policies=['nearest_free', 'ppo_A', 'ppo_B'], out_path='web/replays/delhi_ncr_seed2000.json')"
```
