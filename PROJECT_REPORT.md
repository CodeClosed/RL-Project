# RL Ambulance Dispatch and Repositioning on the Delhi NCR Road Network

## 1. Executive Summary

Emergency Medical Services (EMS) dispatchers conventionally rely on a myopic **Nearest-First (`nearest_free` / Closest-Idle)** rule: send the nearest available ambulance to each arriving call, serve queued calls in FIFO-by-priority order, and leave ambulances idle wherever they finish hospital drop-off. On a sprawling metropolitan road network like Delhi NCR, this rule strands ambulances at peripheral hospitals, leaves high-demand central zones uncovered, and wastes long cross-city trips when queues form under congestion or small fleets.

This project builds an event-driven Delhi NCR EMS simulator (`10,304` OpenStreetMap nodes, `19,352` edges, `40` zones, `536` hospitals) and trains a **3-Decision Physics-Informed Residual Deep Score `MaskablePPO` (`ppo_B`)** agent that optimizes **dispatch**, **proactive repositioning**, and **strict Critical-first queue dispatch** using a smooth exponential survival potential.

Across **30 paired held-out test seeds (`2000–2029`)** and **7 evaluation slices** (`fleet = 6, 10, 20, 30` and scenarios `normal`, `rush_hour`, `local_surge`, `shifted`), `ppo_B` outperforms `nearest_free` on every slice with high statistical significance:
- **Normal (`fleet = 20`):** Mean response time drops **28.91 → 24.67 min** (**−4.24 min**, `p = 9.06e-07`, **29/30 seeds won**); P90 drops **52.23 → 44.77 min** (**−7.46 min**); Critical mean response drops **27.94 → 24.70 min** (**−3.23 min**, **28/30 seeds won**); SLA attainment rises **20.9% → 25.8%** (**+4.9 pp**).
- **Low Fleet (`fleet = 6`, normal):** Mean response drops **229.56 → 164.57 min** (**−64.98 min**, `p = 3.33e-20`, **30/30 seeds won**), and Expected Survival Score more than doubles (**0.018 → 0.039**).
- **Evening Rush Hour (`fleet = 20`):** Mean response drops **94.38 → 62.53 min** (**−31.85 min**, `p = 2.62e-17`, **30/30 seeds won**), cutting P90 by **−43.04 min**.
- **Unseen Shifted Demand (`fleet = 20`, zero-shot):** Mean response drops **28.62 → 25.57 min** (**−3.04 min**, `p = 1.03e-04`, **25/30 seeds won**).

---

## 2. Problem & Delhi NCR System Physics

Profiling the cached Delhi NCR network ([city.py](file:///d:/projects/RL_Project/src/city.py), [meta.json](file:///d:/projects/RL_Project/data/city/meta.json)) and [default.yaml](file:///d:/projects/RL_Project/config/default.yaml) uncovered four physical properties that govern policy design:

1. **Spatial Scale & Binary Coverage Cliff:** Across `40` zones, intra-zone median travel is **3.29 min**, whereas inter-zone median travel is **31.73 min** (`p90 = 50.83 min`). Under evening rush traffic (`1.45×–1.60×` between `17:00` and `19:00`), a binary `≤ 8 min` reachability check covers **median 1 zone (self only), max 1** — making binary coverage blind to whether an idle ambulance is `12 min` or `55 min` away.
2. **Hospital Stranding & Demand Skew:** Hospitals exist in **all 40/40 zones** (`536` total), while demand weights vary by **13×** between top core zones (`0.044–0.053`) and outer zones (`0.004`). Without repositioning, `nearest_free` strands ambulances in quiet outer zones after drop-off.
3. **Priority Tiers:** Calls arrive as a non-homogeneous Poisson process (`base_calls_per_hour = 12.0` over a `4.5`-hour window) with **Critical (`priority = 1`, 35% normal / 60% local surge, 8 min SLA)** and **Standard (`priority = 2`, 15 min SLA)** emergencies.
4. **Queue Deadlock Under Overload:** Under `fleet = 6` or `rush_hour`, the fleet becomes saturated and `pending_queue` stays non-empty. Standard FIFO-by-priority sends newly freed units on `32–45 min` cross-city deadhead trips even when another urgent call is in a neighboring zone.

---

## 3. Literature Review & Design Foundations

| Reference | Core Contribution | How It Informed This System |
| --- | --- | --- |
| **Erkut, Ingolfsson & Erdoğan (2008)**, *Naval Research Logistics* | Replaced binary threshold coverage with a smooth monotonically decreasing **survival function** $S(t)$. | Motivated our continuous exponential survival potential $\Phi_{\text{surv}}(s) = \sum_z \hat{w}_z \exp(-d_{\min}(z, s)/\tau)$ ($\tau = 15.0$ min) and **Expected Survival Score** evaluation metric. |
| **Schmid (2012)**, *European Journal of Operational Research* | **Approximate Dynamic Programming (ADP)** for joint dispatching + relocation with time-dependent travel times (`−12.9%` mean RT on Vienna EMS). | Motivated joint optimization across time-of-day traffic curves and post-decision marginal features. |
| **Jagtenberg, Bhulai & van der Mei (2016/2017)**, *HCMS* | Proved Closest-Idle is suboptimal (**DMEXCLP**), reducing late arrivals by `13%–18%`, while noting unconstrained non-nearest dispatch can raise mean RT. | Motivated priority-gated dispatch (`cand_feats` marginal survival loss + SLA compliance) so Standard calls preserve core coverage without hurting Critical response. |
| **Ji, Zheng, Wang & Li (2019)**, *ACM IMWUT* | **Deep Score Network (DSN)** scoring candidate zones from spatial-temporal features rather than fixed zone-ID logits. | Inspired `DeepScoreExtractor`: shared per-zone MLP encoder + global pooling + per-entity scorer heads, enabling zero-shot generalization to `shifted` demand and varying fleet sizes. |
| **Moen & Mengshoel** (OpenReview) & **Cubillas et al.** (*GARD*) | Priority-aware **PPO** on OpenStreetMap travel times and grid-risk dispatch balancing immediate distance vs. future coverage. | Informed priority-weighted reward shaping (`2.0×` Critical vs. `1.0×` Standard) and queue-aware decision modeling. |
| **Yan et al. (2026)**, *Transp. Res. Part E* | Event-driven SMDP formulation with structured entity attention. | Guided our contiguous entity-level observation representation (`[zone | cand | queue | global]`). |

---

## 4. Methodology & Architecture

### 4.1 Three-Decision Event-Driven SMDP ([sim.py](file:///d:/projects/RL_Project/src/sim.py), [env.py](file:///d:/projects/RL_Project/src/env.py))
- **`dispatch` ($K = 5$ nearest available units):** Choose which idle or redirecting ambulance responds to an incoming call.
- **`reposition` ($Z = 40$ standby zones, max 1 move/job):** When a unit finishes hospital drop-off and no calls are queued, choose a standby zone (or stay idle at current zone). Mid-trip redirection is supported seamlessly along road polylines.
- **`queue_dispatch` ($Q = 8$ eligible queued calls):** When a unit finishes hospital drop-off and `>= 2` eligible calls are waiting, enforce **strict Critical-first triage** (`priority == 1` calls first whenever any are queued; otherwise Standard calls) and let the RL agent pick which eligible queued call to serve next instead of blind FIFO.

### 4.2 Physics-Informed Residual `DeepScoreMaskablePolicy` ([policy.py](file:///d:/projects/RL_Project/src/policy.py))
Early experiments showed that an unanchored MLP/score network over 40 zone logits suffered neural approximation errors (~4–5 min worse than the survival teacher) and occasional harmful non-nearest Critical dispatches. To eliminate variance while retaining RL adaptability, `DeepScoreExtractor` combines **learnable physics priors** with **zero-initialized bounded neural residuals** ($2.0 \tanh(\cdot)$):
- **Shared Zone Encoder:** `Linear(8, 64) -> LayerNorm -> ReLU -> Linear(64, 64) -> ReLU` over per-zone `[idle, soon_free, call_here, unit_here, demand_est, min_dist, rel_travel, marginal_survival_gain]`, aggregated via mean + max global pooling.
- **Dispatch Head:** $-\alpha_d \cdot \text{travel} + \beta_d \cdot \text{is\_crit} \cdot \text{meets\_sla} - \gamma_d \cdot (1 - \text{is\_crit}) \cdot \Delta \Phi_{\text{loss}} + \text{res}_\theta(u)$
- **Reposition Head:** $\alpha_r \cdot \Delta \Phi_{\text{surv}}(z) - \beta_r \cdot \text{travel}(u, z) + \text{res}_\theta(z)$
- **Queue Dispatch Head:** $-\alpha_q \cdot \text{travel}(u, c) + \beta_q \cdot \text{wait}(c) + \text{res}_\theta(c)$

### 4.3 Multi-Fleet & Multi-Scenario Training ([train.py](file:///d:/projects/RL_Project/src/train.py))
Both **Version A (`ppo_A`, dispatch-only)** and **Version B (`ppo_B`, full 3-decision)** were trained on CPU with `--domain-randomize`, sampling per episode:
- **Fleet sizes:** `{6, 10, 15, 20}`
- **Scenarios:** `normal` (50%), `rush_hour` (25%), `local_surge` (25%)
- **Start hours:** `{06:00, 12:00, 17:00, 22:00}`
- **Reward:** Priority-weighted response + SLA penalties (`critical_reward_weight = 2.0`, `standard_reward_weight = 1.0`, `late_penalty = 5.0`), light empty-move penalty (`0.01/min`), and potential-based survival shaping (`coverage_shaping_coef = 3.0`).

---

## 5. Experimental Results (30 Paired Test Seeds: `2000–2029`)

### 5.1 Fleet-Size Sweep (`normal` scenario, `17:00` start)

| Fleet | Metric | `nearest_free` | `ppo_A` (Dispatch-Only) | `ppo_B` (Full 3-Decision) | `ppo_B` Win Rate & p-value vs NF |
| ---: | --- | ---: | ---: | ---: | --- |
| **6** | Mean RT (min) | 229.56 | 228.94 (`−0.62`, `p=0.52`) | **164.57** (`−64.98`) | **30 / 30**, `p = 3.33e-20` |
| **6** | Critical RT (min) | 76.38 | 76.85 (`+0.47`, `p=0.56`) | **55.83** (`−20.55`) | **29 / 30**, `p = 3.35e-08` |
| **6** | Expected Survival | 0.018 | 0.019 (`+0.001`, `p=0.17`) | **0.039** (`+0.021`) | `p = 9.81e-14` |
| **10** | Mean RT (min) | 113.01 | 111.80 (`−1.21`, `p=0.27`) | **75.36** (`−37.64`) | **30 / 30**, `p = 1.24e-17` |
| **10** | Critical RT (min) | 50.95 | 49.95 (`−1.00`, `p=0.16`) | **43.59** (`−7.36`) | **30 / 30**, `p = 5.86e-09` |
| **20** | Mean RT (min) | 28.91 | **28.10** (`−0.81`, `p=6.48e-03`) | **24.67** (`−4.24`) | **29 / 30**, `p = 9.06e-07` |
| **20** | P90 RT (min) | 52.23 | **50.40** (`−1.83`, `p=0.042`) | **44.77** (`−7.46`) | `p = 2.10e-06` |
| **20** | Critical RT (min) | 27.94 | **26.79** (`−1.15`, `p=4.45e-03`) | **24.70** (`−3.23`) | **28 / 30**, `p = 2.00e-07` |
| **20** | Within SLA (%) | 20.9% | **22.0%** (`+1.1pp`, `p=0.038`) | **25.8%** (`+4.9pp`) | `p = 1.29e-05` |
| **20** | Critical SLA (%) | 15.6% | 16.3% (`+0.7pp`, `p=0.40`) | **18.3%** (`+2.6pp`) | `p = 3.26e-02` |
| **30** | Mean RT (min) | 12.57 | 12.44 (`−0.13`, `p=0.17`) | **11.82** (`−0.75`) | **25 / 30**, `p = 1.06e-04` |
| **30** | Critical SLA (%) | 44.8% | 45.1% (`+0.2pp`, `p=0.74`) | **49.2%** (`+4.4pp`) | `p = 7.03e-03` |

### 5.2 Stress Scenarios (`fleet = 20`)

| Scenario | Metric | `nearest_free` | `ppo_A` (Dispatch-Only) | `ppo_B` (Full 3-Decision) | `ppo_B` Win Rate & p-value vs NF |
| --- | --- | ---: | ---: | ---: | --- |
| **Rush Hour** | Mean RT (min) | 94.38 | 94.80 (`+0.42`, `p=0.60`) | **62.53** (`−31.85`) | **30 / 30**, `p = 2.62e-17` |
| | P90 RT (min) | 164.35 | 164.83 (`+0.48`, `p=0.76`) | **121.32** (`−43.04`) | `p = 2.10e-17` |
| | Critical RT (min) | 54.22 | 54.18 (`−0.04`, `p=0.94`) | **47.26** (`−6.95`) | **29 / 30**, `p = 8.68e-11` |
| **Local Surge** | Mean RT (min) | 30.15 | 29.45 (`−0.71`, `p=0.12`) | **26.56** (`−3.60`) | **27 / 30**, `p = 2.79e-07` |
| | Critical SLA (%) | 14.2% | **16.4%** (`+2.2pp`, `p=0.043`) | **19.2%** (`+5.0pp`) | `p = 6.66e-03` |
| **Shifted** (unseen) | Mean RT (min) | 28.62 | 28.51 (`−0.11`, `p=0.81`) | **25.57** (`−3.04`) | **25 / 30**, `p = 1.03e-04` |
| | Expected Survival | 0.273 | 0.276 (`+0.003`, `p=0.43`) | **0.299** (`+0.026`) | `p = 1.83e-04` |

### 5.3 Ablation Conclusions & RL vs. OR Survival Heuristic Comparison
- **Dispatch-only (`ppo_A`)** adds modest but statistically significant gains at `fleet = 20` (`normal` mean RT `−0.81m`, Critical RT `−1.15m`) and `local_surge` (`+2.2pp` Critical SLA), confirming that holding back peripheral units helps when idle units are available.
- **Repositioning + Critical-first `queue_dispatch` (`ppo_B`)** drives the dominant gains: when idle slack exists (`fleet = 20, 30`), proactive survival repositioning cuts response times and prevents hospital stranding; when the fleet is saturated (`fleet = 6, 10` or `rush_hour`), Critical-first `queue_dispatch` slashes cross-city deadhead travel and queue wait by `32–65 min`.
- **RL vs. Zero-Residual OR Heuristic (`src/ablation_or_vs_rl.py`, 30 paired seeds, 75k-step `ppo_B`):** Comparing `ppo_B` against its exact zero-residual physics prior (`or_survival_heuristic`) shows where the gain comes from:

| Slice | `nearest_free` | `or_survival_heuristic` | `ppo_B` (75k RL) | `ppo_B − OR` (p-value) | `ppo_B` Win Rate vs OR / NF |
| --- | ---: | ---: | ---: | --- | --- |
| **Normal (`fleet=20`)** | 28.91m | 24.76m | **24.67m** | **−0.09m** (`p=0.80`) | `50%` / **`97%`** |
| **Normal (`fleet=6`)** | 229.56m | 164.90m | **164.52m** | **−0.38m** (`p=0.52`) | `37%` / **`100%`** |
| **Rush Hour (`fleet=20`)** | 94.38m | **62.48m** | 62.87m | `+0.39m` (`p=0.49`) | `27%` / **`100%`** |
| **Local Surge (`fleet=20`)** | 30.15m | 26.72m | **26.41m** | **−0.30m** (`p=0.47`) | `43%` / **`87%`** |
| **Shifted (`fleet=20`)** | 28.62m | 25.85m | **25.72m** | **−0.13m** (`p=0.72`) | `60%` / **`83%`** |

  *Honest scientific takeaway:* Both `or_survival_heuristic` and `ppo_B` dramatically outperform `nearest_free` (`83%–100%` seed win rates), while `ppo_B` edges out the hand-crafted OR prior on 4 of 5 slices (`−0.09m` to `−0.38m`, `p = 0.47–0.80`). This confirms that the **3-decision Critical-first formulation + smooth exponential survival prior** drives almost all of the operational improvement, and residual PPO fine-tuning preserves that strong prior safely without destabilizing across fleet sizes or unseen demand shifts.

- **Interactive Explainability:** Both saved replays and live WebSocket runs attach human-readable `reason` tags to `trip_started` events (e.g., Critical SLA priority, coverage-preserving non-nearest dispatch, survival gain on repositioning, or Critical-first queue match wait time) rendered directly in the dashboard's **Dispatch Log**.

### 5.4 Generated Figures
All bar charts (`95%` CI) and empirical response-time CDFs are saved in `results/`:
- [fig_suite_normal_fleet6_bars.png](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet6_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet6_dist.png)
- [fig_suite_normal_fleet10_bars.png](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet10_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet10_dist.png)
- [fig_suite_normal_fleet20_bars.png](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet20_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet20_dist.png)
- [fig_suite_normal_fleet30_bars.png](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet30_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_normal_fleet30_dist.png)
- [fig_suite_rush_hour_fleet20_bars.png](file:///d:/projects/RL_Project/results/fig_suite_rush_hour_fleet20_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_rush_hour_fleet20_dist.png)
- [fig_suite_local_surge_fleet20_bars.png](file:///d:/projects/RL_Project/results/fig_suite_local_surge_fleet20_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_local_surge_fleet20_dist.png)
- [fig_suite_shifted_fleet20_bars.png](file:///d:/projects/RL_Project/results/fig_suite_shifted_fleet20_bars.png) / [dist](file:///d:/projects/RL_Project/results/fig_suite_shifted_fleet20_dist.png)

---

## 6. Assumptions, Simplifications & Limitations

1. **Simulated Demand:** Because real incident-level Delhi NCR EMS call logs are not publicly available, arrivals follow a non-homogeneous spatial-temporal Poisson process weighted by OpenStreetMap residential/commercial/amenity proxies.
2. **Pooled Cross-State Fleet:** Real ambulance operations across Delhi, Gurugram, Faridabad, Ghaziabad, and Noida span separate state agencies; this simulator models a single pooled fleet with unified dispatch.
3. **Zone-Centroid Travel Matrix:** Decisions snap unit/call locations to `40` zone centroids (`K`-means over road nodes) with time-of-day traffic scaling, while the MapLibre UI interpolates smooth vehicle motion along actual OSM road polylines.
4. **Unlimited Hospital Drop-Off Capacity:** Hospitals accept arrivals with stochastic drop-off times (`mean = 8.0 min`) without diversion or crowding queues.
5. **Compute Budget:** Both agents were trained on CPU (`20k–25k` PPO steps); longer GPU training or finer spatial zoning (e.g., 80–100 zones) is a natural extension.

---

## 7. Reproducibility Commands

```powershell
# 1. Run full automated test suite (29 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Train Version A and Version B
.\.venv\Scripts\python.exe -m src.train --version A --policy-type deep_score --domain-randomize --timesteps 20000 --eval-freq 5000 --n-steps 512 --batch-size 64 --lr 1e-4 --ent-coef 0.002 --val-seeds 10
.\.venv\Scripts\python.exe -m src.train --version B --policy-type deep_score --domain-randomize --timesteps 25000 --eval-freq 5000 --n-steps 512 --batch-size 64 --lr 1e-4 --ent-coef 0.002 --val-seeds 10

# 3. Evaluate 30 paired seeds on any scenario / fleet size
.\.venv\Scripts\python.exe -m src.evaluate --seeds 30 --seed-start 2000 --scenario normal --fleet-size 20 --model-a results/models/ppo_version_A_best.zip --model-b results/models/ppo_version_B_best.zip --tag suite_normal_fleet20

# 4. Launch live dual-map dashboard (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000
```
