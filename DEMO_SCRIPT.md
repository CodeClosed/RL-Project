# 2-Minute Live Demo Script: Delhi NCR RL Ambulance Dispatcher

**Setup before starting:**
- Ensure the server is running: `.\.venv\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000`
- Open `http://127.0.0.1:8000` in **Split** view with **Sync Maps** checked.
- Map A: **Nearest First** | Map B: **RL Deep Score (Version B)** | Mode: **Saved Replay** (`Delhi NCR · Seed 2000`).

---

### 0:00 – 0:25 | The Problem & Why Nearest-First Fails
> "Emergency services usually dispatch the **nearest free ambulance** and leave it wherever it finishes hospital drop-off. On a 40-zone road network across Delhi NCR—where cross-zone trips average over 30 minutes and rush-hour traffic hits 1.6×—that greedy rule strands ambulances in quiet outer zones and causes long response times or queue pile-ups on later calls."

- Point briefly to the map showing Delhi NCR zones and hospitals (`40` zones, `536` hospitals).

---

### 0:25 – 0:55 | Side-by-Side Saved Replay (`Seed 2000`, 20 Ambulances)
- Click **Play** (set speed to `30x` or `60x`) and open the **Metrics** tab in the sidebar.
> "Both maps see the **exact same sequence of emergency calls**. On the left is **Nearest First**; on the right is our **3-Decision Residual Deep Score PPO agent** (`ppo_B`). Watch the blue markers on Map B: when an ambulance finishes a hospital drop-off, instead of sitting idle in a low-demand zone, it proactively repositions toward high-demand, uncovered corridors using a smooth exponential survival potential."

- Point to the live **Performance Comparison** deltas (`Map B − Map A`) as they update: lower **Average Response Time**, lower **P90**, and higher **On-Time SLA %**.

---

### 0:55 – 1:30 | Congestion / Low-Fleet Stress Test (`Live Run`)
- Switch **Simulation Source** to **Live Run**.
- Set **Fleet Size** slider to **`6`** (or Scenario to **`Heavy Load & Congestion`** at `20` units), keep **Seed `2000`**, and click **Run Live Simulation**.
> "What happens when ambulances are scarce or during evening rush hour? Previously, a queue meant blind FIFO dispatch—sending a newly freed ambulance in Noida 45 minutes across the NCR to Gurgaon. Our agent adds **strict Critical-first `queue_dispatch`**: it always prioritizes life-threatening Critical calls first, and matches each freed unit to the closest urgent waiting call. Over 30 test seeds at 6 ambulances, that cuts average response time from **229.6 min down to 164.6 min**—winning **30 out of 30 seeds**."

---

### 1:30 – 2:00 | 30-Seed Paired Results & Ablation Takeaway
- Briefly mention (or show `results/fig_suite_normal_fleet20_bars.png`):
> "Across 30 unseen test seeds on Delhi NCR (`20` ambulances, normal ops), **dispatch-only RL (`ppo_A`)** edges out Nearest First by `0.81 min`, while our **full 3-decision agent (`ppo_B`)** cuts mean response by **4.24 min** (`28.91 → 24.67 min`, `p < 1e-6`, `29/30` seeds won), cuts P90 by **7.46 min**, and beats Nearest First **30/30 seeds** during evening rush hour (**94.4 → 62.5 min**) as well as on unseen shifted hotspots (**28.6 → 25.6 min**)."
