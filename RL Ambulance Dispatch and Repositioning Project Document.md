# RL Ambulance Dispatch and Repositioning: Project Document

Prepared Dec 9, 2026 · @vihaan

## Overview

This project trains a reinforcement learning agent to dispatch ambulances and reposition idle ones across the Delhi NCR road network, and shows that it reaches emergencies faster than the standard "send the nearest free ambulance" rule.

**Problem.** When an emergency call arrives, a dispatcher must choose which ambulance to send. The common rule sends the closest free unit and leaves it wherever it finishes. That rule ignores the future: once a unit leaves a busy district, the next call there may face a long wait.

**Idea.** Dispatch is a sequential decision problem. Each choice changes where the ambulances are, which changes what is possible for later calls. A reinforcement learning agent can learn to look ahead, for example by moving an idle ambulance into an uncovered high-demand zone, or by sending the second-nearest unit when the nearest one is the only cover for a busy area.

**What gets built.**

- A simulator of the Delhi National Capital Region: an OpenStreetMap road graph, hospitals, ambulance stations, and simulated emergency calls
- An RL agent (PPO) that decides dispatch, and later also repositioning
- Three baseline policies evaluated on identical call sequences
- A live map where ambulances move smoothly along real roads through a 4 to 5 hour window of random emergencies, plus a side-by-side replay of the baseline and the agent on the same calls

**Design requirements.** The map must show continuous, smooth movement and never a map that refreshes on a timer. The interface does not use Streamlit. A run covers a 4 to 5 hour window in which emergencies appear at random while the viewer watches the ambulances adjust in real time.

**Headline result to test.** Lower mean and 90th-percentile response time, and a higher share of calls reached within a target time, than the baselines, across several ambulance counts and demand patterns. This is a hypothesis to test, not an assumed outcome.

## Objectives and expected outcomes

The project succeeds if the trained agent measurably beats all three baselines on unseen demand, and if that result can be shown to a non-technical viewer in under two minutes.

**Objectives**

1. Build a reproducible ambulance dispatch simulator on the Delhi NCR road graph
2. Train an RL agent for dispatch (Version A), then for dispatch plus repositioning (Version B)
3. Compare both against three baselines on the same call sequences, across multiple seeds
4. Test robustness to different ambulance counts and demand patterns, including patterns not seen in training
5. Deliver a smooth live map with a replay view and a written report that states every assumption

**Outcome metrics**

| Metric | Meaning | Direction |
| --- | --- | --- |
| Mean response time (min) | Call arrival to ambulance arrival | Lower is better |
| 90th percentile response time (min) | The slow tail, where harm concentrates | Lower is better |
| Share reached within target | Calls answered within the target time, e.g. 8 min | Higher is better |
| Queue wait (min) | Time calls wait when all units are busy | Lower is better |

**Deliverables**

- Source code with a README and a requirements file
- Trained agent files and evaluation results
- Replay dashboard (static web page)
- Project report and a short demo script

## Background and novelty

Ambulance dispatch and redeployment is an established research area, so the contribution here is a careful, honest evaluation in a specific setting, not a brand-new problem.

**How it is handled today.** Dispatch usually follows closest-available-unit rules. Station placement and redeployment are often handled with coverage models and heuristics from operations research.

**Where RL fits.** The reward (fast responses across a whole day) depends on a chain of decisions, and the demand pattern changes by hour and place. These are the conditions RL is built for: delayed outcomes and decisions that shape later states.

**What this project adds.**

- The Delhi NCR road network, with travel times from actual roads
- Three baselines of increasing strength, so the result cannot rest on beating a weak rule
- Evaluation on unseen demand patterns and varying fleet sizes, not one favourable setup
- An ablation separating the gain from dispatch alone (Version A) from the gain from repositioning (Version B)
- A smooth live map that makes the difference visible to a viewer

**Literature check still to do.** This document was written without a literature search. Before the report is finalised, search for "ambulance redeployment", "dynamic ambulance management", "maximal coverage location problem" and "reinforcement learning ambulance dispatch", and cite what you find. Claims of novelty should be limited to what that search supports.

## System architecture

```mermaid
flowchart LR
    City["City model"] --> Sim["Simulator"]
    Demand["Demand model"] --> Sim
    Sim <--> RL["RL agent (PPO)"]
    Sim <--> Base["Baselines"]
    RL --> Eval["Evaluation harness"]
    Base --> Eval
    Eval --> Results["Saved results and replay logs"]
    Results --> UI["Live map and replay UI"]
    Sim <--> Server["FastAPI WebSocket backend"]
    Server --> UI
```

The city and demand models feed one simulator; the RL agent and the baselines both act inside it, and a single evaluation harness compares them before results are saved and the live map is fed with events. Each box is its own module, so it can be built and tested separately.

## City model

The Delhi National Capital Region is reduced to a few dozen zones with a precomputed travel-time matrix, plus stored road geometry so that ambulances can be drawn moving along real roads.

**Steps**

1. Define the study area as one boundary polygon covering Delhi (including New Delhi), Gurugram, Faridabad, Ghaziabad and Noida
2. Download the drivable road network in pieces, for example one city at a time, and merge them, because a single request for the whole region is very large; keep the major road classes plus local roads near hospitals so the graph stays manageable
3. Keep the largest connected component, then give each road segment a travel time from its length and speed limit, using default speeds by road type where the tag is missing
4. Divide the region into about 30 to 50 zones (clusters of road nodes, or an H3 hexagonal grid with empty zones dropped) and pick one centre node per zone
5. Compute shortest travel times between all zone centres once, save them as a matrix, and save the road polyline of each route for drawing
6. Place hospitals and ambulance stations on the nearest road nodes, using OpenStreetMap amenity tags, and check the list by hand

**Outputs of this module**

- Zone table: id, centre node, latitude and longitude, polygon
- Travel-time matrix, zones by zones, in minutes
- Route geometry: a road polyline for every zone pair, used by the live map
- Hospital and station lists with their zones

**Why zones.** A zone-level state keeps the RL problem small enough to train on a laptop, which matters more for a region this large, and the matrix makes each simulation step fast. The cost is spatial precision: for decisions, an ambulance's position is known only to its zone, and travel inside a zone uses an average. Zones will be larger on the outskirts than in central Delhi. Report the zone count and test one finer setting to show the result does not depend on it.

**Study area.** Delhi NCR is the chosen region: Delhi, New Delhi, Gurugram, Faridabad, Ghaziabad, Noida and neighbouring areas. It crosses state boundaries, and real ambulance services are organised by separate state and city systems, so a single pooled fleet with one dispatcher is a simplification. The report must state that assumption. Because full Delhi NCR spans roughly 60–80 km across, splitting it into 30–50 zones makes each zone roughly 7–9 km wide, where an 8-minute target may be physically unreachable for most calls with 10–30 ambulances; once the Milestone 1 travel-time matrix is built, either calibrate the target response time (e.g. 12–15 min) and fleet size to NCR distances, or narrow the study area to NCT of Delhi.

## Demand model

Emergency calls are simulated, because real call-level ambulance data is rarely public; the report must say so plainly.

**Call generation.** Calls arrive as a Poisson process. The rate for a zone at a given hour is the zone's weight multiplied by an hourly curve, so busy places and busy hours produce more calls.

- **Zone weights** come from proxies in OpenStreetMap: residential and commercial building counts, amenities such as markets and schools, and major roads. Normalise them so they sum to one.
- **Hourly curve** has a morning peak, an evening peak and a night trough. Fix the shape in a config file.
- **Call attributes**: zone, time, and optionally priority (critical or non-critical) and on-scene service time drawn from a fixed distribution.

**Run window.** Each simulation covers a window of 4 to 5 hours, for example 17:00 to 22:00 or 06:00 to 11:00, that the viewer picks. Calls appear at random inside it from the same Poisson process, so every run, live or replayed, has a fresh sequence of emergencies unless a seed is fixed.

**Scenarios used in testing**

| Scenario | What changes | Purpose |
| --- | --- | --- |
| Normal day | Baseline weights and hourly curve | Main comparison |
| Rush hour | Higher rates during peaks | Stress under load |
| Local surge | One zone's rate multiplied for a few hours | Test adaptation to an accident or event |
| Shifted demand | Zone weights reshuffled after training | Test generalisation to patterns the agent never saw |

**Assumptions to state in the report**

- Demand is generated, not observed; weights are proxies for population and activity
- Calls are independent of each other apart from the surge scenario
- The rate parameters are chosen so that the fleet is neither idle nor permanently overloaded; document how

If any real call data for the city can be obtained, use it to calibrate the hourly curve and say where it came from.

## Simulator design

The simulator is a hand-written event loop that pauses whenever a decision is needed, which suits RL better than a fixed time step.

**Ambulance states**

| State | Meaning | Next state |
| --- | --- | --- |
| Idle | Waiting at a zone, available | En route to call |
| En route to call | Travelling to the call's zone | On scene |
| On scene | Treating the patient for a service time | To hospital |
| To hospital | Transporting to the nearest hospital | Returning or idle |
| Returning | Heading to a standby zone or station | Idle |

**Event loop.** Keep a priority queue (Python `heapq`) of timed events: call arrival, arrival at scene, scene finished, arrival at hospital, arrival at standby zone. Pop the earliest event, update the state, and stop to ask the policy for a decision when needed.

**Decision points**

- A call arrives and at least one ambulance is free: choose which ambulance to send
- A call is waiting and an ambulance becomes free: assign it
- An ambulance finishes a job (Version B only): choose its standby zone (at most one repositioning move per completed job; the same move budget applies to all baselines)

**Simplifications, to be written into the report**

- Travel times are fixed per zone pair at first; time-of-day speed factors are the recommended first extension, because peak-hour congestion in Delhi NCR changes travel times a lot
- Hospitals have unlimited capacity at first; capacity limits are an optional extension
- Calls that arrive while every unit is busy wait in a first-come queue
- At the end of the 4 to 5 hour window, no new calls arrive and any remaining queued calls are drained to completion (or penalised at termination during training) so the policy cannot game the boundary by ignoring late calls
- Service time and hospital drop-off time come from fixed distributions

**Motion model, for smooth movement**

- Decisions and training use the zone travel-time matrix, which keeps them fast
- For display, every trip is a road polyline: from the ambulance's current position to the call's nearest road node, then to the hospital, then to its standby zone. The ambulance moves along it and arrives exactly when the simulator says it does
- The simulator emits one trip record per movement: ambulance id, start time, end time and the polyline, so a viewer can compute the exact position at any moment by interpolation
- An ambulance that is repositioning can be redirected mid-trip; the new trip starts from its interpolated current position, so nothing jumps. In the simulator, its remaining travel time to the new call is computed by snapping that interpolated road position at time $t$ to the nearest zone centre and looking up the travel-time matrix, keeping simulator physics and map visuals consistent
- An ambulance on an emergency trip is not redirected

**Correctness tests.** Write a few unit tests with pytest: an ambulance is never in two states at once, every call is eventually served, and time never moves backwards. Run the baselines on a tiny hand-checkable map and verify the response times by hand.

## RL formulation

Build Version A (dispatch only) first as a sanity check, then Version B (dispatch plus repositioning), which is where the largest gain is expected.

**State** (fixed-size vector, normalised, invariant to fleet size and ambulance ID order)

- Fleet distribution by zone: idle ambulance counts per zone, plus counts of busy units becoming free soon per zone
- Candidate ambulance features (for each of the $k$ nearest free units, padded/masked if fewer than $k$ are free): travel time to the current call, current zone, and whether it is the sole idle unit covering its zone
- Decision context: a `decision_type` flag (dispatch vs. repositioning), the current call's zone (during dispatch), and the newly free unit's current zone (during Version B repositioning)
- Pending calls: number waiting, plus the zone and waiting time of the oldest
- Demand estimate: recent call counts per zone; note that over a 4–5 hour episode across 30–50 zones these counts are sparse, so zero-shot generalisation to shifted demand requires either supplying an explicit (optionally noisy) expected-demand vector with domain-randomised training weights, or framing the shifted-demand test as a graceful-degradation stress test
- Time of day, encoded as sine and cosine of the hour

**Action**

| Version | Decision | Action space |
| --- | --- | --- |
| A | Which ambulance to send to the call | `Discrete(k)`: one of the $k$ nearest free ambulances (for example $k = 5$), with unavailable slots masked |
| B | A: plus the standby zone for a unit that just became free | Unified `Discrete(k + Z)` space for `MaskablePPO` (where $Z$ is the zone count): mask out `[k..k+Z-1]` during dispatch decisions and `[0..k-1]` during repositioning decisions based on `decision_type` |

**Reward and discounting.** Assign the negative response time in minutes (queue wait plus matrix travel time, which are already known at dispatch) immediately on dispatch for cleaner credit assignment, with an extra penalty if the target response time is missed. Optionally add a small penalty for long repositioning trips so the agent does not move units pointlessly. Tune the penalty weights on training seeds only. Because an event-driven simulator has variable time $\Delta t$ between decision steps (a semi-MDP), standard step-based PPO discounting with a high $\gamma$ (for example `0.99`–`0.995`) over a 4–5 hour episode is used as a practical approximation.

**Algorithm and training**

- PPO from Stable-Baselines3; MaskablePPO from sb3-contrib to block invalid actions
- An episode is one 4 to 5 hour window with a fresh random call sequence from a training seed; sample windows from morning, evening and night so the agent sees different demand levels
- Train on seeds 0 to N; hold out separate seeds for validation and final testing
- Log training curves to TensorBoard; keep the best checkpoint by validation score

**Likely difficulties.** The agent may learn nothing better than nearest-free at first, because that rule is a strong default. Check that the reward is not dominated by noise, try a nearest-free action as a behaviour prior, and increase the demand imbalance if needed to see whether repositioning has anything to gain.

## Baselines

Three baselines of increasing strength run in the same environment on the same call sequences, so beating the weakest one alone proves little.

| Baseline | Dispatch rule | Idle ambulance behaviour | Role |
| --- | --- | --- | --- |
| 1. Nearest free | Closest available unit by travel time | Stays where it finished (which naturally clusters idle units at hospitals after drop-offs) | The standard rule; weakest |
| 2. Nearest free, return to base | Closest available unit | Returns to its home station when free | Common real-world practice |
| 3. Coverage heuristic | Closest available unit | Moves to the zone with the largest uncovered demand | Strongest hand-written rival |

**Coverage heuristic.** For each idle unit, estimate which zones are covered, meaning reachable within the target time by some free unit. When a unit becomes free, move it to the zone with the highest expected demand that is currently uncovered. Keep the rule simple and write it down exactly, so the comparison is reproducible.

**Fairness of comparison**

- Baselines see the same information as the agent: current positions, statuses and demand estimates
- Baselines get the same repositioning move budget as Version B (at most one repositioning move after each completed job)
- Any baseline parameter, such as the demand window, is tuned on the training seeds, never the test seeds

Beating baseline 3 is the strong result. Beating only baseline 1 should be reported as exactly that.

## Evaluation plan

Every policy is run on identical, unseen call sequences, and results are reported as a mean with its spread, never from a single run.

**Protocol**

1. Split seeds into training, validation and test sets; test seeds are touched only for the final numbers
2. For each test seed, generate one call sequence and run every policy on it
3. Repeat over many seeds (at least 30 simulated windows per setting) and report mean, standard deviation and a 95% confidence interval
4. Use a paired comparison, since all policies share each call sequence

**Experiments**

| Experiment | Varies | Question answered |
| --- | --- | --- |
| Main comparison | Nothing; normal day | Does the agent beat the baselines? |
| Fleet size | Ambulances: for example 10, 20, 30 across the region | Where does RL help most, and where does it not? |
| Demand scenarios | Normal, rush hour, surge | Does it hold up under stress? |
| Shifted demand | Zone weights changed after training | Does it generalise or only memorise? |
| Ablation | Version A against Version B | How much comes from repositioning? |
| Zone granularity | Fewer and more zones | Does the result depend on the zone choice? |

**Reported metrics.** Mean and 90th percentile response time, share of calls within the target time, and queue wait, as defined in the objectives.

**Expected pattern, to be checked and not assumed.** Gains should be largest when ambulances are scarce and demand is uneven or changing. With many ambulances or evenly spread demand, nearest-free is already close to optimal, and the agent may add little. Report the settings where RL does not win as clearly as the ones where it does.

**Figures for the report**

- Response-time distributions per policy
- Bar chart of the main metrics across policies, with error bars
- Training curves
- Effect of fleet size on the gap between agent and best baseline

## Visualization and demo

The map is a live, continuously animated view of one run: a 4 to 5 hour window opens, random emergencies appear, and every ambulance glides along real roads while the agent adjusts the fleet. There is no Streamlit and no timed map refresh.

**Why the earlier version felt static.** A page that re-runs its script and redraws the map on a timer shows ambulances jumping from one position to the next. The fix is to draw every frame from a clock, not from data refreshes.

**Four rules for smooth motion**

1. **The browser owns the clock.** A simulation clock advances on every animation frame, about 60 times a second. The viewer can play, pause and change speed, for example from real time to a few hundred times faster, so a 5 hour window can be watched in minutes.
2. **Positions are interpolated, not fetched.** Each ambulance trip arrives once as a record: start time, end time and road polyline. On every frame the page computes where the ambulance is at the current clock time along that polyline.
3. **The map is never redrawn.** Ambulances, calls and routes sit on a GPU or canvas layer whose positions update in place; no marker is created or removed per frame.
4. **Events cross the network, not positions.** The backend sends rare events: call created, ambulance dispatched with its route and arrival time, repositioning started or redirected, call served. Network delay cannot make motion jerky, because the browser animates between events by itself.

**Two modes, one page**

| Mode | How it works | Use |
| --- | --- | --- |
| Live | A FastAPI backend runs the trained agent against random calls and streams events over a WebSocket, a short buffer ahead of the browser clock so every trip record arrives before it is needed | Interactive demo: watch decisions as they happen, change the window, trigger a surge |
| Replay | The same page reads a saved event log for a fixed seed | Side-by-side baseline and agent on identical calls; reproducible and shareable |

**Page layout**

- Full-screen map of Delhi NCR (MapLibre GL JS). Ambulances are icons that turn to face their direction of travel, coloured by state (idle, to call, on scene, to hospital, repositioning), with a short fading trail
- Calls appear as pulsing pins at the moment they are created, with a ring that grows with waiting time and disappears when the call is served
- Planned routes are thin lines that change only when a dispatch or redirect event arrives
- A side panel with the simulation clock, calls so far, mean response time, share reached within target, calls waiting, and a feed of events such as "Call 37: unit 12 dispatched, arrival in 6 min"
- Controls: window start time (4 or 5 hours), play and pause, speed slider, policy selector (agent or any baseline), surge button
- Replay view: two maps side by side, baseline and agent, driven by one shared clock

**Technology.** MapLibre GL JS for the map, with deck.gl layers or a custom canvas layer for the moving ambulances; plain JavaScript or a light framework; Chart.js for the small charts; FastAPI with WebSocket for live mode. Replay mode is a static page and can be hosted free. The map needs a tile source, so check the provider's usage terms before choosing one.

**Smoothness acceptance test.** The page counts as done when the full fleet and a few dozen active calls run at about 60 frames per second on a normal laptop; positions show no jumps at normal speed or at several hundred times speed; pausing and resuming skips nothing; and throttling the network in live mode does not change the motion.

**Demo script (two minutes).** Open the live map at the start of an evening window, set a fast speed, and let emergencies appear. Point out one moment when the agent moves an idle ambulance into a district before a call arrives there, then switch to the split view to show the baseline handling the same calls, and compare the numbers panel at the end.

## Tech stack and repository structure

Everything is Python except the live map, which is JavaScript running in the browser (no Streamlit); a normal laptop with no GPU should be enough, with the one-off Delhi NCR road-graph build as the heaviest step.

| Layer | Tool | Role |
| --- | --- | --- |
| Language | Python 3.10+ | All simulation and RL code |
| Environment API | Gymnasium | Standard interface for RL libraries |
| RL | Stable-Baselines3, sb3-contrib | PPO and MaskablePPO |
| Deep learning | PyTorch | Backend for SB3 |
| Numerics and data | NumPy, pandas | Matrices, logs, result tables |
| Road network | OSMnx, NetworkX | Download the graph, shortest travel times |
| Geometry | GeoPandas, Shapely, optionally H3 | Zones, snapping hospitals to nodes |
| Simulation | Hand-written event loop with `heapq` | Pausable at decision points |
| Statistics and plots | SciPy, Matplotlib | Confidence intervals, report figures |
| Tracking | TensorBoard | Training curves |
| Testing | pytest | Simulator correctness checks |
| Live map and replay | MapLibre GL JS, deck.gl, Chart.js | Smooth animated map, live or from saved logs |
| Version control | Git and GitHub | History; free hosting for the replay page |
| Live backend | FastAPI, WebSocket | Runs the trained agent and streams events to the browser |

**Suggested repository layout**

```text
ambulance-rl/
  config/            # city, zones, demand, reward weights
  src/
    city.py          # road graph, zones, travel-time matrix
    demand.py        # call generator and scenarios
    sim.py           # event-driven simulator
    env.py           # Gymnasium wrapper
    baselines.py     # three baseline policies
    train.py         # PPO training
    evaluate.py      # paired evaluation over seeds
    export_replay.py # JSON logs for the dashboard
    server.py        # FastAPI and WebSocket backend for live mode
  tests/             # pytest checks for the simulator
  web/               # MapLibre live map and replay view
  results/           # tables, figures, trained models
  README.md
  requirements.txt
```

Keep each module testable on its own, and keep Jupyter notebooks for exploration only.

## Implementation timeline

Build the simulator and baselines before any RL, so that an improvement from the agent means something. The durations below are rough planning guesses, and no submission date has been set; adjust them to the real deadline.

1. **City graph and travel-time matrix** (about 1 week, since Delhi NCR is large). Gate: zone map looks right and travel times are plausible against a map service for a few known routes.
2. **Demand generator** (about 2 days). Gate: simulated calls per zone and hour match the intended weights and curve.
3. **Simulator with a hand-written policy** (about 4 to 5 days). Gate: unit tests pass and a hand-checked tiny map gives the expected response times.
4. **Gymnasium wrapper and random-policy test** (about 2 days). Gate: an episode runs end to end without errors.
5. **Baselines and evaluation harness** (about 3 days). Gate: all three baselines produce believable numbers on paired seeds. Get these results before training any agent.
6. **PPO for Version A, then Version B** (about 1 to 2 weeks, including reward tuning). Gate: agent at least matches nearest-free on validation seeds before adding repositioning.
7. **Live map engine, event stream and replay view** (about 1 to 2 weeks). Gate: ambulances glide along real roads at about 60 frames per second with no visible jumps, in live and replay modes.
8. **Robustness experiments, report and demo polish** (about 1 week). Gate: every number in the report traces to a saved results file.

Build a throwaway prototype of the map early, with fake ambulances moving along real roads, to prove the smooth-animation approach before anything depends on it. Total: roughly 7 to 9 weeks of part-time work. If time is short, drop zone-granularity testing and call priorities first, and keep the baselines, the evaluation protocol and the live map.

## Risks, limitations and ethics

The main risk is an unconvincing result: with simulated demand and a strong default rule, the agent may gain little, and the report must say so if that happens.

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Agent does not beat nearest-free | The default rule is strong when units are plentiful | Test scarce fleets and uneven demand; report where RL does and does not help |
| Simulated demand looks unrealistic | An examiner may doubt the result | State assumptions; calibrate with real data if any exists; test shifted demand |
| Reward tuning consumes time | Poor reward gives poor behaviour | Get baselines first; tune on training seeds; keep the reward simple |
| Overfitting to one demand pattern | Looks good in training, fails elsewhere | Hold-out seeds and a shifted-demand test |
| Simulator bugs | Wrong physics invalidates every number | Unit tests; hand-checked tiny map |
| Scope creep | Priorities, hospital capacity and traffic can sprawl | Treat them as extensions after the core works |
| Map animation feels jumpy again | This was the main complaint about the earlier version | Time-based interpolation, events instead of positions over the network, an early prototype and a frame-rate test |
| Delhi NCR road graph is large | Slow downloads and high memory use | Download per city, keep major roads, cache the graph, compute the zone matrix once |
| Pooled fleet across states | Real services are organised separately by state and city | State the assumption and make no claims about real operations |

**Limitations to state**

- Results come from a simulation with generated calls, not from real operations
- Zones approximate positions, and fixed travel times ignore live traffic
- Hospitals are drop-off points without capacity or specialisation

**Ethics and honest framing.** Ambulance response affects lives, so present this as a simulation study that compares policies under stated assumptions. It is not a validated system and should not be described as ready for real dispatch. Do not claim real-world lives saved or minutes gained; claim only the simulated differences you measured.

## Open decisions and next steps

Four of the six initial design choices are settled below; the remaining two (fleet size and target response time) are provisional and should be calibrated once the Milestone 1 travel-time matrix is built.

| Decision | Suggested default | Settled? |
| --- | --- | --- |
| City, and number of zones | Delhi NCR; about 30 to 50 zones | Yes |
| Fleet size and hospitals | 10 to 30 ambulances across the region; hospitals as simple drop-off points (calibrate after Milestone 1) | No |
| Target response time | 8 minutes (or 12–15 min if scaled to full NCR distances; calibrate after Milestone 1) | No |
| Scope of first version | Dispatch only (Version A), then repositioning (Version B) | Yes |
| Call priorities | All calls equal at first | Yes |
| Map interface | MapLibre GL JS with a FastAPI and WebSocket backend; no Streamlit | Yes |

**Next steps**

- [ ] Write the config file for the Delhi NCR study area
- [ ] Download the road graph and build the travel-time matrix
- [ ] Implement the demand generator and check its output
- [ ] Build the simulator and the nearest-free baseline, with unit tests
- [ ] Run a first literature search and note the sources to cite
