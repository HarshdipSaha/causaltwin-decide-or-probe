# CausalTwin: Decide-or-Probe — build spec

SNH'26 AI track, challenge **SNH-AI-01 CausalTwin**. Solo, build 1–6 Dec 2026, laptop only (12 cores, no GPU, Windows, Python 3.12).
Status: spec frozen 1 Dec 2026 after LLM council (verdict: `docs/council-verdict.md`). Nothing built.

## 1. Pitch

> Every other tool gives you one confident answer. Ours tells you when the data can't decide, and which small, safe test settles it.

Logged plant data usually fits several cause-and-effect stories equally well. A tool that bets on one story can recommend a fix that does nothing, or makes things worse. CausalTwin keeps every story the data allows and does one of two things:
- **DECIDE:** recommends the smallest fix that prevents failure in (nearly) every plausible story.
- **PROBE:** if no such fix exists, proposes the smallest safe setpoint test that best separates the stories, then decides.

We prove it on **CausalTwin-Bench**: 200 simulated cooling plants with hidden true causes. On each one we apply every method's fix to the hidden plant and count what actually happened.

## 2. Requirement map (problem statement → component)

| Problem statement asks for | Component |
|---|---|
| Ingest heterogeneous time series + event data | `ingest`: 1-min sensor series + event log (deploy, maintenance, alarm, setpoint change); LLM parses free-text maintenance notes |
| Discover causal relationships | `discover`: PCMCI+ (tigramite) → time-series CPDAG |
| Separate correlation from intervention causality | World set + correlational baseline shown failing on the reverse-causation trap |
| Simulate what-if interventions | `twin`: do(setpoint) Monte Carlo rollouts per world |
| Predict downstream effects | Per-variable trajectories under do(), shown per world |
| Recommend smallest intervention | `decide`: smallest robust fix search + price-of-robustness curve |
| Confidence / explanation layer | World weights, "works in k/N worlds", calibration plot, LLM-narrated verdict card |
| Demo on simulated or real dataset | Simulated plants (scored) + Tennessee Eastman graph-recovery slide (unscored for fixes) |
| Dynamic / continuously updated | Replay in 500-step windows; events and probes reweight worlds; maintenance triggers re-discovery |

## 3. The plant (hidden simulator) — `causaltwin/plant.py`

Data-centre cooling loop. One minute per step. The **plant** is the ground truth and is never shown to the engine. The **twin** is the engine's set of worlds. Probes and fixes are applied to the plant only.

| Variable | Role |
|---|---|
| `wetbulb` | Outdoor wet-bulb. **LATENT** (not logged): the hidden confounder for chiller load and rack temperature |
| `it_load` | IT load (kW); deploy events spike it |
| `chwst_sp` | Chilled-water supply temperature setpoint — **lever** |
| `dp_sp` | Pump differential-pressure setpoint — **lever** |
| `sat_sp` | CRAH supply-air temperature setpoint — **lever** |
| `chwst` | Chilled-water supply temperature (PI-tracks `chwst_sp`, disturbed by `wetbulb`) |
| `pump_speed`, `valve_pos`, `fan_speed` | Actuators (PI outputs) |
| `return_temp` | Return water temperature |
| `rack_inlet` | Rack inlet temperature; **failure = > 32 °C within the next 30 min** |
| `alarm` | Fires when `rack_inlet` > 29 °C (a mediator into the supervisor) |

**Design rules (these are what make the method matter; gate 1 verifies them):**
1. **Fast loops look instantaneous.** PI loops and the supervisor react within seconds, but data is logged per minute, as in real building-management logs. So setpoint↔actuator↔temperature links appear as *same-step* edges. PCMCI+ can't orient same-step edges from timing, so they stay undirected in the CPDAG.
2. **Levers are state-responsive.** A supervisory/operator rule raises `dp_sp`/`sat_sp` and lowers `chwst_sp` when `rack_inlet` or `alarm` is high. Each logged change is a "setpoint change" event. So levers have undirected neighbours, and P(rack | do(lever)) ≠ P(rack | lever). If levers were exogenous, every method would tie, and the benchmark has to show that tie (zero-ambiguity seeds).
3. **Reverse-causation trap:** `fan_speed` is high *because* `rack_inlet` is high. A correlational method concludes "fans cause heat → slow the fans", which causes harm.
4. **Confounder trap:** latent `wetbulb` drives both `chwst` and `rack_inlet`.
5. **Interventions are on setpoints:** do(setpoint) overrides the supervisor; the PI loop then delivers it. Shifting an actuator directly would be undone by the controller, so it isn't offered.
6. **Generator differs from the engine's model:** tanh nonlinearities, Laplace noise, actuator saturation, threshold failure. The engine fits linear models. In about 20% of seeds there is an extra confounder outside the engine's confounder family; those are reported separately.
7. **Events:**
   - **deploy:** `it_load` step.
   - **maintenance:** degrades one coefficient. This is a regime change, e.g. fouled coil → lower cooling gain.
   - **alarm.**
   - **setpoint change.**
   - **Free-text maintenance notes** for the LLM to parse.
8. **Randomised per seed:**
   - coefficients
   - which same-step edges exist
   - supervisor gains
   - whether the confounder exists and how strong it is
   - the ambiguity level (from 0 to high)
   - Seeds are published and every result is reproducible.

## 4. Engine — `causaltwin/`

```
ingest → discover → worlds → fit → reweight(events) → decide | probe → (plant) → reweight → decide → explain
```

**4.1 ingest.py.** Sensor CSV + event JSONL → aligned frame. Event indicators become exogenous context columns (JCI-style, so they can't be caused by plant variables). Free-text notes go through the LLM (§6) to become structured events.

**4.2 discover.py.**
- PCMCI+ with ParCorr, `tau_max=3`, alpha 0.01, over logged variables plus event context columns. Precomputed per plant.
- Fallback if tigramite fails on Windows/3.12: causal-learn PC on a lag-expanded matrix with temporal tiers.
- Output: lagged edges (oriented by time) plus same-step edges (oriented or undirected).

**4.3 worlds.py: the world set.**
1. **Equivalence-class extensions:**
   - Brute-force every orientation of the undirected same-step edges (≤ 5 edges ⇒ ≤ 32).
   - Keep only orientations that are acyclic and add no new v-structures, i.e. Meek-consistent DAG extensions.
   - These worlds get **uniform weight among themselves**: observational likelihood can't separate them under a linear-Gaussian fit, so only events and probes may reweight them.
2. **Bootstrap variants:**
   - 20 block bootstraps (block = 60 steps).
   - Edges found in 30–70% of bootstraps become variants, weighted by their frequency.
3. **Confounder variants:**
   - For each lever-adjacent pair X→Y flagged as suspicious, make one variant per ρ ∈ {0.3, 0.6}.
   - Attribute fraction ρ of the X–Y association to a latent: Y = (1−ρ)·b·X + u, where u is correlated with X's noise so that cov(X,Y) is unchanged.
   - Same observational likelihood, different do() prediction.
   - Confounder variants share a fixed **20% prior mass** and are updated only by event or probe data.
4. **Cap:** 24 worlds. If over the cap, drop the lowest-weight bootstrap variants first.

**4.4 fit.py.**
- Per world, per node: Ridge regression on that world's parents, with lags and same-step parents.
- Residual σ is kept for the noise model.
- do(setpoint = v from t0 for d minutes): numpy forward rollout, 50 Monte Carlo samples, common random numbers across worlds and candidates. P(fail) = fraction of rollouts with `rack_inlet` > 32 °C within 30 min.

**4.5 reweight.py: free experiments and continuous updating.**
- After each deploy or maintenance event, score every world by its log-likelihood on the post-event window. Regime changes break the observational equivalence, so worlds get pruned before any probe.
- Replay runs in 500-step windows.
- A maintenance event triggers local re-discovery on post-event data.
- Weights are a posterior: prior × likelihood. A world is "dead" below weight 0.01.

**4.6 decide.py: smallest robust fix.**
- **Candidates:** single setpoint × step from 1–15% of its normal range in 1% increments. Try lever pairs only if no single lever is feasible.
- **Feasible fix:**
  - weighted P(fail) ≤ 5%,
  - **and** worst-case P(fail) ≤ 10% over worlds with weight ≥ 0.05,
  - **and** no harm versus doing nothing in any of those worlds.
- **Output:**
  - the minimum normalized-cost feasible fix;
  - the "works in k/N worlds" count and the P(fail) before → after;
  - the effect of a decoy lever, e.g. "changing Z: negligible";
  - the **price-of-robustness curve:** the smallest fix as a function of required world agreement.
- **If none is feasible:** go to PROBE. If PROBE isn't possible either, **abstain**: "no robust fix; here's why; best-guess fix flagged UNVERIFIED".

**4.7 probe.py: decide-or-probe.**
- **Candidates:** (setpoint, ±step, duration ∈ {3, 6, 10 min}).
- **Score:** expected value of sample information divided by probe cost.
  - Value = the expected drop in weighted *decision* regret (fix cost + failure risk) after observing the probe.
  - It is measured over the predicted probe outcome in each world, not over graph uncertainty.
- **Safety:**
  - P(fail during probe) ≤ 2% in **every** world with weight > 0.01;
  - within the normal operating envelope.
- **Power:**
  - Pick the smallest step and duration at which the top-2 decision-relevant worlds' predicted `rack_inlet` responses differ by ≥ 2.5 residual σ.
  - If no admissible probe has that power, abstain or act.
- **Time:** if the estimated time-to-failure is shorter than the probe duration plus the fix lead time, skip probing and act with the best expected-utility fix, flagged UNVERIFIED.
- **Loop:**
  1. Apply the probe to the **plant**.
  2. Reweight by the likelihood of the observed response.
  3. Re-run decide.
  4. Stop after 3 probes.

**4.8 explain.py.** Builds the verdict card as structured JSON:
- the worlds as named stories, e.g. "World A: hot weather drives both chiller load and rack heat";
- the evidence: events, probes and weight changes;
- the fix, its effect, the decoy;
- the confidence: k/N worlds, plus the calibrated success rate from the benchmark.

The LLM may rephrase it into prose but can't change the numbers.

## 5. CausalTwin-Bench — `causaltwin/bench.py`

One command reproduces everything: `python -m causaltwin.bench --seeds 0-199 --jobs 12` → `results/*.json` and the plots.

**Policies.** Every policy gets the **same probe budget** (3), is scored on **paired seeds**, and every fix is applied to the hidden plant.

| Policy | What it is |
|---|---|
| Correlational | GBM feature importance on P(fail); direction from partial dependence; picks the top lever/actuator move |
| Single-graph | PCMCI+ → one arbitrary DAG extension → smallest fix on that graph; uses its 3 probes at random to refit |
| Decide-or-Probe | This spec |
| Ablation: random probes | Our world set, random admissible probes |
| Ablation: zero probes | "Decide-or-Abstain" |
| Oracle | True plant, true smallest fix; provides the regret reference |

**Metrics**, plotted against ambiguity level:
- fix success (no failure in the 30 min after applying the fix)
- **harm rate** (worse than doing nothing)
- regret against the oracle cost
- probe minutes, and failures during probing
- abstention rate
- **calibration reliability plot** (claimed robust-success against realised success)

**Statistics:** paired bootstrap 95% CIs on the per-seed differences. Report zero-ambiguity seeds, where all methods should tie, and out-of-family-confounder seeds separately. Report where we lose.

**Gates:**
- **Gate 0 (1 Dec night):**
  - `plant.py` runs.
  - tigramite installs and PCMCI+ on 10 vars × 3000 steps takes < 30 s; otherwise switch to the causal-learn fallback.
- **Gate 1 (2 Dec, before any discovery code): oracle worlds**, built from the true graph's equivalence class plus the confounder variant. On 30 ambiguous seeds with equal budgets, both must hold:
  - single-graph's fix fails or harms on **≥ 30%** of seeds;
  - Decide-or-Probe cuts paired harm by **≥ 10 points**, with a CI excluding 0.

  If not, **redesign the plant** (stronger state-responsiveness, more same-step edges), not the algorithm.
- **Gate 2 (2 Dec evening):** the same test with learned worlds.
- **Gate 3 (3 Dec):**
  - Decide-or-Probe beats random-probe on regret at equal budget.
  - If it doesn't, ship the **fallback pitch**: "CausalTwin-Bench + Decide-or-Abstain: the standard PCMCI pipeline harms the plant in N% of seeds; ours refuses when the data can't decide, and its confidence is calibrated."

**Compute budget:**
- PCMCI+ ×21 (1 + 20 bootstraps) × 200 seeds, run in parallel on 12 cores.
- If it exceeds 2 h, cut to 10 bootstraps and record that, or offload seed shards to Kaggle CPU kernels. The Kaggle CLI is already configured on this laptop: `kaggle kernels push -p <dir>` without `--accelerator`, then `kaggle kernels output`. This doesn't use GPU quota.
- **No GPU or neural model in the core** (decided 1 Dec). The engine is linear structural equations and PCMCI+ ParCorr, which are fast on CPU and explainable in an interview. A neural causal-structure learner trained on our own simulator would win by construction, the same circularity the council rejected.
- Optional baseline only: an LSTM failure predictor as a stronger correlational baseline ("even a deep model picks the harmful fix"). It trains on CPU in minutes.
- Results are precomputed and committed; the UI only reads JSON.

## 6. LLM role (not in the scored path)

- **Provider:** Groq (`gpt-oss-120b` or similar), via one adapter with a deterministic template fallback so the demo works offline.
- **Jobs:**
  1. Parse free-text maintenance notes into structured events (validated JSON schema).
  2. Narrate the verdict card from `explain.py`'s JSON, with numbers copied verbatim.
- **PPT:** log tokens and latency for 3 scenarios.
- **Excluded from scoring:** the LLM never proposes edges or worlds. An LLM reading a manual we wrote would only recover the graph we wrote (the circularity the council flagged).
- **Optional day-5 stretch only:** an "LLM claims checked by probes" panel, labelled as an illustration.

## 7. Real data (credibility slide only)

- **Dataset:** Tennessee Eastman from CIPCaD-Bench (31 vars). 30-minute timebox for download.
- **Report:** skeleton precision, recall and F1 of PCMCI+, plus the size of the world set.
- **Caveat on the slide:** the reference graph is disputed, and a fixed dataset can't score interventions.
- **No fix-success claims on real data.**
- **Dropped:** CMAPSS (no true graph) and causRCA (download unconfirmed).

## 8. UI and demo — `app/streamlit_app.py`

Streamlit, one page, reading precomputed JSON. Optionally a live seed run on button press (< 20 s).

Panels:
1. **Plant timeline:** `rack_inlet`, setpoints, event markers, probe windows.
2. **Rival explanations:** 2–3 named world cards as small graphs. Each shows its weight bar and whether the fix works in it (green/red). Includes the 24 → 9 → 2 counter.
3. **What-if:** a setpoint slider with the predicted `rack_inlet` fan chart across worlds.
4. **Verdict card:** DECIDE, PROBE or ABSTAIN, with the narrated explanation.
5. **Scoreboard:** bars per policy, the curve against ambiguity, the calibration plot, the price-of-robustness curve.

**5-minute video:**
- **0:00** Alarm: rack heading to 32 °C.
- **0:30** The standard AI says "slow the fans"; applied to the plant, it gets worse (red).
- **1:15** One-graph causal AI picks a fix; it fails because it bet on the wrong story (wet-bulb confounder).
- **2:00** CausalTwin: "No fix works in every story. Last night's maintenance already ruled out 15 of 24. Run CHWST setpoint −0.8 °C for 6 min: safe in every remaining story."
- **3:00** Probe result → stories 9 → 2 → "Raise DP setpoint 9%: failure 41% → 6%, works in 2/2. Changing fan speed: negligible." Applied to the hidden plant, it works.
- **3:45** Scoreboard over 200 plants: harm rate by method, the tie at zero ambiguity, calibration.
- **4:40** Close on the line "one confident answer vs knowing when you can't know".

## 9. Repo layout

```
causaltwin/   plant.py ingest.py discover.py worlds.py fit.py reweight.py decide.py probe.py explain.py llm.py bench.py
app/          streamlit_app.py
results/      precomputed JSON + plots (committed)
tests/        test_plant.py test_worlds.py (Meek consistency, acyclic) test_fit.py test_decide.py test_bench_smoke.py
docs/         spec.md council-verdict.md ps-decision.md
README.md     one-command repro, results table, third-party disclosure
```

**Must-have tests:**
- Every enumerated world is acyclic and has the CPDAG's v-structures.
- Each confounder variant leaves the observational covariance unchanged (within tolerance).
- On an oracle world equal to the true plant, do() rollouts match plant rollouts in distribution.
- The benchmark smoke test on 3 seeds runs in < 2 min.

## 10. Plan

| Day | Deliverable | Gate |
|---|---|---|
| Tue 1 Dec (night) | `plant.py` with supervisor, setpoint do(), events; tigramite install + timing | Gate 0 |
| Wed 2 Dec | Oracle worlds + decide + baselines on 30 seeds → Gate 1; then discover/worlds/fit → Gate 2 | Gates 1, 2 |
| Thu 3 Dec | probe.py, reweight.py (events), smallest-robust search, 200-seed run, ablations | Gate 3 |
| Fri 4 Dec | Streamlit app, explain.py, LLM adapter (event parsing + narration), token/latency logging | — |
| Sat 5 Dec | TEP slide, calibration + price-of-robustness plots, README, PPT (track checklist) | — |
| Sun 6 Dec | Record video, final repro from clean clone, **submit by midday** (no cut-off hour published) | — |

**Cut order if behind:**
1. LLM stretch panel
2. TEP slide
3. Lever-pair search
4. Live seed run in the UI
5. Bootstrap variants (keep the equivalence-class and confounder worlds)

## 11. PPT AI-track checklist

| Field | Answer |
|---|---|
| Models | Ridge structural equations per world; GBM (baseline only); PCMCI+ ParCorr; LLM for parsing and narration |
| Provider | Groq for the LLM |
| Datasets | Simulated cooling plants (seeds 0–199); Tennessee Eastman (CIPCaD-Bench) |
| Training time | Fitting is seconds per plant; full benchmark run time to be measured |
| Tokens and latency | Measured on 3 scenarios |
| Hardware | CPU only, no GPU or VRAM |
| Vector DB | None |
| Pipeline | The §4 diagram |

## 12. Claims discipline

- **Not new, and cited:**
  - effects across an equivalence class (IDA, Maathuis et al. 2009)
  - Bayesian structure uncertainty (2106.07635)
  - active intervention design (2109.02429, 2504.03122)
  - JCI and context variables
  - conformal/calibration ideas
- **New is the system:** decision-focused probing under safety and power constraints, robust smallest-fix search, and a public benchmark scoring fixes against hidden plants with equal probe budgets.
- Report measured numbers only, including losses and ties. Each plant must be labelled simulated.
- Disclose tigramite, scikit-learn, Groq and CIPCaD-Bench in the README.

## 13. Risks

| Risk | Mitigation |
|---|---|
| Win exists only by construction | Generator ≠ engine model; out-of-family confounders; zero-ambiguity ties; equal probe budgets |
| Probes too weak to detect | Power rule (≥ 2.5σ); else abstain/act; report probes that gained nothing |
| tigramite/numba on Windows | Gate 0 + causal-learn fallback |
| Compute too slow for 200 seeds | Parallel; cut bootstraps; precompute |
| Judge can't run it | One command, committed results, Streamlit reads JSON |
| Out of time | Gates + cut order; fallback pitch ready |
