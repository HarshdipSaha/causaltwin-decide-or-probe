# CausalTwin: Decide-or-Probe — build spec

> **Status note (2 Dec 2026).** This file is the design plan written before building. The built system and measured
> results differ in places: probing and note evidence did not help on the held-out benchmark, the tigramite-only discovery
> needed site-topology background knowledge, and the Kaggle/Tennessee Eastman pieces were not built. Measured results and
> what is real or simulated are in `README.md`.


SNH'26 AI track, challenge **SNH-AI-01 CausalTwin**. Solo, build 1–6 Dec 2026, laptop only (12 cores, no GPU, Windows, Python 3.12).
Status: spec v2, 1 Dec 2026: LLM council design (`docs/council-verdict.md`) plus Jev integration (§6, added after the council and not re-reviewed by it). Nothing built.

## 1. Pitch

> Every other tool gives you one confident answer. Ours tells you when the data can't decide, and which small, safe test settles it.

Logged plant data usually fits several cause-and-effect stories equally well. A tool that bets on one story can recommend a fix that does nothing, or makes things worse. CausalTwin keeps every story the data allows and does one of two things:
- **DECIDE:** recommends the smallest fix that prevents failure in (nearly) every plausible story.
- **PROBE:** if no such fix exists, proposes the smallest safe setpoint test that best separates the stories, then decides.

**The second hook:** maintenance work is an experiment someone already ran on the plant. The only record of *what* was changed is a technician's free-text note. **Jev** reads that note as a probability over which mechanism changed, and the engine uses it to rule out stories before it asks for any new test.

> The cheapest experiment is the one your technician already did.

We prove it on **CausalTwin-Bench**: 200 simulated cooling plants with hidden true causes. On each one we apply every method's fix to the hidden plant and count what actually happened.

## 2. Requirement map (problem statement → component)

| Problem statement asks for | Component |
|---|---|
| Ingest heterogeneous time series + event data | `ingest`: 1-min sensor series + event log (deploy, maintenance, alarm, setpoint change) + free-text maintenance notes read by Jev + site operating rules |
| Discover causal relationships | `discover`: PCMCI+ (tigramite) → time-series CPDAG |
| Separate correlation from intervention causality | World set + correlational baseline shown failing on the reverse-causation trap |
| Simulate what-if interventions | `twin`: do(setpoint) Monte Carlo rollouts per world |
| Predict downstream effects | Per-variable trajectories under do(), shown per world |
| Recommend smallest intervention | `decide`: smallest robust fix search + price-of-robustness curve |
| Confidence / explanation layer | World weights, "works in k/N worlds", calibration plots (fix success and Jev note reading), Groq-narrated verdict card checked by code and Jev |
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
   - **Free-text maintenance notes** (written by Groq, §6.4; read by Jev, §6.1). Planned or postponed work produces a note but no plant change.
8. **Randomised per seed:**
   - coefficients
   - which same-step edges exist
   - supervisor gains
   - whether the confounder exists and how strong it is
   - the ambiguity level (from 0 to high)
   - Seeds are published and every result is reproducible.

## 4. Engine — `causaltwin/`

```
                 maintenance notes ──► Jev: which mechanism changed? ──┐ π(target)
                                                                       ▼
sensors+events ──► ingest ─► discover ─► worlds ─► fit ─► reweight ─► decide ──► DECIDE ─► explain (Groq → checks)
                                                             ▲          │
                                                             │          └► probe (math: value, safety, power)
                                                             │                  │
                                                             │        Jev guard: do site rules forbid it? (veto only)
                                                             │                  ▼
                                                             └──────────── hidden plant
```

**Division of labour.** Code does all arithmetic, causal inference and safety maths. Jev answers narrow typed questions about text. Groq writes text. No model chooses a fix.

**4.1 ingest.py.** Sensor CSV + event JSONL → aligned frame. Event indicators become exogenous context columns (JCI-style, so they can't be caused by plant variables). Each free-text note goes to Jev (§6.1) and comes back as a probability distribution over changed mechanisms.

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
- **Maintenance = soft intervention with an uncertain target.** A causal mechanism that wasn't touched should stay the same. So for each world `w`:

  `L(w) = Σ_t π(t) · P(post-event data | w, only mechanism t changed)`

  - `π` comes from Jev's reading of the note (§6.1), mixed with a uniform floor: `π = 0.9·π_jev + 0.1·uniform`. A wrong note can lower a world's weight but never decides it alone.
  - Under target `t`, node `t` is refit on the first half of the post window; all other nodes keep pre-event parameters. Every world is scored on the second half, so refitting gets no free advantage.
  - Likelihoods are tempered (power < 1, tuned on separate seeds) to avoid overconfident pruning.
  - `t` includes "nothing physically changed".
  - Worlds with the wrong parents for the changed node need *other* mechanisms to change too, so they score lower.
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
  - within the normal operating envelope;
  - **and** not vetoed by the Jev site-rule guard (§6.2).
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

Groq may rephrase it into prose; the result must pass the checks in §6.3.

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
| Ablation: note readers | Decide-or-Probe with no notes, keywords, Groq, Jev, true target (§6.5) |
| Oracle | True plant, true smallest fix; provides the regret reference |

**Metrics**, plotted against ambiguity level:
- fix success (no failure in the 30 min after applying the fix)
- **harm rate** (worse than doing nothing)
- regret against the oracle cost
- probe minutes, and failures during probing
- abstention rate
- probes saved by reading notes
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
- **Gate J (3 Dec):** note evidence, see §6.5.
- **Gate 3 (3 Dec):**
  - Decide-or-Probe beats random-probe on regret at equal budget.
  - If it doesn't, ship the **fallback pitch**: "CausalTwin-Bench + Decide-or-Abstain: the standard PCMCI pipeline harms the plant in N% of seeds; ours refuses when the data can't decide, and its confidence is calibrated."

**Compute budget:**
- PCMCI+ ×21 (1 + 20 bootstraps) × 200 seeds, run in parallel on 12 cores.
- If it exceeds 2 h, cut to 10 bootstraps and record that, or offload seed shards to Kaggle CPU kernels. The Kaggle CLI is already configured on this laptop: `kaggle kernels push -p <dir>` without `--accelerator`, then `kaggle kernels output`. This doesn't use GPU quota.
- **No GPU or neural model in the core** (decided 1 Dec). The engine is linear structural equations and PCMCI+ ParCorr, which are fast on CPU and explainable in an interview. A neural causal-structure learner trained on our own simulator would win by construction, the same circularity the council rejected.
- Optional baseline only: an LSTM failure predictor as a stronger correlational baseline ("even a deep model picks the harmful fix"). It trains on CPU in minutes.
- Results are precomputed and committed; the UI only reads JSON.

## 6. Jev and Groq

Jev (TypeSafe's System One model) takes a state plus typed questions (`Choice`, `Noul`, `Score`) and returns probabilities, not prose. It reads text; third-party guides report it is weak at arithmetic, date comparison and indirect reasoning, so it gets none of those.

| Job | Model | In the scored path? | If it fails |
|---|---|---|---|
| 6.1 Read maintenance notes → π(changed mechanism) | Jev | **Yes**, with ablations | Uniform π (same as "no note") |
| 6.2 Veto probes that site rules forbid | Jev | Separate safety test | **Fail closed:** needs human approval |
| 6.3 Check narrated text | code + Jev | No | Template text |
| 6.4 Write notes for the benchmark; narrate verdicts | Groq | No | Committed note cache; templates |

### 6.1 Note reader (core) — `causaltwin/notes.py`

One request per note, two questions (the "companion Noul" pattern):

```python
state = {"note": note_text, "equipment": EQUIPMENT_GLOSSARY}
questions = {
  "done": Noul(instructions="Was physical work or a setting change actually carried out on the plant "
                            "(not only planned, postponed, inspected or reported)?"),
  "target": Choice(instructions="Which part of the plant did the completed work change?", criteria={
      "chiller": "Chiller or chilled-water supply: condenser, evaporator, refrigerant",
      "pump": "Chilled-water pumps, drives, differential pressure",
      "valve": "Coil control valve or actuator",
      "crah_fan": "CRAH fans, belts, filters, airflow",
      "heat_exchange": "Cooling coil or rack airflow: fouling, blanking panels, containment",
      "none_or_unclear": "No listed part, or the note does not say",
  }),
}
```

`π(t) = p_done · P_choice(t)` for real targets; the rest goes to "nothing changed". "none_or_unclear" mass is spread uniformly. Then the floor from §4.5 applies. The mapping from option to plant node lives in code.

Jev sees only the note and a glossary: **never the graph, the worlds or sensor values.**

### 6.2 Probe guard (veto only) — `causaltwin/guard.py`

State: the proposed setpoint change, the site operating rules, and the last 24 h of notes. One `Noul`: "Do these rules or notes forbid or advise against changing this setting now?"
- `p ≥ 0.2` → veto; the engine picks the next-best admissible probe and shows the quoted rule list.
- Jev can only **block**. It never makes a probe admissible; §4.7 safety maths still applies.
- Timing windows (dates, hours) are filtered in code before the call.
- Test set: 60 labelled rule/probe pairs. Report the **false-allow rate** first, then false blocks.

### 6.3 Narration checks

1. Code: every number in the prose must exist in the verdict JSON.
2. Jev `Choice` (supports / contradicts / not stated): each claim sentence against the verdict.
3. Any failure → show the template text and log it.

### 6.4 Groq

- Model `openai/gpt-oss-120b`, one adapter, deterministic fallback.
- **Benchmark note writer:** given only the true event (what changed, whether it was done), writes the note. Never sees the graph. Writer (Groq) and reader (Jev) are different models.
- **Note mix, fixed per seed:** 40% plain, 20% jargon/abbreviations, 15% planned or postponed, 15% mentions a second unrelated component, 10% vague. Each generated note is validated against its label and cached.
- **Hand-written held-out set:** 40 notes written without an LLM, reported separately.
- **Narrator** for the verdict card.
- **Baseline reader** in the ablation.

### 6.5 Proving Jev earns its place

On the same 200 seeds with equal probe budgets:

| Reader | Purpose |
|---|---|
| No notes (uniform π) | What notes are worth at all |
| Keyword rules | Cheap baseline |
| Groq reader | LLM baseline |
| **Jev reader** | Ours |
| True target | Upper bound |

- **Metrics:** probes needed before DECIDE, fix success, harm, note-reading accuracy, **reliability diagram** of π against truth, tokens, latency, cost.
- **Noise sweep:** 0–50% deliberately wrong notes. Harm must not rise above the no-notes level by more than the CI; this tests the uniform floor.
- **Gate J (3 Dec):** with the *true* target, probes-to-decide must fall against no notes (paired CI excluding 0). If not, notes carry no usable evidence in this plant: fix the §4.5 likelihood, or drop note evidence from the pitch and keep Jev only as the guard.
- Report whatever ranking comes out, including Jev losing to a baseline.

### 6.6 Engineering

- Pin `JEV_MODEL=jev-1.13.0`; log the model id each response returns.
- Cache every Jev and Groq response by request hash in `results/model_cache/` (committed). Benchmark and demo replay offline.
- Only note and rule text leaves the machine; sensor data stays local.
- Keys live in `.env` (gitignored). `.env.example` is committed.
- `GROQ_API_KEY` as copied was rejected (HTTP 401) on 1 Dec; its length suggests several keys joined together (not verified). The adapter must split on separators, skip rejected keys, and fall back to templates. A fresh single key is the clean fix.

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
2. **Technician note → evidence:** the note, Jev's probability bars, and the worlds it faded out. A "type your own note" box.
3. **Rival explanations:** 2–3 named world cards as small graphs. Each shows its weight bar and whether the fix works in it (green/red). Includes the 24 → 9 → 2 counter.
4. **What-if:** a setpoint slider with the predicted `rack_inlet` fan chart across worlds.
5. **Verdict card:** DECIDE, PROBE or ABSTAIN, with the narrated explanation and any guard veto.
6. **Scoreboard:** bars per policy, the curve against ambiguity, probes saved per note reader, calibration plots, the price-of-robustness curve.

**5-minute video** (all numbers below are placeholders until measured):
- **0:00** Alarm: rack heading to 32 °C.
- **0:30** The standard AI says "slow the fans"; applied to the plant, it gets worse (red).
- **1:15** One-graph causal AI picks a fix; it fails because it bet on the wrong story (wet-bulb confounder).
- **2:00** CausalTwin: "No fix works in every story." Jev reads last night's note; probability bars appear and stories fade out.
- **2:30** First-choice test is **vetoed**: "site rule: don't change the pump setting during the audit." The next safe test is proposed.
- **3:00** Probe result → few stories left → one robust setpoint fix, with failure risk before → after, and the decoy lever "negligible". Applied to the hidden plant, it works.
- **3:45** Scoreboard over 200 plants: harm rate by method, the tie at zero ambiguity, calibration.
- **4:40** Close on the line "one confident answer vs knowing when you can't know".

## 9. Repo layout

```
causaltwin/   plant.py ingest.py notes.py guard.py discover.py worlds.py fit.py reweight.py decide.py probe.py
              explain.py llm.py cache.py bench.py
data/         site_rules.md notes_handwritten.jsonl guard_cases.jsonl
app/          streamlit_app.py
results/      precomputed JSON + plots (committed)
tests/        test_notes.py (π sums to 1, floor holds) test_guard.py (fail closed) test_plant.py test_worlds.py (Meek consistency, acyclic) test_fit.py test_decide.py test_bench_smoke.py
docs/         spec.md council-verdict.md ps-decision.md
README.md     one-command repro, results table, third-party disclosure
```

**Must-have tests:**
- Every enumerated world is acyclic and has the CPDAG's v-structures.
- Each confounder variant leaves the observational covariance unchanged (within tolerance).
- On an oracle world equal to the true plant, do() rollouts match plant rollouts in distribution.
- The benchmark smoke test on 3 seeds runs in < 2 min with no network.
- A uniform π reproduces the no-notes result exactly.
- The guard blocks when Jev is unreachable.

## 10. Plan

| Day | Deliverable | Gate |
|---|---|---|
| Tue 1 Dec (night) | `plant.py` with supervisor, setpoint do(), events; tigramite install + timing | Gate 0 |
| Wed 2 Dec | Oracle worlds + decide + baselines on 30 seeds → Gate 1; then discover/worlds/fit → Gate 2 | Gates 1, 2 |
| Thu 3 Dec | probe.py, reweight.py (events + uncertain-target likelihood), notes.py, Groq note generation + cache, smallest-robust search, 200-seed run, ablations | Gates J, 3 |
| Fri 4 Dec | Streamlit app with note panel, guard.py + its test set, explain.py + narration checks, hand-written notes, token/latency logging | — |
| Sat 5 Dec | TEP slide, calibration + price-of-robustness plots, README, PPT (track checklist) | — |
| Sun 6 Dec | Record video, final repro from clean clone, **submit by midday** (no cut-off hour published) | — |

**Cut order if behind:**
1. TEP slide
2. Narration check by Jev (keep the code number check)
3. Lever-pair search
4. Live seed run in the UI
5. Groq baseline reader
6. Probe guard
7. Bootstrap variants (keep the equivalence-class and confounder worlds)

The note reader is cut only if Gate J fails.

## 11. PPT AI-track checklist

| Field | Answer |
|---|---|
| Models | Ridge structural equations per world; PCMCI+ ParCorr; GBM (baseline only); Jev 1.13.0 (note reading, probe guard); gpt-oss-120b (note writing, narration, baseline) |
| Provider | TypeSafe (Jev); Groq |
| Datasets | Simulated cooling plants (seeds 0–199); Tennessee Eastman (CIPCaD-Bench) |
| Training time | Fitting is seconds per plant; full benchmark run time to be measured |
| Tokens and latency | Measured on 3 scenarios |
| Hardware | CPU only, no GPU or VRAM |
| Vector DB | None |
| Pipeline | The §4 diagram |
| Fine-tuning | None |

## 12. Claims discipline

- **Not new, and cited:**
  - effects across an equivalence class (IDA, Maathuis et al. 2009)
  - Bayesian structure uncertainty (2106.07635)
  - active intervention design (2109.02429, 2504.03122)
  - JCI and context variables
  - conformal/calibration ideas
- Also not new: invariance across environments (ICP, Peters et al. 2016) and interventions with unknown targets (Jaber et al. 2020; Squires et al. 2020). Verify these citations before the PPT.
- **What we combine:** decision-focused probing under safety and power constraints, robust smallest-fix search, a decision model's reading of maintenance text used as a probabilistic intervention target, and a benchmark scoring fixes against hidden plants with equal probe budgets. We have not searched for prior work on the text-to-target step, so don't call it first.
- Report measured numbers only, including losses and ties. Each plant must be labelled simulated.
- Disclose tigramite, scikit-learn, TypeSafe Jev, Groq, CIPCaD-Bench and that benchmark notes are LLM-written.

## 13. Risks

| Risk | Mitigation |
|---|---|
| Win exists only by construction | Generator ≠ engine model; out-of-family confounders; zero-ambiguity ties; equal probe budgets |
| Probes too weak to detect | Power rule (≥ 2.5σ); else abstain/act; report probes that gained nothing |
| tigramite/numba on Windows | Gate 0 + causal-learn fallback |
| Compute too slow for 200 seeds | Parallel; cut bootstraps; precompute |
| Judge can't run it | One command, committed results, Streamlit reads JSON |
| Out of time | Gates + cut order; fallback pitch ready |
| Jev looks bolted on | Ablation and Gate J show its measured effect, or it leaves the pitch |
| Circular note test | Writer ≠ reader, hand-written set, noise sweep, reader never sees graph |
| Wrong note misleads | Uniform floor, tempering, probes still verify |
| API down, limited or rate-capped | Committed cache; uniform π; guard fails closed; templates |
