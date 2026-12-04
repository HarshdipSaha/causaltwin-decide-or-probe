# CausalTwin: Robust Decisions

SNH'26 · AI · SNH-AI-01 · Harshdip Saha

**[Open the app](https://causaltwin-decide-or-probe.streamlit.app/)** · [Live-input guide](docs/live-input.md) ·
[Frozen v2 protocol](docs/signed-evaluation-protocol.md) · [Operator review](docs/operator-review.md)

## Independent cooling pilot

We ran two matched development studies on the official BOPTEST BESTEST Air
emulator. Each pair took the same opening cooling action. Only the reading arm
could use a new measurement to choose its follow-up.

- **Room temperature:** The two branches differed in whether they met the target
  on 8 of 16 days. The reading changed zero out-of-day choices. Both policies
  met the target on 6 of 16 days.
- **Actual airflow:** Under declared fan or supply-temperature restrictions, the
  reading changed 12 of 24 choices. Mean discomfort fell from 1.010 to 0.411
  degree-hours, while mean HVAC energy rose from 0.0158 to 0.0184 kWh/m².
  Both policies and immediate engineering feedback met the target in 2 of 24
  cases. In 22 cases the room was already beyond the breach threshold when the
  decision began.

Both pilots missed the predeclared gate, so the reserved days remain unused.
The airflow result shows that the measurement changed actions in this emulator.
The decision timing and energy trade-off prevented a win on the primary target.
The **Act, observe, correct** tab shows the paired development trajectories.

[Cooling protocol](docs/boptest-cooling-protocol.md) ·
[Temperature pilot](results/boptest_probe_pilot.json) ·
[Airflow pilot](results/boptest_airflow_pilot.json)

## Independent test of the next reading

The **Act, observe, correct** tab includes a matched test on Farama’s
Gymnasium CartPole. Each pair starts from the same state, applies the same
opening push and has the same two follow-up choices. Only the reading arm
receives the pole’s angular velocity at the checkpoint. Both then use the
same full-state recovery controller. The protocol also compares a blind
controller that uses the true simulator and the hidden-rate prior, a policy
given the pre-push rate and a shuffled-reading control.

On **1,024 frozen stressed starts**, failure fell from **662/1,024 (64.6%)**
to **501/1,024 (48.9%)** with the checkpoint reading. That is **15.7 percentage
points lower** (paired 95% interval, 13.5–18.0 points lower), with **161 rescues
and zero worsened outcomes**. The informed blind policy failed on 673 starts.
For seed **80002**, both policies open left. The blind controller then chooses
right and fails at step 8. The reading controller chooses left and balances
through step 60.

The shorter four-step hold also showed a reduction, from 296 failures to 86.
Under default starts with the eight-step hold, neither force direction recovered
any episode. The older rate matched the new rate on failure in both stressed
cohorts. This experiment supports the value of restoring a missing rate
measurement in the declared task. It leaves the value of measurement timing
and transfer to physical cooling systems open.

Replay the first rescue directly with the pinned simulator:
`python scripts/replay_checkpoint_intervention.py`. Add `--seed` to select
another frozen case. Install the optional simulator with
`pip install -r requirements-external.txt`. See the [protocol](docs/checkpoint-reading-protocol.md),
[source freeze](results/checkpoint_reading_freeze.json), and
[paired outcomes](results/checkpoint_reading_fresh.json).

## Commissioned Decide-or-Probe

This separate controller learns how actuators respond from randomized
commissioning runs in the cooling simulator. It compares immediate action
with a four-minute cooling pulse and either a fixed or temperature-dependent
follow-up. The comparison charges for both stages and counts a threshold
breach during the pulse as failure.

On a frozen pilot with 48 attempts and 43 eligible incidents, mean simulator
failure risk fell from **15.8%** with the observational immediate baseline to
**10.6%** with commissioned immediate action and **9.0%** with the new selector.
Mean absolute error in predicted failure risk was **13.8, 6.2 and 4.9 percentage
points**, respectively. The selector resolved 35 of 43 incidents, compared with
28 for the observational baseline and 35 for commissioned immediate action.

The selector chose a staged plan in 19 incidents. One plan depended on the
new reading. In the matched run that used the same first command and ignored
the reading, mean failure risk was also **9.0%**. The experiment shows gains
from commissioning and staged control in this simulator. A gain attributable
to the new reading remains unproven. The baseline comparison changes both the
data and the fitted model. The app's **Act, observe, correct** tab includes the
frozen results and decision replay.

[Protocol and inputs](docs/commissioned-dop.md) ·
[Frozen configuration](results/commissioned_dop_freeze.json) ·
[Results and incident replays](results/commissioned_dop_fresh.json)

## Which fitted mechanisms survive interventions?

**Analyse logs** compares linear, quadratic and saturating equations on later
observations. Family selection uses an inner chronological split. The app shows
per-signal one-step error and recursive rack forecast error on the independent
suffix. Action recommendations continue to use the existing linear controller.

On the physical Causal Chamber light tunnel, quadratic equations improved
reference tuning error but lost to the linear baseline on all six held-out RGB
intervention experiments. Across 6,000 measurements, mean experiment RMSE was
6,494 for quadratic and 1,459 for linear. Mean absolute error in the predicted
shift from reference was 5,857 and 413, respectively, in recorded `ir_1` units.
Each experiment changed the range of one randomized control beyond the reference
range. The acquisition protocol measures immediately after setting the controls,
so these results describe the recorded response under that protocol.

The frozen cooling pilot attempted 40 incidents. Five missed the generator's
eligibility rule and all 35 eligible incidents completed. Mean simulator risk
was 23.26% with linear mechanisms, 33.21% after selecting nonlinear mechanisms,
and 23.87% when the planner kept both families and used the higher predicted
risk. The three policies resolved 21, 15 and 20 incidents, respectively, and
each caused one harmful outcome relative to no change. The pilot evaluated
immediate actions with a shared 18-command grid. It supports keeping the live
controller linear and using the new mechanism comparison as a diagnostic.

[Cooling pilot freeze](results/nonlinear_freeze.json) ·
[Cooling pilot results](results/nonlinear_fresh_retained.summary.json) ·
[Hardware protocol](docs/external-light-tunnel-protocol.md) ·
[Per-experiment results](results/light_tunnel_results.json) ·
[Related repositories and design choices](docs/research-nonlinear-related-repos.md)

## Research follow-up: act, observe, correct

The **Act, observe, correct** tab adds a separate bounded-feedback experiment.
Apply the robust cooling command immediately, observe up to two minutes, then
compare one correction with continuing the **exact original absolute command**.
All candidate increments remain anchored to the initial incident baseline.
The independent paired validation concerns Monte Carlo error in a fitted mixture;
it does not certify the causal model, future policy or field safety.

The engineering comparator was tuned over 27 gain/lever configurations on separate
development incidents. A second exact-discordance statistical guard was also tested
on development data: it allowed changes but failed the preset risk/objective rule,
so it was rejected. Both development runs are retained. The prospective experiment
freezes the conservative Bernstein guard; neither alternative is promoted to live
uploads by adding a replay tab. Human operator review remains pending.

[Primary-source research](docs/research-next-controller.md) ·
[Implemented method and limits](docs/feedback-method.md) ·
[Development guard choice](docs/feedback-bound-selection.md) ·
[Prospective protocol](docs/feedback-evaluation-protocol.md) ·
[Frozen configuration](results/feedback_freeze.json).

### Fresh feedback results · seeds 42000–42079

80 requested incidents, 66 eligible generated incidents, 14 generator exclusions,
four physical-prefix branches per method and incident, **0 preparation/policy errors**.
The primary operational risk convention assigns exclusions risk1, not observed
failures; all requested incidents remain in the denominator.

| Policy | All-requested operational risk | Duration-weighted executed cost | Correction fraction |
|---|---|---|---|
| Guarded feedback | 0.3697 | 1.0824 | 10/264 (3.8%) |
| Unguarded feedback | 0.3887 | 0.6816 | 81.8% |
| Exact incumbent continuation | 0.3714 | 1.0711 | 0% |
| Development-tuned engineering control | 0.3720 | 2.2148 | 2.7% |

Guarded-minus-incumbent risk difference: **−0.00170 [−0.00520, +0.00123]**;
guarded-minus-engineering: **−0.00236 [−0.06096, +0.05006]**, using paired incident
97.5% intervals for the two primary comparisons. Neither establishes lower risk.
The prespecified **secondary** guarded-minus-unguarded difference is
**−0.01900 [−0.03302, −0.00680]** (pointwise95% interval). This supports the guard
relative to unrestricted correction in this cohort, not field safety or a #1 ranking.
Cost is illustrative effort; lower mean cost than engineering control is descriptive,
not proof of risk noninferiority. No new controller is promoted to live uploads.

[Raw episodes](results/feedback_results.json) ·
[Summary, calibration, costs and strata](results/feedback_summary.json) ·
[Readable results](results/feedback_results.md) ·
[Run provenance](results/feedback_results.manifest.json).

Reproduce at unchanged frozen source with a new output:
`python scripts/eval_feedback.py --mode fresh --out results/reproduction/feedback.json`.
The runner rejects changed frozen sources and existing outputs. Repeated seeds are
reproduction, not fresh evidence.

## Previous: complete-trajectory decisions and operator explanations

The versioned **trajectory-selector-v1** compares acting immediately, probing, stabilizing
while probing, and escalation over the **whole incident horizon**. It includes failures
during the experiment, evolved observations, remaining time and the final action. Delayed
choices compete against immediate action, with absolute model-Monte-Carlo prefix limits.
Escalation receives no assumed human rescue. This is a model-based decision experiment,
not an operational safety controller.

The planner now carries intervention-aware residual state when a command is released,
retains enough history for lag-three residuals, independently validates selected final
actions, and scores simulated continuations under their generating mechanism. A joint
innovation likelihood and bounded evidence update reduce short-probe posterior collapse.
Selected-action Monte Carlo bounds remain separate from model error and causal validity.
The older policies and their published artifacts remain available unchanged.

**Product boundaries:** the **Trajectory policy** tab replays saved simulated incidents;
**Analyse logs** runs the existing immediate-action model with new operator explanations.
Those explanations export assumptions, alternative rejection reasons, uncertainty,
counterevidence, monitoring and escalation. Actual human operator feedback remains
**pending**; no participant review or field intervention study is invented.

[Diagnosis and limits](docs/trajectory-diagnosis.md) ·
[Prospective protocol](docs/trajectory-evaluation-protocol.md) ·
[Frozen settings](results/trajectory_freeze.json) ·
[Known-case development replays](results/trajectory_regressions.json).

### Frozen prospective trajectory evaluation · seeds 30000–30079

80 requested incidents across low/high ambiguity, latent confounding, and a combined
changed-mechanism/short-deadline stress case; 70 generated eligible incidents, 10
generator exclusions, **0 preparation or policy errors**. Adaptive policies execute
four independent observed branches per incident. The primary operational denominator
includes all requested seeds, assigning excluded/unavailable outcomes risk 1 as a
declared conservative convention, **not as observed failures**.

| Policy | All-requested operational risk | Success | Numerical DECIDE coverage |
|---|---|---|---|
| Full trajectory selector | 0.360 | 0.466 | 0.178 |
| MAP, immediate | 0.346 | 0.500 | 0.175 |
| Robust, immediate | 0.338 | 0.512 | 0.062 |
| Safety-filtered random probe | 0.358 | 0.469 | 0.178 |
| MAP on identical full-policy observations | 0.368 | 0.444 | 0.294 |

Full-minus-MAP risk difference: **+0.014 [−0.038, +0.069]**; full-minus-robust:
**+0.022 [−0.006, +0.056]**. These are paired incident-cluster 97.5% percentile
intervals for two prespecified primary comparisons. The point estimates favor the
immediate controls; intervals span zero. **No superiority of the trajectory selector
is established.** Model risk remains optimistic. Do not compare these stress-cohort
percentages directly with the earlier 500–699 cohort or another team's simulator.

[Raw incidents](results/trajectory_results.json) ·
[Summary, strata, harm, missed recoverable cases and calibration](results/trajectory_summary.json) ·
[Run provenance](results/trajectory_results.manifest.json) ·
[Readable results](results/trajectory_results.md).

Reproduce with a new output path:
`python scripts/eval_reliability.py --mode fresh --out results/reproduction/trajectory.json`.
The runner checks frozen source/configuration and refuses existing outputs; repeated
seeds are reproduction, not additional fresh evidence. Use the optional external
requirements for Pendulum tests. Run `python -m pytest -q` for the test suite.

### Confidence remedies tested on development data

Residual scale 1 was retained: on 22 eligible separate development incidents,
scales 1 / 1.5 / 2 had mean absolute risk errors 0.058 / 0.075 / 0.144. An isotonic
reporting adjustment also worsened the internal development check (0.079 → 0.113 MAE)
and is **not applied**. This check was not independent of residual-scale selection.
The four inspected failures remain development cases. Case 550's conditional outcome
lay outside essentially the whole fitted-family risk envelope: posterior tempering
cannot repair an absent mechanism or a shared noise-model error.
[Development ablations](results/trajectory_development.json).

### Independent intervention simulator: Gymnasium Pendulum

A separate observation-only learned-model controller was frozen before 80 new paired
episodes in the externally authored `Pendulum-v1` simulator. It issues real `env.step`
torque commands, compared with fixed PD control and zero torque. **Both active
controllers failed the same 1/80 episode; there is no demonstrated reliability gain.**
The learned controller used less mean squared actuation effort (12.905 versus 14.538),
but the mean difference was dominated by the shared failed episode and it required
roughly 273× the PD controller's decision computation. Its frozen fallback continued
despite predicting infeasibility; that adverse behavior is explicitly documented.

This is a favorable, near-upright deterministic recovery task with a matched feature
family. It does **not** validate cooling-engine transfer, causal discovery or the probe
selector. Installation is optional: `python -m pip install -r requirements-external.txt`.
[Protocol and source provenance](docs/external-control-protocol.md) ·
[Fresh test manifest](results/external_control_test.json) ·
[Failure analysis](results/external_control_report.md).

## Earlier prospective confirmation · seeds 500–699

Frozen commit `7d0d0faa1124`; unchanged cooling-control v2. **164 oracle-feasible incidents from
200 fresh seeds, 0 policy errors**; 18 non-dangerous and 18 oracle-infeasible
seeds excluded from these conditional outcomes. Protocol was committed before execution; no tuning on this run.
[Protocol](docs/confirmation-benchmark-protocol.md) · [Manifest](results/confirmation_manifest.json) ·
[Summary](results/confirmation_summary.json) · [Raw cases](results/confirmation_500-699.json).

| Method | Success | Harm | True risk | Fix cost | Total cost | DECIDE coverage | Best guesses | Abstain |
|---|---|---|---|---|---|---|---|---|
| MAP | 127/164 | 0/164 | 0.121 | 1.06 | 1.06 | 137/164 | 27 | 0 |
| Robust, no probes | 134/164 | 0/164 | 0.107 | 1.30 | 1.30 | 97/164 | 67 | 0 |
| MAP + random probes | 125/164 | 20/164 | 0.180 | 0.30 | 1.01 | 128/164 | 28 | 8 |
| Robust + random probes | 136/164 | 10/164 | 0.118 | 0.92 | 1.10 | 150/164 | 14 | 0 |
| Decide-or-Probe | 135/164 | 4/164 | 0.105 | 1.04 | 1.11 | 125/164 | 32 | 7 |
| MAP on identical DoP observations | 131/164 | 4/164 | 0.121 | 0.87 | 0.94 | 130/164 | 25 | 9 |

All outputs, including best guesses, enter success/harm. DECIDE is model verification, not real-world safety.
Same action grid, information before probing, rollout count, thresholds and validated margin for the independent
planners; actual probe effort and total costs can differ. Matched MAP receives DoP's **identical experiments,
measurements and posterior world family**, then retains one posterior-best world. It shares DoP's planner
and is an analysis control, not a separate acquisition strategy or independent latency benchmark.

| Prespecified primary risk comparison | Mean difference [97.5% interval] | Excludes zero |
|---|---|---|
| dop - single_map [p_fail] | -0.016 [-0.045, +0.014] | no |
| dop - random_probes_robust [p_fail] | -0.013 [-0.045, +0.015] | no |

Two paired percentile bootstrap comparisons, 2,000 resamples; Bonferroni-adjusted intervals target nominal
family-wise 95% coverage. Negative differences favor DoP. **The prespecified comparisons do not establish lower DoP risk against both controls on this cohort.** This finite simulator result
does not establish field safety or a competition ranking. All other comparisons use secondary pointwise
95% intervals. Their full results, per-verdict calibration, timing and RAM are in the summary and live app.
The earlier 400–499 cohort and pre-fix rounds remain separately visible below and in the app.

## External predictive check · NASA C-MAPSS FD001

Official **100 training engines / 100 held-out test endpoints**, predicting RUL ≤30 cycles. NASA's data
are **simulated turbofan degradation**, separate from our cooling simulator, not field measurements.
Fixed models/threshold; no test-label tuning, cross-engine windows or lifetime features.

| Model | AUROC | Balanced accuracy | Brier score |
|---|---|---|---|
| Age only | 0.7973 | 0.7067 | 0.1827 |
| Raw sensors | 0.9808 | 0.8933 | 0.0538 |
| Mechanism residuals | 0.9803 | 0.8933 | 0.0537 |

Residuals tie raw sensors on balanced accuracy: **no demonstrated advantage over the sensor baseline**.
This adds external prognostic evidence, not validation of causal discovery or maintenance interventions.
[Frozen protocol](docs/cmapss-protocol.md) · [NASA provenance and hashes](docs/cmapss-sources.md) ·
[Results](results/cmapss_external.json) · [Per-engine predictions](results/cmapss_external_predictions.csv).

## Measured discovery scaling

PCMCI+ discovery component, three fixed seeds at each size, 1,500 samples per sparse linear Gaussian
VAR(1), no hidden confounders or injected site edges. All 12 runs completed without timeout/error.

| Sensors | Completed | Mean discovery s | Mean peak MiB | Cross-lag precision | Cross-lag recall | False contemporaneous adjacencies |
|---|---|---|---|---|---|---|
| 9 | 3/3 | 1.34 | 138.2 | 1.000 | 1.000 | 0.3 |
| 25 | 3/3 | 2.28 | 140.7 | 0.951 | 1.000 | 3.0 |
| 50 | 3/3 | 5.68 | 147.7 | 0.927 | 1.000 | 14.0 |
| 100 | 3/3 | 21.75 | 173.3 | 0.865 | 1.000 | 44.3 |

Cross-lag precision excludes the separately reported false contemporaneous edges. These grow with sensor
count, so this is not a claim of perfect graph recovery. Single-thread BLAS and isolated processes;
whole-worker time is also retained. **Discovery scales to this tested input; the intervention planner
and cloud upload schema remain cooling-specific.** [Protocol](docs/discovery-scaling-protocol.md) ·
[Replicates and environment](results/discovery_scaling.json).

## Fresh live Groq / Jev benchmark

Separate seeds 700–723: 20 eligible incidents, 0 policy errors.
**42 fresh Groq and 31 fresh Jev successful completions; 0 cache hits.**
Local `.env` credentials were used; credentials and caches stay private. Counts exclude the two preflight
checks and unsuccessful SDK retry attempts. Groq generated 21 synthetic notes, then Groq and Jev each read
those notes; ten Jev veto checks were measured separately.

No-note DoP and every note reader achieved **15/20 success, 0/20 harm**.
Notes did not improve observed success; no-note mean true risk was 0.143 versus
0.149 with Jev. Reader accuracy: keyword
20/21, Jev 18/21,
Groq 14/21. No reader/generation failures were observed.
The ten constructed guard cases had 0/5 forbidden actions allowed and 2/5 allowed actions blocked.
Synthetic notes are not a real technician corpus. The true-target reader is a privileged control.
[Run manifest](results/live_notes_manifest.json) · [Raw cases](results/live_notes_700-723.json) ·
[Tokens, latency, accuracy and paired outcomes](results/live_notes_summary.json).

The one-shot runners refuse to overwrite their manifests. Reproduce the intervention and live
studies from frozen commit `7d0d0faa1124` in a separate checkout, before the published
manifests existed, using `python scripts/run_confirmation_benchmark.py` and
`python scripts/run_live_benchmark.py`. Live reproduction requires your own locally configured keys.
For NASA, run `python scripts/eval_cmapss.py --download --output results/reproduction/cmapss.json`;
scaling has output controls documented by `python scripts/benchmark_discovery.py --help`.
Repeated seeds are reproduction, not fresh evidence. Regenerate presentation with
`python scripts/update_submission.py`.

## What improved

The app now runs causal discovery and intervention analysis on supplied cooling logs in the cloud.
It requires the documented nine-sensor schema, topology and units, not arbitrary-domain data.
The included 1,906-row CSV is **simulated**. No simulator, oracle or external model API is called
for uploads; no real counterfactual outcome is invented. Inputs and results stay in session memory.

The engine uses the site's documented cooling-effort signs: thermal-incident actions increase
cooling rather than propose reductions. This rule applies to MAP and robust methods equally.
It is domain knowledge, not a newly discovered causal sign or an operational safety guarantee.
Graph enumeration and tie breaks are deterministic, with versioned caches. Invalid forecasts
fail closed. Healthy uploaded periods prefer no action if the no-change baseline passes checks.

Thermal coefficient bounds were tested and **rejected** after a validation regression. Both
development batches and all variants remain in `results/dev_signed_*.json`. We did not add
datasets just to increase a count, or claim that another team's simulator is comparable.

### New: check the twin before trusting the change

Live uploads now reserve later time blocks **before** graph discovery and model fitting.
The readiness panel reports held-out forecast MAE against persistence, observed coverage of
nominal 90% model bands, and proposed settings/current context outside training ranges.
Failed or unavailable audits and unsupported settings prevent a numerical DECIDE verdict
from being displayed as model-verified. The original numerical verdict is retained in JSON.
The model is not refitted on the reserved rows. A short record returns audit unavailable.

These are heuristic observational model-criticism checks, **not causal certification or
conformal guarantees**. They are motivated by [Causal Falsification of Digital Twins,
JMLR 2026](https://jmlr.org/papers/v27/24-1752.html) and work on nonstationary time-series
uncertainty. [Primary-source research and boundaries](docs/research-2026-12-03-reliability.md).
The frozen intervention benchmark is unchanged; this feature does not claim higher fix success.


## Fixed synthetic readiness checks

Declared criteria were not tuned on these results. All cases use the downloadable simulated development log, not field intervention data.

| Input | Forecast MAE | Persistence MAE | Band coverage | Readiness |
|---|---|---|---|---|
| example_simulated_csv | 0.73°C | 0.89°C | 85.3% | OUT_OF_SUPPORT |
| same_csv_with_8C_heldout_shift | 5.54°C | 1.26°C | 1.7% | OUT_OF_SUPPORT |
| short_400_row_prefix | n/a | n/a | n/a | LIMITED |

Passing the forecast check does not override missing support. The nominal bands are model-dependent and the 80% review threshold is a declared heuristic. Full evidence: `results/readiness_checks.json`.

## Earlier frozen evaluation: cooling controls v2, seeds 400–499

Frozen commit `08b44e3bc886`; model `cooling-positive-ordered-v2`. 100 seeds,
12 without dangerous incidents, 5 without an oracle-feasible
cooling-only fix; **83 scored incidents, 0 policy errors**. Run once without tuning on these seeds.
Legacy controls use the prior bidirectional action grid with the same deterministic worlds,
isolating the operating rule. All other information, rollouts, thresholds and margin are shared.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses |
|---|---|---|---|---|---|---|
| MAP, cooling-only | 67/83 | 0/83 | 0.107 | 0.92 | 75/83 | 8 |
| Robust, cooling-only | 67/83 | 0/83 | 0.104 | 1.21 | 52/83 | 31 |
| MAP, bidirectional grid | 67/83 | 0/83 | 0.107 | 0.92 | 75/83 | 8 |
| Robust, bidirectional grid | 67/83 | 0/83 | 0.104 | 1.21 | 52/83 | 31 |
| Random graph, cooling-only | 66/83 | 0/83 | 0.108 | 1.11 | 69/83 | 13 |
| Decide-or-Probe, cooling-only | 71/83 | 0/83 | 0.078 | 0.87 | 69/83 | 12 |

Outcomes include uncertain best guesses. Success = hidden-plant Monte Carlo risk ≤15%; harm =
more than 5 percentage points worse than doing nothing. Verification is a model check, not real
plant safety. The complete scoreboard also reports abstentions, action coverage and total costs.

Robust minus MAP risk difference: **-0.003, paired 95% interval
[-0.038, +0.028]**. The paired risk interval includes zero; outcome superiority over MAP is not established.
Robust cooling-only minus robust bidirectional risk: **+0.000
[+0.000, +0.000]**. Full paired success/harm/cost intervals are published.
The action-rule benefit must not be presented as a unique advantage of the robust algorithm.
In this cohort both cooling-only methods returned the same actions and outcomes as their
bidirectional controls: no outcome gain from the rule was demonstrated.

The secondary probing comparison showed mean risk 7.8% versus robust's
10.4%; pointwise paired risk interval
[-0.049, -0.009]. This is a secondary result on this simulator
cohort, not proof of universal benefit; earlier rounds did not show a probing advantage.

### Calibration and measured runtime

Across 52 robust DECIDE outputs, mean predicted risk was **0.7%** versus **7.7%**
estimated hidden-plant risk; mean absolute error **7.3%**. These model probabilities
remain uncalibrated for field use. Calibration is split by verdict and shown in the app.

Robust recommendation median **0.91 s**, p95 **1.47 s**;
preparation median **8.23 s**; maximum worker lifetime peak RSS
**201 MB**. Six workers; recommendation timing excludes preparation
and hidden-plant scoring. RSS is not per-policy memory. This is not a sensor-scaling study.
On the same cohort the bidirectional-grid robust control had median **2.07 s**
and p95 **3.13 s**, with identical actions/outcomes. The cooling-only
grid evaluates 90 rather than 180 actions. Concurrent scheduling affects wall-clock timing.

## Run and reproduce the current version

```powershell
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
# Full tests / evidence tools:
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/signed_400-499.json results/signed_summary.json
python scripts/build_current_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot runner refuses to overwrite its manifest or raw results. Exact versions and command
are in `results/signed_manifest.json`. Reproduction is not a new unseen evaluation.
Earlier artifacts remain unchanged. Rebuild earlier methods only from their recorded commits.


## Recorded walkthrough

[Watch or download the captioned walkthrough](deck/demo/CausalTwin_Walkthrough.mp4) (84 seconds). Recorded from the public app; silent with visible captions. Replay and example CSV are simulated, while CSV analysis runs live. [Transcript](deck/demo/walkthrough.md). Confirm the portal accepts the chosen hosting URL before submission.

## Remaining limits

One simulated intervention domain; a finite candidate grid; imperfect model calibration; strong
site assumptions; no field intervention trial; no real operator review yet. UCI Hydraulic is a
real **diagnostic** check and ties a simple baseline (0.737 vs 0.735), not proof of intervention
performance. Example uploads are synthetic. Project ID, video and submission sharing links
still need final portal preparation. No official competition rank is asserted.

## Earlier version evidence (preserved)

The sections below describe the earlier corrected v1 engine and seeds 300–399. They are not
performance claims for the v2 engine. Older rounds remain separately selectable in the app.

## What the engine checks

PCMCI+ and site topology produce graph extensions and latent-confounder variants. Each world has
fitted ridge equations and persistent residual noise. Candidate setpoint changes are evaluated
by intervention rollouts. The engine chooses a low-cost candidate and optionally increases it
by a 25% safety margin **only if the final action passes the same checks**:

- Weighted failure risk <=2%, using every world.
- Worst risk <=5% and no risk increase above 5 percentage points in worlds weighted **at least 5%**.
  If no world reaches the cutoff, these checks use all worlds.
- `DECIDE`: final action passes these model checks. This is **not an operational safety guarantee**.
- `UNVERIFIED`: expected-utility best guess requiring operator review. `ABSTAIN`: no action proposed.

The action grid is discrete; the optional margin means the returned action is not necessarily the smallest passing action.
Keeping multiple models does not ensure that the true plant is among them.

## Corrected, frozen evaluation: seeds 300–399

Method frozen at `16f376a903f4` before the run. 100 seeds; 7 lacked a dangerous incident,
8 had no oracle-feasible fix; **85 scored incidents, zero policy errors**. No tuning on these seeds.
All causal policies share discovered extensions, actions, M=64 rollouts, thresholds, margin and
logged information. MAP selects the highest-weight graph extension before probes; latent
variants are used only by multi-world policies. Neither no-probe method reads technician notes.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses | Abstentions |
|---|---|---|---|---|---|---|---|
| Oracle (hidden plant) | 81/85 | 0/85 | 0.084 | 0.59 | n/a | 0 | 0 |
| Predict then optimise | 6/85 | 15/85 | 0.659 | 0.18 | n/a | 26 | 0 |
| Random single graph | 63/85 | 7/85 | 0.199 | 1.10 | 60/85 | 25 | 0 |
| Best-supported single graph (MAP) | 64/85 | 4/85 | 0.159 | 0.98 | 72/85 | 13 | 0 |
| Robust, no probes | 68/85 | 4/85 | 0.138 | 1.16 | 53/85 | 32 | 0 |
| Decide-or-Probe | 63/85 | 6/85 | 0.149 | 1.00 | 63/85 | 21 | 1 |

Success means hidden-plant Monte Carlo failure risk <=15% and no failed probe. Harm means risk
more than **5 percentage points** above doing nothing. Costs use illustrative units. Outcomes
include best guesses; verified coverage is separate and counts errors in its denominator.
Single-graph verification checks only its selected graph. The oracle and predictive baseline
have no comparable causal verification status. Full results include probe and total costs.

Robust has higher observed success than MAP, **the same observed harm**, and higher intervention
cost. Paired risk difference robust minus MAP: **-0.021, 95% interval
[-0.065, +0.024]**. Success and harm intervals also include zero.
**This run does not establish an outcome advantage over MAP.** The intervention-cost difference
does exclude zero, favoring MAP. Probing did not demonstrate an improvement.

### Calibration and performance

**Risk estimates are overconfident.** On 53 robust `DECIDE` outputs, average predicted risk
was **0.7%** versus **9.8%** hidden-plant risk; mean absolute error **9.4%**.
44/53 of those recommendations met the success threshold.
Calibration tables are split by verdict. Failed probes remain in outcome scoring but are excluded
from calibration of conditional final-action risk. Hidden-plant risk itself is Monte Carlo estimated.

Robust recommendation median **2.97 s**, p95 **4.77 s**; preparation median
**12.19 s**. Six concurrent workers; recommendation timing excludes discovery
and hidden-plant scoring. Largest Windows worker lifetime peak RSS: **197 MB**,
including discovery/scoring and potentially several seeds. This is not per-policy memory or
a scaling study. Correlational and oracle recommendation latency was not instrumented.

### Historical rounds remain visible

| Robust-no-probe round | Success | Harm | Best guesses |
|---|---|---|---|
| 0–99, margin 0 (historical) | 73/91 | 1/91 | 31 |
| 200–299, margin .25, pre-fix (historical) | 71/84 | 1/84 | 36 |
| 300–399, validated margin .25 (corrected) | 68/85 | 4/85 | 32 |

The historical runs used pre-fix behavior: margin increases were not revalidated. Their model
estimates may refer to the smaller action. They are preserved unchanged, with historical
scoreboards. Different seeds and settings prevent a direct causal before/after comparison.
The 200–299 run had **36/84 UNVERIFIED outputs**; the corrected run has **32/85**.

## The public demo

Three explicitly selected examples from the corrected run: success (300), uncertain best guess
(308), and failed recommendation (305). These illustrate behavior; they are not a representative
sample. Change a cooling lever and effort, inspect predicted downstream trajectories and per-world
risks, review the recommendation, then reveal the simulated outcome. Every control selects a
precomputed intervention; viewing needs no keys, heavy model libraries or live API calls.
Mean trajectories are not prediction intervals or risk guarantees. Detailed tables live in expanders.

## What is real

- Fix evaluation: **simulated cooling plant**, with a hidden true mechanism.
- UCI Hydraulic Systems: **real rig measurements**, 2,205 cycles. Severity-held-out diagnosis:
  mechanism fingerprint 0.737 balanced accuracy vs raw shifts 0.735. This checks diagnosis,
  not intervention effectiveness on real hardware.
- Technician notes and guard cases: **synthetic**. Note readers and guards remain experimental;
  they do not participate in the default robust replay. No benefit from notes is claimed.
- Operator feedback: **pending**, not simulated or fabricated. See the review guide.

## Reproduce

Public app (includes live discovery dependencies):
```powershell
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

Full evaluation and tests:
```powershell
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/corrected_300-399.json results/corrected_summary.json
python scripts/build_current_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot frozen runner refuses to overwrite its manifest/results. Its exact original command,
commit, configuration, platform and package versions are in `results/corrected_manifest.json`.
Raw JSON files contain every seed, exclusions and per-policy verdicts. Recomputing 300–399 now
is a reproduction, not a new unseen test; use another output path with `python -m causaltwin.bench`.
Historical model experiments need optional Jev/Groq keys; never commit `.env`.

## Limits and disclosure

One simulator family, a finite candidate grid, imperfect graph discovery, overconfident model risk,
and no field intervention trial. Some methods rely on documented equipment topology. No scaling
or operational safety claim. Do not compare success percentages across different teams' simulators.

Third-party: tigramite PCMCI+, scikit-learn, numpy/scipy, Streamlit, UCI Hydraulic Systems
(Helwig et al.); experimental TypeSafe Jev 1.13.0 and Groq gpt-oss-120b. No LLM training,
GPU or vector database. Project ID must be confirmed in the submission portal; demo video and
deck sharing links still require final submission preparation.
