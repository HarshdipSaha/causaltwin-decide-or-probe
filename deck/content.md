# CausalTwin submission deck — corrected evidence

## Slide 1 | title | CausalTwin: Robust Decisions
- Evaluate fixes across rival explanations
- SNH'26 · AI · SNH-AI-01
- Harshdip Saha
- December 2026
NOTES:

## Slide 2 | cards | 01 Basic Information
- Full name :: Harshdip Saha
- Track :: AI
- Project ID :: [Confirm in submission portal]
- Project title :: CausalTwin: Robust Decisions
NOTES:

## Slide 3 | bullets | 02 Problem & Context
- Users: data-centre facilities engineers and operators
- Several causal explanations can fit the same plant logs
- A wrong setpoint change can worsen an incident
- SNH-AI-01: discover, simulate, recommend, explain
FIG: rival_worlds | Rival causal explanations | schematic
NOTES:

## Slide 4 | figure | 03 Solution Overview
- Discover graph extensions, fit rival worlds, evaluate interventions
FIG: workflow | Core robust decision path; notes and probes remain experimental | causaltwin/engine.py
NOTES:

## Slide 5 | bullets | 04 AI approach and final-action validation
- PCMCI+ discovery with documented site-topology knowledge
- Ridge equations, persistent residual noise, intervention rollouts
- All worlds contribute to weighted risk
- Worst-risk/no-harm checks: weights >=5%; all worlds if none qualifies
- Positive cooling effort; validate the actual margin-adjusted action
NOTES: DECIDE means model checks passed. UNVERIFIED means best guess. ABSTAIN means no action. No safety guarantee.

## Slide 6 | bullets | 05 Impact & Demo Summary
- Aim: help an operator assess interventions under model ambiguity
- Observe incident and rival explanations
- Try a setpoint; inspect downstream predictions
- Review recommendation or uncertainty; reveal simulated outcome
- Live CSV analysis plus labelled success, uncertainty and failure replays
NOTES: Use the Streamlit app. First 90 seconds: incident, slider, risk and sensor updates, verdict, outcome reveal. Examples selected after evaluation.

## Slide 7 | checklist | AI checklist: models and datasets
- Item | Answer
- Models / providers | PCMCI+ (tigramite), ridge and gradient boosting (scikit-learn)
- Experimental LLMs | TypeSafe Jev 1.13.0; Groq gpt-oss-120b
- Datasets | Simulated cooling plant; real UCI hydraulic rig; synthetic notes/rules
- Fine-tuning / training | No LLM training; per-incident fitted equations
- GPU / vector DB / RAG | None; CPU only, no embeddings or RAG
NOTES:

## Slide 8 | checklist | AI checklist: resources and scenario tokens
- Scenario / measurement | Result
- Default robust replay | 0 live API tokens; precomputed predictions
- Jev read/guard (historical mean) | 459 input / 48 output tokens; 453 ms
- Groq synthetic note (historical mean) | 160 input / 57 output tokens; 7.3 s
- Robust recommendation median / p95 | 0.91 / 1.47 s; excludes preparation/scoring
- Preparation / worker peak RSS | 8.23 s median / 201 MB lifetime peak
- Evaluation | 100 fresh seeds, six workers; manifest records versions and command
NOTES: Jev/Groq figures are per-item averages from the historical model check, not three individually recorded traces. RSS includes scoring and several seeds; not per-policy memory or a scaling study.


## Slide 9 | bullets | Fresh frozen evaluation: cooling controls v2
- 83 oracle-feasible incidents; 0 errors
- Frozen commit 08b44e3bc886, seeds 400–499
- Cooling direction rule applies to MAP and robust equally
- Legacy grid controls isolate the operating rule
FIG: bench_bars | Simulated plant, frozen seeds 400–499 | results/signed_summary.json
NOTES:

## Slide 10 | table | Paired methods: outcomes and coverage
- Method | Success | Harm | DECIDE | Best guesses
- MAP, cooling-only | 67/83 | 0/83 | 75 | 8
- Robust, cooling-only | 67/83 | 0/83 | 52 | 31
- MAP, bidirectional grid | 67/83 | 0/83 | 75 | 8
- Robust, bidirectional grid | 67/83 | 0/83 | 52 | 31
NOTES: All outcomes include best guesses. Same prepared worlds, M=64, thresholds and validated margin. No operational safety guarantee.

## Slide 11 | bullets | What the intervals support
- Robust minus MAP risk: -0.003 [-0.038, +0.028]
- The paired risk interval includes zero; outcome superiority over MAP is not established.
- Robust cooling-only minus bidirectional: +0.000 [+0.000, +0.000]
- Operating-rule benefit is shared domain knowledge
- Paired bootstrap: 2,000 resamples; all older rounds preserved
NOTES:

## Slide 12 | bullets | Useful progress, with its limits
- Same actions/outcomes; robust median 0.91 s vs legacy grid 2.07 s
- 90 candidates instead of 180; concurrent timing is workload-specific
- Secondary: probing risk 7.8% vs no-probe 10.4%
- Paired risk interval [-0.049, -0.009]
- Earlier cohorts did not establish a probing benefit
NOTES: No multiple-comparison correction; pointwise secondary interval. Do not claim a universal probing advantage or an outcome improvement from the action rule.

## Slide 13 | bullets | Calibration remains a limitation
- 52 robust DECIDE outputs: predicted 0.7%, hidden-plant risk 7.7%
- Mean absolute risk error 7.3%
- Model verification is not field safety
- No recalibration or tuning on this fresh run
NOTES:

## Slide 14 | table | Every evaluation round remains visible
- Robust-no-probe round | Success | Harm | Best guesses
- 0–99, v0 historical | 73/91 | 1/91 | 31
- 200–299, pre-fix historical | 71/84 | 1/84 | 36
- 300–399, corrected v1 | 68/85 | 4/85 | 32
- 400–499, cooling controls v2 | 67/83 | 0/83 | 31
NOTES: Different seeds and methods. These are not direct before/after causal estimates. The fresh paired controls isolate the candidate-grid rule.

## Slide 15 | bullets | Real rig: diagnosis, not field intervention proof
- UCI Hydraulic Systems: 2,205 real rig cycles
- Held out whole severity levels
- Balanced accuracy 0.737 vs raw shifts 0.735
- Accumulator diagnosis remains weak
- No claim of superiority over the simple baseline
FIG: real_hydraulic | Real rig diagnosis | results/real_hydraulic.json
NOTES:


## Slide 16 | bullets | Analyse supplied cooling logs in the cloud
- Validate the documented nine-sensor schema, cadence and units
- Discover graphs, fit rival worlds, predict interventions
- No hidden simulator or external model API
- Show no action when the baseline already passes checks
- 1,906-row example is simulated; field outcomes are unknown
NOTES:

## Slide 17 | bullets | Check the twin before trusting the change
- Hold out later blocks before discovery, coefficients, residuals and weights
- Compare forecast MAE with persistence and inspect empirical model-band coverage
- Flag context and final settings outside observed training ranges
- Failed or unavailable checks downgrade numerical DECIDE to uncertain
- Observational checks cannot certify intervention validity
NOTES: Inspired by JMLR 2026 causal falsification and recent time-series uncertainty research. This is a heuristic audit, not either paper’s formal algorithm or guarantee. Benchmark methods/results unchanged.

## Slide 18 | bullets | Fixed synthetic checks: warnings earn their place
- Example: forecast MAE 0.73°C vs persistence 0.89°C
- Nominal 90% model bands: observed coverage 85.3%
- Injected +8°C shift: coverage 1.7%; audit fails
- Example action still lacks training-range support; no automatic green light
- 400-row record: insufficient held-out evidence
NOTES: All examples are synthetic development-log fixtures; not a causal benchmark or real field trial. Criteria fixed before measurement. Source: results/readiness_checks.json.

## Slide 19 | bullets | Recorded public-app walkthrough
- 84-second silent captioned browser recording
- Simulated incident, counterexample, frozen scoreboard, live CSV analysis
- Held-out audit, unsupported settings and downloadable evidence
- Video: deck/demo/CausalTwin_Walkthrough.mp4
- No fabricated voice, user review or intervention outcome
NOTES:

## Slide 20 | bullets | Prospective confirmation: frozen before execution
- 164 eligible incidents, seeds 500–699; 0 policy errors
- Frozen commit 7d0d0faa1124; no new tuning
- Primary: DoP versus MAP and robust random probes
- Two 97.5% intervals; Bonferroni family-wise adjustment
- The prespecified comparisons do not establish lower DoP risk against both controls on this cohort.
NOTES:

## Slide 21 | table | Confirmation: decisions, harm and coverage
- Method | Success | Harm | DECIDE | Total cost
- MAP | 127/164 | 0/164 | 137 | 1.06
- Robust, no probes | 134/164 | 0/164 | 97 | 1.30
- Robust + random probes | 136/164 | 10/164 | 150 | 1.10
- Decide-or-Probe | 135/164 | 4/164 | 125 | 1.11
- MAP on identical DoP observations | 131/164 | 4/164 | 130 | 0.94
NOTES: Outcomes include uncertain best guesses. Matched MAP uses identical DoP measurements and shares its experiment planner. Model verification is not real safety.

## Slide 22 | bullets | Prespecified primary risk comparisons
- dop - single_map [p_fail]: -0.016 [-0.045, +0.014]
- dop - random_probes_robust [p_fail]: -0.013 [-0.045, +0.015]
- Negative favors DoP; adjusted 97.5% percentile intervals
- All other comparisons are secondary, pointwise 95%
- Earlier null and unfavorable rounds remain public
NOTES: 2,000 paired bootstrap resamples. Same simulator and frozen configuration; conditional on oracle feasibility. No competition rank or real-world safety inference.

## Slide 23 | bullets | External NASA prognostic check
- FD001: official 100 train engines / 100 test endpoints
- NASA simulated turbofans; predict remaining life ≤30 cycles
- Residual AUROC 0.980; balanced accuracy 0.893
- Raw sensors tie at 0.893; age only 0.707
- Predictive evidence, not intervention or field validation
NOTES: Fixed protocol before execution, train-only fitting, hashed official NASA archive, per-engine predictions published. Not the official continuous-RUL regression benchmark; this is a declared binary endpoint task.

## Slide 24 | bullets | Measured PCMCI+ discovery scaling
- 9 / 25 / 50 / 100 sensors; three fixed seeds each
- 100 sensors: 21.75 s, 173.3 MiB mean peak
- Cross-lag precision 0.865, recall 1.000
- Also 44.3 false contemporaneous adjacencies
- Discovery component only; cooling planner remains nine-sensor
NOTES: Sparse linear Gaussian VAR1, 1,500 samples, no hidden confounders. All 12 runs completed. Cross-lag metric does not count contemporaneous false edges; both are reported.

## Slide 25 | bullets | Fresh live APIs: value measured, not assumed
- 42 Groq + 31 Jev fresh completions; zero cache hits
- All note variants and no-note DoP: 15/20 success, zero observed harm
- Notes did not improve success on this separate cohort
- Jev guard: 0/5 false allows, 2/5 false blocks
- Synthetic notes/rules; tokens and latency published
NOTES: Local .env keys; no credentials deployed. Successful completions exclude preflight and failed transport retry attempts. Reader accuracy on 21 notes: keyword20, Jev18, Groq14. No corpus or operator study claim.

## Slide 26 | bullets | Limits and honest engineering
- Thermal coefficient bounds rejected after a development regression
- Risk estimates remain imperfect; no field safety claim
- Operator feedback and field intervention trial still pending
- Discovery-only scaling; no field safety or official rank claim
NOTES:

## Slide 27 | bullets | Reproduce and inspect
- Demo: causaltwin-decide-or-probe.streamlit.app
- Repo: github.com/HarshdipSaha/causaltwin-decide-or-probe
- python -m pytest -q
- Versions, command, protocol and raw results are published
- Confirm Project ID and video sharing link before submission
NOTES:
