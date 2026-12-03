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
- Optional 25% margin: validate the actual final action again
NOTES: DECIDE means model checks passed. UNVERIFIED means best guess. ABSTAIN means no action. No safety guarantee.

## Slide 6 | bullets | 05 Impact & Demo Summary
- Aim: help an operator assess interventions under model ambiguity
- Observe incident and rival explanations
- Try a setpoint; inspect downstream predictions
- Review recommendation or uncertainty; reveal simulated outcome
- Three labelled examples: success, uncertainty and failure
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
- Robust recommendation median / p95 | 2.97 / 4.77 s; excludes preparation/scoring
- Preparation / worker peak RSS | 12.19 s median / 197 MB lifetime peak
- Evaluation | 100 seeds, six workers, 418 s; not LLM training time
NOTES: Jev/Groq figures are per-item averages from the historical model check, not three individually recorded traces. RSS includes scoring and several seeds; not per-policy memory or a scaling study.

## Slide 9 | bullets | Corrected evaluation: fresh frozen seeds
- 85 oracle-feasible incidents; 7 skipped, 8 infeasible, 0 errors
- No tuning on seeds 300–399; commit 16f376a903f4
- MAP shares actions, rollout budget, thresholds and margin
- Outcomes include best guesses; verification coverage shown separately
FIG: bench_bars | Corrected run, seeds 300–399 | results/corrected_summary.json
NOTES:

## Slide 10 | table | Coverage and honest comparisons
- Method | Success | Harm | DECIDE / 85 | Best guesses
- Random single graph | 63/85 | 7/85 | 60 | 25
- Best-supported single graph (MAP) | 64/85 | 4/85 | 72 | 13
- Robust, no probes | 68/85 | 4/85 | 53 | 32
- Decide-or-Probe | 63/85 | 6/85 | 63 | 21
NOTES: Robust has 32 uncertain best guesses and no abstentions. DoP has one abstention. Both robust and MAP show four harmful outcomes. Single-graph DECIDE checks only its selected graph.

## Slide 11 | bullets | Does robust beat MAP? Not established here
- Risk difference: -0.021; 95% paired interval [-0.065, +0.024]
- Success and harm intervals include zero
- Same observed harm; robust uses higher intervention cost
- Higher observed success is descriptive, not established superiority
- No cross-team simulator percentage comparisons
NOTES: Paired percentile bootstrap, 2,000 resamples, RNG seed zero. Lower risk is better. Full intervals and cost differences in corrected_summary.json.

## Slide 12 | bullets | Calibration exposes overconfidence
- 53 robust DECIDE outputs: predicted risk 0.7%, hidden-plant risk 9.8%
- Mean absolute risk error 9.4%
- Model verification does not establish real-world safety
- Keep uncertain outputs explicit; operator review required
- No retuning on this evaluation
NOTES: Hidden-plant risk is Monte Carlo estimated. Failed probes excluded only from conditional final-risk calibration; retained as outcome failures.

## Slide 13 | table | Historical rounds remain available
- Robust round | Success | Harm | Best guesses
- 0–99, margin 0 (historical) | 73/91 | 1/91 | 31
- 200–299, margin .25, pre-fix (historical) | 71/84 | 1/84 | 36
- 300–399, validated margin .25 (corrected) | 68/85 | 4/85 | 32
NOTES: Different seeds and settings: not a controlled before/after estimate. Pre-fix margin actions were not revalidated. Old model-risk estimates may be stale. Raw results preserved unchanged.

## Slide 14 | bullets | Real rig: diagnosis, not field intervention proof
- UCI Hydraulic Systems: 2,205 real rig cycles
- Held out whole severity levels
- Balanced accuracy 0.737 vs raw shifts 0.735
- Accumulator diagnosis remains weak
- No claim of superiority over the simple baseline
FIG: real_hydraulic | Real rig diagnosis | results/real_hydraulic.json
NOTES:

## Slide 15 | bullets | Limits and operator validation
- One simulator family and a finite intervention grid
- True plant may be outside the rival-world set
- Notes and probes did not demonstrate added outcome value
- Real operator review pending; guide prepared
- No field safety or scaling claim
NOTES: Never claim an operator review from an AI persona. Feedback must come from a real intended user.

## Slide 16 | bullets | Reproduce and inspect
- Demo: causaltwin-decide-or-probe.streamlit.app
- Repo: github.com/HarshdipSaha/causaltwin-decide-or-probe
- python -m pytest -q
- Protocol, commit, config and raw results are in the repository
- Project ID and video sharing link: confirm before submission
NOTES: Public demo needs no keys. README includes light replay and full evaluation instructions. Model API dependencies are experimental and disclosed.
